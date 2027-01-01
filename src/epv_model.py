"""Calibrated Court-Wide Expected Possession Value (EPV) model for 2015-16 GSW.

Grounded directly in real NBA closest-defender-distance shooting profiles
(`warriors_gravity_2015_16.parquet` from `src/fetch_nba_stats.py`) plus regulation
NBA half-court geometry (right basket at `(88.75, 25.0)`).

At any 5v5 half-court state, computes:
1. Per-player shot value `shot_ep (5,)`: expected points if Warrior `i` shoots now,
   accounting for 2PT vs 3PT geometry (corner 3, above-the-break 3, Steph Curry deep
   logo range, restricted area rim finishing, midrange decay) and continuous closest-
   defender contest distance.
2. Passing-lane openness `pass_probs (5,)` and catch-and-shoot value `catch_shot_ep (5,)`:
   accounts for defenders obstructing the passing lane segment AND pass flight-time
   closeout recovery so cross-court skip passes aren't overrated while open shooters
   still command huge off-ball gravity.
3. Ball-handler rim-drive threat `drive_ep`: penalizes unguarded downhill lanes to the
   basket even before the ball-handler reaches the restricted area.
4. Decomposed `player_threats (5,)` and scalar `epv_total`: directly feeds both the
   MARL reward function (`src/env_basketball.py`) and live EPV threat rings in
   `src/visualize.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.fetch_nba_stats import build_fallback_gravity_df
from src.parse_sportvu import RIGHT_HOOP

# Distance anchor centers (feet) for NBA Second Spectrum bins: 0-2, 2-4, 4-6, 6+
DEF_DIST_ANCHORS = np.array([1.0, 3.0, 5.0, 7.5], dtype=np.float32)

# Regulation NBA right half-court 3-point geometry (hoop at (88.75, 25.0))
THREE_ARC_RADIUS = 23.75
CORNER_Y_MIN = 3.0
CORNER_Y_MAX = 47.0
# x where y=3 / y=47 corner lines meet the 23.75-ft arc: 88.75 - sqrt(23.75^2 - 22^2)
CORNER_X_INTERSECT = float(88.75 - np.sqrt(THREE_ARC_RADIUS**2 - 22.0**2))

CURRY_ID = 201939
KLAY_ID = 202691

# Reasonable 2015-16 bench Warriors defaults when a player isn't in the core gravity table
_EXTRA_WARRIOR_PRIORS: Dict[int, Tuple[np.ndarray, np.ndarray, float]] = {
    # player_id: (fg2_by_dist[4], fg3_by_dist[4], usage_weight)
    201575: (np.array([0.42, 0.48, 0.52, 0.55], dtype=np.float32), np.array([0.28, 0.35, 0.41, 0.45], dtype=np.float32), 0.13),  # Brandon Rush
    2571:   (np.array([0.45, 0.50, 0.54, 0.58], dtype=np.float32), np.array([0.26, 0.32, 0.37, 0.41], dtype=np.float32), 0.17),  # Leandro Barbosa
    201578: (np.array([0.42, 0.48, 0.52, 0.56], dtype=np.float32), np.array([0.25, 0.31, 0.36, 0.40], dtype=np.float32), 0.24),  # Marreese Speights
    203105: (np.array([0.52, 0.58, 0.64, 0.69], dtype=np.float32), np.array([0.04, 0.04, 0.05, 0.05], dtype=np.float32), 0.16),  # Festus Ezeli
    203546: (np.array([0.43, 0.48, 0.52, 0.56], dtype=np.float32), np.array([0.27, 0.33, 0.38, 0.42], dtype=np.float32), 0.15),  # Ian Clark
    203949: (np.array([0.46, 0.51, 0.56, 0.60], dtype=np.float32), np.array([0.10, 0.12, 0.15, 0.18], dtype=np.float32), 0.12),  # James Michael McAdoo
}

# League-average 2015-16 fallback profile for any unknown player ID
_DEFAULT_FG2 = np.array([0.45, 0.50, 0.54, 0.58], dtype=np.float32)
_DEFAULT_FG3 = np.array([0.24, 0.30, 0.35, 0.39], dtype=np.float32)
_DEFAULT_USAGE = 0.16


@dataclass(frozen=True)
class PlayerShootingProfile:
    """Continuous defender-distance shooting curve for one offensive player."""

    player_id: int
    fg2_curve: np.ndarray    # (4,) aligned with DEF_DIST_ANCHORS
    fg3_curve: np.ndarray    # (4,) aligned with DEF_DIST_ANCHORS
    usage_weight: float
    deep_range_decay: float  # steeper = faster 3PT dropoff past 26.5 ft

    @property
    def open_3pt_pct(self) -> float:
        return float(self.fg3_curve[-1])

    @property
    def open_2pt_pct(self) -> float:
        return float(self.fg2_curve[-1])


@dataclass
class EPVBreakdown:
    """Detailed Court-Wide EPV output for a single 5v5 basketball state."""

    epv_total: float
    player_threats: np.ndarray     # (5,) float32 — effective EPV threat per Warrior
    shot_ep: np.ndarray            # (5,) float32 — immediate shot EPV if shooting now
    catch_shot_ep: np.ndarray      # (5,) float32 — expected shot EPV after pass flight time
    pass_probs: np.ndarray         # (5,) float32 — pass lane openness (1.0 for ball handler)
    drive_ep: float                # ball-handler downhill drive-to-rim threat
    ball_handler_idx: int          # index 0..4 of Warrior currently possessing the ball
    closest_def_dist: np.ndarray   # (5,) float32 — nearest defender distance to each Warrior
    is_three: np.ndarray           # (5,) bool    — whether each Warrior is behind the 3PT arc


def _parse_bin_index(range_label: str) -> Optional[int]:
    s = str(range_label).strip().lower()
    if "0-2" in s:
        return 0
    if "2-4" in s:
        return 1
    if "4-6" in s:
        return 2
    if "6+" in s or "6 " in s:
        return 3
    return None


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def is_three_point_location(xy: np.ndarray) -> np.ndarray:
    """Return boolean mask of whether coordinates `xy` (..., 2) are behind the NBA 3PT line."""
    x = xy[..., 0]
    y = xy[..., 1]
    d_rim = np.linalg.norm(xy - RIGHT_HOOP, axis=-1)
    in_corner = (x >= CORNER_X_INTERSECT) & ((y <= CORNER_Y_MIN) | (y >= CORNER_Y_MAX))
    return in_corner | (d_rim >= THREE_ARC_RADIUS)


def _segment_point_clearance(
    p_start: np.ndarray,
    p_end: np.ndarray,
    points: np.ndarray,
    t_min: float = 0.12,
    t_max: float = 0.88,
) -> float:
    """Minimum distance from `points` (M, 2) to the interior of segment `[p_start, p_end]`."""
    seg = p_end - p_start
    seg_len_sq = float(np.dot(seg, seg))
    if seg_len_sq < 1e-4:
        return 99.0

    # Project each point onto segment parameter t in [0, 1]
    rel = points - p_start[None, :]
    t = (rel @ seg) / seg_len_sq
    in_corridor = (t >= t_min) & (t <= t_max)
    if not np.any(in_corridor):
        return 99.0

    t_sel = t[in_corridor]
    proj = p_start[None, :] + t_sel[:, None] * seg[None, :]
    dists = np.linalg.norm(points[in_corridor] - proj, axis=-1)
    return float(np.min(dists))


class CourtWideEPVModel:
    """Calibrated, vectorized Court-Wide EPV evaluator for 2015-16 Warriors possessions."""

    def __init__(
        self,
        gravity_df: Optional[pd.DataFrame] = None,
        softmax_beta: float = 5.5,
    ) -> None:
        if gravity_df is None:
            gravity_df = build_fallback_gravity_df()
        self.softmax_beta = float(softmax_beta)
        self.profiles: Dict[int, PlayerShootingProfile] = self._build_profiles(gravity_df)
        self._default_profile = PlayerShootingProfile(
            player_id=-1,
            fg2_curve=_DEFAULT_FG2.copy(),
            fg3_curve=_DEFAULT_FG3.copy(),
            usage_weight=_DEFAULT_USAGE,
            deep_range_decay=0.14,
        )

    @classmethod
    def from_parquet(cls, parquet_path: Path, softmax_beta: float = 5.5) -> "CourtWideEPVModel":
        """Load shooting gravity table from parquet (falls back cleanly if missing)."""
        p = Path(parquet_path)
        if p.exists():
            df = pd.read_parquet(p)
            return cls(gravity_df=df, softmax_beta=softmax_beta)
        return cls(gravity_df=build_fallback_gravity_df(), softmax_beta=softmax_beta)

    def _build_profiles(self, df: pd.DataFrame) -> Dict[int, PlayerShootingProfile]:
        # Seed with fallback reference table first so every core Warrior has valid baselines
        ref_df = build_fallback_gravity_df()
        ref_map: Dict[int, Tuple[np.ndarray, np.ndarray, float]] = {}
        for pid, grp in ref_df.groupby("player_id"):
            fg2 = _DEFAULT_FG2.copy()
            fg3 = _DEFAULT_FG3.copy()
            usage = _DEFAULT_USAGE
            for _, row in grp.iterrows():
                bi = _parse_bin_index(row.get("closest_defender_range", ""))
                if bi is None:
                    continue
                if pd.notna(row.get("fg2_pct")):
                    fg2[bi] = float(row["fg2_pct"])
                if pd.notna(row.get("fg3_pct")):
                    fg3[bi] = float(row["fg3_pct"])
                if pd.notna(row.get("usage_weight")):
                    usage = float(row["usage_weight"])
            ref_map[int(pid)] = (fg2, fg3, usage)

        for pid, tup in _EXTRA_WARRIOR_PRIORS.items():
            ref_map.setdefault(pid, tup)

        # Overlay live/provided gravity_df with gentle Bayesian shrinkage for low-volume bins
        profiles: Dict[int, PlayerShootingProfile] = {}
        for pid, (fg2_prior, fg3_prior, usage_prior) in ref_map.items():
            profiles[pid] = self._make_profile(pid, fg2_prior, fg3_prior, usage_prior)

        if df is not None and not df.empty and "player_id" in df.columns:
            for pid_raw, grp in df.groupby("player_id"):
                pid = int(pid_raw)
                prior_fg2, prior_fg3, prior_usage = ref_map.get(
                    pid, (_DEFAULT_FG2.copy(), _DEFAULT_FG3.copy(), _DEFAULT_USAGE)
                )
                fg2 = prior_fg2.copy()
                fg3 = prior_fg3.copy()
                usage = prior_usage

                for _, row in grp.iterrows():
                    bi = _parse_bin_index(row.get("closest_defender_range", ""))
                    if bi is None:
                        continue
                    fga = float(row["fga"]) if "fga" in row and pd.notna(row["fga"]) else 40.0
                    fg3a = float(row["fg3a"]) if "fg3a" in row and pd.notna(row["fg3a"]) else 25.0
                    fg2a = max(0.0, fga - fg3a)

                    if "fg2_pct" in row and pd.notna(row["fg2_pct"]):
                        w2 = fg2a / (fg2a + 15.0)
                        fg2[bi] = float(np.clip(w2 * float(row["fg2_pct"]) + (1.0 - w2) * prior_fg2[bi], 0.20, 0.78))
                    if "fg3_pct" in row and pd.notna(row["fg3_pct"]):
                        w3 = fg3a / (fg3a + 15.0)
                        fg3[bi] = float(np.clip(w3 * float(row["fg3_pct"]) + (1.0 - w3) * prior_fg3[bi], 0.03, 0.56))
                    if "usage_weight" in row and pd.notna(row["usage_weight"]):
                        usage = float(row["usage_weight"])

                # Enforce monotonic non-decreasing shooting efficiency as defender backs off
                fg2 = np.maximum.accumulate(fg2)
                fg3 = np.maximum.accumulate(fg3)
                profiles[pid] = self._make_profile(pid, fg2, fg3, usage)

        return profiles

    @staticmethod
    def _make_profile(
        pid: int, fg2: np.ndarray, fg3: np.ndarray, usage: float
    ) -> PlayerShootingProfile:
        # Steph Curry (and Klay to a lesser extent) retain elite accuracy well behind the arc
        if pid == CURRY_ID:
            deep_decay = 0.055
        elif pid == KLAY_ID:
            deep_decay = 0.095
        else:
            deep_decay = 0.145
        return PlayerShootingProfile(
            player_id=pid,
            fg2_curve=fg2.astype(np.float32),
            fg3_curve=fg3.astype(np.float32),
            usage_weight=float(usage),
            deep_range_decay=deep_decay,
        )

    def get_profile(self, player_id: int) -> PlayerShootingProfile:
        return self.profiles.get(int(player_id), self._default_profile)

    def shot_expected_points_single(
        self,
        player_id: int,
        xy: np.ndarray,
        closest_def_dist: float,
    ) -> float:
        """Expected points of an immediate shot by `player_id` from `xy` with defender at `closest_def_dist`."""
        prof = self.get_profile(player_id)
        x, y = float(xy[0]), float(xy[1])
        d_rim = float(np.linalg.norm(xy - RIGHT_HOOP))
        in_corner = (x >= CORNER_X_INTERSECT) and ((y <= CORNER_Y_MIN) or (y >= CORNER_Y_MAX))
        is_3 = in_corner or (d_rim >= THREE_ARC_RADIUS)

        d_clamped = float(np.clip(closest_def_dist, 0.5, 9.0))

        if is_3:
            base_p3 = float(np.interp(d_clamped, DEF_DIST_ANCHORS, prof.fg3_curve))
            if in_corner:
                # Corner 3s are 22 ft instead of 23.75 ft (+6% relative accuracy bump)
                loc_mult = 1.06
            elif d_rim <= 26.5:
                loc_mult = 1.0
            else:
                # Smooth distance decay past 26.5 ft; steep cliff past 34 ft (half-court heave)
                extra = d_rim - 26.5
                loc_mult = float(np.exp(-prof.deep_range_decay * extra))
                if d_rim > 34.0:
                    loc_mult *= float(np.exp(-0.25 * (d_rim - 34.0)))
            p_make = float(np.clip(base_p3 * loc_mult, 0.01, 0.58))
            return 3.0 * p_make

        # 2-point shot: distinguish restricted area rim finishes vs paint floaters vs mid-range
        base_p2 = float(np.interp(d_clamped, DEF_DIST_ANCHORS, prof.fg2_curve))
        if d_rim <= 4.5:
            # Restricted area finishing: huge value if unprotected, strong rim-protector penalty if contested
            rim_open = 0.75 + 0.08 * (prof.open_2pt_pct - 0.58)
            rim_contested = 0.44 + 0.25 * (base_p2 - 0.45)
            alpha = float(np.clip((d_clamped - 1.5) / 4.0, 0.0, 1.0))
            p_make = float(np.clip((1.0 - alpha) * rim_contested + alpha * rim_open, 0.30, 0.80))
        elif d_rim <= 11.0:
            # Short paint / floater zone smoothly blends from restricted area to baseline 2PT%
            u = (d_rim - 4.5) / 6.5
            loc_mult = 1.08 * (1.0 - u) + 0.94 * u
            p_make = float(np.clip(base_p2 * loc_mult, 0.22, 0.70))
        else:
            # Mid-range (11..23.75 ft): lower efficiency than rim or open 3s
            u = min(1.0, (d_rim - 11.0) / 12.75)
            loc_mult = 0.94 * (1.0 - u) + 0.78 * u
            p_make = float(np.clip(base_p2 * loc_mult, 0.18, 0.58))
        return 2.0 * p_make

    def compute_court_heatmap(
        self,
        player_id: int,
        closest_def_dist: float = 6.5,
        grid_nx: int = 48,
        grid_ny: int = 51,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute a right-half-court EPV grid `(xs, ys, ep_grid)` for plotting gravity heatmaps."""
        xs = np.linspace(47.0, 94.0, grid_nx, dtype=np.float32)
        ys = np.linspace(0.0, 50.0, grid_ny, dtype=np.float32)
        grid = np.zeros((grid_ny, grid_nx), dtype=np.float32)
        for iy, y in enumerate(ys):
            for ix, x in enumerate(xs):
                grid[iy, ix] = self.shot_expected_points_single(
                    player_id=player_id,
                    xy=np.array([x, y], dtype=np.float32),
                    closest_def_dist=closest_def_dist,
                )
        return xs, ys, grid

    def evaluate_state(
        self,
        off_pos: np.ndarray,
        def_pos: np.ndarray,
        ball_pos: np.ndarray,
        off_ids: Sequence[int],
        shot_clock: float = 14.0,
        ball_handler_idx: Optional[int] = None,
    ) -> EPVBreakdown:
        """Evaluate full Court-Wide EPV and decomposed per-player threats for one 5v5 frame."""
        off_pos = np.asarray(off_pos, dtype=np.float32)
        def_pos = np.asarray(def_pos, dtype=np.float32)
        ball_xy = np.asarray(ball_pos[:2], dtype=np.float32)

        # Pairwise offense-defense distances: (5, 5)
        diff = off_pos[:, None, :] - def_pos[None, :, :]
        dist_mat = np.linalg.norm(diff, axis=-1)
        closest_def_dist = np.min(dist_mat, axis=1).astype(np.float32)

        if ball_handler_idx is None:
            bh_idx = int(np.argmin(np.linalg.norm(off_pos - ball_xy[None, :], axis=-1)))
        else:
            bh_idx = int(ball_handler_idx)

        is_3 = is_three_point_location(off_pos)
        shot_ep = np.zeros(5, dtype=np.float32)
        catch_shot_ep = np.zeros(5, dtype=np.float32)
        pass_probs = np.ones(5, dtype=np.float32)

        bh_pos = off_pos[bh_idx]
        for j in range(5):
            pid = int(off_ids[j])
            shot_ep[j] = self.shot_expected_points_single(pid, off_pos[j], float(closest_def_dist[j]))
            if j == bh_idx:
                pass_probs[j] = 1.0
                catch_shot_ep[j] = shot_ep[j]
            else:
                pass_dist = float(np.linalg.norm(off_pos[j] - bh_pos))
                lane_clear = _segment_point_clearance(bh_pos, off_pos[j], def_pos, t_min=0.14, t_max=0.86)
                # Combine lane obstruction + mild long-pass risk
                p_lane = float(_sigmoid((lane_clear - 2.6) / 1.05))
                p_dist = float(np.exp(-max(0.0, pass_dist - 24.0) / 38.0))
                pass_probs[j] = float(np.clip(p_lane * p_dist, 0.05, 0.98))

                # Defenders recover ~0.10 ft per ft of pass distance during ball flight
                eff_dist_on_catch = max(0.75, float(closest_def_dist[j]) - 0.095 * pass_dist)
                catch_shot_ep[j] = self.shot_expected_points_single(pid, off_pos[j], eff_dist_on_catch)

        # Ball-handler downhill drive threat toward the rim
        bh_rim_dist = float(np.linalg.norm(bh_pos - RIGHT_HOOP))
        if 4.5 < bh_rim_dist <= 27.0:
            drive_clear = _segment_point_clearance(bh_pos, RIGHT_HOOP, def_pos, t_min=0.06, t_max=0.92)
            p_drive_lane = float(_sigmoid((drive_clear - 3.6) / 1.15))
            # Check rim protection near the basket (defenders within 5 ft of rim)
            rim_def_dist = float(np.min(np.linalg.norm(def_pos - RIGHT_HOOP[None, :], axis=-1)))
            rim_ep = self.shot_expected_points_single(int(off_ids[bh_idx]), RIGHT_HOOP, rim_def_dist)
            # Closer open drives are more immediately threatening than drives starting at 26 ft
            dist_factor = float(np.clip(1.08 - 0.014 * (bh_rim_dist - 6.0), 0.72, 1.05))
            drive_ep = float(np.clip(p_drive_lane * rim_ep * dist_factor, 0.0, 1.50))
        else:
            drive_ep = 0.0

        # Decomposed threat per Warrior (what the defense must respect RIGHT NOW)
        player_threats = np.zeros(5, dtype=np.float32)
        for j in range(5):
            if j == bh_idx:
                player_threats[j] = max(float(shot_ep[j]), drive_ep)
            else:
                player_threats[j] = float(pass_probs[j] * catch_shot_ep[j])

        # Aggregate court-wide EPV: softmax-weighted expected value over the 5 live offensive options
        # Calibrated so NBA-average contested actions sit ~0.95-1.15 and blown coverages jump to 1.35-1.55
        logits = self.softmax_beta * player_threats
        logits = logits - float(np.max(logits))
        weights = np.exp(logits)
        weights /= float(np.sum(weights))
        epv_raw = float(np.sum(weights * player_threats))

        # Late-clock pressure (< 3.5s forces lower-quality bailout if no open option exists)
        if shot_clock < 3.5:
            clock_mult = 0.86 + 0.14 * (max(0.0, float(shot_clock)) / 3.5)
            epv_total = epv_raw * clock_mult
        else:
            epv_total = epv_raw

        return EPVBreakdown(
            epv_total=float(np.clip(epv_total, 0.0, 1.65)),
            player_threats=player_threats,
            shot_ep=shot_ep,
            catch_shot_ep=catch_shot_ep,
            pass_probs=pass_probs,
            drive_ep=float(drive_ep),
            ball_handler_idx=bh_idx,
            closest_def_dist=closest_def_dist,
            is_three=is_3,
        )
