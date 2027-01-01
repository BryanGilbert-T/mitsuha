"""Parse real 2015-16 SportVU Golden State Warriors half-court possessions.

Supports two real data sources seamlessly:
1. Direct 2015-16 Warriors SportVU `.7z` game archives from the public NBA
   tracking mirrors (`sealneaward/nba-movement-data` with automatic fallback to
   `linouk23/NBA-Player-Movements`) — downloads ONLY Golden State Warriors
   games (~6 MB compressed each; all 42 publicly available 73-9 season games)
   without relying on legacy Hugging Face dataset loading scripts (removed in
   `datasets>=4.0`).
2. Local raw SportVU `.json` or `.7z` files already cached on disk / Google Drive.

Every extracted possession is normalized into a clean canonical format:
- Warriors ALWAYS attack the RIGHT basket at (88.75, 25.0) on the 94x50 ft court.
- Filtered to contiguous live-clock half-court segments (no dead-ball / tip-off /
  free-throw pauses or cross-possession shot-clock resets).
- Downsampled from 25 Hz -> 5 Hz (`dt = 0.2s`) with Savitzky-Golay velocity smoothing.
- Stored as compact arrays:
    off_pos: (T, 5, 2)  Warriors x, y
    off_vel: (T, 5, 2)  Warriors vx, vy
    def_pos: (T, 5, 2)  Real opposing NBA defenders x, y
    def_vel: (T, 5, 2)  Real opposing NBA defenders vx, vy
    ball_pos: (T, 3)    Ball x, y, z
    shot_clock: (T,)    Remaining shot clock (seconds)
    game_clock: (T,)    Remaining quarter clock (seconds)
    off_ids: (5,)       Warriors player IDs
    def_ids: (5,)       Defender player IDs
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import requests
from scipy.signal import savgol_filter

GSW_TEAM_ID = 1610612744
COURT_LEN = 94.0
COURT_WID = 50.0
HALF_X = 47.0
RIGHT_HOOP = np.array([88.75, 25.0], dtype=np.float32)
LEFT_HOOP = np.array([5.25, 25.0], dtype=np.float32)

# All 42 publicly archived 2015-16 (73-9) Golden State Warriors SportVU games
# in chronological order (Oct 27, 2015 Opening Night through Jan 22, 2016).
# Embedding the verified manifest avoids GitHub REST API rate limits on shared
# Google Colab IPs while downloading directly from raw.githubusercontent.com.
GSW_2015_16_ARCHIVES: Tuple[str, ...] = (
    "10.27.2015.NOP.at.GSW.7z",
    "10.31.2015.GSW.at.NOP.7z",
    "11.02.2015.MEM.at.GSW.7z",
    "11.04.2015.LAC.at.GSW.7z",
    "11.06.2015.DEN.at.GSW.7z",
    "11.07.2015.GSW.at.SAC.7z",
    "11.09.2015.DET.at.GSW.7z",
    "11.11.2015.GSW.at.MEM.7z",
    "11.12.2015.GSW.at.MIN.7z",
    "11.14.2015.BKN.at.GSW.7z",
    "11.17.2015.TOR.at.GSW.7z",
    "11.19.2015.GSW.at.LAC.7z",
    "11.20.2015.CHI.at.GSW.7z",
    "11.22.2015.GSW.at.DEN.7z",
    "11.24.2015.LAL.at.GSW.7z",
    "11.27.2015.GSW.at.PHX.7z",
    "11.28.2015.SAC.at.GSW.7z",
    "11.30.2015.GSW.at.UTA.7z",
    "12.02.2015.GSW.at.CHA.7z",
    "12.05.2015.GSW.at.TOR.7z",
    "12.06.2015.GSW.at.BKN.7z",
    "12.08.2015.GSW.at.IND.7z",
    "12.11.2015.GSW.at.BOS.7z",
    "12.12.2015.GSW.at.MIL.7z",
    "12.16.2015.PHX.at.GSW.7z",
    "12.18.2015.MIL.at.GSW.7z",
    "12.23.2015.UTA.at.GSW.7z",
    "12.25.2015.CLE.at.GSW.7z",
    "12.28.2015.SAC.at.GSW.7z",
    "12.30.2015.GSW.at.DAL.7z",
    "12.31.2015.GSW.at.HOU.7z",
    "01.02.2016.DEN.at.GSW.7z",
    "01.04.2016.CHA.at.GSW.7z",
    "01.05.2016.GSW.at.LAL.7z",
    "01.08.2016.GSW.at.POR.7z",
    "01.09.2016.GSW.at.SAC.7z",
    "01.11.2016.MIA.at.GSW.7z",
    "01.13.2016.GSW.at.DEN.7z",
    "01.14.2016.LAL.at.GSW.7z",
    "01.18.2016.GSW.at.CLE.7z",
    "01.20.2016.GSW.at.CHI.7z",
    "01.22.2016.IND.at.GSW.7z",
)

# Public mirrors hosting the identical 2015-16 raw SportVU .7z game logs
SPORTVU_MIRRORS: Tuple[str, ...] = (
    "https://raw.githubusercontent.com/sealneaward/nba-movement-data/master/data/{filename}",
    "https://raw.githubusercontent.com/linouk23/NBA-Player-Movements/master/data/2016.NBA.Raw.SportVU.Game.Logs/{linouk_filename}",
)

# One archive in linouk23 has a prefixed filename; map cleanly for fallback mirror
_LINOUK_FILENAME_OVERRIDES: Dict[str, str] = {
    "12.05.2015.GSW.at.TOR.7z": "2016.NBA.Raw.SportVU.Game.Logs12.05.2015.GSW.at.TOR.7z",
}


@dataclass
class HalfCourtPossession:
    """Canonical 5 Hz Golden State Warriors half-court offensive possession."""

    possession_id: str
    game_id: str
    event_id: str
    quarter: int
    off_pos: np.ndarray      # (T, 5, 2) float32
    off_vel: np.ndarray      # (T, 5, 2) float32
    def_pos: np.ndarray      # (T, 5, 2) float32
    def_vel: np.ndarray      # (T, 5, 2) float32
    ball_pos: np.ndarray     # (T, 3)    float32
    shot_clock: np.ndarray   # (T,)      float32
    game_clock: np.ndarray   # (T,)      float32
    off_ids: np.ndarray      # (5,)      int64
    def_ids: np.ndarray      # (5,)      int64
    player_names: Dict[int, str]
    player_jerseys: Dict[int, str]
    dt: float = 0.2

    @property
    def num_frames(self) -> int:
        return int(self.off_pos.shape[0])

    @property
    def duration_sec(self) -> float:
        return self.num_frames * self.dt


def compute_smoothed_velocity(pos: np.ndarray, dt: float = 0.2) -> np.ndarray:
    """Compute smooth (vx, vy) from (T, N, 2) positions using Savitzky-Golay."""
    t_steps = pos.shape[0]
    if t_steps < 2:
        return np.zeros_like(pos, dtype=np.float32)

    if t_steps >= 5:
        win = min(5, t_steps if t_steps % 2 == 1 else t_steps - 1)
        vel = savgol_filter(pos, window_length=win, polyorder=2, deriv=1, delta=dt, axis=0)
    else:
        vel = np.gradient(pos, dt, axis=0)
    # Clip extreme optical tracking glitches (> 32 ft/s is physically impossible in NBA)
    speed = np.linalg.norm(vel, axis=-1, keepdims=True)
    scale = np.minimum(1.0, 32.0 / np.maximum(speed, 1e-6))
    return (vel * scale).astype(np.float32)


def mirror_to_right_halfcourt(
    off_pos: np.ndarray,
    def_pos: np.ndarray,
    ball_pos: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Mirror coordinates horizontally & vertically if offense attacks the left hoop."""
    mean_off_x = float(np.median(off_pos[:, :, 0]))
    flipped = mean_off_x < HALF_X
    if not flipped:
        return off_pos, def_pos, ball_pos, False

    off_m = off_pos.copy()
    def_m = def_pos.copy()
    ball_m = ball_pos.copy()

    # 180-degree court rotation preserves left/right handedness & corner geometry
    off_m[:, :, 0] = COURT_LEN - off_m[:, :, 0]
    off_m[:, :, 1] = COURT_WID - off_m[:, :, 1]
    def_m[:, :, 0] = COURT_LEN - def_m[:, :, 0]
    def_m[:, :, 1] = COURT_WID - def_m[:, :, 1]
    ball_m[:, 0] = COURT_LEN - ball_m[:, 0]
    ball_m[:, 1] = COURT_WID - ball_m[:, 1]
    return off_m, def_m, ball_m, True


def _extract_roster_maps(team_blob: Dict[str, Any]) -> Tuple[Dict[int, str], Dict[int, str]]:
    names: Dict[int, str] = {}
    jerseys: Dict[int, str] = {}
    if not isinstance(team_blob, dict):
        return names, jerseys
    for p in team_blob.get("players", []) or []:
        pid = int(p.get("playerid", p.get("player_id", -1)))
        if pid < 0:
            continue
        first = p.get("firstname", "")
        last = p.get("lastname", "")
        names[pid] = f"{first} {last}".strip() or str(pid)
        jerseys[pid] = str(p.get("jersey", ""))
    return names, jerseys


def _unpack_moment(
    moment: Any,
    target_team_id: int,
) -> Optional[Tuple[int, float, Optional[float], Tuple[float, float, float], Dict[int, Tuple[float, float]], Dict[int, Tuple[float, float]]]]:
    """Normalize either a raw SportVU list moment or a HF dict moment."""
    ball_row: Optional[Tuple[float, float, float]] = None
    off_dict: Dict[int, Tuple[float, float]] = {}
    def_dict: Dict[int, Tuple[float, float]] = {}

    if isinstance(moment, dict):
        quarter = int(moment.get("quarter", 1))
        g_clk = float(moment.get("game_clock", 0.0) or 0.0)
        s_raw = moment.get("shot_clock")
        s_clk = float(s_raw) if s_raw is not None else None
        bc = moment.get("ball_coordinates")
        if not bc:
            return None
        ball_row = (float(bc["x"]), float(bc["y"]), float(bc.get("z", 0.0)))
        for row in moment.get("player_coordinates") or []:
            tid = int(row["teamid"])
            pid = int(row["playerid"])
            xy = (float(row["x"]), float(row["y"]))
            if tid == target_team_id:
                off_dict[pid] = xy
            elif tid != -1:
                def_dict[pid] = xy
        return quarter, g_clk, s_clk, ball_row, off_dict, def_dict

    if not isinstance(moment, (list, tuple)) or len(moment) < 6:
        return None
    quarter, _ts, g_raw, s_raw, _ev, coords = (
        moment[0],
        moment[1],
        moment[2],
        moment[3],
        moment[4],
        moment[5],
    )
    if not coords or len(coords) < 11:
        return None

    for row in coords:
        tid, pid, x, y, z = int(row[0]), int(row[1]), float(row[2]), float(row[3]), float(row[4])
        if tid == -1:
            ball_row = (x, y, z)
        elif tid == target_team_id:
            off_dict[pid] = (x, y)
        else:
            def_dict[pid] = (x, y)

    if ball_row is None:
        return None
    g_clk = float(g_raw) if g_raw is not None else 0.0
    s_clk = float(s_raw) if s_raw is not None else None
    return int(quarter), g_clk, s_clk, ball_row, off_dict, def_dict


def _select_best_live_halfcourt_segment(
    off_pos: np.ndarray,
    def_pos: np.ndarray,
    ball_pos: np.ndarray,
    g_clk_arr: np.ndarray,
    s_clk_arr: np.ndarray,
    s_clk_valid: np.ndarray,
    quarters: np.ndarray,
    min_frames: int,
    max_frames: int,
    dt: float,
) -> Optional[Tuple[int, int]]:
    """Find the longest clean, live-clock, half-court offensive segment."""
    n = off_pos.shape[0]
    if n < min_frames:
        return None

    in_halfcourt = (ball_pos[:, 0] >= 45.0) & (np.sum(off_pos[:, :, 0] >= 45.0, axis=1) >= 4)

    # Identify live-clock frames (exclude dead-ball tip-offs, timeouts, and free throws)
    tick = np.zeros(n, dtype=bool)
    if n >= 2:
        step_dec = (g_clk_arr[:-1] - g_clk_arr[1:]) > 0.01
        tick[:-1] |= step_dec
        tick[1:] |= step_dec

    valid = in_halfcourt & tick

    # Break runs at invalid frames, quarter changes, or shot-clock resets (> 3s jump up)
    runs: List[Tuple[int, int]] = []
    start: Optional[int] = None
    for i in range(n):
        if not valid[i]:
            if start is not None:
                runs.append((start, i))
                start = None
            continue
        if start is not None:
            quarter_changed = quarters[i] != quarters[i - 1]
            sc_reset = bool(s_clk_valid[i] and (s_clk_arr[i] - s_clk_arr[i - 1] > 3.0))
            if quarter_changed or sc_reset:
                runs.append((start, i))
                start = i
        else:
            start = i
    if start is not None:
        runs.append((start, n))

    best_seg: Optional[Tuple[int, int]] = None
    best_len = 0
    for s_idx, e_idx in runs:
        e_capped = min(e_idx, s_idx + max_frames)
        seg_len = e_capped - s_idx
        if seg_len < min_frames:
            continue

        # Ensure game clock genuinely progressed (not sporadic single-tick jitter)
        elapsed_gc = float(g_clk_arr[s_idx] - g_clk_arr[e_capped - 1])
        if elapsed_gc < 0.6 * (seg_len - 1) * dt:
            continue

        # Ensure the ball meaningfully entered the attacking half-court
        if float(np.max(ball_pos[s_idx:e_capped, 0])) < 60.0:
            continue

        # Verify Warriors hold offensive control on this specific half-court run
        seg_off = off_pos[s_idx:e_capped]
        seg_def = def_pos[s_idx:e_capped]
        seg_ball = ball_pos[s_idx:e_capped, :2]
        off_ball_dist = np.min(np.linalg.norm(seg_off - seg_ball[:, None, :], axis=-1), axis=-1)
        def_ball_dist = np.min(np.linalg.norm(seg_def - seg_ball[:, None, :], axis=-1), axis=-1)
        gsw_control_ratio = float(np.mean(off_ball_dist <= def_ball_dist + 1.0))
        if gsw_control_ratio < 0.55:
            continue

        if seg_len > best_len:
            best_len = seg_len
            best_seg = (s_idx, e_capped)

    return best_seg


def parse_sportvu_event(
    event: Dict[str, Any],
    game_id: str,
    target_team_id: int = GSW_TEAM_ID,
    raw_hz: int = 25,
    target_hz: int = 5,
    min_duration_sec: float = 3.0,
    max_duration_sec: float = 20.0,
) -> Optional[HalfCourtPossession]:
    """Parse a single SportVU event dict into a clean 5 Hz GSW half-court possession."""
    home = event.get("home", {}) or {}
    visitor = event.get("visitor", {}) or {}
    home_id = int(home.get("teamid", -1))
    visitor_id = int(visitor.get("teamid", -1))

    if target_team_id not in (home_id, visitor_id):
        return None

    moments = event.get("moments", [])
    if not moments:
        return None

    stride = max(1, raw_hz // target_hz)
    sampled = moments[::stride]

    off_frames: List[np.ndarray] = []
    def_frames: List[np.ndarray] = []
    ball_frames: List[np.ndarray] = []
    shot_clocks: List[float] = []
    shot_clock_valid: List[bool] = []
    game_clocks: List[float] = []
    quarters: List[int] = []

    ref_off_ids: Optional[Tuple[int, ...]] = None
    ref_def_ids: Optional[Tuple[int, ...]] = None
    last_s_clk: Optional[float] = None

    for m in sampled:
        unpacked = _unpack_moment(m, target_team_id=target_team_id)
        if unpacked is None:
            continue
        quarter, g_clk, s_clk, ball_row, off_dict, def_dict = unpacked

        if len(off_dict) != 5 or len(def_dict) != 5:
            continue

        cur_off_ids = tuple(sorted(off_dict.keys()))
        cur_def_ids = tuple(sorted(def_dict.keys()))
        if ref_off_ids is None:
            ref_off_ids = cur_off_ids
            ref_def_ids = cur_def_ids
        elif cur_off_ids != ref_off_ids or cur_def_ids != ref_def_ids:
            # Lineup substitution mid-event; stop clean segment here
            break

        off_frames.append(np.array([off_dict[pid] for pid in ref_off_ids], dtype=np.float32))
        def_frames.append(np.array([def_dict[pid] for pid in ref_def_ids], dtype=np.float32))
        ball_frames.append(np.array(ball_row, dtype=np.float32))
        if s_clk is not None:
            last_s_clk = s_clk
            shot_clocks.append(s_clk)
            shot_clock_valid.append(True)
        else:
            fallback_sc = last_s_clk if last_s_clk is not None else min(24.0, g_clk)
            shot_clocks.append(fallback_sc)
            shot_clock_valid.append(False)
        game_clocks.append(g_clk)
        quarters.append(quarter)

    min_frames = int(min_duration_sec * target_hz)
    if len(off_frames) < min_frames or ref_off_ids is None or ref_def_ids is None:
        return None

    off_pos = np.stack(off_frames, axis=0)
    def_pos = np.stack(def_frames, axis=0)
    ball_pos = np.stack(ball_frames, axis=0)
    s_clk_arr = np.array(shot_clocks, dtype=np.float32)
    s_clk_valid_arr = np.array(shot_clock_valid, dtype=bool)
    g_clk_arr = np.array(game_clocks, dtype=np.float32)
    quarters_arr = np.array(quarters, dtype=np.int32)

    # Mirror so Warriors attack the RIGHT hoop at (88.75, 25.0)
    off_pos, def_pos, ball_pos, _ = mirror_to_right_halfcourt(off_pos, def_pos, ball_pos)

    dt = 1.0 / float(target_hz)
    max_frames = int(max_duration_sec * target_hz)
    best_seg = _select_best_live_halfcourt_segment(
        off_pos=off_pos,
        def_pos=def_pos,
        ball_pos=ball_pos,
        g_clk_arr=g_clk_arr,
        s_clk_arr=s_clk_arr,
        s_clk_valid=s_clk_valid_arr,
        quarters=quarters_arr,
        min_frames=min_frames,
        max_frames=max_frames,
        dt=dt,
    )
    if best_seg is None:
        return None

    start_i, end_i = best_seg
    off_pos = off_pos[start_i:end_i]
    def_pos = def_pos[start_i:end_i]
    ball_pos = ball_pos[start_i:end_i]
    s_clk_arr = s_clk_arr[start_i:end_i]
    g_clk_arr = g_clk_arr[start_i:end_i]

    off_vel = compute_smoothed_velocity(off_pos, dt=dt)
    def_vel = compute_smoothed_velocity(def_pos, dt=dt)

    names_h, jerseys_h = _extract_roster_maps(home)
    names_v, jerseys_v = _extract_roster_maps(visitor)
    names = {**names_h, **names_v}
    jerseys = {**jerseys_h, **jerseys_v}

    event_info = event.get("event_info") if isinstance(event.get("event_info"), dict) else {}
    event_id = str(event.get("eventId", event.get("eventid", event_info.get("id", "0"))))
    return HalfCourtPossession(
        possession_id=f"{game_id}_{event_id}",
        game_id=str(game_id),
        event_id=event_id,
        quarter=int(quarters_arr[start_i]),
        off_pos=off_pos,
        off_vel=off_vel,
        def_pos=def_pos,
        def_vel=def_vel,
        ball_pos=ball_pos,
        shot_clock=s_clk_arr,
        game_clock=g_clk_arr,
        off_ids=np.array(ref_off_ids, dtype=np.int64),
        def_ids=np.array(ref_def_ids, dtype=np.int64),
        player_names=names,
        player_jerseys=jerseys,
        dt=dt,
    )


def _overlaps_existing(
    poss: HalfCourtPossession,
    seen_spans: List[Tuple[int, float, float]],
    overlap_threshold: float = 0.5,
) -> bool:
    """Return True if `poss` heavily overlaps an already-extracted game-clock span."""
    hi = float(poss.game_clock[0])
    lo = float(poss.game_clock[-1])
    span = max(hi - lo, 1e-3)
    for q, prev_hi, prev_lo in seen_spans:
        if q != poss.quarter:
            continue
        inter = max(0.0, min(hi, prev_hi) - max(lo, prev_lo))
        if inter / span >= overlap_threshold:
            return True
    return False


def parse_sportvu_json_file(
    json_path: Path,
    target_team_id: int = GSW_TEAM_ID,
    target_hz: int = 5,
    max_possessions: Optional[int] = None,
) -> List[HalfCourtPossession]:
    """Parse all Warriors half-court possessions from a raw SportVU game JSON file."""
    with Path(json_path).open("r", encoding="utf-8") as f:
        game = json.load(f)

    game_id = str(game.get("gameid", Path(json_path).stem))
    possessions: List[HalfCourtPossession] = []
    seen_spans: List[Tuple[int, float, float]] = []

    for ev in game.get("events", []):
        poss = parse_sportvu_event(ev, game_id=game_id, target_team_id=target_team_id, target_hz=target_hz)
        if poss is None:
            continue
        if _overlaps_existing(poss, seen_spans):
            continue
        seen_spans.append((poss.quarter, float(poss.game_clock[0]), float(poss.game_clock[-1])))
        possessions.append(poss)
        if max_possessions is not None and len(possessions) >= max_possessions:
            break

    return possessions


def extract_7z_archive(archive_path: Path, extract_dir: Path) -> Path:
    """Extract a SportVU `.7z` archive and return the extracted `.json` file path."""
    archive_path = Path(archive_path)
    extract_dir = Path(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)

    extracted_ok = False
    try:
        import py7zr

        with py7zr.SevenZipFile(archive_path, mode="r") as zf:
            zf.extractall(path=extract_dir)
        extracted_ok = True
    except ImportError:
        pass

    if not extracted_ok:
        seven_zip = shutil.which("7z") or shutil.which("7za")
        if seven_zip:
            subprocess.run(
                [seven_zip, "x", "-y", f"-o{extract_dir}", str(archive_path)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            extracted_ok = True

    if not extracted_ok:
        tar_bin = shutil.which("tar")
        if tar_bin:
            proc = subprocess.run(
                [tar_bin, "-xf", str(archive_path), "-C", str(extract_dir)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            if proc.returncode == 0:
                extracted_ok = True

    if not extracted_ok:
        raise RuntimeError(
            "Unable to extract `.7z` archive: install `py7zr` (`pip install py7zr`) "
            "or ensure `7z` is on PATH."
        )

    json_files = sorted(extract_dir.rglob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"No .json tracking file found inside {archive_path}")
    return json_files[0]


def parse_sportvu_7z_file(
    archive_path: Path,
    target_team_id: int = GSW_TEAM_ID,
    target_hz: int = 5,
    max_possessions: Optional[int] = None,
) -> List[HalfCourtPossession]:
    """Extract a local SportVU `.7z` file into a temp directory and parse its possessions."""
    with tempfile.TemporaryDirectory(prefix="mitsuha_svu_") as tmp_dir:
        json_path = extract_7z_archive(Path(archive_path), Path(tmp_dir))
        return parse_sportvu_json_file(
            json_path,
            target_team_id=target_team_id,
            target_hz=target_hz,
            max_possessions=max_possessions,
        )


def build_sportvu_mirror_urls(archive_name: str) -> List[str]:
    """Return ordered raw download URLs for a 2015-16 GSW SportVU archive."""
    linouk_name = _LINOUK_FILENAME_OVERRIDES.get(archive_name, archive_name)
    return [
        template.format(filename=archive_name, linouk_filename=linouk_name)
        for template in SPORTVU_MIRRORS
    ]


def _download_archive(archive_name: str, dest_path: Path, timeout: int = 60) -> Path:
    """Download one `.7z` archive from public GitHub SportVU mirrors with fallback."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 100_000:
        print(f"[cache] Reusing {archive_name} ({dest_path.stat().st_size / 1e6:.1f} MB)")
        return dest_path

    last_err: Optional[Exception] = None
    tmp_path = dest_path.with_suffix(".7z.part")
    for url in build_sportvu_mirror_urls(archive_name):
        try:
            with requests.get(url, stream=True, timeout=timeout) as resp:
                resp.raise_for_status()
                with tmp_path.open("wb") as fp:
                    for chunk in resp.iter_content(chunk_size=1 << 16):
                        if chunk:
                            fp.write(chunk)
            if tmp_path.stat().st_size < 100_000:
                raise RuntimeError(f"Downloaded file too small ({tmp_path.stat().st_size} B) from {url}")
            tmp_path.replace(dest_path)
            print(f"[ok] Downloaded {archive_name} ({dest_path.stat().st_size / 1e6:.1f} MB)")
            return dest_path
        except Exception as exc:
            last_err = exc
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            print(f"[warn] Mirror failed for {archive_name}: {exc}")

    raise RuntimeError(f"Failed to download {archive_name} from all mirrors: {last_err}")


def download_warriors_sportvu_games(
    max_games: int = 3,
    max_possessions: int = 150,
    target_team_id: int = GSW_TEAM_ID,
    target_hz: int = 5,
    cache_dir: Optional[Path] = None,
    archive_names: Optional[Sequence[str]] = None,
) -> List[HalfCourtPossession]:
    """Download and parse real 2015-16 Warriors SportVU games directly from public mirrors.

    Downloads ONLY Golden State Warriors `.7z` game archives (~6 MB each), extracts the
    underlying 25 Hz SportVU JSON, and parses clean 5 Hz right-basket half-court possessions.
    """
    selected = list(archive_names) if archive_names is not None else list(GSW_2015_16_ARCHIVES)
    selected = selected[: max(1, int(max_games))]

    work_cache = Path(cache_dir) if cache_dir is not None else Path(tempfile.gettempdir()) / "mitsuha_sportvu_cache"
    work_cache.mkdir(parents=True, exist_ok=True)

    possessions: List[HalfCourtPossession] = []
    for idx, archive_name in enumerate(selected, start=1):
        if len(possessions) >= max_possessions:
            break
        remaining = max_possessions - len(possessions)
        print(f"[info] Fetching Warriors game {idx}/{len(selected)}: {archive_name}...")
        local_7z = _download_archive(archive_name, work_cache / archive_name)
        game_poss = parse_sportvu_7z_file(
            local_7z,
            target_team_id=target_team_id,
            target_hz=target_hz,
            max_possessions=remaining,
        )
        print(f"[ok]   Parsed {len(game_poss)} live half-court Warriors possessions from {archive_name}")
        possessions.extend(game_poss)

    return possessions


def stream_warriors_from_huggingface(
    hf_name: str = "dcayton/nba_tracking_data_15_16",
    config: str = "small",
    max_games: int = 5,
    max_possessions: int = 300,
    target_team_id: int = GSW_TEAM_ID,
    cache_dir: Optional[Path] = None,
) -> List[HalfCourtPossession]:
    """Load real 2015-16 Warriors SportVU possessions (backward-compatible entrypoint).

    Note: `dcayton/nba_tracking_data_15_16` relies on a legacy Hugging Face dataset
    loading script (`nba_tracking_data_15_16.py`) that `datasets>=4.0` no longer
    supports (and which itself downloaded `.7z` archives from GitHub). This helper now
    fetches the exact same upstream 2015-16 Golden State Warriors `.7z` game logs
    directly—filtering for GSW games before downloading a single byte.
    """
    print(
        f"[info] Bypassing legacy HF script '{hf_name}' (unsupported in datasets>=4.0); "
        f"fetching up to {max_games} real 2015-16 GSW SportVU archive(s) directly..."
    )
    return download_warriors_sportvu_games(
        max_games=max_games,
        max_possessions=max_possessions,
        target_team_id=target_team_id,
        cache_dir=cache_dir,
    )


def save_possessions_npz(possessions: List[HalfCourtPossession], output_path: Path) -> None:
    """Save variable-length possessions cleanly into a compressed `.npz` + `.json` index."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    arrays: Dict[str, np.ndarray] = {}
    meta: List[Dict[str, Any]] = []

    for i, p in enumerate(possessions):
        arrays[f"off_pos_{i}"] = p.off_pos
        arrays[f"off_vel_{i}"] = p.off_vel
        arrays[f"def_pos_{i}"] = p.def_pos
        arrays[f"def_vel_{i}"] = p.def_vel
        arrays[f"ball_pos_{i}"] = p.ball_pos
        arrays[f"shot_clock_{i}"] = p.shot_clock
        arrays[f"game_clock_{i}"] = p.game_clock
        arrays[f"off_ids_{i}"] = p.off_ids
        arrays[f"def_ids_{i}"] = p.def_ids
        meta.append(
            {
                "index": i,
                "possession_id": p.possession_id,
                "game_id": p.game_id,
                "event_id": p.event_id,
                "quarter": p.quarter,
                "num_frames": p.num_frames,
                "dt": p.dt,
                "player_names": {str(k): v for k, v in p.player_names.items()},
                "player_jerseys": {str(k): v for k, v in p.player_jerseys.items()},
            }
        )

    np.savez_compressed(output_path, **arrays)
    meta_path = output_path.with_suffix(".meta.json")
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[ok] Saved {len(possessions)} possessions -> {output_path} (+ {meta_path.name})")


def load_possessions_npz(npz_path: Path) -> List[HalfCourtPossession]:
    """Load possessions saved by `save_possessions_npz`."""
    npz_path = Path(npz_path)
    meta_path = npz_path.with_suffix(".meta.json")
    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    data = np.load(npz_path)
    possessions: List[HalfCourtPossession] = []
    for m in meta:
        i = m["index"]
        possessions.append(
            HalfCourtPossession(
                possession_id=m["possession_id"],
                game_id=m["game_id"],
                event_id=m["event_id"],
                quarter=int(m["quarter"]),
                off_pos=data[f"off_pos_{i}"],
                off_vel=data[f"off_vel_{i}"],
                def_pos=data[f"def_pos_{i}"],
                def_vel=data[f"def_vel_{i}"],
                ball_pos=data[f"ball_pos_{i}"],
                shot_clock=data[f"shot_clock_{i}"],
                game_clock=data[f"game_clock_{i}"],
                off_ids=data[f"off_ids_{i}"],
                def_ids=data[f"def_ids_{i}"],
                player_names={int(k): v for k, v in m["player_names"].items()},
                player_jerseys={int(k): v for k, v in m["player_jerseys"].items()},
                dt=float(m["dt"]),
            )
        )
    return possessions


def generate_sample_warriors_play(num_frames: int = 40, dt: float = 0.2) -> HalfCourtPossession:
    """Create a realistic synthetic 2015-16 Warriors 'Split-Cut Curry 3' play for tests/demos."""
    t = np.linspace(0.0, 1.0, num_frames, dtype=np.float32)

    # 5 Warriors: Curry (#30), Klay (#11), Draymond (#23), Barnes (#40), Iguodala (#9)
    off_pos = np.zeros((num_frames, 5, 2), dtype=np.float32)
    # Curry: top wing -> curls around Draymond screen -> pops to left-wing 3PT line (67, 36)
    off_pos[:, 0, 0] = 60.0 + 7.5 * np.sin(np.pi * t * 0.85)
    off_pos[:, 0, 1] = 26.0 + 11.0 * t
    # Klay: right corner -> lifts to right wing
    off_pos[:, 1, 0] = 86.0 - 15.0 * t
    off_pos[:, 1, 1] = 4.0 + 6.0 * t
    # Draymond: high-post hub sets screen near (71, 31) then short-rolls
    off_pos[:, 2, 0] = 71.0 + 4.0 * np.maximum(0.0, t - 0.5)
    off_pos[:, 2, 1] = 31.0 - 6.0 * np.maximum(0.0, t - 0.5)
    # Barnes: weak-side left corner spacer
    off_pos[:, 3, 0] = 87.0 - 1.0 * t
    off_pos[:, 3, 1] = 46.5 - 0.5 * t
    # Iguodala: dunker spot cut
    off_pos[:, 4, 0] = 83.0 + 2.0 * np.sin(np.pi * t)
    off_pos[:, 4, 1] = 17.0 + 3.0 * t

    # Real opposing defenders trailing slightly behind Curry's screen
    def_pos = np.zeros((num_frames, 5, 2), dtype=np.float32)
    def_pos[:, 0, 0] = off_pos[:, 0, 0] + 3.2 + 2.5 * np.sin(np.pi * t)  # caught on screen!
    def_pos[:, 0, 1] = off_pos[:, 0, 1] - 2.2
    def_pos[:, 1, 0] = off_pos[:, 1, 0] + 1.5
    def_pos[:, 1, 1] = off_pos[:, 1, 1] + 2.5
    def_pos[:, 2, 0] = off_pos[:, 2, 0] + 4.5  # drop coverage
    def_pos[:, 2, 1] = off_pos[:, 2, 1] - 2.5
    def_pos[:, 3, 0] = off_pos[:, 3, 0] - 2.0
    def_pos[:, 3, 1] = off_pos[:, 3, 1] - 5.0
    def_pos[:, 4, 0] = off_pos[:, 4, 0] + 1.5
    def_pos[:, 4, 1] = off_pos[:, 4, 1] + 2.0

    # Ball: Draymond -> handoff/pass to Curry -> Curry high-arc 3PT shot toward right hoop!
    ball_pos = np.zeros((num_frames, 3), dtype=np.float32)
    pass_frame = int(num_frames * 0.40)
    shot_frame = int(num_frames * 0.72)

    for i in range(num_frames):
        if i < pass_frame:
            ball_pos[i, :2] = off_pos[i, 2]
            ball_pos[i, 2] = 4.2 + 0.6 * np.sin(i * 0.8)
        elif i < shot_frame:
            alpha = min(1.0, (i - pass_frame) / 4.0)
            ball_pos[i, :2] = (1.0 - alpha) * off_pos[i, 2] + alpha * off_pos[i, 0]
            ball_pos[i, 2] = 5.0 + 1.5 * np.sin(np.pi * alpha)
        else:
            u = (i - shot_frame) / max(1, num_frames - 1 - shot_frame)
            ball_pos[i, :2] = (1.0 - u) * off_pos[shot_frame, 0] + u * RIGHT_HOOP
            ball_pos[i, 2] = 7.0 + 11.5 * np.sin(np.pi * u)  # high-arcing Curry 3!

    off_ids = np.array([201939, 202691, 203110, 203084, 2738], dtype=np.int64)
    def_ids = np.array([9001, 9002, 9003, 9004, 9005], dtype=np.int64)

    return HalfCourtPossession(
        possession_id="SYNTH_GSW_SPLIT_CUT",
        game_id="0021500000",
        event_id="sample_1",
        quarter=3,
        off_pos=off_pos,
        off_vel=compute_smoothed_velocity(off_pos, dt=dt),
        def_pos=def_pos,
        def_vel=compute_smoothed_velocity(def_pos, dt=dt),
        ball_pos=ball_pos,
        shot_clock=np.linspace(16.0, 16.0 - num_frames * dt, num_frames, dtype=np.float32),
        game_clock=np.linspace(412.0, 412.0 - num_frames * dt, num_frames, dtype=np.float32),
        off_ids=off_ids,
        def_ids=def_ids,
        player_names={
            201939: "Stephen Curry",
            202691: "Klay Thompson",
            203110: "Draymond Green",
            203084: "Harrison Barnes",
            2738: "Andre Iguodala",
            9001: "Def 1",
            9002: "Def 2",
            9003: "Def 3",
            9004: "Def 4",
            9005: "Def 5",
        },
        player_jerseys={
            201939: "30",
            202691: "11",
            203110: "23",
            203084: "40",
            2738: "9",
            9001: "D1",
            9002: "D2",
            9003: "D3",
            9004: "D4",
            9005: "D5",
        },
        dt=dt,
    )
