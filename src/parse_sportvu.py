"""Parse real 2015-16 SportVU Golden State Warriors half-court possessions.

Supports two real data sources seamlessly:
1. Hugging Face streaming (`dcayton/nba_tracking_data_15_16`) — filters strictly
   for Golden State Warriors games (`team_id = 1610612744`) without downloading
   the entire 600+ game archive.
2. Local raw SportVU JSON files (e.g., extracted from `sealneaward/nba-movement-data`).

Every extracted possession is normalized into a clean canonical format:
- Warriors ALWAYS attack the RIGHT basket at (88.75, 25.0) on the 94x50 ft court.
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
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
from scipy.signal import savgol_filter

GSW_TEAM_ID = 1610612744
COURT_LEN = 94.0
COURT_WID = 50.0
HALF_X = 47.0
RIGHT_HOOP = np.array([88.75, 25.0], dtype=np.float32)
LEFT_HOOP = np.array([5.25, 25.0], dtype=np.float32)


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
    # Determine attacking hoop from the median offensive team x-coordinate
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


def parse_sportvu_event(
    event: Dict[str, Any],
    game_id: str,
    target_team_id: int = GSW_TEAM_ID,
    raw_hz: int = 25,
    target_hz: int = 5,
    min_duration_sec: float = 3.0,
    max_duration_sec: float = 20.0,
) -> Optional[HalfCourtPossession]:
    """Parse a single raw SportVU event dict into a clean 5 Hz GSW half-court possession."""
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
    game_clocks: List[float] = []
    quarters: List[int] = []

    ref_off_ids: Optional[Tuple[int, ...]] = None
    ref_def_ids: Optional[Tuple[int, ...]] = None

    for m in sampled:
        if len(m) < 6:
            continue
        quarter, _ts, g_clk, s_clk, _ev, coords = m[0], m[1], m[2], m[3], m[4], m[5]
        if not coords or len(coords) < 11:
            continue

        ball_row = None
        off_dict: Dict[int, Tuple[float, float]] = {}
        def_dict: Dict[int, Tuple[float, float]] = {}

        for row in coords:
            tid, pid, x, y, z = int(row[0]), int(row[1]), float(row[2]), float(row[3]), float(row[4])
            if tid == -1:
                ball_row = (x, y, z)
            elif tid == target_team_id:
                off_dict[pid] = (x, y)
            else:
                def_dict[pid] = (x, y)

        if ball_row is None or len(off_dict) != 5 or len(def_dict) != 5:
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
        shot_clocks.append(float(s_clk) if s_clk is not None else 24.0)
        game_clocks.append(float(g_clk) if g_clk is not None else 0.0)
        quarters.append(int(quarter))

    min_frames = int(min_duration_sec * target_hz)
    if len(off_frames) < min_frames or ref_off_ids is None or ref_def_ids is None:
        return None

    off_pos = np.stack(off_frames, axis=0)
    def_pos = np.stack(def_frames, axis=0)
    ball_pos = np.stack(ball_frames, axis=0)
    s_clk_arr = np.array(shot_clocks, dtype=np.float32)
    g_clk_arr = np.array(game_clocks, dtype=np.float32)

    # Check if Warriors have offensive possession (ball is closer to Warriors than defenders
    # on a majority of frames, and team sets up in one half-court).
    off_ball_dist = np.min(np.linalg.norm(off_pos - ball_pos[:, None, :2], axis=-1), axis=-1)
    def_ball_dist = np.min(np.linalg.norm(def_pos - ball_pos[:, None, :2], axis=-1), axis=-1)
    gsw_control_ratio = float(np.mean(off_ball_dist <= def_ball_dist + 1.0))
    if gsw_control_ratio < 0.55:
        return None

    # Mirror so Warriors attack the RIGHT hoop at (88.75, 25.0)
    off_pos, def_pos, ball_pos, _ = mirror_to_right_halfcourt(off_pos, def_pos, ball_pos)

    # Trim to the contiguous half-court segment where >=4 Warriors & ball are past x=45 ft
    in_halfcourt = (ball_pos[:, 0] >= 45.0) & (np.sum(off_pos[:, :, 0] >= 45.0, axis=1) >= 4)
    idx = np.where(in_halfcourt)[0]
    if len(idx) < min_frames:
        return None

    start_i = int(idx[0])
    max_frames = int(max_duration_sec * target_hz)
    end_i = min(int(idx[-1]) + 1, start_i + max_frames)
    if (end_i - start_i) < min_frames:
        return None

    off_pos = off_pos[start_i:end_i]
    def_pos = def_pos[start_i:end_i]
    ball_pos = ball_pos[start_i:end_i]
    s_clk_arr = s_clk_arr[start_i:end_i]
    g_clk_arr = g_clk_arr[start_i:end_i]

    dt = 1.0 / float(target_hz)
    off_vel = compute_smoothed_velocity(off_pos, dt=dt)
    def_vel = compute_smoothed_velocity(def_pos, dt=dt)

    names_h, jerseys_h = _extract_roster_maps(home)
    names_v, jerseys_v = _extract_roster_maps(visitor)
    names = {**names_h, **names_v}
    jerseys = {**jerseys_h, **jerseys_v}

    event_id = str(event.get("eventId", event.get("eventid", "0")))
    return HalfCourtPossession(
        possession_id=f"{game_id}_{event_id}",
        game_id=str(game_id),
        event_id=event_id,
        quarter=quarters[start_i],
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


def parse_sportvu_json_file(
    json_path: Path,
    target_team_id: int = GSW_TEAM_ID,
    target_hz: int = 5,
) -> List[HalfCourtPossession]:
    """Parse all Warriors half-court possessions from a raw SportVU game JSON file."""
    with Path(json_path).open("r", encoding="utf-8") as f:
        game = json.load(f)

    game_id = str(game.get("gameid", Path(json_path).stem))
    possessions: List[HalfCourtPossession] = []
    seen_clocks = set()

    for ev in game.get("events", []):
        poss = parse_sportvu_event(ev, game_id=game_id, target_team_id=target_team_id, target_hz=target_hz)
        if poss is None:
            continue
        # Deduplicate overlapping SportVU event windows by (quarter, rounded start clock)
        key = (poss.quarter, round(float(poss.game_clock[0]), 0))
        if key in seen_clocks:
            continue
        seen_clocks.add(key)
        possessions.append(poss)

    return possessions


def stream_warriors_from_huggingface(
    hf_name: str = "dcayton/nba_tracking_data_15_16",
    config: str = "small",
    max_games: int = 5,
    max_possessions: int = 300,
    target_team_id: int = GSW_TEAM_ID,
) -> List[HalfCourtPossession]:
    """Stream SportVU tracking data from Hugging Face and extract Warriors possessions.

    Automatically handles nested SportVU game records and prints schema diagnostics
    if the Hugging Face mirror uses a flattened per-event format.
    """
    from datasets import load_dataset

    ds = load_dataset(hf_name, name=config, split="train", streaming=True)
    possessions: List[HalfCourtPossession] = []
    seen_games = set()
    first_keys_printed = False

    for row in ds:
        if not first_keys_printed:
            print(f"[info] HF dataset row keys: {list(row.keys())}")
            first_keys_printed = True

        game_id = str(row.get("gameid", row.get("game_id", "unknown")))

        # Case 1: Row is a full game containing an `events` list
        if "events" in row and isinstance(row["events"], list):
            events = row["events"]
        # Case 2: Row is a single event with `home`, `visitor`, `moments`
        elif "moments" in row:
            events = [row]
        else:
            continue

        # Quick team check before full parsing
        sample_ev = events[0] if events else {}
        h_id = int((sample_ev.get("home") or {}).get("teamid", -1))
        v_id = int((sample_ev.get("visitor") or {}).get("teamid", -1))
        if target_team_id not in (h_id, v_id):
            continue

        if game_id not in seen_games:
            if len(seen_games) >= max_games:
                break
            seen_games.add(game_id)
            print(f"[info] Found Warriors game {game_id} ({len(seen_games)}/{max_games})...")

        for ev in events:
            poss = parse_sportvu_event(ev, game_id=game_id, target_team_id=target_team_id)
            if poss is not None:
                possessions.append(poss)
                if len(possessions) >= max_possessions:
                    return possessions

    return possessions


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
