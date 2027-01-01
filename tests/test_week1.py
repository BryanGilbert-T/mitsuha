"""Week 1 verification tests for Mitsuha data parsing, mirroring, gravity fallback & visualization."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

# Ensure project root is importable when run directly
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.fetch_nba_stats import build_fallback_gravity_df
from src.parse_sportvu import (
    COURT_LEN,
    COURT_WID,
    GSW_TEAM_ID,
    generate_sample_warriors_play,
    load_possessions_npz,
    mirror_to_right_halfcourt,
    parse_sportvu_event,
    save_possessions_npz,
)


def test_parse_sportvu_event() -> None:
    """Verify raw 25 Hz nested SportVU JSON event parsing, mirroring & 5 Hz downsampling."""
    off_ids = [201939, 202691, 203110, 203084, 2738]
    def_ids = [101, 102, 103, 104, 105]
    moments = []
    # 100 raw frames at 25 Hz = 4.0 seconds -> 20 frames at 5 Hz, attacking LEFT hoop (x < 47)
    for k in range(100):
        t = k / 25.0
        # Ball in Curry's hands near left-wing 3PT line (attacking LEFT hoop at x=5.25)
        curry_x = 26.0 - 0.8 * t
        coords = [[-1, -1, curry_x, 25.0, 4.5]]
        for idx, pid in enumerate(off_ids):
            px = curry_x if idx == 0 else 20.0 + idx * 2.5
            py = 25.0 if idx == 0 else 8.0 + idx * 9.0
            coords.append([GSW_TEAM_ID, pid, px, py, 0.0])
        for idx, pid in enumerate(def_ids):
            # Defenders positioned between Warriors and left hoop (~3 ft off)
            dx = curry_x - 3.5 if idx == 0 else 16.5 + idx * 2.5
            dy = 25.0 if idx == 0 else 9.0 + idx * 8.5
            coords.append([1610612738, pid, dx, dy, 0.0])
        moments.append([1, 1445961835.0 + t, 600.0 - t, 18.0 - t, 1, coords])

    fake_event = {
        "eventId": "42",
        "home": {
            "teamid": GSW_TEAM_ID,
            "players": [{"playerid": pid, "firstname": "GSW", "lastname": str(pid), "jersey": str(i)} for i, pid in enumerate(off_ids)],
        },
        "visitor": {
            "teamid": 1610612738,
            "players": [{"playerid": pid, "firstname": "OPP", "lastname": str(pid), "jersey": str(i)} for i, pid in enumerate(def_ids)],
        },
        "moments": moments,
    }
    poss = parse_sportvu_event(fake_event, game_id="0021500001")
    assert poss is not None
    assert poss.num_frames == 20
    # After mirroring from left hoop -> right hoop, all Warriors should now have x > 47 ft
    assert float(np.median(poss.off_pos[:, :, 0])) > 47.0
    assert poss.off_vel.shape == (20, 5, 2)
    assert poss.def_vel.shape == (20, 5, 2)


def test_mirror_to_right_halfcourt() -> None:
    poss = generate_sample_warriors_play(num_frames=20)
    # Flip to left basket first
    left_off = poss.off_pos.copy()
    left_def = poss.def_pos.copy()
    left_ball = poss.ball_pos.copy()
    left_off[:, :, 0] = COURT_LEN - left_off[:, :, 0]
    left_off[:, :, 1] = COURT_WID - left_off[:, :, 1]
    left_def[:, :, 0] = COURT_LEN - left_def[:, :, 0]
    left_def[:, :, 1] = COURT_WID - left_def[:, :, 1]
    left_ball[:, 0] = COURT_LEN - left_ball[:, 0]
    left_ball[:, 1] = COURT_WID - left_ball[:, 1]

    restored_off, restored_def, restored_ball, flipped = mirror_to_right_halfcourt(left_off, left_def, left_ball)
    assert flipped is True
    assert np.allclose(restored_off, poss.off_pos, atol=1e-4)
    assert np.allclose(restored_def, poss.def_pos, atol=1e-4)
    assert np.allclose(restored_ball, poss.ball_pos, atol=1e-4)


def test_save_and_load_npz() -> None:
    poss = generate_sample_warriors_play(num_frames=25)
    with tempfile.TemporaryDirectory() as tmp:
        out_npz = Path(tmp) / "gsw_test.npz"
        save_possessions_npz([poss], out_npz)
        loaded = load_possessions_npz(out_npz)
        assert len(loaded) == 1
        assert loaded[0].possession_id == poss.possession_id
        assert np.allclose(loaded[0].off_pos, poss.off_pos)
        assert np.allclose(loaded[0].ball_pos, poss.ball_pos)
        assert loaded[0].player_jerseys[201939] == "30"


def test_fallback_gravity_table() -> None:
    df = build_fallback_gravity_df()
    assert len(df) >= 20
    curry = df[df["player_id"] == 201939]
    assert len(curry) == 4
    # Wide-open Curry 3PT% should exceed tight Curry 3PT%
    wide_open = float(curry[curry["closest_defender_range"].str.contains("6\\+")]["fg3_pct"].iloc[0])
    very_tight = float(curry[curry["closest_defender_range"].str.contains("0-2")]["fg3_pct"].iloc[0])
    assert wide_open > very_tight


def test_render_sample_animation() -> None:
    try:
        from src.visualize import animate_possession
    except ImportError:
        print("[skip] matplotlib/Pillow not installed in local env; animation will run in Colab.")
        return

    poss = generate_sample_warriors_play(num_frames=18)
    # Create a quick demo 'Ghost' overlay shifted tighter onto Curry
    ghost = poss.def_pos.copy()
    ghost[:, 0] = 0.75 * poss.off_pos[:, 0] + 0.25 * np.array([88.75, 25.0], dtype=np.float32)

    with tempfile.TemporaryDirectory() as tmp:
        gif_path = Path(tmp) / "sample_play.gif"
        result = animate_possession(poss, gif_path, ghost_def_pos=ghost, fps=5)
        assert result.exists() and result.stat().st_size > 10_000


if __name__ == "__main__":
    test_parse_sportvu_event()
    test_mirror_to_right_halfcourt()
    test_save_and_load_npz()
    test_fallback_gravity_table()
    test_render_sample_animation()
    print("ALL WEEK 1 TESTS PASSED!")
