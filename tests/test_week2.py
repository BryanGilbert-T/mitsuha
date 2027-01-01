"""Week 2 verification tests: game-level splits, Court-Wide EPV, NBA physics env, Reactive Brain & baselines."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baselines import (
    ManToManPolicy,
    NaiveCollapsePolicy,
    RealNBAPolicy,
    SwitchAllPolicy,
    benchmark_baselines,
    rollout_episode,
)
from src.build_dataset import split_archive_names
from src.env_basketball import (
    COURT_X_MAX,
    COURT_X_MIN,
    COURT_Y_MAX,
    COURT_Y_MIN,
    EnvConfig,
    WarriorsDefenseEnv,
)
from src.epv_model import CURRY_ID, KLAY_ID, CourtWideEPVModel
from src.parse_sportvu import generate_sample_warriors_play

BOGUT_ID = 101106


def test_game_level_splits_no_leakage() -> None:
    splits = split_archive_names(num_games=15, seed=42)
    train_s, val_s, test_s = set(splits["train"]), set(splits["val"]), set(splits["test"])
    assert len(train_s) + len(val_s) + len(test_s) == 15
    assert train_s.isdisjoint(val_s)
    assert train_s.isdisjoint(test_s)
    assert val_s.isdisjoint(test_s)
    # Deterministic across calls with same seed
    assert splits == split_archive_names(num_games=15, seed=42)


def test_epv_gravity_and_geometry() -> None:
    epv = CourtWideEPVModel()

    # 1. Wide-open Curry wing 3 >> tightly contested Curry wing 3
    wing_3 = np.array([64.5, 32.0], dtype=np.float32)
    curry_open = epv.shot_expected_points_single(CURRY_ID, wing_3, closest_def_dist=7.0)
    curry_tight = epv.shot_expected_points_single(CURRY_ID, wing_3, closest_def_dist=1.2)
    assert curry_open > 1.40
    assert curry_open - curry_tight > 0.30

    # 2. Curry deep 29-ft 3 >> Bogut 29-ft 3
    deep_3 = np.array([59.5, 25.0], dtype=np.float32)
    curry_deep = epv.shot_expected_points_single(CURRY_ID, deep_3, closest_def_dist=7.0)
    bogut_deep = epv.shot_expected_points_single(BOGUT_ID, deep_3, closest_def_dist=7.0)
    assert curry_deep > 1.15
    assert bogut_deep < 0.20

    # 3. Unprotected rim finish >> tightly contested rim finish
    rim = np.array([87.5, 25.0], dtype=np.float32)
    rim_open = epv.shot_expected_points_single(BOGUT_ID, rim, closest_def_dist=7.0)
    rim_contested = epv.shot_expected_points_single(BOGUT_ID, rim, closest_def_dist=1.2)
    assert rim_open > 1.40
    assert rim_open - rim_contested > 0.30

    # 4. Passing lane obstruction sharply suppresses pass probability
    off_pos = np.array(
        [
            [63.0, 25.0],  # Curry (ball handler)
            [86.0, 3.0],   # Klay in right corner
            [72.0, 33.0],
            [86.0, 47.0],
            [82.0, 18.0],
        ],
        dtype=np.float32,
    )
    off_ids = [CURRY_ID, KLAY_ID, 203110, 203084, 2738]
    ball_pos = np.array([63.0, 25.0, 4.0], dtype=np.float32)

    def_open_lane = np.array(
        [[66.0, 25.0], [86.0, 9.0], [75.0, 33.0], [83.0, 42.0], [84.0, 20.0]],
        dtype=np.float32,
    )
    # Place defender 1 directly on the line between Curry (63, 25) and Klay (86, 3) -> midpoint (74.5, 14)
    def_blocked_lane = def_open_lane.copy()
    def_blocked_lane[1] = np.array([74.5, 14.0], dtype=np.float32)

    bd_open = epv.evaluate_state(off_pos, def_open_lane, ball_pos, off_ids)
    bd_blocked = epv.evaluate_state(off_pos, def_blocked_lane, ball_pos, off_ids)
    assert bd_open.pass_probs[1] > bd_blocked.pass_probs[1] + 0.35


def test_env_physics_caps_and_shapes() -> None:
    poss = generate_sample_warriors_play(num_frames=35)
    env = WarriorsDefenseEnv([poss], config=EnvConfig(reactive_offense=False))
    obs, state, _ = env.reset(possession_idx=0)
    assert obs.shape == (5, WarriorsDefenseEnv.OBS_DIM)
    assert state.shape == (WarriorsDefenseEnv.STATE_DIM,)
    assert np.all(np.isfinite(obs)) and np.all(np.isfinite(state))

    # Push extreme diagonal actions [1, 1] every step — speed must NEVER exceed v_max
    extreme_act = np.ones((5, 2), dtype=np.float32)
    done = False
    while not done:
        obs, state, reward, done, info = env.step(extreme_act)
        assert np.all(np.isfinite(obs)) and np.all(np.isfinite(state))
        assert np.isfinite(reward)
        speeds = np.linalg.norm(env.def_vel, axis=-1)
        assert float(np.max(speeds)) <= env.cfg.v_max + 1e-3
        assert float(np.min(env.def_pos[:, 0])) >= COURT_X_MIN - 1e-3
        assert float(np.max(env.def_pos[:, 0])) <= COURT_X_MAX + 1e-3
        assert float(np.min(env.def_pos[:, 1])) >= COURT_Y_MIN - 1e-3
        assert float(np.max(env.def_pos[:, 1])) <= COURT_Y_MAX + 1e-3


def test_reactive_brain_punishes_naive_defense() -> None:
    poss = generate_sample_warriors_play(num_frames=40)
    epv_model = CourtWideEPVModel()
    cfg = EnvConfig(reactive_offense=True, drive_steering=True)

    env_switch = WarriorsDefenseEnv([poss], epv_model=epv_model, config=cfg)
    env_naive = WarriorsDefenseEnv([poss], epv_model=epv_model, config=cfg)

    tr_switch = rollout_episode(env_switch, SwitchAllPolicy(), possession_idx=0)
    tr_naive = rollout_episode(env_naive, NaiveCollapsePolicy(), possession_idx=0)

    # Naive paint-collapse abandons Curry/Klay -> must get punished with lower reward & higher terminal EPV!
    assert tr_naive.reactive_triggered is True
    assert tr_naive.terminal_epv > tr_switch.terminal_epv
    assert tr_switch.total_reward > tr_naive.total_reward


def test_benchmark_baselines_end_to_end() -> None:
    poss_list = [generate_sample_warriors_play(num_frames=30) for _ in range(3)]
    df, traces = benchmark_baselines(poss_list)
    assert len(df) == 4
    expected_policies = {
        RealNBAPolicy.name,
        ManToManPolicy.name,
        SwitchAllPolicy.name,
        NaiveCollapsePolicy.name,
    }
    assert set(df["policy"]) == expected_policies
    assert set(traces.keys()) == expected_policies
    # Physics-obeying baselines must stay under v_max
    for name in (ManToManPolicy.name, SwitchAllPolicy.name, NaiveCollapsePolicy.name):
        row = df[df["policy"] == name].iloc[0]
        assert float(row["max_speed_ft_s"]) <= 22.01


if __name__ == "__main__":
    test_game_level_splits_no_leakage()
    test_epv_gravity_and_geometry()
    test_env_physics_caps_and_shapes()
    test_reactive_brain_punishes_naive_defense()
    test_benchmark_baselines_end_to_end()
    print("ALL WEEK 2 TESTS PASSED!")
