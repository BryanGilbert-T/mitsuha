"""Rule-based NBA defensive baselines and unified counterfactual evaluator.

Provides apples-to-apples evaluation of any defensive policy (rule-based or RL)
inside `WarriorsDefenseEnv`:
1. `RealNBAPolicy`       — Exact recorded 2015-16 NBA opposing defenders (ground truth).
2. `ManToManPolicy`      — Fixed Hungarian 1-on-1 matchups with gravity-aware cushion.
3. `SwitchAllPolicy`     — Dynamic screen-switching matchups with hysteresis.
4. `NaiveCollapsePolicy` — Ball-watching paint-packing sanity check (proves the
                           Reactive Warriors Brain punishes blown perimeter rotations).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from src.env_basketball import EnvConfig, WarriorsDefenseEnv
from src.epv_model import CURRY_ID, KLAY_ID, CourtWideEPVModel
from src.parse_sportvu import HalfCourtPossession, RIGHT_HOOP

SPLASH_IDS = {CURRY_ID, KLAY_ID}


class DefensivePolicy:
    """Base interface shared by rule-based baselines and Week 3 MAPPO policies."""

    name: str = "BasePolicy"
    uses_recorded_positions: bool = False

    def reset(self, env: WarriorsDefenseEnv) -> None:
        return None

    def act(self, env: WarriorsDefenseEnv, obs: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class RealNBAPolicy(DefensivePolicy):
    """Replays exact recorded 2015-16 NBA SportVU defender positions."""

    name = "Real NBA (SportVU)"
    uses_recorded_positions = True

    def act(self, env: WarriorsDefenseEnv, obs: np.ndarray) -> np.ndarray:
        return np.zeros((5, 2), dtype=np.float32)


def _compute_gravity_guard_target(
    off_xy: np.ndarray,
    ball_xy: np.ndarray,
    is_ball_handler: bool,
    open_3pt_pct: float,
    on_ball_cushion: float = 2.6,
) -> np.ndarray:
    """Compute a basketball-sound defensive target spot between Warrior and hoop/ball."""
    to_hoop = RIGHT_HOOP - off_xy
    d_rim = float(np.linalg.norm(to_hoop))
    hoop_dir = to_hoop / max(d_rim, 1e-4)

    if is_ball_handler:
        # Tight hoop-side containment on the ball-handler
        cushion = min(on_ball_cushion, max(1.8, 0.5 * d_rim))
        return (off_xy + hoop_dir * cushion).astype(np.float32)

    # Off-ball: scale cushion inversely with 3-point shooting gravity
    # Elite shooters (Curry/Klay >= 0.44): hug tight (~2.8 ft)
    # Non-shooters (Bogut ~0.05) outside paint: sag toward paint/nail help (~8-10 ft)
    if d_rim <= 9.0:
        # Always stay attached to cutters/bigs inside the paint!
        cushion = min(2.6, max(1.8, 0.45 * d_rim))
        return (off_xy + hoop_dir * cushion).astype(np.float32)

    gravity = float(np.clip((open_3pt_pct - 0.15) / 0.35, 0.0, 1.0))
    # High-gravity shooter -> 2.8 ft cushion; low-gravity non-shooter -> 8.5 ft help sag
    cushion = 8.5 - 5.7 * gravity

    # Blend 75% toward hoop + 25% toward ball (classic "ball-you-man" triangle!)
    to_ball = ball_xy - off_xy
    ball_dir = to_ball / max(float(np.linalg.norm(to_ball)), 1e-4)
    help_dir = 0.75 * hoop_dir + 0.25 * ball_dir
    help_dir /= max(float(np.linalg.norm(help_dir)), 1e-4)

    return (off_xy + help_dir * min(cushion, max(2.2, d_rim - 2.0))).astype(np.float32)


def _targets_to_actions(
    curr_def_pos: np.ndarray,
    targets: np.ndarray,
    v_max: float,
    dt: float,
    gain: float = 0.85,
) -> np.ndarray:
    """Convert desired next positions `(5, 2)` into normalized unit-disk velocity actions."""
    desired_vel = gain * (targets - curr_def_pos) / max(dt, 1e-4)
    actions = desired_vel / max(v_max, 1e-4)
    norms = np.linalg.norm(actions, axis=-1, keepdims=True)
    scale = np.minimum(1.0, 1.0 / np.maximum(norms, 1e-6))
    return (actions * scale).astype(np.float32)


class ManToManPolicy(DefensivePolicy):
    """Fixed Hungarian-matched 1-on-1 defense with shooter-gravity help spacing."""

    name = "Man-to-Man (Gravity-Aware)"

    def __init__(self, on_ball_cushion: float = 2.6) -> None:
        self.on_ball_cushion = float(on_ball_cushion)
        self.assignment: np.ndarray = np.arange(5, dtype=np.int64)

    def reset(self, env: WarriorsDefenseEnv) -> None:
        cost = np.linalg.norm(env.def_pos[:, None, :] - env.off_pos_curr[None, :, :], axis=-1)
        _, col_ind = linear_sum_assignment(cost)
        self.assignment = col_ind.astype(np.int64)

    def act(self, env: WarriorsDefenseEnv, obs: np.ndarray) -> np.ndarray:
        assert env.last_epv is not None
        bh = env.last_epv.ball_handler_idx
        targets = np.zeros((5, 2), dtype=np.float32)
        for i in range(5):
            j = int(self.assignment[i])
            prof = env.epv_model.get_profile(int(env.poss.off_ids[j]))
            targets[i] = _compute_gravity_guard_target(
                off_xy=env.off_pos_curr[j],
                ball_xy=env.ball_pos_curr[:2],
                is_ball_handler=(j == bh),
                open_3pt_pct=prof.open_3pt_pct,
                on_ball_cushion=self.on_ball_cushion,
            )
        return _targets_to_actions(env.def_pos, targets, env.cfg.v_max, env.poss.dt)


class SwitchAllPolicy(DefensivePolicy):
    """Dynamic switch-everything defense re-matching smoothly across screens."""

    name = "Switch-All (Gravity-Aware)"

    def __init__(self, on_ball_cushion: float = 2.6, switch_hysteresis_ft: float = 2.0) -> None:
        self.on_ball_cushion = float(on_ball_cushion)
        self.switch_hysteresis_ft = float(switch_hysteresis_ft)
        self.assignment: np.ndarray = np.arange(5, dtype=np.int64)

    def reset(self, env: WarriorsDefenseEnv) -> None:
        cost = np.linalg.norm(env.def_pos[:, None, :] - env.off_pos_curr[None, :, :], axis=-1)
        _, col_ind = linear_sum_assignment(cost)
        self.assignment = col_ind.astype(np.int64)

    def act(self, env: WarriorsDefenseEnv, obs: np.ndarray) -> np.ndarray:
        assert env.last_epv is not None
        cost = np.linalg.norm(env.def_pos[:, None, :] - env.off_pos_curr[None, :, :], axis=-1)
        # Small hysteresis discount prevents noisy flickering unless a real screen/cross occurs
        for i in range(5):
            cost[i, int(self.assignment[i])] -= self.switch_hysteresis_ft
        _, col_ind = linear_sum_assignment(cost)
        self.assignment = col_ind.astype(np.int64)

        bh = env.last_epv.ball_handler_idx
        targets = np.zeros((5, 2), dtype=np.float32)
        for i in range(5):
            j = int(self.assignment[i])
            prof = env.epv_model.get_profile(int(env.poss.off_ids[j]))
            targets[i] = _compute_gravity_guard_target(
                off_xy=env.off_pos_curr[j],
                ball_xy=env.ball_pos_curr[:2],
                is_ball_handler=(j == bh),
                open_3pt_pct=prof.open_3pt_pct,
                on_ball_cushion=self.on_ball_cushion,
            )
        return _targets_to_actions(env.def_pos, targets, env.cfg.v_max, env.poss.dt)


class NaiveCollapsePolicy(DefensivePolicy):
    """Sanity-check baseline: packs the paint / ball-watches (leaves shooters wide open)."""

    name = "Naive Paint-Collapse (Sanity)"

    def act(self, env: WarriorsDefenseEnv, obs: np.ndarray) -> np.ndarray:
        paint_anchor = np.array([82.0, 25.0], dtype=np.float32)
        ball_xy = env.ball_pos_curr[:2]
        targets = np.zeros((5, 2), dtype=np.float32)
        # 1 defender chases the ball; other 4 pack tightly around the paint
        offsets = np.array(
            [[0.0, 0.0], [-4.0, -5.5], [-4.0, 5.5], [2.5, -4.5], [2.5, 4.5]],
            dtype=np.float32,
        )
        targets[0] = 0.75 * ball_xy + 0.25 * RIGHT_HOOP
        for i in range(1, 5):
            targets[i] = paint_anchor + offsets[i]
        return _targets_to_actions(env.def_pos, targets, env.cfg.v_max, env.poss.dt)


@dataclass
class EpisodeTrace:
    """Full recorded rollout of one possession for metrics and Ghost Replay rendering."""

    possession_id: str
    policy_name: str
    possession: HalfCourtPossession
    ghost_def_pos: np.ndarray       # (T_eff, 5, 2)
    off_pos: np.ndarray             # (T_eff, 5, 2)
    ball_pos: np.ndarray            # (T_eff, 3)
    epv_seq: np.ndarray             # (T_eff,)
    threat_scores_seq: np.ndarray   # (T_eff, 5)
    mean_epv: float
    terminal_epv: float
    total_reward: float
    reactive_triggered: bool
    triggered_shooter_id: Optional[int]
    wide_open_3_rate: float
    splash_avg_dist: Optional[float]
    max_speed_ft_s: float
    overlap_rate: float


def rollout_episode(
    env: WarriorsDefenseEnv,
    policy: DefensivePolicy,
    possession_idx: Optional[int] = None,
    possession: Optional[HalfCourtPossession] = None,
) -> EpisodeTrace:
    """Run one complete possession rollout and capture metrics + Ghost Replay arrays."""
    obs, _, info = env.reset(possession_idx=possession_idx, possession=possession)
    policy.reset(env)

    poss = env.poss
    def_traj = [info["def_pos"]]
    off_traj = [info["off_pos"]]
    ball_traj = [info["ball_pos"]]
    bd0 = info["epv_breakdown"]
    epv_seq = [float(bd0.epv_total)]
    threats_seq = [bd0.player_threats.copy()]

    total_reward = 0.0
    wide_open_3_frames = 0
    overlap_frames = 0
    splash_dists: List[float] = []
    max_speed = 0.0
    reactive_triggered = False
    triggered_shooter_id: Optional[int] = None
    terminal_epv = float(bd0.epv_total)

    splash_indices = [j for j in range(5) if int(poss.off_ids[j]) in SPLASH_IDS]

    done = False
    while not done:
        if policy.uses_recorded_positions:
            next_t = env.t + 1
            obs, _, reward, done, info = env.step(
                actions=np.zeros((5, 2), dtype=np.float32),
                override_def_pos=poss.def_pos[next_t],
            )
        else:
            actions = policy.act(env, obs)
            obs, _, reward, done, info = env.step(actions)

        total_reward += reward
        bd = info["epv_breakdown"]
        def_traj.append(info["def_pos"])
        off_traj.append(info["off_pos"])
        ball_traj.append(info["ball_pos"])
        epv_seq.append(float(bd.epv_total))
        threats_seq.append(bd.player_threats.copy())

        # Track wide-open 3PT threats (any high-value 3PT shooter >= 6 ft open behind the arc)
        has_wo3 = any(
            bool(bd.is_three[j])
            and float(bd.closest_def_dist[j]) >= 6.0
            and float(bd.catch_shot_ep[j]) >= 1.15
            for j in range(5)
        )
        if has_wo3:
            wide_open_3_frames += 1

        if info["overlap_count"] > 0:
            overlap_frames += 1

        for j in splash_indices:
            splash_dists.append(float(bd.closest_def_dist[j]))

        step_speeds = np.linalg.norm(env.def_vel, axis=-1)
        max_speed = max(max_speed, float(np.max(step_speeds)))

        if done:
            reactive_triggered = bool(info["reactive_triggered"])
            terminal_epv = float(info["realized_epv"])
            s_idx = int(info["triggered_shooter_idx"])
            if reactive_triggered and 0 <= s_idx < 5:
                triggered_shooter_id = int(poss.off_ids[s_idx])

    n_steps = max(1, len(epv_seq) - 1)
    # Trim possession copy to exact effective length so `animate_possession` aligns seamlessly
    t_eff = len(def_traj)
    trimmed_poss = HalfCourtPossession(
        possession_id=poss.possession_id,
        game_id=poss.game_id,
        event_id=poss.event_id,
        quarter=poss.quarter,
        off_pos=np.stack(off_traj, axis=0),
        off_vel=poss.off_vel[:t_eff],
        def_pos=poss.def_pos[:t_eff],
        def_vel=poss.def_vel[:t_eff],
        ball_pos=np.stack(ball_traj, axis=0),
        shot_clock=poss.shot_clock[:t_eff],
        game_clock=poss.game_clock[:t_eff],
        off_ids=poss.off_ids,
        def_ids=poss.def_ids,
        player_names=poss.player_names,
        player_jerseys=poss.player_jerseys,
        dt=poss.dt,
    )

    return EpisodeTrace(
        possession_id=poss.possession_id,
        policy_name=policy.name,
        possession=trimmed_poss,
        ghost_def_pos=np.stack(def_traj, axis=0),
        off_pos=np.stack(off_traj, axis=0),
        ball_pos=np.stack(ball_traj, axis=0),
        epv_seq=np.array(epv_seq, dtype=np.float32),
        threat_scores_seq=np.stack(threats_seq, axis=0),
        mean_epv=float(np.mean(epv_seq)),
        terminal_epv=terminal_epv,
        total_reward=float(total_reward),
        reactive_triggered=reactive_triggered,
        triggered_shooter_id=triggered_shooter_id,
        wide_open_3_rate=wide_open_3_frames / float(n_steps),
        splash_avg_dist=float(np.mean(splash_dists)) if splash_dists else None,
        max_speed_ft_s=max_speed,
        overlap_rate=overlap_frames / float(n_steps),
    )


def evaluate_policy(
    possessions: Sequence[HalfCourtPossession],
    policy: DefensivePolicy,
    epv_model: Optional[CourtWideEPVModel] = None,
    env_config: Optional[EnvConfig] = None,
    max_episodes: Optional[int] = None,
    return_traces: bool = False,
) -> Tuple[Dict[str, Any], List[EpisodeTrace]]:
    """Evaluate a defensive policy across a possession split and return aggregate metrics."""
    subset = list(possessions[:max_episodes]) if max_episodes is not None else list(possessions)
    env = WarriorsDefenseEnv(subset, epv_model=epv_model, config=env_config)

    traces: List[EpisodeTrace] = []
    for idx in range(len(subset)):
        traces.append(rollout_episode(env, policy, possession_idx=idx))

    splash_vals = [tr.splash_avg_dist for tr in traces if tr.splash_avg_dist is not None]
    metrics = {
        "policy": policy.name,
        "episodes": len(traces),
        "mean_epv": float(np.mean([tr.mean_epv for tr in traces])),
        "terminal_epv": float(np.mean([tr.terminal_epv for tr in traces])),
        "mean_reward": float(np.mean([tr.total_reward for tr in traces])),
        "reactive_punish_pct": 100.0 * float(np.mean([tr.reactive_triggered for tr in traces])),
        "wide_open_3_pct": 100.0 * float(np.mean([tr.wide_open_3_rate for tr in traces])),
        "splash_avg_dist_ft": float(np.mean(splash_vals)) if splash_vals else float("nan"),
        "max_speed_ft_s": float(np.max([tr.max_speed_ft_s for tr in traces])),
        "overlap_pct": 100.0 * float(np.mean([tr.overlap_rate for tr in traces])),
    }
    return metrics, (traces if return_traces else [])


def benchmark_baselines(
    possessions: Sequence[HalfCourtPossession],
    epv_model: Optional[CourtWideEPVModel] = None,
    env_config: Optional[EnvConfig] = None,
    max_episodes: Optional[int] = None,
) -> Tuple[pd.DataFrame, Dict[str, List[EpisodeTrace]]]:
    """Run all four Week 2 defensive baselines side-by-side and return summary DataFrame + traces."""
    policies: List[DefensivePolicy] = [
        RealNBAPolicy(),
        ManToManPolicy(),
        SwitchAllPolicy(),
        NaiveCollapsePolicy(),
    ]
    rows: List[Dict[str, Any]] = []
    all_traces: Dict[str, List[EpisodeTrace]] = {}
    for pol in policies:
        metrics, traces = evaluate_policy(
            possessions=possessions,
            policy=pol,
            epv_model=epv_model,
            env_config=env_config,
            max_episodes=max_episodes,
            return_traces=True,
        )
        rows.append(metrics)
        all_traces[pol.name] = traces

    df = pd.DataFrame(rows)
    return df, all_traces
