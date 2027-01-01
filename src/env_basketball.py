"""5-Defender NBA Physics Environment + Reactive 73-9 Warriors Offense Brain.

Designed for CTDE Multi-Agent Reinforcement Learning (MAPPO) and counterfactual
evaluation of NBA defensive policies against real 2015-16 Warriors SportVU plays.

Key properties:
1. Realistic 5 Hz NBA Defender Kinematics:
   - Velocity-target control with circular speed cap (`v_max = 22.0 ft/s`),
     acceleration/deceleration cap (`a_max = 18.0 ft/s^2`), court boundary clamping,
     and body/screen collision resolution so defenders cannot teleport through
     offensive screeners or stack onto one coordinate.
2. Reactive Warriors Offense Brain (Anti-Exploit Counterfactual Realism):
   - Follows real 2015-16 Warriors half-court play choreography while monitoring
     the counterfactual defense every step.
   - Drive-lane steering: if the on-ball defender gives up an unguarded straight
     line to the rim, the ball-handler smoothly steers toward the open rim lane.
   - Reactive pass-and-shoot punish: if any Warrior (e.g., Curry or Klay) is left
     dangerously open for `>= 2` frames (0.4s) with a clean passing lane, the
     offense immediately punishes the blown rotation with a counterfactual pass
     and shot, ending the possession with that realized shot EPV.
3. Exploit-Proof Cooperative Reward:
   - Strictly positive survival/contest shaping `0.05 * (EPV_CAP - epv_t)` plus
     terminal `(EPV_CAP - terminal_epv)` bonus so triggering an early wide-open
     shot is strictly worse than defending cleanly for the entire possession.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.epv_model import CourtWideEPVModel, EPVBreakdown
from src.parse_sportvu import HalfCourtPossession, RIGHT_HOOP

# Regulation half-court playable bounds (5 ft transition buffer behind x=47 midcourt line)
COURT_X_MIN = 42.0
COURT_X_MAX = 93.8
COURT_Y_MIN = 0.2
COURT_Y_MAX = 49.8


@dataclass
class EnvConfig:
    """Physics, Reactive Brain, and reward parameters for the 5v5 half-court env."""

    # NBA defender kinematics (5 Hz, dt = 0.2s)
    v_max: float = 22.0                # ft/s (~15 mph half-court game speed cap)
    a_max: float = 18.0                # ft/s^2 (realistic closeout & lateral inertia)
    body_radius: float = 1.85          # minimum physical separation from screeners/teammates
    enforce_screen_collision: bool = True

    # Reactive Warriors Offense Brain
    reactive_offense: bool = True
    drive_steering: bool = True
    drive_steer_speed: float = 2.8     # ft/s max steering toward an unguarded rim lane
    max_drive_drift: float = 7.0       # ft cap so play stays grounded in real action
    open_streak_trigger: int = 3       # 3 frames at 5 Hz = 0.6s pass/read/release window
    bh_shot_trigger_ep: float = 1.32   # ball-handler pull-up / layup trigger threshold
    catch_shot_trigger_ep: float = 1.34  # off-ball catch-and-shoot trigger threshold
    min_pass_prob_trigger: float = 0.74
    min_open_dist_bh: float = 5.5
    min_open_dist_offball: float = 6.0

    # Exploit-proof cooperative reward
    epv_cap: float = 1.55
    step_reward_scale: float = 0.05
    terminal_reward_scale: float = 1.0
    reactive_trigger_penalty: float = 0.25
    overlap_penalty: float = 0.02
    overlap_dist_thresh: float = 2.2

    # Ablation flag: when True, masks player-specific shooting gravity & threat values
    # in agent observations/state while STILL evaluating true Warriors gravity in EPV!
    gravity_blind: bool = False


def _clip_vectors_norm(vecs: np.ndarray, max_norm: float) -> np.ndarray:
    """Clip row-wise Euclidean norms of `(N, 2)` array to `max_norm`."""
    norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
    scale = np.minimum(1.0, max_norm / np.maximum(norms, 1e-6))
    return (vecs * scale).astype(np.float32)


class WarriorsDefenseEnv:
    """5-agent cooperative MARL environment defending real 2015-16 Warriors possessions."""

    NUM_AGENTS = 5
    SELF_DIM = 9
    OFF_TOK_DIM = 13
    TM_TOK_DIM = 6
    OBS_DIM = SELF_DIM + 5 * OFF_TOK_DIM + 4 * TM_TOK_DIM  # 9 + 65 + 24 = 98

    STATE_DEF_DIM = 5
    STATE_OFF_DIM = 11
    STATE_GLOB_DIM = 6
    STATE_DIM = 5 * STATE_DEF_DIM + 5 * STATE_OFF_DIM + STATE_GLOB_DIM  # 25 + 55 + 6 = 86
    ACTION_DIM = 2  # normalized target velocity (vx, vy) in unit disk / [-1, 1]^2

    def __init__(
        self,
        possessions: Sequence[HalfCourtPossession],
        epv_model: Optional[CourtWideEPVModel] = None,
        config: Optional[EnvConfig] = None,
        seed: int = 42,
    ) -> None:
        if not possessions:
            raise ValueError("WarriorsDefenseEnv requires at least one HalfCourtPossession.")
        self.possessions = list(possessions)
        self.epv_model = epv_model if epv_model is not None else CourtWideEPVModel()
        self.cfg = config if config is not None else EnvConfig()
        self.rng = np.random.default_rng(seed)

        # Runtime episode state
        self.poss: HalfCourtPossession = self.possessions[0]
        self.t: int = 0
        self.def_pos: np.ndarray = np.zeros((5, 2), dtype=np.float32)
        self.def_vel: np.ndarray = np.zeros((5, 2), dtype=np.float32)
        self.off_pos_curr: np.ndarray = np.zeros((5, 2), dtype=np.float32)
        self.off_vel_curr: np.ndarray = np.zeros((5, 2), dtype=np.float32)
        self.ball_pos_curr: np.ndarray = np.zeros(3, dtype=np.float32)
        self.drive_offset: np.ndarray = np.zeros(2, dtype=np.float32)
        self.open_streaks: np.ndarray = np.zeros(5, dtype=np.int32)
        self.last_epv: Optional[EPVBreakdown] = None
        self.done: bool = True

        # Cached player gravity vectors for current possession (5, 2) -> [open_3pt, open_2pt]
        self._off_gravity_feats: np.ndarray = np.zeros((5, 2), dtype=np.float32)

    def reset(
        self,
        possession_idx: Optional[int] = None,
        possession: Optional[HalfCourtPossession] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """Reset to a specific or randomly sampled Warriors possession."""
        if possession is not None:
            self.poss = possession
        elif possession_idx is not None:
            self.poss = self.possessions[int(possession_idx) % len(self.possessions)]
        else:
            idx = int(self.rng.integers(0, len(self.possessions)))
            self.poss = self.possessions[idx]

        self.t = 0
        self.done = False
        self.def_pos = self.poss.def_pos[0].astype(np.float32).copy()
        self.def_pos[:, 0] = np.clip(self.def_pos[:, 0], COURT_X_MIN, COURT_X_MAX)
        self.def_pos[:, 1] = np.clip(self.def_pos[:, 1], COURT_Y_MIN, COURT_Y_MAX)
        self.def_vel = _clip_vectors_norm(self.poss.def_vel[0].astype(np.float32).copy(), self.cfg.v_max)
        self.off_pos_curr = self.poss.off_pos[0].astype(np.float32).copy()
        self.off_vel_curr = self.poss.off_vel[0].astype(np.float32).copy()
        self.ball_pos_curr = self.poss.ball_pos[0].astype(np.float32).copy()
        self.drive_offset = np.zeros(2, dtype=np.float32)
        self.open_streaks = np.zeros(5, dtype=np.int32)

        for j in range(5):
            prof = self.epv_model.get_profile(int(self.poss.off_ids[j]))
            self._off_gravity_feats[j, 0] = prof.open_3pt_pct
            self._off_gravity_feats[j, 1] = prof.open_2pt_pct

        self.last_epv = self.epv_model.evaluate_state(
            off_pos=self.off_pos_curr,
            def_pos=self.def_pos,
            ball_pos=self.ball_pos_curr,
            off_ids=self.poss.off_ids,
            shot_clock=float(self.poss.shot_clock[0]),
        )

        obs = self._build_observations()
        state = self._build_global_state()
        info = {
            "possession_id": self.poss.possession_id,
            "t": self.t,
            "epv": self.last_epv.epv_total,
            "epv_breakdown": self.last_epv,
            "off_pos": self.off_pos_curr.copy(),
            "def_pos": self.def_pos.copy(),
            "ball_pos": self.ball_pos_curr.copy(),
        }
        return obs, state, info

    def _resolve_collisions(self, def_pos: np.ndarray, off_pos: np.ndarray) -> Tuple[np.ndarray, int]:
        """Resolve soft screen & teammate collisions and clamp to half-court bounds."""
        pos = def_pos.copy()
        r_body = self.cfg.body_radius

        # 1. Screen / offensive-body collision (defenders must navigate around screens)
        if self.cfg.enforce_screen_collision:
            for i in range(5):
                for j in range(5):
                    delta = pos[i] - off_pos[j]
                    dist = float(np.linalg.norm(delta))
                    if dist < r_body:
                        if dist < 1e-4:
                            # Push defender toward the hoop side if exact overlap
                            push_dir = RIGHT_HOOP - off_pos[j]
                            norm = float(np.linalg.norm(push_dir))
                            push_dir = push_dir / max(norm, 1e-4)
                        else:
                            push_dir = delta / dist
                        pos[i] = off_pos[j] + push_dir * r_body

        # 2. Defender-defender separation (prevent stacking multiple agents on 1 pixel)
        overlap_count = 0
        for i in range(5):
            for k in range(i + 1, 5):
                delta = pos[i] - pos[k]
                dist = float(np.linalg.norm(delta))
                if dist < self.cfg.overlap_dist_thresh:
                    overlap_count += 1
                if dist < r_body:
                    if dist < 1e-4:
                        push_dir = np.array([1.0, 0.0], dtype=np.float32)
                    else:
                        push_dir = delta / dist
                    shift = 0.5 * (r_body - dist) * push_dir
                    pos[i] += shift
                    pos[k] -= shift

        # 3. Regulation right half-court bounds
        pos[:, 0] = np.clip(pos[:, 0], COURT_X_MIN, COURT_X_MAX)
        pos[:, 1] = np.clip(pos[:, 1], COURT_Y_MIN, COURT_Y_MAX)
        return pos, overlap_count

    def _advance_offense(self, next_t: int) -> None:
        """Advance Warriors to frame `next_t`, applying Reactive drive-lane steering."""
        base_off = self.poss.off_pos[next_t].astype(np.float32).copy()
        base_vel = self.poss.off_vel[next_t].astype(np.float32).copy()
        base_ball = self.poss.ball_pos[next_t].astype(np.float32).copy()

        if self.cfg.reactive_offense and self.cfg.drive_steering and self.last_epv is not None:
            bh = self.last_epv.ball_handler_idx
            bh_pos = self.off_pos_curr[bh]
            to_hoop = RIGHT_HOOP - bh_pos
            d_rim = float(np.linalg.norm(to_hoop))

            if self.last_epv.drive_ep >= 1.24 and 5.0 < d_rim <= 24.0:
                step_vec = (to_hoop / max(d_rim, 1e-4)) * (self.cfg.drive_steer_speed * self.poss.dt)
                self.drive_offset = self.drive_offset + step_vec.astype(np.float32)
                drift_norm = float(np.linalg.norm(self.drive_offset))
                if drift_norm > self.cfg.max_drive_drift:
                    self.drive_offset *= self.cfg.max_drive_drift / drift_norm
            else:
                self.drive_offset *= 0.85

            if float(np.linalg.norm(self.drive_offset)) > 1e-3:
                base_off[bh] = np.clip(
                    base_off[bh] + self.drive_offset,
                    [COURT_X_MIN, COURT_Y_MIN],
                    [COURT_X_MAX, COURT_Y_MAX],
                )
                # Keep ball attached to ball-handler if ball was with them
                if float(np.linalg.norm(self.poss.ball_pos[next_t, :2] - self.poss.off_pos[next_t, bh])) < 4.0:
                    base_ball[:2] = np.clip(
                        base_ball[:2] + self.drive_offset,
                        [COURT_X_MIN, COURT_Y_MIN],
                        [COURT_X_MAX, COURT_Y_MAX],
                    )

        self.off_pos_curr = base_off
        self.off_vel_curr = base_vel
        self.ball_pos_curr = base_ball

    def _check_reactive_shot(
        self,
        bd: EPVBreakdown,
    ) -> Tuple[bool, int, float]:
        """Check whether the Warriors Reactive Brain punishes a blown coverage."""
        if not self.cfg.reactive_offense or self.t < 3:
            return False, -1, 0.0

        bh = bd.ball_handler_idx
        best_shooter = -1
        best_ep = 0.0

        for j in range(5):
            d_rim = float(np.linalg.norm(self.off_pos_curr[j] - RIGHT_HOOP))
            if j == bh:
                is_open = (bd.shot_ep[j] >= self.cfg.bh_shot_trigger_ep) and (
                    (bd.closest_def_dist[j] >= self.cfg.min_open_dist_bh)
                    or (d_rim <= 4.5 and bd.closest_def_dist[j] >= 3.0)
                )
                candidate_ep = float(bd.shot_ep[j])
            else:
                is_open = (
                    (bd.pass_probs[j] >= self.cfg.min_pass_prob_trigger)
                    and (bd.catch_shot_ep[j] >= self.cfg.catch_shot_trigger_ep)
                    and (bd.closest_def_dist[j] >= self.cfg.min_open_dist_offball)
                )
                candidate_ep = float(bd.catch_shot_ep[j])

            if is_open:
                self.open_streaks[j] += 1
            else:
                self.open_streaks[j] = 0

            if self.open_streaks[j] >= self.cfg.open_streak_trigger and candidate_ep > best_ep:
                best_ep = candidate_ep
                best_shooter = j

        if best_shooter >= 0:
            return True, best_shooter, best_ep
        return False, -1, 0.0

    def step(
        self,
        actions: np.ndarray,
        override_def_pos: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, float, bool, Dict[str, Any]]:
        """Advance one 5 Hz step (`dt = 0.2s`) given defender actions `(5, 2)` in `[-1, 1]^2`."""
        if self.done:
            raise RuntimeError("Episode is done; call reset() before step().")

        dt = self.poss.dt
        next_t = self.t + 1
        prev_def_pos = self.def_pos.copy()

        # 1. Advance offense (disable drive-lane drift only when replaying recorded SportVU positions)
        if override_def_pos is not None:
            self.off_pos_curr = self.poss.off_pos[next_t].astype(np.float32).copy()
            self.off_vel_curr = self.poss.off_vel[next_t].astype(np.float32).copy()
            self.ball_pos_curr = self.poss.ball_pos[next_t].astype(np.float32).copy()
        else:
            self._advance_offense(next_t)

        # 2. Advance defenders (physics kinematics OR recorded SportVU override for Real NBA eval)
        if override_def_pos is not None:
            self.def_pos = np.asarray(override_def_pos, dtype=np.float32).copy()
            self.def_vel = _clip_vectors_norm((self.def_pos - prev_def_pos) / max(dt, 1e-4), self.cfg.v_max)
            overlap_count = 0
            for i in range(5):
                for k in range(i + 1, 5):
                    if float(np.linalg.norm(self.def_pos[i] - self.def_pos[k])) < self.cfg.overlap_dist_thresh:
                        overlap_count += 1
        else:
            act = np.asarray(actions, dtype=np.float32).reshape(5, 2)
            # Clip action into unit disk so diagonal movement isn't sqrt(2) faster than cardinal
            act = _clip_vectors_norm(np.clip(act, -1.0, 1.0), 1.0)
            v_target = act * self.cfg.v_max
            dv = _clip_vectors_norm(v_target - self.def_vel, self.cfg.a_max * dt)
            new_vel = _clip_vectors_norm(self.def_vel + dv, self.cfg.v_max)
            raw_pos = self.def_pos + new_vel * dt
            resolved_pos, overlap_count = self._resolve_collisions(raw_pos, self.off_pos_curr)
            # Guarantee post-collision displacement never violates physical max speed v_max
            step_disp = _clip_vectors_norm(resolved_pos - prev_def_pos, self.cfg.v_max * dt)
            self.def_pos = prev_def_pos + step_disp
            self.def_pos[:, 0] = np.clip(self.def_pos[:, 0], COURT_X_MIN, COURT_X_MAX)
            self.def_pos[:, 1] = np.clip(self.def_pos[:, 1], COURT_Y_MIN, COURT_Y_MAX)
            self.def_vel = (self.def_pos - prev_def_pos) / max(dt, 1e-4)

        self.t = next_t

        # 3. Evaluate Court-Wide EPV for current defense
        sc = float(self.poss.shot_clock[self.t])
        bd = self.epv_model.evaluate_state(
            off_pos=self.off_pos_curr,
            def_pos=self.def_pos,
            ball_pos=self.ball_pos_curr,
            off_ids=self.poss.off_ids,
            shot_clock=sc,
        )
        self.last_epv = bd

        # 4. Reactive Warriors Offense Brain punish check (applied uniformly to ALL policies!)
        triggered, shooter_idx, trig_ep = self._check_reactive_shot(bd)
        realized_epv = bd.epv_total
        if triggered:
            realized_epv = trig_ep
            self.ball_pos_curr[:2] = self.off_pos_curr[shooter_idx]
            self.ball_pos_curr[2] = 11.5

        natural_end = self.t >= (self.poss.num_frames - 1)
        self.done = bool(triggered or natural_end)

        # 5. Exploit-proof cooperative reward
        r_step = self.cfg.step_reward_scale * (self.cfg.epv_cap - bd.epv_total)
        r_overlap = -self.cfg.overlap_penalty * float(overlap_count)
        r_term = 0.0
        if self.done:
            r_term = self.cfg.terminal_reward_scale * (self.cfg.epv_cap - realized_epv)
            if triggered:
                r_term -= self.cfg.reactive_trigger_penalty
        reward = float(r_step + r_overlap + r_term)

        obs = self._build_observations()
        state = self._build_global_state()
        info = {
            "possession_id": self.poss.possession_id,
            "t": self.t,
            "epv": bd.epv_total,
            "realized_epv": realized_epv,
            "reactive_triggered": triggered,
            "triggered_shooter_idx": shooter_idx,
            "overlap_count": overlap_count,
            "epv_breakdown": bd,
            "off_pos": self.off_pos_curr.copy(),
            "def_pos": self.def_pos.copy(),
            "ball_pos": self.ball_pos_curr.copy(),
        }
        return obs, state, reward, self.done, info

    def _build_observations(self) -> np.ndarray:
        """Build `(5, 98)` egocentric relational entity-token observations for Attention-MAPPO."""
        assert self.last_epv is not None
        bd = self.last_epv
        obs = np.zeros((5, self.OBS_DIM), dtype=np.float32)

        inv_court = 1.0 / 47.0
        inv_v = 1.0 / self.cfg.v_max
        sc_norm = float(np.clip(self.poss.shot_clock[self.t] / 24.0, 0.0, 1.0))
        ball_xy = self.ball_pos_curr[:2]
        ball_z_norm = float(np.clip(self.ball_pos_curr[2] / 15.0, 0.0, 1.5))
        ball_rim_norm = float(np.linalg.norm(ball_xy - RIGHT_HOOP)) * inv_court

        # Precompute defender-to-offense distance matrix (5, 5) and Warrior hoop vectors
        def_off_diff = self.off_pos_curr[None, :, :] - self.def_pos[:, None, :]  # (5_def, 5_off, 2)
        def_off_dist = np.linalg.norm(def_off_diff, axis=-1)                     # (5_def, 5_off)
        def_min_off_dist = np.min(def_off_dist, axis=1)                          # (5_def,)

        to_hoop_off = RIGHT_HOOP[None, :] - self.off_pos_curr                    # (5_off, 2)
        off_rim_dist = np.linalg.norm(to_hoop_off, axis=-1)                      # (5_off,)
        off_hoop_dir = to_hoop_off / np.maximum(off_rim_dist[:, None], 1e-4)     # (5_off, 2)

        for i in range(5):
            idx = 0
            # Self + ball context (9)
            obs[i, idx : idx + 2] = (self.def_pos[i] - RIGHT_HOOP) * inv_court
            obs[i, idx + 2 : idx + 4] = self.def_vel[i] * inv_v
            obs[i, idx + 4 : idx + 6] = (ball_xy - self.def_pos[i]) * inv_court
            obs[i, idx + 6] = ball_z_norm
            obs[i, idx + 7] = sc_norm
            obs[i, idx + 8] = ball_rim_norm
            idx += self.SELF_DIM

            # Nearest teammate (k != i) distance to each Warrior j
            tm_mask = np.ones(5, dtype=bool)
            tm_mask[i] = False
            nearest_tm_to_off = np.min(def_off_dist[tm_mask], axis=0)  # (5_off,)

            # 5 Offense Entity Tokens (5 * 13 = 65)
            for j in range(5):
                d_ij = float(def_off_dist[i, j])
                cov_margin = float(np.clip((nearest_tm_to_off[j] - d_ij) / 20.0, -1.0, 1.0))
                obs[i, idx : idx + 2] = def_off_diff[i, j] * inv_court
                obs[i, idx + 2] = d_ij * inv_court
                obs[i, idx + 3 : idx + 5] = self.off_vel_curr[j] * inv_v
                obs[i, idx + 5] = float(off_rim_dist[j]) * inv_court
                obs[i, idx + 6 : idx + 8] = off_hoop_dir[j]
                obs[i, idx + 8] = 1.0 if j == bd.ball_handler_idx else 0.0
                obs[i, idx + 9] = cov_margin
                if self.cfg.gravity_blind:
                    obs[i, idx + 10] = 0.35
                    obs[i, idx + 11] = 0.50
                    obs[i, idx + 12] = 0.65
                else:
                    obs[i, idx + 10] = self._off_gravity_feats[j, 0]
                    obs[i, idx + 11] = self._off_gravity_feats[j, 1]
                    obs[i, idx + 12] = float(bd.player_threats[j]) / 1.5
                idx += self.OFF_TOK_DIM

            # 4 Teammate Entity Tokens (4 * 6 = 24)
            for k in range(5):
                if k == i:
                    continue
                rel_tm = self.def_pos[k] - self.def_pos[i]
                d_ik = float(np.linalg.norm(rel_tm))
                obs[i, idx : idx + 2] = rel_tm * inv_court
                obs[i, idx + 2] = d_ik * inv_court
                obs[i, idx + 3 : idx + 5] = self.def_vel[k] * inv_v
                obs[i, idx + 5] = float(def_min_off_dist[k]) * inv_court
                idx += self.TM_TOK_DIM

        return obs

    def _build_global_state(self) -> np.ndarray:
        """Build `(86,)` structured entity-token global state for the Centralized Attention Critic."""
        assert self.last_epv is not None
        bd = self.last_epv
        state = np.zeros(self.STATE_DIM, dtype=np.float32)

        inv_court = 1.0 / 47.0
        inv_v = 1.0 / self.cfg.v_max
        def_off_dist = np.linalg.norm(self.off_pos_curr[None, :, :] - self.def_pos[:, None, :], axis=-1)
        def_min_off_dist = np.min(def_off_dist, axis=1)
        idx = 0

        # 5 Defender Entity Tokens (5 * 5 = 25)
        for i in range(5):
            state[idx : idx + 2] = (self.def_pos[i] - RIGHT_HOOP) * inv_court
            state[idx + 2 : idx + 4] = self.def_vel[i] * inv_v
            state[idx + 4] = float(def_min_off_dist[i]) * inv_court
            idx += self.STATE_DEF_DIM

        # 5 Offense Entity Tokens (5 * 11 = 55)
        for j in range(5):
            state[idx : idx + 2] = (self.off_pos_curr[j] - RIGHT_HOOP) * inv_court
            state[idx + 2 : idx + 4] = self.off_vel_curr[j] * inv_v
            state[idx + 4] = float(np.linalg.norm(self.off_pos_curr[j] - RIGHT_HOOP)) * inv_court
            state[idx + 5] = 1.0 if j == bd.ball_handler_idx else 0.0
            state[idx + 6] = float(bd.closest_def_dist[j]) * inv_court
            state[idx + 7] = float(bd.pass_probs[j])
            if self.cfg.gravity_blind:
                state[idx + 8] = 0.35
                state[idx + 9] = 0.50
                state[idx + 10] = 0.65
            else:
                state[idx + 8] = self._off_gravity_feats[j, 0]
                state[idx + 9] = self._off_gravity_feats[j, 1]
                state[idx + 10] = float(bd.player_threats[j]) / 1.5
            idx += self.STATE_OFF_DIM

        # Global Context Token (6): ball_rel_hoop(2), ball_z, shot_clock, epv_total, drive_ep
        state[idx : idx + 2] = (self.ball_pos_curr[:2] - RIGHT_HOOP) * inv_court
        state[idx + 2] = float(np.clip(self.ball_pos_curr[2] / 15.0, 0.0, 1.5))
        state[idx + 3] = float(np.clip(self.poss.shot_clock[self.t] / 24.0, 0.0, 1.0))
        state[idx + 4] = bd.epv_total / 1.5
        state[idx + 5] = bd.drive_ep / 1.5
        return state
