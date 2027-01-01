"""5-Agent Shared-Parameter CTDE MAPPO for NBA Half-Court Defense.

Implements Centralized Training with Decentralized Execution (CTDE) Multi-Agent
Proximal Policy Optimization tailored for `WarriorsDefenseEnv`:
- Decentralized Actor `MAPPOActor`: shared weights across all 5 defenders,
  taking egocentric normalized observations `(70,)` and outputting continuous
  unit-disk velocity targets `(2,)`.
- Centralized Critic `MAPPOCritic`: takes the global 5v5 court state `(66,)`
  to compute low-variance team value estimates `V(s)` and GAE advantages.
- Optional Behavior Cloning (BC) warm-start + Critic-only warmup rollouts
  eliminate early random-walk churn and "critic shock", allowing MAPPO to start
  near strong rule-based defense and immediately discover coordinated tactics
  (pre-switching, passing-lane denial, and gravity-aware nail help).
- Supports clean `gravity_blind=True` ablation (masking player shooting gravity
  in BOTH observations and BC teacher) to quantify the value of NBA shooter gravity.
"""

from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment
from torch.distributions import Normal

from src.baselines import (
    DefensivePolicy,
    SwitchAllPolicy,
    _targets_to_actions,
    evaluate_policy,
)
from src.env_basketball import EnvConfig, WarriorsDefenseEnv
from src.epv_model import CourtWideEPVModel
from src.parse_sportvu import HalfCourtPossession, RIGHT_HOOP


def _mask_gravity_in_obs(obs: np.ndarray) -> np.ndarray:
    """Mask per-Warrior shooting gravity & threat slots in `(..., 70)` observations."""
    masked = obs.copy()
    for j in range(5):
        base = 9 + 9 * j
        masked[..., base + 6] = 0.35
        masked[..., base + 7] = 0.50
        masked[..., base + 8] = 0.65
    return masked


class GravityBlindSwitchPolicy(DefensivePolicy):
    """Uniform-cushion Switch-All teacher used ONLY to warm-start the No-Gravity ablation."""

    name = "Switch-All (No-Gravity Teacher)"

    def __init__(self, uniform_cushion: float = 3.8, switch_hysteresis_ft: float = 2.0) -> None:
        self.uniform_cushion = float(uniform_cushion)
        self.switch_hysteresis_ft = float(switch_hysteresis_ft)
        self.assignment: np.ndarray = np.arange(5, dtype=np.int64)

    def reset(self, env: WarriorsDefenseEnv) -> None:
        cost = np.linalg.norm(env.def_pos[:, None, :] - env.off_pos_curr[None, :, :], axis=-1)
        _, col_ind = linear_sum_assignment(cost)
        self.assignment = col_ind.astype(np.int64)

    def act(self, env: WarriorsDefenseEnv, obs: np.ndarray) -> np.ndarray:
        assert env.last_epv is not None
        cost = np.linalg.norm(env.def_pos[:, None, :] - env.off_pos_curr[None, :, :], axis=-1)
        for i in range(5):
            cost[i, int(self.assignment[i])] -= self.switch_hysteresis_ft
        _, col_ind = linear_sum_assignment(cost)
        self.assignment = col_ind.astype(np.int64)

        bh = env.last_epv.ball_handler_idx
        targets = np.zeros((5, 2), dtype=np.float32)
        for i in range(5):
            j = int(self.assignment[i])
            off_xy = env.off_pos_curr[j]
            to_hoop = RIGHT_HOOP - off_xy
            d_rim = float(np.linalg.norm(to_hoop))
            hoop_dir = to_hoop / max(d_rim, 1e-4)
            cushion = 2.6 if j == bh else min(self.uniform_cushion, max(2.0, 0.5 * d_rim))
            targets[i] = (off_xy + hoop_dir * cushion).astype(np.float32)
        return _targets_to_actions(env.def_pos, targets, env.cfg.v_max, env.poss.dt)


class SyncVectorWarriorsEnv:
    """Synchronous vectorized runner over `num_envs` independent `WarriorsDefenseEnv`s."""

    def __init__(
        self,
        possessions: Sequence[HalfCourtPossession],
        epv_model: CourtWideEPVModel,
        env_config: EnvConfig,
        num_envs: int = 16,
        seed: int = 42,
    ) -> None:
        self.num_envs = int(num_envs)
        self.envs = [
            WarriorsDefenseEnv(
                possessions=possessions,
                epv_model=epv_model,
                config=copy.deepcopy(env_config),
                seed=seed + i * 1009,
            )
            for i in range(self.num_envs)
        ]
        self._ep_returns = np.zeros(self.num_envs, dtype=np.float32)
        self._ep_lengths = np.zeros(self.num_envs, dtype=np.int32)
        self._ep_epv_sums = np.zeros(self.num_envs, dtype=np.float32)

    def reset(self) -> Tuple[np.ndarray, np.ndarray]:
        obs_list, state_list = [], []
        self._ep_returns.fill(0.0)
        self._ep_lengths.fill(0)
        self._ep_epv_sums.fill(0.0)
        for env in self.envs:
            o, s, _ = env.reset()
            obs_list.append(o)
            state_list.append(s)
        return np.stack(obs_list, axis=0), np.stack(state_list, axis=0)

    def step(
        self,
        actions: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        """Step all envs; auto-reset completed envs and return terminal stats."""
        obs_out = np.zeros((self.num_envs, WarriorsDefenseEnv.NUM_AGENTS, WarriorsDefenseEnv.OBS_DIM), dtype=np.float32)
        state_out = np.zeros((self.num_envs, WarriorsDefenseEnv.STATE_DIM), dtype=np.float32)
        rew_out = np.zeros(self.num_envs, dtype=np.float32)
        done_out = np.zeros(self.num_envs, dtype=np.float32)
        completed: List[Dict[str, Any]] = []

        for e, env in enumerate(self.envs):
            o, s, r, d, info = env.step(actions[e])
            rew_out[e] = r
            done_out[e] = 1.0 if d else 0.0
            self._ep_returns[e] += r
            self._ep_lengths[e] += 1
            self._ep_epv_sums[e] += float(info["epv"])

            if d:
                completed.append(
                    {
                        "return": float(self._ep_returns[e]),
                        "length": int(self._ep_lengths[e]),
                        "mean_epv": float(self._ep_epv_sums[e] / max(1, int(self._ep_lengths[e]))),
                        "terminal_epv": float(info["realized_epv"]),
                        "reactive_triggered": bool(info["reactive_triggered"]),
                    }
                )
                o, s, _ = env.reset()
                self._ep_returns[e] = 0.0
                self._ep_lengths[e] = 0
                self._ep_epv_sums[e] = 0.0

            obs_out[e] = o
            state_out[e] = s

        return obs_out, state_out, rew_out, done_out, completed


def _ortho_linear(in_dim: int, out_dim: int, gain: float = np.sqrt(2.0)) -> nn.Linear:
    layer = nn.Linear(in_dim, out_dim)
    nn.init.orthogonal_(layer.weight, gain=float(gain))
    nn.init.constant_(layer.bias, 0.0)
    return layer


class MAPPOActor(nn.Module):
    """Shared-parameter decentralized actor mapping egocentric obs `(70,)` -> Normal(`mu`, `std`)."""

    def __init__(
        self,
        obs_dim: int = WarriorsDefenseEnv.OBS_DIM,
        action_dim: int = WarriorsDefenseEnv.ACTION_DIM,
        hidden_dim: int = 256,
        init_log_std: float = -1.0,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)

        self.norm = nn.LayerNorm(self.obs_dim)
        self.backbone = nn.Sequential(
            _ortho_linear(self.obs_dim, self.hidden_dim, gain=np.sqrt(2.0)),
            nn.Tanh(),
            _ortho_linear(self.hidden_dim, self.hidden_dim, gain=np.sqrt(2.0)),
            nn.Tanh(),
            _ortho_linear(self.hidden_dim, self.hidden_dim // 2, gain=np.sqrt(2.0)),
            nn.Tanh(),
        )
        self.mean_head = _ortho_linear(self.hidden_dim // 2, self.action_dim, gain=0.01)
        self.log_std = nn.Parameter(torch.full((self.action_dim,), float(init_log_std), dtype=torch.float32))

    def forward(self, obs: torch.Tensor) -> Normal:
        h = self.backbone(self.norm(obs))
        mean = torch.tanh(self.mean_head(h))
        log_std = torch.clamp(self.log_std, -2.5, 0.0)
        std = torch.exp(log_std).expand_as(mean)
        return Normal(mean, std)

    @torch.no_grad()
    def act(
        self,
        obs: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dist = self.forward(obs)
        action = dist.mean if deterministic else dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action, log_prob

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dist = self.forward(obs)
        log_prob = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob, entropy


class MAPPOCritic(nn.Module):
    """Centralized CTDE value network mapping global 5v5 state `(66,)` -> scalar `V(s)`."""

    def __init__(
        self,
        state_dim: int = WarriorsDefenseEnv.STATE_DIM,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.state_dim = int(state_dim)
        self.hidden_dim = int(hidden_dim)

        self.norm = nn.LayerNorm(self.state_dim)
        self.net = nn.Sequential(
            _ortho_linear(self.state_dim, self.hidden_dim, gain=np.sqrt(2.0)),
            nn.Tanh(),
            _ortho_linear(self.hidden_dim, self.hidden_dim, gain=np.sqrt(2.0)),
            nn.Tanh(),
            _ortho_linear(self.hidden_dim, self.hidden_dim // 2, gain=np.sqrt(2.0)),
            nn.Tanh(),
            _ortho_linear(self.hidden_dim // 2, 1, gain=1.0),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(self.norm(state)).squeeze(-1)


@dataclass
class MAPPOConfig:
    """Hyperparameters for CTDE MAPPO + BC warm-start training."""

    # Architecture
    hidden_dim: int = 256
    gravity_blind: bool = False

    # Vectorized rollout collection
    num_envs: int = 16
    rollout_steps: int = 128          # 16 * 128 = 2,048 env-steps (10,240 agent-steps) / update
    total_updates: int = 80           # ~820k agent-steps (~4-6 min on Colab Pro L4/A100)

    # Behavior Cloning warm-start + Critic warmup
    bc_episodes: int = 240            # ~8k-10k env transitions (~45k agent pairs)
    bc_epochs: int = 12
    bc_batch_size: int = 512
    bc_lr: float = 1e-3
    critic_warmup_updates: int = 3    # Train centralized critic before first actor step
    init_log_std: float = -1.15       # Smooth exploration std ~0.32 after BC warm-start

    # PPO / GAE
    gamma: float = 0.98
    gae_lambda: float = 0.95
    clip_eps: float = 0.15
    actor_lr: float = 1.5e-4
    critic_lr: float = 5.0e-4
    min_lr_ratio: float = 0.20
    actor_epochs: int = 5
    critic_epochs: int = 6
    actor_minibatch_size: int = 512
    critic_minibatch_size: int = 256
    ent_coef: float = 0.004
    max_grad_norm: float = 0.5
    target_kl: float = 0.025

    # Validation & checkpointing
    eval_interval: int = 10
    eval_episodes: int = 120
    seed: int = 42


class MAPPOPolicy(DefensivePolicy):
    """Evaluation/inference wrapper plugging a trained `MAPPOActor` into `baselines.py`."""

    def __init__(
        self,
        actor: MAPPOActor,
        device: str | torch.device = "cpu",
        gravity_blind: bool = False,
        name: Optional[str] = None,
        deterministic: bool = True,
    ) -> None:
        self.actor = actor.to(device)
        self.actor.eval()
        self.device = torch.device(device)
        self.gravity_blind = bool(gravity_blind)
        self.deterministic = bool(deterministic)
        if name is not None:
            self.name = name
        else:
            self.name = (
                "Mitsuha-MAPPO (No-Gravity Ablation)"
                if self.gravity_blind
                else "Mitsuha-MAPPO (Gravity-Aware)"
            )

    @torch.no_grad()
    def act(self, env: WarriorsDefenseEnv, obs: np.ndarray) -> np.ndarray:
        obs_in = _mask_gravity_in_obs(obs) if self.gravity_blind else obs
        obs_t = torch.as_tensor(obs_in, dtype=torch.float32, device=self.device)
        action_t, _ = self.actor.act(obs_t, deterministic=self.deterministic)
        return np.clip(action_t.cpu().numpy(), -1.0, 1.0).astype(np.float32)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Path,
        device: str | torch.device = "cpu",
        name: Optional[str] = None,
        deterministic: bool = True,
    ) -> "MAPPOPolicy":
        ckpt = load_mappo_checkpoint(Path(checkpoint_path), device=device)
        actor = MAPPOActor(
            obs_dim=int(ckpt["obs_dim"]),
            action_dim=int(ckpt["action_dim"]),
            hidden_dim=int(ckpt["hidden_dim"]),
        )
        actor.load_state_dict(ckpt["actor_state_dict"])
        return cls(
            actor=actor,
            device=device,
            gravity_blind=bool(ckpt.get("gravity_blind", False)),
            name=name,
            deterministic=deterministic,
        )


def save_mappo_checkpoint(
    path: Path,
    actor: MAPPOActor,
    critic: MAPPOCritic,
    cfg: MAPPOConfig,
    history: List[Dict[str, Any]],
    best_val_metrics: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save weights + pure-primitive metadata safely (compatible with PyTorch 2.6+ `weights_only=True`)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "obs_dim": int(actor.obs_dim),
        "action_dim": int(actor.action_dim),
        "state_dim": int(critic.state_dim),
        "hidden_dim": int(actor.hidden_dim),
        "gravity_blind": bool(cfg.gravity_blind),
        "config": {k: (float(v) if isinstance(v, np.floating) else v) for k, v in asdict(cfg).items()},
        "actor_state_dict": {k: v.detach().cpu() for k, v in actor.state_dict().items()},
        "critic_state_dict": {k: v.detach().cpu() for k, v in critic.state_dict().items()},
        "best_val_metrics": {
            k: (float(v) if isinstance(v, (int, float, np.number)) else str(v))
            for k, v in (best_val_metrics or {}).items()
        },
        "history": history,
    }
    torch.save(payload, path)
    return path


def load_mappo_checkpoint(path: Path, device: str | torch.device = "cpu") -> Dict[str, Any]:
    """Load a saved Mitsuha MAPPO checkpoint cleanly across PyTorch versions."""
    try:
        return torch.load(Path(path), map_location=device, weights_only=True)
    except TypeError:
        return torch.load(Path(path), map_location=device)


def warmstart_actor_bc(
    actor: MAPPOActor,
    train_possessions: Sequence[HalfCourtPossession],
    epv_model: CourtWideEPVModel,
    env_config: EnvConfig,
    cfg: MAPPOConfig,
    device: torch.device,
) -> float:
    """Warm-start the shared actor via Behavior Cloning on Switch-All demonstrations."""
    if cfg.bc_epochs <= 0 or cfg.bc_episodes <= 0:
        return float("nan")

    teacher: DefensivePolicy = (
        GravityBlindSwitchPolicy() if cfg.gravity_blind else SwitchAllPolicy()
    )
    env = WarriorsDefenseEnv(train_possessions, epv_model=epv_model, config=env_config, seed=cfg.seed)

    obs_samples: List[np.ndarray] = []
    act_samples: List[np.ndarray] = []
    n_eps = min(int(cfg.bc_episodes), len(train_possessions))

    for idx in range(n_eps):
        obs, _, _ = env.reset(possession_idx=idx)
        teacher.reset(env)
        done = False
        while not done:
            act = teacher.act(env, obs)
            obs_samples.append(obs)  # (5, 70)
            act_samples.append(act)  # (5, 2)
            obs, _, _, done, _ = env.step(act)

    x_np = np.concatenate(obs_samples, axis=0).astype(np.float32)  # (N_agent, 70)
    y_np = np.concatenate(act_samples, axis=0).astype(np.float32)  # (N_agent, 2)

    x_t = torch.as_tensor(x_np, dtype=torch.float32, device=device)
    y_t = torch.as_tensor(y_np, dtype=torch.float32, device=device)
    n_total = x_t.shape[0]

    optimizer = torch.optim.Adam(actor.parameters(), lr=cfg.bc_lr)
    actor.train()
    final_loss = 0.0

    for epoch in range(1, cfg.bc_epochs + 1):
        perm = torch.randperm(n_total, device=device)
        epoch_loss = 0.0
        n_batches = 0
        for start in range(0, n_total, cfg.bc_batch_size):
            mb = perm[start : start + cfg.bc_batch_size]
            dist = actor(x_t[mb])
            loss = torch.mean((dist.mean - y_t[mb]) ** 2)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), cfg.max_grad_norm)
            optimizer.step()
            epoch_loss += float(loss.item())
            n_batches += 1
        final_loss = epoch_loss / max(1, n_batches)

    # Set clean exploration std right after BC
    with torch.no_grad():
        actor.log_std.fill_(float(cfg.init_log_std))

    print(
        f"[bc] Warm-started actor on {n_total:,} agent transitions ({n_eps} games/plays, "
        f"teacher={teacher.name}) -> final MSE={final_loss:.5f}"
    )
    return final_loss


def train_mappo(
    train_possessions: Sequence[HalfCourtPossession],
    val_possessions: Sequence[HalfCourtPossession],
    epv_model: CourtWideEPVModel,
    cfg: Optional[MAPPOConfig] = None,
    env_config: Optional[EnvConfig] = None,
    checkpoint_path: Optional[Path] = None,
    device: Optional[str | torch.device] = None,
) -> Tuple[MAPPOPolicy, List[Dict[str, Any]], Dict[str, Any]]:
    """Train 5-agent CTDE MAPPO and return `(best_policy, history, best_val_metrics)`."""
    cfg = cfg if cfg is not None else MAPPOConfig()
    base_env_cfg = copy.deepcopy(env_config) if env_config is not None else EnvConfig()
    base_env_cfg.gravity_blind = bool(cfg.gravity_blind)

    if device is None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    tag = "No-Gravity Ablation" if cfg.gravity_blind else "Gravity-Aware"
    print(f"=== Training Mitsuha CTDE MAPPO ({tag}) on {dev} ===")

    actor = MAPPOActor(
        obs_dim=WarriorsDefenseEnv.OBS_DIM,
        action_dim=WarriorsDefenseEnv.ACTION_DIM,
        hidden_dim=cfg.hidden_dim,
        init_log_std=cfg.init_log_std,
    ).to(dev)
    critic = MAPPOCritic(
        state_dim=WarriorsDefenseEnv.STATE_DIM,
        hidden_dim=cfg.hidden_dim,
    ).to(dev)

    # 1. Optional Behavior Cloning warm-start
    warmstart_actor_bc(actor, train_possessions, epv_model, base_env_cfg, cfg, dev)

    # Separate optimizers for actor and centralized critic
    actor_opt = torch.optim.Adam(actor.parameters(), lr=cfg.actor_lr, eps=1e-5)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=cfg.critic_lr, eps=1e-5)

    # 2. Vectorized training environments
    vec_env = SyncVectorWarriorsEnv(
        possessions=train_possessions,
        epv_model=epv_model,
        env_config=base_env_cfg,
        num_envs=cfg.num_envs,
        seed=cfg.seed,
    )
    obs_np, state_np = vec_env.reset()

    # Eval env uses TRUE gravity EPV (and MAPPOPolicy internally masks obs if gravity_blind=True)
    eval_env_cfg = copy.deepcopy(base_env_cfg)
    eval_env_cfg.gravity_blind = False

    def _run_validation() -> Dict[str, Any]:
        pol = MAPPOPolicy(actor=actor, device=dev, gravity_blind=cfg.gravity_blind, deterministic=True)
        metrics, _ = evaluate_policy(
            possessions=val_possessions,
            policy=pol,
            epv_model=epv_model,
            env_config=eval_env_cfg,
            max_episodes=min(cfg.eval_episodes, len(val_possessions)),
            return_traces=False,
        )
        return metrics

    history: List[Dict[str, Any]] = []
    best_actor_state = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
    best_val_metrics = _run_validation()
    best_val_reward = float(best_val_metrics["mean_reward"])
    print(
        f"[val @ upd 0] reward={best_val_metrics['mean_reward']:.3f} | "
        f"mean_epv={best_val_metrics['mean_epv']:.3f} | term_epv={best_val_metrics['terminal_epv']:.3f} | "
        f"punish={best_val_metrics['reactive_punish_pct']:.1f}% | wo3={best_val_metrics['wide_open_3_pct']:.1f}%"
    )
    history.append(
        {
            "update": 0,
            "agent_steps": 0,
            "train_return": float("nan"),
            "train_epv": float("nan"),
            "explained_var": 0.0,
            "approx_kl": 0.0,
            "entropy": float(actor.forward(torch.zeros((1, WarriorsDefenseEnv.OBS_DIM), device=dev)).entropy().sum().item()),
            "val_reward": float(best_val_metrics["mean_reward"]),
            "val_mean_epv": float(best_val_metrics["mean_epv"]),
            "val_terminal_epv": float(best_val_metrics["terminal_epv"]),
            "val_punish_pct": float(best_val_metrics["reactive_punish_pct"]),
            "val_wo3_pct": float(best_val_metrics["wide_open_3_pct"]),
        }
    )
    if checkpoint_path is not None:
        save_mappo_checkpoint(checkpoint_path, actor, critic, cfg, history, best_val_metrics)

    T = int(cfg.rollout_steps)
    E = int(cfg.num_envs)
    N = WarriorsDefenseEnv.NUM_AGENTS

    # Pre-allocate rollout buffers on device
    obs_buf = torch.zeros((T, E, N, WarriorsDefenseEnv.OBS_DIM), dtype=torch.float32, device=dev)
    state_buf = torch.zeros((T, E, WarriorsDefenseEnv.STATE_DIM), dtype=torch.float32, device=dev)
    act_buf = torch.zeros((T, E, N, WarriorsDefenseEnv.ACTION_DIM), dtype=torch.float32, device=dev)
    logp_buf = torch.zeros((T, E, N), dtype=torch.float32, device=dev)
    rew_buf = torch.zeros((T, E), dtype=torch.float32, device=dev)
    done_buf = torch.zeros((T, E), dtype=torch.float32, device=dev)
    val_buf = torch.zeros((T, E), dtype=torch.float32, device=dev)

    t_start = time.time()
    total_agent_steps = 0

    for update in range(1, cfg.total_updates + 1):
        # Linear LR annealing after critic warmup
        progress = max(0.0, (update - cfg.critic_warmup_updates) / max(1, cfg.total_updates - cfg.critic_warmup_updates))
        lr_mult = 1.0 - (1.0 - cfg.min_lr_ratio) * min(1.0, progress)
        for pg in actor_opt.param_groups:
            pg["lr"] = cfg.actor_lr * lr_mult
        for pg in critic_opt.param_groups:
            pg["lr"] = cfg.critic_lr * lr_mult

        # --- Rollout collection ---
        actor.eval()
        critic.eval()
        ep_completed: List[Dict[str, Any]] = []

        for t in range(T):
            obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=dev)
            state_t = torch.as_tensor(state_np, dtype=torch.float32, device=dev)

            with torch.no_grad():
                act_t, logp_t = actor.act(obs_t, deterministic=False)
                val_t = critic(state_t)

            obs_buf[t] = obs_t
            state_buf[t] = state_t
            act_buf[t] = act_t
            logp_buf[t] = logp_t
            val_buf[t] = val_t

            env_act = np.clip(act_t.cpu().numpy(), -1.0, 1.0).astype(np.float32)
            obs_np, state_np, rew_np, done_np, finished = vec_env.step(env_act)
            rew_buf[t] = torch.as_tensor(rew_np, dtype=torch.float32, device=dev)
            done_buf[t] = torch.as_tensor(done_np, dtype=torch.float32, device=dev)
            if finished:
                ep_completed.extend(finished)

        total_agent_steps += T * E * N

        # --- GAE & Returns ---
        with torch.no_grad():
            next_state_t = torch.as_tensor(state_np, dtype=torch.float32, device=dev)
            next_val = critic(next_state_t)
            adv_buf = torch.zeros((T, E), dtype=torch.float32, device=dev)
            gae = torch.zeros(E, dtype=torch.float32, device=dev)
            for t in reversed(range(T)):
                mask = 1.0 - done_buf[t]
                nv = next_val if t == T - 1 else val_buf[t + 1]
                delta = rew_buf[t] + cfg.gamma * nv * mask - val_buf[t]
                gae = delta + cfg.gamma * cfg.gae_lambda * mask * gae
                adv_buf[t] = gae
            ret_buf = adv_buf + val_buf

        # Explained variance diagnostic before critic update
        flat_ret = ret_buf.reshape(-1)
        flat_val_old = val_buf.reshape(-1)
        var_y = torch.var(flat_ret, unbiased=False)
        explained_var = float(1.0 - torch.var(flat_ret - flat_val_old, unbiased=False) / (var_y + 1e-8))

        # --- Centralized Critic Update ---
        critic.train()
        flat_states = state_buf.reshape(T * E, WarriorsDefenseEnv.STATE_DIM)
        n_states = flat_states.shape[0]
        for _ in range(cfg.critic_epochs):
            perm = torch.randperm(n_states, device=dev)
            for start in range(0, n_states, cfg.critic_minibatch_size):
                mb = perm[start : start + cfg.critic_minibatch_size]
                v_pred = critic(flat_states[mb])
                v_old = flat_val_old[mb]
                v_clipped = v_old + torch.clamp(v_pred - v_old, -cfg.clip_eps, cfg.clip_eps)
                v_loss_unclipped = (v_pred - flat_ret[mb]) ** 2
                v_loss_clipped = (v_clipped - flat_ret[mb]) ** 2
                v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()

                critic_opt.zero_grad()
                v_loss.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), cfg.max_grad_norm)
                critic_opt.step()

        # --- Decentralized Shared Actor Update (after critic warmup) ---
        approx_kl = 0.0
        mean_entropy = 0.0
        if update > cfg.critic_warmup_updates:
            actor.train()
            flat_obs = obs_buf.reshape(T * E * N, WarriorsDefenseEnv.OBS_DIM)
            flat_act = act_buf.reshape(T * E * N, WarriorsDefenseEnv.ACTION_DIM)
            flat_logp_old = logp_buf.reshape(T * E * N)
            flat_adv = adv_buf.unsqueeze(-1).expand(T, E, N).reshape(T * E * N)
            flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std(unbiased=False) + 1e-8)

            n_agent_samples = flat_obs.shape[0]
            stop_early = False
            for _ in range(cfg.actor_epochs):
                perm = torch.randperm(n_agent_samples, device=dev)
                epoch_kls: List[float] = []
                epoch_ents: List[float] = []
                for start in range(0, n_agent_samples, cfg.actor_minibatch_size):
                    mb = perm[start : start + cfg.actor_minibatch_size]
                    new_logp, entropy = actor.evaluate_actions(flat_obs[mb], flat_act[mb])
                    log_ratio = new_logp - flat_logp_old[mb]
                    ratio = torch.exp(log_ratio)

                    surr1 = ratio * flat_adv[mb]
                    surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * flat_adv[mb]
                    policy_loss = -torch.min(surr1, surr2).mean()
                    ent_loss = -cfg.ent_coef * entropy.mean()
                    loss = policy_loss + ent_loss

                    actor_opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(actor.parameters(), cfg.max_grad_norm)
                    actor_opt.step()

                    with torch.no_grad():
                        kl = float(((ratio - 1.0) - log_ratio).mean().item())
                    epoch_kls.append(kl)
                    epoch_ents.append(float(entropy.mean().item()))

                approx_kl = float(np.mean(epoch_kls)) if epoch_kls else 0.0
                mean_entropy = float(np.mean(epoch_ents)) if epoch_ents else 0.0
                if approx_kl > cfg.target_kl:
                    stop_early = True
                    break
            _ = stop_early

        train_ret = float(np.mean([x["return"] for x in ep_completed])) if ep_completed else float("nan")
        train_epv = float(np.mean([x["mean_epv"] for x in ep_completed])) if ep_completed else float("nan")

        row: Dict[str, Any] = {
            "update": int(update),
            "agent_steps": int(total_agent_steps),
            "train_return": train_ret,
            "train_epv": train_epv,
            "explained_var": explained_var,
            "approx_kl": approx_kl,
            "entropy": mean_entropy,
        }

        should_eval = (update % cfg.eval_interval == 0) or (update == cfg.total_updates)
        if should_eval:
            val_m = _run_validation()
            row["val_reward"] = float(val_m["mean_reward"])
            row["val_mean_epv"] = float(val_m["mean_epv"])
            row["val_terminal_epv"] = float(val_m["terminal_epv"])
            row["val_punish_pct"] = float(val_m["reactive_punish_pct"])
            row["val_wo3_pct"] = float(val_m["wide_open_3_pct"])

            improved = float(val_m["mean_reward"]) > best_val_reward
            if improved:
                best_val_reward = float(val_m["mean_reward"])
                best_val_metrics = val_m
                best_actor_state = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
                if checkpoint_path is not None:
                    save_mappo_checkpoint(checkpoint_path, actor, critic, cfg, history + [row], best_val_metrics)

            elapsed = time.time() - t_start
            star = " *BEST*" if improved else ""
            print(
                f"[upd {update:3d}/{cfg.total_updates} | {elapsed:5.1f}s] "
                f"train_ret={train_ret:.3f} ev={explained_var:.2f} kl={approx_kl:.4f} | "
                f"val_ret={val_m['mean_reward']:.3f} epv={val_m['mean_epv']:.3f} "
                f"term={val_m['terminal_epv']:.3f} punish={val_m['reactive_punish_pct']:.1f}%{star}"
            )

        history.append(row)

    # Restore best validation weights and persist complete training history
    actor.load_state_dict(best_actor_state)
    if checkpoint_path is not None:
        save_mappo_checkpoint(checkpoint_path, actor, critic, cfg, history, best_val_metrics)
    best_policy = MAPPOPolicy(actor=actor, device=dev, gravity_blind=cfg.gravity_blind, deterministic=True)
    return best_policy, history, best_val_metrics
