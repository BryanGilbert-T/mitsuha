"""Week 3 verification tests: entity-token gravity masking, tactics analytics, & Entity-Attention MAPPO."""

from __future__ import annotations

import json
import py_compile
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analytics import analyze_policy_tactics, build_tactics_report
from src.baselines import NaiveCollapsePolicy, RealNBAPolicy, SwitchAllPolicy, evaluate_policy
from src.env_basketball import EnvConfig, WarriorsDefenseEnv
from src.epv_model import CourtWideEPVModel
from src.parse_sportvu import generate_sample_warriors_play


def test_gravity_blind_masking() -> None:
    """Verify gravity_blind=True masks per-player shooting gravity in entity-token obs & state."""
    poss = generate_sample_warriors_play(num_frames=20)
    env_grav = WarriorsDefenseEnv([poss], config=EnvConfig(gravity_blind=False))
    env_blind = WarriorsDefenseEnv([poss], config=EnvConfig(gravity_blind=True))

    obs_g, state_g, _ = env_grav.reset(possession_idx=0)
    obs_b, state_b, _ = env_blind.reset(possession_idx=0)

    assert obs_g.shape == obs_b.shape == (5, WarriorsDefenseEnv.OBS_DIM)
    assert state_g.shape == state_b.shape == (WarriorsDefenseEnv.STATE_DIM,)

    # In gravity-aware obs, Curry (j=0) and Iguodala (j=4) have distinct open_3pt_pct
    s_dim = WarriorsDefenseEnv.SELF_DIM
    o_dim = WarriorsDefenseEnv.OFF_TOK_DIM
    assert abs(float(obs_g[0, s_dim + 0 * o_dim + 10]) - float(obs_g[0, s_dim + 4 * o_dim + 10])) > 0.05

    # In gravity-blind obs & state, every Warrior j=0..4 has identical masked [0.35, 0.50, 0.65]
    d_end = 5 * WarriorsDefenseEnv.STATE_DEF_DIM
    so_dim = WarriorsDefenseEnv.STATE_OFF_DIM
    for j in range(5):
        base = s_dim + o_dim * j
        assert np.allclose(obs_b[:, base + 10], 0.35)
        assert np.allclose(obs_b[:, base + 11], 0.50)
        assert np.allclose(obs_b[:, base + 12], 0.65)
        s_base = d_end + so_dim * j
        assert np.isclose(state_b[s_base + 8], 0.35)
        assert np.isclose(state_b[s_base + 9], 0.50)
        assert np.isclose(state_b[s_base + 10], 0.65)


def test_tactics_analytics_and_physics_sanity() -> None:
    """Verify emergent tactics report and physics legality flags on baseline rollouts."""
    poss_list = [generate_sample_warriors_play(num_frames=32) for _ in range(3)]
    epv_model = CourtWideEPVModel()

    traces_map = {}
    for pol in (RealNBAPolicy(), SwitchAllPolicy(), NaiveCollapsePolicy()):
        _, traces = evaluate_policy(poss_list, pol, epv_model=epv_model, return_traces=True)
        traces_map[pol.name] = traces

    df = build_tactics_report(traces_map, epv_model=epv_model)
    assert len(df) == 3
    sw_row = df[df["policy"] == SwitchAllPolicy.name].iloc[0]
    nv_row = df[df["policy"] == NaiveCollapsePolicy.name].iloc[0]

    assert bool(sw_row["physics_ok"]) is True
    assert float(sw_row["max_speed_ft_s"]) <= 22.05
    assert int(sw_row["oob_frames"]) == 0
    assert float(sw_row["curry_dist_ft"]) < float(nv_row["curry_dist_ft"])
    single = analyze_policy_tactics(traces_map[SwitchAllPolicy.name], epv_model=epv_model)
    assert np.isclose(single["mean_epv"], float(sw_row["mean_epv"]))


def test_mappo_syntax_and_notebook_json() -> None:
    """Always verify src/mappo.py compiles cleanly and Week 3 notebook JSON is valid."""
    py_compile.compile(str(ROOT / "src" / "mappo.py"), doraise=True)
    nb = json.loads((ROOT / "notebooks" / "03_week3_mappo_training.ipynb").read_text(encoding="utf-8"))
    assert len(nb["cells"]) >= 10


def test_mappo_pytorch_smoke_and_permutation_invariance() -> None:
    """Verify Entity-Attention permutation invariance, BC + MAPPO training, and checkpoint reload."""
    try:
        import torch
    except ImportError:
        print("[skip] PyTorch not installed in local env; full MAPPO smoke test will run in Colab.")
        return

    from src.mappo import MAPPOActor, MAPPOConfig, MAPPOCritic, MAPPOPolicy, load_mappo_checkpoint, train_mappo

    # 1. Exact permutation invariance test over Warrior & Teammate tokens
    torch.manual_seed(0)
    actor = MAPPOActor(d_model=32, n_heads=2, n_layers=1)
    critic = MAPPOCritic(d_model=32, n_heads=2, n_layers=1)
    actor.eval()
    critic.eval()

    poss = generate_sample_warriors_play(num_frames=20)
    env = WarriorsDefenseEnv([poss])
    obs_np, state_np, _ = env.reset(possession_idx=0)

    # Permute the 5 Warrior tokens and 4 Teammate tokens inside obs_np
    s_dim = WarriorsDefenseEnv.SELF_DIM
    o_dim = WarriorsDefenseEnv.OFF_TOK_DIM
    t_dim = WarriorsDefenseEnv.TM_TOK_DIM
    obs_perm = obs_np.copy()
    off_blk = obs_perm[:, s_dim : s_dim + 5 * o_dim].reshape(5, 5, o_dim)
    tm_blk = obs_perm[:, s_dim + 5 * o_dim :].reshape(5, 4, t_dim)
    obs_perm[:, s_dim : s_dim + 5 * o_dim] = off_blk[:, [3, 0, 4, 1, 2], :].reshape(5, 5 * o_dim)
    obs_perm[:, s_dim + 5 * o_dim :] = tm_blk[:, [2, 3, 0, 1], :].reshape(5, 4 * t_dim)

    with torch.no_grad():
        a1, _ = actor.act(torch.as_tensor(obs_np), deterministic=True)
        a2, _ = actor.act(torch.as_tensor(obs_perm), deterministic=True)
    assert torch.allclose(a1, a2, atol=1e-5), f"Actor not permutation-invariant! max diff={(a1 - a2).abs().max()}"

    # Permute both defender and offense tokens in centralized global state
    d_end = 5 * WarriorsDefenseEnv.STATE_DEF_DIM
    o_end = d_end + 5 * WarriorsDefenseEnv.STATE_OFF_DIM
    st_perm = state_np.copy()
    st_perm[:d_end] = st_perm[:d_end].reshape(5, WarriorsDefenseEnv.STATE_DEF_DIM)[[4, 2, 0, 3, 1]].reshape(-1)
    st_perm[d_end:o_end] = st_perm[d_end:o_end].reshape(5, WarriorsDefenseEnv.STATE_OFF_DIM)[[2, 4, 1, 0, 3]].reshape(-1)
    with torch.no_grad():
        v1 = critic(torch.as_tensor(state_np))
        v2 = critic(torch.as_tensor(st_perm))
    assert torch.allclose(v1, v2, atol=1e-5), f"Critic not permutation-invariant! diff={(v1 - v2).abs()}"

    # 2. End-to-end BC + CTDE MAPPO smoke test & checkpoint round-trip
    poss_list = [generate_sample_warriors_play(num_frames=24) for _ in range(4)]
    epv_model = CourtWideEPVModel()

    with tempfile.TemporaryDirectory() as tmp:
        for gravity_blind in (False, True):
            ckpt_path = Path(tmp) / f"mappo_attn_blind_{gravity_blind}.pt"
            cfg = MAPPOConfig(
                d_model=32,
                n_heads=2,
                n_layers=1,
                gravity_blind=gravity_blind,
                num_envs=2,
                rollout_steps=16,
                total_updates=4,
                bc_episodes=2,
                bc_epochs=2,
                bc_batch_size=32,
                critic_warmup_updates=1,
                actor_epochs=2,
                critic_epochs=2,
                actor_minibatch_size=32,
                critic_minibatch_size=16,
                eval_interval=2,
                eval_episodes=2,
                seed=7,
            )
            pol, hist, best_m = train_mappo(
                train_possessions=poss_list,
                val_possessions=poss_list[:2],
                epv_model=epv_model,
                cfg=cfg,
                checkpoint_path=ckpt_path,
                device="cpu",
            )
            assert ckpt_path.exists()
            ckpt = load_mappo_checkpoint(ckpt_path, device="cpu")
            assert ckpt["completed"] is True
            assert ckpt["arch"] == "entity_attention_v2"
            assert len(hist) == 5
            assert np.isfinite(best_m["mean_epv"])

            reloaded = MAPPOPolicy.from_checkpoint(ckpt_path, device="cpu")
            assert reloaded.gravity_blind == gravity_blind
            metrics, traces = evaluate_policy(
                poss_list[:2], reloaded, epv_model=epv_model, return_traces=True
            )
            assert len(traces) == 2
            assert float(metrics["max_speed_ft_s"]) <= 22.05


if __name__ == "__main__":
    test_gravity_blind_masking()
    test_tactics_analytics_and_physics_sanity()
    test_mappo_syntax_and_notebook_json()
    test_mappo_pytorch_smoke_and_permutation_invariance()
    print("ALL WEEK 3 TESTS PASSED!")
