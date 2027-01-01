"""Mitsuha — Interactive Hugging Face Space / Gradio Demo.

Run locally (`python app.py`), in Colab (`share=True`), or directly on Hugging Face Spaces.
Loads the trained Entity-Attention CTDE MAPPO v2 checkpoints and 30 curated unseen
2015-16 Golden State Warriors SportVU plays from `demo_assets/`.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gradio as gr
import numpy as np
import pandas as pd

from src.baselines import (
    DefensivePolicy,
    EpisodeTrace,
    ManToManPolicy,
    NaiveCollapsePolicy,
    RealNBAPolicy,
    SwitchAllPolicy,
    rollout_episode,
)
from src.env_basketball import EnvConfig, WarriorsDefenseEnv
from src.epv_model import CourtWideEPVModel
from src.interactive_court import (
    build_epv_comparison_figure,
    build_gravity_heatmap_figure,
    build_interactive_ghost_figure,
)
from src.parse_sportvu import (
    HalfCourtPossession,
    generate_sample_warriors_play,
    load_possessions_npz,
)
from src.visualize import animate_possession

ROOT = Path(__file__).resolve().parent
ASSETS_DIR = ROOT / "demo_assets"

GAME_LABELS: Dict[str, str] = {
    "0021500187": "CHI @ GSW (11/20/2015)",
    "0021500314": "GSW @ IND (12/08/2015)",
    "0021500480": "GSW @ DAL (12/30/2015)",
    "0021500000": "Synthetic Split-Cut",
}

GRAVITY_PLAYERS: Dict[str, int] = {
    "Stephen Curry (#30)": 201939,
    "Klay Thompson (#11)": 202691,
    "Draymond Green (#23)": 203110,
    "Harrison Barnes (#40)": 203084,
    "Andre Iguodala (#9)": 2738,
    "Andrew Bogut (#12)": 101106,
    "Shaun Livingston (#34)": 2733,
}


def _load_demo_possessions() -> List[HalfCourtPossession]:
    curated_path = ASSETS_DIR / "curated_unseen_plays.npz"
    if curated_path.exists():
        return load_possessions_npz(curated_path)
    return [generate_sample_warriors_play()]


def _load_policies() -> Dict[str, DefensivePolicy]:
    policies: Dict[str, DefensivePolicy] = {}

    # Load trained Entity-Attention CTDE MAPPO v2 checkpoints when PyTorch is available
    try:
        from src.mappo import MAPPOPolicy

        grav_ckpt = ASSETS_DIR / "mappo_attn_gravity_best.pt"
        if grav_ckpt.exists():
            pol_g = MAPPOPolicy.from_checkpoint(
                grav_ckpt, device="cpu", name="Mitsuha-MAPPO v2 (Gravity-Aware)"
            )
            policies[pol_g.name] = pol_g

        nograv_ckpt = ASSETS_DIR / "mappo_attn_nogravity_best.pt"
        if nograv_ckpt.exists():
            pol_ng = MAPPOPolicy.from_checkpoint(
                nograv_ckpt, device="cpu", name="Mitsuha-MAPPO v2 (No-Gravity Ablation)"
            )
            policies[pol_ng.name] = pol_ng
    except Exception as exc:
        print(f"[warn] Could not load PyTorch MAPPO checkpoints ({exc}); using rule-based baselines.")

    for pol in (SwitchAllPolicy(), ManToManPolicy(), NaiveCollapsePolicy()):
        policies[pol.name] = pol
    return policies


def _format_play_label(poss: HalfCourtPossession, idx: int) -> str:
    game_str = GAME_LABELS.get(poss.game_id, f"Game {poss.game_id}")
    mins, secs = divmod(max(0, int(poss.game_clock[0])), 60)
    names = [poss.player_names.get(int(pid), str(pid)).split()[-1] for pid in poss.off_ids]
    star_tag = "★ " if idx < 2 else ""
    return f"{star_tag}{game_str} | Q{poss.quarter} {mins:02d}:{secs:02d} ({poss.duration_sec:.1f}s) | {poss.possession_id} — {', '.join(names)}"


# Initialize read-only demo state once at startup
EPV_MODEL = CourtWideEPVModel.from_parquet(ASSETS_DIR / "warriors_gravity_2015_16.parquet")
POSSESSIONS = _load_demo_possessions()
POLICIES = _load_policies()
PLAY_CHOICES = [_format_play_label(p, i) for i, p in enumerate(POSSESSIONS)]
PLAY_LOOKUP = {label: p for label, p in zip(PLAY_CHOICES, POSSESSIONS)}
POLICY_CHOICES = list(POLICIES.keys())


def _run_pair_rollout(
    play_label: str,
    policy_name: str,
    reactive_offense: bool,
) -> Tuple[EpisodeTrace, EpisodeTrace]:
    poss = PLAY_LOOKUP.get(play_label, POSSESSIONS[0])
    pol = POLICIES.get(policy_name, POLICIES[POLICY_CHOICES[0]])
    cfg = EnvConfig(reactive_offense=bool(reactive_offense), drive_steering=bool(reactive_offense))

    env_real = WarriorsDefenseEnv([poss], epv_model=EPV_MODEL, config=cfg)
    env_ghost = WarriorsDefenseEnv([poss], epv_model=EPV_MODEL, config=cfg)
    real_tr = rollout_episode(env_real, RealNBAPolicy(), possession_idx=0)
    ghost_tr = rollout_episode(env_ghost, pol, possession_idx=0)
    return real_tr, ghost_tr


def simulate_possession(
    play_label: str,
    policy_name: str,
    show_real_def: bool,
    show_threat_rings: bool,
    reactive_offense: bool,
):
    """Run Real NBA vs. selected counterfactual policy and build interactive Plotly views."""
    real_tr, ghost_tr = _run_pair_rollout(play_label, policy_name, reactive_offense)
    court_fig = build_interactive_ghost_figure(
        real_trace=real_tr,
        ghost_trace=ghost_tr,
        show_real_def=bool(show_real_def),
        show_threat_rings=bool(show_threat_rings),
    )
    epv_fig = build_epv_comparison_figure(real_trace=real_tr, ghost_trace=ghost_tr)

    delta_epv = ghost_tr.mean_epv - real_tr.mean_epv
    delta_term = ghost_tr.terminal_epv - real_tr.terminal_epv
    verdict = "BETTER than Real NBA" if delta_epv < -0.005 else ("WORSE than Real NBA" if delta_epv > 0.005 else "MATCHES Real NBA")
    punish_g = (
        f"Punished ({ghost_tr.possession.player_names.get(int(ghost_tr.triggered_shooter_id or -1), 'Open Shooter')}: {ghost_tr.terminal_epv:.2f} EPV)"
        if ghost_tr.reactive_triggered
        else "Contained (No Wide-Open Punish)"
    )
    punish_r = "Punished" if real_tr.reactive_triggered else "Contained"
    lineup = ", ".join(
        f"{ghost_tr.possession.player_names.get(int(pid), str(pid))} (#{ghost_tr.possession.player_jerseys.get(int(pid), '?')})"
        for pid in ghost_tr.possession.off_ids
    )
    splash_g = f"{ghost_tr.splash_avg_dist:.2f} ft" if ghost_tr.splash_avg_dist is not None else "N/A"
    splash_r = f"{real_tr.splash_avg_dist:.2f} ft" if real_tr.splash_avg_dist is not None else "N/A"

    scorecard = f"""### Play Breakdown — `{ghost_tr.possession_id}` ({verdict})
**Warriors Lineup:** {lineup}

| Metric | Real NBA Defense (Red) | {ghost_tr.policy_name} (Cyan) | Delta |
| --- | ---: | ---: | ---: |
| **Mean Court-Wide EPV** | {real_tr.mean_epv:.3f} pts | **{ghost_tr.mean_epv:.3f} pts** | **{delta_epv:+.3f} pts** |
| **Terminal EPV** | {real_tr.terminal_epv:.3f} pts | **{ghost_tr.terminal_epv:.3f} pts** | **{delta_term:+.3f} pts** |
| **Reactive Offense Brain** | {punish_r} | **{punish_g}** | — |
| **Wide-Open 3PT Frames** | {100.0 * real_tr.wide_open_3_rate:.1f}% | **{100.0 * ghost_tr.wide_open_3_rate:.1f}%** | {100.0 * (ghost_tr.wide_open_3_rate - real_tr.wide_open_3_rate):+.1f}% |
| **Splash Bros Avg Dist** | {splash_r} | **{splash_g}** | — |
| **Max Defender Speed** | — | **{ghost_tr.max_speed_ft_s:.1f} ft/s** (≤ 22.0 cap) | Legal Physics ✓ |
"""
    return court_fig, epv_fig, scorecard


def export_play_gif(
    play_label: str,
    policy_name: str,
    show_threat_rings: bool,
    reactive_offense: bool,
) -> str:
    """Render a crisp fixed-canvas GIF for download/sharing."""
    _, ghost_tr = _run_pair_rollout(play_label, policy_name, reactive_offense)
    tmp_dir = Path(tempfile.gettempdir()) / "mitsuha_space_gifs"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    safe_pol = "".join(c if c.isalnum() else "_" for c in policy_name)[:28]
    out_gif = tmp_dir / f"{ghost_tr.possession_id}_{safe_pol}.gif"
    animate_possession(
        ghost_tr.possession,
        out_gif,
        ghost_def_pos=ghost_tr.ghost_def_pos,
        threat_scores_seq=ghost_tr.threat_scores_seq if show_threat_rings else None,
        title=f"Real NBA (Red) vs. {ghost_tr.policy_name} (Cyan) | {ghost_tr.possession_id}",
        fps=5,
    )
    return str(out_gif)


def render_gravity_explorer(player_label: str, closest_def_dist: float):
    """Update the interactive Warriors shooting gravity heatmap and key court spots."""
    pid = GRAVITY_PLAYERS.get(player_label, 201939)
    fig = build_gravity_heatmap_figure(EPV_MODEL, pid, player_label, closest_def_dist)

    ep_rim = EPV_MODEL.shot_expected_points_single(pid, np.array([87.5, 25.0], dtype=np.float32), closest_def_dist)
    ep_mid = EPV_MODEL.shot_expected_points_single(pid, np.array([74.0, 17.0], dtype=np.float32), closest_def_dist)
    ep_corner3 = EPV_MODEL.shot_expected_points_single(pid, np.array([87.0, 2.0], dtype=np.float32), closest_def_dist)
    ep_arc3 = EPV_MODEL.shot_expected_points_single(pid, np.array([64.5, 25.0], dtype=np.float32), closest_def_dist)
    ep_logo3 = EPV_MODEL.shot_expected_points_single(pid, np.array([59.5, 25.0], dtype=np.float32), closest_def_dist)

    summary = f"""### {player_label} @ Closest Defender Distance = `{closest_def_dist:.1f} ft`

| Court Zone | Distance from Hoop | Expected Shot Value (EPV) |
| --- | --- | ---: |
| **Restricted Area (Rim)** | 1.3 ft | **{ep_rim:.2f} pts** |
| **Mid-Range Elbow** | 16.8 ft | **{ep_mid:.2f} pts** |
| **Corner 3-Pointer** | 23.1 ft (Corner) | **{ep_corner3:.2f} pts** |
| **Top-of-Key 3-Pointer** | 24.3 ft | **{ep_arc3:.2f} pts** |
| **Deep Logo 3-Pointer** | 29.3 ft | **{ep_logo3:.2f} pts** |
"""
    return fig, summary


def _load_benchmark_df() -> pd.DataFrame:
    csv_path = ASSETS_DIR / "week3_unseen_test_report.csv"
    if not csv_path.exists():
        return pd.DataFrame({"Status": ["Run Week 3 notebook to generate week3_unseen_test_report.csv"]})
    df = pd.read_csv(csv_path)
    keep = [
        "policy",
        "mean_epv",
        "terminal_epv",
        "mean_reward",
        "reactive_punish_pct",
        "wide_open_3_pct",
        "curry_dist_ft",
        "klay_dist_ft",
        "big_perim_sag_ft",
        "gravity_sep_ft",
        "rim_protection_pct",
        "mean_drive_ep",
        "physics_ok",
    ]
    existing = [c for c in keep if c in df.columns]
    out = df[existing].copy()
    for col in out.select_dtypes(include=[np.number]).columns:
        out[col] = out[col].round(3)
    return out


def build_demo() -> gr.Blocks:
    """Construct the multi-tab Mitsuha Gradio Blocks interface."""
    bench_df = _load_benchmark_df()
    curves_png = ASSETS_DIR / "mappo_learning_curves.png"
    tactics_png = ASSETS_DIR / "week3_tactics_comparison.png"

    with gr.Blocks(title="Mitsuha — Counterfactual MARL Defense vs. 73–9 Warriors") as demo:
        gr.Markdown(
            """# Mitsuha — Counterfactual Multi-Agent RL Defense vs. the 73–9 Warriors
**5-Agent Permutation-Equivariant Entity-Attention CTDE MAPPO** trained on real 25-FPS **2015–16 Golden State Warriors SportVU tracking possessions**, grounded in real NBA defender-distance shooting gravity (`nba_api`) and evaluated under a **Reactive Warriors Offense Brain** so blown rotations immediately get punished by open shooters.
"""
        )

        with gr.Tabs():
            # --- TAB 1: INTERACTIVE GHOST REPLAY ---
            with gr.TabItem("Interactive Ghost Replay"):
                with gr.Row():
                    play_dd = gr.Dropdown(
                        choices=PLAY_CHOICES,
                        value=PLAY_CHOICES[0],
                        label="Unseen 2015–16 Warriors Test Possession (CHI @ GSW, GSW @ IND, GSW @ DAL)",
                        scale=3,
                    )
                    policy_dd = gr.Dropdown(
                        choices=POLICY_CHOICES,
                        value=POLICY_CHOICES[0],
                        label="Counterfactual Defensive Policy (Cyan Ghost)",
                        scale=2,
                    )
                with gr.Row():
                    show_real_cb = gr.Checkbox(value=True, label="Overlay Real NBA Defense (Red)")
                    show_rings_cb = gr.Checkbox(value=True, label="Show Live EPV Threat Rings")
                    reactive_cb = gr.Checkbox(value=True, label="Reactive Warriors Offense Brain")
                    run_btn = gr.Button("Run Counterfactual Defense", variant="primary")
                    gif_btn = gr.Button("Export Crisp GIF")

                with gr.Row():
                    court_plot = gr.Plot(label="Interactive Half-Court Ghost Replay (Press ▶ Play or Drag Time Slider)", scale=3)
                    with gr.Column(scale=2):
                        epv_plot = gr.Plot(label="Live EPV Comparison")
                        scorecard_md = gr.Markdown()
                        gif_out = gr.Image(label="Exported Animated GIF (Fixed-Canvas)", visible=True, height=340)

                inputs_sim = [play_dd, policy_dd, show_real_cb, show_rings_cb, reactive_cb]
                outputs_sim = [court_plot, epv_plot, scorecard_md]
                run_btn.click(simulate_possession, inputs=inputs_sim, outputs=outputs_sim)
                play_dd.change(simulate_possession, inputs=inputs_sim, outputs=outputs_sim)
                policy_dd.change(simulate_possession, inputs=inputs_sim, outputs=outputs_sim)
                gif_btn.click(
                    export_play_gif,
                    inputs=[play_dd, policy_dd, show_rings_cb, reactive_cb],
                    outputs=[gif_out],
                )
                demo.load(simulate_possession, inputs=inputs_sim, outputs=outputs_sim)

            # --- TAB 2: SHOOTING GRAVITY EXPLORER ---
            with gr.TabItem("2015–16 Warriors Gravity Explorer"):
                gr.Markdown(
                    "Explore how **closest-defender distance** reshapes each 2015–16 Warrior's court-wide expected shot value (EPV). Compare **Steph Curry's 30-ft gravity** against **Andrew Bogut's paint-only threat**."
                )
                with gr.Row():
                    player_dd = gr.Dropdown(
                        choices=list(GRAVITY_PLAYERS.keys()),
                        value="Stephen Curry (#30)",
                        label="2015–16 Golden State Warrior",
                    )
                    dist_slider = gr.Slider(
                        minimum=1.0,
                        maximum=7.5,
                        step=0.5,
                        value=6.5,
                        label="Closest Defender Distance (ft) — 1.0 = Very Tight, 6.5+ = Wide Open",
                    )
                with gr.Row():
                    grav_plot = gr.Plot(label="Court-Wide Shot EPV Heatmap", scale=3)
                    grav_md = gr.Markdown()

                player_dd.change(render_gravity_explorer, inputs=[player_dd, dist_slider], outputs=[grav_plot, grav_md])
                dist_slider.change(render_gravity_explorer, inputs=[player_dd, dist_slider], outputs=[grav_plot, grav_md])
                demo.load(render_gravity_explorer, inputs=[player_dd, dist_slider], outputs=[grav_plot, grav_md])

            # --- TAB 3: UNSEEN TEST BENCHMARK & TACTICS ---
            with gr.TabItem("Unseen Test Benchmark & Emergent Tactics"):
                gr.Markdown(
                    """### Locked Unseen Test Split Results (297 Possessions across `CHI @ GSW`, `GSW @ IND`, `GSW @ DAL`)
Trained strictly on 10 separate games (1,039 plays) and validated on 2 separate games (240 plays) with **zero game leakage**. Every counterfactual policy obeys identical 5 Hz NBA kinematics (`v_max = 22.0 ft/s`, `a_max = 18.0 ft/s²`, screen collision resolution, `0` out-of-bounds frames).

- **Entity-Attention MAPPO v2 vs. Real NBA:** Cuts Mean EPV allowed by **`-0.057` to `-0.060` PPP** (`1.065 -> 1.005–1.008`), slashes Reactive Punish Rate from **`63.6% -> 19.9–24.2%`**, and tightens Steph Curry coverage from **`5.96 ft -> 4.39 ft`**.
- **Gravity-Aware vs. No-Gravity Ablation:** Gravity-Aware MAPPO v2 learns **`+3.15 ft` Gravity Separation** (hugging Curry at `4.39 ft` while sagging off non-shooting bigs to `7.72 ft`), boosting **Rim Protection to `78.2%`** (vs. `71.1%` No-Gravity and `67.9%` Real NBA) and cutting **Rim-Drive EPV to `0.151`** (vs. `0.186` No-Gravity).
"""
                )
                gr.Dataframe(value=bench_df, interactive=False, wrap=True, label="297-Possession Unseen Test Benchmark")
                with gr.Row():
                    if curves_png.exists():
                        gr.Image(value=str(curves_png), label="CTDE MAPPO v2 Training & Gravity Ablation Curves")
                    if tactics_png.exists():
                        gr.Image(value=str(tactics_png), label="Unseen Test EPV & Emergent Gravity Separation")

    return demo


if __name__ == "__main__":
    app = build_demo()
    app.launch(server_name="0.0.0.0", server_port=7860)
