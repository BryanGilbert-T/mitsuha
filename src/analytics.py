"""Emergent basketball tactics analytics, gravity ablation metrics, and physics sanity checks.

Analyzes `EpisodeTrace` rollouts across Real NBA, rule-based baselines, No-Gravity MAPPO,
and Gravity-Aware MAPPO to quantify:
1. Shooter-specific gravity coverage (Curry/Klay vs. Draymond/Barnes vs. non-shooting bigs)
   and the Gravity Separation Index.
2. Off-ball passing-lane denial to the Splash Brothers & rim-drive suppression.
3. Emergent switching frequency & paint protection presence.
4. Strict NBA kinematics/legality sanity verification (speed, acceleration, bounds, overlap).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from src.baselines import EpisodeTrace
from src.epv_model import CURRY_ID, KLAY_ID, CourtWideEPVModel
from src.parse_sportvu import RIGHT_HOOP

DRAYMOND_ID = 203110
BARNES_ID = 203084
NON_SHOOTER_BIG_IDS = {101106, 203105}  # Andrew Bogut, Festus Ezeli


def _safe_mean(vals: Sequence[float]) -> float:
    return float(np.mean(vals)) if vals else float("nan")


def analyze_policy_tactics(
    traces: Sequence[EpisodeTrace],
    epv_model: Optional[CourtWideEPVModel] = None,
    v_max_limit: float = 22.05,
) -> Dict[str, Any]:
    """Compute emergent NBA tactical metrics & physics legality stats for one policy."""
    if not traces:
        raise ValueError("analyze_policy_tactics requires at least one EpisodeTrace.")
    epv = epv_model if epv_model is not None else CourtWideEPVModel()

    curry_dists: List[float] = []
    klay_dists: List[float] = []
    dray_dists: List[float] = []
    barnes_dists: List[float] = []
    non_shooter_perim_dists: List[float] = []

    splash_offball_pass_probs: List[float] = []
    drive_eps: List[float] = []
    rim_protector_frames = 0
    total_frames = 0
    total_switches = 0

    all_speeds: List[float] = []
    max_speed = 0.0
    max_accel = 0.0
    oob_frames = 0
    overlap_frames = 0

    for tr in traces:
        poss = tr.possession
        dt = float(poss.dt)
        t_len = tr.ghost_def_pos.shape[0]
        off_ids = [int(x) for x in poss.off_ids]

        # Kinematics & bounds sanity checks
        if t_len >= 2:
            vels = np.diff(tr.ghost_def_pos, axis=0) / max(dt, 1e-4)  # (T-1, 5, 2)
            speeds = np.linalg.norm(vels, axis=-1)
            all_speeds.extend(speeds.ravel().tolist())
            max_speed = max(max_speed, float(np.max(speeds)))
            if t_len >= 3:
                accels = np.linalg.norm(np.diff(vels, axis=0) / max(dt, 1e-4), axis=-1)
                max_accel = max(max_accel, float(np.max(accels)))

        prev_assign: Optional[np.ndarray] = None
        for t in range(t_len):
            total_frames += 1
            off_xy = tr.off_pos[t]
            def_xy = tr.ghost_def_pos[t]
            ball_xyz = tr.ball_pos[t]

            # Regulation NBA court bounds check (x in [0, 94], y in [0, 50] with 1.5 ft sideline margin)
            if (
                np.any(def_xy[:, 0] < -1.5)
                or np.any(def_xy[:, 0] > 95.5)
                or np.any(def_xy[:, 1] < -1.5)
                or np.any(def_xy[:, 1] > 51.5)
            ):
                oob_frames += 1

            # Defender stacking check
            pdist_def = np.linalg.norm(def_xy[:, None, :] - def_xy[None, :, :], axis=-1)
            np.fill_diagonal(pdist_def, 99.0)
            if float(np.min(pdist_def)) < 2.2:
                overlap_frames += 1

            # Rim protection check: at least one defender within 10 ft of hoop
            rim_dists_def = np.linalg.norm(def_xy - RIGHT_HOOP[None, :], axis=-1)
            if float(np.min(rim_dists_def)) <= 10.0:
                rim_protector_frames += 1

            # Matchup switching detection via Hungarian closest defender
            cost = np.linalg.norm(def_xy[:, None, :] - off_xy[None, :, :], axis=-1)
            _, assign = linear_sum_assignment(cost)
            if prev_assign is not None and not np.array_equal(assign, prev_assign):
                total_switches += int(np.sum(assign != prev_assign) // 2)
            prev_assign = assign

            # EPV breakdown for tactical spacing & pass-lane denial
            bd = epv.evaluate_state(
                off_pos=off_xy,
                def_pos=def_xy,
                ball_pos=ball_xyz,
                off_ids=off_ids,
                shot_clock=float(poss.shot_clock[t]),
            )
            drive_eps.append(float(bd.drive_ep))

            for j, pid in enumerate(off_ids):
                d_def = float(bd.closest_def_dist[j])
                d_rim = float(np.linalg.norm(off_xy[j] - RIGHT_HOOP))
                if pid == CURRY_ID:
                    curry_dists.append(d_def)
                    if j != bd.ball_handler_idx:
                        splash_offball_pass_probs.append(float(bd.pass_probs[j]))
                elif pid == KLAY_ID:
                    klay_dists.append(d_def)
                    if j != bd.ball_handler_idx:
                        splash_offball_pass_probs.append(float(bd.pass_probs[j]))
                elif pid == DRAYMOND_ID:
                    dray_dists.append(d_def)
                elif pid == BARNES_ID:
                    barnes_dists.append(d_def)
                elif pid in NON_SHOOTER_BIG_IDS and d_rim > 10.0:
                    non_shooter_perim_dists.append(d_def)

    curry_m = _safe_mean(curry_dists)
    klay_m = _safe_mean(klay_dists)
    splash_vals = [x for x in (curry_m, klay_m) if not np.isnan(x)]
    splash_m = float(np.mean(splash_vals)) if splash_vals else float("nan")
    non_shooter_m = _safe_mean(non_shooter_perim_dists)
    gravity_sep = (
        float(non_shooter_m - splash_m)
        if not (np.isnan(non_shooter_m) or np.isnan(splash_m))
        else float("nan")
    )

    p95_speed = float(np.percentile(all_speeds, 95)) if all_speeds else 0.0
    physics_ok = (max_speed <= v_max_limit) and (oob_frames == 0)

    return {
        "policy": traces[0].policy_name,
        "episodes": len(traces),
        "mean_epv": float(np.mean([tr.mean_epv for tr in traces])),
        "terminal_epv": float(np.mean([tr.terminal_epv for tr in traces])),
        "mean_reward": float(np.mean([tr.total_reward for tr in traces])),
        "reactive_punish_pct": 100.0 * float(np.mean([tr.reactive_triggered for tr in traces])),
        "wide_open_3_pct": 100.0 * float(np.mean([tr.wide_open_3_rate for tr in traces])),
        "curry_dist_ft": curry_m,
        "klay_dist_ft": klay_m,
        "draymond_dist_ft": _safe_mean(dray_dists),
        "barnes_dist_ft": _safe_mean(barnes_dists),
        "big_perim_sag_ft": non_shooter_m,
        "gravity_sep_ft": gravity_sep,
        "splash_pass_openness": _safe_mean(splash_offball_pass_probs),
        "mean_drive_ep": _safe_mean(drive_eps),
        "rim_protection_pct": 100.0 * rim_protector_frames / max(1, total_frames),
        "switches_per_poss": total_switches / max(1, len(traces)),
        "p95_speed_ft_s": p95_speed,
        "max_speed_ft_s": max_speed,
        "max_accel_ft_s2": max_accel,
        "overlap_pct": 100.0 * overlap_frames / max(1, total_frames),
        "oob_frames": oob_frames,
        "physics_ok": physics_ok,
    }


def build_tactics_report(
    traces_by_policy: Dict[str, Sequence[EpisodeTrace]],
    epv_model: Optional[CourtWideEPVModel] = None,
) -> pd.DataFrame:
    """Build a unified tactical & physics-sanity comparison table across all policies."""
    rows = [
        analyze_policy_tactics(traces, epv_model=epv_model)
        for traces in traces_by_policy.values()
        if traces
    ]
    return pd.DataFrame(rows)


def plot_learning_curves(
    histories: Dict[str, List[Dict[str, Any]]],
    output_path: Optional[Path] = None,
    baseline_val_epv: Optional[float] = None,
    baseline_val_reward: Optional[float] = None,
) -> Optional[Path]:
    """Plot CTDE MAPPO validation Reward, Mean EPV, Reactive Punish %, and Critic Explained Variance."""
    import matplotlib

    if "ipykernel" not in sys.modules and "inline" not in matplotlib.get_backend().lower():
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bg = "#0f172a"
    panel = "#1e293b"
    palette = ["#06b6d4", "#f59e0b", "#a855f7", "#22c55e"]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), dpi=120)
    fig.patch.set_facecolor(bg)

    specs = [
        ("val_reward", "Held-Out Validation Reward (Higher = Better)", baseline_val_reward, "Switch-All Baseline"),
        ("val_mean_epv", "Held-Out Mean EPV Allowed (Lower = Better)", baseline_val_epv, "Switch-All Baseline"),
        ("val_punish_pct", "Reactive Punish Rate % (Lower = Better)", None, None),
        ("explained_var", "Centralized Critic Explained Variance", None, None),
    ]

    for ax, (metric, title, ref_val, ref_label) in zip(axes.ravel(), specs):
        ax.set_facecolor(panel)
        for idx, (label, hist) in enumerate(histories.items()):
            pts = [(h["agent_steps"] / 1e3, h[metric]) for h in hist if metric in h and not np.isnan(h[metric])]
            if not pts:
                continue
            xs, ys = zip(*pts)
            ax.plot(xs, ys, lw=2.3, marker="o" if len(xs) <= 20 else None, ms=4, color=palette[idx % len(palette)], label=label)

        if ref_val is not None:
            ax.axhline(ref_val, color="#ef4444", ls="--", lw=1.6, label=ref_label)

        ax.set_title(title, color="#f8fafc", fontsize=11, fontweight="bold")
        ax.set_xlabel("Agent Environment Steps (thousands)", color="#cbd5e1", fontsize=9.5)
        ax.tick_params(colors="#cbd5e1")
        ax.grid(alpha=0.22, color="#94a3b8")
        for spine in ax.spines.values():
            spine.set_color("#334155")
        ax.legend(facecolor=bg, edgecolor="#334155", labelcolor="#f8fafc", fontsize=8.5)

    fig.suptitle("Mitsuha — CTDE MAPPO Training & Gravity Ablation Curves", color="#f8fafc", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, facecolor=bg, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_tactics_comparison(
    report_df: pd.DataFrame,
    output_path: Optional[Path] = None,
) -> Optional[Path]:
    """Plot shooter-specific gravity spacing and EPV / Reactive Punish comparison across policies."""
    import matplotlib

    if "ipykernel" not in sys.modules and "inline" not in matplotlib.get_backend().lower():
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bg = "#0f172a"
    panel = "#1e293b"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.4), dpi=120)
    fig.patch.set_facecolor(bg)

    policies = list(report_df["policy"])
    x = np.arange(len(policies))

    # Left panel: Mean EPV vs Terminal EPV
    ax1.set_facecolor(panel)
    w = 0.36
    ax1.bar(x - w / 2, report_df["mean_epv"], width=w, color="#06b6d4", label="Mean EPV")
    ax1.bar(x + w / 2, report_df["terminal_epv"], width=w, color="#f97316", label="Terminal EPV")
    ax1.set_xticks(x)
    ax1.set_xticklabels(policies, rotation=22, ha="right", color="#e2e8f0", fontsize=8.5)
    ax1.set_ylabel("Expected Points Allowed (Lower = Better)", color="#cbd5e1")
    ax1.set_title("Unseen Test Split — EPV Allowed by Policy", color="#f8fafc", fontsize=11.5, fontweight="bold")
    ax1.tick_params(colors="#cbd5e1")
    ax1.grid(axis="y", alpha=0.22, color="#94a3b8")
    ax1.legend(facecolor=bg, edgecolor="#334155", labelcolor="#f8fafc")

    # Right panel: Emergent Gravity Spacing (Curry vs Klay vs Non-Shooting Bigs)
    ax2.set_facecolor(panel)
    w3 = 0.25
    ax2.bar(x - w3, report_df["curry_dist_ft"], width=w3, color="#3b82f6", label="Steph Curry (#30)")
    ax2.bar(x, report_df["klay_dist_ft"], width=w3, color="#ffc72c", label="Klay Thompson (#11)")
    ax2.bar(x + w3, report_df["big_perim_sag_ft"], width=w3, color="#94a3b8", label="Non-Shooter Bigs (Perim)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(policies, rotation=22, ha="right", color="#e2e8f0", fontsize=8.5)
    ax2.set_ylabel("Avg Closest Defender Distance (ft)", color="#cbd5e1")
    ax2.set_title("Emergent Shooter Gravity Separation", color="#f8fafc", fontsize=11.5, fontweight="bold")
    ax2.tick_params(colors="#cbd5e1")
    ax2.grid(axis="y", alpha=0.22, color="#94a3b8")
    ax2.legend(facecolor=bg, edgecolor="#334155", labelcolor="#f8fafc")

    for ax in (ax1, ax2):
        for spine in ax.spines.values():
            spine.set_color("#334155")

    fig.suptitle("Mitsuha — Unseen Test Benchmark & Emergent NBA Tactics", color="#f8fafc", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, facecolor=bg, bbox_inches="tight")
    plt.close(fig)
    return output_path
