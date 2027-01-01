"""Regulation NBA half-court renderer and animated Ghost Replay visualizer.

Renders canonical right-basket half-court possessions (x in [47, 94], y in [0, 50])
with Warriors jersey numbers, real NBA defenders (Red), optional Mitsuha RL Ghost
defenders (Cyan), dynamic ball height scaling, and optional per-player EPV threat rings.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import Optional

import matplotlib
import numpy as np
from PIL import Image

if "ipykernel" not in sys.modules and "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, Rectangle

from src.parse_sportvu import HalfCourtPossession

# Palette (clean modern broadcast dark-slate & hardwood aesthetic)
BG_COLOR = "#0f172a"
COURT_COLOR = "#f5e6cc"
PAINT_COLOR = "#e8cfa6"
LINE_COLOR = "#334155"
GSW_BLUE = "#1d428a"
GSW_GOLD = "#ffc72c"
REAL_DEF_RED = "#dc2626"
GHOST_DEF_CYAN = "#06b6d4"
BALL_ORANGE = "#f97316"


def draw_half_court(ax: plt.Axes) -> plt.Axes:
    """Draw a regulation NBA right half-court (x in [47, 94], y in [0, 50] ft)."""
    ax.set_facecolor(BG_COLOR)

    # Hardwood floor
    floor = Rectangle((47.0, 0.0), 47.0, 50.0, facecolor=COURT_COLOR, edgecolor=LINE_COLOR, lw=2.0, zorder=0)
    ax.add_patch(floor)

    # Painted key (19 ft deep from baseline x=94 -> x=75; 16 ft wide -> y in [17, 33])
    paint = Rectangle((75.0, 17.0), 19.0, 16.0, facecolor=PAINT_COLOR, edgecolor=LINE_COLOR, lw=1.6, zorder=1)
    ax.add_patch(paint)

    # Inner lane lines (12 ft wide -> y in [19, 31])
    ax.plot([75.0, 94.0], [19.0, 19.0], color=LINE_COLOR, lw=1.0, alpha=0.65, zorder=1)
    ax.plot([75.0, 94.0], [31.0, 31.0], color=LINE_COLOR, lw=1.0, alpha=0.65, zorder=1)

    # Free-throw circle (radius 6 ft centered at (75, 25))
    ft_outer = Arc((75.0, 25.0), 12.0, 12.0, angle=0, theta1=90, theta2=270, color=LINE_COLOR, lw=1.6, zorder=2)
    ft_inner = Arc(
        (75.0, 25.0), 12.0, 12.0, angle=0, theta1=-90, theta2=90, color=LINE_COLOR, lw=1.2, ls="--", zorder=2
    )
    ax.add_patch(ft_outer)
    ax.add_patch(ft_inner)

    # Half-court center circle arc (radius 6 ft at (47, 25))
    center_arc = Arc((47.0, 25.0), 12.0, 12.0, angle=0, theta1=-90, theta2=90, color=LINE_COLOR, lw=1.6, zorder=2)
    ax.add_patch(center_arc)

    # 3-Point Line: corner lines at y=3 and y=47 (from baseline x=94 to x=80), arc radius 23.75 ft around (88.75, 25)
    # Intersection of circle (x - 88.75)^2 + (y - 25)^2 = 23.75^2 with y=3 (dy=22): dx = sqrt(23.75^2 - 22^2) = 8.948
    corner_x = 88.75 - float(np.sqrt(23.75**2 - 22.0**2))
    ax.plot([corner_x, 94.0], [3.0, 3.0], color=LINE_COLOR, lw=1.8, zorder=2)
    ax.plot([corner_x, 94.0], [47.0, 47.0], color=LINE_COLOR, lw=1.8, zorder=2)

    theta_deg = float(np.degrees(np.arcsin(22.0 / 23.75)))
    three_arc = Arc(
        (88.75, 25.0),
        2 * 23.75,
        2 * 23.75,
        angle=0,
        theta1=180.0 - theta_deg,
        theta2=180.0 + theta_deg,
        color=LINE_COLOR,
        lw=1.8,
        zorder=2,
    )
    ax.add_patch(three_arc)

    # Restricted area (4 ft arc around rim)
    restricted = Arc((88.75, 25.0), 8.0, 8.0, angle=0, theta1=90, theta2=270, color=LINE_COLOR, lw=1.4, zorder=2)
    ax.add_patch(restricted)

    # Backboard (6 ft wide at x=90) and Rim (radius 0.75 ft at (88.75, 25))
    ax.plot([90.0, 90.0], [22.0, 28.0], color="#1e293b", lw=3.0, zorder=3)
    rim = Circle((88.75, 25.0), radius=0.75, facecolor="none", edgecolor="#ea580c", lw=2.2, zorder=4)
    ax.add_patch(rim)

    ax.set_xlim(45.5, 95.5)
    ax.set_ylim(-1.5, 51.5)
    ax.set_aspect("equal")
    ax.axis("off")
    return ax


def render_frame(
    poss: HalfCourtPossession,
    frame_idx: int,
    ghost_def_pos: Optional[np.ndarray] = None,
    threat_scores: Optional[np.ndarray] = None,
    title: Optional[str] = None,
    ax: Optional[plt.Axes] = None,
) -> plt.Figure:
    """Render a single half-court frame with players, trails, ball, and optional Ghosts."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(8.0, 8.2), dpi=120)
        fig.patch.set_facecolor(BG_COLOR)
    else:
        fig = ax.figure
        ax.clear()

    draw_half_court(ax)

    # Short motion trails (last 6 frames = 1.2s)
    trail_start = max(0, frame_idx - 6)
    for j in range(5):
        ax.plot(
            poss.off_pos[trail_start : frame_idx + 1, j, 0],
            poss.off_pos[trail_start : frame_idx + 1, j, 1],
            color=GSW_BLUE,
            lw=1.6,
            alpha=0.35,
            zorder=3,
        )
        ax.plot(
            poss.def_pos[trail_start : frame_idx + 1, j, 0],
            poss.def_pos[trail_start : frame_idx + 1, j, 1],
            color=REAL_DEF_RED,
            lw=1.4,
            alpha=0.28,
            zorder=3,
        )
        if ghost_def_pos is not None:
            ax.plot(
                ghost_def_pos[trail_start : frame_idx + 1, j, 0],
                ghost_def_pos[trail_start : frame_idx + 1, j, 1],
                color=GHOST_DEF_CYAN,
                lw=1.6,
                ls="--",
                alpha=0.55,
                zorder=3,
            )

    # Optional per-player EPV threat rings under each Warrior
    if threat_scores is not None:
        for j in range(5):
            score = float(np.clip(threat_scores[j], 0.0, 1.5))
            if score > 0.25:
                ring = Circle(
                    tuple(poss.off_pos[frame_idx, j]),
                    radius=1.8 + 1.8 * score,
                    facecolor="#ef4444",
                    edgecolor="#ef4444",
                    alpha=min(0.42, 0.12 + 0.22 * score),
                    lw=1.5,
                    zorder=4,
                )
                ax.add_patch(ring)

    # Warriors (Offense - Blue fill, Gold outline)
    for j in range(5):
        x, y = poss.off_pos[frame_idx, j]
        pid = int(poss.off_ids[j])
        jersey = poss.player_jerseys.get(pid, str(j + 1))
        circle = Circle((x, y), radius=1.35, facecolor=GSW_BLUE, edgecolor=GSW_GOLD, lw=2.2, zorder=6)
        ax.add_patch(circle)
        ax.text(x, y, jersey, color="white", fontsize=8.5, fontweight="bold", ha="center", va="center", zorder=7)

    # Real NBA Defenders (Red)
    for j in range(5):
        x, y = poss.def_pos[frame_idx, j]
        pid = int(poss.def_ids[j])
        jersey = poss.player_jerseys.get(pid, f"D{j + 1}")
        alpha_def = 0.50 if ghost_def_pos is not None else 0.95
        circle = Circle(
            (x, y), radius=1.25, facecolor=REAL_DEF_RED, edgecolor="white", lw=1.6, alpha=alpha_def, zorder=5
        )
        ax.add_patch(circle)
        ax.text(
            x, y, jersey, color="white", fontsize=7.5, fontweight="bold", ha="center", va="center", alpha=alpha_def, zorder=6
        )

    # Optional Mitsuha RL Ghost Defenders (Cyan)
    if ghost_def_pos is not None:
        for j in range(5):
            x, y = ghost_def_pos[frame_idx, j]
            circle = Circle(
                (x, y), radius=1.28, facecolor=GHOST_DEF_CYAN, edgecolor="#ecfeff", lw=2.0, alpha=0.92, zorder=7
            )
            ax.add_patch(circle)
            ax.text(x, y, f"G{j + 1}", color="#0f172a", fontsize=7.5, fontweight="bold", ha="center", va="center", zorder=8)

    # Basketball (radius scales with ball height z so 3PT arcs pop visually!)
    bx, by, bz = poss.ball_pos[frame_idx]
    ball_r = 0.65 + 0.045 * float(np.clip(bz, 0.0, 18.0))
    ball = Circle((bx, by), radius=ball_r, facecolor=BALL_ORANGE, edgecolor="#431407", lw=1.5, zorder=9)
    ax.add_patch(ball)

    # Header HUD
    sc = float(poss.shot_clock[frame_idx])
    gc = float(poss.game_clock[frame_idx])
    mins, secs = divmod(max(0, int(gc)), 60)
    header = title or f"Mitsuha | GSW 2015-16 ({poss.possession_id})"
    ax.set_title(
        f"{header}\nQ{poss.quarter}  {mins:02d}:{secs:02d}   |   Shot Clock: {sc:4.1f}s   |   t = {frame_idx * poss.dt:.1f}s",
        color="#f8fafc",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )

    # Legend strip at bottom
    legend_text = "Blue/Gold: 73-9 Warriors   |   Red: Real NBA Defense"
    if ghost_def_pos is not None:
        legend_text += "   |   Cyan: Mitsuha RL Ghost"
    ax.text(70.5, -0.9, legend_text, color="#cbd5e1", fontsize=9.0, ha="center", va="top")

    return fig


def animate_possession(
    poss: HalfCourtPossession,
    output_gif_path: Path,
    ghost_def_pos: Optional[np.ndarray] = None,
    threat_scores_seq: Optional[np.ndarray] = None,
    title: Optional[str] = None,
    fps: int = 5,
) -> Path:
    """Render an entire half-court possession to a crisp fixed-canvas animated GIF."""
    output_gif_path = Path(output_gif_path)
    output_gif_path.parent.mkdir(parents=True, exist_ok=True)

    frames = []
    fig, ax = plt.subplots(figsize=(7.6, 8.2), dpi=110)
    fig.patch.set_facecolor(BG_COLOR)
    # Fixed subplot margins guarantee identical (W, H) pixels on every frame (no GIF stride shear)
    fig.subplots_adjust(left=0.03, right=0.97, top=0.87, bottom=0.05)

    try:
        base_size = None
        for i in range(poss.num_frames):
            threats = threat_scores_seq[i] if threat_scores_seq is not None else None
            render_frame(poss, i, ghost_def_pos=ghost_def_pos, threat_scores=threats, title=title, ax=ax)
            buf = io.BytesIO()
            fig.savefig(buf, format="png", facecolor=BG_COLOR)
            buf.seek(0)
            img = Image.open(buf).convert("RGB")
            if base_size is None:
                base_size = img.size
            elif img.size != base_size:
                img = img.resize(base_size, Image.Resampling.LANCZOS)
            frames.append(img)
            buf.close()
    finally:
        plt.close(fig)

    frame_duration_ms = int(round(1000.0 / max(1, fps)))
    frames[0].save(
        output_gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=frame_duration_ms,
        loop=0,
        optimize=False,
    )
    print(f"[ok] Saved animation ({len(frames)} frames @ {fps} fps) -> {output_gif_path}")
    return output_gif_path
