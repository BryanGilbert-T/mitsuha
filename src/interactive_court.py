"""Interactive Plotly half-court Ghost Replay, Live EPV Curve & Gravity Heatmap renderers.

Powers the Week 4 Gradio / Hugging Face Space app (`app.py`) with smooth
Play/Pause frame scrubbing, hover player telemetry, live red EPV threat rings,
and real-time 2015-16 Warriors defender-distance gravity heatmaps.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import plotly.graph_objects as go

from src.baselines import EpisodeTrace
from src.epv_model import CourtWideEPVModel
from src.parse_sportvu import RIGHT_HOOP

BG_COLOR = "#0f172a"
PANEL_COLOR = "#1e293b"
COURT_COLOR = "#f5e6cc"
PAINT_COLOR = "#e8cfa6"
LINE_COLOR = "#334155"
GSW_BLUE = "#1d428a"
GSW_GOLD = "#ffc72c"
REAL_DEF_RED = "#dc2626"
GHOST_DEF_CYAN = "#06b6d4"
BALL_ORANGE = "#f97316"


def _arc_svg_path(
    cx: float,
    cy: float,
    radius: float,
    theta1_deg: float,
    theta2_deg: float,
    n_pts: int = 48,
) -> str:
    """Build an SVG polyline path for a circular arc in Plotly court coordinates."""
    angles = np.radians(np.linspace(theta1_deg, theta2_deg, n_pts))
    xs = cx + radius * np.cos(angles)
    ys = cy + radius * np.sin(angles)
    pts = [f"{xs[0]:.3f},{ys[0]:.3f}"] + [f"L{x:.3f},{y:.3f}" for x, y in zip(xs[1:], ys[1:])]
    return "M" + " ".join(pts)


def build_half_court_shapes(draw_floor: bool = True) -> List[Dict]:
    """Return Plotly `layout.shapes` for a regulation NBA right half-court (47..94 x 0..50)."""
    shapes: List[Dict] = []

    if draw_floor:
        shapes.append(
            dict(
                type="rect",
                x0=47.0,
                y0=0.0,
                x1=94.0,
                y1=50.0,
                fillcolor=COURT_COLOR,
                line=dict(color=LINE_COLOR, width=2.2),
                layer="below",
            )
        )
        shapes.append(
            dict(
                type="rect",
                x0=75.0,
                y0=17.0,
                x1=94.0,
                y1=33.0,
                fillcolor=PAINT_COLOR,
                line=dict(color=LINE_COLOR, width=1.8),
                layer="below",
            )
        )
    else:
        shapes.append(
            dict(
                type="rect",
                x0=47.0,
                y0=0.0,
                x1=94.0,
                y1=50.0,
                fillcolor="rgba(0,0,0,0)",
                line=dict(color="#e2e8f0", width=2.0),
                layer="above",
            )
        )
        shapes.append(
            dict(
                type="rect",
                x0=75.0,
                y0=17.0,
                x1=94.0,
                y1=33.0,
                fillcolor="rgba(0,0,0,0)",
                line=dict(color="#e2e8f0", width=1.6),
                layer="above",
            )
        )

    line_col = LINE_COLOR if draw_floor else "#e2e8f0"
    layer_mode = "below" if draw_floor else "above"

    # Inner lane lines
    for y_lane in (19.0, 31.0):
        shapes.append(
            dict(
                type="line",
                x0=75.0,
                y0=y_lane,
                x1=94.0,
                y1=y_lane,
                line=dict(color=line_col, width=1.1),
                layer=layer_mode,
            )
        )

    # Free-throw circle (solid outer, dashed inner)
    shapes.append(
        dict(
            type="path",
            path=_arc_svg_path(75.0, 25.0, 6.0, 90.0, 270.0),
            line=dict(color=line_col, width=1.8),
            layer=layer_mode,
        )
    )
    shapes.append(
        dict(
            type="path",
            path=_arc_svg_path(75.0, 25.0, 6.0, -90.0, 90.0),
            line=dict(color=line_col, width=1.3, dash="dash"),
            layer=layer_mode,
        )
    )

    # Half-court center arc
    shapes.append(
        dict(
            type="path",
            path=_arc_svg_path(47.0, 25.0, 6.0, -90.0, 90.0),
            line=dict(color=line_col, width=1.8),
            layer=layer_mode,
        )
    )

    # 3-Point corner lines + 23.75 ft arc
    corner_x = 88.75 - float(np.sqrt(23.75**2 - 22.0**2))
    for y_c in (3.0, 47.0):
        shapes.append(
            dict(
                type="line",
                x0=corner_x,
                y0=y_c,
                x1=94.0,
                y1=y_c,
                line=dict(color=line_col, width=2.0),
                layer=layer_mode,
            )
        )
    theta_deg = float(np.degrees(np.arcsin(22.0 / 23.75)))
    shapes.append(
        dict(
            type="path",
            path=_arc_svg_path(88.75, 25.0, 23.75, 180.0 - theta_deg, 180.0 + theta_deg, n_pts=72),
            line=dict(color=line_col, width=2.0),
            layer=layer_mode,
        )
    )

    # Restricted area (4 ft arc)
    shapes.append(
        dict(
            type="path",
            path=_arc_svg_path(88.75, 25.0, 4.0, 90.0, 270.0, n_pts=32),
            line=dict(color=line_col, width=1.5),
            layer=layer_mode,
        )
    )

    # Backboard & rim
    shapes.append(
        dict(
            type="line",
            x0=90.0,
            y0=22.0,
            x1=90.0,
            y1=28.0,
            line=dict(color="#1e293b" if draw_floor else "#ffffff", width=3.2),
            layer="above",
        )
    )
    shapes.append(
        dict(
            type="circle",
            x0=88.0,
            y0=24.25,
            x1=89.5,
            y1=25.75,
            fillcolor="rgba(0,0,0,0)",
            line=dict(color="#ea580c", width=2.4),
            layer="above",
        )
    )
    return shapes


def _build_trail_xy(pos_seq: np.ndarray, t: int, lookback: int = 6) -> tuple[list, list]:
    """Flatten last `lookback` frames of `(T, 5, 2)` into None-separated Plotly polyline coords."""
    start = max(0, t - lookback)
    xs: list = []
    ys: list = []
    for j in range(5):
        xs.extend(pos_seq[start : t + 1, j, 0].tolist())
        ys.extend(pos_seq[start : t + 1, j, 1].tolist())
        xs.append(None)
        ys.append(None)
    return xs, ys


def _frame_traces(
    ghost_trace: EpisodeTrace,
    t: int,
    show_real_def: bool = True,
    show_threat_rings: bool = True,
) -> List[go.Scatter]:
    """Create the 7 synchronized Plotly traces for frame index `t`."""
    poss = ghost_trace.possession
    off_xy = ghost_trace.off_pos[t]
    ghost_xy = ghost_trace.ghost_def_pos[t]
    real_xy = poss.def_pos[min(t, poss.def_pos.shape[0] - 1)]
    ball_xyz = ghost_trace.ball_pos[t]
    threats = ghost_trace.threat_scores_seq[t]

    # Closest counterfactual defender distance to each Warrior (for hover telemetry)
    d_mat = np.linalg.norm(off_xy[:, None, :] - ghost_xy[None, :, :], axis=-1)
    closest_ghost = np.min(d_mat, axis=1)

    off_jerseys = [poss.player_jerseys.get(int(pid), str(j + 1)) for j, pid in enumerate(poss.off_ids)]
    off_names = [poss.player_names.get(int(pid), f"GSW #{off_jerseys[j]}") for j, pid in enumerate(poss.off_ids)]
    real_jerseys = [poss.player_jerseys.get(int(pid), f"D{j + 1}") for j, pid in enumerate(poss.def_ids)]
    real_names = [poss.player_names.get(int(pid), f"Def {j + 1}") for j, pid in enumerate(poss.def_ids)]

    # 0. Threat rings under Warriors
    if show_threat_rings:
        ring_sizes = [max(0.0, 22.0 + 36.0 * float(np.clip(sc, 0.0, 1.5))) if sc > 0.30 else 0.0 for sc in threats]
        ring_colors = [
            f"rgba(239, 68, 68, {min(0.45, 0.12 + 0.24 * float(np.clip(sc, 0.0, 1.5))):.2f})"
            if sc > 0.30
            else "rgba(239, 68, 68, 0.0)"
            for sc in threats
        ]
    else:
        ring_sizes = [0.0] * 5
        ring_colors = ["rgba(0,0,0,0)"] * 5

    t_rings = go.Scatter(
        x=off_xy[:, 0],
        y=off_xy[:, 1],
        mode="markers",
        marker=dict(size=ring_sizes, color=ring_colors, line=dict(color="rgba(239,68,68,0.45)", width=1.2)),
        hoverinfo="skip",
        name="EPV Threat Rings",
        showlegend=False,
    )

    # 1 & 2. Short motion trails
    ox_tr, oy_tr = _build_trail_xy(ghost_trace.off_pos, t)
    gx_tr, gy_tr = _build_trail_xy(ghost_trace.ghost_def_pos, t)
    t_off_trail = go.Scatter(
        x=ox_tr,
        y=oy_tr,
        mode="lines",
        line=dict(color="rgba(29, 66, 138, 0.35)", width=2.0),
        hoverinfo="skip",
        showlegend=False,
    )
    t_ghost_trail = go.Scatter(
        x=gx_tr,
        y=gy_tr,
        mode="lines",
        line=dict(color="rgba(6, 182, 212, 0.55)", width=2.0, dash="dot"),
        hoverinfo="skip",
        showlegend=False,
    )

    # 3. Real NBA Defenders (Red, semi-transparent when overlaid with Ghost)
    if show_real_def:
        t_real = go.Scatter(
            x=real_xy[:, 0],
            y=real_xy[:, 1],
            mode="markers+text",
            text=real_jerseys,
            textfont=dict(color="white", size=10, family="Arial Black"),
            marker=dict(
                size=22,
                color=REAL_DEF_RED,
                opacity=0.52,
                line=dict(color="white", width=1.5),
            ),
            hovertext=[f"Real NBA: {nm} (#{js})" for nm, js in zip(real_names, real_jerseys)],
            hoverinfo="text",
            name="Real NBA Defense",
        )
    else:
        t_real = go.Scatter(x=[], y=[], mode="markers", name="Real NBA Defense", showlegend=True)

    # 4. 73-9 Golden State Warriors (Blue fill, Gold border)
    t_off = go.Scatter(
        x=off_xy[:, 0],
        y=off_xy[:, 1],
        mode="markers+text",
        text=off_jerseys,
        textfont=dict(color="white", size=11, family="Arial Black"),
        marker=dict(size=25, color=GSW_BLUE, line=dict(color=GSW_GOLD, width=2.6)),
        hovertext=[
            f"<b>{nm} (#{js})</b><br>EPV Threat: {th:.2f} pts<br>Closest Ghost Def: {cd:.1f} ft"
            for nm, js, th, cd in zip(off_names, off_jerseys, threats, closest_ghost)
        ],
        hoverinfo="text",
        name="73-9 Warriors (Offense)",
    )

    # 5. Mitsuha / Counterfactual Ghost Defenders (Cyan)
    t_ghost = go.Scatter(
        x=ghost_xy[:, 0],
        y=ghost_xy[:, 1],
        mode="markers+text",
        text=[f"G{i + 1}" for i in range(5)],
        textfont=dict(color="#0f172a", size=10, family="Arial Black"),
        marker=dict(size=23, color=GHOST_DEF_CYAN, opacity=0.94, line=dict(color="#ecfeff", width=2.2)),
        hovertext=[
            f"<b>{ghost_trace.policy_name} (G{i + 1})</b><br>Pos: ({ghost_xy[i, 0]:.1f}, {ghost_xy[i, 1]:.1f})"
            for i in range(5)
        ],
        hoverinfo="text",
        name=ghost_trace.policy_name,
    )

    # 6. Basketball (scales with z height)
    ball_size = 13.0 + 0.9 * float(np.clip(ball_xyz[2], 0.0, 18.0))
    t_ball = go.Scatter(
        x=[float(ball_xyz[0])],
        y=[float(ball_xyz[1])],
        mode="markers",
        marker=dict(size=ball_size, color=BALL_ORANGE, line=dict(color="#431407", width=1.8)),
        hovertext=[f"Basketball (height z = {ball_xyz[2]:.1f} ft)"],
        hoverinfo="text",
        name="Ball",
    )

    return [t_rings, t_off_trail, t_ghost_trail, t_real, t_off, t_ghost, t_ball]


def build_interactive_ghost_figure(
    real_trace: EpisodeTrace,
    ghost_trace: EpisodeTrace,
    show_real_def: bool = True,
    show_threat_rings: bool = True,
) -> go.Figure:
    """Build an animated Plotly half-court Ghost Replay with Play/Pause + frame scrubber."""
    poss = ghost_trace.possession
    n_frames = poss.num_frames

    def _frame_title(idx: int) -> str:
        gc = float(poss.game_clock[idx])
        sc = float(poss.shot_clock[idx])
        mins, secs = divmod(max(0, int(gc)), 60)
        epv_g = float(ghost_trace.epv_seq[idx])
        epv_r = float(real_trace.epv_seq[min(idx, len(real_trace.epv_seq) - 1)])
        return (
            f"<b>{poss.possession_id}</b> | Q{poss.quarter} {mins:02d}:{secs:02d} | "
            f"Shot Clock: {sc:4.1f}s | t = {idx * poss.dt:.1f}s<br>"
            f"<span style='color:#06b6d4'>{ghost_trace.policy_name}: {epv_g:.2f} EPV</span>"
            f"   vs.   "
            f"<span style='color:#f87171'>Real NBA: {epv_r:.2f} EPV</span>"
        )

    init_traces = _frame_traces(ghost_trace, 0, show_real_def=show_real_def, show_threat_rings=show_threat_rings)
    frames: List[go.Frame] = []
    slider_steps: List[Dict] = []

    for idx in range(n_frames):
        name = f"{idx}"
        frames.append(
            go.Frame(
                name=name,
                data=_frame_traces(ghost_trace, idx, show_real_def=show_real_def, show_threat_rings=show_threat_rings),
                layout=dict(title=dict(text=_frame_title(idx))),
            )
        )
        slider_steps.append(
            dict(
                method="animate",
                label=f"{idx * poss.dt:.1f}s",
                args=[[name], dict(mode="immediate", frame=dict(duration=200, redraw=True), transition=dict(duration=0))],
            )
        )

    fig = go.Figure(data=init_traces, frames=frames)
    fig.update_layout(
        title=dict(text=_frame_title(0), font=dict(color="#f8fafc", size=13), x=0.5, y=0.96),
        paper_bgcolor=BG_COLOR,
        plot_bgcolor=BG_COLOR,
        shapes=build_half_court_shapes(draw_floor=True),
        xaxis=dict(range=[45.5, 95.5], showgrid=False, zeroline=False, visible=False, fixedrange=True),
        yaxis=dict(
            range=[-1.5, 51.5],
            showgrid=False,
            zeroline=False,
            visible=False,
            scaleanchor="x",
            scaleratio=1,
            fixedrange=True,
        ),
        height=640,
        margin=dict(l=16, r=16, t=78, b=88),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.04,
            xanchor="center",
            x=0.5,
            font=dict(color="#e2e8f0", size=11),
            bgcolor="rgba(15, 23, 42, 0.7)",
        ),
        updatemenus=[
            dict(
                type="buttons",
                direction="left",
                x=0.05,
                y=-0.10,
                xanchor="left",
                yanchor="top",
                bgcolor=PANEL_COLOR,
                bordercolor="#475569",
                font=dict(color="#f8fafc", size=11),
                buttons=[
                    dict(
                        label="▶ Play",
                        method="animate",
                        args=[
                            None,
                            dict(
                                frame=dict(duration=200, redraw=True),
                                fromcurrent=True,
                                transition=dict(duration=0),
                            ),
                        ],
                    ),
                    dict(
                        label="⏸ Pause",
                        method="animate",
                        args=[
                            [None],
                            dict(frame=dict(duration=0, redraw=False), mode="immediate", transition=dict(duration=0)),
                        ],
                    ),
                ],
            )
        ],
        sliders=[
            dict(
                active=0,
                x=0.25,
                len=0.72,
                y=-0.09,
                yanchor="top",
                currentvalue=dict(prefix="Time: ", font=dict(color="#cbd5e1", size=11)),
                font=dict(color="#94a3b8", size=9),
                bgcolor=PANEL_COLOR,
                bordercolor="#475569",
                steps=slider_steps,
            )
        ],
    )
    return fig


def build_epv_comparison_figure(
    real_trace: EpisodeTrace,
    ghost_trace: EpisodeTrace,
) -> go.Figure:
    """Build a crisp dark-slate Plotly live EPV time-series comparing Real NBA vs Ghost."""
    dt = float(ghost_trace.possession.dt)
    t_real = np.arange(len(real_trace.epv_seq)) * dt
    t_ghost = np.arange(len(ghost_trace.epv_seq)) * dt

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=t_real,
            y=real_trace.epv_seq,
            mode="lines+markers",
            name=f"Real NBA Defense (mean={real_trace.mean_epv:.3f})",
            line=dict(color=REAL_DEF_RED, width=2.4),
            marker=dict(size=5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=t_ghost,
            y=ghost_trace.epv_seq,
            mode="lines+markers",
            name=f"{ghost_trace.policy_name} (mean={ghost_trace.mean_epv:.3f})",
            line=dict(color=GHOST_DEF_CYAN, width=2.8),
            marker=dict(size=5),
        )
    )

    # Mark Reactive Brain punish trigger if it fired
    if ghost_trace.reactive_triggered:
        shooter_name = ghost_trace.possession.player_names.get(
            int(ghost_trace.triggered_shooter_id or -1), "Open Shooter"
        )
        fig.add_trace(
            go.Scatter(
                x=[float(t_ghost[-1])],
                y=[float(ghost_trace.terminal_epv)],
                mode="markers+text",
                text=[f"Punished ({shooter_name}: {ghost_trace.terminal_epv:.2f})"],
                textposition="top left",
                textfont=dict(color="#fbbf24", size=11),
                marker=dict(size=12, color="#f59e0b", symbol="star"),
                name="Reactive Brain Punish",
            )
        )

    fig.update_layout(
        title=dict(text="Live Court-Wide EPV Curve (Lower = Better Defense)", font=dict(color="#f8fafc", size=13)),
        paper_bgcolor=BG_COLOR,
        plot_bgcolor=PANEL_COLOR,
        xaxis=dict(title="Elapsed Possession Time (s)", color="#cbd5e1", gridcolor="rgba(148,163,184,0.18)"),
        yaxis=dict(
            title="Expected Points (EPV)",
            range=[0.45, 1.65],
            color="#cbd5e1",
            gridcolor="rgba(148,163,184,0.18)",
        ),
        height=310,
        margin=dict(l=52, r=20, t=46, b=46),
        legend=dict(orientation="h", y=-0.28, x=0.5, xanchor="center", font=dict(color="#e2e8f0", size=11)),
    )
    return fig


def build_gravity_heatmap_figure(
    epv_model: CourtWideEPVModel,
    player_id: int,
    player_name: str,
    closest_def_dist: float = 6.5,
) -> go.Figure:
    """Build an interactive Plotly half-court shot-EPV heatmap for any 2015-16 Warrior."""
    xs, ys, grid = epv_model.compute_court_heatmap(
        player_id=player_id,
        closest_def_dist=float(closest_def_dist),
        grid_nx=48,
        grid_ny=51,
    )

    fig = go.Figure(
        data=go.Heatmap(
            x=xs,
            y=ys,
            z=grid,
            colorscale="Inferno",
            zmin=0.15,
            zmax=1.60,
            colorbar=dict(
                title=dict(text="Shot EPV (pts)", font=dict(color="#f8fafc")),
                tickfont=dict(color="#cbd5e1"),
            ),
            hovertemplate="Court (x=%{x:.1f} ft, y=%{y:.1f} ft)<br><b>Expected Shot Value: %{z:.2f} pts</b><extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(
            text=f"<b>{player_name}</b> — Court-Wide Shot EPV (Closest Defender: {closest_def_dist:.1f} ft)",
            font=dict(color="#f8fafc", size=14),
            x=0.5,
        ),
        paper_bgcolor=BG_COLOR,
        plot_bgcolor=BG_COLOR,
        shapes=build_half_court_shapes(draw_floor=False),
        xaxis=dict(range=[46.5, 94.5], showgrid=False, zeroline=False, visible=False, fixedrange=True),
        yaxis=dict(
            range=[-0.5, 50.5],
            showgrid=False,
            zeroline=False,
            visible=False,
            scaleanchor="x",
            scaleratio=1,
            fixedrange=True,
        ),
        height=560,
        margin=dict(l=20, r=20, t=58, b=20),
    )
    return fig
