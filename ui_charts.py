"""Plotly visualization builders for the CVRP Decision-Support UI."""

from __future__ import annotations

import plotly.graph_objects as go

from solver import SolveResult
from vrp_io import VRPInstance

# Distinct, high-contrast palette for vehicle routes
ROUTE_PALETTE = [
    "#5B52E5",
    "#0EA5E9",
    "#10B981",
    "#F59E0B",
    "#EC4899",
    "#8B5CF6",
    "#14B8A6",
    "#F97316",
    "#6366F1",
    "#84CC16",
    "#E11D48",
    "#06B6D4",
]


def make_kpi_bar_sparkline(utilizations: list[float]) -> go.Figure:
    """Mini bar sparkline for the Fleet Utilization KPI card."""
    vals = utilizations[:18] if utilizations else [0.0]
    colors = [
        "#5B52E5" if v >= 85 else ("#8B84F0" if v >= 65 else "#C7C4FA")
        for v in vals
    ]
    fig = go.Figure(
        go.Bar(
            x=list(range(1, len(vals) + 1)),
            y=vals,
            marker_color=colors,
            marker_line_width=0,
            hovertemplate="Veh %{x}: %{y:.1f}%<extra></extra>",
        )
    )
    fig.update_layout(
        height=76,
        margin=dict(l=0, r=0, t=4, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False, range=[0, 108]),
        bargap=0.35,
        showlegend=False,
    )
    return fig


def make_kpi_line_sparkline(result: SolveResult) -> go.Figure:
    """Mini convergence sparkline for the Optimization Speed KPI card."""
    pts = result.convergence_history
    if not pts:
        xs = [0.0, result.elapsed_sec]
        ys = [result.total_distance, result.total_distance]
    else:
        xs = [p.elapsed_sec for p in pts]
        ys = [p.total_distance for p in pts]

    fig = go.Figure(
        go.Scatter(
            x=xs,
            y=ys,
            mode="lines+markers",
            line=dict(color="#5B52E5", width=2.2),
            marker=dict(size=4.5, color="#FFFFFF", line=dict(color="#5B52E5", width=1.6)),
            hovertemplate="t=%{x:.2f}s<br>Dist=%{y:,}<extra></extra>",
        )
    )
    fig.update_layout(
        height=76,
        margin=dict(l=2, r=2, t=6, b=2),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        showlegend=False,
    )
    return fig


def make_route_map(
    instance: VRPInstance,
    result: SolveResult,
    selected_vehicle_id: int | None = None,
    view_mode: str = "Light Operational Map",
    show_all_edges: bool = True,
) -> go.Figure:
    """Interactive route map supporting Light Operational and Dark Network Topology modes."""
    is_dark = view_mode == "Dark Network Topology"
    bg_color = "#1C1D22" if is_dark else "#FFFFFF"
    grid_color = "rgba(255,255,255,0.06)" if is_dark else "rgba(20,22,37,0.06)"
    text_color = "#E5E7EB" if is_dark else "#141625"

    fig = go.Figure()
    route_metrics = result.validation.route_metrics

    # Draw routes
    for rm in route_metrics:
        v_id = rm.vehicle_id
        color = ROUTE_PALETTE[(v_id - 1) % len(ROUTE_PALETTE)]
        is_selected = selected_vehicle_id is None or selected_vehicle_id == v_id

        xs: list[float] = []
        ys: list[float] = []
        hover_texts: list[str] = []
        cum_load = 0

        for pos, nid in enumerate(rm.node_sequence):
            idx = instance.id_to_idx[nid]
            x = float(instance.coords[idx, 0])
            y = float(instance.coords[idx, 1])
            dem = int(instance.demands[idx])
            if pos > 0 and pos < len(rm.node_sequence) - 1:
                cum_load += dem
            xs.append(x)
            ys.append(y)
            if nid == instance.depot_id:
                hover_texts.append(f"Depot #{nid}<br>Vehicle #{v_id}")
            else:
                hover_texts.append(
                    f"Customer #{nid}<br>"
                    f"Vehicle #{v_id} (Stop {pos}/{rm.customer_count})<br>"
                    f"Demand: {dem} | Cum Load: {cum_load}/{rm.capacity}"
                )

        if selected_vehicle_id is None:
            line_opacity = 0.62 if is_dark else 0.72
            line_width = 1.4 if is_dark else 1.7
            marker_size = 5.5 if is_dark else 6.0
        elif is_selected:
            line_opacity = 0.98
            line_width = 3.0
            marker_size = 8.5
        else:
            if not show_all_edges:
                continue
            line_opacity = 0.14 if is_dark else 0.12
            line_width = 0.9
            marker_size = 4.0

        # Edge trace
        fig.add_trace(
            go.Scattergl(
                x=xs,
                y=ys,
                mode="lines",
                line=dict(color=color, width=line_width),
                opacity=line_opacity,
                name=f"Veh #{v_id} ({rm.distance:,})",
                hoverinfo="skip",
                showlegend=False,
            )
        )

        # Customer node trace (exclude depot endpoints)
        if len(xs) > 2:
            fig.add_trace(
                go.Scattergl(
                    x=xs[1:-1],
                    y=ys[1:-1],
                    mode="markers",
                    marker=dict(
                        size=marker_size,
                        color=color,
                        opacity=0.95 if is_selected else 0.28,
                        line=dict(
                            width=1.0 if is_selected else 0.0,
                            color="#1C1D22" if is_dark else "#FFFFFF",
                        ),
                    ),
                    text=hover_texts[1:-1],
                    hovertemplate="%{text}<extra></extra>",
                    name=f"Veh #{v_id}",
                    showlegend=False,
                )
            )

    # Depot marker (bold central hub)
    dx = float(instance.coords[instance.depot_idx, 0])
    dy = float(instance.coords[instance.depot_idx, 1])
    fig.add_trace(
        go.Scatter(
            x=[dx],
            y=[dy],
            mode="markers+text",
            marker=dict(
                size=16,
                color="#A3E635" if is_dark else "#141625",
                symbol="star",
                line=dict(width=2, color="#1C1D22" if is_dark else "#FFFFFF"),
            ),
            text=["DEPOT"],
            textposition="top center",
            textfont=dict(
                size=11,
                color="#A3E635" if is_dark else "#141625",
                family="sans-serif",
            ),
            hovertemplate=(
                f"<b>Central Depot #{instance.depot_id}</b><br>"
                f"Coords: ({dx:.0f}, {dy:.0f})<br>"
                f"Vehicles: {result.num_vehicles}<extra></extra>"
            ),
            name="Depot",
            showlegend=False,
        )
    )

    fig.update_layout(
        height=560,
        margin=dict(l=16, r=16, t=16, b=16),
        paper_bgcolor=bg_color,
        plot_bgcolor=bg_color,
        font=dict(color=text_color),
        xaxis=dict(
            showgrid=True,
            gridcolor=grid_color,
            zeroline=False,
            title="X Coordinate",
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor=grid_color,
            zeroline=False,
            scaleanchor="x",
            scaleratio=1,
            title="Y Coordinate",
        ),
        hovermode="closest",
    )
    return fig


def make_convergence_chart(
    result: SolveResult,
    baseline_result: SolveResult | None = None,
) -> go.Figure:
    """Plot Best Distance vs Elapsed Time (s)."""
    fig = go.Figure()

    def add_series(res: SolveResult, label: str, color: str, dash: str = "solid") -> None:
        pts = res.convergence_history
        if not pts:
            xs = [0.0, res.elapsed_sec]
            ys = [res.total_distance, res.total_distance]
        else:
            xs = [p.elapsed_sec for p in pts] + [res.elapsed_sec]
            ys = [p.total_distance for p in pts] + [pts[-1].total_distance]
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines+markers",
                name=label,
                line=dict(color=color, width=2.5, dash=dash, shape="hv"),
                marker=dict(size=5, color=color),
                hovertemplate=f"{label}<br>Time: %{{x:.2f}}s<br>Distance: %{{y:,}}<extra></extra>",
            )
        )

    add_series(result, f"Current ({result.total_distance:,})", "#5B52E5")
    if baseline_result is not None:
        add_series(
            baseline_result,
            f"Baseline ({baseline_result.total_distance:,})",
            "#94A3B8",
            dash="dot",
        )

    fig.update_layout(
        height=320,
        margin=dict(l=12, r=12, t=24, b=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(title="Elapsed Time (s)", gridcolor="rgba(20,22,37,0.07)"),
        yaxis=dict(title="Total Integer Distance", gridcolor="rgba(20,22,37,0.07)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def make_utilization_chart(result: SolveResult) -> go.Figure:
    """Bar chart of vehicle capacity utilization (%) across the fleet."""
    rms = result.validation.route_metrics
    vehs = [f"V{r.vehicle_id}" for r in rms]
    utils = [r.utilization_pct for r in rms]
    loads = [r.load for r in rms]
    dists = [r.distance for r in rms]
    colors = [
        "#5B52E5" if u >= 90 else ("#0EA5E9" if u >= 75 else "#F59E0B")
        for u in utils
    ]

    fig = go.Figure(
        go.Bar(
            x=vehs,
            y=utils,
            marker_color=colors,
            customdata=list(zip(loads, dists)),
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Utilization: %{y:.1f}%<br>"
                "Load: %{customdata[0]}<br>"
                "Distance: %{customdata[1]:,}<extra></extra>"
            ),
        )
    )
    fig.add_hline(y=100, line_dash="dash", line_color="#EF4444", annotation_text="100% Cap")
    fig.update_layout(
        height=300,
        margin=dict(l=12, r=12, t=24, b=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(title="Capacity Utilization (%)", range=[0, 112], gridcolor="rgba(20,22,37,0.07)"),
        xaxis=dict(title="Vehicle"),
        showlegend=False,
    )
    return fig
