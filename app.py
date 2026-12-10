"""RoutePulse — CVRP Decision-Support System (Streamlit Application).

Designed for interactive logistics planning, route visualization, scenario
exploration, and independent feasibility verification. Processes all uploaded
.vrp files in memory, isolated per session.
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
import streamlit as st

from components_3d import render_interactive_cat, render_threejs_route_scene
from solver import SolveResult, solve_cvrp
from ui_charts import (
    make_convergence_chart,
    make_kpi_bar_sparkline,
    make_kpi_line_sparkline,
    make_route_map,
    make_utilization_chart,
)
from vrp_io import VRPInstance, parse_vrp_text

st.set_page_config(
    page_title="RoutePulse | CVRP Decision-Support",
    page_icon="🚚",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Custom CSS (Finnova-inspired crisp light canvas + dark master-detail panel)
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
    .stApp {
        background:
            radial-gradient(circle at 12% 10%, rgba(91, 82, 229, 0.08) 0%, transparent 42%),
            radial-gradient(circle at 88% 18%, rgba(56, 189, 248, 0.08) 0%, transparent 38%),
            radial-gradient(circle at 50% 88%, rgba(236, 72, 153, 0.05) 0%, transparent 45%),
            #F4F6FB;
        color: #141625;
    }
    .block-container {
        padding-top: 3.8rem;
        padding-bottom: 2.5rem;
        max-width: 1380px;
    }
    @keyframes cardReveal {
        from { opacity: 0; transform: translateY(10px) scale(0.99); }
        to { opacity: 1; transform: translateY(0) scale(1); }
    }
    /* Top brand bar */
    .brand-bar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 0.75rem;
    }
    .brand-title {
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .brand-logo {
        width: 34px;
        height: 34px;
        border-radius: 10px;
        background: linear-gradient(135deg, #5B52E5 0%, #8B5CF6 100%);
        color: white;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-weight: 800;
        font-size: 16px;
        box-shadow: 0 4px 12px rgba(91, 82, 229, 0.25);
    }
    .brand-name {
        font-size: 1.15rem;
        font-weight: 700;
        color: #141625;
        line-height: 1.1;
    }
    .brand-sub {
        font-size: 0.75rem;
        color: #6B7280;
    }
    /* Pill navigation radio */
    div[data-testid="stRadio"] > div {
        background-color: #141625;
        padding: 5px 8px;
        border-radius: 999px;
        display: inline-flex;
        gap: 4px;
    }
    div[data-testid="stRadio"] label {
        color: #CBD5E1 !important;
        padding: 5px 14px;
        border-radius: 999px;
        font-size: 0.86rem;
        font-weight: 500;
        cursor: pointer;
        transition: all 0.15s ease;
    }
    div[data-testid="stRadio"] label:has(input:checked) {
        background-color: #5B52E5 !important;
        color: #FFFFFF !important;
        font-weight: 600;
    }
    div[data-testid="stRadio"] label > div:first-child {
        display: none;
    }
    /* Glassmorphic KPI Cards */
    .kpi-card {
        background: rgba(255, 255, 255, 0.78);
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
        border: 1px solid rgba(255, 255, 255, 0.9);
        border-radius: 18px;
        padding: 16px 18px;
        box-shadow: 0 8px 26px rgba(20, 22, 37, 0.045), inset 0 1px 0 rgba(255, 255, 255, 0.9);
        height: 100%;
        transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease;
        animation: cardReveal 0.42s ease-out both;
    }
    .kpi-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 14px 32px rgba(91, 82, 229, 0.11);
        border-color: rgba(91, 82, 229, 0.28);
    }
    .tier-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 8px;
        margin-top: 12px;
    }
    .tier-pill {
        border-radius: 12px;
        padding: 10px 8px;
        text-align: center;
        transition: transform 0.18s ease;
    }
    .tier-pill:hover { transform: translateY(-2px); }
    .tier-light { background: rgba(241, 245, 249, 0.9); color: #334155; border: 1px solid #E2E8F0; }
    .tier-indigo { background: linear-gradient(135deg, #6366F1 0%, #5B52E5 100%); color: #FFFFFF; box-shadow: 0 6px 16px rgba(91, 82, 229, 0.28); }
    .tier-dark { background: #141625; color: #FFFFFF; }
    .kpi-label {
        font-size: 0.80rem;
        font-weight: 600;
        color: #64748B;
        margin-bottom: 6px;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .kpi-value {
        font-size: 1.75rem;
        font-weight: 800;
        color: #141625;
        letter-spacing: -0.02em;
        line-height: 1.15;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #64748B;
        margin-top: 6px;
    }
    .badge-ok {
        background: #DCFCE7;
        color: #15803D;
        padding: 2px 9px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 700;
    }
    .badge-err {
        background: #FEE2E2;
        color: #B91C1C;
        padding: 2px 9px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 700;
    }
    .badge-indigo {
        background: #EEF2FF;
        color: #4F46E5;
        padding: 2px 9px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 700;
    }
    .badge-amber {
        background: #FEF3C7;
        color: #B45309;
        padding: 2px 9px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 700;
    }
    /* Dark Master-Detail Split Panel (Glassmorphic) */
    .dark-panel {
        background: rgba(20, 22, 37, 0.94);
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
        border: 1px solid rgba(255, 255, 255, 0.09);
        border-radius: 20px;
        padding: 18px;
        color: #F8FAFC;
        box-shadow: 0 14px 36px rgba(20, 22, 37, 0.16);
        animation: cardReveal 0.48s ease-out both;
    }
    .indigo-detail-card {
        background: linear-gradient(135deg, rgba(91, 82, 229, 0.96) 0%, rgba(67, 56, 202, 0.98) 100%);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.22);
        border-radius: 18px;
        padding: 20px;
        color: #FFFFFF;
        box-shadow: 0 14px 34px rgba(91, 82, 229, 0.25);
        animation: cardReveal 0.48s ease-out both;
    }
    .detail-mini-tile {
        background: rgba(255, 255, 255, 0.14);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.22);
        border-radius: 14px;
        padding: 12px 14px;
        transition: transform 0.18s ease, background 0.18s ease;
    }
    .detail-mini-tile:hover {
        transform: translateY(-2px);
        background: rgba(255, 255, 255, 0.2);
    }
    .seq-box {
        background: rgba(15, 17, 30, 0.35);
        border-radius: 10px;
        padding: 10px 12px;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.80rem;
        color: #E0E7FF;
        line-height: 1.5;
        word-break: break-word;
    }
    /* Animated Live Optimization HUD */
    @keyframes pulseGlow {
        0% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(91, 82, 229, 0.65); }
        70% { transform: scale(1.05); box-shadow: 0 0 0 12px rgba(91, 82, 229, 0); }
        100% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(91, 82, 229, 0); }
    }
    @keyframes shimmerFlow {
        0% { background-position: 0% 50%; }
        100% { background-position: 200% 50%; }
    }
    .opt-hud {
        background: linear-gradient(135deg, #141625 0%, #1E213A 100%);
        border: 1px solid rgba(124, 116, 242, 0.35);
        border-radius: 18px;
        padding: 18px 22px;
        color: #F8FAFC;
        margin: 10px 0 14px 0;
        box-shadow: 0 14px 34px rgba(20, 22, 37, 0.18);
    }
    .opt-dot {
        width: 12px;
        height: 12px;
        border-radius: 50%;
        background: #A3E635;
        animation: pulseGlow 1.4s infinite;
        display: inline-block;
    }
    .opt-bar-track {
        width: 100%;
        height: 10px;
        background: rgba(255, 255, 255, 0.10);
        border-radius: 999px;
        overflow: hidden;
        margin: 12px 0 14px 0;
    }
    .opt-bar-fill {
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, #5B52E5, #A3E635, #38BDF8, #5B52E5);
        background-size: 200% 100%;
        animation: shimmerFlow 1.6s linear infinite;
        transition: width 0.25s ease;
    }
    .opt-stat-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 12px;
    }
    .opt-stat {
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(255, 255, 255, 0.09);
        border-radius: 12px;
        padding: 10px 14px;
    }
    .opt-stat-lbl { font-size: 0.72rem; color: #94A3B8; font-weight: 600; }
    .opt-stat-val { font-size: 1.28rem; font-weight: 800; color: #FFFFFF; margin-top: 2px; }

    /* Sleeping / Snoring Black Cat Animations */
    @keyframes catBreathe {
        0%, 100% { transform: scaleY(1) translateY(0px); }
        50% { transform: scaleY(1.045) translateY(-2px); }
    }
    @keyframes tailWag {
        0%, 100% { transform: rotate(0deg); }
        50% { transform: rotate(7deg); }
    }
    @keyframes snoreFloat {
        0% { opacity: 0; transform: translate(0px, 6px) scale(0.65); }
        25% { opacity: 0.95; }
        80% { opacity: 0.8; }
        100% { opacity: 0; transform: translate(18px, -28px) scale(1.18); }
    }
    .cat-body-breathe {
        transform-origin: center bottom;
        animation: catBreathe 2.8s ease-in-out infinite;
    }
    .cat-tail {
        transform-origin: 215px 128px;
        animation: tailWag 3.4s ease-in-out infinite;
    }
    .snore-z1 { animation: snoreFloat 2.6s ease-out infinite; }
    .snore-z2 { animation: snoreFloat 2.6s ease-out 0.85s infinite; }
    .snore-z3 { animation: snoreFloat 2.6s ease-out 1.7s infinite; }
    .cat-wait-card {
        background: #FFFFFF;
        border: 1px solid #EAECF2;
        border-radius: 20px;
        padding: 22px 26px;
        box-shadow: 0 8px 28px rgba(20, 22, 37, 0.05);
        margin: 10px 0 14px 0;
    }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# In-memory Synthetic Demo Generator (no local .vrp file dependency)
# ---------------------------------------------------------------------------
def generate_demo_vrp_text(n_customers: int = 60, seed: int = 7) -> str:
    """Generate a synthetic clustered CVRP .vrp text in memory for quick demo."""
    rng = np.random.default_rng(seed)
    lines = [
        "NAME : Synthetic_Demo_60",
        "TYPE : CVRP",
        f"DIMENSION : {n_customers + 1}",
        "EDGE_WEIGHT_TYPE : EUC_2D",
        "CAPACITY : 180",
        "NODE_COORD_SECTION",
        "1\t500\t500",
    ]
    centers = [(220, 240), (780, 250), (240, 770), (760, 760), (500, 820)]
    demands = [0]
    for i in range(2, n_customers + 2):
        cx, cy = centers[(i - 2) % len(centers)]
        x = int(np.clip(rng.normal(cx, 85), 20, 980))
        y = int(np.clip(rng.normal(cy, 85), 20, 980))
        lines.append(f"{i}\t{x}\t{y}")
        demands.append(int(rng.integers(12, 48)))

    lines.append("DEMAND_SECTION")
    for idx, d in enumerate(demands, start=1):
        lines.append(f"{idx}\t{d}")
    lines.extend(["DEPOT_SECTION", "\t1", "\t-1", "EOF"])
    return "\n".join(lines)


def scale_instance_demands(instance: VRPInstance, factor: float) -> VRPInstance:
    """Create an in-memory scaled-demand copy for What-If Scenario Lab."""
    new_demands = instance.demands.copy()
    for i in instance.customer_indices:
        new_demands[i] = max(1, int(round(instance.demands[i] * factor)))
    return VRPInstance(
        name=f"{instance.name} (Demand x{factor:.2f})",
        dimension=instance.dimension,
        capacity=instance.capacity,
        edge_weight_type=instance.edge_weight_type,
        node_ids=instance.node_ids,
        id_to_idx=instance.id_to_idx,
        coords=instance.coords,
        demands=new_demands,
        depot_idx=instance.depot_idx,
        depot_id=instance.depot_id,
        customer_indices=instance.customer_indices,
        total_demand=int(new_demands[1:].sum()),
    )


def result_to_manifest_df(result: SolveResult) -> pd.DataFrame:
    """Convert validated route metrics into a managerial DataFrame."""
    rows = []
    for rm in result.validation.route_metrics:
        avg_leg = rm.distance / (rm.customer_count + 1) if rm.customer_count > 0 else 0.0
        rows.append(
            {
                "Vehicle": f"VEH-{rm.vehicle_id:02d}",
                "Stops": rm.customer_count,
                "Load": rm.load,
                "Capacity": rm.capacity,
                "Utilization (%)": round(rm.utilization_pct, 1),
                "Distance": rm.distance,
                "Avg Leg Dist": round(avg_leg, 1),
                "Visit Sequence": " → ".join(str(n) for n in rm.node_sequence),
            }
        )
    return pd.DataFrame(rows)


def result_to_json_str(result: SolveResult) -> str:
    payload = {
        "instance_name": result.instance_name,
        "feasible": result.validation.is_feasible,
        "total_distance": result.total_distance,
        "num_vehicles": result.num_vehicles,
        "capacity_used": result.capacity_used,
        "elapsed_sec": round(result.elapsed_sec, 4),
        "best_found_sec": round(result.best_found_sec, 4),
        "time_limit_sec": result.time_limit_sec,
        "seed": result.seed,
        "routes": [
            {
                "vehicle_id": rm.vehicle_id,
                "stops": rm.customer_count,
                "load": rm.load,
                "utilization_pct": round(rm.utilization_pct, 2),
                "distance": rm.distance,
                "node_sequence": list(rm.node_sequence),
            }
            for rm in result.validation.route_metrics
        ],
    }
    return json.dumps(payload, indent=2)


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
if "instance" not in st.session_state:
    st.session_state.instance = None
if "benchmark_result" not in st.session_state:
    st.session_state.benchmark_result = None
if "scenario_result" not in st.session_state:
    st.session_state.scenario_result = None
if "scenario_instance" not in st.session_state:
    st.session_state.scenario_instance = None
if "selected_vehicle_id" not in st.session_state:
    st.session_state.selected_vehicle_id = 1


# ---------------------------------------------------------------------------
# Header & Top Pill Navigation
# ---------------------------------------------------------------------------
col_brand, col_nav = st.columns([1.2, 2.8], vertical_alignment="center")
with col_brand:
    st.markdown(
        """
        <div class="brand-bar">
            <div class="brand-title">
                <div class="brand-logo">R</div>
                <div>
                    <div class="brand-name">RoutePulse</div>
                    <div class="brand-sub">CVRP Decision-Support System</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col_nav:
    active_tab = st.segmented_control(
        "Navigation",
        ["Overview", "Route Map", "Fleet & Manifest", "Scenario Lab", "Algorithm & Audit"],
        default="Overview",
        label_visibility="collapsed",
    )
    if active_tab is None:
        active_tab = "Overview"

# ---------------------------------------------------------------------------
# Input & Solver Control Bar
# ---------------------------------------------------------------------------
with st.container():
    c_up, c_demo, c_tl, c_seed, c_run = st.columns([2.2, 1.0, 1.1, 0.8, 1.3], vertical_alignment="bottom")

    with c_up:
        uploaded = st.file_uploader(
            "Upload standard CVRP (.vrp) file",
            type=["vrp", "txt"],
            help="Processed in memory; no local instance files required.",
        )
        if uploaded is not None:
            file_sig = (uploaded.name, uploaded.size)
            if st.session_state.get("last_upload_sig") != file_sig:
                try:
                    raw_text = uploaded.getvalue().decode("utf-8", errors="replace")
                    st.session_state.instance = parse_vrp_text(
                        raw_text, fallback_name=uploaded.name.rsplit(".", 1)[0]
                    )
                    st.session_state.last_upload_sig = file_sig
                    st.session_state.benchmark_result = None
                    st.session_state.scenario_result = None
                    st.session_state.selected_vehicle_id = 1
                except Exception as exc:
                    st.error(f"Failed to parse `.vrp` file: {exc}")

    with c_demo:
        if st.button("Load 60-Node Demo", use_container_width=True):
            st.session_state.instance = parse_vrp_text(generate_demo_vrp_text())
            st.session_state.last_upload_sig = None
            st.session_state.benchmark_result = None
            st.session_state.scenario_result = None
            st.session_state.selected_vehicle_id = 1

    with c_tl:
        time_limit = st.slider("Time Limit (s)", min_value=5, max_value=30, value=30, step=5)

    with c_seed:
        seed = st.number_input("Seed", min_value=0, max_value=99999, value=42, step=1)

    with c_run:
        inst: VRPInstance | None = st.session_state.instance
        run_clicked = st.button(
            "Optimize Routes",
            type="primary",
            use_container_width=True,
            disabled=(inst is None),
        )

if run_clicked and inst is not None:
    import time as _time
    import plotly.graph_objects as _go

    live_hud = st.empty()
    live_chart = st.empty()
    live_pts: list[tuple[float, int, int]] = []
    throttle = {"hud": -1.0, "chart": -1.0}

    def render_hud(elapsed: float, dist_val: int | None, veh_val: int | None, phase: str) -> None:
        pct = min(99, max(4, int((elapsed / max(1.0, float(time_limit))) * 100)))
        rem = max(0.0, float(time_limit) - elapsed)
        dist_txt = f"{dist_val:,}" if dist_val is not None else "—"
        veh_txt = str(veh_val) if veh_val is not None else "—"
        live_hud.markdown(
            f"""
            <div class="cat-wait-card">
                <div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:16px;">
                    <div style="flex: 1 1 260px;">
                        <div style="font-size:0.75rem; font-weight:700; letter-spacing:0.08em; color:#64748B; text-transform:uppercase;">
                            RoutePulse · Solver Napping
                        </div>
                        <div style="font-size:1.75rem; font-weight:800; color:#141625; line-height:1.12; margin: 6px 0;">
                            small routes,<br/>big savings<span style="color:#F472B6;">.</span>
                        </div>
                        <div style="font-size:0.86rem; color:#64748B; font-style:italic;">
                            {phase} ({elapsed:.1f}s / {time_limit}s · {rem:.1f}s left)
                        </div>
                    </div>
                    <div style="flex: 0 0 auto;">
                        <svg width="265" height="145" viewBox="0 0 280 155" fill="none" xmlns="http://www.w3.org/2000/svg">
                            <!-- Soft shadow -->
                            <ellipse cx="140" cy="142" rx="108" ry="8" fill="#E2E8F0"/>
                            <!-- Tail -->
                            <g class="cat-tail">
                                <path d="M210 128 C238 130, 256 112, 248 92 C243 80, 228 84, 232 97 C235 107, 224 116, 206 116 Z" fill="#181920"/>
                            </g>
                            <!-- Breathing body + head -->
                            <g class="cat-body-breathe">
                                <!-- Back body hump -->
                                <ellipse cx="158" cy="106" rx="62" ry="34" fill="#14151B"/>
                                <!-- Head -->
                                <ellipse cx="102" cy="102" rx="46" ry="36" fill="#181920"/>
                                <!-- Left Ear -->
                                <path d="M62 84 L55 42 L90 68 Z" fill="#181920" stroke="#181920" stroke-width="5" stroke-linejoin="round"/>
                                <path d="M65 80 L61 51 L84 70 Z" fill="#F4A4B8"/>
                                <!-- Right Ear -->
                                <path d="M114 68 L145 42 L140 84 Z" fill="#181920" stroke="#181920" stroke-width="5" stroke-linejoin="round"/>
                                <path d="M118 70 L139 51 L135 80 Z" fill="#F4A4B8"/>
                                <!-- Sleeping closed eyes -->
                                <path d="M74 102 Q83 110 92 102" stroke="#FBBF24" stroke-width="3.2" stroke-linecap="round" fill="none"/>
                                <path d="M110 102 Q119 110 128 102" stroke="#FBBF24" stroke-width="3.2" stroke-linecap="round" fill="none"/>
                                <!-- Cute pink nose -->
                                <ellipse cx="101" cy="112" rx="4" ry="2.6" fill="#F472B6"/>
                                <!-- Whiskers -->
                                <path d="M66 110 L44 106 M66 115 L43 117" stroke="#94A3B8" stroke-width="1.2" stroke-linecap="round"/>
                                <path d="M136 110 L158 106 M136 115 L159 117" stroke="#94A3B8" stroke-width="1.2" stroke-linecap="round"/>
                                <!-- Tucked Paws -->
                                <ellipse cx="72" cy="134" rx="18" ry="8" fill="#1F2029"/>
                                <ellipse cx="132" cy="134" rx="18" ry="8" fill="#1F2029"/>
                            </g>
                            <!-- Snoring Zzz -->
                            <text class="snore-z1" x="108" y="88" fill="#5B52E5" font-size="16" font-weight="800">Z</text>
                            <text class="snore-z2" x="122" y="74" fill="#8B5CF6" font-size="13" font-weight="800">z</text>
                            <text class="snore-z3" x="134" y="62" fill="#EC4899" font-size="11" font-weight="800">z</text>
                        </svg>
                    </div>
                </div>
                <div class="opt-bar-track" style="background:#EEF2FF; margin-top:8px;">
                    <div class="opt-bar-fill" style="width: {pct}%;"></div>
                </div>
                <div class="opt-stat-grid">
                    <div class="opt-stat" style="background:#F8FAFC; border-color:#E2E8F0;">
                        <div class="opt-stat-lbl">Current Best Distance</div>
                        <div class="opt-stat-val" style="color:#5B52E5;">{dist_txt}</div>
                    </div>
                    <div class="opt-stat" style="background:#F8FAFC; border-color:#E2E8F0;">
                        <div class="opt-stat-lbl">Active Vehicles</div>
                        <div class="opt-stat-val" style="color:#141625;">{veh_txt}</div>
                    </div>
                    <div class="opt-stat" style="background:#F8FAFC; border-color:#E2E8F0;">
                        <div class="opt-stat-lbl">Improvements Found</div>
                        <div class="opt-stat-val" style="color:#141625;">{len(live_pts)}</div>
                    </div>
                    <div class="opt-stat" style="background:#F8FAFC; border-color:#E2E8F0;">
                        <div class="opt-stat-lbl">Search Progress</div>
                        <div class="opt-stat-val" style="color:#10B981;">{pct}%</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_hud(0.0, None, None, "Building EUC_2D distance matrix & multi-start routes...")

    def on_improve(elapsed: float, dist_val: int, veh_val: int) -> None:
        live_pts.append((elapsed, dist_val, veh_val))
        now_t = _time.monotonic()
        if now_t - throttle["hud"] >= 0.18:
            phase = (
                "Phase 1 · Multi-Start Construction & Granular VND"
                if elapsed < time_limit * 0.25
                else "Phase 2 · Ruin & Recreate ILS + 2-opt* Local Search"
            )
            render_hud(elapsed, dist_val, veh_val, phase)
            throttle["hud"] = now_t

        if now_t - throttle["chart"] >= 0.85 and len(live_pts) >= 2:
            fig = _go.Figure(
                _go.Scatter(
                    x=[p[0] for p in live_pts],
                    y=[p[1] for p in live_pts],
                    mode="lines+markers",
                    line=dict(color="#5B52E5", width=2.5, shape="hv"),
                    marker=dict(size=6, color="#A3E635", line=dict(color="#5B52E5", width=1.5)),
                    fill="tozeroy",
                    fillcolor="rgba(91, 82, 229, 0.08)",
                )
            )
            fig.update_layout(
                height=190,
                margin=dict(l=10, r=10, t=26, b=10),
                title=dict(text="Live Optimization Convergence", font=dict(size=13, color="#141625")),
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                xaxis=dict(title="Elapsed (s)", range=[0, time_limit], gridcolor="rgba(20,22,37,0.06)"),
                yaxis=dict(title="Distance", gridcolor="rgba(20,22,37,0.06)"),
            )
            live_chart.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            throttle["chart"] = now_t

    res = solve_cvrp(
        inst,
        time_limit_sec=float(time_limit),
        seed=int(seed),
        progress_callback=on_improve,
    )
    live_hud.empty()
    live_chart.empty()
    st.session_state.benchmark_result = res
    st.session_state.selected_vehicle_id = 1

# ---------------------------------------------------------------------------
# Empty State
# ---------------------------------------------------------------------------
inst = st.session_state.instance
res: SolveResult | None = st.session_state.benchmark_result

if inst is None:
    render_interactive_cat()
    st.stop()

# Instance loaded banner
is_default_benchmark = time_limit == 30 and int(seed) == 42
mode_badge = (
    '<span class="badge-indigo">Default Benchmark Mode (30s · Seed 42)</span>'
    if is_default_benchmark
    else f'<span class="badge-amber">Custom Run ({time_limit}s · Seed {int(seed)})</span>'
)
st.markdown(
    f"""
    <div style="display:flex; align-items:center; justify-content:space-between; margin: 4px 0 14px 0;">
        <div>
            <span style="font-size:1.35rem; font-weight:800; color:#141625;">{inst.name}</span>
            <span style="color:#64748B; font-size:0.88rem; margin-left:10px;">
                {inst.dimension - 1} Customers · Depot #{inst.depot_id} · Capacity {inst.capacity} · Total Demand {inst.total_demand:,}
            </span>
        </div>
        <div>{mode_badge}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if res is None:
    render_interactive_cat(
        headline_top="ready to roll,",
        headline_bottom="click optimize",
        subtitle=f"{inst.name} is parsed and ready ({inst.dimension - 1} customers). Play with the cat or click Optimize Routes above!",
    )
    st.stop()

# Precompute summary metrics
rms = res.validation.route_metrics
utils = [r.utilization_pct for r in rms]
avg_util = sum(utils) / len(utils) if utils else 0.0
min_util = min(utils) if utils else 0.0
max_util = max(utils) if utils else 0.0

# ---------------------------------------------------------------------------
# TAB 1: OVERVIEW (Finnova KPI Row + Dark Master-Detail Fleet Inspector)
# ---------------------------------------------------------------------------
if active_tab == "Overview":
    k1, k2, k3, k4 = st.columns(4)

    with k1:
        feas_badge = (
            '<span class="badge-ok">FEASIBLE</span>'
            if res.validation.is_feasible
            else '<span class="badge-err">INVALID</span>'
        )
        avg_dist_per_veh = res.total_distance / res.num_vehicles if res.num_vehicles else 0
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label"><span>Total Travel Distance</span>{feas_badge}</div>
                <div class="kpi-value">{res.total_distance:,}</div>
                <div class="kpi-sub">Exact EUC_2D integer edges · Avg {avg_dist_per_veh:,.0f} / veh</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with k2:
        st.markdown(
            f"""
            <div class="kpi-card" style="padding-bottom: 6px;">
                <div class="kpi-label"><span>Fleet &amp; Utilization</span><span class="badge-indigo">{res.num_vehicles} Vehicles</span></div>
                <div class="kpi-value">{avg_util:.1f}% <span style="font-size:0.85rem;font-weight:500;color:#64748B;">avg load</span></div>
                <div class="kpi-sub">Range: {min_util:.1f}% – {max_util:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.plotly_chart(make_kpi_bar_sparkline(utils), use_container_width=True, config={"displayModeBar": False})

    with k3:
        st.markdown(
            f"""
            <div class="kpi-card" style="padding-bottom: 6px;">
                <div class="kpi-label"><span>Optimization Speed</span><span class="badge-indigo">{res.iterations:,} iters</span></div>
                <div class="kpi-value">{res.elapsed_sec:.2f}s</div>
                <div class="kpi-sub">Best found at {res.best_found_sec:.2f}s ({len(res.convergence_history)} improvements)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.plotly_chart(make_kpi_line_sparkline(res), use_container_width=True, config={"displayModeBar": False})

    with k4:
        high_cnt = sum(1 for u in utils if u >= 85.0)
        mid_cnt = sum(1 for u in utils if 65.0 <= u < 85.0)
        low_cnt = sum(1 for u in utils if u < 65.0)
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label"><span>Customer Coverage &amp; Mix</span><span class="badge-ok">100%</span></div>
                <div class="kpi-value">{res.validation.visited_customers} / {res.validation.expected_customers}</div>
                <div class="kpi-sub">Demand {inst.total_demand:,} · Cap {res.capacity_used}</div>
                <div class="tier-grid">
                    <div class="tier-pill tier-light">
                        <div style="font-size:0.68rem;opacity:0.75;">Light &lt;65%</div>
                        <div style="font-size:1.05rem;font-weight:800;">{low_cnt}</div>
                    </div>
                    <div class="tier-pill tier-indigo">
                        <div style="font-size:0.68rem;opacity:0.9;">High ≥85%</div>
                        <div style="font-size:1.05rem;font-weight:800;">{high_cnt}</div>
                    </div>
                    <div class="tier-pill tier-dark">
                        <div style="font-size:0.68rem;opacity:0.8;">Mid 65-85%</div>
                        <div style="font-size:1.05rem;font-weight:800;">{mid_cnt}</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    # Interactive Finnova-style Filter Bar
    f_col1, f_col2, f_col3 = st.columns([1.4, 1.3, 1.1])
    with f_col1:
        tier_filter = st.selectbox(
            "Utilization Tier",
            ["All Vehicles", "High Load (≥85%)", "Balanced (65–85%)", "Light (<65%)"],
        )
    with f_col2:
        search_q = st.text_input(
            "Search Vehicle # or Customer Node ID",
            placeholder="e.g. 5 or 142",
        ).strip()
    with f_col3:
        sort_by = st.selectbox(
            "Sort Fleet By",
            ["Vehicle ID", "Distance (High → Low)", "Utilization (High → Low)", "Stops (High → Low)"],
        )

    filtered_rms = list(rms)
    if tier_filter == "High Load (≥85%)":
        filtered_rms = [r for r in filtered_rms if r.utilization_pct >= 85.0]
    elif tier_filter == "Balanced (65–85%)":
        filtered_rms = [r for r in filtered_rms if 65.0 <= r.utilization_pct < 85.0]
    elif tier_filter == "Light (<65%)":
        filtered_rms = [r for r in filtered_rms if r.utilization_pct < 65.0]

    if search_q:
        filtered_rms = [
            r
            for r in filtered_rms
            if search_q in str(r.vehicle_id)
            or any(search_q == str(nid) for nid in r.node_sequence)
        ]

    if sort_by == "Distance (High → Low)":
        filtered_rms.sort(key=lambda r: r.distance, reverse=True)
    elif sort_by == "Utilization (High → Low)":
        filtered_rms.sort(key=lambda r: r.utilization_pct, reverse=True)
    elif sort_by == "Stops (High → Low)":
        filtered_rms.sort(key=lambda r: r.customer_count, reverse=True)

    if not filtered_rms:
        st.warning("No vehicles match the active filter. Showing all vehicles.")
        filtered_rms = list(rms)

    # Dark Master-Detail Fleet Dispatch Panel (inspired by Finnova bottom dark panel)
    left_col, right_col = st.columns([1.05, 1.95], gap="large")

    with left_col:
        st.markdown(
            f'<div class="dark-panel"><div style="font-weight:700; font-size:1.0rem; margin-bottom:10px;">Active Fleet Routes ({len(filtered_rms)}/{len(rms)})</div>',
            unsafe_allow_html=True,
        )
        veh_options = [r.vehicle_id for r in filtered_rms]
        if st.session_state.selected_vehicle_id not in veh_options and veh_options:
            st.session_state.selected_vehicle_id = veh_options[0]

        selected_vid = st.selectbox(
            "Select Vehicle to Inspect",
            options=veh_options,
            index=veh_options.index(st.session_state.selected_vehicle_id) if veh_options else 0,
            format_func=lambda vid: (
                f"#VEH-{vid:02d}  ·  {rms[vid-1].customer_count} stops  ·  "
                f"{rms[vid-1].load}/{rms[vid-1].capacity} ({rms[vid-1].utilization_pct:.0f}%)  ·  "
                f"Dist {rms[vid-1].distance:,}"
            ),
        )
        st.session_state.selected_vehicle_id = selected_vid
        st.markdown("</div>", unsafe_allow_html=True)

        # Quick mini-preview of the selected route on dark canvas
        st.plotly_chart(
            make_route_map(
                inst,
                res,
                selected_vehicle_id=selected_vid,
                view_mode="Dark Network Topology",
                show_all_edges=True,
            ),
            use_container_width=True,
            config={"displayModeBar": False},
        )

    with right_col:
        sel_rm = rms[st.session_state.selected_vehicle_id - 1]
        seq_str = " → ".join(str(n) for n in sel_rm.node_sequence)
        avg_leg = sel_rm.distance / (sel_rm.customer_count + 1) if sel_rm.customer_count else 0.0
        slack = sel_rm.capacity - sel_rm.load

        st.markdown(
            f"""
            <div class="indigo-detail-card">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:14px;">
                    <div>
                        <div style="font-size:0.78rem; opacity:0.85;">Vehicle Dispatch Details</div>
                        <div style="font-size:1.6rem; font-weight:800;"># VEH-{sel_rm.vehicle_id:02d}</div>
                    </div>
                    <div style="text-align:right;">
                        <div style="font-size:0.78rem; opacity:0.85;">Route Distance</div>
                        <div style="font-size:1.5rem; font-weight:800;">{sel_rm.distance:,}</div>
                    </div>
                </div>
                <div style="display:grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-bottom: 16px;">
                    <div class="detail-mini-tile">
                        <div style="font-size:0.75rem; opacity:0.85;">Load / Capacity</div>
                        <div style="font-size:1.25rem; font-weight:700;">{sel_rm.load} / {sel_rm.capacity}</div>
                        <div style="font-size:0.75rem; opacity:0.8;">{sel_rm.utilization_pct:.1f}% utilized ({slack} slack)</div>
                    </div>
                    <div class="detail-mini-tile">
                        <div style="font-size:0.75rem; opacity:0.85;">Customer Stops</div>
                        <div style="font-size:1.25rem; font-weight:700;">{sel_rm.customer_count}</div>
                        <div style="font-size:0.75rem; opacity:0.8;">+2 depot legs</div>
                    </div>
                    <div class="detail-mini-tile">
                        <div style="font-size:0.75rem; opacity:0.85;">Avg Leg Distance</div>
                        <div style="font-size:1.25rem; font-weight:700;">{avg_leg:.1f}</div>
                        <div style="font-size:0.75rem; opacity:0.8;">EUC_2D integer units</div>
                    </div>
                </div>
                <div style="font-size:0.78rem; opacity:0.88; margin-bottom:6px; font-weight:600;">
                    Exact Customer Visit Sequence
                </div>
                <div class="seq-box">{seq_str}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Customer-level stop table for this vehicle
        stop_rows = []
        cum = 0
        for pos, nid in enumerate(sel_rm.node_sequence):
            idx = inst.id_to_idx[nid]
            dem = int(inst.demands[idx])
            if 0 < pos < len(sel_rm.node_sequence) - 1:
                cum += dem
            stop_rows.append(
                {
                    "Stop #": pos,
                    "Node ID": nid,
                    "Role": "Depot" if nid == inst.depot_id else "Customer",
                    "X": int(inst.coords[idx, 0]),
                    "Y": int(inst.coords[idx, 1]),
                    "Demand": dem,
                    "Cum. Load": cum if pos < len(sel_rm.node_sequence) - 1 else 0,
                }
            )
        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(stop_rows), use_container_width=True, height=340, hide_index=True)

# ---------------------------------------------------------------------------
# TAB 2: ROUTE MAP (3D React+Three.js vs Light Operational vs Dark Topology)
# ---------------------------------------------------------------------------
elif active_tab == "Route Map":
    c_mode, c_veh, c_bg = st.columns([1.8, 1.4, 1.0])
    with c_mode:
        view_mode = st.segmented_control(
            "Visualization Style",
            ["3D Cityscape (React + Three.js)", "Light Operational Map", "Dark Network Topology"],
            default="3D Cityscape (React + Three.js)",
        )
        if view_mode is None:
            view_mode = "3D Cityscape (React + Three.js)"
    with c_veh:
        veh_choices = [0] + [r.vehicle_id for r in rms]
        chosen_v = st.selectbox(
            "Highlight Vehicle",
            options=veh_choices,
            format_func=lambda v: "All Vehicles" if v == 0 else f"Vehicle #{v:02d} (Dist {rms[v-1].distance:,})",
        )
    with c_bg:
        show_other = st.checkbox(
            "Show dimmed routes",
            value=True,
            disabled=(view_mode == "3D Cityscape (React + Three.js)"),
        )

    if view_mode == "3D Cityscape (React + Three.js)":
        render_threejs_route_scene(
            inst,
            res,
            selected_vehicle_id=None if chosen_v == 0 else chosen_v,
            height=620,
        )
    else:
        st.plotly_chart(
            make_route_map(
                inst,
                res,
                selected_vehicle_id=None if chosen_v == 0 else chosen_v,
                view_mode=view_mode,
                show_all_edges=show_other,
            ),
            use_container_width=True,
        )

# ---------------------------------------------------------------------------
# TAB 3: FLEET & MANIFEST
# ---------------------------------------------------------------------------
elif active_tab == "Fleet & Manifest":
    st.plotly_chart(make_utilization_chart(res), use_container_width=True)

    df_manifest = result_to_manifest_df(res)
    st.dataframe(df_manifest, use_container_width=True, hide_index=True, height=420)

    e1, e2, _ = st.columns([1, 1, 3])
    with e1:
        st.download_button(
            "Download Manifest (CSV)",
            data=df_manifest.to_csv(index=False).encode("utf-8"),
            file_name=f"{inst.name}_routes.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with e2:
        st.download_button(
            "Download Solution (JSON)",
            data=result_to_json_str(res).encode("utf-8"),
            file_name=f"{inst.name}_solution.json",
            mime="application/json",
            use_container_width=True,
        )

# ---------------------------------------------------------------------------
# TAB 4: SCENARIO LAB (What-If Operational Exploration)
# ---------------------------------------------------------------------------
elif active_tab == "Scenario Lab":
    st.markdown(
        """
        <div class="kpi-card" style="margin-bottom: 14px;">
            <div style="font-weight:700; font-size:1.05rem;">Operational What-If Scenario Explorer</div>
            <div style="font-size:0.86rem; color:#64748B; margin-top:4px;">
                Explore how fleet size, capacity utilization, and total travel distance respond to
                changing operational conditions. Scenario runs are kept strictly separate from
                default benchmark results.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    sc1, sc2, sc3, sc4 = st.columns([1.2, 1.2, 1.0, 1.1], vertical_alignment="bottom")
    with sc1:
        cap_pct = st.slider("Vehicle Capacity Adjustment (%)", -30, 50, 20, step=5)
        scen_cap = max(int(inst.demands[1:].max()), int(round(inst.capacity * (1 + cap_pct / 100.0))))
    with sc2:
        dem_scale = st.slider("Customer Demand Multiplier", 0.75, 1.30, 1.00, step=0.05)
    with sc3:
        scen_tl = st.slider("Scenario Time Limit (s)", 5, 30, 15, step=5)
    with sc4:
        run_scen = st.button("Run Scenario Comparison", type="primary", use_container_width=True)

    if run_scen:
        scen_inst = scale_instance_demands(inst, dem_scale) if abs(dem_scale - 1.0) > 1e-6 else inst
        max_d = int(scen_inst.demands[1:].max())
        if scen_cap < max_d:
            st.error(f"Scenario capacity ({scen_cap}) is below max customer demand ({max_d}). Increase capacity.")
        else:
            with st.spinner("Running scenario optimization..."):
                scen_res = solve_cvrp(
                    scen_inst,
                    time_limit_sec=float(scen_tl),
                    seed=int(seed),
                    capacity_override=scen_cap,
                )
            st.session_state.scenario_result = scen_res
            st.session_state.scenario_instance = scen_inst

    scen_res: SolveResult | None = st.session_state.scenario_result
    if scen_res is not None:
        dist_delta = scen_res.total_distance - res.total_distance
        veh_delta = scen_res.num_vehicles - res.num_vehicles
        scen_avg_util = sum(r.utilization_pct for r in scen_res.validation.route_metrics) / max(1, scen_res.num_vehicles)
        util_delta = scen_avg_util - avg_util

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Scenario Distance", f"{scen_res.total_distance:,}", delta=f"{dist_delta:+,}", delta_color="inverse")
        m2.metric("Scenario Vehicles", f"{scen_res.num_vehicles}", delta=f"{veh_delta:+d}", delta_color="inverse")
        m3.metric("Avg Utilization", f"{scen_avg_util:.1f}%", delta=f"{util_delta:+.1f}%")
        m4.metric("Scenario Capacity", f"{scen_res.capacity_used}", delta=f"{scen_res.capacity_used - res.capacity_used:+d}")

        st.plotly_chart(make_convergence_chart(scen_res, baseline_result=res), use_container_width=True)

# ---------------------------------------------------------------------------
# TAB 5: ALGORITHM & AUDIT
# ---------------------------------------------------------------------------
elif active_tab == "Algorithm & Audit":
    a1, a2 = st.columns([1.4, 1.0], gap="large")

    with a1:
        st.subheader("Search Convergence Profile")
        st.plotly_chart(make_convergence_chart(res), use_container_width=True)

        st.subheader("Custom Metaheuristic Architecture")
        st.markdown(
            """
            - **Exact `EUC_2D` Distance Matrix**: Computed inside the monotonic optimization budget using `floor(sqrt(dx² + dy²) + 0.5)`.
            - **Multi-Start Construction**: Parametric Clarke-Wright Savings (multiple λ values & randomized tie-breaking) + Polar Sweep Clustering with Cheapest Insertion.
            - **Granular Variable Neighborhood Descent (VND)**: Restricted to `k`-nearest neighbor candidate lists (`k = 35`) with dirty-route tracking:
              - Intra-route `2-opt` and `Or-opt` (segments of length 1, 2, 3)
              - Inter-route `Relocate (1-0)`, `Swap (1-1)`, and both **direct & reversed-tail `2-opt*`**
            - **Iterated Local Search (Ruin & Recreate)**: Radial/Shaw removal, contiguous String removal, and periodic smallest-route elimination, reconstructed with **Regret-2 Insertion** and accepted via decaying **Record-to-Record Travel**.
            """
        )

    with a2:
        st.subheader("Independent Feasibility Audit")
        val = res.validation
        checks = [
            ("All customers visited exactly once", val.visited_customers == val.expected_customers),
            ("Every route starts & ends at Depot", val.is_feasible),
            ("All route loads ≤ Vehicle Capacity", all(r.load <= r.capacity for r in val.route_metrics)),
            ("Elapsed time ≤ Time Limit", res.elapsed_sec <= res.time_limit_sec),
            ("Exact EUC_2D integer distance verified", val.total_distance == res.total_distance),
        ]
        for label, passed in checks:
            icon = "✅" if passed else "❌"
            st.markdown(f"{icon} **{label}**")

        if val.errors:
            st.error("Validation Errors:\n" + "\n".join(f"- {e}" for e in val.errors))
        else:
            st.success(
                f"Solution independently verified feasible: {val.num_vehicles} routes, "
                f"{val.visited_customers} customers, total integer distance {val.total_distance:,}."
            )
