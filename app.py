import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# Load scripts/02_numpy_telemetry.py cleanly regardless of leading digits
ENGINE_PATH = Path(__file__).resolve().parent / "scripts" / "02_numpy_telemetry.py"
spec = importlib.util.spec_from_file_location("pitwall_engine", ENGINE_PATH)
pw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pw)

st.set_page_config(
    page_title="PitWall | F1 Telemetry & Strategy Simulator",
    page_icon="🏎️",
    layout="wide",
)

COMPOUND_COLORS = {
    "SOFT": "#FF3333",
    "MEDIUM": "#FFD12E",
    "HARD": "#E5E7EB",
}


def format_hex(color: str | None, fallback: str) -> str:
    if not color or pd.isna(color):
        return fallback
    cleaned = str(color).strip().lstrip("#")
    return f"#{cleaned}" if len(cleaned) == 6 else fallback


@st.cache_resource
def get_db_engine():
    return pw.get_engine()


@st.cache_data(ttl=600)
def load_sessions():
    return pw.get_sessions(get_db_engine())


@st.cache_data(ttl=600)
def load_drivers(session_key: int):
    return pw.get_drivers(get_db_engine(), session_key)


@st.cache_data(ttl=600)
def load_clean_laps(session_key: int, fuel_effect: float):
    return pw.get_clean_race_laps(get_db_engine(), session_key, fuel_effect_per_lap=fuel_effect)


@st.cache_data(ttl=600)
def load_driver_telemetry(session_key: int, driver_number: int):
    return pw.fetch_lap_telemetry(get_db_engine(), session_key, driver_number)


# ---------------------------------------------------------
# SIDEBAR CONTROLS
# ---------------------------------------------------------
st.sidebar.title("PitWall Controls")
sessions_df = load_sessions()
if sessions_df.empty:
    st.error("No races found in MySQL (`pitwall_f1`). Run `python scripts/01_load_f1_to_mysql.py` first.")
    st.stop()

sessions_df["label"] = (
    sessions_df["year"].astype(str)
    + " "
    + sessions_df["country_name"]
    + " — "
    + sessions_df["circuit_short_name"]
)
selected_race_label = st.sidebar.selectbox("Grand Prix", sessions_df["label"].tolist())
selected_session = sessions_df[sessions_df["label"] == selected_race_label].iloc[0]
session_key = int(selected_session["session_key"])

drivers_df = load_drivers(session_key)
drivers_df["label"] = (
    "#"
    + drivers_df["driver_number"].astype(str)
    + " "
    + drivers_df["name_acronym"].fillna("DRV")
    + " ("
    + drivers_df["team_name"].fillna("Unknown")
    + ")"
)
driver_labels = drivers_df["label"].tolist()

default_a = next((i for i, lbl in enumerate(driver_labels) if "VER" in lbl), 0)
default_b = next((i for i, lbl in enumerate(driver_labels) if "LEC" in lbl), min(1, len(driver_labels) - 1))

driver_a_label = st.sidebar.selectbox("Driver A (Primary)", driver_labels, index=default_a)
driver_b_label = st.sidebar.selectbox("Driver B (Comparison)", driver_labels, index=default_b)

driver_a = drivers_df[drivers_df["label"] == driver_a_label].iloc[0]
driver_b = drivers_df[drivers_df["label"] == driver_b_label].iloc[0]

color_a = format_hex(driver_a["team_colour"], "#3671C6")
color_b = format_hex(driver_b["team_colour"], "#E80020")
if color_a.upper() == color_b.upper():
    color_b = "#00E5FF"  # Contrast color when comparing teammates

fuel_effect = st.sidebar.slider(
    "Fuel Burn Effect (sec/lap)",
    min_value=0.03,
    max_value=0.10,
    value=0.06,
    step=0.005,
    help="Estimated lap-time gain per lap as fuel weight burns off.",
)

clean_laps = load_clean_laps(session_key, fuel_effect)
deg_table = pw.compute_compound_degradation(clean_laps)

# ---------------------------------------------------------
# HEADER & TOP METRICS
# ---------------------------------------------------------
st.title("PitWall — F1 Telemetry & Pit-Strategy Simulator")
st.caption(
    f"{selected_session['year']} {selected_session['country_name']} Grand Prix "
    f"({selected_session['circuit_short_name']}) | MySQL Warehouse + NumPy Engine"
)

m1, m2, m3, m4 = st.columns(4)
total_laps = int(clean_laps["total_race_laps"].iloc[0]) if not clean_laps.empty else 0
m1.metric("Clean Racing Laps", f"{len(clean_laps):,}")
m2.metric("Race Distance", f"{total_laps} Laps")
if not deg_table.empty:
    fastest_row = deg_table.sort_values("base_pace_sec").iloc[0]
    m3.metric("Quickest Compound Base", f"{fastest_row['compound']} ({fastest_row['base_pace_sec']:.2f}s)")
    highest_deg = deg_table.sort_values("deg_sec_per_lap", ascending=False).iloc[0]
    m4.metric("Highest Wear Rate", f"{highest_deg['compound']} (+{highest_deg['deg_sec_per_lap']:.3f}s/lap)")
else:
    m3.metric("Quickest Compound Base", "N/A")
    m4.metric("Highest Wear Rate", "N/A")

tab1, tab2, tab3 = st.tabs(
    ["Track Dominance", "Fuel-Corrected Tire Degradation", "Undercut / Overcut Simulator"]
)

# ---------------------------------------------------------
# TAB 1: TRACK DOMINANCE
# ---------------------------------------------------------
with tab1:
    st.subheader(f"Fastest-Lap Track Dominance: {driver_a['name_acronym']} vs {driver_b['name_acronym']}")
    if int(driver_a["driver_number"]) == int(driver_b["driver_number"]):
        st.info("Pick two different drivers in the sidebar to compare track dominance.")
    else:
        with st.spinner("Loading and aligning telemetry on a 400-point distance grid..."):
            tel_a, info_a = load_driver_telemetry(session_key, int(driver_a["driver_number"]))
            tel_b, info_b = load_driver_telemetry(session_key, int(driver_b["driver_number"]))

        if tel_a.empty or tel_b.empty:
            st.warning("Telemetry is unavailable for one of the selected drivers in this session.")
        else:
            dom_df = pw.compute_track_dominance(tel_a, tel_b, n_points=400, n_minisectors=20)
            a_wins = int((dom_df.groupby("minisector")["dominant_driver"].first() == "A").sum())
            b_wins = 20 - a_wins
            lap_delta = float(info_a["lap_duration"]) - float(info_b["lap_duration"])

            c1, c2, c3 = st.columns(3)
            c1.metric(
                f"{driver_a['name_acronym']} Fastest Lap",
                f"{info_a['lap_duration']:.3f}s",
                f"Lap {int(info_a['lap_number'])} | {a_wins}/20 mini-sectors",
            )
            c2.metric(
                f"{driver_b['name_acronym']} Fastest Lap",
                f"{info_b['lap_duration']:.3f}s",
                f"Lap {int(info_b['lap_number'])} | {b_wins}/20 mini-sectors",
            )
            faster_tag = driver_a["name_acronym"] if lap_delta < 0 else driver_b["name_acronym"]
            c3.metric("Lap Delta", f"{abs(lap_delta):.3f}s", f"{faster_tag} faster")

            col_map, col_trace = st.columns([1.05, 1.35])

            # Mini-sector colored circuit map
            with col_map:
                fig_map = go.Figure()
                shown_legend = set()
                for ms in range(20):
                    seg = dom_df[dom_df["minisector"] == ms]
                    if seg.empty:
                        continue
                    next_idx = seg.index[-1] + 1
                    if next_idx < len(dom_df):
                        seg = pd.concat([seg, dom_df.iloc[[next_idx]]])
                    dom_tag = seg["dominant_driver"].iloc[0]
                    drv_name = driver_a["name_acronym"] if dom_tag == "A" else driver_b["name_acronym"]
                    seg_color = color_a if dom_tag == "A" else color_b
                    show_leg = drv_name not in shown_legend
                    shown_legend.add(drv_name)

                    fig_map.add_trace(
                        go.Scatter(
                            x=seg["x_a"],
                            y=seg["y_a"],
                            mode="lines",
                            line=dict(color=seg_color, width=6),
                            name=f"{drv_name} Faster",
                            legendgroup=drv_name,
                            showlegend=show_leg,
                            hovertemplate=(
                                f"Mini-sector {ms + 1}<br>"
                                f"Dominant: {drv_name}<br>"
                                f"Speed Δ: %{{customdata:+.1f}} km/h<extra></extra>"
                            ),
                            customdata=seg["speed_delta"],
                        )
                    )

                fig_map.update_layout(
                    title="Circuit Dominance (20 Mini-Sectors)",
                    height=500,
                    margin=dict(l=10, r=10, t=45, b=10),
                    xaxis=dict(visible=False),
                    yaxis=dict(visible=False, scaleanchor="x", scaleratio=1),
                    legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0),
                )
                st.plotly_chart(fig_map, width="stretch")

            # Synchronized Speed + Throttle + Brake telemetry traces
            with col_trace:
                fig_tel = make_subplots(
                    rows=3,
                    cols=1,
                    shared_xaxes=True,
                    vertical_spacing=0.06,
                    row_heights=[0.5, 0.25, 0.25],
                    subplot_titles=("Speed (km/h)", "Throttle (%)", "Brake"),
                )
                fig_tel.add_trace(
                    go.Scatter(
                        x=dom_df["dist_pct"],
                        y=dom_df["speed_a"],
                        name=driver_a["name_acronym"],
                        line=dict(color=color_a, width=2),
                    ),
                    row=1,
                    col=1,
                )
                fig_tel.add_trace(
                    go.Scatter(
                        x=dom_df["dist_pct"],
                        y=dom_df["speed_b"],
                        name=driver_b["name_acronym"],
                        line=dict(color=color_b, width=2),
                    ),
                    row=1,
                    col=1,
                )
                fig_tel.add_trace(
                    go.Scatter(
                        x=dom_df["dist_pct"],
                        y=dom_df["throttle_a"],
                        showlegend=False,
                        line=dict(color=color_a, width=1.8),
                    ),
                    row=2,
                    col=1,
                )
                fig_tel.add_trace(
                    go.Scatter(
                        x=dom_df["dist_pct"],
                        y=dom_df["throttle_b"],
                        showlegend=False,
                        line=dict(color=color_b, width=1.8),
                    ),
                    row=2,
                    col=1,
                )
                fig_tel.add_trace(
                    go.Scatter(
                        x=dom_df["dist_pct"],
                        y=dom_df["brake_a"],
                        showlegend=False,
                        line=dict(color=color_a, width=1.8),
                    ),
                    row=3,
                    col=1,
                )
                fig_tel.add_trace(
                    go.Scatter(
                        x=dom_df["dist_pct"],
                        y=dom_df["brake_b"],
                        showlegend=False,
                        line=dict(color=color_b, width=1.8),
                    ),
                    row=3,
                    col=1,
                )
                fig_tel.update_xaxes(title_text="Lap Distance (%)", row=3, col=1)
                fig_tel.update_layout(
                    height=500,
                    margin=dict(l=10, r=10, t=35, b=10),
                    hovermode="x unified",
                    legend=dict(orientation="h", yanchor="bottom", y=1.03, x=0),
                )
                st.plotly_chart(fig_tel, width="stretch")

# ---------------------------------------------------------
# TAB 2: FUEL-CORRECTED TIRE DEGRADATION
# ---------------------------------------------------------
with tab2:
    st.subheader("Fuel-Corrected Tire Degradation Curves")
    if clean_laps.empty or deg_table.empty:
        st.warning("Not enough dry-compound laps in this race to fit degradation curves.")
    else:
        fig_deg = go.Figure()
        for _, row in deg_table.iterrows():
            comp = row["compound"]
            comp_color = COMPOUND_COLORS.get(comp, "#9CA3AF")
            sub = clean_laps[clean_laps["compound"] == comp]

            fig_deg.add_trace(
                go.Scatter(
                    x=sub["tyre_age"],
                    y=sub["fuel_corrected_lap"],
                    mode="markers",
                    name=f"{comp} Laps",
                    marker=dict(color=comp_color, size=6, opacity=0.35),
                    hovertemplate=(
                        "<b>%{customdata[0]}</b> — Lap %{customdata[1]}<br>"
                        "Tyre Age: %{x} laps<br>"
                        "Fuel-Corrected: %{y:.3f}s<extra></extra>"
                    ),
                    customdata=sub[["name_acronym", "lap_number"]].to_numpy(),
                )
            )

            x_line = np.linspace(sub["tyre_age"].min(), sub["tyre_age"].max(), 50)
            y_line = row["base_pace_sec"] + row["deg_sec_per_lap"] * x_line
            fig_deg.add_trace(
                go.Scatter(
                    x=x_line,
                    y=y_line,
                    mode="lines",
                    name=f"{comp} Fit ({row['deg_sec_per_lap']:+.3f}s/lap)",
                    line=dict(color=comp_color, width=3.5),
                )
            )

        fig_deg.update_layout(
            xaxis_title="Tire Age (Laps on Compound)",
            yaxis_title="Fuel-Corrected Lap Time (sec)",
            height=460,
            margin=dict(l=10, r=10, t=20, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        )
        st.plotly_chart(fig_deg, width="stretch")

        st.markdown("**Compound Regression Summary (`np.polyfit`)**")
        st.dataframe(deg_table, width="stretch", hide_index=True)

# ---------------------------------------------------------
# TAB 3: UNDERCUT / OVERCUT SIMULATOR
# ---------------------------------------------------------
with tab3:
    st.subheader("Live Pit-Window Undercut Simulator")
    st.caption(
        "Adjust race gap, pit-lane loss, and tire wear rates to test whether boxing now jumps your rival."
    )

    deg_lookup = dict(zip(deg_table["compound"], deg_table["deg_sec_per_lap"])) if not deg_table.empty else {}
    default_old_deg = float(np.clip(deg_lookup.get("SOFT", 0.08), 0.02, 0.25))
    default_new_deg = float(np.clip(deg_lookup.get("HARD", 0.04), 0.01, 0.20))

    s1, s2, s3 = st.columns(3)
    with s1:
        current_lap = st.slider("Pit on Lap", 5, max(total_laps - 10, 20), 15)
        gap_behind = st.slider("Current Gap Behind Rival (sec)", 0.5, 6.0, 2.2, 0.1)
        rival_delay = st.slider("Rival Pits X Laps Later", 1, 5, 2)
    with s2:
        pit_loss = st.slider("Pit-Lane Time Loss (sec)", 18.0, 26.0, 22.5, 0.5)
        rival_tyre_age = st.slider("Rival Tire Age (laps)", 5, 30, 14)
        fresh_adv = st.slider("Fresh Rubber Pace Gain (sec/lap)", 0.3, 2.5, 1.2, 0.1)
    with s3:
        old_deg = st.slider("Old Compound Wear (sec/lap)", 0.01, 0.25, round(default_old_deg, 3), 0.005)
        new_deg = st.slider("New Compound Wear (sec/lap)", 0.01, 0.20, round(default_new_deg, 3), 0.005)
        horizon = st.slider("Projection Horizon (laps)", 6, 15, 10)

    base_pace = float(clean_laps["lap_duration"].median()) if not clean_laps.empty else 95.0
    sim_df, summary = pw.simulate_undercut(
        current_lap=current_lap,
        gap_behind_rival=gap_behind,
        pit_loss_sec=pit_loss,
        my_tyre_age=rival_tyre_age,
        rival_tyre_age=rival_tyre_age,
        old_deg_rate=old_deg,
        new_deg_rate=new_deg,
        fresh_tyre_advantage=fresh_adv,
        rival_pit_delay=rival_delay,
        horizon_laps=horizon,
        base_lap_time=base_pace,
    )

    k1, k2, k3 = st.columns(3)
    k1.metric("Strategy Verdict", summary["verdict"])
    k2.metric(
        "Projected Gap When Rival Exits",
        f"{summary['gap_after_rival_pits']:+.3f}s",
        "Negative = You jumped ahead",
    )
    k3.metric("Net Undercut Swing", f"{summary['net_undercut_gain']:+.3f}s")

    fig_sim = go.Figure()
    fig_sim.add_hline(y=0, line_dash="dash", line_color="#10B981", annotation_text="Track Position Crossover (0.0s)")
    fig_sim.add_trace(
        go.Scatter(
            x=sim_df["lap"],
            y=sim_df["gap_to_rival"],
            mode="lines+markers",
            name="Gap to Rival (sec)",
            line=dict(color="#38BDF8", width=3),
            marker=dict(size=8),
            hovertemplate="Lap %{x}<br>Gap to Rival: %{y:+.3f}s<extra></extra>",
        )
    )
    fig_sim.update_layout(
        xaxis_title="Race Lap",
        yaxis_title="Gap to Rival (sec) — Below 0 = Ahead",
        height=390,
        margin=dict(l=10, r=10, t=20, b=10),
    )
    st.plotly_chart(fig_sim, width="stretch")

    with st.expander("View Lap-by-Lap Simulation Table"):
        st.dataframe(sim_df, width="stretch", hide_index=True)