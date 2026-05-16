"""
📊 Analytics Dashboard Page.
Shows real-time metrics, hourly trends, vehicle distribution,
congestion history, and recent detection logs.
"""
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from analytics.engine import AnalyticsEngine
from database.db_manager import DatabaseManager
from app.components import (
    render_metric_card,
    render_vehicle_distribution,
    render_occupancy_gauge,
    render_trend_chart,
    render_congestion_badge,
)


def app():
    st.title("📊 Analytics Dashboard")
    st.caption("System-wide real-time metrics and historical insights")

    db = DatabaseManager()
    engine = AnalyticsEngine(db)
    metrics = engine.get_dashboard_metrics()

    # ── Top Metric Cards ─────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4, gap="medium")
    with c1:
        render_metric_card(
            "Vehicles Today", str(metrics["total_vehicles_today"]),
            icon="🚗", color="#00E676",
        )
    with c2:
        occ = metrics["avg_occupancy_today"]
        occ_color = "#00E676" if occ < 30 else ("#FF9100" if occ < 60 else "#FF5252")
        render_metric_card(
            "Avg Occupancy", f"{occ}%", icon="📐", color=occ_color,
        )
    with c3:
        render_metric_card(
            "Active Cameras", str(metrics["active_cameras"]),
            icon="📹", color="#448AFF",
        )
    with c4:
        alert_count = db.get_total_counts()["unacknowledged_alerts"]
        render_metric_card(
            "Active Alerts", str(alert_count),
            icon="🔔",
            color="#FF5252" if alert_count > 0 else "#00E676",
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Charts Row ───────────────────────────────────────────────
    left, right = st.columns([2, 1], gap="large")

    with left:
        st.subheader("Hourly Traffic Trend")
        render_trend_chart(
            metrics["hourly_trend"],
            x_key="hour", y_key="avg_vehicles",
            title="Average vehicles per hour (today)",
        )

    with right:
        st.subheader("Vehicle Distribution (24h)")
        render_vehicle_distribution(metrics["vehicle_distribution"])

    st.markdown("---")

    # ── Occupancy Gauge + Congestion ─────────────────────────────
    g1, g2 = st.columns(2, gap="large")

    with g1:
        st.subheader("Current Occupancy")
        render_occupancy_gauge(occ)

    with g2:
        st.subheader("Congestion Breakdown (24h)")
        congestion_dist = db.get_congestion_distribution(24)
        if congestion_dist:
            labels = list(congestion_dist.keys())
            values = list(congestion_dist.values())
            colors_map = {"low": "#00E676", "medium": "#FF9100", "high": "#FF5252"}
            colors = [colors_map.get(l, "#448AFF") for l in labels]

            fig = go.Figure(data=[go.Bar(
                x=[l.upper() for l in labels], y=values,
                marker_color=colors,
                text=values, textposition="auto",
            )])
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font={"color": "#94A3B8", "family": "Inter"},
                xaxis=dict(gridcolor="rgba(255,255,255,0.04)"),
                yaxis=dict(gridcolor="rgba(255,255,255,0.04)"),
                height=260,
                margin=dict(l=20, r=20, t=10, b=20),
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No congestion data yet.")

    st.markdown("---")

    # ── Recent Detection Log ─────────────────────────────────────
    st.subheader("Recent Detection Log")
    recent = db.get_recent_detections(limit=15)
    if recent:
        rows = []
        for r in recent:
            rows.append({
                "Timestamp": r.timestamp.strftime("%H:%M:%S") if r.timestamp else "",
                "Source": r.source_type or "",
                "Vehicles": r.total_vehicles,
                "Occupancy": f"{r.occupancy_percentage:.1f}%",
                "Congestion": (r.congestion_level or "low").upper(),
                "Cars": r.cars, "Bikes": r.bikes,
                "Trucks": r.trucks, "Buses": r.buses,
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("No detections logged yet. Run Live or Video analysis to populate data.")

    # ── Export ────────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    e1, e2, _ = st.columns([1, 1, 3])
    with e1:
        if st.button("📥 Export CSV", use_container_width=True):
            path = engine.export_data(format="csv")
            st.success(f"Saved → `{path}`")
    with e2:
        if st.button("📥 Export JSON", use_container_width=True):
            path = engine.export_data(format="json")
            st.success(f"Saved → `{path}`")
