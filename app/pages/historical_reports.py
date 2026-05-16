"""
📈 Historical Reports Page.
Browse, filter and export historical detection analytics.
Shows daily summaries, peak-hour analysis, congestion trends,
and processed media history.
"""
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, date, timedelta
from analytics.engine import AnalyticsEngine
from database.db_manager import DatabaseManager
from app.components import render_metric_card, render_vehicle_distribution


def app():
    st.title("📈 Historical Reports")
    st.caption("Browse, filter and export past traffic analytics data")

    db = DatabaseManager()
    engine = AnalyticsEngine(db)

    # ── Date Range Filter ────────────────────────────────────────
    st.markdown("### 🗓️ Date Range")
    f1, f2, _ = st.columns([1, 1, 3])
    with f1:
        days_back = st.selectbox("Preset Range", [7, 14, 30, 60], index=0,
                                  format_func=lambda x: f"Last {x} days")
    with f2:
        custom = st.checkbox("Custom Range", value=False)

    start_date = date.today() - timedelta(days=days_back)
    end_date = date.today()

    if custom:
        d1, d2 = st.columns(2)
        with d1:
            start_date = st.date_input("From", value=start_date)
        with d2:
            end_date = st.date_input("To", value=end_date)

    st.markdown("---")

    # ── Daily Summary ────────────────────────────────────────────
    st.subheader("📅 Daily Traffic Summary")
    daily = engine.generate_daily_report(days=(end_date - start_date).days + 1)

    if not daily.empty:
        # Summary metric row
        total_samples = int(daily.get("total_samples", pd.Series([0])).sum())
        avg_veh = daily["avg_vehicles"].mean() if "avg_vehicles" in daily else 0
        max_veh = daily["max_vehicles"].max() if "max_vehicles" in daily else 0
        avg_occ = daily["avg_occupancy"].mean() if "avg_occupancy" in daily else 0

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_metric_card("Log Entries", str(total_samples), icon="📋")
        with m2:
            render_metric_card("Avg Vehicles/hr", f"{avg_veh:.1f}", icon="🚗")
        with m3:
            render_metric_card("Peak Vehicles", str(int(max_veh)), icon="📈", color="#FF9100")
        with m4:
            render_metric_card("Avg Occupancy", f"{avg_occ:.1f}%", icon="📐")

        st.markdown("<br>", unsafe_allow_html=True)

        # Vehicle trend chart
        if "date" in daily.columns and "avg_vehicles" in daily.columns:
            fig = px.bar(
                daily, x="date", y="avg_vehicles",
                title="Daily Average Vehicle Count",
                template="plotly_dark",
                color_discrete_sequence=["#448AFF"],
                text_auto=".0f",
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font={"family": "Inter", "color": "#94A3B8"},
                xaxis=dict(gridcolor="rgba(255,255,255,0.04)"),
                yaxis=dict(gridcolor="rgba(255,255,255,0.04)"),
                height=320,
                margin=dict(l=20, r=20, t=40, b=20),
            )
            st.plotly_chart(fig, use_container_width=True)

        # Occupancy trend
        if "date" in daily.columns and "avg_occupancy" in daily.columns:
            fig2 = px.line(
                daily, x="date", y="avg_occupancy",
                title="Daily Average Occupancy (%)",
                template="plotly_dark",
                color_discrete_sequence=["#00E676"],
                markers=True,
            )
            fig2.add_hline(y=30, line_dash="dot", line_color="#FF9100",
                           annotation_text="Medium threshold")
            fig2.add_hline(y=60, line_dash="dot", line_color="#FF5252",
                           annotation_text="High threshold")
            fig2.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font={"family": "Inter", "color": "#94A3B8"},
                xaxis=dict(gridcolor="rgba(255,255,255,0.04)"),
                yaxis=dict(gridcolor="rgba(255,255,255,0.04)"),
                height=300,
                margin=dict(l=20, r=20, t=40, b=20),
            )
            st.plotly_chart(fig2, use_container_width=True)

        st.markdown("---")

        # Full table
        st.subheader("Raw Daily Data")
        display_cols = [c for c in daily.columns if c in [
            "date", "avg_vehicles", "max_vehicles", "avg_occupancy",
            "total_cars", "total_bikes", "total_trucks", "total_buses",
        ]]
        st.dataframe(daily[display_cols], use_container_width=True, hide_index=True)
    else:
        st.info("No daily data found for the selected range. Run Live or Video analysis first.")

    st.markdown("---")

    # ── Peak Hour Analysis ───────────────────────────────────────
    st.subheader("⏰ Peak Hour Analysis (Today)")
    hourly = db.get_hourly_stats(date.today())

    if hourly:
        df_hourly = pd.DataFrame(hourly)
        peak_row = df_hourly.loc[df_hourly["avg_vehicles"].idxmax()]

        h1, h2 = st.columns([2, 1], gap="large")
        with h1:
            fig3 = px.bar(
                df_hourly, x="hour", y="avg_vehicles",
                title="Avg vehicles per hour (today)",
                template="plotly_dark",
                color="avg_occupancy",
                color_continuous_scale=["#00E676", "#FF9100", "#FF5252"],
                text_auto=".0f",
            )
            fig3.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font={"family": "Inter", "color": "#94A3B8"},
                xaxis=dict(title="Hour", gridcolor="rgba(255,255,255,0.04)"),
                yaxis=dict(title="Avg Vehicles", gridcolor="rgba(255,255,255,0.04)"),
                height=320,
                margin=dict(l=20, r=20, t=40, b=20),
            )
            st.plotly_chart(fig3, use_container_width=True)

        with h2:
            st.markdown("**🏆 Peak Hour Stats**")
            render_metric_card("Peak Hour", f"{peak_row['hour']}:00", icon="⏰", color="#FF9100")
            st.markdown("<br>", unsafe_allow_html=True)
            render_metric_card("Peak Vehicles", str(int(peak_row["max_vehicles"])), icon="🚗")
            st.markdown("<br>", unsafe_allow_html=True)
            render_metric_card("Peak Occupancy", f"{peak_row['avg_occupancy']:.1f}%", icon="📐")
    else:
        st.info("No hourly data available for today.")

    st.markdown("---")

    # ── Processed Media Log ──────────────────────────────────────
    st.subheader("🗂️ Processed Media History")
    media_list = db.get_processed_media(limit=20)

    if media_list:
        rows = []
        for m in media_list:
            rows.append({
                "File": m.original_filename or "—",
                "Type": m.media_type or "—",
                "Frames": m.processed_frames,
                "Avg Occupancy": f"{m.avg_occupancy:.1f}%",
                "Total Detections": m.total_detections,
                "Process Time": f"{m.processing_time_sec:.1f}s",
                "Status": (m.status or "").upper(),
                "Processed At": (
                    m.created_at.strftime("%Y-%m-%d %H:%M") if m.created_at else "—"
                ),
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("No processed media logs found.")

    st.markdown("---")

    # ── Export ───────────────────────────────────────────────────
    st.subheader("📥 Export Reports")
    e1, e2, e3 = st.columns([1, 1, 3])
    with e1:
        if st.button("Export CSV", use_container_width=True):
            path = engine.export_data(format="csv")
            st.success(f"✅ Saved → `{path}`")
    with e2:
        if st.button("Export JSON", use_container_width=True):
            path = engine.export_data(format="json")
            st.success(f"✅ Saved → `{path}`")

    # Inline download
    if not daily.empty:
        csv_bytes = daily.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download This Report as CSV",
            data=csv_bytes,
            file_name=f"traffic_report_{start_date}_{end_date}.csv",
            mime="text/csv",
            use_container_width=True,
        )
