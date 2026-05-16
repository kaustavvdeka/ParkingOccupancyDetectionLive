"""
Reusable Streamlit UI Components for Traffic Monitoring Dashboard.
Premium card widgets, gauges, charts, and status indicators.
"""
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict
import pandas as pd


def render_metric_card(
    title: str,
    value: str,
    icon: str = "",
    delta: str = None,
    color: str = "#00E676",
):
    """Render a premium glassmorphic metric card."""
    delta_html = ""
    if delta:
        delta_color = "#00E676" if "+" in str(delta) or "▲" in str(delta) else "#FF5252"
        delta_html = f'<p class="delta" style="color:{delta_color};">{delta}</p>'

    st.markdown(f"""
        <div class="metric-card">
            <p class="label">{icon} {title}</p>
            <p class="value" style="color:{color};">{value}</p>
            {delta_html}
        </div>
    """, unsafe_allow_html=True)


def render_congestion_badge(level: str):
    """Render a colored congestion-level badge."""
    level_lower = level.lower()
    css_class = f"badge-{level_lower}"
    st.markdown(
        f'<span class="badge {css_class}">{level.upper()}</span>',
        unsafe_allow_html=True,
    )


def render_occupancy_gauge(occupancy: float):
    """Render a professional occupancy gauge chart."""
    color = "#00E676"
    if occupancy > 60:
        color = "#FF5252"
    elif occupancy > 30:
        color = "#FF9100"

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=occupancy,
        number={"suffix": "%", "font": {"size": 42, "color": "white"}},
        domain={"x": [0, 1], "y": [0, 1]},
        title={"text": "Road Occupancy", "font": {"color": "#94A3B8", "size": 14}},
        gauge={
            "axis": {
                "range": [0, 100],
                "tickwidth": 1,
                "tickcolor": "#334155",
                "dtick": 20,
            },
            "bar": {"color": color, "thickness": 0.3},
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 30], "color": "rgba(0,230,118,0.08)"},
                {"range": [30, 60], "color": "rgba(255,145,0,0.08)"},
                {"range": [60, 100], "color": "rgba(255,82,82,0.08)"},
            ],
            "threshold": {
                "line": {"color": "#FF5252", "width": 3},
                "thickness": 0.8,
                "value": 80,
            },
        },
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "white", "family": "Inter"},
        height=220,
        margin=dict(l=30, r=30, t=40, b=10),
    )
    st.plotly_chart(fig, use_container_width=True)


def render_vehicle_distribution(distribution: Dict):
    """Render a donut chart of vehicle type distribution."""
    df = pd.DataFrame(
        list(distribution.items()), columns=["Vehicle Type", "Count"]
    )
    df = df[df["Count"] > 0]
    df["Vehicle Type"] = df["Vehicle Type"].str.replace("_", " ").str.title()

    if df.empty:
        st.info("No vehicle data available yet.")
        return

    colors = ["#00E676", "#448AFF", "#FF9100", "#E040FB", "#00E5FF"]
    fig = px.pie(
        df,
        values="Count",
        names="Vehicle Type",
        hole=0.55,
        color_discrete_sequence=colors,
    )
    fig.update_traces(
        textposition="outside",
        textinfo="label+percent",
        textfont_size=11,
        marker=dict(line=dict(color="#0A0E17", width=2)),
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#CBD5E1", "family": "Inter"},
        showlegend=False,
        height=280,
        margin=dict(l=10, r=10, t=10, b=10),
    )
    st.plotly_chart(fig, use_container_width=True)


def render_vehicle_counts_table(counts: Dict):
    """Render a styled vehicle counts table."""
    icons = {
        "car": "🚗",
        "bike": "🏍️",
        "truck": "🚛",
        "bus": "🚌",
        "auto_rickshaw": "🛺",
    }
    rows = []
    for vtype, count in counts.items():
        icon = icons.get(vtype, "🚙")
        label = vtype.replace("_", " ").title()
        rows.append({"Type": f"{icon} {label}", "Count": count})

    if rows:
        df = pd.DataFrame(rows)
        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True,
            column_config={"Count": st.column_config.ProgressColumn(
                "Count", min_value=0, max_value=max(c["Count"] for c in rows) or 1,
                format="%d"
            )},
        )


def render_trend_chart(data: list, x_key: str, y_key: str, title: str = ""):
    """Render a styled area chart for trend data."""
    if not data:
        st.info("No trend data available.")
        return

    df = pd.DataFrame(data)
    fig = px.area(
        df,
        x=x_key,
        y=y_key,
        title=title,
        template="plotly_dark",
        color_discrete_sequence=["#00E676"],
    )
    fig.update_traces(
        fill="tozeroy",
        fillcolor="rgba(0,230,118,0.1)",
        line=dict(width=2.5),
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


def render_status_indicator(online: bool = True):
    """Render a pulsing online/offline status dot."""
    status = "online" if online else "offline"
    label = "Online" if online else "Offline"
    st.markdown(
        f'<span class="status-dot {status}"></span> <span style="color:#94A3B8;font-size:13px;">{label}</span>',
        unsafe_allow_html=True,
    )
