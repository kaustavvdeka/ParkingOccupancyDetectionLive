"""
Traffic Occupancy Detection System — Main Entry Point.
A real-time AI-powered traffic monitoring dashboard built with
Streamlit, YOLOv8, ByteTrack-style tracking, and OpenCV.
"""
import streamlit as st
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# ── Page Config ──────────────────────────────────────────────────
st.set_page_config(
    page_title="TrafficVision AI — Occupancy Detection",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Apply premium styles ─────────────────────────────────────────
from app.styles import apply_custom_styles
apply_custom_styles()

# ── Page imports ────────────────────────────────────────────────
import app.pages.dashboard as dashboard
import app.pages.live_detection as live_detection
import app.pages.video_analysis as video_analysis
import app.pages.image_analysis as image_analysis
import app.pages.camera_management as camera_management
import app.pages.historical_reports as historical_reports

# ── Create required directories ──────────────────────────────────
for d in ("./uploads", "./outputs", "./reports", "./static"):
    os.makedirs(d, exist_ok=True)

# ── Sidebar Navigation ──────────────────────────────────────────
def sidebar():
    with st.sidebar:
        st.markdown("""
            <div style="text-align:center;padding:16px 0 8px;">
                <h2 style="
                    background: linear-gradient(135deg,#00E676,#00E5FF);
                    -webkit-background-clip:text;
                    -webkit-text-fill-color:transparent;
                    margin:0;font-size:22px;font-weight:700;letter-spacing:-0.5px;
                ">🚦 TrafficVision AI</h2>
                <p style="color:#64748B;font-size:12px;margin-top:4px;">
                    Smart Occupancy Detection
                </p>
            </div>
        """, unsafe_allow_html=True)

        st.markdown("---")

        page = st.radio(
            "Navigation",
            [
                "📊 Dashboard",
                "🔴 Live Detection",
                "🎬 Video Analysis",
                "🖼️ Image Analysis",
                "📹 Camera Management",
                "📈 Historical Reports",
            ],
            label_visibility="collapsed",
        )

        st.markdown("---")

        # System Status
        from app.components import render_status_indicator
        render_status_indicator(online=True)

        st.markdown("""
            <div style="
                padding:12px;margin-top:12px;
                background:rgba(255,255,255,0.03);
                border-radius:10px;border:1px solid rgba(255,255,255,0.06);
                font-size:11px;color:#64748B;
            ">
                <b style="color:#94A3B8;">Model:</b> YOLOv8n<br>
                <b style="color:#94A3B8;">Tracker:</b> ByteTrack<br>
                <b style="color:#94A3B8;">DB:</b> SQLite
            </div>
        """, unsafe_allow_html=True)

        return page


def main():
    page = sidebar()

    if page == "📊 Dashboard":
        dashboard.app()
    elif page == "🔴 Live Detection":
        live_detection.app()
    elif page == "🎬 Video Analysis":
        video_analysis.app()
    elif page == "🖼️ Image Analysis":
        image_analysis.app()
    elif page == "📹 Camera Management":
        camera_management.app()
    elif page == "📈 Historical Reports":
        historical_reports.app()


if __name__ == "__main__":
    main()
