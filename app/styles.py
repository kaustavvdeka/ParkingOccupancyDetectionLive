"""
Premium dark-theme styling for the Traffic Monitoring Dashboard.
Applies glassmorphism, gradient accents, and refined typography.
"""
import streamlit as st


def apply_custom_styles():
    """Inject the full custom CSS into the Streamlit page."""
    st.markdown("""
    <style>
    /* ── Import Google Font ────────────────────────────────────── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* ── Root Variables ────────────────────────────────────────── */
    :root {
        --bg-primary: #0A0E17;
        --bg-secondary: #111827;
        --bg-card: #1A1F2E;
        --bg-card-hover: #222839;
        --accent-green: #00E676;
        --accent-blue: #448AFF;
        --accent-orange: #FF9100;
        --accent-red: #FF5252;
        --accent-cyan: #00E5FF;
        --text-primary: #F1F5F9;
        --text-secondary: #94A3B8;
        --border-color: rgba(255,255,255,0.06);
        --glow-green: rgba(0,230,118,0.15);
        --glow-blue: rgba(68,138,255,0.15);
    }

    /* ── Global App ────────────────────────────────────────────── */
    .stApp {
        background: linear-gradient(160deg, var(--bg-primary) 0%, #0F1629 50%, var(--bg-primary) 100%);
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: var(--text-primary);
    }

    /* ── Sidebar ───────────────────────────────────────────────── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0D1321 0%, #111827 100%);
        border-right: 1px solid var(--border-color);
    }
    section[data-testid="stSidebar"] .stRadio label {
        color: var(--text-secondary) !important;
        font-weight: 500;
        transition: color 0.2s;
    }
    section[data-testid="stSidebar"] .stRadio label:hover {
        color: var(--accent-green) !important;
    }

    /* ── Headings ──────────────────────────────────────────────── */
    h1 {
        background: linear-gradient(135deg, var(--accent-green), var(--accent-cyan));
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700 !important;
        letter-spacing: -0.5px;
    }
    h2, h3 {
        color: var(--text-primary) !important;
        font-weight: 600 !important;
    }

    /* ── Metric Cards ─────────────────────────────────────────── */
    .metric-card {
        background: linear-gradient(135deg, var(--bg-card) 0%, #1E2433 100%);
        border: 1px solid var(--border-color);
        border-radius: 16px;
        padding: 24px 20px;
        text-align: center;
        backdrop-filter: blur(12px);
        transition: transform 0.25s ease, box-shadow 0.25s ease;
    }
    .metric-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 12px 40px rgba(0,0,0,0.4);
    }
    .metric-card .label {
        color: var(--text-secondary);
        font-size: 12px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        margin-bottom: 12px;
    }
    .metric-card .value {
        font-size: 36px;
        font-weight: 700;
        margin: 0;
        line-height: 1.1;
    }
    .metric-card .delta {
        font-size: 12px;
        margin-top: 8px;
        font-weight: 500;
    }

    /* ── Congestion Badge ─────────────────────────────────────── */
    .badge {
        display: inline-block;
        padding: 4px 14px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.8px;
    }
    .badge-low { background: rgba(0,230,118,0.15); color: #00E676; }
    .badge-medium { background: rgba(255,145,0,0.15); color: #FF9100; }
    .badge-high { background: rgba(255,82,82,0.15); color: #FF5252; }

    /* ── Buttons ───────────────────────────────────────────────── */
    .stButton > button {
        background: linear-gradient(135deg, var(--accent-green), #00C853) !important;
        color: #000 !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        font-family: 'Inter', sans-serif !important;
        letter-spacing: 0.3px;
        transition: all 0.2s ease !important;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 24px rgba(0,230,118,0.3) !important;
    }

    /* ── DataFrames & Tables ───────────────────────────────────── */
    .stDataFrame {
        border-radius: 12px;
        overflow: hidden;
    }

    /* ── Sliders ───────────────────────────────────────────────── */
    .stSlider > div > div {
        color: var(--accent-green) !important;
    }

    /* ── File Uploader ────────────────────────────────────────── */
    .stFileUploader {
        border-radius: 12px;
    }

    /* ── Progress Bar ─────────────────────────────────────────── */
    .stProgress > div > div {
        background: linear-gradient(90deg, var(--accent-green), var(--accent-cyan)) !important;
        border-radius: 8px;
    }

    /* ── Dividers ──────────────────────────────────────────────── */
    hr {
        border-color: var(--border-color) !important;
    }

    /* ── Alert Boxes ──────────────────────────────────────────── */
    .stAlert {
        border-radius: 12px !important;
    }

    /* ── Scrollbar ─────────────────────────────────────────────── */
    ::-webkit-scrollbar { width: 6px; height: 6px; }
    ::-webkit-scrollbar-track { background: var(--bg-primary); }
    ::-webkit-scrollbar-thumb { background: #334155; border-radius: 4px; }
    ::-webkit-scrollbar-thumb:hover { background: #475569; }

    /* ── Status Indicator ──────────────────────────────────────── */
    .status-dot {
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        margin-right: 6px;
        animation: pulse-glow 2s ease-in-out infinite;
    }
    .status-dot.online { background: var(--accent-green); }
    .status-dot.offline { background: var(--accent-red); }

    @keyframes pulse-glow {
        0%, 100% { opacity: 1; box-shadow: 0 0 4px currentColor; }
        50% { opacity: 0.5; box-shadow: 0 0 12px currentColor; }
    }
    </style>
    """, unsafe_allow_html=True)
