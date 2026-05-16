"""
📹 Camera Management Page.
Add, view, edit and delete camera/stream configurations stored
in the SQLite database.
"""
import streamlit as st
import json
from database.db_manager import DatabaseManager
from app.components import render_metric_card, render_status_indicator


def app():
    st.title("📹 Camera Management")
    st.caption("Configure and manage video sources for live monitoring")

    db = DatabaseManager()
    cameras = db.get_cameras(active_only=False)

    # ── Summary ──────────────────────────────────────────────────
    total = len(cameras)
    active = sum(1 for c in cameras if c.is_active)
    c1, c2, c3 = st.columns(3)
    with c1:
        render_metric_card("Total Cameras", str(total), icon="📹")
    with c2:
        render_metric_card("Active", str(active), icon="🟢", color="#00E676")
    with c3:
        render_metric_card("Inactive", str(total - active), icon="🔴", color="#FF5252")

    st.markdown("---")

    # ── Add New Camera Form ──────────────────────────────────────
    with st.expander("➕ Add New Camera / Stream", expanded=(total == 0)):
        with st.form("add_camera_form", clear_on_submit=True):
            fc1, fc2 = st.columns(2)
            with fc1:
                cam_name = st.text_input("Camera Name *", placeholder="Main Intersection")
                cam_location = st.text_input("Location", placeholder="Gate 1 - Main Road")
                source_type = st.selectbox(
                    "Source Type", ["webcam", "rtsp", "ip", "file"]
                )
            with fc2:
                source_url = st.text_input(
                    "Source URL / Index",
                    placeholder="0  or  rtsp://user:pass@ip:port/stream",
                )
                res_w = st.number_input("Width (px)", value=1280, step=10)
                res_h = st.number_input("Height (px)", value=720, step=10)

            fps_target = st.slider("Target FPS", 5, 60, 30)
            submitted = st.form_submit_button("💾 Save Camera", type="primary")

            if submitted:
                if not cam_name.strip():
                    st.error("Camera Name is required.")
                else:
                    db.add_camera({
                        "name": cam_name.strip(),
                        "source_type": source_type,
                        "source_url": source_url.strip() or "0",
                        "location": cam_location.strip(),
                        "resolution_w": int(res_w),
                        "resolution_h": int(res_h),
                        "fps_target": fps_target,
                    })
                    st.success(f"✅ Camera **{cam_name}** added successfully!")
                    st.rerun()

    st.markdown("---")

    # ── Camera List ──────────────────────────────────────────────
    if not cameras:
        st.info("No cameras configured yet. Add one above to get started.")
        return

    st.subheader(f"Configured Sources ({total})")

    for cam in cameras:
        status_color = "#00E676" if cam.is_active else "#FF5252"
        status_text = "Active" if cam.is_active else "Inactive"

        with st.container():
            st.markdown(f"""
                <div style="
                    background: linear-gradient(135deg,#1A1F2E,#1E2433);
                    border: 1px solid rgba(255,255,255,0.06);
                    border-left: 4px solid {status_color};
                    border-radius: 12px;
                    padding: 16px 20px;
                    margin-bottom: 12px;
                ">
                    <div style="display:flex;justify-content:space-between;align-items:center;">
                        <div>
                            <span style="color:#F1F5F9;font-weight:600;font-size:15px;">
                                📹 {cam.name}
                            </span>
                            <span style="
                                margin-left:12px;padding:2px 10px;
                                border-radius:20px;font-size:11px;font-weight:600;
                                background:{'rgba(0,230,118,0.12)' if cam.is_active else 'rgba(255,82,82,0.12)'};
                                color:{status_color};
                            ">{status_text}</span>
                        </div>
                        <span style="color:#64748B;font-size:12px;">ID: {cam.id}</span>
                    </div>
                    <div style="margin-top:10px;color:#94A3B8;font-size:13px;line-height:1.8;">
                        📍 <b>Location:</b> {cam.location or '—'} &nbsp;|&nbsp;
                        🔗 <b>URL:</b> <code style="color:#00E5FF;">{cam.source_url}</code><br>
                        📐 <b>Resolution:</b> {cam.resolution_w}×{cam.resolution_h} &nbsp;|&nbsp;
                        🎯 <b>Type:</b> {cam.source_type} &nbsp;|&nbsp;
                        🎞️ <b>FPS:</b> {cam.fps_target}
                    </div>
                </div>
            """, unsafe_allow_html=True)

            # Action buttons
            btn_cols = st.columns([1, 1, 1, 6])
            with btn_cols[0]:
                toggle_label = "⏸ Disable" if cam.is_active else "▶ Enable"
                if st.button(toggle_label, key=f"toggle_{cam.id}"):
                    db.update_camera(cam.id, {"is_active": not cam.is_active})
                    st.rerun()
            with btn_cols[1]:
                if st.button("🗑 Delete", key=f"del_{cam.id}"):
                    db.delete_camera(cam.id)
                    st.success(f"Camera **{cam.name}** deleted.")
                    st.rerun()

    # ── Stream test helper ───────────────────────────────────────
    st.markdown("---")
    with st.expander("🔧 Test Stream Connection"):
        test_url = st.text_input("Stream URL to test", placeholder="rtsp://... or 0")
        if st.button("Test Connection"):
            if test_url:
                import cv2 as _cv2
                try:
                    src = int(test_url)
                except ValueError:
                    src = test_url
                cap = _cv2.VideoCapture(src)
                if cap.isOpened():
                    ret, frame = cap.read()
                    cap.release()
                    if ret:
                        import numpy as np
                        from PIL import Image
                        frame_rgb = _cv2.cvtColor(frame, _cv2.COLOR_BGR2RGB)
                        st.success("✅ Stream opened successfully!")
                        st.image(Image.fromarray(frame_rgb), caption="First frame", use_container_width=True)
                    else:
                        st.warning("⚠️ Stream opened but could not read a frame.")
                else:
                    st.error("❌ Failed to connect to stream.")
            else:
                st.warning("Enter a URL or index to test.")
