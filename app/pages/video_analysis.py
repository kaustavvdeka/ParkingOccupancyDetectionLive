"""
🎬 Video Analysis Page.
Upload a traffic video, process it frame-by-frame with YOLOv8
tracking, generate annotated output and analytics summary.
"""
import streamlit as st
import cv2
import os
import time
import tempfile
import json
import pandas as pd
from models.detector import VehicleDetector
from models.tracker import VehicleTracker
from utils.occupancy import OccupancyCalculator
from utils.visualizer import FrameAnnotator
from app.components import (
    render_metric_card,
    render_vehicle_distribution,
    render_trend_chart,
)
from database.db_manager import DatabaseManager


def app():
    st.title("🎬 Video Traffic Analysis")
    st.caption("Upload a recorded video — get annotated output with full analytics")

    uploaded = st.file_uploader(
        "Drop a traffic video here",
        type=["mp4", "avi", "mov", "mkv"],
        help="Max recommended size: 500 MB",
    )

    if uploaded is None:
        # Placeholder empty state
        st.markdown("""
            <div style="
                border: 2px dashed rgba(255,255,255,0.1);
                border-radius: 16px; padding: 60px 20px;
                text-align: center; color: #475569;
            ">
                <div style="font-size:48px;margin-bottom:16px;">📁</div>
                <p style="font-size:16px;margin:0;">Upload a video to begin analysis</p>
                <p style="font-size:13px;margin-top:8px;">Supports MP4, AVI, MOV, MKV</p>
            </div>
        """, unsafe_allow_html=True)
        return

    # Preview
    st.video(uploaded)
    st.markdown("---")

    # Settings
    c1, c2, c3 = st.columns(3)
    with c1:
        confidence = st.slider("Confidence Threshold", 0.10, 1.0, 0.40, 0.05)
    with c2:
        frame_skip = st.slider("Frame Skip", 1, 5, 1, help="Process every Nth frame for speed")
    with c3:
        show_heatmap = st.checkbox("Enable Heatmap Overlay", value=True)
        show_legend = st.checkbox("Show Vehicle Legend", value=True)

    if not st.button("🚀 Start Analysis", type="primary"):
        return

    # ── Processing ────────────────────────────────────────────────
    os.makedirs("./outputs", exist_ok=True)
    os.makedirs("./uploads", exist_ok=True)

    # Save upload
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tfile.write(uploaded.read())
    tfile.flush()

    # Init models
    detector = VehicleDetector(confidence=confidence)
    tracker = VehicleTracker()
    occ_calc = OccupancyCalculator()
    annotator = FrameAnnotator()
    db = DatabaseManager()

    cap = cv2.VideoCapture(tfile.name)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    vid_fps = max(int(cap.get(cv2.CAP_PROP_FPS)), 1)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_filename = f"analyzed_{int(time.time())}.mp4"
    out_path = os.path.join("./outputs", out_filename)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(out_path, fourcc, vid_fps // frame_skip, (width, height))

    # UI placeholders
    progress_bar = st.progress(0, text="Initializing…")
    status_col, frame_col = st.columns([1, 2])
    frame_ph = frame_col.empty()
    stats_ph = status_col.empty()

    # Accumulators
    frame_idx = 0
    processed = 0
    all_occupancies = []
    all_counts = {"car": 0, "bike": 0, "truck": 0, "bus": 0, "auto_rickshaw": 0}
    occ_timeline = []
    t_start = time.time()

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1

            # Frame skip
            if frame_idx % frame_skip != 0:
                out.write(frame)  # write original on skipped frames
                continue

            processed += 1

            # Pipeline
            det = detector.detect(frame)
            tracks = tracker.update(det["detections"])
            occ = occ_calc.calculate(det["detections"], (width, height))

            heatmap_overlay = None
            if show_heatmap:
                heatmap_overlay = occ_calc.get_heatmap_overlay(frame)

            annotated = annotator.annotate(
                frame, tracks, occ,
                show_heatmap=show_heatmap,
                heatmap_overlay=heatmap_overlay,
            )
            if show_legend:
                annotated = annotator.draw_vehicle_legend(annotated)

            out.write(annotated)

            # Accumulate stats
            occ_val = occ["occupancy_percentage"]
            all_occupancies.append(occ_val)
            for k in all_counts:
                all_counts[k] += det["counts"].get(k, 0)

            if processed % 10 == 0:
                occ_timeline.append({
                    "frame": frame_idx,
                    "occupancy": occ_val,
                    "vehicles": len(tracks),
                })

            # Update UI every 15 processed frames
            if processed % 15 == 0:
                pct = frame_idx / max(total_frames, 1)
                elapsed = time.time() - t_start
                eta = (elapsed / max(processed, 1)) * (total_frames - frame_idx) / frame_skip
                progress_bar.progress(
                    min(pct, 1.0),
                    text=f"Processing… {frame_idx}/{total_frames} frames  |  ETA: {eta:.0f}s",
                )
                frame_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                frame_ph.image(frame_rgb, channels="RGB", use_container_width=True)

                with stats_ph.container():
                    render_metric_card("Frames Done", str(processed), icon="🎞️")
                    st.markdown("<br>", unsafe_allow_html=True)
                    render_metric_card(
                        "Avg Occupancy",
                        f"{sum(all_occupancies)/len(all_occupancies):.1f}%",
                        icon="📐",
                    )
                    st.markdown("<br>", unsafe_allow_html=True)
                    render_metric_card(
                        "Total Detections",
                        str(sum(all_counts.values())),
                        icon="🚗",
                    )

    finally:
        cap.release()
        out.release()
        os.unlink(tfile.name)

    progress_bar.progress(1.0, text="✅ Analysis complete!")

    # ── Log to DB ────────────────────────────────────────────────
    avg_occ = sum(all_occupancies) / max(len(all_occupancies), 1)
    proc_time = time.time() - t_start

    media_id = db.log_processed_media({
        "original_filename": uploaded.name,
        "original_path": "",
        "processed_path": out_path,
        "media_type": "video",
        "total_frames": total_frames,
        "processed_frames": processed,
        "total_detections": sum(all_counts.values()),
        "avg_occupancy": avg_occ,
        "processing_time_sec": proc_time,
        "status": "completed",
        "analytics_summary": {
            "vehicle_counts": all_counts,
            "avg_occupancy": round(avg_occ, 1),
        },
    })
    db.update_media_status(media_id.id, "completed")

    st.markdown("---")
    st.success(f"✅ Processed **{processed}** frames in **{proc_time:.1f}s**")

    # ── Results Columns ──────────────────────────────────────────
    r1, r2 = st.columns([1, 1], gap="large")

    with r1:
        st.subheader("📊 Vehicle Distribution")
        render_vehicle_distribution(all_counts)

    with r2:
        st.subheader("📈 Occupancy Over Time")
        render_trend_chart(
            occ_timeline, x_key="frame", y_key="occupancy",
            title="Occupancy % across video frames",
        )

    # ── Summary Cards ────────────────────────────────────────────
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        render_metric_card("Total Vehicles", str(sum(all_counts.values())), icon="🚗")
    with s2:
        render_metric_card("Avg Occupancy", f"{avg_occ:.1f}%", icon="📐")
    with s3:
        render_metric_card("Processing Time", f"{proc_time:.1f}s", icon="⏱️")
    with s4:
        render_metric_card("Processed Frames", str(processed), icon="🎞️")

    # ── Download annotated video ─────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    if os.path.exists(out_path):
        with open(out_path, "rb") as f:
            st.download_button(
                label="📥 Download Annotated Video",
                data=f,
                file_name=out_filename,
                mime="video/mp4",
                use_container_width=True,
            )

    # ── Export analytics CSV ─────────────────────────────────────
    df_timeline = pd.DataFrame(occ_timeline)
    if not df_timeline.empty:
        csv_data = df_timeline.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Analytics CSV",
            data=csv_data,
            file_name=f"analytics_{int(time.time())}.csv",
            mime="text/csv",
            use_container_width=True,
        )
