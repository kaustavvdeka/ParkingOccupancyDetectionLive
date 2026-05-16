"""
🔴 Live Traffic Detection Page.
Real-time inference from webcam, RTSP stream, or uploaded video
with tracking overlays, occupancy metrics, and DB logging.
"""
import streamlit as st
import cv2
import os
import time
import numpy as np
from models.detector import VehicleDetector
from models.tracker import VehicleTracker
from utils.occupancy import OccupancyCalculator
from utils.visualizer import FrameAnnotator
from app.components import (
    render_metric_card,
    render_occupancy_gauge,
    render_vehicle_counts_table,
    render_congestion_badge,
)
from database.db_manager import DatabaseManager


def app():
    st.title("🔴 Live Traffic Detection")
    st.caption("Real-time vehicle detection, tracking & occupancy monitoring")

    # ── Layout: Video | Controls ─────────────────────────────────
    col_video, col_ctrl = st.columns([3, 1], gap="large")

    with col_ctrl:
        st.markdown("### ⚙️ Controls")

        source_type = st.radio(
            "Source",
            ["Webcam", "RTSP / IP Camera", "Video File"],
            horizontal=False,
        )

        source_path = "0"
        if source_type == "RTSP / IP Camera":
            source_path = st.text_input(
                "Stream URL",
                placeholder="rtsp://user:pass@192.168.1.10:554/stream",
            )
        elif source_type == "Video File":
            uploaded = st.file_uploader("Upload", type=["mp4", "avi", "mov", "mkv"])
            if uploaded:
                os.makedirs("./uploads", exist_ok=True)
                temp_path = os.path.join("./uploads", "live_source.mp4")
                with open(temp_path, "wb") as f:
                    f.write(uploaded.read())
                source_path = temp_path

        st.markdown("---")

        confidence = st.slider("Confidence", 0.1, 1.0, 0.40, 0.05)
        iou_thresh = st.slider("IOU Threshold", 0.1, 1.0, 0.50, 0.05)
        show_heatmap = st.checkbox("Heatmap Overlay", value=False)
        show_legend = st.checkbox("Vehicle Legend", value=True)

        st.markdown("---")
        start = st.button("▶ Start Detection", type="primary", use_container_width=True)
        stop = st.button("⏹ Stop", use_container_width=True)

        # Metric placeholders
        st.markdown("---")
        st.markdown("### 📊 Live Metrics")
        metric_ph = st.empty()
        counts_ph = st.empty()

    # ── Video display ────────────────────────────────────────────
    with col_video:
        frame_ph = st.empty()

    # ── Run Loop ─────────────────────────────────────────────────
    if start and not stop:
        _run_detection(
            source_path,
            confidence,
            iou_thresh,
            show_heatmap,
            show_legend,
            frame_ph,
            metric_ph,
            counts_ph,
        )


def _run_detection(
    source, confidence, iou, show_heatmap, show_legend,
    frame_ph, metric_ph, counts_ph,
):
    """Core detection loop."""
    detector = VehicleDetector(confidence=confidence, iou_threshold=iou)
    tracker = VehicleTracker()
    occ_calc = OccupancyCalculator()
    annotator = FrameAnnotator()
    db = DatabaseManager()

    # Open source
    try:
        src = int(source)
    except (ValueError, TypeError):
        src = source

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        st.error(f"❌ Cannot open source: `{source}`")
        return

    fps_timer = time.time()
    fps_count = 0
    fps = 0.0
    frame_idx = 0

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                # Try reconnect for streams
                if isinstance(src, str) and src.startswith("rtsp"):
                    time.sleep(2)
                    cap = cv2.VideoCapture(src)
                    continue
                break

            # Resize for consistent processing
            h, w = frame.shape[:2]
            scale = min(1280 / w, 720 / h)
            new_w, new_h = int(w * scale), int(h * scale)
            frame_resized = cv2.resize(frame, (new_w, new_h))

            # Detect
            det = detector.detect(frame_resized)

            # Track
            tracks = tracker.update(det["detections"])

            # Occupancy
            occ = occ_calc.calculate(det["detections"], (new_w, new_h))

            # Annotate
            heatmap_overlay = None
            if show_heatmap:
                heatmap_overlay = occ_calc.get_heatmap_overlay(frame_resized)

            annotated = annotator.annotate(
                frame_resized, tracks, occ, fps,
                show_heatmap=show_heatmap,
                heatmap_overlay=heatmap_overlay,
            )

            if show_legend:
                annotated = annotator.draw_vehicle_legend(annotated)

            # Show frame
            frame_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            frame_ph.image(frame_rgb, channels="RGB", use_container_width=True)

            # FPS
            fps_count += 1
            elapsed = time.time() - fps_timer
            if elapsed >= 1.0:
                fps = fps_count / elapsed
                fps_timer = time.time()
                fps_count = 0

            # Update live metrics (throttled)
            frame_idx += 1
            if frame_idx % 5 == 0:
                with metric_ph.container():
                    m1, m2, m3 = st.columns(3)
                    with m1:
                        render_metric_card("Vehicles", str(len(tracks)), icon="🚗")
                    with m2:
                        render_metric_card(
                            "Occupancy",
                            f"{occ['occupancy_percentage']:.1f}%",
                            icon="📐",
                        )
                    with m3:
                        render_metric_card("FPS", f"{fps:.0f}", icon="⚡")

                with counts_ph.container():
                    render_congestion_badge(occ["congestion_level"])
                    render_vehicle_counts_table(det["counts"])

            # DB logging every 30 frames
            if frame_idx % 30 == 0:
                db.log_detection({
                    "source_type": "live",
                    "source_path": str(source),
                    "frame_number": frame_idx,
                    "total_vehicles": len(tracks),
                    "cars": det["counts"].get("car", 0),
                    "bikes": det["counts"].get("bike", 0),
                    "trucks": det["counts"].get("truck", 0),
                    "buses": det["counts"].get("bus", 0),
                    "auto_rickshaws": det["counts"].get("auto_rickshaw", 0),
                    "occupancy_percentage": occ["occupancy_percentage"],
                    "congestion_level": occ["congestion_level"],
                    "fps": fps,
                })

    finally:
        cap.release()
