"""
🖼️ Image Traffic Analysis Page.
Upload a single traffic image, run YOLOv8 detection, display
annotated output with bounding boxes and occupancy stats.
"""
import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io
import time
from models.detector import VehicleDetector
from models.tracker import VehicleTracker
from utils.occupancy import OccupancyCalculator
from utils.visualizer import FrameAnnotator
from app.components import (
    render_metric_card,
    render_vehicle_distribution,
    render_congestion_badge,
)
from database.db_manager import DatabaseManager


def app():
    st.title("🖼️ Image Traffic Analysis")
    st.caption("Detect and analyse vehicles in a single traffic photograph")

    uploaded = st.file_uploader(
        "Upload a traffic image",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
    )

    if uploaded is None:
        st.markdown("""
            <div style="
                border: 2px dashed rgba(255,255,255,0.1);
                border-radius: 16px; padding: 60px 20px;
                text-align: center; color: #475569;
            ">
                <div style="font-size:48px;margin-bottom:16px;">🖼️</div>
                <p style="font-size:16px;margin:0;">Upload a traffic image to analyse</p>
                <p style="font-size:13px;margin-top:8px;">Supports JPG, PNG, BMP, WebP</p>
            </div>
        """, unsafe_allow_html=True)
        return

    # Show uploaded image
    image = Image.open(uploaded).convert("RGB")
    img_array = np.array(image)
    img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

    col_orig, col_result = st.columns(2, gap="large")
    with col_orig:
        st.subheader("Original Image")
        st.image(image, use_container_width=True)

    # Settings sidebar inside page
    st.markdown("---")
    s1, s2, s3 = st.columns(3)
    with s1:
        confidence = st.slider("Confidence", 0.10, 1.0, 0.40, 0.05, key="img_conf")
    with s2:
        iou = st.slider("IOU Threshold", 0.10, 1.0, 0.50, 0.05, key="img_iou")
    with s3:
        show_heatmap = st.checkbox("Show Heatmap", value=False, key="img_heat")

    if not st.button("🔍 Analyse Image", type="primary"):
        return

    with st.spinner("Running detection…"):
        t_start = time.time()

        detector = VehicleDetector(confidence=confidence, iou_threshold=iou)
        occ_calc = OccupancyCalculator(
            frame_width=img_bgr.shape[1],
            frame_height=img_bgr.shape[0],
        )
        annotator = FrameAnnotator(show_trajectories=False)

        h, w = img_bgr.shape[:2]

        # Detect
        det = detector.detect(img_bgr)

        # Single-frame tracker (just pass detections directly for image)
        tracker = VehicleTracker(min_hits=1)
        tracks = tracker.update(det["detections"])

        # Occupancy
        occ = occ_calc.calculate(det["detections"], (w, h))

        # Annotate
        heatmap_overlay = None
        if show_heatmap:
            heatmap_overlay = occ_calc.get_heatmap_overlay(img_bgr)

        annotated_bgr = annotator.annotate(
            img_bgr, tracks, occ,
            show_heatmap=show_heatmap,
            heatmap_overlay=heatmap_overlay,
        )

        proc_time = time.time() - t_start

    # Display result
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    with col_result:
        st.subheader("Annotated Result")
        st.image(annotated_rgb, use_container_width=True)

    st.markdown("---")

    # ── Metrics Row ──────────────────────────────────────────────
    m1, m2, m3, m4, m5 = st.columns(5)
    total = det["total_vehicles"]
    occ_val = occ["occupancy_percentage"]
    occ_color = "#00E676" if occ_val < 30 else ("#FF9100" if occ_val < 60 else "#FF5252")

    with m1:
        render_metric_card("Vehicles", str(total), icon="🚗")
    with m2:
        render_metric_card("Occupancy", f"{occ_val:.1f}%", icon="📐", color=occ_color)
    with m3:
        render_metric_card("Inference", f"{det['inference_time']:.0f}ms", icon="⚡")
    with m4:
        render_metric_card("Cars", str(det["counts"].get("car", 0)), icon="🚗")
    with m5:
        render_metric_card("Trucks", str(det["counts"].get("truck", 0)), icon="🚛")

    # Congestion level
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("**Congestion Level:**", unsafe_allow_html=True)
    render_congestion_badge(occ["congestion_level"])

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Two-column lower section ─────────────────────────────────
    left, right = st.columns([1, 1], gap="large")

    with left:
        st.subheader("Vehicle Distribution")
        render_vehicle_distribution(det["counts"])

    with right:
        st.subheader("Detection Details")
        if det["detections"]:
            rows = []
            for d in det["detections"]:
                rows.append({
                    "Type": d["vehicle_type"].replace("_", " ").title(),
                    "Confidence": f"{d['confidence']:.1%}",
                    "Area (px²)": f"{d['area']:,.0f}",
                })
            import pandas as pd
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.info("No vehicles detected. Try lowering the confidence threshold.")

    # ── Download annotated image ─────────────────────────────────
    st.markdown("---")
    pil_result = Image.fromarray(annotated_rgb)
    buf = io.BytesIO()
    pil_result.save(buf, format="PNG")
    buf.seek(0)

    st.download_button(
        label="📥 Download Annotated Image",
        data=buf,
        file_name=f"annotated_{uploaded.name}",
        mime="image/png",
        use_container_width=True,
    )

    # Log to DB
    db = DatabaseManager()
    db.log_detection({
        "source_type": "image",
        "source_path": uploaded.name,
        "frame_number": 1,
        "total_vehicles": total,
        "cars": det["counts"].get("car", 0),
        "bikes": det["counts"].get("bike", 0),
        "trucks": det["counts"].get("truck", 0),
        "buses": det["counts"].get("bus", 0),
        "auto_rickshaws": det["counts"].get("auto_rickshaw", 0),
        "occupancy_percentage": occ_val,
        "congestion_level": occ["congestion_level"],
        "fps": 0,
        "confidence_avg": (
            sum(d["confidence"] for d in det["detections"]) / max(len(det["detections"]), 1)
        ),
        "detections": det["detections"],
    })
