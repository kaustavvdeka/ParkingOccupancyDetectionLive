"""
YOLO Vehicle Detector for Traffic Occupancy Detection System.

Handles vehicle detection using YOLOv8/YOLOv11 with support for:
- Multiple vehicle classes (car, bike, truck, bus, auto-rickshaw)
- Configurable confidence and IOU thresholds
- GPU acceleration
- Batch inference
- Optimized inference pipeline
"""

import os
import time
import numpy as np
from typing import List, Dict, Tuple, Optional
from ultralytics import YOLO


# ── COCO class IDs mapped to our vehicle categories ────────────────
# COCO dataset class indices for vehicles
VEHICLE_CLASSES = {
    2: "car",        # car
    3: "bike",       # motorcycle
    5: "bus",        # bus
    7: "truck",      # truck
    1: "bike",       # bicycle (also mapped to bike)
}

# Additional custom class mapping for auto-rickshaw (trained model)
CUSTOM_CLASSES = {
    "auto-rickshaw": "auto_rickshaw",
    "auto_rickshaw": "auto_rickshaw",
    "autorickshaw": "auto_rickshaw",
    "three-wheeler": "auto_rickshaw",
}

# Colors for each vehicle type (BGR format for OpenCV)
VEHICLE_COLORS = {
    "car": (0, 220, 255),       # Amber
    "bike": (0, 255, 100),      # Green
    "truck": (255, 100, 0),     # Blue
    "bus": (200, 0, 255),       # Magenta
    "auto_rickshaw": (0, 180, 255),  # Orange
    "unknown": (180, 180, 180), # Gray
}


class VehicleDetector:
    """
    YOLOv8/v11-based vehicle detection engine.
    
    Features:
        - Pretrained COCO model with vehicle class filtering
        - Custom model support for auto-rickshaw detection
        - Confidence and IOU threshold controls
        - GPU/CPU auto-selection
        - Optimized single and batch inference
    """

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence: float = 0.4,
        iou_threshold: float = 0.5,
        use_gpu: bool = True,
        img_size: int = 640,
    ):
        """
        Initialize the vehicle detector.

        Args:
            model_path: Path to YOLO model weights (.pt file).
            confidence: Minimum confidence threshold for detections.
            iou_threshold: IOU threshold for NMS.
            use_gpu: Whether to use GPU acceleration if available.
            img_size: Input image size for inference.
        """
        self.confidence = confidence
        self.iou_threshold = iou_threshold
        self.img_size = img_size
        self.use_gpu = use_gpu

        # Determine device
        self.device = self._select_device()

        # Load YOLO model
        self.model = YOLO(model_path)
        self.model.to(self.device)

        # Vehicle class IDs to filter from COCO
        self.vehicle_class_ids = list(VEHICLE_CLASSES.keys())

        # Performance tracking
        self._inference_times = []

    def _select_device(self) -> str:
        """Select the best available device (GPU/MPS/CPU)."""
        if self.use_gpu:
            try:
                import torch
                if torch.cuda.is_available():
                    return "cuda"
                elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                    return "mps"
            except ImportError:
                pass
        return "cpu"

    def detect(
        self, frame: np.ndarray, roi_mask: Optional[np.ndarray] = None
    ) -> Dict:
        """
        Run vehicle detection on a single frame.

        Args:
            frame: Input image/frame as numpy array (BGR).
            roi_mask: Optional binary mask for Region of Interest.

        Returns:
            Dictionary containing:
                - detections: List of detection dicts
                - counts: Vehicle type counts
                - total_vehicles: Total number detected
                - inference_time: Time taken in ms
                - frame_area: Total frame area in pixels
        """
        start = time.time()

        # Apply ROI mask if provided
        input_frame = frame.copy()
        if roi_mask is not None:
            input_frame = frame & roi_mask

        # Run YOLO inference
        results = self.model.predict(
            source=input_frame,
            conf=self.confidence,
            iou=self.iou_threshold,
            classes=self.vehicle_class_ids,
            imgsz=self.img_size,
            verbose=False,
            device=self.device,
        )

        inference_time = (time.time() - start) * 1000  # ms
        self._inference_times.append(inference_time)

        # Parse detections
        detections = []
        counts = {
            "car": 0, "bike": 0, "truck": 0,
            "bus": 0, "auto_rickshaw": 0,
        }

        if results and len(results) > 0:
            result = results[0]
            if result.boxes is not None and len(result.boxes) > 0:
                boxes = result.boxes.xyxy.cpu().numpy()
                confs = result.boxes.conf.cpu().numpy()
                classes = result.boxes.cls.cpu().numpy().astype(int)

                for i in range(len(boxes)):
                    x1, y1, x2, y2 = boxes[i]
                    conf = float(confs[i])
                    cls_id = int(classes[i])
                    vehicle_type = VEHICLE_CLASSES.get(cls_id, "unknown")

                    if vehicle_type == "unknown":
                        continue

                    detection = {
                        "id": i,
                        "bbox": [float(x1), float(y1), float(x2), float(y2)],
                        "confidence": round(conf, 3),
                        "class_id": cls_id,
                        "vehicle_type": vehicle_type,
                        "center": [
                            float((x1 + x2) / 2),
                            float((y1 + y2) / 2),
                        ],
                        "area": float((x2 - x1) * (y2 - y1)),
                    }
                    detections.append(detection)
                    counts[vehicle_type] = counts.get(vehicle_type, 0) + 1

        h, w = frame.shape[:2]
        return {
            "detections": detections,
            "counts": counts,
            "total_vehicles": len(detections),
            "inference_time": round(inference_time, 1),
            "frame_area": w * h,
            "frame_size": (w, h),
        }

    def detect_batch(
        self, frames: List[np.ndarray]
    ) -> List[Dict]:
        """
        Run detection on a batch of frames for improved throughput.

        Args:
            frames: List of input frames.

        Returns:
            List of detection result dictionaries.
        """
        results_list = []
        start = time.time()

        results = self.model.predict(
            source=frames,
            conf=self.confidence,
            iou=self.iou_threshold,
            classes=self.vehicle_class_ids,
            imgsz=self.img_size,
            verbose=False,
            device=self.device,
        )

        batch_time = (time.time() - start) * 1000

        for idx, result in enumerate(results):
            detections = []
            counts = {
                "car": 0, "bike": 0, "truck": 0,
                "bus": 0, "auto_rickshaw": 0,
            }

            if result.boxes is not None and len(result.boxes) > 0:
                boxes = result.boxes.xyxy.cpu().numpy()
                confs = result.boxes.conf.cpu().numpy()
                classes = result.boxes.cls.cpu().numpy().astype(int)

                for i in range(len(boxes)):
                    x1, y1, x2, y2 = boxes[i]
                    conf = float(confs[i])
                    cls_id = int(classes[i])
                    vehicle_type = VEHICLE_CLASSES.get(cls_id, "unknown")
                    if vehicle_type == "unknown":
                        continue

                    detection = {
                        "id": i,
                        "bbox": [float(x1), float(y1), float(x2), float(y2)],
                        "confidence": round(conf, 3),
                        "class_id": cls_id,
                        "vehicle_type": vehicle_type,
                        "center": [float((x1 + x2) / 2), float((y1 + y2) / 2)],
                        "area": float((x2 - x1) * (y2 - y1)),
                    }
                    detections.append(detection)
                    counts[vehicle_type] += 1

            h, w = frames[idx].shape[:2]
            results_list.append({
                "detections": detections,
                "counts": counts,
                "total_vehicles": len(detections),
                "inference_time": round(batch_time / len(frames), 1),
                "frame_area": w * h,
                "frame_size": (w, h),
            })

        return results_list

    def get_avg_inference_time(self) -> float:
        """Get average inference time in milliseconds."""
        if not self._inference_times:
            return 0.0
        # Keep only last 100 measurements
        self._inference_times = self._inference_times[-100:]
        return round(sum(self._inference_times) / len(self._inference_times), 1)

    def update_confidence(self, confidence: float):
        """Update the confidence threshold."""
        self.confidence = max(0.1, min(1.0, confidence))

    def update_iou(self, iou: float):
        """Update the IOU threshold."""
        self.iou_threshold = max(0.1, min(1.0, iou))

    @staticmethod
    def get_vehicle_color(vehicle_type: str) -> Tuple[int, int, int]:
        """Get the display color for a vehicle type."""
        return VEHICLE_COLORS.get(vehicle_type, VEHICLE_COLORS["unknown"])
