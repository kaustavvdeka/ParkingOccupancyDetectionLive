"""
Traffic Occupancy Calculator for Traffic Monitoring System.

Calculates traffic occupancy percentage, congestion levels,
lane density, and generates heatmaps from detection data.
"""

import numpy as np
import cv2
from typing import List, Dict, Tuple, Optional
from collections import deque


class OccupancyCalculator:
    """
    Calculates traffic occupancy metrics from vehicle detections.

    Occupancy is defined as the ratio of road area covered by
    detected vehicles to the total road area (or ROI area).

    Metrics:
        - Occupancy percentage (0-100%)
        - Congestion level (low/medium/high)
        - Lane-wise density
        - Spatial density heatmap
    """

    # Congestion thresholds
    CONGESTION_THRESHOLDS = {
        "low": (0, 30),
        "medium": (30, 60),
        "high": (60, 100),
    }

    def __init__(
        self,
        frame_width: int = 1280,
        frame_height: int = 720,
        heatmap_decay: float = 0.95,
        history_size: int = 100,
    ):
        """
        Initialize the occupancy calculator.

        Args:
            frame_width: Width of the video frame.
            frame_height: Height of the video frame.
            heatmap_decay: Decay factor for the density heatmap.
            history_size: Number of frames to keep in history.
        """
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.heatmap_decay = heatmap_decay

        # Density heatmap accumulator
        self.heatmap = np.zeros(
            (frame_height // 4, frame_width // 4), dtype=np.float32
        )

        # History for trend analysis
        self.occupancy_history = deque(maxlen=history_size)
        self.vehicle_count_history = deque(maxlen=history_size)

        # Lane configuration
        self.lanes: List[Dict] = []

        # ROI polygon (default: full frame)
        self.roi_polygon: Optional[np.ndarray] = None
        self.roi_area: float = frame_width * frame_height

    def set_roi(self, polygon_points: List[Tuple[int, int]]):
        """
        Set the Region of Interest for occupancy calculation.

        Args:
            polygon_points: List of (x, y) vertices defining the ROI polygon.
        """
        self.roi_polygon = np.array(polygon_points, dtype=np.int32)
        # Calculate ROI area using shoelace formula
        mask = np.zeros(
            (self.frame_height, self.frame_width), dtype=np.uint8
        )
        cv2.fillPoly(mask, [self.roi_polygon], 255)
        self.roi_area = float(np.count_nonzero(mask))

    def set_lanes(self, lanes: List[Dict]):
        """
        Configure lane definitions for lane-density analysis.

        Args:
            lanes: List of lane dicts with 'name' and 'polygon' keys.
                   polygon is a list of (x,y) vertices.
        """
        self.lanes = lanes

    def calculate(self, detections: List[Dict], frame_size: Tuple[int, int] = None) -> Dict:
        """
        Calculate occupancy metrics from a list of detections.

        Args:
            detections: List of detection dicts with 'bbox' and 'area' keys.
            frame_size: Optional (width, height) to override stored dimensions.

        Returns:
            Dictionary with occupancy metrics.
        """
        if frame_size:
            self.frame_width, self.frame_height = frame_size

        # Calculate total vehicle area
        total_vehicle_area = 0.0
        for det in detections:
            if "area" in det:
                total_vehicle_area += det["area"]
            elif "bbox" in det:
                x1, y1, x2, y2 = det["bbox"]
                total_vehicle_area += (x2 - x1) * (y2 - y1)

        # Calculate occupancy percentage
        effective_area = self.roi_area if self.roi_area > 0 else (
            self.frame_width * self.frame_height
        )
        occupancy = min(100.0, (total_vehicle_area / effective_area) * 100)

        # Determine congestion level
        congestion = self._get_congestion_level(occupancy)

        # Update history
        self.occupancy_history.append(occupancy)
        self.vehicle_count_history.append(len(detections))

        # Update heatmap
        self._update_heatmap(detections)

        # Lane density
        lane_density = self._calculate_lane_density(detections)

        return {
            "occupancy_percentage": round(occupancy, 1),
            "congestion_level": congestion,
            "total_vehicle_area": round(total_vehicle_area, 0),
            "effective_road_area": round(effective_area, 0),
            "vehicle_count": len(detections),
            "avg_vehicle_size": round(
                total_vehicle_area / max(len(detections), 1), 0
            ),
            "lane_density": lane_density,
            "trend": self._get_trend(),
            "avg_occupancy_1min": self._get_rolling_avg(60),
            "avg_occupancy_5min": self._get_rolling_avg(300),
        }

    def _get_congestion_level(self, occupancy: float) -> str:
        """Determine congestion level from occupancy percentage."""
        for level, (low, high) in self.CONGESTION_THRESHOLDS.items():
            if low <= occupancy < high:
                return level
        return "high"

    def _update_heatmap(self, detections: List[Dict]):
        """Update the density heatmap with current detections."""
        # Apply decay
        self.heatmap *= self.heatmap_decay

        h_scale = self.heatmap.shape[0] / self.frame_height
        w_scale = self.heatmap.shape[1] / self.frame_width

        for det in detections:
            if "center" in det:
                cx, cy = det["center"]
            elif "bbox" in det:
                x1, y1, x2, y2 = det["bbox"]
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            else:
                continue

            hx = int(cx * w_scale)
            hy = int(cy * h_scale)
            hx = max(0, min(self.heatmap.shape[1] - 1, hx))
            hy = max(0, min(self.heatmap.shape[0] - 1, hy))

            # Add gaussian blob
            radius = 10
            y1_h = max(0, hy - radius)
            y2_h = min(self.heatmap.shape[0], hy + radius)
            x1_h = max(0, hx - radius)
            x2_h = min(self.heatmap.shape[1], hx + radius)

            for y in range(y1_h, y2_h):
                for x in range(x1_h, x2_h):
                    dist = np.sqrt((x - hx) ** 2 + (y - hy) ** 2)
                    if dist < radius:
                        self.heatmap[y, x] += max(0, 1.0 - dist / radius)

    def get_heatmap_overlay(self, frame: np.ndarray, alpha: float = 0.5) -> np.ndarray:
        """
        Generate a heatmap overlay on the given frame.

        Args:
            frame: Input frame (BGR).
            alpha: Overlay transparency (0-1).

        Returns:
            Frame with heatmap overlay.
        """
        # Normalize heatmap
        heatmap_norm = self.heatmap.copy()
        max_val = heatmap_norm.max()
        if max_val > 0:
            heatmap_norm = (heatmap_norm / max_val * 255).astype(np.uint8)
        else:
            heatmap_norm = np.zeros_like(heatmap_norm, dtype=np.uint8)

        # Resize to frame size
        heatmap_resized = cv2.resize(
            heatmap_norm,
            (frame.shape[1], frame.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )

        # Apply colormap
        heatmap_colored = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)

        # Blend with frame
        output = cv2.addWeighted(frame, 1 - alpha, heatmap_colored, alpha, 0)
        return output

    def _calculate_lane_density(self, detections: List[Dict]) -> List[Dict]:
        """Calculate vehicle density per configured lane."""
        if not self.lanes:
            return []

        lane_results = []
        for lane in self.lanes:
            polygon = np.array(lane["polygon"], dtype=np.int32)
            count = 0
            for det in detections:
                if "center" in det:
                    cx, cy = det["center"]
                elif "bbox" in det:
                    x1, y1, x2, y2 = det["bbox"]
                    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                else:
                    continue

                # Check if center is inside lane polygon
                result = cv2.pointPolygonTest(
                    polygon, (float(cx), float(cy)), False
                )
                if result >= 0:
                    count += 1

            lane_area = cv2.contourArea(polygon)
            density = (count / max(lane_area, 1)) * 1e6  # vehicles per million px²

            lane_results.append({
                "name": lane.get("name", "Lane"),
                "vehicle_count": count,
                "density": round(density, 2),
                "occupancy": round(
                    count * 5000 / max(lane_area, 1) * 100, 1
                ),  # Approximate
            })

        return lane_results

    def _get_trend(self) -> str:
        """Determine if traffic is increasing, decreasing, or stable."""
        if len(self.occupancy_history) < 10:
            return "stable"

        recent = list(self.occupancy_history)[-10:]
        older = list(self.occupancy_history)[-20:-10] if len(self.occupancy_history) >= 20 else recent

        avg_recent = sum(recent) / len(recent)
        avg_older = sum(older) / len(older)

        diff = avg_recent - avg_older
        if diff > 5:
            return "increasing"
        elif diff < -5:
            return "decreasing"
        return "stable"

    def _get_rolling_avg(self, n_samples: int) -> float:
        """Get rolling average occupancy over last N samples."""
        if not self.occupancy_history:
            return 0.0
        samples = list(self.occupancy_history)[-n_samples:]
        return round(sum(samples) / len(samples), 1)

    def reset_heatmap(self):
        """Reset the density heatmap."""
        self.heatmap = np.zeros(
            (self.frame_height // 4, self.frame_width // 4), dtype=np.float32
        )
