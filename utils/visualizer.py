"""
Frame Annotator / Visualization Renderer for Traffic Monitoring System.

Renders detection overlays, tracking info, counting lines,
heatmaps, and HUD elements onto video frames.
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from models.detector import VEHICLE_COLORS


class FrameAnnotator:
    """
    Renders rich visual overlays on video frames including:
    - Bounding boxes with vehicle type labels
    - Tracking IDs and trajectories
    - Occupancy / congestion HUD panel
    - Counting lines with counts
    - FPS display
    - Heatmap overlay
    """

    # HUD panel colors
    BG_COLOR = (30, 30, 30)
    TEXT_COLOR = (255, 255, 255)
    ACCENT_GREEN = (0, 220, 100)
    ACCENT_YELLOW = (0, 220, 255)
    ACCENT_RED = (0, 60, 255)

    CONGESTION_COLORS = {
        "low": (0, 220, 100),
        "medium": (0, 220, 255),
        "high": (0, 60, 255),
    }

    def __init__(self, show_trajectories: bool = True, show_hud: bool = True):
        self.show_trajectories = show_trajectories
        self.show_hud = show_hud
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = 0.5
        self.thickness = 1

    def annotate(
        self,
        frame: np.ndarray,
        tracks: List[Dict],
        occupancy_data: Dict,
        fps: float = 0.0,
        counting_lines: List[Dict] = None,
        show_heatmap: bool = False,
        heatmap_overlay: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Apply all visual overlays to a frame.
        """
        output = frame.copy()

        # Apply heatmap if requested
        if show_heatmap and heatmap_overlay is not None:
            output = heatmap_overlay.copy()

        # Draw counting lines
        if counting_lines:
            self._draw_counting_lines(output, counting_lines)

        # Draw tracked vehicles
        for track in tracks:
            self._draw_vehicle(output, track)

        # Draw HUD panel
        if self.show_hud:
            self._draw_hud(output, occupancy_data, fps, len(tracks))

        return output

    def _draw_vehicle(self, frame: np.ndarray, track: Dict):
        """Draw a single tracked vehicle with bbox, label, and trajectory."""
        bbox = track["bbox"]
        x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
        vehicle_type = track.get("vehicle_type", "unknown")
        track_id = track.get("id", -1)
        confidence = track.get("confidence", 0.0)
        color = VEHICLE_COLORS.get(vehicle_type, (180, 180, 180))

        # Bounding box with rounded corners effect
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Label background
        label = f"#{track_id} {vehicle_type} {confidence:.0%}"
        (tw, th), baseline = cv2.getTextSize(label, self.font, 0.45, 1)
        label_y = max(y1 - 8, th + 8)

        cv2.rectangle(
            frame,
            (x1, label_y - th - 6),
            (x1 + tw + 8, label_y + 4),
            color, -1,
        )
        cv2.putText(
            frame, label,
            (x1 + 4, label_y - 2),
            self.font, 0.45, (0, 0, 0), 1, cv2.LINE_AA,
        )

        # Trajectory trail
        if self.show_trajectories and "trajectory" in track:
            trajectory = track["trajectory"]
            if len(trajectory) > 1:
                pts = np.array(trajectory, dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(frame, [pts], False, color, 2, cv2.LINE_AA)
                # Trail dots with fade effect
                for i, pt in enumerate(trajectory):
                    alpha = i / len(trajectory)
                    radius = max(1, int(3 * alpha))
                    cv2.circle(
                        frame,
                        (int(pt[0]), int(pt[1])),
                        radius, color, -1, cv2.LINE_AA,
                    )

        # Direction arrow
        direction = track.get("direction")
        if direction:
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
            arrow_len = 20
            dx, dy = 0, 0
            if direction == "up":
                dy = -arrow_len
            elif direction == "down":
                dy = arrow_len
            elif direction == "left":
                dx = -arrow_len
            elif direction == "right":
                dx = arrow_len
            cv2.arrowedLine(
                frame, (cx, cy), (cx + dx, cy + dy),
                (255, 255, 255), 2, cv2.LINE_AA, tipLength=0.4,
            )

    def _draw_counting_lines(self, frame: np.ndarray, lines: List[Dict]):
        """Draw counting lines on the frame."""
        for line in lines:
            p1 = tuple(line["p1"])
            p2 = tuple(line["p2"])
            count = line.get("count", 0)

            # Draw dashed line effect
            cv2.line(frame, p1, p2, (0, 255, 255), 2, cv2.LINE_AA)

            # Count label
            mid_x = (p1[0] + p2[0]) // 2
            mid_y = (p1[1] + p2[1]) // 2
            label = f"{line.get('name', 'Line')}: {count}"
            (tw, th), _ = cv2.getTextSize(label, self.font, 0.6, 2)

            cv2.rectangle(
                frame,
                (mid_x - tw // 2 - 6, mid_y - th - 10),
                (mid_x + tw // 2 + 6, mid_y + 6),
                (0, 0, 0), -1,
            )
            cv2.putText(
                frame, label,
                (mid_x - tw // 2, mid_y),
                self.font, 0.6, (0, 255, 255), 2, cv2.LINE_AA,
            )

    def _draw_hud(
        self, frame: np.ndarray, occupancy: Dict, fps: float, vehicle_count: int
    ):
        """Draw the heads-up display panel on the frame."""
        h, w = frame.shape[:2]

        # HUD dimensions
        panel_w = 280
        panel_h = 180
        panel_x = w - panel_w - 15
        panel_y = 15

        # Semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (panel_x, panel_y),
            (panel_x + panel_w, panel_y + panel_h),
            self.BG_COLOR, -1,
        )
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)

        # Border
        cv2.rectangle(
            frame,
            (panel_x, panel_y),
            (panel_x + panel_w, panel_y + panel_h),
            (80, 80, 80), 1,
        )

        # Title bar
        cv2.rectangle(
            frame,
            (panel_x, panel_y),
            (panel_x + panel_w, panel_y + 28),
            (50, 50, 50), -1,
        )
        cv2.putText(
            frame, "TRAFFIC MONITOR",
            (panel_x + 8, panel_y + 20),
            self.font, 0.55, self.ACCENT_GREEN, 1, cv2.LINE_AA,
        )

        # FPS indicator
        fps_color = self.ACCENT_GREEN if fps > 20 else (
            self.ACCENT_YELLOW if fps > 10 else self.ACCENT_RED
        )
        cv2.putText(
            frame, f"FPS: {fps:.0f}",
            (panel_x + panel_w - 80, panel_y + 20),
            self.font, 0.45, fps_color, 1, cv2.LINE_AA,
        )

        # Metrics
        y_offset = panel_y + 50
        line_height = 24

        # Vehicles
        cv2.putText(
            frame, f"Vehicles:",
            (panel_x + 10, y_offset),
            self.font, 0.45, (180, 180, 180), 1, cv2.LINE_AA,
        )
        cv2.putText(
            frame, f"{vehicle_count}",
            (panel_x + 130, y_offset),
            self.font, 0.55, self.TEXT_COLOR, 1, cv2.LINE_AA,
        )

        # Occupancy
        y_offset += line_height
        occ = occupancy.get("occupancy_percentage", 0)
        cv2.putText(
            frame, f"Occupancy:",
            (panel_x + 10, y_offset),
            self.font, 0.45, (180, 180, 180), 1, cv2.LINE_AA,
        )
        occ_color = self.CONGESTION_COLORS.get(
            occupancy.get("congestion_level", "low"), self.ACCENT_GREEN
        )
        cv2.putText(
            frame, f"{occ:.1f}%",
            (panel_x + 130, y_offset),
            self.font, 0.55, occ_color, 1, cv2.LINE_AA,
        )

        # Occupancy bar
        y_offset += 6
        bar_x = panel_x + 10
        bar_w = panel_w - 20
        bar_h = 8
        cv2.rectangle(frame, (bar_x, y_offset), (bar_x + bar_w, y_offset + bar_h), (60, 60, 60), -1)
        fill_w = int(bar_w * min(occ / 100, 1.0))
        if fill_w > 0:
            cv2.rectangle(frame, (bar_x, y_offset), (bar_x + fill_w, y_offset + bar_h), occ_color, -1)

        # Congestion level
        y_offset += line_height
        congestion = occupancy.get("congestion_level", "low").upper()
        cv2.putText(
            frame, f"Congestion:",
            (panel_x + 10, y_offset),
            self.font, 0.45, (180, 180, 180), 1, cv2.LINE_AA,
        )
        cv2.putText(
            frame, congestion,
            (panel_x + 130, y_offset),
            self.font, 0.55, occ_color, 2, cv2.LINE_AA,
        )

        # Trend
        y_offset += line_height
        trend = occupancy.get("trend", "stable")
        trend_symbol = {"increasing": "up", "decreasing": "down", "stable": "-"}.get(trend, "-")
        trend_color = {
            "increasing": self.ACCENT_RED,
            "decreasing": self.ACCENT_GREEN,
            "stable": self.ACCENT_YELLOW,
        }.get(trend, self.ACCENT_YELLOW)
        cv2.putText(
            frame, f"Trend: {trend_symbol} {trend}",
            (panel_x + 10, y_offset),
            self.font, 0.45, trend_color, 1, cv2.LINE_AA,
        )

    def draw_vehicle_legend(self, frame: np.ndarray) -> np.ndarray:
        """Draw a vehicle type color legend on the frame."""
        h, w = frame.shape[:2]
        legend_x = 15
        legend_y = h - 120
        line_h = 20

        # Background
        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (legend_x - 5, legend_y - 10),
            (legend_x + 160, legend_y + 5 * line_h + 5),
            self.BG_COLOR, -1,
        )
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        for i, (vtype, color) in enumerate(VEHICLE_COLORS.items()):
            if vtype == "unknown":
                continue
            y = legend_y + i * line_h
            cv2.circle(frame, (legend_x + 8, y + 4), 5, color, -1)
            cv2.putText(
                frame,
                vtype.replace("_", " ").title(),
                (legend_x + 22, y + 8),
                self.font, 0.4, (200, 200, 200), 1, cv2.LINE_AA,
            )

        return frame
