"""
Vehicle Tracker for Traffic Occupancy Detection System.

Implements a simplified ByteTrack-inspired tracker using:
- Kalman Filter for motion prediction
- Hungarian Algorithm (via scipy/lap) for assignment
- Unique ID assignment and lifecycle management
- Direction tracking and counting line crossings
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from scipy.optimize import linear_sum_assignment
from collections import defaultdict, deque


def iou_batch(bb_test: np.ndarray, bb_gt: np.ndarray) -> np.ndarray:
    """
    Compute IOU between two sets of bounding boxes.
    
    Args:
        bb_test: (N, 4) array of [x1, y1, x2, y2]
        bb_gt: (M, 4) array of [x1, y1, x2, y2]
    
    Returns:
        (N, M) IOU matrix
    """
    bb_gt = np.expand_dims(bb_gt, 0)
    bb_test = np.expand_dims(bb_test, 1)

    xx1 = np.maximum(bb_test[..., 0], bb_gt[..., 0])
    yy1 = np.maximum(bb_test[..., 1], bb_gt[..., 1])
    xx2 = np.minimum(bb_test[..., 2], bb_gt[..., 2])
    yy2 = np.minimum(bb_test[..., 3], bb_gt[..., 3])

    w = np.maximum(0.0, xx2 - xx1)
    h = np.maximum(0.0, yy2 - yy1)
    intersection = w * h

    area_test = (bb_test[..., 2] - bb_test[..., 0]) * (bb_test[..., 3] - bb_test[..., 1])
    area_gt = (bb_gt[..., 2] - bb_gt[..., 0]) * (bb_gt[..., 3] - bb_gt[..., 1])

    union = area_test + area_gt - intersection
    iou = intersection / np.maximum(union, 1e-6)
    return iou


class KalmanBoxTracker:
    """
    Kalman Filter-based single object tracker for bounding boxes.
    
    Uses a constant velocity model to predict the next position
    of a tracked bounding box.
    """
    
    _id_counter = 0

    def __init__(self, bbox: np.ndarray, vehicle_type: str = "unknown"):
        """
        Initialize a tracker with the first bounding box.
        
        Args:
            bbox: [x1, y1, x2, y2] initial bounding box
            vehicle_type: Type of vehicle being tracked
        """
        KalmanBoxTracker._id_counter += 1
        self.id = KalmanBoxTracker._id_counter
        self.vehicle_type = vehicle_type
        self.hits = 1
        self.age = 0
        self.time_since_update = 0
        self.hit_streak = 1

        # State: [cx, cy, s, r, vx, vy, vs]
        # cx, cy = center, s = area, r = aspect ratio
        # vx, vy, vs = velocities
        self.state = self._bbox_to_state(bbox)
        self.velocity = np.zeros(3)

        # Track history for trajectory visualization
        self.history = deque(maxlen=50)
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        self.history.append((cx, cy))

        # Counting
        self.counted = False
        self.direction = None  # 'up', 'down', 'left', 'right'

        # Confidence tracking
        self.confidence = 0.0

    def _bbox_to_state(self, bbox: np.ndarray) -> np.ndarray:
        """Convert [x1,y1,x2,y2] to [cx, cy, area, aspect_ratio]."""
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        cx = bbox[0] + w / 2
        cy = bbox[1] + h / 2
        s = w * h
        r = w / max(h, 1e-6)
        return np.array([cx, cy, s, r])

    def _state_to_bbox(self) -> np.ndarray:
        """Convert state [cx, cy, area, aspect_ratio] to [x1,y1,x2,y2]."""
        cx, cy, s, r = self.state
        s = max(s, 1)
        w = np.sqrt(s * r)
        h = s / max(w, 1e-6)
        return np.array([
            cx - w / 2, cy - h / 2,
            cx + w / 2, cy + h / 2,
        ])

    def predict(self) -> np.ndarray:
        """Predict the next state using constant velocity model."""
        self.state[:3] += self.velocity
        self.age += 1
        self.time_since_update += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        return self._state_to_bbox()

    def update(self, bbox: np.ndarray, confidence: float = 0.0):
        """Update the tracker state with a new measurement."""
        new_state = self._bbox_to_state(bbox)
        # Simple velocity update with smoothing
        self.velocity = 0.7 * self.velocity + 0.3 * (new_state[:3] - self.state[:3])
        self.state = new_state
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1
        self.confidence = confidence

        # Update trajectory
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        self.history.append((cx, cy))

        # Determine direction
        if len(self.history) >= 5:
            dx = self.history[-1][0] - self.history[-5][0]
            dy = self.history[-1][1] - self.history[-5][1]
            if abs(dx) > abs(dy):
                self.direction = "right" if dx > 0 else "left"
            else:
                self.direction = "down" if dy > 0 else "up"

    def get_bbox(self) -> np.ndarray:
        """Get the current bounding box."""
        return self._state_to_bbox()

    def get_center(self) -> Tuple[float, float]:
        """Get the current center position."""
        return float(self.state[0]), float(self.state[1])


class VehicleTracker:
    """
    Multi-object tracker using IOU-based assignment.
    
    Features:
        - Kalman filter prediction
        - Hungarian algorithm for assignment
        - Unique ID management
        - Vehicle counting across lines
        - Direction tracking
        - Trajectory history
    """

    def __init__(
        self,
        max_age: int = 30,
        min_hits: int = 3,
        iou_threshold: float = 0.3,
    ):
        """
        Initialize the tracker.

        Args:
            max_age: Maximum frames to keep a track without updates.
            min_hits: Minimum hits before a track is considered confirmed.
            iou_threshold: Minimum IOU for matching detections to tracks.
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold

        self.trackers: List[KalmanBoxTracker] = []
        self.frame_count = 0

        # Counting line management
        self.counting_lines: List[Dict] = []
        self.total_counted = 0
        self.counted_vehicles: Dict[str, int] = defaultdict(int)

        # Statistics
        self.active_track_count = 0
        self.total_tracks_created = 0

    def reset(self):
        """Reset the tracker state."""
        KalmanBoxTracker._id_counter = 0
        self.trackers = []
        self.frame_count = 0
        self.total_counted = 0
        self.counted_vehicles = defaultdict(int)
        self.active_track_count = 0
        self.total_tracks_created = 0

    def add_counting_line(
        self,
        point1: Tuple[int, int],
        point2: Tuple[int, int],
        name: str = "Line",
        direction: str = "both",
    ):
        """
        Add a counting line that vehicles cross to be counted.

        Args:
            point1: Start point (x, y)
            point2: End point (x, y)
            name: Name identifier for the line
            direction: 'up', 'down', 'left', 'right', or 'both'
        """
        self.counting_lines.append({
            "p1": point1,
            "p2": point2,
            "name": name,
            "direction": direction,
            "count": 0,
        })

    def _check_line_crossing(self, tracker: KalmanBoxTracker):
        """Check if a tracker has crossed any counting line."""
        if tracker.counted or len(tracker.history) < 2:
            return

        # Get last two positions
        prev = tracker.history[-2]
        curr = tracker.history[-1]

        for line in self.counting_lines:
            p1 = line["p1"]
            p2 = line["p2"]

            # Simple line crossing check using cross product
            d1 = (curr[0] - p1[0]) * (p2[1] - p1[1]) - (curr[1] - p1[1]) * (p2[0] - p1[0])
            d2 = (prev[0] - p1[0]) * (p2[1] - p1[1]) - (prev[1] - p1[1]) * (p2[0] - p1[0])

            if d1 * d2 < 0:
                # Check direction filter
                if line["direction"] == "both" or line["direction"] == tracker.direction:
                    tracker.counted = True
                    line["count"] += 1
                    self.total_counted += 1
                    self.counted_vehicles[tracker.vehicle_type] += 1
                    break

    def update(self, detections: List[Dict]) -> List[Dict]:
        """
        Update tracker with new detections.

        Args:
            detections: List of detection dicts with 'bbox', 'vehicle_type', 'confidence'.

        Returns:
            List of active track dicts with 'id', 'bbox', 'vehicle_type', 'direction', etc.
        """
        self.frame_count += 1

        # Predict new locations for existing trackers
        predicted_bboxes = []
        for t in self.trackers:
            pred = t.predict()
            predicted_bboxes.append(pred)

        # Build detection arrays
        det_bboxes = []
        det_types = []
        det_confs = []
        for d in detections:
            det_bboxes.append(d["bbox"])
            det_types.append(d["vehicle_type"])
            det_confs.append(d.get("confidence", 0.5))

        # Match detections to existing tracks
        matched, unmatched_dets, unmatched_trks = self._associate(
            np.array(det_bboxes) if det_bboxes else np.empty((0, 4)),
            np.array(predicted_bboxes) if predicted_bboxes else np.empty((0, 4)),
        )

        # Update matched tracks
        for det_idx, trk_idx in matched:
            self.trackers[trk_idx].update(
                np.array(det_bboxes[det_idx]),
                det_confs[det_idx],
            )
            self.trackers[trk_idx].vehicle_type = det_types[det_idx]

        # Create new tracks for unmatched detections
        for det_idx in unmatched_dets:
            trk = KalmanBoxTracker(
                np.array(det_bboxes[det_idx]),
                det_types[det_idx],
            )
            trk.confidence = det_confs[det_idx]
            self.trackers.append(trk)
            self.total_tracks_created += 1

        # Remove dead tracks
        self.trackers = [
            t for t in self.trackers
            if t.time_since_update <= self.max_age
        ]

        # Check counting lines
        for t in self.trackers:
            self._check_line_crossing(t)

        # Build output: only confirmed tracks
        active_tracks = []
        for t in self.trackers:
            if t.time_since_update == 0 and t.hit_streak >= self.min_hits:
                bbox = t.get_bbox()
                cx, cy = t.get_center()
                active_tracks.append({
                    "id": t.id,
                    "bbox": bbox.tolist(),
                    "vehicle_type": t.vehicle_type,
                    "confidence": t.confidence,
                    "center": (cx, cy),
                    "direction": t.direction,
                    "age": t.age,
                    "hits": t.hits,
                    "trajectory": list(t.history),
                    "counted": t.counted,
                })

        self.active_track_count = len(active_tracks)
        return active_tracks

    def _associate(
        self,
        detections: np.ndarray,
        trackers: np.ndarray,
    ) -> Tuple[List, List, List]:
        """
        Associate detections with existing trackers using IOU and Hungarian algorithm.

        Returns:
            matched: List of (det_idx, trk_idx) pairs
            unmatched_dets: List of unmatched detection indices
            unmatched_trks: List of unmatched tracker indices
        """
        if len(trackers) == 0:
            return [], list(range(len(detections))), []
        if len(detections) == 0:
            return [], [], list(range(len(trackers)))

        # Compute IOU matrix
        iou_matrix = iou_batch(detections, trackers)

        # Hungarian assignment (minimize cost = 1 - IOU)
        if min(iou_matrix.shape) > 0:
            cost_matrix = 1.0 - iou_matrix
            row_indices, col_indices = linear_sum_assignment(cost_matrix)
        else:
            row_indices, col_indices = np.array([]), np.array([])

        matched = []
        unmatched_dets = list(range(len(detections)))
        unmatched_trks = list(range(len(trackers)))

        for r, c in zip(row_indices, col_indices):
            if iou_matrix[r, c] >= self.iou_threshold:
                matched.append((r, c))
                if r in unmatched_dets:
                    unmatched_dets.remove(r)
                if c in unmatched_trks:
                    unmatched_trks.remove(c)

        return matched, unmatched_dets, unmatched_trks

    def get_counting_stats(self) -> Dict:
        """Get vehicle counting statistics."""
        line_stats = [
            {"name": l["name"], "count": l["count"]} for l in self.counting_lines
        ]
        return {
            "total_counted": self.total_counted,
            "by_type": dict(self.counted_vehicles),
            "by_line": line_stats,
            "active_tracks": self.active_track_count,
            "total_tracks_created": self.total_tracks_created,
        }
