"""
Database Manager for Traffic Occupancy Detection System.
Provides high-level CRUD operations and query utilities for
all database models used throughout the application.
"""

import json
from datetime import datetime, timedelta
from typing import List, Dict, Optional
from sqlalchemy import func, desc
from sqlalchemy.orm import Session

from database.models import (
    DetectionLog, AnalyticsHistory, CameraConfig,
    ProcessedMedia, AlertLog, get_engine, get_session, init_db
)


class DatabaseManager:
    """
    Centralized database manager that handles all CRUD operations
    and analytics queries for the traffic monitoring system.
    """

    def __init__(self, database_url: str = None):
        self.engine = get_engine(database_url)
        init_db(self.engine)
        self._session = None

    @property
    def session(self) -> Session:
        """Lazy session creation; creates new session if none exists."""
        if self._session is None or not self._session.is_active:
            self._session = get_session(self.engine)
        return self._session

    def close(self):
        """Close the current session."""
        if self._session:
            self._session.close()
            self._session = None

    # ── Detection Logs ───────────────────────────────────────────

    def log_detection(self, data: Dict) -> DetectionLog:
        """Insert a new detection log entry."""
        log = DetectionLog(
            source_type=data.get("source_type", "unknown"),
            source_path=data.get("source_path", ""),
            frame_number=data.get("frame_number", 0),
            total_vehicles=data.get("total_vehicles", 0),
            cars=data.get("cars", 0),
            bikes=data.get("bikes", 0),
            trucks=data.get("trucks", 0),
            buses=data.get("buses", 0),
            auto_rickshaws=data.get("auto_rickshaws", 0),
            occupancy_percentage=data.get("occupancy_percentage", 0.0),
            congestion_level=data.get("congestion_level", "low"),
            fps=data.get("fps", 0.0),
            confidence_avg=data.get("confidence_avg", 0.0),
            detections_json=json.dumps(data.get("detections", [])),
        )
        self.session.add(log)
        self.session.commit()
        return log

    def get_recent_detections(self, limit: int = 100) -> List[DetectionLog]:
        """Retrieve the most recent detection logs."""
        return (
            self.session.query(DetectionLog)
            .order_by(desc(DetectionLog.timestamp))
            .limit(limit)
            .all()
        )

    def get_detections_in_range(
        self, start: datetime, end: datetime
    ) -> List[DetectionLog]:
        """Retrieve detection logs within a date-time range."""
        return (
            self.session.query(DetectionLog)
            .filter(DetectionLog.timestamp.between(start, end))
            .order_by(DetectionLog.timestamp)
            .all()
        )

    def get_hourly_stats(self, date: datetime = None) -> List[Dict]:
        """Get hourly aggregated vehicle counts for a given date."""
        if date is None:
            date = datetime.utcnow().date()

        start = datetime.combine(date, datetime.min.time())
        end = start + timedelta(days=1)

        results = (
            self.session.query(
                func.strftime('%H', DetectionLog.timestamp).label('hour'),
                func.avg(DetectionLog.total_vehicles).label('avg_vehicles'),
                func.max(DetectionLog.total_vehicles).label('max_vehicles'),
                func.avg(DetectionLog.occupancy_percentage).label('avg_occupancy'),
                func.count(DetectionLog.id).label('sample_count'),
            )
            .filter(DetectionLog.timestamp.between(start, end))
            .group_by(func.strftime('%H', DetectionLog.timestamp))
            .all()
        )

        return [
            {
                "hour": r.hour,
                "avg_vehicles": round(r.avg_vehicles, 1),
                "max_vehicles": r.max_vehicles,
                "avg_occupancy": round(r.avg_occupancy, 1),
                "sample_count": r.sample_count,
            }
            for r in results
        ]

    def get_daily_summary(self, days: int = 7) -> List[Dict]:
        """Get daily summary for the last N days."""
        start = datetime.utcnow() - timedelta(days=days)

        results = (
            self.session.query(
                func.date(DetectionLog.timestamp).label('date'),
                func.avg(DetectionLog.total_vehicles).label('avg_vehicles'),
                func.max(DetectionLog.total_vehicles).label('max_vehicles'),
                func.avg(DetectionLog.occupancy_percentage).label('avg_occupancy'),
                func.sum(DetectionLog.cars).label('total_cars'),
                func.sum(DetectionLog.bikes).label('total_bikes'),
                func.sum(DetectionLog.trucks).label('total_trucks'),
                func.sum(DetectionLog.buses).label('total_buses'),
                func.count(DetectionLog.id).label('total_samples'),
            )
            .filter(DetectionLog.timestamp >= start)
            .group_by(func.date(DetectionLog.timestamp))
            .order_by(func.date(DetectionLog.timestamp))
            .all()
        )

        return [
            {
                "date": str(r.date),
                "avg_vehicles": round(r.avg_vehicles, 1),
                "max_vehicles": r.max_vehicles,
                "avg_occupancy": round(r.avg_occupancy, 1),
                "total_cars": r.total_cars or 0,
                "total_bikes": r.total_bikes or 0,
                "total_trucks": r.total_trucks or 0,
                "total_buses": r.total_buses or 0,
                "total_samples": r.total_samples,
            }
            for r in results
        ]

    def get_vehicle_distribution(self, hours: int = 24) -> Dict:
        """Get vehicle type distribution for the last N hours."""
        since = datetime.utcnow() - timedelta(hours=hours)
        result = (
            self.session.query(
                func.sum(DetectionLog.cars).label('cars'),
                func.sum(DetectionLog.bikes).label('bikes'),
                func.sum(DetectionLog.trucks).label('trucks'),
                func.sum(DetectionLog.buses).label('buses'),
                func.sum(DetectionLog.auto_rickshaws).label('auto_rickshaws'),
            )
            .filter(DetectionLog.timestamp >= since)
            .first()
        )
        if result:
            return {
                "cars": result.cars or 0,
                "bikes": result.bikes or 0,
                "trucks": result.trucks or 0,
                "buses": result.buses or 0,
                "auto_rickshaws": result.auto_rickshaws or 0,
            }
        return {"cars": 0, "bikes": 0, "trucks": 0, "buses": 0, "auto_rickshaws": 0}

    def get_congestion_distribution(self, hours: int = 24) -> Dict:
        """Get congestion level distribution for the last N hours."""
        since = datetime.utcnow() - timedelta(hours=hours)
        results = (
            self.session.query(
                DetectionLog.congestion_level,
                func.count(DetectionLog.id).label('count'),
            )
            .filter(DetectionLog.timestamp >= since)
            .group_by(DetectionLog.congestion_level)
            .all()
        )
        return {r.congestion_level: r.count for r in results}

    # ── Analytics History ────────────────────────────────────────

    def save_analytics(self, data: Dict) -> AnalyticsHistory:
        """Save an aggregated analytics record."""
        record = AnalyticsHistory(
            period_type=data.get("period_type", "minute"),
            avg_vehicles=data.get("avg_vehicles", 0),
            max_vehicles=data.get("max_vehicles", 0),
            min_vehicles=data.get("min_vehicles", 0),
            avg_occupancy=data.get("avg_occupancy", 0),
            max_occupancy=data.get("max_occupancy", 0),
            dominant_congestion=data.get("dominant_congestion", "low"),
            vehicle_distribution=json.dumps(data.get("vehicle_distribution", {})),
            total_unique_vehicles=data.get("total_unique_vehicles", 0),
            peak_hour=data.get("peak_hour", ""),
            source_id=data.get("source_id", ""),
        )
        self.session.add(record)
        self.session.commit()
        return record

    def get_analytics_history(
        self, period_type: str = "hour", limit: int = 48
    ) -> List[AnalyticsHistory]:
        """Retrieve analytics history records."""
        return (
            self.session.query(AnalyticsHistory)
            .filter(AnalyticsHistory.period_type == period_type)
            .order_by(desc(AnalyticsHistory.timestamp))
            .limit(limit)
            .all()
        )

    # ── Camera Management ────────────────────────────────────────

    def add_camera(self, data: Dict) -> CameraConfig:
        """Add a new camera configuration."""
        camera = CameraConfig(
            name=data.get("name", "Unnamed Camera"),
            source_type=data.get("source_type", "webcam"),
            source_url=data.get("source_url", "0"),
            location=data.get("location", "Unknown"),
            resolution_w=data.get("resolution_w", 1280),
            resolution_h=data.get("resolution_h", 720),
            fps_target=data.get("fps_target", 30),
            roi_config=json.dumps(data.get("roi_config", {})),
            lane_config=json.dumps(data.get("lane_config", {})),
            counting_lines=json.dumps(data.get("counting_lines", [])),
        )
        self.session.add(camera)
        self.session.commit()
        return camera

    def get_cameras(self, active_only: bool = True) -> List[CameraConfig]:
        """Retrieve camera configurations."""
        query = self.session.query(CameraConfig)
        if active_only:
            query = query.filter(CameraConfig.is_active == True)
        return query.all()

    def update_camera(self, camera_id: int, data: Dict) -> Optional[CameraConfig]:
        """Update an existing camera configuration."""
        camera = self.session.query(CameraConfig).get(camera_id)
        if camera is None:
            return None
        for key, value in data.items():
            if hasattr(camera, key):
                if key in ("roi_config", "lane_config", "counting_lines"):
                    value = json.dumps(value)
                setattr(camera, key, value)
        camera.updated_at = datetime.utcnow()
        self.session.commit()
        return camera

    def delete_camera(self, camera_id: int) -> bool:
        """Delete a camera configuration."""
        camera = self.session.query(CameraConfig).get(camera_id)
        if camera:
            self.session.delete(camera)
            self.session.commit()
            return True
        return False

    # ── Processed Media ──────────────────────────────────────────

    def log_processed_media(self, data: Dict) -> ProcessedMedia:
        """Log a processed media entry."""
        media = ProcessedMedia(
            original_filename=data.get("original_filename", ""),
            original_path=data.get("original_path", ""),
            processed_path=data.get("processed_path", ""),
            media_type=data.get("media_type", "image"),
            total_frames=data.get("total_frames", 0),
            processed_frames=data.get("processed_frames", 0),
            total_detections=data.get("total_detections", 0),
            avg_occupancy=data.get("avg_occupancy", 0.0),
            processing_time_sec=data.get("processing_time_sec", 0.0),
            status=data.get("status", "pending"),
            analytics_summary=json.dumps(data.get("analytics_summary", {})),
        )
        self.session.add(media)
        self.session.commit()
        return media

    def update_media_status(
        self, media_id: int, status: str, extra: Dict = None
    ) -> Optional[ProcessedMedia]:
        """Update the processing status of a media entry."""
        media = self.session.query(ProcessedMedia).get(media_id)
        if media is None:
            return None
        media.status = status
        if status == "completed":
            media.completed_at = datetime.utcnow()
        if extra:
            for key, value in extra.items():
                if hasattr(media, key):
                    setattr(media, key, value)
        self.session.commit()
        return media

    def get_processed_media(self, limit: int = 50) -> List[ProcessedMedia]:
        """Retrieve processed media records."""
        return (
            self.session.query(ProcessedMedia)
            .order_by(desc(ProcessedMedia.created_at))
            .limit(limit)
            .all()
        )

    # ── Alerts ───────────────────────────────────────────────────

    def log_alert(self, data: Dict) -> AlertLog:
        """Log an alert event."""
        alert = AlertLog(
            alert_type=data.get("alert_type", "congestion"),
            severity=data.get("severity", "medium"),
            message=data.get("message", ""),
            source_camera=data.get("source_camera", ""),
            metadata_json=json.dumps(data.get("metadata", {})),
        )
        self.session.add(alert)
        self.session.commit()
        return alert

    def get_recent_alerts(self, limit: int = 50) -> List[AlertLog]:
        """Retrieve recent alerts."""
        return (
            self.session.query(AlertLog)
            .order_by(desc(AlertLog.timestamp))
            .limit(limit)
            .all()
        )

    def acknowledge_alert(self, alert_id: int) -> bool:
        """Mark an alert as acknowledged."""
        alert = self.session.query(AlertLog).get(alert_id)
        if alert:
            alert.is_acknowledged = True
            self.session.commit()
            return True
        return False

    # ── Utility ──────────────────────────────────────────────────

    def get_total_counts(self) -> Dict:
        """Get total counts across all tables for the dashboard overview."""
        total_detections = self.session.query(func.count(DetectionLog.id)).scalar() or 0
        total_cameras = self.session.query(func.count(CameraConfig.id)).scalar() or 0
        total_media = self.session.query(func.count(ProcessedMedia.id)).scalar() or 0
        total_alerts = (
            self.session.query(func.count(AlertLog.id))
            .filter(AlertLog.is_acknowledged == False)
            .scalar()
            or 0
        )
        return {
            "total_detections": total_detections,
            "total_cameras": total_cameras,
            "total_media": total_media,
            "unacknowledged_alerts": total_alerts,
        }
