"""
Database Models for Traffic Occupancy Detection System.
Defines the SQLAlchemy ORM models for storing detection logs,
analytics history, camera configurations, and processed media.
"""

from sqlalchemy import (
    Column, Integer, Float, String, DateTime, Text, Boolean,
    create_engine, JSON
)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime
import os

Base = declarative_base()


class DetectionLog(Base):
    """Stores individual detection events from each processed frame."""
    __tablename__ = "detection_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    source_type = Column(String(20))  # webcam, video, image, rtsp
    source_path = Column(String(500))
    frame_number = Column(Integer)
    total_vehicles = Column(Integer, default=0)
    cars = Column(Integer, default=0)
    bikes = Column(Integer, default=0)
    trucks = Column(Integer, default=0)
    buses = Column(Integer, default=0)
    auto_rickshaws = Column(Integer, default=0)
    occupancy_percentage = Column(Float, default=0.0)
    congestion_level = Column(String(10))  # low, medium, high
    fps = Column(Float, default=0.0)
    confidence_avg = Column(Float, default=0.0)
    detections_json = Column(Text)  # JSON string of all detections
    created_at = Column(DateTime, default=datetime.utcnow)


class AnalyticsHistory(Base):
    """Aggregated analytics data stored at regular intervals."""
    __tablename__ = "analytics_history"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    period_type = Column(String(20))  # minute, hour, day
    avg_vehicles = Column(Float, default=0.0)
    max_vehicles = Column(Integer, default=0)
    min_vehicles = Column(Integer, default=0)
    avg_occupancy = Column(Float, default=0.0)
    max_occupancy = Column(Float, default=0.0)
    dominant_congestion = Column(String(10))
    vehicle_distribution = Column(Text)  # JSON
    total_unique_vehicles = Column(Integer, default=0)
    peak_hour = Column(String(10))
    source_id = Column(String(100))
    created_at = Column(DateTime, default=datetime.utcnow)


class CameraConfig(Base):
    """Configuration for managed cameras / video sources."""
    __tablename__ = "camera_configs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(100), nullable=False)
    source_type = Column(String(20))  # webcam, rtsp, ip, file
    source_url = Column(String(500))
    location = Column(String(200))
    is_active = Column(Boolean, default=True)
    resolution_w = Column(Integer, default=1280)
    resolution_h = Column(Integer, default=720)
    fps_target = Column(Integer, default=30)
    roi_config = Column(Text)  # JSON of ROI polygon points
    lane_config = Column(Text)  # JSON of lane definitions
    counting_lines = Column(Text)  # JSON of counting line coords
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class ProcessedMedia(Base):
    """Records of processed images and videos."""
    __tablename__ = "processed_media"

    id = Column(Integer, primary_key=True, autoincrement=True)
    original_filename = Column(String(300))
    original_path = Column(String(500))
    processed_path = Column(String(500))
    media_type = Column(String(10))  # image, video
    total_frames = Column(Integer, default=0)
    processed_frames = Column(Integer, default=0)
    total_detections = Column(Integer, default=0)
    avg_occupancy = Column(Float, default=0.0)
    processing_time_sec = Column(Float, default=0.0)
    status = Column(String(20), default="pending")  # pending, processing, completed, failed
    analytics_summary = Column(Text)  # JSON
    created_at = Column(DateTime, default=datetime.utcnow)
    completed_at = Column(DateTime)


class AlertLog(Base):
    """Alert events triggered by the system."""
    __tablename__ = "alert_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    alert_type = Column(String(50))  # congestion, accident, anomaly
    severity = Column(String(10))  # low, medium, high, critical
    message = Column(Text)
    source_camera = Column(String(100))
    is_acknowledged = Column(Boolean, default=False)
    metadata_json = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow)


# ── Database initialization ─────────────────────────────────────────

def get_engine(database_url: str = None):
    """Create and return a SQLAlchemy engine."""
    if database_url is None:
        database_url = os.getenv("DATABASE_URL", "sqlite:///./traffic_system.db")
    return create_engine(database_url, echo=False)


def init_db(engine=None):
    """Initialize all tables in the database."""
    if engine is None:
        engine = get_engine()
    Base.metadata.create_all(engine)
    return engine


def get_session(engine=None):
    """Create and return a new database session."""
    if engine is None:
        engine = get_engine()
    Session = sessionmaker(bind=engine)
    return Session()
