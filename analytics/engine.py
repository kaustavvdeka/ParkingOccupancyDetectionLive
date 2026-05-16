"""
Analytics and Reporting Engine for Traffic Monitoring System.

Provides aggregated metrics, daily/hourly reports, congestion
trends, peak-hour analysis, and CSV/JSON data export.
"""
import os
import json
import pandas as pd
from datetime import datetime, timedelta, date
from typing import Dict, List, Optional
from database.db_manager import DatabaseManager


class AnalyticsEngine:
    """
    Processes detection data into actionable insights.

    Responsibilities:
        - Dashboard overview metrics
        - Daily & hourly summary generation
        - Peak-hour identification
        - CSV / JSON data export
    """

    def __init__(self, db_manager: DatabaseManager):
        self.db = db_manager

    # ── Dashboard Overview ───────────────────────────────────────

    def get_dashboard_metrics(self) -> Dict:
        """
        Return high-level metrics for the Analytics Dashboard.

        Returns:
            Dict with:
                - total_vehicles_today
                - avg_occupancy_today
                - vehicle_distribution (last 24h)
                - active_cameras
                - hourly_trend (today)
        """
        today = datetime.utcnow().date()
        hourly_data = self.db.get_hourly_stats(today)

        total_vehicles_today = 0
        avg_occupancy_today = 0.0

        if hourly_data:
            total_vehicles_today = sum(h.get("max_vehicles", 0) for h in hourly_data)
            occupancies = [h.get("avg_occupancy", 0.0) for h in hourly_data]
            avg_occupancy_today = round(
                sum(occupancies) / len(occupancies), 1
            ) if occupancies else 0.0

        return {
            "total_vehicles_today": total_vehicles_today,
            "avg_occupancy_today": avg_occupancy_today,
            "vehicle_distribution": self.db.get_vehicle_distribution(24),
            "active_cameras": len(self.db.get_cameras(active_only=True)),
            "hourly_trend": hourly_data,
        }

    # ── Daily Report ─────────────────────────────────────────────

    def generate_daily_report(self, days: int = 7) -> pd.DataFrame:
        """
        Generate a daily summary DataFrame for the last N days.

        Args:
            days: Number of days to include in the report.

        Returns:
            pandas DataFrame with daily aggregates, or empty DataFrame.
        """
        summary = self.db.get_daily_summary(days=days)
        if not summary:
            return pd.DataFrame()
        df = pd.DataFrame(summary)
        # Rename for display
        df = df.rename(columns={
            "date": "date",
            "avg_vehicles": "avg_vehicles",
            "max_vehicles": "max_vehicles",
            "avg_occupancy": "avg_occupancy",
            "total_cars": "total_cars",
            "total_bikes": "total_bikes",
            "total_trucks": "total_trucks",
            "total_buses": "total_buses",
            "total_samples": "total_samples",
        })
        return df

    # ── Peak Hour ────────────────────────────────────────────────

    def get_peak_hour(self, target_date: Optional[date] = None) -> Dict:
        """
        Identify the peak traffic hour for a given date.

        Args:
            target_date: Date to analyse (defaults to today).

        Returns:
            Dict with hour, avg_vehicles, avg_occupancy.
        """
        if target_date is None:
            target_date = datetime.utcnow().date()

        hourly = self.db.get_hourly_stats(target_date)
        if not hourly:
            return {"hour": "N/A", "avg_vehicles": 0, "avg_occupancy": 0.0}

        peak = max(hourly, key=lambda h: h.get("avg_vehicles", 0))
        return {
            "hour": f"{peak['hour']}:00",
            "avg_vehicles": peak.get("avg_vehicles", 0),
            "avg_occupancy": peak.get("avg_occupancy", 0.0),
        }

    # ── Export ───────────────────────────────────────────────────

    def export_data(
        self,
        format: str = "csv",
        limit: int = 1000,
        output_dir: str = "./reports",
    ) -> str:
        """
        Export recent detection logs to CSV or JSON.

        Args:
            format: 'csv' or 'json'.
            limit: Max number of records to export.
            output_dir: Directory to save the file.

        Returns:
            Absolute path of the saved file.
        """
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")

        records = self.db.get_recent_detections(limit=limit)
        data = [
            {
                "timestamp": r.timestamp.isoformat() if r.timestamp else None,
                "source_type": r.source_type,
                "total_vehicles": r.total_vehicles,
                "cars": r.cars,
                "bikes": r.bikes,
                "trucks": r.trucks,
                "buses": r.buses,
                "auto_rickshaws": r.auto_rickshaws,
                "occupancy_percentage": r.occupancy_percentage,
                "congestion_level": r.congestion_level,
                "fps": r.fps,
            }
            for r in records
        ]

        df = pd.DataFrame(data)

        if format.lower() == "csv":
            filepath = os.path.join(output_dir, f"traffic_export_{timestamp}.csv")
            df.to_csv(filepath, index=False)
        else:
            filepath = os.path.join(output_dir, f"traffic_export_{timestamp}.json")
            df.to_json(filepath, orient="records", date_format="iso", indent=2)

        return os.path.abspath(filepath)
