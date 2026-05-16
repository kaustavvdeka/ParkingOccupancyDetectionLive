# 🚦 TrafficVision AI — Real-Time Traffic Occupancy Detection System

A production-ready, AI-powered computer vision system for real-time traffic monitoring. Built with **Python**, **Streamlit**, **YOLOv8**, **ByteTrack-style tracking**, **OpenCV**, and **SQLite**.

---

## ✨ Features

| Feature | Details |
|---|---|
| 🔴 **Live Detection** | Webcam, RTSP, IP Camera, Video file |
| 🎬 **Video Analysis** | Upload & annotate recorded traffic videos |
| 🖼️ **Image Analysis** | Single-image vehicle detection |
| 📊 **Analytics Dashboard** | Real-time metrics, hourly trends, vehicle distribution |
| 📈 **Historical Reports** | Daily summaries, peak-hour analysis, occupancy trends |
| 📹 **Camera Management** | Add / edit / test camera configurations |
| 🔥 **Heatmaps** | Spatial density heatmap overlay |
| 🧮 **Occupancy % Calc** | Vehicle area ÷ road area × 100 |
| 🚗 **Vehicle Types** | Car, Bike, Truck, Bus, Auto-rickshaw |
| 🎯 **Tracking** | Kalman filter + Hungarian algorithm (ByteTrack-style) |
| 💾 **Database** | SQLite via SQLAlchemy (PostgreSQL-ready) |
| 📥 **Export** | CSV, JSON, annotated images/videos |

---

## 🏗️ Project Structure

```
Traffic/
├── main.py                    ← Streamlit entry point
├── requirements.txt           ← Python dependencies
├── .env                       ← Environment configuration
│
├── app/                       ← Streamlit UI layer
│   ├── styles.py              ← Premium dark-theme CSS
│   ├── components.py          ← Reusable widgets (cards, gauges, charts)
│   └── pages/
│       ├── dashboard.py       ← Analytics dashboard
│       ├── live_detection.py  ← Real-time detection
│       ├── video_analysis.py  ← Video processing
│       ├── image_analysis.py  ← Image detection
│       ├── camera_management.py ← Camera CRUD
│       └── historical_reports.py ← Reports & export
│
├── models/                    ← CV/AI pipeline
│   ├── detector.py            ← YOLOv8/v11 vehicle detector
│   └── tracker.py             ← Kalman + Hungarian tracker
│
├── utils/                     ← Processing utilities
│   ├── occupancy.py           ← Occupancy & congestion calculator
│   └── visualizer.py          ← Frame annotation & HUD renderer
│
├── analytics/                 ← Reporting engine
│   └── engine.py              ← Aggregated metrics & export
│
├── database/                  ← Data persistence
│   ├── models.py              ← SQLAlchemy ORM models
│   └── db_manager.py          ← CRUD & query manager
│
├── uploads/                   ← Temp uploaded files
├── outputs/                   ← Annotated output files
├── reports/                   ← Exported CSV/JSON reports
└── static/                    ← Static assets
```

---

## 🚀 Quick Start

### 1. Clone / Navigate to project
```bash
cd /path/to/Traffic
```

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate   # macOS/Linux
# venv\Scripts\activate    # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```
> **GPU (CUDA):** Replace `torch` with `torch==2.x.x+cu121` from [pytorch.org](https://pytorch.org)

### 4. Configure environment
```bash
cp .env.example .env
# Edit .env if needed (model path, confidence, etc.)
```

### 5. Run the dashboard
```bash
streamlit run main.py
```

The dashboard opens at **http://localhost:8501**

---

## 📷 How to Use Each Mode

### 🔴 Live Detection
1. Go to **Live Detection** page
2. Select source: **Webcam** (index 0), **RTSP URL**, or **Video File**
3. Adjust Confidence and IOU sliders
4. Click **▶ Start Detection**
5. View live annotated frames and real-time metrics

### 🎬 Video Analysis
1. Go to **Video Analysis** page
2. Upload an MP4/AVI/MOV file
3. Configure frame skip for faster processing
4. Click **🚀 Start Analysis**
5. Download the annotated video and analytics CSV

### 🖼️ Image Analysis
1. Go to **Image Analysis** page
2. Upload a JPG/PNG traffic image
3. Click **🔍 Analyse Image**
4. View side-by-side original vs. annotated result
5. Download the annotated PNG

---

## 🧮 How Occupancy is Calculated

```
Occupancy (%) = (Σ vehicle bounding-box areas) / (ROI area) × 100
```

| Occupancy | Congestion Level |
|---|---|
| 0 – 30% | 🟢 Low |
| 30 – 60% | 🟡 Medium |
| 60 – 100% | 🔴 High |

The ROI (Region of Interest) defaults to the full frame but can be configured per camera via the **Camera Management** page.

---

## ⚡ Performance Optimisation

| Technique | Where Applied |
|---|---|
| **Frame Skip** | Video analysis (configurable 1–5x) |
| **GPU/MPS Auto-select** | `VehicleDetector._select_device()` |
| **Throttled UI updates** | Every 5th frame in live detection |
| **DB writes every 30 frames** | Reduces SQLite I/O bottleneck |
| **Heatmap decay factor** | Prevents accumulator overflow |
| **Kalman prediction** | Reduces missed frames impact |
| **YOLO class filtering** | Only vehicle classes processed |

---

## 🌐 Future Scalability

- **PostgreSQL**: Change `DATABASE_URL` in `.env` to a Postgres URI — zero code changes needed (SQLAlchemy ORM)
- **Multi-camera streaming**: Use `threading.Thread` per camera with shared DB writes
- **Edge deployment**: Export YOLO to ONNX/TensorRT for Jetson Nano
- **Async processing**: Replace Streamlit loop with FastAPI + WebSocket + Celery queue
- **ANPR**: Integrate PaddleOCR or EasyOCR for license plate reading
- **Custom model**: Use `training/` scripts to fine-tune on Indian traffic datasets

---

## 📦 Key Dependencies

| Package | Purpose |
|---|---|
| `ultralytics` | YOLOv8 / YOLOv11 inference |
| `opencv-python-headless` | Frame capture & annotation |
| `streamlit` | Dashboard UI |
| `scipy` | Hungarian assignment for tracking |
| `sqlalchemy` | ORM & database abstraction |
| `plotly` | Interactive charts |
| `pandas` | Data processing & export |
| `python-dotenv` | Environment config |
