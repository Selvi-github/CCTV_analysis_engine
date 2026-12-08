# CCTV Analytics Engine

Real-time CCTV video analytics service built with **FastAPI**, **OpenCV**, **Ultralytics YOLOv8**, **ByteTrack**, **FFmpeg**, and **SQLite**. It ingests local video files and live RTSP streams, detects and tracks people and vehicles (`person`, `car`, `truck`, `motorcycle`, `bicycle`), evaluates configurable YAML/JSON surveillance rules, persists events with snapshots and 5–10s intrusion clips, and exposes a REST API + live monitoring dashboard.

---

## 1. Features

- **Multi-Source Video Ingestion:** Local video files (`.mp4`, `.avi`, etc.) and live RTSP streams with automatic **exponential-backoff reconnection** and graceful resource cleanup.
- **Real-Time Object Detection (CPU Default, Optional GPU):** `yolov8n.pt` detecting `person`, `car`, `truck`, `motorcycle`, and `bicycle` with configurable confidence thresholds and minimum box area filtering.
- **Persistent Multi-Object Tracking:** Ultralytics **ByteTrack** (`lap` linear assignment + Kalman filter) maintaining unique `track_id`s, previous positions, and trajectories across frames.
- **Configurable Rules Engine (YAML/JSON):**
  - **Zone Intrusion:** Polygon restricted zones, optional overnight/daytime time windows, entry-only triggering, and cooldowns.
  - **Line Crossing:** Virtual line with directional `IN` / `OUT` classification, separate counters, and oscillation debouncing.
  - **Loitering Detection:** Polygon dwell-time tracking (`duration_seconds`), automatic reset on zone exit, and duplicate suppression.
- **Event Persistence & Media:** SQLite database (`SQLAlchemy`), downloadable `events.json` export, per-camera JPEG snapshots (`outputs/snapshots/<camera_id>/`), and 5–10s H.264 MP4 intrusion clips (`outputs/clips/<camera_id>/`) via FFmpeg ring-buffering.
- **FastAPI REST API & Live Dashboard:** Camera CRUD (dynamically starting/stopping workers), event filtering & pagination, per-camera health monitoring, MJPEG annotated video streams, and a web dashboard at `/dashboard/index.html`.

---

## 2. Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.11+ (tested on 3.12.5) |
| Video Ingestion & Drawing | OpenCV (`opencv-python-headless`) |
| Object Detection | Ultralytics YOLOv8 (`yolov8n.pt`) |
| Multi-Object Tracking | ByteTrack (`ultralytics.trackers.byte_tracker` + `lap`) |
| Rules & Geometry | Custom Python + OpenCV `pointPolygonTest` |
| REST API | FastAPI + Uvicorn + Pydantic v2 |
| Persistence | SQLite + SQLAlchemy 2.0 |
| Video Clip Encoding | FFmpeg (`imageio-ffmpeg` / system `ffmpeg`) |
| RTSP Simulation (Optional) | MediaMTX + FFmpeg |
| Testing | `pytest` + FastAPI `TestClient` |
| Deployment | Docker & Docker Compose |

---

## 3. Architecture Diagram

```mermaid
flowchart LR
    Src["Video File / RTSP Stream"] --> Ingest["CameraIngestionWorker\n(Dedicated Thread + Exponential Backoff)"]
    Ingest -->|"Bounded Queue (maxsize=30)"| Worker["CameraWorker\n(Inference + Tracking Thread)"]
    Worker --> YOLO["YOLODetector\n(Shared Thread-Safe Model)"]
    YOLO --> BT["ByteTrackTracker\n(Per-Camera State + Trajectories)"]
    BT --> Rules["RulesEngine\n(Zone Intrusion / Line Crossing / Loitering)"]
    Rules --> EvtMgr["EventManager"]
    EvtMgr --> Snap["Snapshot Saver (.jpg)"]
    EvtMgr --> Clip["ClipRecorder\n(Pre/Post Ring Buffer + FFmpeg .mp4)"]
    EvtMgr --> DB["SQLite (AnalyticsRepository)"]
    Worker --> MJPEG["MJPEG Stream + HealthRegistry"]
    DB --> API["FastAPI REST API (/cameras, /events, /health)"]
    MJPEG --> API
    API --> Dash["Web Dashboard (/dashboard/index.html)"]
```

---

## 4. Project Structure

```text
cctv-analytics-engine/
├── app/
│   ├── main.py                  # FastAPI entrypoint & lifespan worker startup
│   ├── api/
│   │   ├── cameras.py           # POST/GET/DELETE /cameras & MJPEG stream
│   │   ├── events.py            # GET /events, /events/stats, /events/export
│   │   └── health.py            # GET /health, /cameras/{id}/health
│   ├── core/
│   │   ├── config.py            # Settings & YAML/JSON camera/rule validator
│   │   ├── logging.py           # Structured logging setup
│   │   └── pipeline.py          # CameraWorker & EngineManager
│   ├── ingestion/
│   │   ├── video_file.py        # Local video file reader
│   │   ├── rtsp_stream.py       # RTSP reader with exponential backoff
│   │   └── stream_manager.py    # Threaded ingestion + bounded frame queue
│   ├── detection/
│   │   └── yolo_detector.py     # Thread-safe YOLOv8 detector + annotation
│   ├── tracking/
│   │   └── bytetrack_tracker.py # ByteTrack wrapper + trajectory history
│   ├── rules/
│   │   ├── geometry.py          # Polygon membership, time window, intersection
│   │   ├── zone_intrusion.py    # Zone intrusion rule
│   │   ├── line_crossing.py     # Directional IN/OUT line crossing rule
│   │   ├── loitering.py         # Dwell-time loitering rule
│   │   └── rules_engine.py      # Per-camera rules orchestrator & overlays
│   ├── events/
│   │   ├── snapshot.py          # Camera-scoped JPEG snapshot writer
│   │   ├── clip_recorder.py     # Pre/post ring buffer + FFmpeg MP4 writer
│   │   └── event_manager.py     # Event IDs, dedup, media, SQLite persistence
│   ├── database/
│   │   ├── models.py            # SQLAlchemy ORM models
│   │   └── repository.py        # Query, filter, pagination, JSON export
│   └── monitoring/
│       └── camera_health.py     # Thread-safe HealthRegistry
├── configs/
│   └── cameras.yaml             # Sample multi-rule camera configuration
├── dashboard/
│   └── index.html               # Lightweight live monitoring UI
├── docs/
│   └── system_design_answers.md # Written answers to Q1–Q5
├── outputs/
│   ├── snapshots/               # Generated event snapshots
│   ├── clips/                   # Generated 5–10s intrusion MP4 clips
│   └── events.json              # Sample exported events
├── tests/
│   ├── test_rules.py
│   ├── test_config_and_events.py
│   └── test_ingestion_and_api.py
├── videos/
│   └── sample_cctv.avi          # Public OpenCV vtest.avi CCTV sample
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

---

## 5. Installation & Local Development

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Copy environment configuration
cp .env.example .env

# 4. Run the FastAPI server
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000` for the **Monitoring Dashboard**, or `http://localhost:8000/docs` for **Swagger UI**.

---

## 6. Docker Deployment (CPU Default)

```bash
docker compose up --build
```

- SQLite database (`outputs/cctv_analytics.db`), snapshots (`outputs/snapshots/`), and clips (`outputs/clips/`) are persisted via the `./outputs:/app/outputs` volume mount.
- **Optional GPU Acceleration:** Set `DEVICE=cuda:0` in `.env`, use an NVIDIA CUDA base image (e.g. `nvidia/cuda:12.1.1-runtime-ubuntu22.04`), and add `deploy.resources.reservations.devices` for `nvidia` in `docker-compose.yml`.

---

## 7. RTSP Testing with MediaMTX & FFmpeg

1. Start MediaMTX (included as an optional profile in `docker-compose.yml`):
   ```bash
   docker compose --profile rtsp up mediamtx
   ```
2. Stream the sample video into MediaMTX using FFmpeg:
   ```bash
   ffmpeg -re -stream_loop -1 -i videos/sample_cctv.avi -c:v libx264 -f rtsp rtsp://localhost:8554/cam01
   ```
3. Register the RTSP camera via `POST /cameras`:
   ```bash
   curl -X POST http://localhost:8000/cameras -H "Content-Type: application/json" -d '{
     "camera_id": "rtsp_cam_01",
     "source": {"type": "rtsp", "uri": "rtsp://host.docker.internal:8554/cam01"},
     "rules": {
       "zone_intrusion": {
         "enabled": true,
         "polygon": [[200,180],[550,180],[550,480],[200,480]]
       }
     }
   }'
   ```

---

## 8. Camera Configuration Example (`configs/cameras.yaml`)

```yaml
cameras:
  - camera_id: camera_01
    name: Courtyard Walkway CCTV
    enabled: true
    source:
      type: file
      uri: videos/sample_cctv.avi
      loop_file: false
    confidence_threshold: 0.35
    frame_skip: 1
    rules:
      zone_intrusion:
        enabled: true
        name: restricted_zone
        polygon: [[200, 180], [550, 180], [550, 480], [200, 480]]
        min_confidence: 0.35
        target_classes: ["person"]
        cooldown_seconds: 10.0
      line_crossing:
        enabled: true
        name: walkway_line
        start_point: [380, 100]
        end_point: [380, 520]
        cooldown_seconds: 2.0
      loitering:
        enabled: true
        name: courtyard_loiter_zone
        polygon: [[200, 180], [550, 180], [550, 480], [200, 480]]
        duration_seconds: 5.0
```

---

## 9. REST API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/cameras` | Add a camera (JSON / RTSP) and start its worker |
| `POST` | `/cameras/upload` | Upload prerecorded video (`.mp4/.avi/.mov/.mkv`), validate & start worker |
| `GET` | `/cameras` | List all configured cameras |
| `GET` | `/cameras/{camera_id}` | Get camera configuration |
| `DELETE` | `/cameras/{camera_id}` | Stop worker and remove camera |
| `POST` | `/cameras/{camera_id}/restart` | Stop and restart a camera worker |
| `GET` | `/cameras/{camera_id}/stream` | Live annotated MJPEG stream |
| `GET` | `/events` | List events (`camera_id`, `event_type`, `start_time`, `end_time`, `limit`, `offset`) |
| `GET` | `/events/stats` | Aggregate event counts by type (supports filters) |
| `GET` | `/events/export` | Download matching events as `events.json` |
| `GET` | `/events/{event_id}` | Retrieve a single event record by ID |
| `GET` | `/health` | Overall service health & camera summary |
| `GET` | `/cameras/{camera_id}/health` | Individual camera status, FPS, last frame time, errors |

### Sample Event JSON

```json
{
  "event_id": "evt_c6b6d98d9ba0",
  "camera_id": "camera_01",
  "event_type": "LINE_CROSSING",
  "track_id": 7,
  "object_class": "person",
  "timestamp": "2026-12-07T14:13:36.499773",
  "zone_or_line": "walkway_line",
  "confidence": 0.7617,
  "bbox": [368, 166, 397, 236],
  "snapshot_path": "outputs/snapshots/camera_01/evt_c6b6d98d9ba0.jpg",
  "clip_path": null,
  "metadata": {
    "direction": "IN",
    "in_count": 2,
    "out_count": 1
  }
}
```

---

## 10. Running Tests

```bash
pytest -v
```

All 29 automated tests pass (`29 passed in 40.73s`), covering polygon membership, overnight time windows, zone intrusion deduplication and re-entry, line-crossing IN/OUT direction & debouncing & parallel/touching edge cases, loitering dwell duration & exit reset, YAML/JSON config validation, YOLO empty-frame & label rendering, ByteTrack ID continuity & per-camera isolation & reset, 5–10s intrusion clip duration verification & early-stream/EOF `INCOMPLETE` status & overlapping clips, UTC→IST (`Asia/Kolkata`) timezone roundtrip, SQLite event persistence + snapshots + JSON export, video file error handling, secure video upload validation, RTSP exponential-backoff reconnection & credential redaction, multi-camera worker isolation, and FastAPI/dashboard endpoints.

---

## 11. Measured Benchmark Results

Measured on local hardware using `videos/sample_cctv.avi` (101 frames processed with `yolov8n.pt`, `imgsz=640`, CPU inference):

| Metric | Measured Value |
|---|---|
| Hardware CPU | Intel Core i5-8350U @ 1.70 GHz (4 cores / 8 threads) |
| Hardware GPU / RAM | None (CPU-only) / 7.88 GB RAM |
| Concurrent Streams | 1 |
| Video Resolution | 768 x 576 (10.0 FPS source) |
| Processing FPS | 2.78 FPS |
| End-to-End Latency (capture → SQLite) | 3,771.9 ms avg (3,495.0–4,112.1 ms across 11 events; includes bounded-queue wait at 10 FPS source vs 2.78 FPS CPU inference) |
| CPU Usage (avg process) | 299.0% (across 8 logical threads) |
| Peak Process Memory (RSS) | 532.3 MB |
| Events Generated (101 frames) | 22 total (18 `ZONE_INTRUSION`, 3 `LINE_CROSSING`, 1 `LOITERING`) |

### Queue Size Comparison (`videos/sample_cctv.avi`, 12s runs, warm CPU)

| Queue Size | Frames Read | Processed | Dropped | Processing FPS | Avg End-to-End Latency | Events | Avg CPU | Peak RSS |
|---|---|---|---|---|---|---|---|---|
| `Q=2` (cold start) | 101 | 42 | 59 | 3.48 FPS | 3,683.6 ms | 7 | 335.0% | 475.7 MB |
| `Q=5` | 108 | 91 | 17 | 7.56 FPS | 681.1 ms | 9 | 582.3% | 496.0 MB |
| `Q=10` | 107 | 88 | 19 | 7.29 FPS | 711.8 ms | 9 | 560.9% | 501.9 MB |
| `Q=30` | 107 | 89 | 18 | 7.39 FPS | 781.2 ms | 9 | 571.4% | 506.1 MB |

> **Takeaway:** `Q=5` delivers the lowest steady-state latency (`681.1 ms`) and highest throughput (`7.56 FPS`) without excess queue-wait delay.

### 3-Camera Concurrent CPU Benchmark (`configs/cameras.yaml`, 15.13s, `Q=5`)

| Camera | Resolution | Source FPS | Processing FPS | Read | Processed | Dropped |
|---|---|---|---|---|---|---|
| `camera_01` | 768×576 | 10.0 | 0.46 FPS | 120 | 7 | 82 |
| `camera_02` | 768×432 | 12.0 | 0.40 FPS | 153 | 6 | 116 |
| `camera_03` | 768×432 | 12.0 | 0.40 FPS | 149 | 6 | 112 |

- **Total CPU / Peak RSS:** `212.8%` avg CPU, `586.0 MB` peak RSS, `2 ZONE_INTRUSION` events generated.
- **Bottleneck:** `YOLODetector._lock` serializes PyTorch CPU inference across the 3 worker threads on an ultrabook CPU (4 cores/8 threads), splitting total throughput across streams. GPU batched inference or ONNX Runtime/OpenVINO is required for multi-stream real-time FPS.

---

- **Model Choice (`yolov8n.pt`):** Chosen for fast CPU-only inference (~6.2 MB weights) while supporting all mandatory COCO classes (`person`, `car`, `truck`, `motorcycle`, `bicycle`). Trade-off: lower recall on small/distant objects or night/IR footage compared to `yolov8s`/`yolov8m`.
- **Known Limitations:** CPU inference on an ultrabook CPU is ~2.8 FPS per 768x576 stream; multi-stream 1080p deployments require GPU acceleration (TensorRT/CUDA) or `FRAME_SKIP > 1`. Docker Compose was not executed locally because Docker Desktop is not installed on the test Windows host.
- **Future Improvements:** TensorRT batched inference, ONNX Runtime / OpenVINO CPU optimization, face/plate blurring for privacy, and PostgreSQL + S3 storage backend.

---

## 13. Public Test Footage & Licenses

- **Sample Video 1 (`camera_01`):** `videos/sample_cctv.avi` — OpenCV `vtest.avi` pedestrian CCTV sequence (`768×576`, 10 FPS).
  - **Source URL:** `https://raw.githubusercontent.com/opencv/opencv/master/samples/data/vtest.avi`
  - **License:** Apache 2.0 / OpenCV sample data license.
- **Sample Video 2 (`camera_02`):** `videos/people_detection.mp4` — Intel IoT Devkit pedestrian corridor sequence (`768×432`, 12 FPS).
  - **Source URL:** `https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/people-detection.mp4`
  - **License:** Intel Sample Videos (public GitHub repository `intel-iot-devkit/sample-videos`).
- **Sample Video 3 (`camera_03`):** `videos/person_bicycle_car.mp4` — Intel IoT Devkit multi-class sequence (`768×432`, 12 FPS).
  - **Source URL:** `https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/person-bicycle-car-detection.mp4`
  - **License:** Intel Sample Videos (public GitHub repository `intel-iot-devkit/sample-videos`).
- **Written System Design Answers (Q1–Q5):** See [docs/system_design_answers.md](docs/system_design_answers.md).

---

## 14. Credits & Third-Party Libraries

- **Ultralytics YOLOv8** (`ultralytics`) & **ByteTrack** (`ultralytics.trackers.byte_tracker`, `lap`) for object detection and multi-object tracking.
- **OpenCV** (`opencv-python-headless`) for video decoding, geometry tests, and frame annotation.
- **FastAPI**, **Uvicorn**, **Pydantic**, and **SQLAlchemy** for the REST API, validation, and SQLite persistence.
- **FFmpeg** (`imageio-ffmpeg`) for H.264 MP4 intrusion clip encoding, and **MediaMTX** for optional RTSP stream simulation.
- **OpenCV `vtest.avi`** sample CCTV pedestrian sequence.
