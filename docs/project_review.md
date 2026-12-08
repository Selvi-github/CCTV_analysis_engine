# CCTV Analytics Platform — Full Project Review & File-by-File Guide

**Repository:** `https://github.com/Selvi-github/CCTV_analysis_engine`  
**Stack:** Python 3.12 · FastAPI · Uvicorn · OpenCV · Ultralytics YOLOv8n · ByteTrack (`lap`) · SQLAlchemy (SQLite) · FFmpeg · Docker Compose

---

## 1. End-to-End Execution Flow

```text
Video File / RTSP URL
   │
   ▼
CameraIngestionWorker (app/ingestion/stream_manager.py)
   │  Dedicated thread per camera; bounded queue.Queue(maxsize=30) drops oldest frame when full
   ▼
CameraWorker (app/core/pipeline.py)
   ├──► YOLODetector.detect()        (shared thread-safe yolov8n.pt model; filters classes & MIN_BOX_AREA)
   ├──► ByteTrackTracker.update()    (per-camera tracker; persistent track_id & bottom_center trajectory)
   ├──► RulesEngine.evaluate()       (ZoneIntrusionRule, LineCrossingRule, LoiteringRule)
   ├──► draw_detections() + overlays (anti-overlap labels, zones, virtual lines, IN/OUT counters)
   ├──► ClipRecorder.push_frame()    (per-camera timestamped pre/post ring buffer -> 5–10s FFmpeg MP4)
   ├──► EventManager.handle_trigger()(dedup, JPEG snapshot, clip trigger, SQLite persistence)
   └──► HealthRegistry.update()      (status, infer FPS, source FPS, resolution, queue, drops, IN/OUT)
   │
   ▼
FastAPI REST API (app/api/) + Web Dashboard (dashboard/index.html)
```

---

## 2. Complete Folder & File Inventory

### Root Directory (`D:\CCTV_Analysis_Engine\`)

| Path | Purpose |
|---|---|
| `.env.example` | Environment variable template (`MODEL_PATH`, `DEVICE=cpu`, `INGESTION_QUEUE_SIZE`, `CLIP_PRE_SECONDS`, `CLIP_POST_SECONDS`, `DATABASE_URL`, RTSP retry settings). |
| `.gitignore` | Excludes `__pycache__/`, `*.py[cod]`, `.pytest_cache/`, `.venv/`, `.env`, `*.db`, `yolov8*.pt`, and `videos/uploads/`. |
| `Dockerfile` | `python:3.11-slim` image installing `ffmpeg`, OpenCV system libs, `requirements.txt`, and running `uvicorn app.main:app --host 0.0.0.0 --port 8000`. |
| `docker-compose.yml` | Defines `cctv-analytics` service (CPU default, persistent `./outputs:/app/outputs`, `./configs:/app/configs:ro`, `./videos:/app/videos:ro`) plus optional `mediamtx` service under `--profile rtsp`. |
| `requirements.txt` | Pinned Python dependencies (`fastapi`, `uvicorn[standard]`, `pydantic`, `pydantic-settings`, `PyYAML`, `SQLAlchemy`, `opencv-python-headless`, `ultralytics`, `lap`, `numpy`, `scipy`, `psutil`, `imageio-ffmpeg`, `python-multipart`, `httpx`, `pytest`). |
| `README.md` | Full project documentation: setup, Docker, RTSP MediaMTX, API reference, measured single-camera / queue-size / 3-camera benchmarks, dataset attribution, and third-party credits. |
| `yolov8n.pt` | Local Ultralytics YOLOv8n pretrained COCO weights (6.2 MB, auto-downloaded at runtime; gitignored). |

---

### `app/` — Core Application Package

| Path | Key Symbols / Responsibilities |
|---|---|
| `app/__init__.py` | Marks `app` as a Python package. |
| `app/main.py` | `create_app()` FastAPI factory and `lifespan` handler. Initializes logging, creates `outputs/` dirs, runs SQLite migrations, starts `EngineManager`, auto-loads cameras from `configs/cameras.yaml` and SQLite, mounts `/outputs` and `/dashboard`, and redirects `/` to `/dashboard/index.html`. |

#### `app/api/` — FastAPI Routers

| Path | Key Symbols / Endpoints |
|---|---|
| `app/api/__init__.py` | Package marker. |
| `app/api/cameras.py` | `POST /cameras` (JSON/RTSP camera creation), `POST /cameras/upload` (secure multipart video upload with extension/MIME/200MB/OpenCV validation, UUID filename in `videos/uploads/`), `GET /cameras`, `GET /cameras/{camera_id}`, `DELETE /cameras/{camera_id}`, `POST /cameras/{camera_id}/restart`, `GET /cameras/{camera_id}/stream` (MJPEG). Uses `_safe_camera_copy()` to redact RTSP passwords. |
| `app/api/events.py` | `GET /events` (filter by `camera_id`, `event_type`, `start_time`, `end_time`, `limit`, `offset`), `GET /events/stats` (filtered counts by type), `GET /events/export` (downloadable `events.json`), `GET /events/{event_id}`. |
| `app/api/health.py` | `GET /health` (service status + total/active/disconnected camera counts + per-camera list) and `GET /cameras/{camera_id}/health`. |

#### `app/core/` — Settings, Logging & Pipeline Orchestration

| Path | Key Symbols / Responsibilities |
|---|---|
| `app/core/__init__.py` | Package marker. |
| `app/core/config.py` | `Settings` (`pydantic-settings`), `CameraConfig`, `SourceConfig` (validates `rtsp://`/`rtsps://`), `RulesConfig`, `ZoneIntrusionRuleConfig`, `LineCrossingRuleConfig`, `LoiteringRuleConfig`, `TimeWindowConfig` (HH:MM), `load_camera_configs()` (YAML/JSON), `validate_camera_config()`, and `redact_rtsp_credentials()`. |
| `app/core/logging.py` | `setup_logging()` and `get_logger()`; structured timestamped format, suppresses noisy `ultralytics` and `uvicorn.access` logs. |
| `app/core/pipeline.py` | `CameraWorker` (per-camera processing thread: pulls `FramePacket`s, runs detection → tracking → rules → overlays → `ClipRecorder` → `EventManager` → MJPEG JPEG buffer → `HealthRegistry`) and `EngineManager` (thread-safe registry of active `CameraWorker`s sharing one `YOLODetector`). |

#### `app/database/` — SQLite ORM & Persistence

| Path | Key Symbols / Responsibilities |
|---|---|
| `app/database/__init__.py` | Package marker. |
| `app/database/models.py` | SQLAlchemy ORM models `CameraRecord` and `EventRecord` (`event_id`, `camera_id`, `event_type`, `track_id`, `object_class`, `timestamp`, `zone_or_line`, `confidence`, `bbox_json`, `snapshot_path`, `clip_path`, `clip_status`, `metadata_json`, `created_at`). `create_db_session_factory()` initializes tables and runs incremental `PRAGMA table_info(events)` migration for `clip_status`. |
| `app/database/repository.py` | `EventSchema`, `_ensure_utc()` (fixes SQLite naive datetime stripping so all timestamps serialize with `+00:00`), `record_to_schema()`, and `AnalyticsRepository` (camera CRUD, event create/update/get/list/stats/JSON export). |

#### `app/detection/` — Object Detection & Frame Annotation

| Path | Key Symbols / Responsibilities |
|---|---|
| `app/detection/__init__.py` | Package marker. |
| `app/detection/yolo_detector.py` | `COCO_TARGET_CLASSES` (`0: person`, `1: bicycle`, `2: car`, `3: motorcycle`, `7: truck`), `Detection` dataclass (with `center`, `bottom_center`, `area`), thread-safe `YOLODetector` (shared model with `threading.Lock()`), and `draw_detections()` with vertical label collision-avoidance. |

#### `app/tracking/` — Multi-Object Tracking

| Path | Key Symbols / Responsibilities |
|---|---|
| `app/tracking/__init__.py` | Package marker. |
| `app/tracking/bytetrack_tracker.py` | `TrackedObject` dataclass, `_DetectionBatch` adapter, and `ByteTrackTracker` wrapping `ultralytics.trackers.byte_tracker.BYTETracker` per camera. Maintains `position` (`bottom_center`), `previous_position`, `trajectory`, `hits`, `reset()`, and `_prune_stale()` (`max_stale_frames=120`) to prevent unbounded memory growth. |

#### `app/rules/` — Configurable Surveillance Rules Engine

| Path | Key Symbols / Responsibilities |
|---|---|
| `app/rules/__init__.py` | Package marker. |
| `app/rules/geometry.py` | `RuleTrigger` dataclass, `point_in_polygon()` (`cv2.pointPolygonTest`), `is_within_time_window()` (supports overnight windows like `22:00–06:00`), and `segments_intersect()` (exact finite segment intersection). |
| `app/rules/zone_intrusion.py` | `ZoneIntrusionRule`: alerts once on outside-to-inside polygon entry within optional time window + cooldown; resets on exit for re-entry. |
| `app/rules/line_crossing.py` | `LineCrossingRule`: signed cross-product + finite segment intersection to classify `IN` vs `OUT`, separate `in_count`/`out_count`, and per-track cooldown debouncing. |
| `app/rules/loitering.py` | `LoiteringRule`: tracks per-track entry timestamp inside polygon, fires once when `dwell_seconds >= duration_seconds`, resets on zone exit. |
| `app/rules/rules_engine.py` | `RulesEngine`: orchestrates all 3 rules per camera and `draw_overlays()` for polygons, virtual lines, and `IN`/`OUT` counters. |

#### `app/events/` — Event Generation, Snapshots & Clips

| Path | Key Symbols / Responsibilities |
|---|---|
| `app/events/__init__.py` | Package marker. |
| `app/events/snapshot.py` | `save_snapshot()`: writes JPEG (`quality=90`) to `outputs/snapshots/<camera_id>/<event_id>.jpg` safely. |
| `app/events/clip_recorder.py` | `ClipRecorder`: maintains per-camera timestamped `(ts, frame)` rolling buffers, captures post-event footage measured by actual timestamps, encodes H.264 MP4 via FFmpeg (`imageio-ffmpeg` / system `ffmpeg`, OpenCV fallback) in a background thread, and reports `RECORDING`, `COMPLETED`, `INCOMPLETE` (`<5.0s` at EOF/disconnect/shutdown), or `FAILED`. |
| `app/events/event_manager.py` | `EventManager`: 2s duplicate suppression, generates `evt_<uuid>`, saves snapshot, persists SQLite record, triggers `ClipRecorder` for `ZONE_INTRUSION`, and updates `clip_path`/`clip_status` on completion. |

#### `app/ingestion/` — Video File & RTSP Stream Ingestion

| Path | Key Symbols / Responsibilities |
|---|---|
| `app/ingestion/__init__.py` | Package marker. |
| `app/ingestion/video_file.py` | `VideoFileReader` & `VideoFileError`: validates existence/decoding, reads frames (optional `loop_file`, `throttle_to_fps`), releases `cv2.VideoCapture` cleanly. |
| `app/ingestion/rtsp_stream.py` | `RTSPStreamReader`: sets `OPENCV_FFMPEG_CAPTURE_OPTIONS="rtsp_transport;tcp\|stimeout;5000000"`, detects read failures, reconnects with exponential backoff, tracks `reconnect_count`, redacts credentials in logs. |
| `app/ingestion/stream_manager.py` | `FramePacket` and `CameraIngestionWorker`: dedicated ingestion thread pushing into a bounded `queue.Queue` (drops oldest frame when full, tracks `dropped_frames`, updates `HealthRegistry`). |

#### `app/monitoring/` — Camera Health

| Path | Key Symbols / Responsibilities |
|---|---|
| `app/monitoring/__init__.py` | Package marker. |
| `app/monitoring/camera_health.py` | `CameraHealth` model and thread-safe `HealthRegistry` (`status`, `processing_status`, `fps`, `source_fps`, `resolution`, `last_frame_timestamp`, `frames_read`, `frames_processed`, `dropped_frames`, `queue_size`, `reconnect_count`, `line_in_count`, `line_out_count`, `error_message`). |

---

### `configs/`, `dashboard/`, `docs/`, `videos/`, `outputs/`

| Path | Purpose |
|---|---|
| `configs/cameras.yaml` | Configures 3 independent demo cameras (`camera_01`, `camera_02`, `camera_03`) with polygon intrusion zones, virtual lines, and loitering thresholds. |
| `dashboard/index.html` | **CCTV Analytics Platform** dark control-room UI: dynamic KPI cards, responsive multi-camera grid (`Prerecorded Video` vs `RTSP Stream`, flicker-free MJPEG updates), **Add Camera** modal (Upload Video + RTSP), **Remove** camera action, IST (`Asia/Kolkata`) timestamps, date/type/camera filters, snapshot previews, and inline `<video>` clip modal. |
| `docs/system_design_answers.md` | Written answers to all 5 Velozity Global system design questions (200 cameras/10 sites, disconnects/clock drift/IR, false-positive reduction, MOT/event accuracy metrics, privacy & retention). |
| `docs/project_review.md` | This complete file-by-file project review and architecture guide. |
| `videos/sample_cctv.avi` | OpenCV `vtest.avi` pedestrian CCTV clip (`768×576`, 10 FPS). |
| `videos/people_detection.mp4` | Intel IoT Devkit pedestrian corridor clip (`768×432`, 12 FPS). |
| `videos/person_bicycle_car.mp4` | Intel IoT Devkit multi-class clip (`768×432`, 12 FPS). |
| `videos/uploads/` | Runtime destination for user-uploaded videos via `POST /cameras/upload` (gitignored). |
| `outputs/cctv_analytics.db` | SQLite database storing `cameras` and `events` tables (gitignored). |
| `outputs/events.json` | Sample exported JSON event records. |
| `outputs/snapshots/camera_01/` | Generated event JPEG snapshots (`*.jpg`). |
| `outputs/clips/camera_01/` | Generated intrusion MP4 clips (`*.mp4`). |

---

### `tests/` — Automated Pytest Suite (29 Passing Tests)

| Path | Coverage |
|---|---|
| `tests/__init__.py` | Package marker. |
| `tests/test_rules.py` | Polygon membership, overnight time windows, zone intrusion entry/dedup, line-crossing `IN`/`OUT` & debounce, loitering dwell & exit reset. |
| `tests/test_config_and_events.py` | YAML/JSON config loading, invalid rule validation, event creation, snapshot saving, dedup, JSON export. |
| `tests/test_ingestion_and_api.py` | Missing video error, synthetic MP4 read/release, mocked RTSP exponential backoff, FastAPI `/cameras`, `/events` filters/pagination/export, `/health`. |
| `tests/test_detection_tracking_clips.py` | Empty-frame YOLO & anti-overlap drawing, ByteTrack ID continuity, zone re-entry after exit, 5–10s clip duration verification. |
| `tests/test_phase12_comprehensive.py` | RTSP credential redaction, max-retry failure, mid-stream disconnect recovery, per-camera tracker isolation & `reset()`, parallel/line-touching edge cases, early-stream & EOF `INCOMPLETE` clip handling, `/dashboard` & `/cameras/{id}/restart`, real `sample_cctv.avi` YOLO+ByteTrack integration. |
| `tests/test_phase18_multicam_upload_tz.py` | SQLite UTC roundtrip & `Asia/Kolkata` (`02:49 UTC == 08:19 IST`) conversion, `GET /events/{id}` & filtered `/events/stats`, `POST /cameras/upload` validation & path-traversal protection, 3-camera worker isolation, overlapping multi-camera clips. |

---

## 3. Technical Review Summary (Strengths & Limitations)

- **Strengths:** Clean separation of ingestion, detection, tracking, rules, media recording, persistence, and API; non-blocking FFmpeg clip encoding with honest `INCOMPLETE` status on premature EOF; UTC storage with IST UI display; 29 automated tests passing (`pytest -v`).
- **Known Limitations:** CPU-only `YOLODetector._lock` serializes inference across streams (`2.78–7.56 FPS` single-stream, `~0.40–0.46 FPS` per stream across 3 concurrent streams on i5-8350U); live MediaMTX RTSP and `docker compose up --build` were not executed locally due to Docker Desktop not being installed on this host.
- **Live-Coding Extension Points (for Interview):** Adding a new rule type only requires creating a rule class in `app/rules/`, adding its schema to `RulesConfig` in `app/core/config.py`, and wiring it into `RulesEngine.evaluate()` in `app/rules/rules_engine.py`.
