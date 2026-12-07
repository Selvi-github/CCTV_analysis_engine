# System Design & Architecture Answers

> **Note:** Each answer clearly distinguishes between **currently implemented behavior** in this repository and **proposed production-scale architecture**.

---

## Q1. Supporting 200 Cameras Across 10 Sites (20 Cameras/Site)

### Edge vs. Cloud vs. Hybrid Decision
A **hybrid edge-first architecture** is optimal. Streaming 200 raw 1080p H.264 feeds (~4 Mbps each = ~800 Mbps aggregate uplink) to the cloud is expensive, brittle on WAN outages, and introduces unnecessary latency.

- **On-Site Edge (Inference + Tracking + Rules):** Each of the 10 sites runs a local edge server that decodes RTSP streams, runs YOLO + ByteTrack + rule evaluation, buffers pre/post-event video locally, and only uploads **event metadata, snapshots, and 5–10s alert clips** to the central cloud.
- **Central Cloud (Control Plane + Aggregation):** Hosts the central event database (PostgreSQL + TimescaleDB), S3/object storage for snapshots/clips, multi-site dashboard, alerting/webhook routing, and OTA model/config management.

### Hardware Sizing (Per Site — 20 Cameras at 1080p, 10–15 FPS Analysis)
- **GPU:** 1x **NVIDIA L4 (24 GB VRAM)** or **RTX 4000 Ada (20 GB)** per site. With TensorRT FP16 batched inference (batch=8–16, YOLOv8s/n at 640x640), an L4 processes ~400–600 FPS, comfortably handling 20 cameras at 15 FPS (300 inference FPS) with headroom.
- **CPU:** 16-core / 32-thread Xeon or EPYC (handles RTSP H.264/H.265 decoding via NVDEC + CPU fallback, ByteTrack Kalman updates, and FFmpeg clip muxing).
- **RAM:** 64 GB ECC RAM (covers decoded frame ring buffers: ~20 cameras x 5s x 15 FPS x ~6 MB raw = ~9 GB + model/OS overhead).
- **Storage:** 2 TB NVMe SSD per site for 7-day local rolling buffer / offline store-and-forward queue.
- **Central Cloud:** Managed Kubernetes (EKS/GKE) with stateless FastAPI services, Managed PostgreSQL, Redis for pub/sub, and S3 with lifecycle rules.

### Current Implementation vs. Production
- **Implemented:** Per-camera ingestion threads with bounded queues, shared `YOLODetector` (CPU default, optional `DEVICE=cuda:0`), independent `ByteTrackTracker` and `RulesEngine` per camera, SQLite persistence.
- **Production Upgrade:** Replace single-process threading with DeepStream / GStreamer + TensorRT batched inference, Redis/Kafka event bus, and PostgreSQL + S3.

---

## Q2. Handling Stream Disconnects, Camera Clock Drift, and Night/IR Footage

### 1. Stream Disconnects
- **Implemented:** `RTSPStreamReader` uses `cv2.CAP_FFMPEG` with `CAP_PROP_BUFFERSIZE=1`, detects failed opens and `ret == False` read interruptions, and reconnects with **exponential backoff** (`1s -> 2s -> 4s ... -> 30s` max) while updating `HealthRegistry` (`reconnecting`, `reconnect_count`, `error_message`) without crashing other camera workers.
- **Production Upgrade:** Add TCP/RTSP-over-TCP transport enforcement (`rtsp_transport=tcp`), watchdog timers around `cap.read()` (since OpenCV FFmpeg calls can block if a socket half-opens), and alerting if `reconnect_count` exceeds a threshold in 5 minutes.

### 2. Camera Clock Drift
- **Implemented:** Frames are timestamped on ingestion using the analytics host's UTC clock (`datetime.now(timezone.utc)`), ensuring consistent ordering across cameras.
- **Production Upgrade:** Enforce **NTP synchronization** across all IP cameras and edge nodes (drift < 50 ms), parse **RTCP Sender Reports / SEI timestamps** when exact shutter-time correlation is required, and store both `camera_timestamp` and `ingest_timestamp`.

### 3. Night / IR Footage
- **Problem:** Standard COCO-pretrained YOLO models are trained predominantly on RGB daytime imagery; monochrome/IR footage, headlights/bloom, and motion blur degrade recall and increase false positives.
- **Production Strategy:**
  - Fine-tune YOLO on domain-specific **IR/low-light datasets** (e.g., FLIR ADAS / LLVIP / site-captured night clips) alongside daytime data.
  - Apply lightweight **CLAHE / gamma normalization** only when frame luminance drops below a threshold (avoiding washout in bright scenes).
  - Use **time-of-day adaptive confidence thresholds** and stricter track-stability (`MIN_TRACK_HITS`) at night to suppress IR insect/rain reflections.

---

## Q3. Reducing 500 False Alarms/Night Without Missing Real Intrusions

1. **Track Stability & Minimum Hit Count (`MIN_TRACK_HITS` — Implemented):** Ignore single-frame detection flickers; require an object to be tracked across N consecutive frames before evaluating rules.
2. **Minimum Bounding-Box Area (`MIN_BOX_AREA` — Implemented):** Filter out tiny distant/noisy detections (e.g., insects, blowing leaves, shadows < 400 px²).
3. **Ground-Plane Anchor (`bottom_center` — Implemented):** Use the bounding box's bottom-center (foot point) rather than the box center for polygon/line tests, preventing tall objects outside a fence from triggering inside-zone alerts due to perspective lean.
4. **Cooldowns & State-Machine Deduplication (`ZoneIntrusionRule`, `LineCrossingRule`, `LoiteringRule` — Implemented):** Alert once on entry, debounce line oscillations, and suppress repeated alerts while a person remains inside.
5. **Time-Window Scheduling (`TimeWindowConfig` — Implemented):** Enforce strict intrusion rules only during after-hours (e.g., `22:00–06:00`).
6. **Production Additions:**
   - **Static-Object / Motion Gating:** Background subtraction (MOG2) or optical-flow check to ignore stationary false detections (e.g., a parked scooter or tree branch misclassified as a person).
   - **Secondary Verification (Cascade):** On an intrusion trigger, run a heavier/higher-resolution classifier or VLM verification step on the cropped ROI before paging guards.
   - **Dwell + Trajectory Filtering:** Require `dwell >= 1–2s` or net displacement inside the zone rather than instantaneous boundary touch.

---

## Q4. Measuring Accuracy of Both the Tracker and the Events

### 1. Tracker Accuracy (Multi-Object Tracking)
Evaluate on annotated ground-truth sequences (e.g., MOT17/MOT20 or labeled site clips) using standard MOT metrics:
- **MOTA (Multi-Object Tracking Accuracy):** Penalizes false positives, false negatives (misses), and ID switches.
- **IDF1 (ID F1 Score):** Measures how consistently the tracker preserves the same `track_id` over an object's entire lifetime (critical for loitering!).
- **HOTA (Higher Order Tracking Accuracy):** Balances detection accuracy and association accuracy across IoU thresholds.
- **ID Switches (IDSW) & Frag (Fragmentation):** Directly impacts duplicate intrusion/line-crossing counts.

### 2. Event-Level Accuracy (Business / Security KPIs)
Compare generated `EventRecord`s against human-labeled ground-truth event intervals (with a ±2s timestamp tolerance):
- **Precision = TP / (TP + FP):** Measures guard alert fatigue (false alarm rate).
- **Recall = TP / (TP + FN):** Measures missed intrusions/crossings (security risk).
- **False Alarms per Camera-Hour (FA/cam-hr):** Operational metric for night-shift viability.
- **Line-Crossing Count Error (MAE / MAPE):** `|predicted_in - true_in|` and `|predicted_out - true_out|`.
- **Loitering Dwell-Time Error:** Mean absolute error between predicted and actual dwell seconds.
- **Continuous Feedback Loop:** Log operator "Confirm / False Alarm" feedback in the dashboard to build a hard-negative fine-tuning dataset.

---

## Q5. Privacy & Data-Retention Measures

1. **Face & License Plate Blurring:**
   - Run a lightweight face/plate detector (or pose keypoints head-box) on frames **before** saving snapshots, clips, or streaming to non-admin dashboards; apply Gaussian blur (`cv2.GaussianBlur`) to PII regions.
   - Store **unblurred** originals only in an encrypted, audit-logged vault accessible exclusively to authorized security investigators.
2. **Data Retention & Automated Purging:**
   - Configurable TTL per data class: e.g., **raw continuous ring buffers** strictly in-memory (0-day disk retention); **routine event snapshots/clips** auto-purged after **14–30 days**; **confirmed incident clips** placed on legal hold (90–180 days).
   - Scheduled cron/background job deleting expired SQLite/PostgreSQL rows and corresponding S3/disk files.
3. **Access Control & Security:**
   - **RBAC + JWT/OIDC Authentication:** Separate roles (`viewer`, `operator`, `admin`, `auditor`); operators see blurred feeds, admins manage camera rules.
   - **TLS Everywhere:** HTTPS for REST API/dashboard, RTSPS/SRTP or VPN tunnels for camera-to-edge streams.
   - **Immutable Audit Logs:** Record every API access, config change, clip download, and unblur request with user ID and timestamp.
