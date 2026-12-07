"""Comprehensive Phase 12 tests: isolation, edge cases, clip status, RTSP drop, and integration."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.core.config import LineCrossingRuleConfig, redact_rtsp_credentials
from app.detection.yolo_detector import Detection, YOLODetector
from app.events.clip_recorder import ClipRecorder
from app.ingestion.rtsp_stream import RTSPStreamReader
from app.main import create_app
from app.rules.line_crossing import LineCrossingRule
from app.tracking.bytetrack_tracker import ByteTrackTracker, TrackedObject


def test_rtsp_credential_redaction():
    uri = "rtsp://admin:SuperSecret123@192.168.1.50:554/stream1"
    safe = redact_rtsp_credentials(uri)
    assert "SuperSecret123" not in safe
    assert "admin:***@192.168.1.50:554/stream1" in safe


def test_rtsp_connection_failure_max_retries():
    class _ClosedCap:
        def isOpened(self):
            return False

        def release(self):
            pass

    sleeps = []
    reader = RTSPStreamReader(
        uri="rtsp://127.0.0.1:9999/bad",
        initial_delay=0.5,
        max_delay=4.0,
        backoff_factor=2.0,
        max_retries=2,
        capture_factory=lambda _u: _ClosedCap(),
        sleep_fn=sleeps.append,
    )
    assert reader.connect() is False
    assert reader.reconnect_count == 2
    assert sleeps == [0.5, 1.0]


def test_rtsp_disconnect_mid_stream_and_recovery():
    class _StreamCap:
        def __init__(self, frames_before_drop: int):
            self._rem = frames_before_drop

        def isOpened(self):
            return True

        def get(self, _prop):
            return 25.0

        def read(self):
            if self._rem > 0:
                self._rem -= 1
                return True, np.zeros((64, 64, 3), dtype=np.uint8)
            return False, None

        def release(self):
            pass

    caps = [_StreamCap(1), _StreamCap(2)]
    idx = {"i": 0}

    def factory(_u):
        c = caps[min(idx["i"], len(caps) - 1)]
        idx["i"] += 1
        return c

    reader = RTSPStreamReader(
        uri="rtsp://mock/live",
        initial_delay=0.1,
        max_retries=3,
        capture_factory=factory,
        sleep_fn=lambda _d: None,
    )
    ok1, f1 = reader.read_frame()
    assert ok1 and f1 is not None
    # Next read drops and triggers reconnect to caps[1]
    ok2, f2 = reader.read_frame()
    assert ok2 and f2 is not None
    assert reader.reconnect_count == 1
    reader.release()


def test_per_camera_tracker_isolation_and_reset():
    t_a = ByteTrackTracker()
    t_b = ByteTrackTracker()
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    ts = datetime.now(timezone.utc)

    det_a = Detection("person", 0, 0.9, (20, 20, 60, 120), ts)
    det_b = Detection("car", 2, 0.9, (150, 80, 260, 160), ts)

    res_a = t_a.update([det_a], frame=frame, timestamp=ts)
    res_b = t_b.update([det_b], frame=frame, timestamp=ts)
    assert len(res_a) == 1 and len(res_b) == 1
    assert res_a[0].class_name == "person"
    assert res_b[0].class_name == "car"

    t_a.reset()
    assert t_a._trajectories == {}
    assert t_a._hit_counts == {}


def test_line_crossing_parallel_and_line_touching():
    cfg = LineCrossingRuleConfig(
        enabled=True,
        name="gate",
        start_point=(200, 100),
        end_point=(200, 400),
        cooldown_seconds=2.0,
    )
    rule = LineCrossingRule(cfg, min_track_hits=2)
    t0 = datetime(2026, 12, 7, 12, 0, 0, tzinfo=timezone.utc)

    def mk(pos, prev, dt):
        return TrackedObject(
            track_id=9,
            class_name="person",
            class_id=0,
            confidence=0.9,
            bbox=(pos[0] - 10, pos[1] - 40, pos[0] + 10, pos[1]),
            timestamp=t0 + timedelta(seconds=dt),
            position=pos,
            previous_position=prev,
            hits=3,
        )

    # Moving parallel to the line (x=180) -> no crossing
    assert rule.evaluate([mk((180, 150), (180, 120), 0)]) == []
    assert rule.evaluate([mk((180, 250), (180, 150), 1)]) == []
    # Touching exact line (x=200) -> zero-side ignored until actual crossing
    assert rule.evaluate([mk((200, 250), (180, 250), 2)]) == []
    assert rule.in_count == 0 and rule.out_count == 0


def test_clip_recorder_early_stream_and_incomplete_eof(tmp_path: Path):
    recorder = ClipRecorder(
        clips_dir=tmp_path / "clips",
        pre_seconds=3.0,
        post_seconds=4.0,
        buffer_fps=10,
    )
    frame = np.zeros((120, 160, 3), dtype=np.uint8)

    # 1. Early-stream intrusion (only 0.2s pre-buffer), followed by 6.0s of post-frames
    results_ok = []
    recorder.push_frame("cam_early", frame, frame_ts=0.0)
    recorder.push_frame("cam_early", frame, frame_ts=0.2)
    recorder.trigger_clip(
        "cam_early",
        "evt_early",
        trigger_ts=0.2,
        on_complete=lambda eid, path, st: results_ok.append((eid, path, st)),
    )
    for i in range(1, 31):
        recorder.push_frame("cam_early", frame, frame_ts=0.2 + i * 0.2)  # up to 6.2s

    import time
    for _ in range(30):
        if results_ok:
            break
        time.sleep(0.1)

    assert len(results_ok) == 1
    assert results_ok[0][2] == "COMPLETED"
    assert results_ok[0][1] is not None
    cap = cv2.VideoCapture(results_ok[0][1])
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    assert 5.0 <= dur <= 10.0

    # 2. EOF / disconnect after only 2.0s total -> INCOMPLETE, clip_path is None
    results_inc = []
    recorder.push_frame("cam_eof", frame, frame_ts=10.0)
    recorder.trigger_clip(
        "cam_eof",
        "evt_eof",
        trigger_ts=10.0,
        on_complete=lambda eid, path, st: results_inc.append((eid, path, st)),
    )
    recorder.push_frame("cam_eof", frame, frame_ts=12.0)
    recorder.flush_camera("cam_eof")

    assert len(results_inc) == 1
    assert results_inc[0][1] is None
    assert results_inc[0][2] == "INCOMPLETE"


def test_dashboard_and_restart_api_integration(tmp_path: Path):
    app = create_app(
        database_url=f"sqlite:///{tmp_path / 'dash.db'}",
        auto_start_cameras=False,
    )
    with TestClient(app) as client:
        assert client.get("/dashboard/index.html").status_code == 200
        assert client.get("/events/stats").status_code == 200
        assert client.post(
            "/cameras",
            json={
                "camera_id": "cam_r1",
                "enabled": False,
                "source": {"type": "file", "uri": "videos/sample_cctv.avi"},
            },
        ).status_code == 201
        r_res = client.post("/cameras/cam_r1/restart")
        assert r_res.status_code == 200


def test_sample_video_real_yolo_bytetrack_integration():
    sample = Path("videos/sample_cctv.avi")
    if not sample.exists():
        return
    cap = cv2.VideoCapture(str(sample))
    detector = YOLODetector(model_path="yolov8n.pt", device="cpu")
    tracker = ByteTrackTracker()

    detected_total = 0
    tracked_ids = set()
    for _ in range(10):
        ret, frame = cap.read()
        if not ret:
            break
        dets = detector.detect(frame)
        detected_total += len(dets)
        tracks = tracker.update(dets, frame=frame)
        for tr in tracks:
            tracked_ids.add(tr.track_id)
    cap.release()

    assert detected_total > 0
    assert len(tracked_ids) > 0
