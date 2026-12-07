"""Tests for YOLO detection handling, ByteTrack ID continuity, clip duration, and re-entry."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np

from app.core.config import ZoneIntrusionRuleConfig
from app.detection.yolo_detector import Detection, YOLODetector, draw_detections
from app.events.clip_recorder import ClipRecorder
from app.rules.zone_intrusion import ZoneIntrusionRule
from app.tracking.bytetrack_tracker import ByteTrackTracker, TrackedObject


def test_yolo_detector_empty_and_draw():
    detector = YOLODetector(model_path="yolov8n.pt", device="cpu")
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    dets = detector.detect(blank)
    assert isinstance(dets, list)
    assert dets == []

    # Verify draw_detections handles overlapping boxes without crashing
    t = datetime.now(timezone.utc)
    items = [
        TrackedObject(
            track_id=1,
            class_name="person",
            class_id=0,
            confidence=0.92,
            bbox=(50, 30, 110, 180),
            timestamp=t,
            position=(80, 180),
        ),
        TrackedObject(
            track_id=2,
            class_name="person",
            class_id=0,
            confidence=0.88,
            bbox=(55, 35, 115, 185),
            timestamp=t,
            position=(85, 185),
        ),
    ]
    annotated = draw_detections(blank, items)
    assert annotated.shape == blank.shape


def test_bytetrack_id_continuity_across_frames():
    tracker = ByteTrackTracker()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    t0 = datetime(2026, 12, 7, 12, 0, 0, tzinfo=timezone.utc)

    track_ids = []
    for i in range(6):
        x1 = 100 + i * 8
        det = Detection(
            class_name="person",
            class_id=0,
            confidence=0.9,
            bbox=(x1, 100, x1 + 50, 240),
            timestamp=t0 + timedelta(milliseconds=100 * i),
        )
        tracks = tracker.update([det], frame=frame, timestamp=det.timestamp)
        if tracks:
            track_ids.append(tracks[0].track_id)

    assert len(track_ids) >= 4
    assert len(set(track_ids)) == 1  # Same persistent track_id across frames


def test_zone_intrusion_reentry_after_exit():
    cfg = ZoneIntrusionRuleConfig(
        enabled=True,
        name="restricted_zone",
        polygon=[(100, 100), (300, 100), (300, 300), (100, 300)],
        cooldown_seconds=1.0,
    )
    rule = ZoneIntrusionRule(cfg, min_track_hits=2)
    t0 = datetime(2026, 12, 7, 22, 0, 0, tzinfo=timezone.utc)

    def mk(pos, dt_sec):
        return TrackedObject(
            track_id=5,
            class_name="person",
            class_id=0,
            confidence=0.9,
            bbox=(pos[0] - 10, pos[1] - 40, pos[0] + 10, pos[1]),
            timestamp=t0 + timedelta(seconds=dt_sec),
            position=pos,
            hits=3,
        )

    assert len(rule.evaluate([mk((200, 200), 0)])) == 1  # 1st entry
    assert len(rule.evaluate([mk((210, 210), 1)])) == 0  # stays inside
    assert len(rule.evaluate([mk((20, 20), 2)])) == 0    # exits
    assert len(rule.evaluate([mk((200, 200), 4)])) == 1  # re-entry triggers new event


def test_clip_recorder_creates_5_to_10_second_clip(tmp_path: Path):
    recorder = ClipRecorder(
        clips_dir=tmp_path / "clips",
        pre_seconds=2.0,
        post_seconds=4.0,
        buffer_fps=10,
    )
    saved: list[tuple[str, str]] = []
    frame = np.zeros((120, 160, 3), dtype=np.uint8)

    # Push 20 pre-event frames (2s @ 10fps)
    for i in range(20):
        recorder.push_frame("cam_clip", frame, frame_ts=i * 0.1)

    recorder.trigger_clip(
        camera_id="cam_clip",
        event_id="evt_clip_01",
        fps=10.0,
        trigger_ts=2.0,
        on_complete=lambda eid, path, st: saved.append((eid, path, st)),
    )

    # Push 50 post-event frames (5s @ 10fps)
    for i in range(20, 70):
        recorder.push_frame("cam_clip", frame, frame_ts=i * 0.1)

    recorder.flush_camera("cam_clip")
    # Wait briefly for async writer if spawned
    import time
    for _ in range(30):
        if saved:
            break
        time.sleep(0.1)

    assert len(saved) == 1
    assert saved[0][2] == "COMPLETED"
    clip_path = Path(saved[0][1])
    assert clip_path.exists()

    cap = cv2.VideoCapture(str(clip_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()

    duration = frame_count / fps if fps > 0 else 0.0
    assert 5.0 <= duration <= 10.0
