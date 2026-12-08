"""Tests for camera-specific line crossing, IN/OUT continuity, dashboard controls, and health counters."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.core.config import load_camera_configs
from app.main import create_app
from app.rules.line_crossing import LineCrossingRule
from app.tracking.bytetrack_tracker import ByteTrackTracker, TrackedObject
from app.detection.yolo_detector import Detection


def test_configured_demo_cameras_have_distinct_lines():
    cams = {c.camera_id: c for c in load_camera_configs("configs/cameras.yaml")}
    assert {"camera_01", "camera_02", "camera_03"}.issubset(cams.keys())
    assert cams["camera_02"].rules.line_crossing.start_point == (20, 330)
    assert cams["camera_02"].rules.line_crossing.end_point == (748, 330)
    assert cams["camera_03"].rules.line_crossing.start_point == (20, 300)
    assert cams["camera_03"].rules.line_crossing.end_point == (748, 300)


def test_track_continuity_across_in_and_out_line_crossing():
    cams = {c.camera_id: c for c in load_camera_configs("configs/cameras.yaml")}
    rule = LineCrossingRule(cams["camera_02"].rules.line_crossing, min_track_hits=2)
    tracker = ByteTrackTracker()
    frame = np.zeros((432, 768, 3), dtype=np.uint8)
    t0 = datetime(2026, 12, 8, 3, 0, 0, tzinfo=timezone.utc)

    # Walk upward across y=330 (from y=410 -> y=270): should count 1 IN and maintain 1 track_id
    track_ids = set()
    for i, y in enumerate([410, 380, 350, 310, 270]):
        ts = t0 + timedelta(seconds=i * 0.5)
        det = Detection("person", 0, 0.9, (300, y - 80, 340, y), ts)
        tracks = tracker.update([det], frame=frame, timestamp=ts)
        for tr in tracks:
            track_ids.add(tr.track_id)
        rule.evaluate(tracks)

    assert len(track_ids) == 1
    assert rule.in_count == 1
    assert rule.out_count == 0

    # Pause briefly at y=270 (turnaround), then walk downward at realistic ~15px/frame across y=330
    for i, y in enumerate([270, 270, 275, 285, 300, 315, 335, 355, 375, 395]):
        ts = t0 + timedelta(seconds=6.0 + i * 0.5)
        det = Detection("person", 0, 0.9, (300, y - 80, 340, y), ts)
        tracks = tracker.update([det], frame=frame, timestamp=ts)
        rule.evaluate(tracks)

    assert rule.in_count == 1
    assert rule.out_count == 1


def test_no_count_without_actual_line_crossing():
    cams = {c.camera_id: c for c in load_camera_configs("configs/cameras.yaml")}
    rule = LineCrossingRule(cams["camera_03"].rules.line_crossing, min_track_hits=2)
    t0 = datetime(2026, 12, 8, 3, 0, 0, tzinfo=timezone.utc)

    # Person visible on one side of line (y=200..260, never crossing y=300)
    for i, y in enumerate([200, 220, 240, 260, 245]):
        prev_y = 200 if i == 0 else [200, 220, 240, 260, 245][i - 1]
        tr = TrackedObject(
            track_id=1,
            class_name="person",
            class_id=0,
            confidence=0.9,
            bbox=(400, y - 60, 440, y),
            timestamp=t0 + timedelta(seconds=i),
            position=(420, y),
            previous_position=(420, prev_y) if i > 0 else None,
            hits=i + 1,
        )
        rule.evaluate([tr])

    assert rule.in_count == 0
    assert rule.out_count == 0


def test_dashboard_controls_labels_and_health_counters(tmp_path: Path):
    app = create_app(
        database_url=f"sqlite:///{tmp_path / 'ui.db'}",
        auto_start_cameras=False,
    )
    with TestClient(app) as client:
        html = client.get("/dashboard/index.html").text
        assert "CCTV Analytics Platform" in html
        assert "Intelligent Multi-Camera Monitoring" in html
        assert "toggleMaximize" in html
        assert "toggleFullscreen" in html
        assert "toggleDetails" in html
        assert "restartCamera" in html
        assert "PRERECORDED VIDEO" in html
        assert "LIVE RTSP" in html
        assert "UPLOADED VIDEO" in html
        assert "Technical API Reference" not in html

        # Register camera and verify health counters reflect backend registry
        res = client.post(
            "/cameras",
            json={
                "camera_id": "cam_ui_1",
                "name": "UI Test Cam",
                "enabled": False,
                "source": {"type": "file", "uri": "videos/people_detection.mp4"},
            },
        )
        assert res.status_code == 201
        app.state.engine.health_registry.update(
            "cam_ui_1",
            source_fps=12.0,
            fps=2.1,
            dropped_frames=14,
            queue_size=5,
            line_in_count=4,
            line_out_count=1,
        )
        h = client.get("/cameras/cam_ui_1/health").json()
        assert h["source_fps"] == 12.0
        assert h["fps"] == 2.1
        assert h["dropped_frames"] == 14
        assert h["line_in_count"] == 4
        assert h["line_out_count"] == 1
