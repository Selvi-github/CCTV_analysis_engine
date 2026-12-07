"""Tests for YAML/JSON config validation, SQLite event persistence, and snapshots."""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from app.core.config import load_camera_configs, validate_camera_config
from app.database.models import create_db_session_factory
from app.database.repository import AnalyticsRepository
from app.events.clip_recorder import ClipRecorder
from app.events.event_manager import EventManager
from app.rules.geometry import RuleTrigger


def test_load_yaml_and_json_configs(tmp_path: Path):
    yaml_file = tmp_path / "cams.yaml"
    yaml_file.write_text(
        """
cameras:
  - camera_id: cam_a
    source:
      type: file
      uri: videos/sample.mp4
    rules:
      zone_intrusion:
        enabled: true
        polygon: [[0, 0], [100, 0], [100, 100]]
""",
        encoding="utf-8",
    )
    cams = load_camera_configs(yaml_file)
    assert len(cams) == 1
    assert cams[0].camera_id == "cam_a"
    assert cams[0].rules.zone_intrusion is not None

    json_file = tmp_path / "cams.json"
    json_file.write_text(
        json.dumps(
            {
                "camera_id": "cam_b",
                "source": {"type": "rtsp", "uri": "rtsp://127.0.0.1:8554/test"},
            }
        ),
        encoding="utf-8",
    )
    cams_json = load_camera_configs(json_file)
    assert len(cams_json) == 1
    assert cams_json[0].camera_id == "cam_b"


def test_invalid_rule_config_raises():
    with pytest.raises(ValidationError):
        validate_camera_config(
            {
                "camera_id": "bad_cam",
                "source": {"type": "file", "uri": "a.mp4"},
                "rules": {
                    "zone_intrusion": {
                        "enabled": True,
                        "polygon": [[0, 0], [10, 10]],  # < 3 points
                    }
                },
            }
        )


def test_event_creation_snapshot_and_json_export(tmp_path: Path):
    db_path = tmp_path / "test.db"
    session_factory = create_db_session_factory(f"sqlite:///{db_path}")
    repo = AnalyticsRepository(session_factory)
    clip_rec = ClipRecorder(clips_dir=tmp_path / "clips")
    mgr = EventManager(
        repository=repo,
        clip_recorder=clip_rec,
        snapshots_dir=tmp_path / "snapshots",
        dedup_window_seconds=2.0,
    )

    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    ts = datetime(2026, 12, 7, 22, 15, 0, tzinfo=timezone.utc)
    trigger = RuleTrigger(
        event_type="ZONE_INTRUSION",
        track_id=12,
        object_class="person",
        timestamp=ts,
        zone_or_line="restricted_zone",
        confidence=0.94,
        bbox=(50, 40, 120, 200),
    )

    evt = mgr.handle_trigger("camera_01", trigger, frame, stream_fps=15.0)
    assert evt is not None
    assert evt.camera_id == "camera_01"
    assert evt.event_type == "ZONE_INTRUSION"
    assert evt.track_id == 12
    assert evt.object_class == "person"
    assert evt.zone_or_line == "restricted_zone"
    assert evt.snapshot_path is not None
    assert Path(evt.snapshot_path).exists()

    # Duplicate trigger within dedup window is suppressed
    dup = mgr.handle_trigger("camera_01", trigger, frame, stream_fps=15.0)
    assert dup is None

    export_file = tmp_path / "events.json"
    exported = repo.export_events_json(export_file)
    assert len(exported) == 1
    assert exported[0]["event_id"] == evt.event_id
