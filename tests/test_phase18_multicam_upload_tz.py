"""Tests for UTC->IST timestamps, video upload security, event detail API, and multi-camera isolation."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.core.config import CameraConfig
from app.database.models import create_db_session_factory
from app.database.repository import AnalyticsRepository
from app.events.clip_recorder import ClipRecorder
from app.main import create_app


def _make_sample_mp4(path: Path, num_frames: int = 10) -> None:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (160, 120),
    )
    for i in range(num_frames):
        writer.write(np.full((120, 160, 3), (i * 20) % 255, dtype=np.uint8))
    writer.release()


def test_sqlite_utc_roundtrip_and_ist_conversion(tmp_path: Path):
    sf = create_db_session_factory(f"sqlite:///{tmp_path / 'tz.db'}")
    repo = AnalyticsRepository(sf)
    utc_dt = datetime(2026, 12, 8, 2, 49, 0, tzinfo=timezone.utc)
    repo.create_event(
        event_id="evt_tz_1",
        camera_id="cam_tz",
        event_type="ZONE_INTRUSION",
        track_id=1,
        object_class="person",
        timestamp=utc_dt,
        zone_or_line="z1",
        confidence=0.9,
        bbox=[10, 10, 50, 90],
    )
    fetched = repo.get_event("evt_tz_1")
    assert fetched is not None
    assert fetched.timestamp.endswith("+00:00")
    ist_dt = datetime.fromisoformat(fetched.timestamp).astimezone(ZoneInfo("Asia/Kolkata"))
    assert ist_dt.hour == 8 and ist_dt.minute == 19  # 02:49 UTC == 08:19 IST


def test_event_detail_and_filtered_stats_api(tmp_path: Path):
    app = create_app(
        database_url=f"sqlite:///{tmp_path / 'api2.db'}",
        auto_start_cameras=False,
    )
    with TestClient(app) as client:
        repo = app.state.engine.repository
        t0 = datetime(2026, 12, 8, 3, 0, 0, tzinfo=timezone.utc)
        repo.create_event(
            event_id="evt_s1",
            camera_id="cam_1",
            event_type="ZONE_INTRUSION",
            track_id=1,
            object_class="person",
            timestamp=t0,
            zone_or_line="z1",
            confidence=0.9,
            bbox=[1, 2, 3, 4],
        )
        repo.create_event(
            event_id="evt_s2",
            camera_id="cam_2",
            event_type="LINE_CROSSING",
            track_id=2,
            object_class="car",
            timestamp=t0 + timedelta(minutes=10),
            zone_or_line="l1",
            confidence=0.85,
            bbox=[5, 6, 7, 8],
        )

        assert client.get("/events/evt_s1").status_code == 200
        assert client.get("/events/evt_missing").status_code == 404

        st_cam1 = client.get("/events/stats", params={"camera_id": "cam_1"}).json()
        assert st_cam1["total"] == 1
        assert st_cam1["ZONE_INTRUSION"] == 1
        assert st_cam1["LINE_CROSSING"] == 0


def test_upload_video_endpoint_validation_and_creation(tmp_path: Path):
    app = create_app(
        database_url=f"sqlite:///{tmp_path / 'upload.db'}",
        auto_start_cameras=False,
    )
    valid_mp4 = tmp_path / "test_vid.mp4"
    _make_sample_mp4(valid_mp4, num_frames=12)

    with TestClient(app) as client:
        # 1. Reject invalid extension
        bad_ext = client.post(
            "/cameras/upload",
            data={"camera_name": "Bad Ext"},
            files={"file": ("evil.txt", b"hello", "text/plain")},
        )
        assert bad_ext.status_code == 400

        # 2. Reject corrupt mp4
        bad_vid = client.post(
            "/cameras/upload",
            data={"camera_name": "Corrupt MP4"},
            files={"file": ("corrupt.mp4", b"not a real video", "video/mp4")},
        )
        assert bad_vid.status_code == 400

        # 3. Valid upload with path-traversal filename -> safely renamed & started
        with valid_mp4.open("rb") as f:
            ok_res = client.post(
                "/cameras/upload",
                data={"camera_name": "Uploaded Gate", "camera_id": "cam_up_01", "loop_file": "false"},
                files={"file": ("../../etc/passwd.mp4", f, "video/mp4")},
            )
        assert ok_res.status_code == 201
        cam_data = ok_res.json()["camera"]
        stored_uri = Path(cam_data["source"]["uri"])
        assert ".." not in str(stored_uri)
        assert stored_uri.parent.as_posix() == "videos/uploads"
        assert stored_uri.exists()

        # Clean up camera and uploaded test file
        assert client.delete("/cameras/cam_up_01").status_code == 200
        stored_uri.unlink(missing_ok=True)


def test_multi_camera_worker_isolation(tmp_path: Path):
    vid1 = tmp_path / "v1.mp4"
    vid2 = tmp_path / "v2.mp4"
    _make_sample_mp4(vid1, num_frames=30)
    _make_sample_mp4(vid2, num_frames=30)

    app = create_app(
        database_url=f"sqlite:///{tmp_path / 'multi.db'}",
        auto_start_cameras=False,
    )
    with TestClient(app) as client:
        for cid, uri in [("mc_1", str(vid1)), ("mc_2", str(vid2)), ("mc_bad", "videos/does_not_exist.mp4")]:
            res = client.post(
                "/cameras",
                json={
                    "camera_id": cid,
                    "name": cid,
                    "enabled": True,
                    "source": {"type": "file", "uri": uri, "loop_file": True},
                },
            )
            assert res.status_code == 201

        # Remove mc_1 -> mc_2 remains intact
        assert client.delete("/cameras/mc_1").status_code == 200
        cams = client.get("/cameras").json()
        remaining_ids = {c["camera_id"] for c in cams}
        assert remaining_ids == {"mc_2", "mc_bad"}


def test_overlapping_clips_across_cameras(tmp_path: Path):
    recorder = ClipRecorder(clips_dir=tmp_path / "clips", pre_seconds=2.0, post_seconds=4.0, buffer_fps=10)
    f_a = np.full((120, 160, 3), 50, dtype=np.uint8)
    f_b = np.full((120, 160, 3), 200, dtype=np.uint8)
    done = []

    for i in range(20):
        recorder.push_frame("cam_A", f_a, frame_ts=i * 0.1)
        recorder.push_frame("cam_B", f_b, frame_ts=i * 0.1)

    recorder.trigger_clip("cam_A", "evt_A", trigger_ts=2.0, on_complete=lambda e, p, s: done.append((e, p, s)))
    recorder.trigger_clip("cam_B", "evt_B", trigger_ts=2.0, on_complete=lambda e, p, s: done.append((e, p, s)))

    for i in range(20, 70):
        recorder.push_frame("cam_A", f_a, frame_ts=i * 0.1)
        recorder.push_frame("cam_B", f_b, frame_ts=i * 0.1)

    import time
    for _ in range(40):
        if len(done) == 2:
            break
        time.sleep(0.1)

    assert len(done) == 2
    assert all(st == "COMPLETED" and p is not None for _, p, st in done)
