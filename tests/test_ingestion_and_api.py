"""Tests for video file handling, RTSP reconnection, and FastAPI REST endpoints."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.ingestion.rtsp_stream import RTSPStreamReader
from app.ingestion.video_file import VideoFileError, VideoFileReader
from app.main import create_app


def test_video_file_invalid_path():
    reader = VideoFileReader("videos/non_existent_video.mp4")
    with pytest.raises(VideoFileError):
        reader.open()


def test_video_file_valid_read_and_release(tmp_path: Path):
    vid_path = tmp_path / "tiny.mp4"
    writer = cv2.VideoWriter(
        str(vid_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (160, 120),
    )
    for i in range(5):
        frame = np.full((120, 160, 3), i * 40, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    reader = VideoFileReader(str(vid_path))
    frames = list(reader.frames())
    assert len(frames) == 5


class _FakeCapture:
    def __init__(self, opened: bool, frames_to_return: int = 0) -> None:
        self._opened = opened
        self._remaining = frames_to_return
        self.released = False

    def isOpened(self) -> bool:
        return self._opened

    def get(self, prop_id: int) -> float:
        return 25.0

    def read(self):
        if self._remaining > 0:
            self._remaining -= 1
            return True, np.zeros((100, 100, 3), dtype=np.uint8)
        return False, None

    def release(self) -> None:
        self.released = True


def test_rtsp_reconnection_exponential_backoff():
    sleep_calls: list[float] = []
    attempts = {"count": 0}

    def fake_factory(_uri: str):
        attempts["count"] += 1
        # Fail first 2 connection attempts, succeed on 3rd with 1 frame
        if attempts["count"] < 3:
            return _FakeCapture(opened=False)
        return _FakeCapture(opened=True, frames_to_return=1)

    reader = RTSPStreamReader(
        uri="rtsp://mock/stream",
        initial_delay=1.0,
        max_delay=8.0,
        backoff_factor=2.0,
        max_retries=5,
        capture_factory=fake_factory,
        sleep_fn=sleep_calls.append,
    )

    ok, frame = reader.read_frame()
    assert ok is True
    assert frame is not None
    assert reader.reconnect_count == 2
    assert sleep_calls == [1.0, 2.0]
    reader.release()


def test_api_cameras_events_and_health(tmp_path: Path):
    db_path = tmp_path / "api_test.db"
    app = create_app(
        database_url=f"sqlite:///{db_path}",
        auto_start_cameras=False,
    )

    with TestClient(app) as client:
        # 1. Add camera
        resp = client.post(
            "/cameras",
            json={
                "camera_id": "cam_test_01",
                "name": "Test Cam",
                "enabled": False,
                "source": {"type": "file", "uri": "videos/sample.mp4"},
            },
        )
        assert resp.status_code == 201
        assert resp.json()["camera"]["camera_id"] == "cam_test_01"

        # 2. List & get camera
        assert len(client.get("/cameras").json()) == 1
        assert client.get("/cameras/cam_test_01").status_code == 200
        assert client.get("/cameras/unknown").status_code == 404

        # 3. Health endpoints
        h_all = client.get("/health").json()
        assert h_all["total_cameras"] == 1
        h_cam = client.get("/cameras/cam_test_01/health")
        assert h_cam.status_code == 200
        assert h_cam.json()["camera_id"] == "cam_test_01"

        # 4. Seed events directly via repository and test filtering + pagination + export
        repo = app.state.engine.repository
        t0 = datetime(2026, 12, 7, 20, 0, 0, tzinfo=timezone.utc)
        repo.create_event(
            event_id="evt_t1",
            camera_id="cam_test_01",
            event_type="ZONE_INTRUSION",
            track_id=1,
            object_class="person",
            timestamp=t0,
            zone_or_line="zone_a",
            confidence=0.91,
            bbox=[10, 10, 50, 90],
        )
        repo.create_event(
            event_id="evt_t2",
            camera_id="cam_test_02",
            event_type="LINE_CROSSING",
            track_id=2,
            object_class="car",
            timestamp=t0 + timedelta(minutes=5),
            zone_or_line="line_b",
            confidence=0.88,
            bbox=[100, 100, 220, 190],
        )

        res_all = client.get("/events").json()
        assert res_all["total"] == 2

        res_cam = client.get("/events", params={"camera_id": "cam_test_01"}).json()
        assert res_cam["total"] == 1
        assert res_cam["events"][0]["event_id"] == "evt_t1"

        res_type = client.get("/events", params={"event_type": "LINE_CROSSING"}).json()
        assert res_type["total"] == 1
        assert res_type["events"][0]["event_id"] == "evt_t2"

        res_time = client.get(
            "/events",
            params={"start_time": (t0 + timedelta(minutes=1)).isoformat()},
        ).json()
        assert res_time["total"] == 1

        res_page = client.get("/events", params={"limit": 1, "offset": 1}).json()
        assert res_page["total"] == 2
        assert len(res_page["events"]) == 1

        export_res = client.get("/events/export")
        assert export_res.status_code == 200
        assert len(export_res.json()) == 2

        # 5. Delete camera
        del_res = client.delete("/cameras/cam_test_01")
        assert del_res.status_code == 200
        assert client.get("/cameras/cam_test_01").status_code == 404
