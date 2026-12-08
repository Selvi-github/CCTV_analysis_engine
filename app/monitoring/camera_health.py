"""Camera health monitoring registry and status models."""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from typing import Dict, List, Optional

from pydantic import BaseModel


class CameraHealth(BaseModel):
    """Health snapshot for an individual camera worker."""

    camera_id: str
    name: Optional[str] = None
    source_type: str
    source_uri: str
    status: str = "initializing"  # initializing, connected, reconnecting, disconnected, completed, error, stopped
    processing_status: str = "idle"  # idle, processing, completed, stopped, error
    fps: float = 0.0
    source_fps: float = 0.0
    resolution: Optional[str] = None
    last_frame_timestamp: Optional[str] = None
    frames_read: int = 0
    frames_processed: int = 0
    dropped_frames: int = 0
    queue_size: int = 0
    reconnect_count: int = 0
    line_in_count: int = 0
    line_out_count: int = 0
    error_message: Optional[str] = None
    updated_at: str = ""


class HealthRegistry:
    """Thread-safe registry tracking health metrics across all cameras."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cameras: Dict[str, CameraHealth] = {}

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    def register(
        self,
        camera_id: str,
        source_type: str,
        source_uri: str,
        name: Optional[str] = None,
    ) -> None:
        with self._lock:
            self._cameras[camera_id] = CameraHealth(
                camera_id=camera_id,
                name=name,
                source_type=source_type,
                source_uri=source_uri,
                status="initializing",
                processing_status="idle",
                updated_at=self._now_iso(),
            )

    def unregister(self, camera_id: str) -> None:
        with self._lock:
            self._cameras.pop(camera_id, None)

    def update(
        self,
        camera_id: str,
        *,
        status: Optional[str] = None,
        processing_status: Optional[str] = None,
        fps: Optional[float] = None,
        source_fps: Optional[float] = None,
        resolution: Optional[str] = None,
        last_frame_timestamp: Optional[str] = None,
        frames_read: Optional[int] = None,
        frames_processed: Optional[int] = None,
        dropped_frames: Optional[int] = None,
        queue_size: Optional[int] = None,
        reconnect_count: Optional[int] = None,
        line_in_count: Optional[int] = None,
        line_out_count: Optional[int] = None,
        error_message: Optional[str] = None,
        clear_error: bool = False,
    ) -> None:
        with self._lock:
            cam = self._cameras.get(camera_id)
            if cam is None:
                return
            if status is not None:
                cam.status = status
            if processing_status is not None:
                cam.processing_status = processing_status
            if fps is not None:
                cam.fps = round(fps, 2)
            if source_fps is not None:
                cam.source_fps = round(source_fps, 2)
            if resolution is not None:
                cam.resolution = resolution
            if last_frame_timestamp is not None:
                cam.last_frame_timestamp = last_frame_timestamp
            if frames_read is not None:
                cam.frames_read = frames_read
            if frames_processed is not None:
                cam.frames_processed = frames_processed
            if dropped_frames is not None:
                cam.dropped_frames = dropped_frames
            if queue_size is not None:
                cam.queue_size = queue_size
            if reconnect_count is not None:
                cam.reconnect_count = reconnect_count
            if line_in_count is not None:
                cam.line_in_count = line_in_count
            if line_out_count is not None:
                cam.line_out_count = line_out_count
            if clear_error:
                cam.error_message = None
            elif error_message is not None:
                cam.error_message = error_message
            cam.updated_at = self._now_iso()

    def get(self, camera_id: str) -> Optional[CameraHealth]:
        with self._lock:
            cam = self._cameras.get(camera_id)
            return cam.model_copy() if cam else None

    def list_all(self) -> List[CameraHealth]:
        with self._lock:
            return [cam.model_copy() for cam in self._cameras.values()]
