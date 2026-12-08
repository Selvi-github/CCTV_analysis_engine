"""Per-camera ingestion worker with bounded frame queue."""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

import numpy as np

from app.core.config import CameraConfig, redact_rtsp_credentials, settings
from app.core.logging import get_logger
from app.ingestion.rtsp_stream import RTSPStreamReader
from app.ingestion.video_file import VideoFileError, VideoFileReader
from app.monitoring.camera_health import HealthRegistry

logger = get_logger(__name__)


@dataclass
class FramePacket:
    """Container for an ingested video frame and capture metadata."""

    camera_id: str
    frame: np.ndarray
    timestamp: datetime
    frame_index: int
    source_fps: float


class CameraIngestionWorker:
    """Dedicated ingestion thread for a single camera feeding a bounded queue."""

    def __init__(
        self,
        config: CameraConfig,
        health_registry: HealthRegistry,
        queue_size: int = settings.INGESTION_QUEUE_SIZE,
    ) -> None:
        self.config = config
        self.camera_id = config.camera_id
        self.health_registry = health_registry
        self.frame_queue: queue.Queue[FramePacket] = queue.Queue(maxsize=queue_size)

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._reader: Optional[VideoFileReader | RTSPStreamReader] = None
        self.finished = False
        self.dropped_frames = 0

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self.finished = False
        self._thread = threading.Thread(
            target=self._run,
            name=f"ingest-{self.camera_id}",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        if self._reader is not None:
            self._reader.stop()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def _push_frame(self, packet: FramePacket) -> None:
        """Push frame to bounded queue, dropping oldest frame if full."""
        if self.frame_queue.full():
            try:
                self.frame_queue.get_nowait()
                self.dropped_frames += 1
            except queue.Empty:
                pass
        try:
            self.frame_queue.put_nowait(packet)
        except queue.Full:
            self.dropped_frames += 1

    def _run(self) -> None:
        src = self.config.source
        self.health_registry.update(self.camera_id, status="connecting", clear_error=True)

        if src.type == "file":
            self._run_file(src.uri, src.loop_file)
        else:
            self._run_rtsp(src.uri)

        self.finished = True

    def _run_file(self, uri: str, loop_file: bool) -> None:
        reader = VideoFileReader(uri=uri, loop_file=loop_file, throttle_to_fps=True)
        self._reader = reader
        try:
            reader.open()
        except VideoFileError as exc:
            logger.error("Camera %s file open error: %s", self.camera_id, exc)
            self.health_registry.update(
                self.camera_id,
                status="error",
                error_message=str(exc),
            )
            return

        frame_idx = 0
        try:
            self.health_registry.update(self.camera_id, status="connected", clear_error=True)
            while not self._stop_event.is_set():
                ret, frame = reader.read_frame()
                if not ret or frame is None:
                    break
                frame_idx += 1
                now = datetime.now(timezone.utc)
                packet = FramePacket(
                    camera_id=self.camera_id,
                    frame=frame,
                    timestamp=now,
                    frame_index=frame_idx,
                    source_fps=reader.source_fps,
                )
                self._push_frame(packet)
                self.health_registry.update(
                    self.camera_id,
                    source_fps=reader.source_fps,
                    frames_read=frame_idx,
                    dropped_frames=self.dropped_frames,
                    queue_size=self.frame_queue.qsize(),
                    last_frame_timestamp=now.isoformat(),
                )
                # Gentle pacing so file ingestion doesn't starve CPU/inference
                time.sleep(0.005)
        finally:
            reader.release()
            final_status = "stopped" if self._stop_event.is_set() else "completed"
            self.health_registry.update(self.camera_id, status=final_status)
            logger.info("File ingestion finished for %s (%d frames)", self.camera_id, frame_idx)

    def _run_rtsp(self, uri: str) -> None:
        def on_reconnect(count: int, delay: float, reason: str) -> None:
            self.health_registry.update(
                self.camera_id,
                status="reconnecting",
                reconnect_count=count,
                error_message=reason,
            )

        reader = RTSPStreamReader(
            uri=uri,
            initial_delay=settings.RTSP_RECONNECT_INITIAL_DELAY,
            max_delay=settings.RTSP_RECONNECT_MAX_DELAY,
            backoff_factor=settings.RTSP_RECONNECT_BACKOFF_FACTOR,
            on_reconnect=on_reconnect,
        )
        self._reader = reader

        frame_idx = 0
        try:
            if not reader.connect():
                if not self._stop_event.is_set():
                    self.health_registry.update(
                        self.camera_id,
                        status="disconnected",
                        error_message=f"Failed to connect to RTSP stream {redact_rtsp_credentials(uri)}",
                    )
                return

            self.health_registry.update(self.camera_id, status="connected", clear_error=True)
            while not self._stop_event.is_set():
                ret, frame = reader.read_frame()
                if not ret or frame is None:
                    if self._stop_event.is_set():
                        break
                    self.health_registry.update(
                        self.camera_id,
                        status="disconnected",
                        error_message="RTSP stream read returned no frame",
                    )
                    continue

                frame_idx += 1
                now = datetime.now(timezone.utc)
                packet = FramePacket(
                    camera_id=self.camera_id,
                    frame=frame,
                    timestamp=now,
                    frame_index=frame_idx,
                    source_fps=reader.source_fps,
                )
                self._push_frame(packet)
                self.health_registry.update(
                    self.camera_id,
                    status="connected",
                    source_fps=reader.source_fps,
                    frames_read=frame_idx,
                    dropped_frames=self.dropped_frames,
                    queue_size=self.frame_queue.qsize(),
                    last_frame_timestamp=now.isoformat(),
                    clear_error=True,
                )
        finally:
            reader.release()
            if self._stop_event.is_set():
                self.health_registry.update(self.camera_id, status="stopped")
            logger.info("RTSP ingestion ended for %s (%d frames)", self.camera_id, frame_idx)
