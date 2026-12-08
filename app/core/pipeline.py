"""Multi-camera pipeline manager coordinating ingestion, inference, tracking, rules, and events."""

from __future__ import annotations

import queue
import threading
import time
from typing import Dict, List, Optional

import cv2
import numpy as np

from app.core.config import CameraConfig, redact_rtsp_credentials, settings
from app.core.logging import get_logger
from app.database.repository import AnalyticsRepository
from app.detection.yolo_detector import YOLODetector, draw_detections
from app.events.clip_recorder import ClipRecorder
from app.events.event_manager import EventManager
from app.ingestion.stream_manager import CameraIngestionWorker, FramePacket
from app.monitoring.camera_health import CameraHealth, HealthRegistry
from app.rules.rules_engine import RulesEngine
from app.tracking.bytetrack_tracker import ByteTrackTracker

logger = get_logger(__name__)


class CameraWorker:
    """Independent processing worker for a single camera."""

    def __init__(
        self,
        config: CameraConfig,
        detector: YOLODetector,
        event_manager: EventManager,
        clip_recorder: ClipRecorder,
        health_registry: HealthRegistry,
    ) -> None:
        self.config = config
        self.camera_id = config.camera_id
        self.detector = detector
        self.event_manager = event_manager
        self.clip_recorder = clip_recorder
        self.health_registry = health_registry

        self.ingestion = CameraIngestionWorker(config=config, health_registry=health_registry)
        self.tracker = ByteTrackTracker()
        self.rules_engine = RulesEngine(
            config.rules,
            min_track_hits=settings.MIN_TRACK_HITS,
        )

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._frame_lock = threading.Lock()
        self._latest_jpeg: Optional[bytes] = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self.health_registry.register(
            self.camera_id,
            self.config.source.type,
            redact_rtsp_credentials(self.config.source.uri),
            name=self.config.name,
        )
        self._stop_event.clear()
        self.ingestion.start()
        self._thread = threading.Thread(
            target=self._run,
            name=f"worker-{self.camera_id}",
            daemon=True,
        )
        self._thread.start()
        logger.info("Started camera worker '%s'", self.camera_id)

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        self.ingestion.stop(timeout=timeout)
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self.clip_recorder.flush_camera(self.camera_id)
        self.health_registry.update(self.camera_id, status="stopped", processing_status="stopped")
        logger.info("Stopped camera worker '%s'", self.camera_id)

    def get_latest_jpeg(self) -> Optional[bytes]:
        with self._frame_lock:
            return self._latest_jpeg

    def _run(self) -> None:
        frame_skip = self.config.frame_skip or settings.FRAME_SKIP
        conf_thresh = (
            self.config.confidence_threshold
            if self.config.confidence_threshold is not None
            else settings.DEFAULT_CONFIDENCE
        )
        min_area = (
            self.config.min_box_area
            if self.config.min_box_area is not None
            else settings.MIN_BOX_AREA
        )

        processed_count = 0
        fps_window_start = time.perf_counter()
        fps_window_frames = 0

        try:
            while not self._stop_event.is_set():
                try:
                    packet: FramePacket = self.ingestion.frame_queue.get(timeout=0.2)
                except queue.Empty:
                    if self.ingestion.finished and self.ingestion.frame_queue.empty():
                        break
                    continue

                if frame_skip > 1 and (packet.frame_index % frame_skip) != 0:
                    continue

                detections = self.detector.detect(
                    packet.frame,
                    timestamp=packet.timestamp,
                    conf_threshold=conf_thresh,
                    min_box_area=min_area,
                )
                tracks = self.tracker.update(
                    detections,
                    frame=packet.frame,
                    timestamp=packet.timestamp,
                )
                triggers = self.rules_engine.evaluate(tracks)

                annotated = draw_detections(
                    packet.frame,
                    tracks,
                    show_trajectories=settings.DEBUG_TRAJECTORIES,
                )
                annotated = self.rules_engine.draw_overlays(annotated)

                self.clip_recorder.push_frame(self.camera_id, annotated)

                ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if ok:
                    with self._frame_lock:
                        self._latest_jpeg = buf.tobytes()

                for trig in triggers:
                    self.event_manager.handle_trigger(
                        camera_id=self.camera_id,
                        trigger=trig,
                        annotated_frame=annotated,
                        stream_fps=packet.source_fps,
                    )

                processed_count += 1
                fps_window_frames += 1
                h_px, w_px = packet.frame.shape[:2]
                res_str = f"{w_px}x{h_px}"
                lc = self.rules_engine.line_crossing
                in_cnt = lc.in_count if lc is not None else 0
                out_cnt = lc.out_count if lc is not None else 0

                elapsed = time.perf_counter() - fps_window_start
                if elapsed >= 1.0:
                    fps = fps_window_frames / elapsed
                    self.health_registry.update(
                        self.camera_id,
                        processing_status="processing",
                        fps=fps,
                        resolution=res_str,
                        frames_processed=processed_count,
                        queue_size=self.ingestion.frame_queue.qsize(),
                        line_in_count=in_cnt,
                        line_out_count=out_cnt,
                    )
                    fps_window_start = time.perf_counter()
                    fps_window_frames = 0
                else:
                    self.health_registry.update(
                        self.camera_id,
                        processing_status="processing",
                        resolution=res_str,
                        frames_processed=processed_count,
                        queue_size=self.ingestion.frame_queue.qsize(),
                        line_in_count=in_cnt,
                        line_out_count=out_cnt,
                    )
        except Exception as exc:
            logger.exception("Unhandled error in camera worker '%s': %s", self.camera_id, exc)
            self.health_registry.update(
                self.camera_id,
                status="error",
                processing_status="error",
                error_message=str(exc),
            )
        finally:
            self.clip_recorder.flush_camera(self.camera_id)
            if not self._stop_event.is_set():
                self.health_registry.update(self.camera_id, processing_status="completed")


class EngineManager:
    """Manages all active camera workers, shared YOLO detector, repository, and health."""

    def __init__(
        self,
        repository: AnalyticsRepository,
        detector: Optional[YOLODetector] = None,
        clip_recorder: Optional[ClipRecorder] = None,
        health_registry: Optional[HealthRegistry] = None,
    ) -> None:
        self.repository = repository
        self.detector = detector or YOLODetector()
        self.clip_recorder = clip_recorder or ClipRecorder()
        self.health_registry = health_registry or HealthRegistry()
        self.event_manager = EventManager(
            repository=self.repository,
            clip_recorder=self.clip_recorder,
        )

        self._lock = threading.Lock()
        self._workers: Dict[str, CameraWorker] = {}

    def add_camera(self, config: CameraConfig, start_worker: bool = True) -> CameraConfig:
        with self._lock:
            if config.camera_id in self._workers:
                raise ValueError(f"Camera '{config.camera_id}' already exists")

            self.repository.upsert_camera(config)
            if start_worker and config.enabled:
                worker = CameraWorker(
                    config=config,
                    detector=self.detector,
                    event_manager=self.event_manager,
                    clip_recorder=self.clip_recorder,
                    health_registry=self.health_registry,
                )
                self._workers[config.camera_id] = worker
                worker.start()
            else:
                self.health_registry.register(
                    config.camera_id,
                    config.source.type,
                    redact_rtsp_credentials(config.source.uri),
                    name=config.name,
                )
                self.health_registry.update(
                    config.camera_id, status="stopped", processing_status="stopped"
                )
        return config

    def remove_camera(self, camera_id: str) -> bool:
        worker: Optional[CameraWorker] = None
        with self._lock:
            worker = self._workers.pop(camera_id, None)
            deleted = self.repository.delete_camera(camera_id)
            self.health_registry.unregister(camera_id)

        if worker is not None:
            worker.stop()
        return deleted or (worker is not None)

    def get_camera(self, camera_id: str) -> Optional[CameraConfig]:
        return self.repository.get_camera(camera_id)

    def list_cameras(self) -> List[CameraConfig]:
        return self.repository.list_cameras()

    def get_worker(self, camera_id: str) -> Optional[CameraWorker]:
        with self._lock:
            return self._workers.get(camera_id)

    def get_camera_health(self, camera_id: str) -> Optional[CameraHealth]:
        return self.health_registry.get(camera_id)

    def list_health(self) -> List[CameraHealth]:
        return self.health_registry.list_all()

    def shutdown(self) -> None:
        with self._lock:
            workers = list(self._workers.values())
            self._workers.clear()
        for w in workers:
            w.stop()
