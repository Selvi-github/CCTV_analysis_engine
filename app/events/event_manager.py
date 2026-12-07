"""Event manager coordinating unique IDs, snapshots, clips, and SQLite persistence."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from app.core.config import settings
from app.core.logging import get_logger
from app.database.repository import AnalyticsRepository, EventSchema
from app.events.clip_recorder import ClipRecorder
from app.events.snapshot import save_snapshot
from app.rules.geometry import RuleTrigger

logger = get_logger(__name__)


class EventManager:
    """Handles rule triggers -> snapshots, intrusion clips, and SQLite persistence."""

    def __init__(
        self,
        repository: AnalyticsRepository,
        clip_recorder: ClipRecorder,
        snapshots_dir: str | Path = settings.SNAPSHOTS_DIR,
        dedup_window_seconds: float = 2.0,
    ) -> None:
        self.repository = repository
        self.clip_recorder = clip_recorder
        self.snapshots_dir = Path(snapshots_dir)
        self.dedup_window_seconds = dedup_window_seconds
        self._recent_keys: Dict[Tuple[str, str, int, str], float] = {}

    def handle_trigger(
        self,
        camera_id: str,
        trigger: RuleTrigger,
        annotated_frame: Optional[np.ndarray],
        stream_fps: float = 15.0,
    ) -> Optional[EventSchema]:
        """Persist a RuleTrigger as an event with snapshot and optional intrusion clip."""
        dedup_key = (
            camera_id,
            trigger.event_type,
            trigger.track_id,
            trigger.zone_or_line,
        )
        ts_epoch = trigger.timestamp.timestamp()
        last_ts = self._recent_keys.get(dedup_key)
        if last_ts is not None and (ts_epoch - last_ts) < self.dedup_window_seconds:
            return None
        self._recent_keys[dedup_key] = ts_epoch

        event_id = f"evt_{uuid.uuid4().hex[:12]}"
        snapshot_path = save_snapshot(
            camera_id=camera_id,
            event_id=event_id,
            frame=annotated_frame,
            snapshots_dir=self.snapshots_dir,
        )

        initial_clip_status = "RECORDING" if trigger.event_type == "ZONE_INTRUSION" else None

        event = self.repository.create_event(
            event_id=event_id,
            camera_id=camera_id,
            event_type=trigger.event_type,
            track_id=trigger.track_id,
            object_class=trigger.object_class,
            timestamp=trigger.timestamp,
            zone_or_line=trigger.zone_or_line,
            confidence=trigger.confidence,
            bbox=trigger.bbox,
            snapshot_path=snapshot_path,
            clip_path=None,
            clip_status=initial_clip_status,
            metadata=trigger.metadata,
        )

        if trigger.event_type == "ZONE_INTRUSION":
            self.clip_recorder.trigger_clip(
                camera_id=camera_id,
                event_id=event_id,
                fps=stream_fps,
                on_complete=self._on_clip_done,
            )

        logger.info(
            "Event %s | cam=%s type=%s track=%d class=%s zone=%s conf=%.2f",
            event.event_id,
            camera_id,
            trigger.event_type,
            trigger.track_id,
            trigger.object_class,
            trigger.zone_or_line,
            trigger.confidence,
        )
        return event

    def _on_clip_done(self, event_id: str, clip_path: Optional[str], clip_status: str) -> None:
        self.repository.update_event_clip(event_id, clip_path, clip_status)
        logger.info("Clip %s status=%s path=%s", event_id, clip_status, clip_path)
