"""Loitering detection rule evaluator."""

from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Set

from app.core.config import LoiteringRuleConfig, settings
from app.rules.geometry import RuleTrigger, is_within_time_window, point_in_polygon
from app.tracking.bytetrack_tracker import TrackedObject


class LoiteringRule:
    """Detects when a tracked object remains inside a polygon longer than N seconds."""

    def __init__(
        self,
        config: LoiteringRuleConfig,
        min_track_hits: int = settings.MIN_TRACK_HITS,
    ) -> None:
        self.config = config
        self.min_track_hits = min_track_hits
        self._enter_time: Dict[int, datetime] = {}
        self._alerted_tracks: Set[int] = set()

    def evaluate(self, tracks: List[TrackedObject]) -> List[RuleTrigger]:
        if not self.config.enabled or len(self.config.polygon) < 3:
            return []

        triggers: List[RuleTrigger] = []
        active_ids: Set[int] = set()

        for obj in tracks:
            active_ids.add(obj.track_id)
            if obj.class_name not in self.config.target_classes:
                continue
            if obj.confidence < self.config.min_confidence:
                continue
            if obj.hits < self.min_track_hits:
                continue

            inside = point_in_polygon(obj.position, self.config.polygon)
            if not inside or not is_within_time_window(
                obj.timestamp, self.config.allowed_time_window
            ):
                # Reset dwell state when the object exits the zone
                self._enter_time.pop(obj.track_id, None)
                self._alerted_tracks.discard(obj.track_id)
                continue

            enter_ts = self._enter_time.get(obj.track_id)
            if enter_ts is None:
                self._enter_time[obj.track_id] = obj.timestamp
                continue

            dwell_seconds = (obj.timestamp - enter_ts).total_seconds()
            if dwell_seconds >= self.config.duration_seconds:
                if obj.track_id not in self._alerted_tracks:
                    self._alerted_tracks.add(obj.track_id)
                    triggers.append(
                        RuleTrigger(
                            event_type="LOITERING",
                            track_id=obj.track_id,
                            object_class=obj.class_name,
                            timestamp=obj.timestamp,
                            zone_or_line=self.config.name,
                            confidence=obj.confidence,
                            bbox=obj.bbox,
                            metadata={
                                "dwell_seconds": round(dwell_seconds, 2),
                                "threshold_seconds": self.config.duration_seconds,
                            },
                        )
                    )

        # Clean up tracks no longer visible
        for stale_id in list(self._enter_time.keys()):
            if stale_id not in active_ids:
                self._enter_time.pop(stale_id, None)
                self._alerted_tracks.discard(stale_id)

        return triggers
