"""Zone intrusion rule evaluator."""

from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Set

from app.core.config import ZoneIntrusionRuleConfig, settings
from app.rules.geometry import RuleTrigger, is_within_time_window, point_in_polygon
from app.tracking.bytetrack_tracker import TrackedObject


class ZoneIntrusionRule:
    """Detects when a tracked object enters a configured restricted polygon."""

    def __init__(
        self,
        config: ZoneIntrusionRuleConfig,
        min_track_hits: int = settings.MIN_TRACK_HITS,
    ) -> None:
        self.config = config
        self.min_track_hits = min_track_hits
        self._inside_tracks: Set[int] = set()
        self._last_alert_time: Dict[int, datetime] = {}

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
            if not inside:
                self._inside_tracks.discard(obj.track_id)
                continue

            if not is_within_time_window(obj.timestamp, self.config.allowed_time_window):
                # Keep state updated so exiting/re-entering outside window doesn't stale-trigger
                self._inside_tracks.add(obj.track_id)
                continue

            # Only alert on entry (was not inside) and after cooldown
            if obj.track_id not in self._inside_tracks:
                self._inside_tracks.add(obj.track_id)
                last_ts = self._last_alert_time.get(obj.track_id)
                if (
                    last_ts is None
                    or (obj.timestamp - last_ts).total_seconds() >= self.config.cooldown_seconds
                ):
                    self._last_alert_time[obj.track_id] = obj.timestamp
                    triggers.append(
                        RuleTrigger(
                            event_type="ZONE_INTRUSION",
                            track_id=obj.track_id,
                            object_class=obj.class_name,
                            timestamp=obj.timestamp,
                            zone_or_line=self.config.name,
                            confidence=obj.confidence,
                            bbox=obj.bbox,
                            metadata={"polygon": self.config.polygon},
                        )
                    )

        # Clean up tracks that have disappeared from view
        stale_ids = self._inside_tracks - active_ids
        self._inside_tracks -= stale_ids
        return triggers
