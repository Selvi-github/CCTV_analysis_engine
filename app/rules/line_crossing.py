"""Virtual line crossing rule evaluator with IN/OUT direction and counts."""

from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Tuple

from app.core.config import LineCrossingRuleConfig, settings
from app.core.logging import get_logger
from app.rules.geometry import RuleTrigger, segments_intersect
from app.tracking.bytetrack_tracker import TrackedObject

logger = get_logger(__name__)


class LineCrossingRule:
    """Detects directional crossings (IN / OUT) across a configured virtual line."""

    def __init__(
        self,
        config: LineCrossingRuleConfig,
        min_track_hits: int = settings.MIN_TRACK_HITS,
    ) -> None:
        self.config = config
        self.min_track_hits = min_track_hits
        self.in_count: int = 0
        self.out_count: int = 0
        self._last_cross_time: Dict[int, datetime] = {}
        self._last_side: Dict[int, float] = {}

    def _signed_side(self, point: Tuple[int, int]) -> float:
        x1, y1 = self.config.start_point
        x2, y2 = self.config.end_point
        px, py = point
        return float((x2 - x1) * (py - y1) - (y2 - y1) * (px - x1))

    def evaluate(self, tracks: List[TrackedObject]) -> List[RuleTrigger]:
        if not self.config.enabled or self.config.start_point == self.config.end_point:
            return []

        triggers: List[RuleTrigger] = []

        for obj in tracks:
            if obj.class_name not in self.config.target_classes:
                continue
            if obj.confidence < self.config.min_confidence:
                continue
            if obj.hits < self.min_track_hits:
                continue

            curr_side = self._signed_side(obj.position)
            prev_pos = obj.previous_position
            if prev_pos is None:
                self._last_side[obj.track_id] = curr_side
                continue

            prev_side = self._last_side.get(obj.track_id, self._signed_side(prev_pos))
            self._last_side[obj.track_id] = curr_side

            # Require strict sign change and actual intersection with the finite line segment
            if prev_side == 0 or curr_side == 0:
                continue
            if (prev_side > 0 and curr_side > 0) or (prev_side < 0 and curr_side < 0):
                continue
            if not segments_intersect(
                prev_pos,
                obj.position,
                self.config.start_point,
                self.config.end_point,
            ):
                logger.debug(
                    "LineCrossing[%s] track=%d rejected: side sign changed (%s->%s) outside finite segment",
                    self.config.name,
                    obj.track_id,
                    prev_pos,
                    obj.position,
                )
                continue

            # Debounce / prevent duplicate counts when oscillating near the line
            last_cross = self._last_cross_time.get(obj.track_id)
            if (
                last_cross is not None
                and (obj.timestamp - last_cross).total_seconds() < self.config.cooldown_seconds
            ):
                logger.debug(
                    "LineCrossing[%s] track=%d rejected: within %.1fs cooldown",
                    self.config.name,
                    obj.track_id,
                    self.config.cooldown_seconds,
                )
                continue

            self._last_cross_time[obj.track_id] = obj.timestamp
            if prev_side > 0 and curr_side < 0:
                direction = "IN"
                self.in_count += 1
            else:
                direction = "OUT"
                self.out_count += 1

            logger.debug(
                "LineCrossing[%s] track=%d ACCEPTED %s (%s->%s) totals IN=%d OUT=%d",
                self.config.name,
                obj.track_id,
                direction,
                prev_pos,
                obj.position,
                self.in_count,
                self.out_count,
            )

            triggers.append(
                RuleTrigger(
                    event_type="LINE_CROSSING",
                    track_id=obj.track_id,
                    object_class=obj.class_name,
                    timestamp=obj.timestamp,
                    zone_or_line=self.config.name,
                    confidence=obj.confidence,
                    bbox=obj.bbox,
                    metadata={
                        "direction": direction,
                        "in_count": self.in_count,
                        "out_count": self.out_count,
                    },
                )
            )

        return triggers
