"""Per-camera rules engine orchestrating zone intrusion, line crossing, and loitering."""

from __future__ import annotations

from typing import List, Optional

import cv2
import numpy as np

from app.core.config import RulesConfig, settings
from app.rules.geometry import RuleTrigger
from app.rules.line_crossing import LineCrossingRule
from app.rules.loitering import LoiteringRule
from app.rules.zone_intrusion import ZoneIntrusionRule
from app.tracking.bytetrack_tracker import TrackedObject


class RulesEngine:
    """Evaluates all configured surveillance rules for a single camera."""

    def __init__(
        self,
        rules_config: RulesConfig,
        min_track_hits: int = settings.MIN_TRACK_HITS,
    ) -> None:
        self.config = rules_config
        self.zone_intrusion: Optional[ZoneIntrusionRule] = (
            ZoneIntrusionRule(rules_config.zone_intrusion, min_track_hits=min_track_hits)
            if rules_config.zone_intrusion
            else None
        )
        self.line_crossing: Optional[LineCrossingRule] = (
            LineCrossingRule(rules_config.line_crossing, min_track_hits=min_track_hits)
            if rules_config.line_crossing
            else None
        )
        self.loitering: Optional[LoiteringRule] = (
            LoiteringRule(rules_config.loitering, min_track_hits=min_track_hits)
            if rules_config.loitering
            else None
        )

    def evaluate(self, tracks: List[TrackedObject]) -> List[RuleTrigger]:
        """Evaluate all enabled rules against the current frame's tracked objects."""
        triggers: List[RuleTrigger] = []
        if self.zone_intrusion is not None:
            triggers.extend(self.zone_intrusion.evaluate(tracks))
        if self.line_crossing is not None:
            triggers.extend(self.line_crossing.evaluate(tracks))
        if self.loitering is not None:
            triggers.extend(self.loitering.evaluate(tracks))
        return triggers

    def draw_overlays(self, frame: np.ndarray) -> np.ndarray:
        """Draw configured zones, virtual lines, and crossing counts onto frame."""
        out = frame.copy()

        if self.zone_intrusion and self.zone_intrusion.config.enabled:
            pts = np.array(self.zone_intrusion.config.polygon, dtype=np.int32)
            overlay = out.copy()
            cv2.fillPoly(overlay, [pts], (0, 0, 220))
            cv2.addWeighted(overlay, 0.15, out, 0.85, 0, out)
            cv2.polylines(out, [pts], isClosed=True, color=(0, 0, 255), thickness=2)
            x0, y0 = self.zone_intrusion.config.polygon[0]
            cv2.putText(
                out,
                f"ZONE: {self.zone_intrusion.config.name}",
                (x0, max(y0 - 8, 16)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

        if self.loitering and self.loitering.config.enabled:
            pts = np.array(self.loitering.config.polygon, dtype=np.int32)
            cv2.polylines(out, [pts], isClosed=True, color=(0, 200, 255), thickness=2)
            x0, y0 = self.loitering.config.polygon[0]
            cv2.putText(
                out,
                f"LOITER({int(self.loitering.config.duration_seconds)}s): {self.loitering.config.name}",
                (x0, max(y0 + 18, 30)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 200, 255),
                2,
                cv2.LINE_AA,
            )

        if self.line_crossing and self.line_crossing.config.enabled:
            p1 = self.line_crossing.config.start_point
            p2 = self.line_crossing.config.end_point
            cv2.line(out, p1, p2, (255, 255, 0), 2)
            mid_x = (p1[0] + p2[0]) // 2
            mid_y = (p1[1] + p2[1]) // 2
            cv2.putText(
                out,
                f"IN:{self.line_crossing.in_count} OUT:{self.line_crossing.out_count}",
                (mid_x - 50, max(mid_y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 0),
                2,
                cv2.LINE_AA,
            )

        return out
