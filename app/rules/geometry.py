"""Shared geometry, time-window, and rule-trigger types for the rules engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from app.core.config import TimeWindowConfig


@dataclass
class RuleTrigger:
    """Normalized rule match emitted before event persistence."""

    event_type: str  # ZONE_INTRUSION, LINE_CROSSING, LOITERING
    track_id: int
    object_class: str
    timestamp: datetime
    zone_or_line: str
    confidence: float
    bbox: Tuple[int, int, int, int]
    metadata: Dict[str, Any] = field(default_factory=dict)


def point_in_polygon(point: Tuple[int, int], polygon: Sequence[Tuple[int, int]]) -> bool:
    """Return True if point (x, y) is inside or on the boundary of polygon."""
    if len(polygon) < 3:
        return False
    poly_np = np.array(polygon, dtype=np.int32)
    result = cv2.pointPolygonTest(poly_np, (float(point[0]), float(point[1])), False)
    return result >= 0


def is_within_time_window(ts: datetime, window: Optional[TimeWindowConfig]) -> bool:
    """Check whether timestamp's local time-of-day falls inside an optional HH:MM window."""
    if window is None:
        return True

    start_h, start_m = (int(x) for x in window.start.split(":"))
    end_h, end_m = (int(x) for x in window.end.split(":"))
    start_mins = start_h * 60 + start_m
    end_mins = end_h * 60 + end_m
    curr_mins = ts.hour * 60 + ts.minute

    if start_mins <= end_mins:
        return start_mins <= curr_mins <= end_mins
    # Overnight window (e.g. 22:00 -> 06:00)
    return curr_mins >= start_mins or curr_mins <= end_mins


def segments_intersect(
    p1: Tuple[int, int],
    p2: Tuple[int, int],
    q1: Tuple[int, int],
    q2: Tuple[int, int],
) -> bool:
    """Return True if line segment p1-p2 intersects finite segment q1-q2."""

    def orient(a: Tuple[int, int], b: Tuple[int, int], c: Tuple[int, int]) -> int:
        val = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if val > 0:
            return 1
        if val < 0:
            return -1
        return 0

    def on_segment(a: Tuple[int, int], b: Tuple[int, int], c: Tuple[int, int]) -> bool:
        return (
            min(a[0], c[0]) <= b[0] <= max(a[0], c[0])
            and min(a[1], c[1]) <= b[1] <= max(a[1], c[1])
        )

    o1 = orient(p1, p2, q1)
    o2 = orient(p1, p2, q2)
    o3 = orient(q1, q2, p1)
    o4 = orient(q1, q2, p2)

    if o1 != o2 and o3 != o4:
        return True
    if o1 == 0 and on_segment(p1, q1, p2):
        return True
    if o2 == 0 and on_segment(p1, q2, p2):
        return True
    if o3 == 0 and on_segment(q1, p1, q2):
        return True
    if o4 == 0 and on_segment(q1, p2, q2):
        return True
    return False
