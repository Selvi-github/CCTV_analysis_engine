"""Unit tests for geometry, zone intrusion, line crossing, and loitering rules."""

from datetime import datetime, timedelta, timezone

from app.core.config import (
    LineCrossingRuleConfig,
    LoiteringRuleConfig,
    TimeWindowConfig,
    ZoneIntrusionRuleConfig,
)
from app.rules.geometry import is_within_time_window, point_in_polygon
from app.rules.line_crossing import LineCrossingRule
from app.rules.loitering import LoiteringRule
from app.rules.zone_intrusion import ZoneIntrusionRule
from app.tracking.bytetrack_tracker import TrackedObject


def _make_track(
    track_id: int,
    pos: tuple[int, int],
    ts: datetime,
    prev_pos: tuple[int, int] | None = None,
    cls_name: str = "person",
    conf: float = 0.9,
    hits: int = 3,
) -> TrackedObject:
    x, y = pos
    return TrackedObject(
        track_id=track_id,
        class_name=cls_name,
        class_id=0 if cls_name == "person" else 2,
        confidence=conf,
        bbox=(x - 20, y - 80, x + 20, y),
        timestamp=ts,
        position=pos,
        previous_position=prev_pos,
        trajectory=[prev_pos, pos] if prev_pos else [pos],
        hits=hits,
    )


def test_polygon_membership():
    poly = [(100, 100), (300, 100), (300, 300), (100, 300)]
    assert point_in_polygon((200, 200), poly) is True
    assert point_in_polygon((100, 100), poly) is True
    assert point_in_polygon((50, 200), poly) is False
    assert point_in_polygon((350, 350), poly) is False


def test_time_window_overnight():
    win = TimeWindowConfig(start="22:00", end="06:00")
    assert is_within_time_window(datetime(2026, 1, 1, 23, 30, tzinfo=timezone.utc), win) is True
    assert is_within_time_window(datetime(2026, 1, 1, 3, 15, tzinfo=timezone.utc), win) is True
    assert is_within_time_window(datetime(2026, 1, 1, 14, 0, tzinfo=timezone.utc), win) is False


def test_zone_intrusion_triggers_once_while_inside():
    cfg = ZoneIntrusionRuleConfig(
        enabled=True,
        name="restricted_zone",
        polygon=[(100, 100), (300, 100), (300, 300), (100, 300)],
        cooldown_seconds=5.0,
    )
    rule = ZoneIntrusionRule(cfg, min_track_hits=2)
    t0 = datetime(2026, 1, 1, 22, 0, 0, tzinfo=timezone.utc)

    # Outside -> no trigger
    assert rule.evaluate([_make_track(1, (50, 200), t0)]) == []
    # Enter -> 1 trigger
    trigs1 = rule.evaluate([_make_track(1, (150, 200), t0 + timedelta(seconds=1))])
    assert len(trigs1) == 1
    assert trigs1[0].event_type == "ZONE_INTRUSION"
    assert trigs1[0].zone_or_line == "restricted_zone"

    # Remain inside -> no duplicate alert
    trigs2 = rule.evaluate([_make_track(1, (160, 210), t0 + timedelta(seconds=2))])
    assert trigs2 == []


def test_line_crossing_direction_and_debounce():
    cfg = LineCrossingRuleConfig(
        enabled=True,
        name="gate_line",
        start_point=(200, 100),
        end_point=(200, 400),
        cooldown_seconds=3.0,
    )
    rule = LineCrossingRule(cfg, min_track_hits=2)
    t0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)

    # Initial frame on left side (x=180)
    assert rule.evaluate([_make_track(7, (180, 250), t0, prev_pos=None)]) == []

    # Cross left -> right (x=180 -> x=220) => IN
    trigs_in = rule.evaluate(
        [_make_track(7, (220, 250), t0 + timedelta(seconds=1), prev_pos=(180, 250))]
    )
    assert len(trigs_in) == 1
    assert trigs_in[0].metadata["direction"] == "IN"
    assert rule.in_count == 1
    assert rule.out_count == 0

    # Immediate oscillation back across line within cooldown -> debounced (no duplicate)
    trigs_bounce = rule.evaluate(
        [_make_track(7, (190, 250), t0 + timedelta(seconds=2), prev_pos=(220, 250))]
    )
    assert trigs_bounce == []

    # Wait past cooldown and cross right -> left => OUT
    rule.evaluate(
        [_make_track(7, (220, 250), t0 + timedelta(seconds=5), prev_pos=(190, 250))]
    )
    trigs_out = rule.evaluate(
        [_make_track(7, (180, 250), t0 + timedelta(seconds=9), prev_pos=(220, 250))]
    )
    assert len(trigs_out) == 1
    assert trigs_out[0].metadata["direction"] == "OUT"
    assert rule.out_count == 1


def test_loitering_duration_and_reset_on_exit():
    cfg = LoiteringRuleConfig(
        enabled=True,
        name="lobby_zone",
        polygon=[(100, 100), (300, 100), (300, 300), (100, 300)],
        duration_seconds=10.0,
    )
    rule = LoiteringRule(cfg, min_track_hits=2)
    t0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)

    # Enter at t=0
    assert rule.evaluate([_make_track(3, (200, 200), t0)]) == []
    # Dwell 5s -> below threshold
    assert rule.evaluate([_make_track(3, (205, 205), t0 + timedelta(seconds=5))]) == []
    # Dwell 11s -> triggers once
    trigs = rule.evaluate([_make_track(3, (205, 205), t0 + timedelta(seconds=11))])
    assert len(trigs) == 1
    assert trigs[0].event_type == "LOITERING"
    assert trigs[0].metadata["dwell_seconds"] == 11.0

    # Stay longer -> no repeated alert for same uninterrupted stay
    assert rule.evaluate([_make_track(3, (210, 210), t0 + timedelta(seconds=15))]) == []

    # Leave zone -> resets timer
    assert rule.evaluate([_make_track(3, (50, 50), t0 + timedelta(seconds=16))]) == []
    # Re-enter -> timer starts fresh
    assert rule.evaluate([_make_track(3, (200, 200), t0 + timedelta(seconds=17))]) == []
    assert rule.evaluate([_make_track(3, (200, 200), t0 + timedelta(seconds=20))]) == []
