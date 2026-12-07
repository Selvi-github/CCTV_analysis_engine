"""ByteTrack multi-object tracking wrapper with trajectory history."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from types import SimpleNamespace
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
from ultralytics.trackers.byte_tracker import BYTETracker

from app.detection.yolo_detector import COCO_TARGET_CLASSES, Detection


@dataclass
class TrackedObject:
    """Tracked object state passed to the rules engine."""

    track_id: int
    class_name: str
    class_id: int
    confidence: float
    bbox: Tuple[int, int, int, int]
    timestamp: datetime
    position: Tuple[int, int]  # Current ground-plane anchor (bottom-center)
    previous_position: Optional[Tuple[int, int]] = None
    trajectory: List[Tuple[int, int]] = field(default_factory=list)
    hits: int = 1


class _DetectionBatch:
    """Lightweight adapter matching Ultralytics BYTETracker's expected input interface."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xyxy = xyxy.astype(np.float32)
        self.conf = conf.astype(np.float32)
        self.cls = cls.astype(np.float32)

        # Convert xyxy -> center-x, center-y, w, h
        w = self.xyxy[:, 2] - self.xyxy[:, 0]
        h = self.xyxy[:, 3] - self.xyxy[:, 1]
        cx = self.xyxy[:, 0] + 0.5 * w
        cy = self.xyxy[:, 1] + 0.5 * h
        self.xywh = np.stack([cx, cy, w, h], axis=1).astype(np.float32)

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, idx) -> "_DetectionBatch":
        return _DetectionBatch(
            xyxy=self.xyxy[idx],
            conf=self.conf[idx],
            cls=self.cls[idx],
        )


class ByteTrackTracker:
    """Per-camera ByteTrack tracker maintaining persistent IDs and trajectories."""

    def __init__(
        self,
        track_high_thresh: float = 0.5,
        track_low_thresh: float = 0.1,
        new_track_thresh: float = 0.6,
        track_buffer: int = 30,
        match_thresh: float = 0.8,
        frame_rate: int = 30,
        max_trajectory_len: int = 64,
        max_stale_frames: int = 120,
    ) -> None:
        self._args = SimpleNamespace(
            track_high_thresh=track_high_thresh,
            track_low_thresh=track_low_thresh,
            new_track_thresh=new_track_thresh,
            track_buffer=track_buffer,
            match_thresh=match_thresh,
            fuse_score=True,
        )
        self._tracker = BYTETracker(self._args)
        self._max_trajectory_len = max_trajectory_len
        self._max_stale_frames = max_stale_frames
        self._frame_seq: int = 0
        self._trajectories: Dict[int, Deque[Tuple[int, int]]] = {}
        self._hit_counts: Dict[int, int] = {}
        self._last_seen_frame: Dict[int, int] = {}

    def reset(self) -> None:
        """Reset tracker state and clear stored trajectories."""
        self._tracker = BYTETracker(self._args)
        self._frame_seq = 0
        self._trajectories.clear()
        self._hit_counts.clear()
        self._last_seen_frame.clear()

    def _prune_stale(self) -> None:
        cutoff = self._frame_seq - self._max_stale_frames
        for tid in [k for k, last_f in self._last_seen_frame.items() if last_f < cutoff]:
            self._last_seen_frame.pop(tid, None)
            self._trajectories.pop(tid, None)
            self._hit_counts.pop(tid, None)

    def update(
        self,
        detections: List[Detection],
        frame: Optional[np.ndarray] = None,
        timestamp: Optional[datetime] = None,
    ) -> List[TrackedObject]:
        """Associate detections with existing tracks and return active TrackedObjects."""
        self._frame_seq += 1
        if not detections:
            empty_batch = _DetectionBatch(
                xyxy=np.zeros((0, 4), dtype=np.float32),
                conf=np.zeros((0,), dtype=np.float32),
                cls=np.zeros((0,), dtype=np.float32),
            )
            self._tracker.update(empty_batch, img=frame)
            self._prune_stale()
            return []

        xyxy = np.array([d.bbox for d in detections], dtype=np.float32)
        conf = np.array([d.confidence for d in detections], dtype=np.float32)
        cls_ids = np.array([d.class_id for d in detections], dtype=np.float32)
        batch = _DetectionBatch(xyxy=xyxy, conf=conf, cls=cls_ids)

        tracks_arr = self._tracker.update(batch, img=frame)
        if tracks_arr is None or len(tracks_arr) == 0:
            return []

        ts = timestamp or detections[0].timestamp
        tracked_objects: List[TrackedObject] = []

        # Ultralytics BYTETracker.update returns rows: [x1, y1, x2, y2, track_id, score, cls, idx]
        for row in tracks_arr:
            x1, y1, x2, y2 = (int(round(v)) for v in row[:4])
            track_id = int(row[4])
            score = float(row[5]) if len(row) > 5 else 1.0
            cls_id = int(row[6]) if len(row) > 6 else 0
            class_name = COCO_TARGET_CLASSES.get(cls_id, "person")

            pos = ((x1 + x2) // 2, y2)
            traj = self._trajectories.get(track_id)
            if traj is None:
                traj = deque(maxlen=self._max_trajectory_len)
                self._trajectories[track_id] = traj
            prev_pos = traj[-1] if len(traj) > 0 else None
            traj.append(pos)

            self._hit_counts[track_id] = self._hit_counts.get(track_id, 0) + 1
            self._last_seen_frame[track_id] = self._frame_seq

            tracked_objects.append(
                TrackedObject(
                    track_id=track_id,
                    class_name=class_name,
                    class_id=cls_id,
                    confidence=score,
                    bbox=(x1, y1, x2, y2),
                    timestamp=ts,
                    position=pos,
                    previous_position=prev_pos,
                    trajectory=list(traj),
                    hits=self._hit_counts[track_id],
                )
            )

        self._prune_stale()
        return tracked_objects
