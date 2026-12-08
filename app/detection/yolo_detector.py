"""YOLO object detection module supporting person, car, truck, and motorcycle/bicycle."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)

# Mandatory COCO class IDs and normalized names
COCO_TARGET_CLASSES: Dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    7: "truck",
}


@dataclass
class Detection:
    """Single object detection output."""

    class_name: str
    class_id: int
    confidence: float
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    timestamp: datetime

    @property
    def center(self) -> Tuple[int, int]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    @property
    def bottom_center(self) -> Tuple[int, int]:
        """Ground-plane anchor point (foot point) for zone/line geometry."""
        x1, _, x2, y2 = self.bbox
        return ((x1 + x2) // 2, y2)

    @property
    def area(self) -> int:
        x1, y1, x2, y2 = self.bbox
        return max(0, x2 - x1) * max(0, y2 - y1)


class YOLODetector:
    """Thread-safe Ultralytics YOLO detector for CPU/GPU inference."""

    def __init__(
        self,
        model_path: str = settings.MODEL_PATH,
        device: str = settings.DEVICE,
        confidence_threshold: float = settings.DEFAULT_CONFIDENCE,
        img_size: int = settings.IMG_SIZE,
        min_box_area: int = settings.MIN_BOX_AREA,
    ) -> None:
        self.model_path = model_path
        self.device = device
        self.confidence_threshold = confidence_threshold
        self.img_size = img_size
        self.min_box_area = min_box_area
        self._lock = threading.Lock()
        self._model: Optional[YOLO] = None

    def load(self) -> None:
        """Load YOLO weights into memory (CPU by default, GPU if configured)."""
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            try:
                logger.info("Loading YOLO model '%s' on device '%s'", self.model_path, self.device)
                model = YOLO(self.model_path)
                self._model = model
                logger.info("YOLO model loaded successfully")
            except Exception as exc:
                logger.error("Failed to load YOLO model '%s': %s", self.model_path, exc)
                raise RuntimeError(f"Failed to load YOLO model '{self.model_path}': {exc}") from exc

    def detect(
        self,
        frame: np.ndarray,
        timestamp: Optional[datetime] = None,
        conf_threshold: Optional[float] = None,
        min_box_area: Optional[int] = None,
    ) -> List[Detection]:
        """Run object detection on a single BGR frame."""
        if self._model is None:
            self.load()
        assert self._model is not None

        ts = timestamp or datetime.now(timezone.utc)
        conf = conf_threshold if conf_threshold is not None else self.confidence_threshold
        min_area = min_box_area if min_box_area is not None else self.min_box_area

        with self._lock:
            results = self._model.predict(
                source=frame,
                conf=conf,
                imgsz=self.img_size,
                device=self.device,
                classes=list(COCO_TARGET_CLASSES.keys()),
                verbose=False,
            )

        detections: List[Detection] = []
        if not results:
            return detections

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy_arr = boxes.xyxy.cpu().numpy()
        conf_arr = boxes.conf.cpu().numpy()
        cls_arr = boxes.cls.cpu().numpy().astype(int)

        for xyxy, score, cls_id in zip(xyxy_arr, conf_arr, cls_arr):
            class_name = COCO_TARGET_CLASSES.get(int(cls_id))
            if class_name is None:
                continue
            x1, y1, x2, y2 = (int(round(v)) for v in xyxy)
            area = max(0, x2 - x1) * max(0, y2 - y1)
            if area < min_area:
                continue
            detections.append(
                Detection(
                    class_name=class_name,
                    class_id=int(cls_id),
                    confidence=float(score),
                    bbox=(x1, y1, x2, y2),
                    timestamp=ts,
                )
            )
        return detections


def draw_detections(
    frame: np.ndarray,
    items: Sequence,
    color_map: Optional[Dict[str, Tuple[int, int, int]]] = None,
    show_trajectories: bool = False,
) -> np.ndarray:
    """Draw bounding boxes, class labels, confidence scores, and track IDs onto a copy of frame."""
    annotated = frame.copy()
    palette = color_map or {
        "person": (0, 220, 0),
        "car": (255, 165, 0),
        "truck": (0, 128, 255),
        "motorcycle": (255, 0, 255),
        "bicycle": (255, 255, 0),
    }

    placed_boxes: List[Tuple[int, int, int, int]] = []
    img_h, img_w = annotated.shape[:2]

    for item in items:
        x1, y1, x2, y2 = item.bbox
        color = palette.get(item.class_name, (200, 200, 200))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        track_id = getattr(item, "track_id", None)
        if track_id is not None:
            label = f"#{track_id} {item.class_name} {item.confidence:.2f}"
        else:
            label = f"{item.class_name} {item.confidence:.2f}"

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        box_w = tw + 6
        box_h = th + 6
        lx1 = max(0, min(x1, img_w - box_w))
        ly2 = max(box_h, y1)
        ly1 = ly2 - box_h

        # Shift label vertically if it overlaps an already-placed label
        for px1, py1, px2, py2 in placed_boxes:
            if not (lx1 + box_w <= px1 or lx1 >= px2 or ly2 <= py1 or ly1 >= py2):
                if py1 - box_h >= 0:
                    ly2 = py1 - 2
                    ly1 = ly2 - box_h
                elif py2 + box_h <= img_h:
                    ly1 = py2 + 2
                    ly2 = ly1 + box_h

        placed_boxes.append((lx1, ly1, lx1 + box_w, ly2))
        cv2.rectangle(annotated, (lx1, ly1), (lx1 + box_w, ly2), color, -1)
        cv2.putText(
            annotated,
            label,
            (lx1 + 3, ly2 - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

        if show_trajectories:
            traj = getattr(item, "trajectory", None)
            if traj and len(traj) >= 2:
                pts = np.array(traj, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(annotated, [pts], isClosed=False, color=color, thickness=2)
                cv2.circle(annotated, tuple(traj[-1]), 4, color, -1)
    return annotated
