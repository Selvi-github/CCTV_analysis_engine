"""Event snapshot image saver."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from app.core.logging import get_logger

logger = get_logger(__name__)


def save_snapshot(
    camera_id: str,
    event_id: str,
    frame: Optional[np.ndarray],
    snapshots_dir: str | Path,
) -> Optional[str]:
    """Save an annotated JPEG snapshot into a camera-specific directory."""
    if frame is None or frame.size == 0:
        logger.warning("Skipping snapshot for %s/%s: empty frame", camera_id, event_id)
        return None

    try:
        cam_dir = Path(snapshots_dir) / camera_id
        cam_dir.mkdir(parents=True, exist_ok=True)
        out_path = cam_dir / f"{event_id}.jpg"
        ok = cv2.imwrite(str(out_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok:
            logger.error("cv2.imwrite failed for %s", out_path)
            return None
        return out_path.as_posix()
    except Exception as exc:
        logger.error("Failed to save snapshot for %s/%s: %s", camera_id, event_id, exc)
        return None
