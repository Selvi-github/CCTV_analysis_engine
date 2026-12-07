"""Local video file ingestion module."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Iterator, Optional, Tuple

import cv2
import numpy as np

from app.core.logging import get_logger

logger = get_logger(__name__)


class VideoFileError(RuntimeError):
    """Raised when a video file cannot be opened or decoded."""


class VideoFileReader:
    """Reads frames from a local video file with safe resource cleanup."""

    def __init__(self, uri: str, loop_file: bool = False, throttle_to_fps: bool = False) -> None:
        self.uri = uri
        self.loop_file = loop_file
        self.throttle_to_fps = throttle_to_fps
        self._cap: Optional[cv2.VideoCapture] = None
        self.source_fps: float = 25.0
        self._stopped = False

    def open(self) -> None:
        path = Path(self.uri)
        if not path.exists() or not path.is_file():
            raise VideoFileError(f"Video file not found: {self.uri}")

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            cap.release()
            raise VideoFileError(f"Failed to open or decode video file: {self.uri}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps and 1.0 <= fps <= 120.0:
            self.source_fps = float(fps)
        self._cap = cap
        logger.info("Opened video file %s (source_fps=%.2f)", self.uri, self.source_fps)

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self._cap is None or self._stopped:
            return False, None

        ret, frame = self._cap.read()
        if not ret and self.loop_file and not self._stopped:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = self._cap.read()

        if ret and self.throttle_to_fps and self.source_fps > 0:
            time.sleep(1.0 / self.source_fps)

        return ret, frame

    def frames(self) -> Iterator[np.ndarray]:
        """Yield frames until EOF or stop."""
        self.open()
        try:
            while not self._stopped:
                ret, frame = self.read_frame()
                if not ret or frame is None:
                    break
                yield frame
        finally:
            self.release()

    def stop(self) -> None:
        self._stopped = True

    def release(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception as exc:
                logger.warning("Error releasing VideoCapture for %s: %s", self.uri, exc)
            finally:
                self._cap = None
