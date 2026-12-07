"""RTSP stream ingestion with automatic reconnection and exponential backoff."""

from __future__ import annotations

import os
import time
from typing import Callable, Optional, Tuple

import cv2
import numpy as np

from app.core.config import redact_rtsp_credentials
from app.core.logging import get_logger

logger = get_logger(__name__)


class RTSPStreamReader:
    """Resilient RTSP reader that reconnects with exponential backoff on drops."""

    def __init__(
        self,
        uri: str,
        initial_delay: float = 1.0,
        max_delay: float = 30.0,
        backoff_factor: float = 2.0,
        max_retries: Optional[int] = None,
        capture_factory: Optional[Callable[[str], cv2.VideoCapture]] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        on_reconnect: Optional[Callable[[int, float, str], None]] = None,
    ) -> None:
        self.uri = uri
        self.initial_delay = initial_delay
        self.max_delay = max_delay
        self.backoff_factor = backoff_factor
        self.max_retries = max_retries
        self._capture_factory = capture_factory or self._default_capture_factory
        self._sleep = sleep_fn
        self._on_reconnect = on_reconnect

        self._cap: Optional[cv2.VideoCapture] = None
        self._stopped = False
        self.reconnect_count = 0
        self.source_fps = 25.0
        self._safe_uri = redact_rtsp_credentials(uri)

    @staticmethod
    def _default_capture_factory(uri: str) -> cv2.VideoCapture:
        # Enforce TCP transport and 5s socket timeout so cap.read() does not hang indefinitely
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;5000000")
        cap = cv2.VideoCapture(uri, cv2.CAP_FFMPEG)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        return cap

    def connect(self) -> bool:
        """Attempt to open the RTSP stream with exponential backoff."""
        delay = self.initial_delay
        attempt = 0

        while not self._stopped:
            self.release()
            try:
                cap = self._capture_factory(self.uri)
                if cap is not None and cap.isOpened():
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    if fps and 1.0 <= fps <= 120.0:
                        self.source_fps = float(fps)
                    self._cap = cap
                    logger.info("Connected to RTSP stream %s", self._safe_uri)
                    return True
                if cap is not None:
                    cap.release()
                reason = f"Unable to open RTSP stream: {self._safe_uri}"
            except Exception as exc:
                reason = f"RTSP connection error for {self._safe_uri}: {exc}"

            attempt += 1
            if self.max_retries is not None and attempt > self.max_retries:
                logger.error("Max RTSP retries (%d) exceeded for %s", self.max_retries, self._safe_uri)
                return False

            self.reconnect_count += 1
            logger.warning(
                "RTSP connect failed (%s). Retry #%d in %.1fs",
                reason,
                self.reconnect_count,
                delay,
            )
            if self._on_reconnect:
                self._on_reconnect(self.reconnect_count, delay, reason)

            self._sleep(delay)
            delay = min(delay * self.backoff_factor, self.max_delay)

        return False

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read the next frame, reconnecting automatically if the stream drops."""
        if self._stopped:
            return False, None

        if self._cap is None:
            if not self.connect():
                return False, None

        assert self._cap is not None
        ret, frame = self._cap.read()
        if ret and frame is not None:
            return True, frame

        # Stream interrupted; release and attempt reconnect
        self.reconnect_count += 1
        logger.warning(
            "RTSP stream interrupted for %s; attempting reconnect #%d",
            self._safe_uri,
            self.reconnect_count,
        )
        if self._on_reconnect:
            self._on_reconnect(self.reconnect_count, 0.0, "RTSP stream interrupted")
        if not self.connect():
            return False, None

        if self._cap is None or self._stopped:
            return False, None

        ret, frame = self._cap.read()
        if ret and frame is not None:
            return True, frame
        return False, None

    def stop(self) -> None:
        self._stopped = True

    def release(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception as exc:
                logger.warning("Error releasing RTSP VideoCapture for %s: %s", self._safe_uri, exc)
            finally:
                self._cap = None
