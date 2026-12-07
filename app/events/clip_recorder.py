"""Pre/post-event timestamped ring buffer and asynchronous MP4 clip recorder."""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)

MIN_CLIP_SECONDS = 5.0
MAX_CLIP_SECONDS = 10.0


def _find_ffmpeg() -> Optional[str]:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


@dataclass
class _PendingClip:
    event_id: str
    camera_id: str
    trigger_ts: float
    frames: List[Tuple[float, np.ndarray]]
    target_total_seconds: float
    on_complete: Optional[Callable[[str, Optional[str], str], None]] = None


class ClipRecorder:
    """Maintains per-camera timestamped frame ring buffers and writes 5-10s intrusion clips."""

    def __init__(
        self,
        clips_dir: str | Path = settings.CLIPS_DIR,
        pre_seconds: float = settings.CLIP_PRE_SECONDS,
        post_seconds: float = settings.CLIP_POST_SECONDS,
        buffer_fps: int = settings.RING_BUFFER_FPS,
        min_clip_seconds: float = MIN_CLIP_SECONDS,
        max_clip_seconds: float = MAX_CLIP_SECONDS,
    ) -> None:
        self.clips_dir = Path(clips_dir)
        self.pre_seconds = max(0.5, float(pre_seconds))
        self.post_seconds = max(2.0, float(post_seconds))
        self.buffer_fps = max(1, int(buffer_fps))
        self.min_clip_seconds = min_clip_seconds
        self.max_clip_seconds = max_clip_seconds
        self._ffmpeg_exe = _find_ffmpeg()

        self._lock = threading.Lock()
        self._buffers: Dict[str, Deque[Tuple[float, np.ndarray]]] = {}
        self._pending: Dict[str, List[_PendingClip]] = {}

    def push_frame(
        self,
        camera_id: str,
        frame: np.ndarray,
        frame_ts: Optional[float] = None,
    ) -> None:
        """Append timestamped frame to camera ring buffer and active post-event jobs."""
        if frame is None or frame.size == 0:
            return

        now_ts = float(frame_ts) if frame_ts is not None else time.monotonic()
        frame_copy = frame.copy()
        ready_to_write: List[_PendingClip] = []

        with self._lock:
            buf = self._buffers.get(camera_id)
            if buf is None:
                maxlen = max(15, int((self.pre_seconds + 2.0) * max(self.buffer_fps, 15)))
                buf = deque(maxlen=maxlen)
                self._buffers[camera_id] = buf
            buf.append((now_ts, frame_copy))

            # Evict frames older than pre_seconds to keep buffer time-accurate
            cutoff = now_ts - self.pre_seconds
            while len(buf) > 1 and buf[0][0] < cutoff:
                buf.popleft()

            pending_list = self._pending.get(camera_id, [])
            still_pending: List[_PendingClip] = []
            for job in pending_list:
                job.frames.append((now_ts, frame_copy))
                span = job.frames[-1][0] - job.frames[0][0]
                post_elapsed = now_ts - job.trigger_ts
                if span >= job.target_total_seconds or (
                    span >= self.min_clip_seconds and post_elapsed >= self.post_seconds
                ):
                    ready_to_write.append(job)
                else:
                    still_pending.append(job)

            if pending_list:
                self._pending[camera_id] = still_pending

        for job in ready_to_write:
            self._spawn_writer(job)

    def trigger_clip(
        self,
        camera_id: str,
        event_id: str,
        fps: float = 15.0,
        trigger_ts: Optional[float] = None,
        on_complete: Optional[Callable[[str, Optional[str], str], None]] = None,
    ) -> None:
        """Schedule a timestamp-measured 5-10s pre+post intrusion clip for event_id."""
        now_ts = float(trigger_ts) if trigger_ts is not None else time.monotonic()
        target_total = min(
            self.max_clip_seconds - 0.5,
            max(self.min_clip_seconds + 0.5, self.pre_seconds + self.post_seconds),
        )

        with self._lock:
            buf = self._buffers.get(camera_id, deque())
            cutoff = now_ts - self.pre_seconds
            pre_frames = [(ts, frm) for ts, frm in buf if ts >= cutoff]
            if not pre_frames and buf:
                pre_frames = [buf[-1]]

            job = _PendingClip(
                event_id=event_id,
                camera_id=camera_id,
                trigger_ts=now_ts,
                frames=pre_frames,
                target_total_seconds=target_total,
                on_complete=on_complete,
            )
            self._pending.setdefault(camera_id, []).append(job)

    def flush_camera(self, camera_id: str) -> None:
        """Finalize any pending clips on EOF/shutdown/disconnect; mark short clips INCOMPLETE."""
        with self._lock:
            pending_list = self._pending.pop(camera_id, [])
        for job in pending_list:
            self._write_clip_sync(job)

    def _spawn_writer(self, job: _PendingClip) -> None:
        t = threading.Thread(
            target=self._write_clip_sync,
            args=(job,),
            name=f"clip-{job.event_id}",
            daemon=True,
        )
        t.start()

    def _write_clip_sync(self, job: _PendingClip) -> None:
        if len(job.frames) < 2:
            logger.warning(
                "Clip %s marked INCOMPLETE: insufficient frames (%d)",
                job.event_id,
                len(job.frames),
            )
            if job.on_complete:
                job.on_complete(job.event_id, None, "INCOMPLETE")
            return

        actual_span = job.frames[-1][0] - job.frames[0][0]
        if actual_span < self.min_clip_seconds:
            logger.warning(
                "Clip %s marked INCOMPLETE: stream ended after %.2fs (< %.1fs minimum)",
                job.event_id,
                actual_span,
                self.min_clip_seconds,
            )
            if job.on_complete:
                job.on_complete(job.event_id, None, "INCOMPLETE")
            return

        # Trim to max_clip_seconds if needed while preserving real-time playback speed
        frames_to_write = job.frames
        if actual_span > self.max_clip_seconds:
            start_cutoff = job.frames[-1][0] - self.max_clip_seconds
            frames_to_write = [(ts, frm) for ts, frm in job.frames if ts >= start_cutoff]
            actual_span = frames_to_write[-1][0] - frames_to_write[0][0]

        effective_fps = max(1.0, min(30.0, (len(frames_to_write) - 1) / max(actual_span, 0.1)))
        raw_frames = [frm for _, frm in frames_to_write]

        try:
            cam_dir = self.clips_dir / job.camera_id
            cam_dir.mkdir(parents=True, exist_ok=True)
            out_path = cam_dir / f"{job.event_id}.mp4"
            h, w = raw_frames[0].shape[:2]

            wrote_ok = False
            if self._ffmpeg_exe:
                wrote_ok = self._write_via_ffmpeg(raw_frames, out_path, w, h, effective_fps)

            if not wrote_ok:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(out_path), fourcc, effective_fps, (w, h))
                if not writer.isOpened():
                    logger.error("Failed to open VideoWriter for %s", out_path)
                    if job.on_complete:
                        job.on_complete(job.event_id, None, "FAILED")
                    return
                try:
                    for frm in raw_frames:
                        if frm.shape[:2] != (h, w):
                            frm = cv2.resize(frm, (w, h))
                        writer.write(frm)
                finally:
                    writer.release()

            if job.on_complete:
                job.on_complete(job.event_id, out_path.as_posix(), "COMPLETED")
        except Exception as exc:
            logger.error("Failed to write clip %s: %s", job.event_id, exc)
            if job.on_complete:
                job.on_complete(job.event_id, None, "FAILED")

    def _write_via_ffmpeg(
        self,
        frames: List[np.ndarray],
        out_path: Path,
        width: int,
        height: int,
        fps: float,
    ) -> bool:
        assert self._ffmpeg_exe is not None
        even_w = width - (width % 2)
        even_h = height - (height % 2)
        cmd = [
            self._ffmpeg_exe,
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{even_w}x{even_h}",
            "-r",
            f"{fps:.3f}",
            "-i",
            "-",
            "-an",
            "-vcodec",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out_path),
        ]
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            assert proc.stdin is not None
            for frm in frames:
                if frm.shape[1] != even_w or frm.shape[0] != even_h:
                    frm = cv2.resize(frm, (even_w, even_h))
                proc.stdin.write(frm.tobytes())
            proc.stdin.close()
            ret = proc.wait(timeout=30)
            if ret != 0:
                err = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
                logger.warning("FFmpeg clip encode returned %d: %s", ret, err[:200])
                return False
            return True
        except Exception as exc:
            logger.warning("FFmpeg clip encoding error, falling back to OpenCV: %s", exc)
            return False
