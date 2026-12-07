"""Pre/post-event ring buffer and asynchronous MP4 clip recorder."""

from __future__ import annotations

import shutil
import subprocess
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional

import cv2
import numpy as np

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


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
    frames: List[np.ndarray]
    remaining_post_frames: int
    fps: float
    on_complete: Optional[Callable[[str, str], None]] = None


class ClipRecorder:
    """Maintains per-camera frame ring buffers and writes 5-10s intrusion clips."""

    def __init__(
        self,
        clips_dir: str | Path = settings.CLIPS_DIR,
        pre_seconds: float = settings.CLIP_PRE_SECONDS,
        post_seconds: float = settings.CLIP_POST_SECONDS,
        buffer_fps: int = settings.RING_BUFFER_FPS,
    ) -> None:
        self.clips_dir = Path(clips_dir)
        self.pre_seconds = pre_seconds
        self.post_seconds = post_seconds
        self.buffer_fps = max(1, buffer_fps)
        self._ffmpeg_exe = _find_ffmpeg()

        self._lock = threading.Lock()
        self._buffers: Dict[str, Deque[np.ndarray]] = {}
        self._pending: Dict[str, List[_PendingClip]] = {}

    def push_frame(self, camera_id: str, frame: np.ndarray) -> None:
        """Append frame to camera ring buffer and feed any active post-event recordings."""
        if frame is None or frame.size == 0:
            return

        ready_to_write: List[_PendingClip] = []
        frame_copy = frame.copy()

        with self._lock:
            buf = self._buffers.get(camera_id)
            if buf is None:
                maxlen = max(10, int(self.pre_seconds * self.buffer_fps))
                buf = deque(maxlen=maxlen)
                self._buffers[camera_id] = buf
            buf.append(frame_copy)

            pending_list = self._pending.get(camera_id, [])
            still_pending: List[_PendingClip] = []
            for job in pending_list:
                job.frames.append(frame_copy)
                job.remaining_post_frames -= 1
                if job.remaining_post_frames <= 0:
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
        on_complete: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        """Schedule a pre+post intrusion clip for event_id."""
        effective_fps = max(5.0, min(float(fps), 30.0))
        min_total_frames = int(5.5 * effective_fps)
        max_total_frames = int(9.5 * effective_fps)
        desired_post = int(self.post_seconds * effective_fps)

        with self._lock:
            pre_frames = list(self._buffers.get(camera_id, []))
            if not pre_frames:
                return
            max_pre = max(1, max_total_frames - desired_post)
            if len(pre_frames) > max_pre:
                pre_frames = pre_frames[-max_pre:]

            post_frames = max(desired_post, min_total_frames - len(pre_frames))
            post_frames = min(post_frames, max(15, max_total_frames - len(pre_frames)))

            job = _PendingClip(
                event_id=event_id,
                camera_id=camera_id,
                frames=pre_frames,
                remaining_post_frames=post_frames,
                fps=effective_fps,
                on_complete=on_complete,
            )
            self._pending.setdefault(camera_id, []).append(job)

    def flush_camera(self, camera_id: str) -> None:
        """Immediately finalize any pending clips for a camera (e.g. at EOF or stop)."""
        with self._lock:
            pending_list = self._pending.pop(camera_id, [])
        for job in pending_list:
            if job.frames:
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
        if not job.frames:
            return
        try:
            cam_dir = self.clips_dir / job.camera_id
            cam_dir.mkdir(parents=True, exist_ok=True)
            out_path = cam_dir / f"{job.event_id}.mp4"
            h, w = job.frames[0].shape[:2]

            if self._ffmpeg_exe:
                ok = self._write_via_ffmpeg(job.frames, out_path, w, h, job.fps)
                if ok:
                    if job.on_complete:
                        job.on_complete(job.event_id, out_path.as_posix())
                    return

            # Fallback to OpenCV VideoWriter
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_path), fourcc, job.fps, (w, h))
            if not writer.isOpened():
                logger.error("Failed to open VideoWriter for %s", out_path)
                return
            try:
                for frm in job.frames:
                    if frm.shape[:2] != (h, w):
                        frm = cv2.resize(frm, (w, h))
                    writer.write(frm)
            finally:
                writer.release()

            if job.on_complete:
                job.on_complete(job.event_id, out_path.as_posix())
        except Exception as exc:
            logger.error("Failed to write clip %s: %s", job.event_id, exc)

    def _write_via_ffmpeg(
        self,
        frames: List[np.ndarray],
        out_path: Path,
        width: int,
        height: int,
        fps: float,
    ) -> bool:
        assert self._ffmpeg_exe is not None
        # Ensure even dimensions for yuv420p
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
            f"{fps:.2f}",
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
