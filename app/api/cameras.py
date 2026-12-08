"""Camera management REST API endpoints."""

from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path
from typing import List, Optional

import cv2
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ValidationError

from app.core.config import CameraConfig, RulesConfig, redact_rtsp_credentials
from app.core.pipeline import EngineManager

router = APIRouter(prefix="/cameras", tags=["Cameras"])

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
ALLOWED_VIDEO_MIMES = {
    "video/mp4",
    "video/x-msvideo",
    "video/avi",
    "video/quicktime",
    "video/x-matroska",
    "application/octet-stream",
}
MAX_UPLOAD_BYTES = 200 * 1024 * 1024  # 200 MB
UPLOAD_DIR = Path("videos/uploads")


def _safe_camera_copy(cfg: CameraConfig) -> CameraConfig:
    copy_cfg = cfg.model_copy(deep=True)
    if copy_cfg.source.type == "rtsp":
        copy_cfg.source.uri = redact_rtsp_credentials(copy_cfg.source.uri)
    return copy_cfg


class CameraResponse(BaseModel):
    camera: CameraConfig
    status: str


def _get_engine(request: Request) -> EngineManager:
    return request.app.state.engine


@router.post("", response_model=CameraResponse, status_code=status.HTTP_201_CREATED)
def add_camera(payload: CameraConfig, request: Request) -> CameraResponse:
    """Add a new camera and start its processing worker."""
    engine = _get_engine(request)
    if engine.get_camera(payload.camera_id) is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Camera '{payload.camera_id}' already exists",
        )
    try:
        cfg = engine.add_camera(payload, start_worker=True)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    health = engine.get_camera_health(cfg.camera_id)
    return CameraResponse(camera=_safe_camera_copy(cfg), status=health.status if health else "stopped")


@router.post("/upload", response_model=CameraResponse, status_code=status.HTTP_201_CREATED)
async def upload_video_camera(
    request: Request,
    file: UploadFile = File(...),
    camera_name: str = Form(..., min_length=1, max_length=128),
    camera_id: Optional[str] = Form(default=None),
    loop_file: bool = Form(default=True),
    confidence_threshold: Optional[float] = Form(default=0.35),
    rules_json: Optional[str] = Form(default=None),
) -> CameraResponse:
    """Upload a prerecorded video file, validate readability, and start a camera worker."""
    engine = _get_engine(request)

    # Validate or generate safe camera_id
    cid = (camera_id or "").strip()
    if not cid:
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", camera_name.strip().lower()).strip("_")[:24]
        cid = f"{slug or 'cam'}_{uuid.uuid4().hex[:6]}"
    elif not re.match(r"^[a-zA-Z0-9_-]+$", cid):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="camera_id may only contain letters, numbers, underscores, and hyphens",
        )

    if engine.get_camera(cid) is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Camera '{cid}' already exists",
        )

    # Validate extension & MIME type (never trust original filename as filesystem path)
    orig_name = Path(file.filename or "").name
    ext = Path(orig_name).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported video extension '{ext}'. Allowed: {sorted(ALLOWED_VIDEO_EXTENSIONS)}",
        )
    if file.content_type and file.content_type.lower() not in ALLOWED_VIDEO_MIMES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported MIME type '{file.content_type}'",
        )

    # Parse optional rules JSON
    rules = RulesConfig()
    if rules_json and rules_json.strip():
        try:
            rules = RulesConfig.model_validate(json.loads(rules_json))
        except (json.JSONDecodeError, ValidationError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Invalid rules_json: {exc}",
            ) from exc

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    safe_filename = f"{cid}_{uuid.uuid4().hex[:10]}{ext}"
    dest_path = (UPLOAD_DIR / safe_filename).resolve()
    if UPLOAD_DIR.resolve() not in dest_path.parents:
        raise HTTPException(status_code=400, detail="Invalid upload path")

    # Stream to disk with size limit
    total_bytes = 0
    try:
        with dest_path.open("wb") as out_f:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"File exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit",
                    )
                out_f.write(chunk)
    except HTTPException:
        dest_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Failed to store upload: {exc}") from exc
    finally:
        await file.close()

    if total_bytes == 0:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Uploaded video file is empty")

    # Verify video readability via OpenCV before creating worker
    cap = cv2.VideoCapture(str(dest_path))
    ok_open = cap.isOpened()
    ok_read, _ = cap.read() if ok_open else (False, None)
    cap.release()
    if not ok_open or not ok_read:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file could not be decoded as a valid video",
        )

    cam_cfg = CameraConfig(
        camera_id=cid,
        name=camera_name.strip(),
        enabled=True,
        source={"type": "file", "uri": f"videos/uploads/{safe_filename}", "loop_file": loop_file},
        confidence_threshold=confidence_threshold,
        rules=rules,
    )
    cfg = engine.add_camera(cam_cfg, start_worker=True)
    health = engine.get_camera_health(cfg.camera_id)
    return CameraResponse(camera=_safe_camera_copy(cfg), status=health.status if health else "stopped")


@router.get("", response_model=List[CameraConfig])
def list_cameras(request: Request) -> List[CameraConfig]:
    """List all registered cameras."""
    engine = _get_engine(request)
    return [_safe_camera_copy(c) for c in engine.list_cameras()]


@router.get("/{camera_id}", response_model=CameraConfig)
def get_camera(camera_id: str, request: Request) -> CameraConfig:
    """Get details for a specific camera."""
    engine = _get_engine(request)
    cam = engine.get_camera(camera_id)
    if cam is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Camera '{camera_id}' not found",
        )
    return _safe_camera_copy(cam)


@router.delete("/{camera_id}", status_code=status.HTTP_200_OK)
def remove_camera(camera_id: str, request: Request) -> dict:
    """Remove a camera and stop its processing worker."""
    engine = _get_engine(request)
    if engine.get_camera(camera_id) is None and engine.get_worker(camera_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Camera '{camera_id}' not found",
        )
    engine.remove_camera(camera_id)
    return {"deleted": True, "camera_id": camera_id}


@router.post("/{camera_id}/restart", response_model=CameraResponse)
def restart_camera(camera_id: str, request: Request) -> CameraResponse:
    """Stop and restart a camera's processing worker."""
    engine = _get_engine(request)
    cam = engine.get_camera(camera_id)
    if cam is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Camera '{camera_id}' not found",
        )
    engine.remove_camera(camera_id)
    cfg = engine.add_camera(cam, start_worker=True)
    health = engine.get_camera_health(cfg.camera_id)
    return CameraResponse(camera=cfg, status=health.status if health else "stopped")


@router.get("/{camera_id}/stream")
def stream_camera_mjpeg(camera_id: str, request: Request) -> StreamingResponse:
    """Stream annotated video frames as MJPEG for dashboard monitoring."""
    engine = _get_engine(request)
    if engine.get_camera(camera_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Camera '{camera_id}' not found",
        )

    def frame_generator():
        while True:
            worker = engine.get_worker(camera_id)
            if worker is None:
                break
            jpg = worker.get_latest_jpeg()
            if jpg is not None:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                )
            time.sleep(0.08)

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )
