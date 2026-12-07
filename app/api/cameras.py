"""Camera management REST API endpoints."""

from __future__ import annotations

import time
from typing import List

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.core.config import CameraConfig
from app.core.pipeline import EngineManager

router = APIRouter(prefix="/cameras", tags=["Cameras"])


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
    return CameraResponse(camera=cfg, status=health.status if health else "stopped")


@router.get("", response_model=List[CameraConfig])
def list_cameras(request: Request) -> List[CameraConfig]:
    """List all registered cameras."""
    engine = _get_engine(request)
    return engine.list_cameras()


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
    return cam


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
