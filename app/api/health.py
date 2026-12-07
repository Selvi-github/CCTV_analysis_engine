"""Service and per-camera health monitoring REST API endpoints."""

from __future__ import annotations

from typing import List

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel

from app.core.pipeline import EngineManager
from app.monitoring.camera_health import CameraHealth

router = APIRouter(tags=["Health"])


class ServiceHealthResponse(BaseModel):
    status: str
    total_cameras: int
    active_cameras: int
    disconnected_cameras: int
    cameras: List[CameraHealth]


def _get_engine(request: Request) -> EngineManager:
    return request.app.state.engine


@router.get("/health", response_model=ServiceHealthResponse)
def service_health(request: Request) -> ServiceHealthResponse:
    """Return overall service health and per-camera status summary."""
    engine = _get_engine(request)
    cameras = engine.list_health()
    active_states = {"connected", "connecting", "initializing"}
    disconnected_states = {"disconnected", "reconnecting", "error"}

    active_count = sum(1 for c in cameras if c.status in active_states)
    disconnected_count = sum(1 for c in cameras if c.status in disconnected_states)

    return ServiceHealthResponse(
        status="ok",
        total_cameras=len(cameras),
        active_cameras=active_count,
        disconnected_cameras=disconnected_count,
        cameras=cameras,
    )


@router.get("/cameras/{camera_id}/health", response_model=CameraHealth)
def camera_health(camera_id: str, request: Request) -> CameraHealth:
    """Return health metrics for an individual camera."""
    engine = _get_engine(request)
    health = engine.get_camera_health(camera_id)
    if health is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Camera '{camera_id}' not found",
        )
    return health
