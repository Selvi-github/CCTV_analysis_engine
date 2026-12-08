"""Event querying and JSON export REST API endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.core.pipeline import EngineManager
from app.database.repository import EventSchema

router = APIRouter(prefix="/events", tags=["Events"])


class PaginatedEventsResponse(BaseModel):
    total: int
    limit: int
    offset: int
    events: List[EventSchema]


def _get_engine(request: Request) -> EngineManager:
    return request.app.state.engine


@router.get("", response_model=PaginatedEventsResponse)
def list_events(
    request: Request,
    camera_id: Optional[str] = Query(default=None, description="Filter by camera ID"),
    event_type: Optional[str] = Query(
        default=None,
        description="Filter by event type (ZONE_INTRUSION, LINE_CROSSING, LOITERING)",
    ),
    start_time: Optional[datetime] = Query(default=None, description="ISO8601 start time"),
    end_time: Optional[datetime] = Query(default=None, description="ISO8601 end time"),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> PaginatedEventsResponse:
    """List persisted surveillance events with filtering and pagination."""
    engine = _get_engine(request)
    events, total = engine.repository.list_events(
        camera_id=camera_id,
        event_type=event_type,
        start_time=start_time,
        end_time=end_time,
        limit=limit,
        offset=offset,
    )
    return PaginatedEventsResponse(
        total=total,
        limit=limit,
        offset=offset,
        events=events,
    )


@router.get("/stats")
def get_event_stats(
    request: Request,
    camera_id: Optional[str] = Query(default=None),
    event_type: Optional[str] = Query(default=None),
    start_time: Optional[datetime] = Query(default=None),
    end_time: Optional[datetime] = Query(default=None),
) -> Dict[str, int]:
    """Return aggregate event counts by type, respecting optional filters."""
    engine = _get_engine(request)
    return engine.repository.get_event_stats(
        camera_id=camera_id,
        event_type=event_type,
        start_time=start_time,
        end_time=end_time,
    )


@router.get("/export")
def export_events_json(
    request: Request,
    camera_id: Optional[str] = Query(default=None),
    event_type: Optional[str] = Query(default=None),
    start_time: Optional[datetime] = Query(default=None),
    end_time: Optional[datetime] = Query(default=None),
) -> JSONResponse:
    """Export matching events as a downloadable JSON array."""
    engine = _get_engine(request)
    events, _ = engine.repository.list_events(
        camera_id=camera_id,
        event_type=event_type,
        start_time=start_time,
        end_time=end_time,
        limit=10000,
        offset=0,
    )
    payload = [e.model_dump() for e in events]
    return JSONResponse(
        content=payload,
        headers={"Content-Disposition": 'attachment; filename="events.json"'},
    )


@router.get("/{event_id}", response_model=EventSchema)
def get_event_detail(event_id: str, request: Request) -> EventSchema:
    """Retrieve a single event record by event_id."""
    engine = _get_engine(request)
    evt = engine.repository.get_event(event_id)
    if evt is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Event '{event_id}' not found",
        )
    return evt
