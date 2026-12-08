"""Repository layer for camera and event persistence in SQLite."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel
from sqlalchemy import desc, func
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import CameraConfig
from app.database.models import CameraRecord, EventRecord


class EventSchema(BaseModel):
    """JSON-serializable event representation with all mandatory fields."""

    event_id: str
    camera_id: str
    event_type: str
    track_id: int
    object_class: str
    timestamp: str
    created_at: Optional[str] = None
    zone_or_line: str
    confidence: float
    bbox: List[int]
    snapshot_path: Optional[str] = None
    clip_path: Optional[str] = None
    clip_status: Optional[str] = None
    metadata: Dict[str, Any] = {}


def _ensure_utc(dt: datetime) -> datetime:
    """Attach UTC tzinfo when SQLite returns naive datetimes, or convert aware ones to UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def record_to_schema(rec: EventRecord) -> EventSchema:
    ts_str = _ensure_utc(rec.timestamp).isoformat() if isinstance(rec.timestamp, datetime) else str(rec.timestamp)
    created_str = _ensure_utc(rec.created_at).isoformat() if isinstance(rec.created_at, datetime) else None
    return EventSchema(
        event_id=rec.event_id,
        camera_id=rec.camera_id,
        event_type=rec.event_type,
        track_id=rec.track_id,
        object_class=rec.object_class,
        timestamp=ts_str,
        created_at=created_str,
        zone_or_line=rec.zone_or_line,
        confidence=round(float(rec.confidence), 4),
        bbox=json.loads(rec.bbox_json),
        snapshot_path=rec.snapshot_path,
        clip_path=rec.clip_path,
        clip_status=rec.clip_status,
        metadata=json.loads(rec.metadata_json) if rec.metadata_json else {},
    )


class AnalyticsRepository:
    """Thread-safe repository using short-lived SQLAlchemy sessions."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    # --- Camera CRUD ---

    def upsert_camera(self, cfg: CameraConfig) -> None:
        with self._session_factory() as db:
            existing = db.get(CameraRecord, cfg.camera_id)
            cfg_json = cfg.model_dump_json()
            if existing:
                existing.name = cfg.name
                existing.source_type = cfg.source.type
                existing.source_uri = cfg.source.uri
                existing.config_json = cfg_json
                existing.enabled = cfg.enabled
            else:
                db.add(
                    CameraRecord(
                        camera_id=cfg.camera_id,
                        name=cfg.name,
                        source_type=cfg.source.type,
                        source_uri=cfg.source.uri,
                        config_json=cfg_json,
                        enabled=cfg.enabled,
                    )
                )
            db.commit()

    def get_camera(self, camera_id: str) -> Optional[CameraConfig]:
        with self._session_factory() as db:
            rec = db.get(CameraRecord, camera_id)
            if rec is None:
                return None
            return CameraConfig.model_validate_json(rec.config_json)

    def list_cameras(self) -> List[CameraConfig]:
        with self._session_factory() as db:
            rows = db.query(CameraRecord).order_by(CameraRecord.created_at.asc()).all()
            return [CameraConfig.model_validate_json(r.config_json) for r in rows]

    def delete_camera(self, camera_id: str) -> bool:
        with self._session_factory() as db:
            rec = db.get(CameraRecord, camera_id)
            if rec is None:
                return False
            db.delete(rec)
            db.commit()
            return True

    # --- Event CRUD & Queries ---

    def create_event(
        self,
        *,
        event_id: str,
        camera_id: str,
        event_type: str,
        track_id: int,
        object_class: str,
        timestamp: datetime,
        zone_or_line: str,
        confidence: float,
        bbox: Tuple[int, int, int, int] | List[int],
        snapshot_path: Optional[str] = None,
        clip_path: Optional[str] = None,
        clip_status: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> EventSchema:
        with self._session_factory() as db:
            rec = EventRecord(
                event_id=event_id,
                camera_id=camera_id,
                event_type=event_type,
                track_id=track_id,
                object_class=object_class,
                timestamp=_ensure_utc(timestamp),
                zone_or_line=zone_or_line,
                confidence=float(confidence),
                bbox_json=json.dumps([int(x) for x in bbox]),
                snapshot_path=snapshot_path,
                clip_path=clip_path,
                clip_status=clip_status,
                metadata_json=json.dumps(metadata or {}),
            )
            db.add(rec)
            db.commit()
            db.refresh(rec)
            return record_to_schema(rec)

    def update_event_clip(
        self,
        event_id: str,
        clip_path: Optional[str],
        clip_status: str,
    ) -> None:
        with self._session_factory() as db:
            rec = db.get(EventRecord, event_id)
            if rec is not None:
                rec.clip_path = clip_path
                rec.clip_status = clip_status
                db.commit()

    def update_event_clip_path(self, event_id: str, clip_path: str) -> None:
        self.update_event_clip(event_id, clip_path, "COMPLETED")

    def get_event(self, event_id: str) -> Optional[EventSchema]:
        with self._session_factory() as db:
            rec = db.get(EventRecord, event_id)
            return record_to_schema(rec) if rec is not None else None

    def list_events(
        self,
        *,
        camera_id: Optional[str] = None,
        event_type: Optional[str] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Tuple[List[EventSchema], int]:
        with self._session_factory() as db:
            query = db.query(EventRecord)
            if camera_id:
                query = query.filter(EventRecord.camera_id == camera_id)
            if event_type:
                query = query.filter(EventRecord.event_type == event_type)
            if start_time:
                query = query.filter(EventRecord.timestamp >= _ensure_utc(start_time))
            if end_time:
                query = query.filter(EventRecord.timestamp <= _ensure_utc(end_time))

            total = query.count()
            rows = (
                query.order_by(desc(EventRecord.timestamp))
                .offset(offset)
                .limit(limit)
                .all()
            )
            return [record_to_schema(r) for r in rows], total

    def get_event_stats(
        self,
        *,
        camera_id: Optional[str] = None,
        event_type: Optional[str] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
    ) -> Dict[str, int]:
        with self._session_factory() as db:
            query = db.query(EventRecord.event_type, func.count(EventRecord.event_id))
            if camera_id:
                query = query.filter(EventRecord.camera_id == camera_id)
            if event_type:
                query = query.filter(EventRecord.event_type == event_type)
            if start_time:
                query = query.filter(EventRecord.timestamp >= _ensure_utc(start_time))
            if end_time:
                query = query.filter(EventRecord.timestamp <= _ensure_utc(end_time))
            rows = query.group_by(EventRecord.event_type).all()
            counts = {etype: int(cnt) for etype, cnt in rows}
            total = sum(counts.values())
            return {
                "total": int(total),
                "ZONE_INTRUSION": counts.get("ZONE_INTRUSION", 0),
                "LINE_CROSSING": counts.get("LINE_CROSSING", 0),
                "LOITERING": counts.get("LOITERING", 0),
            }

    def export_events_json(
        self,
        output_path: str | Path,
        *,
        camera_id: Optional[str] = None,
        event_type: Optional[str] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
    ) -> List[Dict[str, Any]]:
        events, _ = self.list_events(
            camera_id=camera_id,
            event_type=event_type,
            start_time=start_time,
            end_time=end_time,
            limit=10000,
            offset=0,
        )
        payload = [e.model_dump() for e in events]
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload
