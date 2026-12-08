"""Application settings and camera/rule YAML & JSON configuration loader/validator."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Global application settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "CCTV Analytics Engine"
    LOG_LEVEL: str = "INFO"
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000

    # Detection & Inference
    MODEL_PATH: str = "yolov8n.pt"
    DEVICE: str = "cpu"
    DEFAULT_CONFIDENCE: float = 0.35
    IMG_SIZE: int = 640
    FRAME_SKIP: int = 1
    MIN_BOX_AREA: int = 400  # Ignore tiny noisy detections (< 20x20 px)
    MIN_TRACK_HITS: int = 2  # Track stability check before firing rules
    DEBUG_TRAJECTORIES: bool = False

    # Ingestion & Buffering
    INGESTION_QUEUE_SIZE: int = 30
    RTSP_RECONNECT_INITIAL_DELAY: float = 1.0
    RTSP_RECONNECT_MAX_DELAY: float = 30.0
    RTSP_RECONNECT_BACKOFF_FACTOR: float = 2.0
    RTSP_READ_TIMEOUT_SECONDS: float = 5.0

    # Event Clips & Snapshots
    CLIP_PRE_SECONDS: float = 3.0
    CLIP_POST_SECONDS: float = 4.0
    RING_BUFFER_FPS: int = 15

    # Storage & Paths
    DATABASE_URL: str = "sqlite:///./outputs/cctv_analytics.db"
    OUTPUTS_DIR: str = "outputs"
    SNAPSHOTS_DIR: str = "outputs/snapshots"
    CLIPS_DIR: str = "outputs/clips"
    CAMERAS_CONFIG_PATH: str = "configs/cameras.yaml"
    AUTO_START_CAMERAS: bool = True


settings = Settings()


# ---------------------------------------------------------------------------
# Camera & Rule Configuration Models
# ---------------------------------------------------------------------------

Point = Tuple[int, int]


class TimeWindowConfig(BaseModel):
    """Optional active time window in HH:MM 24-hour format (supports overnight)."""

    start: str = Field(..., description="Start time in HH:MM format, e.g. '22:00'")
    end: str = Field(..., description="End time in HH:MM format, e.g. '06:00'")

    @field_validator("start", "end")
    @classmethod
    def validate_hhmm(cls, value: str) -> str:
        parts = value.strip().split(":")
        if len(parts) != 2:
            raise ValueError(f"Time '{value}' must be in HH:MM format")
        hour, minute = int(parts[0]), int(parts[1])
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            raise ValueError(f"Time '{value}' has out-of-range hour/minute")
        return f"{hour:02d}:{minute:02d}"


class ZoneIntrusionRuleConfig(BaseModel):
    """Configuration for polygon zone intrusion detection."""

    enabled: bool = False
    name: str = "restricted_zone"
    polygon: List[Point] = Field(default_factory=list)
    allowed_time_window: Optional[TimeWindowConfig] = None
    min_confidence: float = Field(default=0.35, ge=0.0, le=1.0)
    target_classes: List[str] = Field(default_factory=lambda: ["person"])
    cooldown_seconds: float = Field(default=10.0, ge=0.0)

    @model_validator(mode="after")
    def check_polygon_if_enabled(self) -> "ZoneIntrusionRuleConfig":
        if self.enabled and len(self.polygon) < 3:
            raise ValueError("Enabled zone_intrusion rule requires at least 3 polygon points")
        return self


class LineCrossingRuleConfig(BaseModel):
    """Configuration for virtual line crossing detection with IN/OUT direction."""

    enabled: bool = False
    name: str = "entry_line"
    start_point: Point = (0, 0)
    end_point: Point = (0, 0)
    min_confidence: float = Field(default=0.35, ge=0.0, le=1.0)
    target_classes: List[str] = Field(
        default_factory=lambda: ["person", "car", "truck", "motorcycle", "bicycle"]
    )
    cooldown_seconds: float = Field(default=2.0, ge=0.0)

    @model_validator(mode="after")
    def check_line_if_enabled(self) -> "LineCrossingRuleConfig":
        if self.enabled and self.start_point == self.end_point:
            raise ValueError("Enabled line_crossing rule requires distinct start_point and end_point")
        return self


class LoiteringRuleConfig(BaseModel):
    """Configuration for polygon loitering detection."""

    enabled: bool = False
    name: str = "loitering_zone"
    polygon: List[Point] = Field(default_factory=list)
    duration_seconds: float = Field(default=30.0, gt=0.0)
    min_confidence: float = Field(default=0.35, ge=0.0, le=1.0)
    target_classes: List[str] = Field(default_factory=lambda: ["person"])
    allowed_time_window: Optional[TimeWindowConfig] = None

    @model_validator(mode="after")
    def check_polygon_if_enabled(self) -> "LoiteringRuleConfig":
        if self.enabled and len(self.polygon) < 3:
            raise ValueError("Enabled loitering rule requires at least 3 polygon points")
        return self


class RulesConfig(BaseModel):
    """Container for all per-camera surveillance rules."""

    zone_intrusion: Optional[ZoneIntrusionRuleConfig] = None
    line_crossing: Optional[LineCrossingRuleConfig] = None
    loitering: Optional[LoiteringRuleConfig] = None


class SourceConfig(BaseModel):
    """Video input source configuration."""

    type: Literal["file", "rtsp"]
    uri: str = Field(..., min_length=1)
    loop_file: bool = False

    @model_validator(mode="after")
    def validate_rtsp_uri(self) -> "SourceConfig":
        if self.type == "rtsp" and not self.uri.lower().startswith(("rtsp://", "rtsps://")):
            raise ValueError("RTSP source uri must start with 'rtsp://' or 'rtsps://'")
        return self


def redact_rtsp_credentials(uri: str) -> str:
    """Mask userinfo (username:password@) in RTSP URLs for safe logging/API display."""
    return re.sub(r"(rtsps?://)([^/@:]+):([^/@]+)@", r"\1\2:***@", uri, flags=re.IGNORECASE)


class CameraConfig(BaseModel):
    """Complete configuration for a single camera."""

    camera_id: str = Field(..., min_length=1, pattern=r"^[a-zA-Z0-9_-]+$")
    name: Optional[str] = None
    enabled: bool = True
    source: SourceConfig
    rules: RulesConfig = Field(default_factory=RulesConfig)
    confidence_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    frame_skip: Optional[int] = Field(default=None, ge=1)
    min_box_area: Optional[int] = Field(default=None, ge=0)


class CamerasFileConfig(BaseModel):
    """Root schema for configs/cameras.yaml or cameras.json."""

    cameras: List[CameraConfig] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_unique_ids(self) -> "CamerasFileConfig":
        seen = set()
        for cam in self.cameras:
            if cam.camera_id in seen:
                raise ValueError(f"Duplicate camera_id '{cam.camera_id}' in configuration")
            seen.add(cam.camera_id)
        return self


def load_camera_configs(path: str | Path) -> List[CameraConfig]:
    """Load and validate camera configurations from a YAML or JSON file."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        return []

    raw_text = cfg_path.read_text(encoding="utf-8")
    if cfg_path.suffix.lower() == ".json":
        raw_data = json.loads(raw_text)
    else:
        raw_data = yaml.safe_load(raw_text) or {}

    # Support either {cameras: [...]} or a single camera dict {camera_id: ...}
    if isinstance(raw_data, dict) and "camera_id" in raw_data and "cameras" not in raw_data:
        raw_data = {"cameras": [raw_data]}

    parsed = CamerasFileConfig.model_validate(raw_data)
    return parsed.cameras


def validate_camera_config(data: Dict) -> CameraConfig:
    """Validate a single camera configuration dictionary."""
    return CameraConfig.model_validate(data)
