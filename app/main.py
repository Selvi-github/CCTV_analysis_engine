"""FastAPI application entrypoint for CCTV Analytics Engine."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from app.api.cameras import router as cameras_router
from app.api.events import router as events_router
from app.api.health import router as health_router
from app.core.config import load_camera_configs, settings
from app.core.logging import get_logger, setup_logging
from app.core.pipeline import EngineManager
from app.database.models import create_db_session_factory
from app.database.repository import AnalyticsRepository

logger = get_logger(__name__)


def create_app(
    *,
    database_url: Optional[str] = None,
    auto_start_cameras: Optional[bool] = None,
    cameras_config_path: Optional[str] = None,
) -> FastAPI:
    """Application factory supporting both production and isolated test configurations."""
    setup_logging(settings.LOG_LEVEL)

    db_url = database_url or settings.DATABASE_URL
    auto_start = (
        auto_start_cameras
        if auto_start_cameras is not None
        else settings.AUTO_START_CAMERAS
    )
    cfg_path = cameras_config_path or settings.CAMERAS_CONFIG_PATH

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        for dir_path in (settings.OUTPUTS_DIR, settings.SNAPSHOTS_DIR, settings.CLIPS_DIR):
            Path(dir_path).mkdir(parents=True, exist_ok=True)

        session_factory = create_db_session_factory(db_url)
        repo = AnalyticsRepository(session_factory)
        engine = EngineManager(repository=repo)
        app.state.engine = engine

        if auto_start:
            # Load YAML/JSON camera configs first, then any persisted DB cameras
            seen_ids = set()
            for cam_cfg in load_camera_configs(cfg_path):
                seen_ids.add(cam_cfg.camera_id)
                try:
                    engine.add_camera(cam_cfg, start_worker=True)
                except Exception as exc:
                    logger.error("Failed to start configured camera '%s': %s", cam_cfg.camera_id, exc)

            for db_cam in repo.list_cameras():
                if db_cam.camera_id not in seen_ids:
                    try:
                        engine.add_camera(db_cam, start_worker=True)
                    except Exception as exc:
                        logger.error("Failed to resume DB camera '%s': %s", db_cam.camera_id, exc)

        logger.info("%s started", settings.APP_NAME)
        try:
            yield
        finally:
            engine.shutdown()
            logger.info("%s stopped", settings.APP_NAME)

    app = FastAPI(
        title=settings.APP_NAME,
        version="1.0.0",
        description="Real-time CCTV object detection, tracking, configurable rules, and event API.",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(cameras_router)
    app.include_router(events_router)
    app.include_router(health_router)

    outputs_path = Path(settings.OUTPUTS_DIR)
    outputs_path.mkdir(parents=True, exist_ok=True)
    app.mount("/outputs", StaticFiles(directory=str(outputs_path)), name="outputs")

    dashboard_path = Path("dashboard")
    if dashboard_path.exists():
        app.mount("/dashboard", StaticFiles(directory=str(dashboard_path), html=True), name="dashboard")

    @app.get("/", include_in_schema=False)
    def root_redirect():
        return RedirectResponse(url="/dashboard/index.html")

    return app


app = create_app()
