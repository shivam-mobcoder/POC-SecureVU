"""FastAPI REST API."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from securevu.alerts.dispatcher import AlertDispatcher
from securevu.config import ROOT, load_yaml
from securevu.config_shared import (
    GLOBAL_RECORDING_KEYS,
    RECORDING_KEYS,
    ZONE_KEYS,
    bump_all_versions,
    resolve_recording_flags,
)

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


def create_app(
    dispatcher: AlertDispatcher,
    camera_configs: list[dict[str, Any]],
    shared_config: Any | None = None,
    shared_globals: Any | None = None,
    global_config: dict[str, Any] | None = None,
) -> FastAPI:
    app = FastAPI(title="SecureVU PoC", version="0.1.0")
    app.state.dispatcher = dispatcher
    app.state.camera_configs = {c["id"]: c for c in camera_configs}
    app.state.shared_config = shared_config
    app.state.shared_globals = shared_globals
    app.state.global_config = global_config or {}

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def viewer() -> FileResponse:
        index = STATIC_DIR / "index.html"
        if not index.exists():
            raise HTTPException(status_code=404, detail="Viewer UI not found")
        return FileResponse(index)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    def _camera_recording_status(cam_id: str, cfg: dict[str, Any]) -> dict[str, bool]:
        shared_entry = None
        if app.state.shared_config is not None and cam_id in app.state.shared_config:
            shared_entry = app.state.shared_config[cam_id]
        continuous, event_clips = resolve_recording_flags(
            cfg, app.state.global_config, shared_entry, app.state.shared_globals
        )
        return {"continuous_recording": continuous, "event_clip_recording": event_clips}

    @app.get("/cameras")
    def list_cameras() -> list[dict[str, Any]]:
        health_rows = {h["camera_id"]: h for h in dispatcher.db.get_all_health()}
        result = []
        for cam_id, cfg in app.state.camera_configs.items():
            h = health_rows.get(cam_id)
            recording = _camera_recording_status(cam_id, cfg)
            health_status = h["status"] if h else None
            result.append(
                {
                    "id": cam_id,
                    "name": cfg.get("name", cam_id),
                    "enabled": cfg.get("enabled", False),
                    "continuous_recording": recording["continuous_recording"],
                    "event_clip_recording": recording["event_clip_recording"],
                    "health": health_status,
                    "stream_width": int(app.state.global_config.get("stream_width", 640)),
                    "stream_height": int(app.state.global_config.get("stream_height", 480)),
                    "native_width": health_status.get("native_width") if health_status else None,
                    "native_height": health_status.get("native_height") if health_status else None,
                }
            )
        return result

    @app.get("/settings/recording")
    def get_recording_settings() -> dict[str, bool]:
        if app.state.shared_globals is None:
            return {
                "continuous_recording_enabled": bool(
                    app.state.global_config.get("continuous_recording_enabled", True)
                ),
                "event_clip_recording_enabled": bool(
                    app.state.global_config.get("event_clip_recording_enabled", True)
                ),
            }
        return {
            "continuous_recording_enabled": bool(
                app.state.shared_globals.get("continuous_recording_enabled", True)
            ),
            "event_clip_recording_enabled": bool(
                app.state.shared_globals.get("event_clip_recording_enabled", True)
            ),
        }

    @app.put("/settings/recording")
    def update_recording_settings(body: dict[str, Any]) -> dict[str, bool]:
        if app.state.shared_globals is None:
            raise HTTPException(status_code=503, detail="Recording settings unavailable")

        for key in GLOBAL_RECORDING_KEYS:
            if key in body:
                app.state.shared_globals[key] = bool(body[key])

        if app.state.shared_config is not None:
            bump_all_versions(app.state.shared_config)

        return get_recording_settings()

    @app.get("/cameras/{camera_id}/recording")
    def get_camera_recording(camera_id: str) -> dict[str, bool]:
        cfg = app.state.camera_configs.get(camera_id)
        if not cfg:
            raise HTTPException(status_code=404, detail="Camera not found")
        return _camera_recording_status(camera_id, cfg)

    @app.put("/cameras/{camera_id}/recording")
    def update_camera_recording(camera_id: str, body: dict[str, Any]) -> dict[str, bool]:
        cfg = app.state.camera_configs.get(camera_id)
        if not cfg:
            raise HTTPException(status_code=404, detail="Camera not found")

        for key in RECORDING_KEYS:
            if key in body:
                cfg[key] = bool(body[key])

        _persist_camera_configs(list(app.state.camera_configs.values()))

        if app.state.shared_config is not None and camera_id in app.state.shared_config:
            entry = app.state.shared_config[camera_id]
            for key in RECORDING_KEYS:
                if key in body:
                    entry[key] = body[key]
            entry["version"] = entry.get("version", 1) + 1

        return _camera_recording_status(camera_id, cfg)

    @app.get("/events")
    def list_events(
        camera_id: str | None = None,
        event_type: str | None = None,
        since: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        return dispatcher.get_events(
            camera_id=camera_id,
            event_type=event_type,
            since=since,
            limit=limit,
            offset=offset,
        )

    @app.get("/events/{event_id}")
    def get_event(event_id: str) -> dict[str, Any]:
        event = dispatcher.get_event(event_id)
        if not event:
            raise HTTPException(status_code=404, detail="Event not found")
        return event

    @app.get("/events/{event_id}/clip")
    def get_event_clip(event_id: str) -> FileResponse:
        event = dispatcher.get_event(event_id)
        if not event or not event.get("clip_path"):
            raise HTTPException(status_code=404, detail="Clip not found")
        path = Path(event["clip_path"])
        if not path.exists():
            raise HTTPException(status_code=404, detail="Clip file missing")
        return FileResponse(path, media_type="video/mp4", filename=path.name)

    @app.get("/cameras/{camera_id}/zones")
    def get_zones(camera_id: str) -> dict[str, Any]:
        cfg = app.state.camera_configs.get(camera_id)
        if not cfg:
            raise HTTPException(status_code=404, detail="Camera not found")
        return {
            "zones": cfg.get("zones", []),
            "crowd_roi": cfg.get("crowd_roi"),
            "dwell_zones": cfg.get("dwell_zones", []),
            "presence_regions": cfg.get("presence_regions", []),
            "line_cross": cfg.get("line_cross", []),
        }

    @app.put("/cameras/{camera_id}/zones")
    def update_zones(camera_id: str, body: dict[str, Any]) -> dict[str, str]:
        cfg = app.state.camera_configs.get(camera_id)
        if not cfg:
            raise HTTPException(status_code=404, detail="Camera not found")
        for key in ZONE_KEYS:
            if key in body:
                cfg[key] = body[key]
        _persist_camera_configs(list(app.state.camera_configs.values()))

        if app.state.shared_config is not None and camera_id in app.state.shared_config:
            entry = app.state.shared_config[camera_id]
            for key in ZONE_KEYS:
                if key in body:
                    entry[key] = body[key]
            entry["version"] = entry.get("version", 1) + 1

        return {"status": "updated"}

    @app.get("/cameras/{camera_id}/health")
    def get_camera_health(camera_id: str) -> dict[str, Any]:
        health = dispatcher.db.get_health(camera_id)
        if not health:
            raise HTTPException(status_code=404, detail="Health data not available")
        return health

    return app


def _persist_camera_configs(cameras: list[dict[str, Any]]) -> None:
    path = ROOT / "config" / "cameras.yaml"
    existing = load_yaml(path).get("cameras", [])
    updates = {cam["id"]: cam for cam in cameras}
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    for cam in existing:
        cam_id = cam.get("id")
        if cam_id in updates:
            merged.append(updates[cam_id])
            seen.add(cam_id)
        else:
            merged.append(cam)
            if cam_id:
                seen.add(cam_id)
    for cam in cameras:
        if cam.get("id") not in seen:
            merged.append(cam)
    with path.open("w") as f:
        yaml.dump({"cameras": merged}, f, default_flow_style=False)
