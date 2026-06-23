"""Shared multiprocessing config for zone and recording hot-reload."""

from __future__ import annotations

from typing import Any

ZONE_KEYS = ("zones", "crowd_roi", "dwell_zones", "presence_regions", "line_cross")
RECORDING_KEYS = ("continuous_recording", "event_clip_recording")
GLOBAL_RECORDING_KEYS = ("continuous_recording_enabled", "event_clip_recording_enabled")


def _default_continuous(global_config: dict[str, Any]) -> bool:
    return bool(global_config.get("continuous_recording_enabled", True))


def _default_event_clips(global_config: dict[str, Any]) -> bool:
    return bool(global_config.get("event_clip_recording_enabled", True))


def camera_snapshot(camera_config: dict[str, Any], global_config: dict[str, Any]) -> dict[str, Any]:
    return {
        "zones": camera_config.get("zones", []),
        "crowd_roi": camera_config.get("crowd_roi", {}),
        "dwell_zones": camera_config.get("dwell_zones", []),
        "presence_regions": camera_config.get("presence_regions", []),
        "line_cross": camera_config.get("line_cross", []),
        "continuous_recording": camera_config.get("continuous_recording", _default_continuous(global_config)),
        "event_clip_recording": camera_config.get("event_clip_recording", _default_event_clips(global_config)),
        "version": 1,
    }


def init_shared_globals(manager: Any, global_config: dict[str, Any]) -> Any:
    return manager.dict(
        {
            "continuous_recording_enabled": _default_continuous(global_config),
            "event_clip_recording_enabled": _default_event_clips(global_config),
        }
    )


def init_shared_config(
    manager: Any,
    cameras: list[dict[str, Any]],
    global_config: dict[str, Any],
) -> Any:
    shared = manager.dict()
    for cam in cameras:
        shared[cam["id"]] = manager.dict(camera_snapshot(cam, global_config))
    return shared


def read_shared_camera_config(
    camera_config: dict[str, Any],
    shared_entry: Any,
) -> dict[str, Any]:
    merged = dict(camera_config)
    for key in ZONE_KEYS + RECORDING_KEYS:
        if key in shared_entry:
            merged[key] = shared_entry[key]
    return merged


def resolve_recording_flags(
    camera_config: dict[str, Any],
    global_config: dict[str, Any],
    shared_entry: Any | None,
    shared_globals: Any | None,
) -> tuple[bool, bool]:
    global_continuous = _default_continuous(global_config)
    global_clips = _default_event_clips(global_config)
    if shared_globals is not None:
        global_continuous = bool(shared_globals.get("continuous_recording_enabled", global_continuous))
        global_clips = bool(shared_globals.get("event_clip_recording_enabled", global_clips))

    cam_continuous = camera_config.get("continuous_recording", global_continuous)
    cam_clips = camera_config.get("event_clip_recording", global_clips)
    if shared_entry is not None:
        if "continuous_recording" in shared_entry:
            cam_continuous = bool(shared_entry["continuous_recording"])
        if "event_clip_recording" in shared_entry:
            cam_clips = bool(shared_entry["event_clip_recording"])

    return bool(global_continuous and cam_continuous), bool(global_clips and cam_clips)


def bump_all_versions(shared_config: Any) -> None:
    for cam_id in list(shared_config.keys()):
        entry = shared_config[cam_id]
        entry["version"] = entry.get("version", 1) + 1
