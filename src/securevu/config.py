"""Configuration loading utilities."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]

RTSP_ENV_KEYS = ["RTSP_URL_1", "RTSP_URL_2", "RTSP_URL_3", "RTSP_URL_4"]


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open() as f:
        return yaml.safe_load(f) or {}


def _apply_rtsp_env_overrides(cameras: list[dict[str, Any]]) -> None:
    for i, cam in enumerate(cameras[:4]):
        if i < len(RTSP_ENV_KEYS):
            env_url = os.environ.get(RTSP_ENV_KEYS[i])
            if env_url:
                cam["rtsp_url"] = env_url


def load_config() -> dict[str, Any]:
    load_dotenv(ROOT / ".env")

    default = load_yaml(ROOT / "config" / "default.yaml")
    cameras_path = ROOT / "config" / "cameras.yaml"
    if not cameras_path.exists():
        cameras_path = ROOT / "config" / "cameras.example.yaml"
    cameras_cfg = load_yaml(cameras_path)
    cameras = cameras_cfg.get("cameras", [])
    _apply_rtsp_env_overrides(cameras)
    return {**default, "cameras": cameras}


def resolve_path(relative: str) -> Path:
    path = Path(relative)
    if not path.is_absolute():
        path = ROOT / path
    return path
