#!/usr/bin/env python3
"""Test RTSP connectivity for configured cameras."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from securevu.config import RTSP_ENV_KEYS, load_config  # noqa: E402


def test_url(url: str, timeout_sec: float = 10.0) -> tuple[bool, str]:
    if url.startswith("rtsp://"):
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap.release()
        return False, "failed to open stream"

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
    import time

    deadline = time.time() + timeout_sec
    ok, frame = False, None
    while time.time() < deadline:
        ok, frame = cap.read()
        if ok and frame is not None:
            break
        time.sleep(0.2)

    cap.release()
    if not ok or frame is None:
        return False, f"no frame received within {timeout_sec}s"
    h, w = frame.shape[:2]
    return True, f"{w}x{h}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Test RTSP camera connectivity")
    parser.add_argument("--cam", type=int, choices=[1, 2, 3, 4], help="Test single channel (1-4)")
    parser.add_argument("--timeout", type=float, default=10.0, help="Seconds to wait for first frame")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    config = load_config()
    all_cameras = config.get("cameras", [])

    if args.cam:
        idx = args.cam - 1
        if idx >= len(all_cameras):
            print(f"ERROR: camera channel {args.cam} not found in config", file=sys.stderr)
            return 1
        cameras = [all_cameras[idx]]
    else:
        cameras = [c for c in all_cameras if c.get("enabled", False)]

    if not cameras:
        print("ERROR: no enabled cameras in config/cameras.yaml", file=sys.stderr)
        return 1

    failed = 0
    for i, cam in enumerate(cameras):
        cam_id = cam.get("id", f"cam{i + 1}")
        url = cam.get("rtsp_url", "")
        env_key = RTSP_ENV_KEYS[i] if i < len(RTSP_ENV_KEYS) else "?"
        source = f"{cam_id} ({env_key})"
        print(f"Testing {source}...")
        if not url:
            print(f"  FAIL — no rtsp_url configured")
            failed += 1
            continue
        ok, msg = test_url(url, timeout_sec=args.timeout)
        if ok:
            print(f"  OK — resolution {msg}")
        else:
            print(f"  FAIL — {msg}")
            failed += 1

    if failed:
        print(f"\n{failed} camera(s) failed")
        return 1
    print(f"\nAll {len(cameras)} camera(s) connected successfully")
    return 0


if __name__ == "__main__":
    sys.exit(main())
