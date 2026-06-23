#!/usr/bin/env python3
"""Download and validate SecureVU ONNX models."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"

MODELS = {
    "yolov8n.onnx": {
        "url": "https://huggingface.co/Kalray/yolov8/resolve/main/yolov8n.onnx",
        "sha256": "65158dad735be799c2466fa15e260c09558080bd530b42a8d0c3d1b419afd8b5",
        "min_bytes": 10_000_000,
    },
    "face_detection_yunet_2023mar.onnx": {
        "url": "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "sha256": None,
        "min_bytes": 200_000,
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path) -> None:
    print(f"Downloading {url} -> {dest}")
    with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as response:
        response.raise_for_status()
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("wb") as f:
            for chunk in response.iter_bytes():
                f.write(chunk)


def validate_onnx(path: Path) -> None:
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    inputs = [i.name for i in session.get_inputs()]
    outputs = [o.name for o in session.get_outputs()]
    print(f"  OK {path.name}: inputs={inputs}, outputs={outputs}")


def main() -> int:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for filename, meta in MODELS.items():
        dest = MODELS_DIR / filename
        if dest.exists():
            size = dest.stat().st_size
            if size >= meta["min_bytes"]:
                if meta["sha256"] and sha256_file(dest) != meta["sha256"]:
                    print(f"Checksum mismatch for {filename}, re-downloading...")
                else:
                    print(f"Skipping {filename} (already exists, {size} bytes)")
                    try:
                        validate_onnx(dest)
                    except Exception as exc:
                        print(f"  Validation failed: {exc}, re-downloading...")
                        dest.unlink(missing_ok=True)
                    else:
                        continue
            else:
                print(f"File {filename} too small ({size} bytes), re-downloading...")
                dest.unlink(missing_ok=True)

        try:
            download_file(meta["url"], dest)
        except httpx.HTTPError as exc:
            print(f"ERROR: failed to download {filename}: {exc}", file=sys.stderr)
            return 1

        size = dest.stat().st_size
        if size < meta["min_bytes"]:
            print(f"ERROR: {filename} download incomplete ({size} bytes)", file=sys.stderr)
            dest.unlink(missing_ok=True)
            return 1

        if meta["sha256"] and sha256_file(dest) != meta["sha256"]:
            print(f"ERROR: checksum mismatch for {filename}", file=sys.stderr)
            dest.unlink(missing_ok=True)
            return 1

        validate_onnx(dest)

    print("All models ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
