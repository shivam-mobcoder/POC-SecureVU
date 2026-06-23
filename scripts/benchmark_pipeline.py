#!/usr/bin/env python3
"""Measure worker loop, analytics, and pipeline latency."""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from securevu.capture.rtsp_reader import RTSPReader  # noqa: E402
from securevu.config import load_config, resolve_path  # noqa: E402
from securevu.pipeline.letterbox import letterbox_into, letterbox_meta  # noqa: E402
from securevu.pipeline.person_detector import PersonDetector  # noqa: E402
from securevu.worker import _build_pipeline, _prepare_stream_frame  # noqa: E402


def run_benchmark(source: str, duration: float, global_config: dict) -> dict[str, float]:
    reader = RTSPReader(source)
    stream_w = int(global_config.get("stream_width", 640))
    stream_h = int(global_config.get("stream_height", 480))
    person_model = str(resolve_path(global_config["models"]["person"]))
    face_model = str(resolve_path(global_config["models"]["face"]))
    configured_inference_size = int(global_config.get("inference_size", 640))
    inference_size = PersonDetector(
        person_model,
        input_size=configured_inference_size,
    ).input_size
    analytics_fps = float(global_config.get("analytics_fps", 8))
    stream_fps = float(global_config.get("stream_fps", 24))
    face_scan_stride = max(1, int(global_config.get("face_scan_stride", 1)))
    analytics_interval = 1.0 / analytics_fps
    stream_interval = 1.0 / stream_fps
    camera_config = {
        "id": "bench",
        "zones": [],
        "crowd_roi": {"points": []},
        "dwell_zones": [],
        "presence_regions": [],
        "line_cross": [],
    }
    pipeline = _build_pipeline(camera_config, global_config, person_model, face_model)

    stream_buffer = np.zeros((stream_h, stream_w, 3), dtype=np.uint8)
    inference_buffer = np.zeros((inference_size, inference_size, 3), dtype=np.uint8)
    pad_dims = None

    loop_count = 0
    stream_count = 0
    analytics_count = 0
    latencies: list[float] = []

    last_analytics = 0.0
    last_stream = 0.0
    analytics_tick = 0
    start = time.time()

    try:
        for frame, _seq in reader.frames():
            now = time.time()
            if now - start >= duration:
                break
            loop_count += 1

            run_stream = now - last_stream >= stream_interval
            run_analytics = now - last_analytics >= analytics_interval
            if not run_stream and not run_analytics:
                continue

            _prepare_stream_frame(frame, stream_buffer, stream_w, stream_h, pad_dims)

            if run_stream:
                stream_count += 1
                last_stream = now

            if not run_analytics:
                continue

            last_analytics = now
            analytics_count += 1
            analytics_tick += 1

            native_h, native_w = frame.shape[:2]
            inference_meta = letterbox_into(
                frame, inference_buffer, inference_size, inference_size, fill=114
            )
            stream_meta = letterbox_meta(native_w, native_h, stream_w, stream_h)

            t0 = time.perf_counter()
            pipeline.process(
                "bench",
                native_frame=frame,
                inference_frame=inference_buffer,
                inference_meta=inference_meta,
                stream_meta=stream_meta,
                run_face=analytics_tick % face_scan_stride == 0,
            )
            latencies.append(time.perf_counter() - t0)
    finally:
        reader.release()

    elapsed = max(time.time() - start, 0.001)
    return {
        "loop_per_sec": loop_count / elapsed,
        "stream_per_sec": stream_count / elapsed,
        "analytics_per_sec": analytics_count / elapsed,
        "mean_pipeline_ms": statistics.mean(latencies) * 1000 if latencies else 0.0,
        "p95_pipeline_ms": (
            statistics.quantiles(latencies, n=20)[-1] * 1000 if len(latencies) >= 20 else 0.0
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="SecureVU pipeline benchmark")
    parser.add_argument("--duration", type=float, default=30.0, help="Seconds per run")
    parser.add_argument("--source", default=None, help="RTSP URL or 0 for webcam")
    parser.add_argument("--camera-id", default=None, help="Use RTSP URL from config/cameras.yaml")
    args = parser.parse_args()

    config = load_config()
    source = args.source
    if args.camera_id:
        cameras = {c["id"]: c for c in config.get("cameras", [])}
        if args.camera_id not in cameras:
            raise SystemExit(f"Unknown camera id: {args.camera_id}")
        source = cameras[args.camera_id].get("rtsp_url", "0")
    if source is None:
        source = "0"

    print(f"Benchmarking camera={args.camera_id or 'direct'} duration={args.duration}s")
    print(
        f"Config: analytics_fps={config.get('analytics_fps')} "
        f"stream_fps={config.get('stream_fps')} "
        f"onnx_threads={config.get('onnx_threads')}"
    )

    results = run_benchmark(source, args.duration, config)
    print("\nResults:")
    for key, value in results.items():
        print(f"  {key}: {value:.2f}")


if __name__ == "__main__":
    main()
