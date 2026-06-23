"""Per-camera worker process."""

from __future__ import annotations

import logging
import time
from dataclasses import asdict
from multiprocessing import Queue
from multiprocessing.shared_memory import SharedMemory
from typing import Any

import cv2
import numpy as np

from securevu.capture.rtsp_reader import RTSPReader
from securevu.config import resolve_path
from securevu.config_shared import read_shared_camera_config, resolve_recording_flags
from securevu.frame_ipc import shm_frame_view, write_frame_seq
from securevu.health.monitor import HealthMonitor
from securevu.pipeline.face_detector import FaceDetector
from securevu.pipeline.letterbox import letterbox_into, letterbox_meta
from securevu.pipeline.orchestrator import PipelineOrchestrator
from securevu.pipeline.person_detector import PersonDetector
from securevu.recording.continuous import ContinuousRecorder
from securevu.recording.event_clips import EventClipRecorder
from securevu.rules.coords import scale_camera_zones
from securevu.rules.engine import RuleEngine

logger = logging.getLogger(__name__)


def _build_rules(camera_config: dict[str, Any], global_config: dict[str, Any]) -> RuleEngine:
    return RuleEngine(camera_config, global_config)


def _build_pipeline(
    camera_config: dict[str, Any],
    global_config: dict[str, Any],
    person_model: str,
    face_model: str,
    person: PersonDetector | None = None,
    face: FaceDetector | None = None,
) -> PipelineOrchestrator:
    inference_size = global_config.get("inference_size", 640)
    if person is None:
        person = PersonDetector(
            model_path=person_model,
            confidence=global_config.get("person_confidence", 0.5),
            input_size=inference_size,
            onnx_threads=global_config.get("onnx_threads", 2),
        )
    if face is None:
        face = FaceDetector(
            model_path=face_model,
            confidence=global_config.get("face_confidence", 0.6),
            min_roi_size=global_config.get("face_min_roi_size", 40),
            head_crop_ratio=global_config.get("face_head_crop_ratio", 0.4),
            min_upscale_roi=global_config.get("face_min_upscale_roi", 128),
        )
    rules = _build_rules(camera_config, global_config)
    return PipelineOrchestrator(person, face, rules)


def _get_shared_entry(shared_config: Any | None, camera_id: str) -> Any | None:
    if shared_config is not None and camera_id in shared_config:
        return shared_config[camera_id]
    return None


def _ensure_recorder(
    *,
    continuous_on: bool,
    source: str,
    frame: Any,
    recorder: ContinuousRecorder | None,
    camera_id: str,
    data_dir: Any,
    record_fps: int,
) -> ContinuousRecorder | None:
    if continuous_on and recorder is None and source != "0":
        h, w = frame.shape[:2]
        recorder = ContinuousRecorder(
            camera_id=camera_id,
            output_dir=data_dir / "recordings",
            width=w,
            height=h,
            fps=record_fps,
        )
        recorder.start()
        logger.info("Continuous recording started for %s", camera_id)
    if not continuous_on and recorder is not None:
        recorder.stop()
        logger.info("Continuous recording stopped for %s", camera_id)
        recorder = None
    return recorder


def _draw_zone_overlays(
    target: np.ndarray,
    camera_config: dict[str, Any],
    crowd_threshold: int,
) -> None:
    def _draw_polygon(points: list[list[int]], color: tuple[int, int, int], label: str) -> None:
        if len(points) < 3:
            return
        pts = np.array(points, dtype=np.int32)
        cv2.polylines(target, [pts], isClosed=True, color=color, thickness=2)
        overlay = target.copy()
        cv2.fillPoly(overlay, [pts], color)
        cv2.addWeighted(overlay, 0.15, target, 0.85, 0, target)
        x, y = int(points[0][0]), int(points[0][1])
        cv2.putText(
            target,
            label,
            (max(5, x), max(15, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
        )

    for zone in camera_config.get("zones", []):
        name = zone.get("name", "zone")
        _draw_polygon(zone.get("points", []), (0, 0, 255), name)

    crowd_roi = camera_config.get("crowd_roi") or {}
    _draw_polygon(
        crowd_roi.get("points", []),
        (0, 255, 255),
        f"crowd>={crowd_threshold}",
    )

    for zone in camera_config.get("dwell_zones", []):
        name = zone.get("name", "dwell")
        _draw_polygon(zone.get("points", []), (0, 165, 255), name)

    for region in camera_config.get("presence_regions", []):
        name = region.get("name", "presence")
        _draw_polygon(region.get("points", []), (255, 0, 0), name)

    for line in camera_config.get("line_cross", []):
        start = line.get("start", [0, 0])
        end = line.get("end", [100, 100])
        name = line.get("name", "line")
        cv2.line(
            target,
            (int(start[0]), int(start[1])),
            (int(end[0]), int(end[1])),
            (255, 255, 0),
            2,
        )
        cv2.putText(
            target,
            name,
            (int(start[0]), max(15, int(start[1]) - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 0),
            1,
        )


def _draw_hud(target: np.ndarray, person_count: int) -> None:
    label = f"People: {person_count}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(label, font, scale, thickness)
    pad = 6
    x1, y1 = 8, 8
    x2, y2 = x1 + tw + pad * 2, y1 + th + baseline + pad * 2
    overlay = target.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, target, 0.45, 0, target)
    cv2.putText(target, label, (x1 + pad, y1 + th + pad), font, scale, (255, 255, 255), thickness)


def _draw_overlays(
    target: np.ndarray,
    persons: list[Any],
    faces: list[Any],
) -> None:
    for p in persons:
        cv2.rectangle(target, (p.x1, p.y1), (p.x2, p.y2), (255, 0, 0), 2)
        cv2.putText(
            target,
            f"person {p.confidence:.2f}",
            (p.x1, max(15, p.y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 0, 0),
            1,
        )
    for f in faces:
        cv2.rectangle(target, (f.x1, f.y1), (f.x2, f.y2), (0, 255, 0), 2)
        cv2.putText(
            target,
            f"face {f.confidence:.2f}",
            (f.x1, max(15, f.y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
        )


def _update_detection_overlays(
    result: Any,
    now: float,
    overlay_ttl: float,
    latest_persons: list[Any],
    latest_faces: list[Any],
    last_detection_time: float,
    *,
    faces_updated: bool = True,
) -> tuple[list[Any], list[Any], float]:
    if result.persons:
        faces = result.faces if faces_updated else latest_faces
        return result.persons, faces, now
    if now - last_detection_time < overlay_ttl:
        return latest_persons, latest_faces, last_detection_time
    return [], [], last_detection_time


def _prepare_stream_frame(
    frame: np.ndarray,
    buffer: np.ndarray,
    stream_w: int,
    stream_h: int,
    pad_dims: tuple[int, int, int, int] | None,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    native_h, native_w = frame.shape[:2]
    scale = min(stream_w / native_w, stream_h / native_h)
    new_w, new_h = int(native_w * scale), int(native_h * scale)
    pad_x = (stream_w - new_w) // 2
    pad_y = (stream_h - new_h) // 2
    if pad_dims != (pad_x, pad_y, new_w, new_h):
        buffer.fill(0)
        pad_dims = (pad_x, pad_y, new_w, new_h)
    resized = cv2.resize(frame, (new_w, new_h))
    buffer[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    return buffer, pad_dims


def camera_worker(
    camera_config: dict[str, Any],
    global_config: dict[str, Any],
    event_queue: Queue,
    shm_name: str | None,
    shared_config: Any | None = None,
    shared_globals: Any | None = None,
) -> None:
    camera_id = camera_config["id"]
    logging.basicConfig(
        level=logging.INFO,
        format=f"%(asctime)s [%(levelname)s] {camera_id}: %(message)s",
    )

    source = camera_config.get("rtsp_url", "0")
    analytics_fps = float(global_config.get("analytics_fps", 8))
    stream_fps = float(global_config.get("stream_fps", 24))
    record_fps = float(global_config.get("record_fps", 10))
    stream_w = int(global_config.get("stream_width", 640))
    stream_h = int(global_config.get("stream_height", 480))
    configured_inference_size = int(global_config.get("inference_size", 640))
    health_interval = global_config.get("health_check_interval", 30)
    overlay_ttl = float(global_config.get("overlay_ttl_seconds", 3.0))
    face_scan_stride = max(1, int(global_config.get("face_scan_stride", 1)))
    show_zone_overlay = bool(global_config.get("show_zone_overlay", False))
    crowd_threshold = int(global_config.get("crowd_threshold", 3))

    analytics_interval = 1.0 / analytics_fps
    stream_interval = 1.0 / stream_fps
    record_interval = 1.0 / record_fps

    person_model = str(resolve_path(global_config["models"]["person"]))
    face_model = str(resolve_path(global_config["models"]["face"]))
    data_dir = resolve_path(global_config.get("data_dir", "data"))

    shared_entry = _get_shared_entry(shared_config, camera_id)
    active_config = (
        read_shared_camera_config(camera_config, shared_entry)
        if shared_entry is not None
        else camera_config
    )

    person = PersonDetector(
        model_path=person_model,
        confidence=global_config.get("person_confidence", 0.5),
        input_size=configured_inference_size,
        onnx_threads=global_config.get("onnx_threads", 2),
    )
    inference_size = person.input_size
    face = FaceDetector(
        model_path=face_model,
        confidence=global_config.get("face_confidence", 0.6),
        min_roi_size=global_config.get("face_min_roi_size", 40),
        head_crop_ratio=global_config.get("face_head_crop_ratio", 0.4),
        min_upscale_roi=global_config.get("face_min_upscale_roi", 128),
    )
    pipeline = _build_pipeline(
        active_config,
        global_config,
        person_model,
        face_model,
        person=person,
        face=face,
    )

    health = HealthMonitor(
        camera_id=camera_id,
        min_fps=global_config.get("min_ingest_fps", 5),
    )

    clip_recorder = EventClipRecorder(
        camera_id=camera_id,
        output_dir=data_dir / "clips",
        pre_seconds=global_config.get("event_clip_pre_seconds", 5),
        post_seconds=global_config.get("event_clip_post_seconds", 10),
        buffer_fps=analytics_fps,
    )

    reader = RTSPReader(source)
    recorder: ContinuousRecorder | None = None
    last_analytics = 0.0
    last_stream = 0.0
    last_record = 0.0
    last_health = 0.0
    last_config_check = 0.0
    last_config_version = shared_entry.get("version", 1) if shared_entry is not None else 1
    last_detection_time = 0.0
    analytics_tick = 0
    continuous_on = False
    event_clips_on = False
    zones_scaled = False
    native_wh: tuple[int, int] | None = None
    analytics_wh = (stream_w, stream_h)
    pending_native_health = False

    shm: SharedMemory | None = None
    shm_seq = 0
    if shm_name:
        shm = SharedMemory(name=shm_name, create=False)

    CONFIG_CHECK_INTERVAL = 2.0

    stream_buffer = np.zeros((stream_h, stream_w, 3), dtype=np.uint8)
    inference_buffer = np.zeros((inference_size, inference_size, 3), dtype=np.uint8)
    pad_dims: tuple[int, int, int, int] | None = None
    latest_persons: list[Any] = []
    latest_faces: list[Any] = []

    logger.info("Worker started for %s", camera_id)

    try:
        for frame, _frame_seq in reader.frames():
            now = time.time()

            if now - last_config_check >= CONFIG_CHECK_INTERVAL:
                shared_entry = _get_shared_entry(shared_config, camera_id)
                continuous_on, event_clips_on = resolve_recording_flags(
                    camera_config, global_config, shared_entry, shared_globals
                )
                if shared_entry is not None:
                    current_version = shared_entry.get("version", 1)
                    if current_version != last_config_version:
                        active_config = read_shared_camera_config(camera_config, shared_entry)
                        if native_wh is not None and native_wh != analytics_wh:
                            active_config = scale_camera_zones(active_config, native_wh, analytics_wh)
                        pipeline.update_rules(_build_rules(active_config, global_config))
                        last_config_version = current_version
                        logger.info("Reloaded rules for %s (version %s)", camera_id, current_version)
                last_config_check = now

            if not zones_scaled:
                native_h, native_w = frame.shape[:2]
                native_wh = (native_w, native_h)
                if native_wh != analytics_wh:
                    active_config = scale_camera_zones(active_config, native_wh, analytics_wh)
                    pipeline.update_rules(_build_rules(active_config, global_config))
                    logger.info(
                        "Scaled zones for %s: %dx%d -> %dx%d",
                        camera_id,
                        native_w,
                        native_h,
                        stream_w,
                        stream_h,
                    )
                zones_scaled = True
                pending_native_health = True

            recorder = _ensure_recorder(
                continuous_on=continuous_on,
                source=source,
                frame=frame,
                recorder=recorder,
                camera_id=camera_id,
                data_dir=data_dir,
                record_fps=int(record_fps),
            )
            if continuous_on and recorder is not None and now - last_record >= record_interval:
                recorder.write_frame(frame)
                last_record = now

            run_stream = now - last_stream >= stream_interval
            run_analytics = now - last_analytics >= analytics_interval

            if not run_stream and not run_analytics:
                continue

            stream_frame, pad_dims = _prepare_stream_frame(
                frame, stream_buffer, stream_w, stream_h, pad_dims
            )

            if pending_native_health:
                status, _ = health.check(stream_frame)
                status_payload = asdict(status)
                if native_wh is not None:
                    status_payload["native_width"] = native_wh[0]
                    status_payload["native_height"] = native_wh[1]
                event_queue.put(
                    {
                        "health_update": True,
                        "camera_id": camera_id,
                        "status": status_payload,
                    }
                )
                pending_native_health = False

            if run_stream:
                display = stream_frame.copy()
                if show_zone_overlay:
                    _draw_zone_overlays(display, active_config, crowd_threshold)
                _draw_overlays(display, latest_persons, latest_faces)
                _draw_hud(display, len(latest_persons))
                if shm is not None:
                    shm_view = shm_frame_view(shm, stream_w, stream_h)
                    shm_view[:] = display
                    shm_seq = (shm_seq + 1) & 0xFFFFFFFF
                    write_frame_seq(shm, shm_seq)
                last_stream = now

            if not run_analytics:
                continue
            last_analytics = now
            analytics_tick += 1

            native_h, native_w = frame.shape[:2]
            inference_meta = letterbox_into(
                frame, inference_buffer, inference_size, inference_size, fill=114
            )
            stream_meta = letterbox_meta(native_w, native_h, stream_w, stream_h)

            if event_clips_on:
                for eid, path in clip_recorder.tick(stream_frame):
                    event_queue.put(
                        {
                            "event_id": eid,
                            "camera_id": camera_id,
                            "clip_path": str(path),
                            "clip_ready": True,
                        }
                    )

            if now - last_health >= health_interval:
                status, health_events = health.check(stream_frame)
                status_payload = asdict(status)
                if native_wh is not None:
                    status_payload["native_width"] = native_wh[0]
                    status_payload["native_height"] = native_wh[1]
                event_queue.put(
                    {
                        "health_update": True,
                        "camera_id": camera_id,
                        "status": status_payload,
                    }
                )
                for he in health_events:
                    event_queue.put(
                        {
                            "camera_id": he.camera_id,
                            "type": he.type,
                            "metadata": he.metadata,
                        }
                    )
                last_health = now

            run_face = analytics_tick % face_scan_stride == 0
            result = pipeline.process(
                camera_id,
                native_frame=frame,
                inference_frame=inference_buffer,
                inference_meta=inference_meta,
                stream_meta=stream_meta,
                run_face=run_face,
            )
            latest_persons, latest_faces, last_detection_time = _update_detection_overlays(
                result,
                now,
                overlay_ttl,
                latest_persons,
                latest_faces,
                last_detection_time,
                faces_updated=run_face,
            )

            for event in result.events:
                if event_clips_on:
                    event_id = clip_recorder.trigger()
                    event_queue.put(
                        {
                            "event_id": event_id,
                            "camera_id": event.camera_id,
                            "type": event.type,
                            "metadata": event.metadata,
                            "clip_pending": True,
                        }
                    )
                else:
                    event_queue.put(
                        {
                            "camera_id": event.camera_id,
                            "type": event.type,
                            "metadata": event.metadata,
                        }
                    )

    except KeyboardInterrupt:
        logger.info("Worker stopping for %s", camera_id)
    finally:
        if recorder is not None:
            recorder.stop()
        reader.release()
        if shm is not None:
            shm.close()
