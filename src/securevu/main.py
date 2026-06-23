"""SecureVU PoC entry point."""

from __future__ import annotations

import argparse
import logging
import threading
import time
from multiprocessing import Manager, Process, Queue
from multiprocessing.shared_memory import SharedMemory

import uvicorn

from securevu.alerts.database import Database
from securevu.alerts.dispatcher import AlertDispatcher
from securevu.api.app import create_app
from securevu.config import load_config, resolve_path
from securevu.config_shared import init_shared_config, init_shared_globals
from securevu.frame_ipc import allocate_shm, copy_frame_from_shm, read_frame_seq
from securevu.streaming.webrtc import SharedFrameBuffer, WebRTCManager, register_webrtc_routes
from securevu.worker import camera_worker

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def _process_event_message(msg: dict, dispatcher: AlertDispatcher) -> None:
    if msg.get("clip_ready"):
        dispatcher.attach_clip(msg["event_id"], msg["clip_path"])
        return

    if msg.get("health_update"):
        dispatcher.record_health(msg["camera_id"], msg["status"])
        return

    from securevu.types import RuleEvent

    if "type" not in msg:
        return

    dispatcher.dispatch(
        RuleEvent(
            type=msg["type"],
            camera_id=msg["camera_id"],
            metadata=msg.get("metadata", {}),
        ),
        event_id=msg.get("event_id") if msg.get("clip_pending") else None,
    )


def _message_priority(msg: dict) -> int:
    if msg.get("clip_ready"):
        return 0
    if msg.get("health_update"):
        return 1
    return 2


def event_consumer(queue: Queue, dispatcher: AlertDispatcher) -> None:
    while True:
        try:
            msg = queue.get(timeout=1.0)
        except Exception:
            continue

        batch = [msg]
        while len(batch) < 200:
            try:
                batch.append(queue.get_nowait())
            except Exception:
                break

        batch.sort(key=_message_priority)
        for item in batch:
            try:
                _process_event_message(item, dispatcher)
            except Exception:
                logger.exception("Failed to process event queue message")


def main() -> None:
    parser = argparse.ArgumentParser(description="SecureVU PoC")
    parser.add_argument("--demo", action="store_true", help="Run single-camera webcam demo")
    args = parser.parse_args()

    config = load_config()
    data_dir = resolve_path(config.get("data_dir", "data"))
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "db").mkdir(parents=True, exist_ok=True)

    stream_w = int(config.get("stream_width", 640))
    stream_h = int(config.get("stream_height", 480))
    webrtc_fps = float(config.get("webrtc_fps", 24))

    cameras = [c for c in config.get("cameras", []) if c.get("enabled", False)]
    if not cameras:
        logger.warning("No enabled cameras in config/cameras.yaml — using demo mode on webcam")
        cameras = [
            {
                "id": "demo",
                "name": "Demo Webcam",
                "rtsp_url": "0",
                "enabled": True,
                "zones": [],
                "crowd_roi": {"points": []},
                "dwell_zones": [],
                "presence_regions": [],
                "line_cross": [],
            }
        ]

    if args.demo:
        cameras = [cameras[0]]
        cameras[0]["rtsp_url"] = "0"

    db = Database(data_dir / "db" / "securevu.db")
    dispatcher = AlertDispatcher(db)
    backfilled = db.backfill_clips(data_dir / "clips")
    if backfilled:
        logger.info("Backfilled clip_path for %d existing events", backfilled)
    event_queue: Queue = Queue()

    shm_blocks: dict[str, SharedMemory] = {}
    shm_names: dict[str, str] = {}
    for cam in cameras:
        shm = allocate_shm(stream_w, stream_h)
        shm_blocks[cam["id"]] = shm
        shm_names[cam["id"]] = shm.name
        logger.info("Allocated shared memory '%s' for camera %s", shm.name, cam["id"])

    manager = Manager()
    shared_config = init_shared_config(manager, cameras, config)
    shared_globals = init_shared_globals(manager, config)

    workers: list[Process] = []
    for cam in cameras:
        p = Process(
            target=camera_worker,
            args=(cam, config, event_queue, shm_names[cam["id"]], shared_config, shared_globals),
            name=f"worker-{cam['id']}",
            daemon=True,
        )
        p.start()
        workers.append(p)
        logger.info("Started worker for camera %s", cam["id"])

    consumer = threading.Thread(
        target=event_consumer,
        args=(event_queue, dispatcher),
        daemon=True,
    )
    consumer.start()

    clips_dir = data_dir / "clips"

    def sync_clips_loop() -> None:
        while True:
            time.sleep(10)
            try:
                updated = db.backfill_clips(clips_dir)
                if updated:
                    logger.info("Periodic clip sync attached %d events", updated)
            except Exception:
                logger.exception("Periodic clip sync failed")

    threading.Thread(target=sync_clips_loop, daemon=True).start()

    frame_buffer = SharedFrameBuffer()
    last_seq_per_camera: dict[str, int] = {cam["id"]: -1 for cam in cameras}
    sync_interval = 1.0 / webrtc_fps

    def sync_frames() -> None:
        while True:
            for cam_id, shm in shm_blocks.items():
                seq = read_frame_seq(shm)
                if seq == last_seq_per_camera[cam_id]:
                    continue
                last_seq_per_camera[cam_id] = seq
                frame = copy_frame_from_shm(shm, stream_w, stream_h)
                frame_buffer.set_frame_sync(cam_id, frame)
            time.sleep(sync_interval)

    threading.Thread(target=sync_frames, daemon=True).start()

    app = create_app(dispatcher, cameras, shared_config, shared_globals, config)
    webrtc = WebRTCManager(
        frame_buffer,
        max_streams=config.get("webrtc_max_streams", 4),
        webrtc_fps=int(webrtc_fps),
    )
    register_webrtc_routes(app, webrtc)

    host = config.get("api_host", "0.0.0.0")
    port = config.get("api_port", 8000)
    logger.info("Starting API on %s:%s", host, port)
    logger.info("Open http://%s:%s for live viewer", host if host != "0.0.0.0" else "localhost", port)
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
