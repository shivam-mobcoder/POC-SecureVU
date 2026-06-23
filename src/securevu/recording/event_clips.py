"""Event clip ring buffer with pre/post roll."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections import deque
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class EventClipRecorder:
    def __init__(
        self,
        camera_id: str,
        output_dir: Path,
        pre_seconds: float = 5.0,
        post_seconds: float = 10.0,
        buffer_fps: float = 10.0,
    ) -> None:
        self.camera_id = camera_id
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.pre_seconds = pre_seconds
        self.post_seconds = post_seconds
        self.buffer_fps = buffer_fps
        self._maxlen = int(pre_seconds * buffer_fps) + 1
        self._buffer: deque[tuple[float, np.ndarray]] = deque(maxlen=self._maxlen)
        self._pending: dict[str, dict] = {}
        self._lock = threading.Lock()

    def add_frame(self, frame: np.ndarray) -> None:
        with self._lock:
            self._buffer.append((time.time(), frame.copy()))

    def trigger(self, event_id: str | None = None) -> str:
        eid = event_id or str(uuid.uuid4())
        with self._lock:
            frames = [f for _, f in self._buffer]
        self._pending[eid] = {
            "frames": frames,
            "deadline": time.time() + self.post_seconds,
            "done": False,
        }
        return eid

    def tick(self, frame: np.ndarray) -> list[tuple[str, Path]]:
        self.add_frame(frame)
        completed: list[tuple[str, Path]] = []
        now = time.time()
        for eid, state in list(self._pending.items()):
            if state["done"]:
                continue
            state["frames"].append(frame.copy())
            if now >= state["deadline"]:
                path = self._write_clip(eid, state["frames"])
                state["done"] = True
                completed.append((eid, path))
                del self._pending[eid]
        return completed

    def _write_clip(self, event_id: str, frames: list[np.ndarray]) -> Path:
        if not frames:
            path = self.output_dir / f"{self.camera_id}_{event_id}.mp4"
            path.touch()
            return path
        h, w = frames[0].shape[:2]
        path = self.output_dir / f"{self.camera_id}_{event_id}.mp4"
        writer = cv2.VideoWriter(
            str(path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            self.buffer_fps,
            (w, h),
        )
        for f in frames:
            writer.write(f)
        writer.release()
        logger.info("Wrote event clip %s (%d frames)", path, len(frames))
        return path
