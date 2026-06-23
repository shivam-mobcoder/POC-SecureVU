"""RTSP / video capture with reconnect."""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Iterator

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class RTSPReader:
    def __init__(
        self,
        source: str,
        reconnect_delay: float = 2.0,
        max_reconnect_delay: float = 30.0,
    ) -> None:
        self.source = source
        self.reconnect_delay = reconnect_delay
        self.max_reconnect_delay = max_reconnect_delay
        self._cap: cv2.VideoCapture | None = None
        self._latest_frame: np.ndarray | None = None
        self._frame_seq: int = 0
        self._running = False
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def _open(self) -> bool:
        if self._cap is not None:
            self._cap.release()
        if self.source.startswith("rtsp://"):
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
        self._cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
        if self._cap.isOpened():
            logger.info("Connected to %s", self.source)
            return True
        logger.warning("Failed to open %s", self.source)
        return False

    def _reader_loop(self) -> None:
        delay = self.reconnect_delay
        while self._running:
            if self._cap is None or not self._cap.isOpened():
                if not self._open():
                    time.sleep(delay)
                    delay = min(delay * 1.5, self.max_reconnect_delay)
                    continue
                delay = self.reconnect_delay

            ok, frame = self._cap.read()
            if ok and frame is not None:
                with self._lock:
                    self._latest_frame = frame
                    self._frame_seq += 1
                continue

            logger.warning("Frame read failed for %s, reconnecting...", self.source)
            self._open()
            time.sleep(delay)
            delay = min(delay * 1.5, self.max_reconnect_delay)

    def _ensure_running(self) -> None:
        if not self._running:
            self._running = True
            self._thread = threading.Thread(target=self._reader_loop, daemon=True)
            self._thread.start()

    def read(self) -> np.ndarray | None:
        self._ensure_running()
        with self._lock:
            return self._latest_frame

    def get_frame_seq(self) -> int:
        with self._lock:
            return self._frame_seq

    def frames(self) -> Iterator[tuple[np.ndarray, int]]:
        """Yield (frame, seq) only when the reader delivers a new frame."""
        self._ensure_running()
        last_yielded_seq = -1
        while True:
            with self._lock:
                frame = self._latest_frame
                seq = self._frame_seq
            if frame is not None and seq != last_yielded_seq:
                last_yielded_seq = seq
                yield frame, seq
            else:
                time.sleep(0.001)

    def release(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._cap is not None:
            self._cap.release()
            self._cap = None
