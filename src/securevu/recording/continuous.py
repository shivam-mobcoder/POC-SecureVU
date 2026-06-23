"""Continuous recording via frame-fed FFmpeg pipe (single RTSP ingest)."""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


class ContinuousRecorder:
    def __init__(
        self,
        camera_id: str,
        output_dir: Path,
        width: int,
        height: int,
        fps: int = 10,
        segment_seconds: int = 300,
    ) -> None:
        self.camera_id = camera_id
        self.output_dir = output_dir / camera_id
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.width = width
        self.height = height
        self.fps = fps
        self.segment_seconds = segment_seconds
        self._process: subprocess.Popen | None = None

    def start(self) -> None:
        if self._process and self._process.poll() is None:
            return
        pattern = str(self.output_dir / "segment_%Y%m%d_%H%M%S.mp4")
        cmd = [
            "ffmpeg",
            "-y",
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{self.width}x{self.height}",
            "-r", str(self.fps),
            "-i", "pipe:0",
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-f", "segment",
            "-segment_time", str(self.segment_seconds),
            "-reset_timestamps", "1",
            "-strftime", "1",
            pattern,
        ]
        logger.info("Starting continuous recorder for %s (%dx%d)", self.camera_id, self.width, self.height)
        self._process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def write_frame(self, frame: np.ndarray) -> None:
        if self._process is None or self._process.poll() is not None:
            return
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            import cv2

            frame = cv2.resize(frame, (self.width, self.height))
        if self._process.stdin:
            try:
                self._process.stdin.write(frame.tobytes())
            except (BrokenPipeError, ValueError):
                logger.warning("Continuous recorder pipe closed for %s", self.camera_id)

    def stop(self) -> None:
        if self._process is None:
            return
        if self._process.stdin:
            try:
                self._process.stdin.close()
            except Exception:
                pass
        if self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
        self._process = None

    @property
    def running(self) -> bool:
        return self._process is not None and self._process.poll() is None
