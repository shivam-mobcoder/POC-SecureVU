"""Camera health monitoring."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from securevu.types import RuleEvent


@dataclass
class HealthStatus:
    fps: float = 0.0
    brightness: float = 0.0
    blur_score: float = 0.0
    frozen: bool = False
    black_frame: bool = False
    blur: bool = False
    fps_low: bool = False
    issues: list[str] = field(default_factory=list)


class HealthMonitor:
    def __init__(
        self,
        camera_id: str,
        min_fps: float = 5.0,
        black_threshold: float = 10.0,
        blur_threshold: float = 50.0,
        frozen_threshold: float = 0.5,
    ) -> None:
        self.camera_id = camera_id
        self.min_fps = min_fps
        self.black_threshold = black_threshold
        self.blur_threshold = blur_threshold
        self.frozen_threshold = frozen_threshold
        self._prev_gray: np.ndarray | None = None
        self._frame_times: list[float] = []
        self._last_status = HealthStatus()
        self._last_issues: set[str] = set()

    def _compute_fps(self) -> float:
        now = time.time()
        self._frame_times.append(now)
        self._frame_times = [t for t in self._frame_times if now - t <= 5.0]
        if len(self._frame_times) < 2:
            return 0.0
        return (len(self._frame_times) - 1) / (self._frame_times[-1] - self._frame_times[0])

    def check(self, frame: np.ndarray) -> tuple[HealthStatus, list[RuleEvent]]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness = float(np.mean(gray))
        blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        fps = self._compute_fps()

        frozen = False
        if self._prev_gray is not None and self._prev_gray.shape == gray.shape:
            diff = np.mean(cv2.absdiff(gray, self._prev_gray))
            frozen = diff < self.frozen_threshold
        self._prev_gray = gray.copy()

        black_frame = brightness < self.black_threshold
        blur = blur_score < self.blur_threshold
        fps_low = fps > 0 and fps < self.min_fps

        issues: list[str] = []
        if frozen:
            issues.append("frozen_frame")
        if black_frame:
            issues.append("black_frame")
        if blur:
            issues.append("blur")
        if fps_low:
            issues.append("fps_low")

        status = HealthStatus(
            fps=round(fps, 2),
            brightness=round(brightness, 2),
            blur_score=round(blur_score, 2),
            frozen=frozen,
            black_frame=black_frame,
            blur=blur,
            fps_low=fps_low,
            issues=issues,
        )
        self._last_status = status

        events: list[RuleEvent] = []
        current_issues = set(issues)
        if current_issues != self._last_issues:
            if current_issues:
                events.append(
                    RuleEvent(
                        type="camera_health_degraded",
                        camera_id=self.camera_id,
                        metadata={
                            "issues": issues,
                            "fps": status.fps,
                            "brightness": status.brightness,
                        },
                    )
                )
            self._last_issues = current_issues
        return status, events

    @property
    def last_status(self) -> HealthStatus:
        return self._last_status
