"""Letterbox coordinate transforms between canvas sizes."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from securevu.types import Detection


@dataclass(frozen=True)
class LetterboxMeta:
    native_w: int
    native_h: int
    dst_w: int
    dst_h: int
    scale: float
    pad_x: int
    pad_y: int


def letterbox_meta(native_w: int, native_h: int, dst_w: int, dst_h: int) -> LetterboxMeta:
    scale = min(dst_w / native_w, dst_h / native_h)
    new_w, new_h = int(native_w * scale), int(native_h * scale)
    pad_x = (dst_w - new_w) // 2
    pad_y = (dst_h - new_h) // 2
    return LetterboxMeta(native_w, native_h, dst_w, dst_h, scale, pad_x, pad_y)


def letterbox_into(
    frame: np.ndarray,
    buffer: np.ndarray,
    dst_w: int,
    dst_h: int,
    fill: int = 0,
) -> LetterboxMeta:
    native_h, native_w = frame.shape[:2]
    meta = letterbox_meta(native_w, native_h, dst_w, dst_h)
    new_w = int(native_w * meta.scale)
    new_h = int(native_h * meta.scale)
    buffer.fill(fill)
    resized = cv2.resize(frame, (new_w, new_h))
    buffer[meta.pad_y : meta.pad_y + new_h, meta.pad_x : meta.pad_x + new_w] = resized
    return meta


def map_point(x: float, y: float, src: LetterboxMeta, dst: LetterboxMeta) -> tuple[int, int]:
    nx = (x - src.pad_x) / src.scale
    ny = (y - src.pad_y) / src.scale
    return int(nx * dst.scale + dst.pad_x), int(ny * dst.scale + dst.pad_y)


def map_detection(det: Detection, src: LetterboxMeta, dst: LetterboxMeta) -> Detection:
    x1, y1 = map_point(det.x1, det.y1, src, dst)
    x2, y2 = map_point(det.x2, det.y2, src, dst)
    return Detection(
        x1=max(0, min(x1, x2)),
        y1=max(0, min(y1, y2)),
        x2=min(dst.dst_w, max(x1, x2)),
        y2=min(dst.dst_h, max(y1, y2)),
        confidence=det.confidence,
        label=det.label,
    )


def map_detections(
    detections: list[Detection],
    src: LetterboxMeta,
    dst: LetterboxMeta,
) -> list[Detection]:
    return [map_detection(d, src, dst) for d in detections]
