"""YuNet face detection on person ROIs (native-resolution crops)."""

from __future__ import annotations

import cv2
import numpy as np

from securevu.types import Detection


class FaceDetector:
    def __init__(
        self,
        model_path: str,
        confidence: float = 0.6,
        min_roi_size: int = 40,
        head_crop_ratio: float = 0.4,
        min_upscale_roi: int = 128,
        input_size: tuple[int, int] = (320, 320),
    ) -> None:
        self.confidence = confidence
        self.min_roi_size = min_roi_size
        self.head_crop_ratio = head_crop_ratio
        self.min_upscale_roi = min_upscale_roi
        self._detector = cv2.FaceDetectorYN.create(
            model_path,
            "",
            input_size,
            score_threshold=confidence,
            nms_threshold=0.3,
            top_k=5000,
        )

    def detect_in_rois(self, frame: np.ndarray, persons: list[Detection]) -> list[Detection]:
        h, w = frame.shape[:2]
        faces: list[Detection] = []
        for person in persons:
            pw, ph = person.x2 - person.x1, person.y2 - person.y1
            if pw < self.min_roi_size or ph < self.min_roi_size:
                continue
            pad_x = int(pw * 0.1)
            pad_y = int(ph * 0.05)
            x1 = max(0, person.x1 - pad_x)
            y1 = max(0, person.y1 - pad_y)
            x2 = min(w, person.x2 + pad_x)
            head_h = max(int(ph * self.head_crop_ratio), self.min_roi_size)
            y2 = min(h, person.y1 + pad_y + head_h)
            if y2 <= y1 or x2 <= x1:
                continue
            roi = frame[y1:y2, x1:x2]
            if roi.size == 0:
                continue
            rh, rw = roi.shape[:2]
            scale = 1.0
            if rw < self.min_upscale_roi or rh < self.min_upscale_roi:
                scale = max(self.min_upscale_roi / rw, self.min_upscale_roi / rh)
                roi = cv2.resize(roi, (int(rw * scale), int(rh * scale)))
                rh, rw = roi.shape[:2]
            self._detector.setInputSize((rw, rh))
            _, face_arr = self._detector.detect(roi)
            if face_arr is None:
                continue
            for f in face_arr:
                fx, fy, fw, fh = f[:4]
                conf = float(f[14]) if len(f) > 14 else float(f[4])
                if conf < self.confidence:
                    continue
                faces.append(
                    Detection(
                        x1=int(x1 + fx / scale),
                        y1=int(y1 + fy / scale),
                        x2=int(x1 + (fx + fw) / scale),
                        y2=int(y1 + (fy + fh) / scale),
                        confidence=conf,
                        label="face",
                    )
                )
        return faces
