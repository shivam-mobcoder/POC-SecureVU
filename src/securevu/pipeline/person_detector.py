"""YOLOv8n person detection via ONNX Runtime."""

from __future__ import annotations

import cv2
import numpy as np
import onnxruntime as ort

from securevu.types import Detection

PERSON_CLASS_ID = 0


class PersonDetector:
    def __init__(
        self,
        model_path: str,
        confidence: float = 0.5,
        input_size: int = 640,
        onnx_threads: int = 4,
    ) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = onnx_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(
            model_path,
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.confidence = confidence
        self.input_size = self._resolve_input_size(input_size)

    def _resolve_input_size(self, configured: int) -> int:
        shape = self.session.get_inputs()[0].shape
        if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
            if shape[2] == shape[3]:
                return int(shape[2])
        return configured

    def _frame_to_blob(self, frame: np.ndarray) -> np.ndarray:
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        blob = rgb_frame.transpose(2, 0, 1).astype(np.float32) / 255.0
        return np.expand_dims(blob, axis=0)

    def _letterbox(self, frame: np.ndarray) -> tuple[np.ndarray, float, int, int]:
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = rgb_frame.shape[:2]
        scale = min(self.input_size / w, self.input_size / h)
        new_w, new_h = int(w * scale), int(h * scale)
        resized = cv2.resize(rgb_frame, (new_w, new_h))
        pad_x = (self.input_size - new_w) // 2
        pad_y = (self.input_size - new_h) // 2
        padded = np.full((self.input_size, self.input_size, 3), 114, dtype=np.uint8)
        padded[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
        blob = padded.transpose(2, 0, 1).astype(np.float32) / 255.0
        blob = np.expand_dims(blob, axis=0)
        return blob, scale, pad_x, pad_y

    def _prepare_blob(self, frame: np.ndarray) -> tuple[np.ndarray, float, int, int]:
        h, w = frame.shape[:2]
        if h == self.input_size and w == self.input_size:
            return self._frame_to_blob(frame), 1.0, 0, 0
        return self._letterbox(frame)

    def _nms(self, boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.45) -> list[int]:
        if len(boxes) == 0:
            return []
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]
        keep: list[int] = []
        while order.size > 0:
            i = int(order[0])
            keep.append(i)
            if order.size == 1:
                break
            rest = order[1:]
            xx1 = np.maximum(x1[i], x1[rest])
            yy1 = np.maximum(y1[i], y1[rest])
            xx2 = np.minimum(x2[i], x2[rest])
            yy2 = np.minimum(y2[i], y2[rest])
            inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
            iou = inter / (areas[i] + areas[rest] - inter + 1e-6)
            order = rest[iou <= iou_threshold]
        return keep

    def detect(self, frame: np.ndarray) -> list[Detection]:
        h, w = frame.shape[:2]
        blob, scale, pad_x, pad_y = self._prepare_blob(frame)
        outputs = self.session.run(None, {self.input_name: blob})
        pred = outputs[0]
        if pred.ndim == 3:
            pred = pred[0]
        if pred.shape[0] in (84, 85) and pred.shape[1] > pred.shape[0]:
            pred = pred.T

        boxes: list[list[float]] = []
        scores: list[float] = []
        for row in pred:
            if row.shape[0] >= 84:
                cx, cy, bw, bh = row[:4]
                class_scores = row[4:]
                class_id = int(np.argmax(class_scores))
                score = float(class_scores[class_id])
            else:
                cx, cy, bw, bh, score, class_id = row[:6]
                class_id = int(class_id)
            if class_id != PERSON_CLASS_ID or score < self.confidence:
                continue
            x1 = (cx - bw / 2 - pad_x) / scale
            y1 = (cy - bh / 2 - pad_y) / scale
            x2 = (cx + bw / 2 - pad_x) / scale
            y2 = (cy + bh / 2 - pad_y) / scale
            boxes.append([x1, y1, x2, y2])
            scores.append(score)

        if not boxes:
            return []

        boxes_arr = np.array(boxes, dtype=np.float32)
        scores_arr = np.array(scores, dtype=np.float32)
        keep = self._nms(boxes_arr, scores_arr)
        results: list[Detection] = []
        for i in keep:
            x1, y1, x2, y2 = boxes_arr[i]
            results.append(
                Detection(
                    x1=max(0, int(x1)),
                    y1=max(0, int(y1)),
                    x2=min(w, int(x2)),
                    y2=min(h, int(y2)),
                    confidence=float(scores_arr[i]),
                    label="person",
                )
            )
        return results
