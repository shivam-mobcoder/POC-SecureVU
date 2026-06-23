"""Analytics pipeline orchestrator."""

from __future__ import annotations

from securevu.pipeline.face_detector import FaceDetector
from securevu.pipeline.letterbox import LetterboxMeta, letterbox_meta, map_detections
from securevu.pipeline.person_detector import PersonDetector
from securevu.rules.engine import RuleEngine
from securevu.types import PipelineResult


class PipelineOrchestrator:
    def __init__(
        self,
        person: PersonDetector,
        face: FaceDetector,
        rules: RuleEngine,
    ) -> None:
        self.person = person
        self.face = face
        self.rules = rules

    def process(
        self,
        camera_id: str,
        *,
        native_frame: np.ndarray,
        inference_frame: np.ndarray,
        inference_meta: LetterboxMeta,
        stream_meta: LetterboxMeta,
        run_face: bool = True,
    ) -> PipelineResult:
        persons = self.person.detect(inference_frame)
        persons_stream = map_detections(persons, inference_meta, stream_meta)

        if not persons_stream:
            return PipelineResult(stage="no_persons")

        faces_stream: list = []
        if run_face:
            native_meta = letterbox_meta(
                inference_meta.native_w,
                inference_meta.native_h,
                inference_meta.native_w,
                inference_meta.native_h,
            )
            persons_native = map_detections(persons, inference_meta, native_meta)
            faces_native = self.face.detect_in_rois(native_frame, persons_native)
            faces_stream = map_detections(faces_native, native_meta, stream_meta)

        events = self.rules.evaluate(camera_id, persons_stream, faces_stream)
        return PipelineResult(
            stage="full",
            persons=persons_stream,
            faces=faces_stream,
            events=events,
        )

    def update_rules(self, rules: RuleEngine) -> None:
        self.rules = rules
