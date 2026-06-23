"""Shared data types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Detection:
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    label: str = "person"


@dataclass
class RuleEvent:
    type: str
    camera_id: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PipelineResult:
    stage: str
    persons: list[Detection] = field(default_factory=list)
    faces: list[Detection] = field(default_factory=list)
    events: list[RuleEvent] = field(default_factory=list)
