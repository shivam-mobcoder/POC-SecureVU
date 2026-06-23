#!/usr/bin/env python3
"""Validate cam03 rule engine with synthetic detections (analytics canvas coords)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from securevu.config import load_config  # noqa: E402
from securevu.rules.coords import scale_camera_zones  # noqa: E402
from securevu.rules.engine import RuleEngine  # noqa: E402
from securevu.types import Detection  # noqa: E402

NATIVE_WH = (960, 1080)
ANALYTICS_WH = (960, 540)


def _person(cx: int, cy: int, w: int = 80, h: int = 160, conf: float = 0.85) -> Detection:
    return Detection(
        x1=cx - w // 2,
        y1=cy - h,
        x2=cx + w // 2,
        y2=cy,
        confidence=conf,
    )


def _scaled_cam03_config() -> dict:
    config = load_config()
    cam03 = next(c for c in config["cameras"] if c["id"] == "cam03")
    return scale_camera_zones(cam03, NATIVE_WH, ANALYTICS_WH)


def _global_cfg(**overrides: object) -> dict:
    cfg = load_config()
    cfg.update(overrides)
    return cfg


def _engine(cam_config: dict, **global_overrides: object) -> RuleEngine:
    return RuleEngine(cam_config, _global_cfg(**global_overrides))


def test_zone_intrusion(engine: RuleEngine) -> bool:
    events = engine.evaluate("cam03", [_person(820, 120)], [])
    ok = any(
        e.type == "zone_intrusion" and e.metadata.get("zone") == "server_corner"
        for e in events
    )
    no_repeat = not any(
        e.type == "zone_intrusion" for e in engine.evaluate("cam03", [_person(820, 120)], [])
    )
    return ok and no_repeat


def test_zone_intrusion_centroid_mode(cam_config: dict) -> bool:
    foot_engine = _engine(cam_config, zone_trigger_point="foot")
    centroid_engine = _engine(cam_config, zone_trigger_point="centroid")
    det = _person(820, 180)
    foot_events = foot_engine.evaluate("cam03", [det], [])
    centroid_events = centroid_engine.evaluate("cam03", [det], [])
    foot_hit = any(e.type == "zone_intrusion" for e in foot_events)
    centroid_hit = any(
        e.type == "zone_intrusion" and e.metadata.get("zone") == "server_corner"
        for e in centroid_events
    )
    return centroid_hit and not foot_hit


def test_region_presence(engine: RuleEngine) -> bool:
    events = engine.evaluate("cam03", [_person(150, 220)], [])
    ok = any(e.type == "region_presence" for e in events)
    no_repeat = not any(
        e.type == "region_presence" for e in engine.evaluate("cam03", [_person(150, 220)], [])
    )
    return ok and no_repeat


def test_loitering(engine: RuleEngine) -> bool:
    det = _person(490, 370)
    engine.evaluate("cam03", [det], [])
    time.sleep(0.15)
    events = engine.evaluate("cam03", [det], [])
    return any(e.type == "loitering" for e in events)


def test_line_cross(engine: RuleEngine) -> bool:
    above = _person(480, 330)
    engine.evaluate("cam03", [above], [])
    below = _person(480, 370)
    events = engine.evaluate("cam03", [below], [])
    return any(e.type == "line_cross" for e in events)


def _crowd_group() -> list[Detection]:
    return [
        _person(520, 205),
        _person(560, 205),
        _person(600, 205),
        _person(640, 205),
        _person(680, 205),
    ]


def test_crowd_threshold(engine: RuleEngine) -> bool:
    people = _crowd_group()
    assert not any(e.type == "crowd_threshold" for e in engine.evaluate("cam03", people, []))
    assert not any(e.type == "crowd_threshold" for e in engine.evaluate("cam03", people, []))
    events = engine.evaluate("cam03", people, [])
    return any(e.type == "crowd_threshold" for e in events)


def test_crowd_debounce(cam_config: dict) -> bool:
    engine = _engine(cam_config, crowd_confirm_ticks=3, crowd_threshold=5)
    people = _crowd_group()
    for _ in range(2):
        if any(e.type == "crowd_threshold" for e in engine.evaluate("cam03", people, [])):
            return False
    events = engine.evaluate("cam03", people, [])
    return any(e.type == "crowd_threshold" for e in events)


def main() -> int:
    cam = _scaled_cam03_config()

    tests = [
        ("zone_intrusion", lambda: test_zone_intrusion(_engine(cam, dwell_alert_seconds=0.1))),
        ("zone_intrusion_centroid", lambda: test_zone_intrusion_centroid_mode(cam)),
        ("region_presence", lambda: test_region_presence(_engine(cam, dwell_alert_seconds=0.1))),
        ("loitering", lambda: test_loitering(_engine(cam, dwell_alert_seconds=0.1))),
        ("line_cross", lambda: test_line_cross(_engine(cam, dwell_alert_seconds=0.1))),
        ("crowd_threshold", lambda: test_crowd_threshold(_engine(cam, crowd_confirm_ticks=3))),
        ("crowd_debounce", lambda: test_crowd_debounce(cam)),
    ]

    failed = 0
    print("cam03 rule validation (analytics canvas 960x540, zones scaled from 960x1080)")
    for name, fn in tests:
        ok = fn()
        status = "PASS" if ok else "FAIL"
        print(f"  {name}: {status}")
        if not ok:
            failed += 1

    if failed:
        print(f"\n{failed} test(s) failed")
        return 1
    print(f"\nAll {len(tests)} rule tests validated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
