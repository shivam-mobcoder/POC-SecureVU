#!/usr/bin/env python3
"""Single-camera (cam03) PoC sign-off checklist."""

from __future__ import annotations

import json
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API = "http://localhost:8000"


def _get(path: str) -> dict | list:
    with urllib.request.urlopen(f"{API}{path}", timeout=5) as resp:
        return json.loads(resp.read().decode())


def _run(cmd: list[str]) -> tuple[int, str]:
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    return proc.returncode, (proc.stdout + proc.stderr).strip()


def main() -> int:
    checks: list[tuple[str, bool, str]] = []

    code, out = _run([sys.executable, "scripts/test_rtsp.py", "--cam", "3"])
    checks.append(("RTSP cam03 connects", code == 0 and "960x1080" in out, out.splitlines()[-1] if out else "failed"))

    try:
        health = _get("/health")
        checks.append(("API health", health.get("status") == "ok", str(health)))
    except (urllib.error.URLError, TimeoutError) as exc:
        checks.append(("API health", False, str(exc)))

    try:
        cameras = _get("/cameras")
        enabled = [c for c in cameras if c.get("enabled")]
        cam03 = next((c for c in enabled if c["id"] == "cam03"), None)
        ok = len(enabled) == 1 and cam03 is not None
        health_ok = bool(cam03 and cam03.get("health") and not cam03["health"].get("issues"))
        checks.append(("Only cam03 enabled", ok, f"enabled={[c['id'] for c in enabled]}"))
        checks.append(("cam03 healthy", health_ok, str(cam03.get("health") if cam03 else "")))
        clips_on = bool(cam03 and cam03.get("event_clip_recording"))
        checks.append(("cam03 event clips enabled", clips_on, str(cam03)))
    except (urllib.error.URLError, StopIteration, KeyError) as exc:
        checks.append(("Camera config", False, str(exc)))

    try:
        settings = _get("/settings/recording")
        checks.append(
            (
                "Global event clips enabled",
                bool(settings.get("event_clip_recording_enabled")),
                str(settings),
            )
        )
    except urllib.error.URLError as exc:
        checks.append(("Recording settings", False, str(exc)))

    code, _ = _run([sys.executable, "scripts/validate_rules_cam03.py"])
    checks.append(("All rule types (synthetic)", code == 0, "scripts/validate_rules_cam03.py"))

    try:
        events = _get("/events?camera_id=cam03&limit=50")
        has_alert = len(events) > 0
        types = sorted({e["type"] for e in events})
        checks.append(("Live alerts in DB", has_alert, f"types={types}"))
        clip_event = next((e for e in events if e.get("clip_path")), None)
        if clip_event:
            clip_url = f"{API}/events/{clip_event['id']}/clip"
            req = urllib.request.Request(clip_url, method="GET")
            with urllib.request.urlopen(req, timeout=10) as resp:
                clip_ok = resp.status == 200 and int(resp.headers.get("Content-Length", "1")) > 1000
            checks.append(("Event clip downloadable", clip_ok, clip_event.get("clip_path", "")))
        else:
            checks.append(("Event clip downloadable", False, "no clip_path on recent events"))
    except (urllib.error.URLError, StopIteration) as exc:
        checks.append(("Events API", False, str(exc)))

    try:
        zones_before = _get("/cameras/cam03/zones")
        updated = json.loads(json.dumps(zones_before))
        if updated.get("zones"):
            pt = updated["zones"][0]["points"][0]
            updated["zones"][0]["points"][0] = [pt[0] + 1, pt[1]]
        payload = json.dumps(updated).encode()
        req = urllib.request.Request(
            f"{API}/cameras/cam03/zones",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="PUT",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            hot_ok = resp.status == 200
        restore = urllib.request.Request(
            f"{API}/cameras/cam03/zones",
            data=json.dumps(zones_before).encode(),
            headers={"Content-Type": "application/json"},
            method="PUT",
        )
        urllib.request.urlopen(restore, timeout=5)
        zones = _get("/cameras/cam03/zones")
        checks.append(("Zone hot-reload", hot_ok and bool(zones.get("zones")), "PUT /cameras/cam03/zones"))
    except urllib.error.URLError as exc:
        checks.append(("Zone hot-reload", False, str(exc)))

    print("SecureVU cam03 sign-off checklist\n")
    failed = 0
    for name, ok, detail in checks:
        mark = "PASS" if ok else "FAIL"
        print(f"  [{mark}] {name}")
        if detail:
            print(f"         {detail}")
        if not ok:
            failed += 1

    print(f"\n{len(checks) - failed}/{len(checks)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
