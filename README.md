# SecureVU PoC

CPU-first video analytics proof of concept: YOLO person and YuNet face detection, rule-based alerts, recording, and WebRTC live streaming for up to 4 cameras.

---

## Table of contents

1. [Prerequisites](#prerequisites)
2. [End-to-end setup](#end-to-end-setup)
3. [How to run](#how-to-run)
4. [Demo viewer UI](#demo-viewer-ui)
5. [Architecture](#architecture)
6. [Configuration reference](#configuration-reference)
7. [Threshold tuning guide](#threshold-tuning-guide)
8. [Zone configuration](#zone-configuration)
9. [API endpoints](#api-endpoints)
10. [Output files](#output-files)
11. [CPU tuning (4 cameras)](#cpu-tuning-4-cameras)
12. [Troubleshooting](#troubleshooting)
13. [Demo validation checklist](#demo-validation-checklist)

---

## Prerequisites

| Requirement | Notes |
|---|---|
| Python 3.11+ | 3.13 supported |
| FFmpeg | `brew install ffmpeg` (macOS) or `apt install ffmpeg` (Linux) |
| Network access to NVR | Host must reach camera IP (e.g. `192.168.2.25:554`) |
| ~2 GB disk | Models + recordings/clips grow over time |

**Recommended hardware (4 cameras):** AMD Ryzen 9 3950X or equivalent 8+ core CPU, 16 GB+ RAM, SSD for `data/`.

---

## End-to-end setup

### Step 1 — Clone and bootstrap

```bash
cd /path/to/POC-SecureVU
chmod +x scripts/setup.sh
./scripts/setup.sh
```

This script will:

- Create `.venv` virtual environment
- Install Python dependencies (`requirements.txt`)
- Install the `securevu` package in editable mode
- Create `data/recordings`, `data/clips`, `data/db`
- Download ONNX models (`yolov8n.onnx`, `face_detection_yunet_2023mar.onnx`)
- Copy `config/cameras.example.yaml` → `config/cameras.yaml` if missing

Activate the environment for all following commands:

```bash
source .venv/bin/activate
```

### Step 2 — Configure RTSP URLs

**Option A — `.env` file (recommended)**

```bash
cp .env.example .env
```

Edit `.env` with your Dahua NVR URLs:

```env
RTSP_URL_1=rtsp://user:password@192.168.2.25:554/cam/realmonitor?channel=1&subtype=1
RTSP_URL_2=rtsp://user:password@192.168.2.25:554/cam/realmonitor?channel=2&subtype=1
RTSP_URL_3=rtsp://user:password@192.168.2.25:554/cam/realmonitor?channel=3&subtype=1
RTSP_URL_4=rtsp://user:password@192.168.2.25:554/cam/realmonitor?channel=4&subtype=1
```

**Option B — `config/cameras.yaml`**

Set `rtsp_url` directly per camera. Used as fallback if `.env` is missing.

| Camera ID | `.env` variable | NVR channel |
|---|---|---|
| `cam01` | `RTSP_URL_1` | 1 |
| `cam02` | `RTSP_URL_2` | 2 |
| `cam03` | `RTSP_URL_3` | 3 |
| `cam04` | `RTSP_URL_4` | 4 |

`.env` values **override** `rtsp_url` in `cameras.yaml` when both are set.

> Both `.env` and `config/cameras.yaml` are gitignored. Never commit real credentials.

### Step 3 — Enable cameras

Edit `config/cameras.yaml`. Set `enabled: true` for each camera you want active:

```yaml
cameras:
  - id: cam01
    name: Channel 1
    enabled: true
    rtsp_url: "rtsp://..."
    zones: []
    crowd_roi:
      points: [[0, 0], [1920, 0], [1920, 1080], [0, 1080]]
    dwell_zones: []
    presence_regions: []
    line_cross: []
```

Disable unused channels with `enabled: false` to save CPU.

### Step 4 — Test RTSP connectivity

Run this **from the same machine** that will run SecureVU:

```bash
python scripts/test_rtsp.py           # test all enabled cameras
python scripts/test_rtsp.py --cam 1   # test channel 1 only
python scripts/test_rtsp.py --cam 2   # test channel 2 only
```

Expected output per camera:

```
Testing cam01 (RTSP_URL_1)...
  OK — resolution 1920x1080
```

If a channel fails, see [Troubleshooting](#troubleshooting) before continuing.

### Step 5 — Start the system

```bash
python -m securevu.main
```

Expected log output:

```
Started worker for camera cam01
Started worker for camera cam02
Started worker for camera cam03
Started worker for camera cam04
Starting API on 0.0.0.0:8000
Open http://localhost:8000 for 4-camera viewer
```

### Step 6 — Open the demo viewer

Go to **http://localhost:8000**

- 2×2 live WebRTC grid (`cam01`–`cam04`)
- Alert sidebar (refreshes every 3 seconds)
- Camera health badges (green = healthy, red = issue)

API documentation: **http://localhost:8000/docs**

---

## How to run

### Production (4 RTSP cameras)

```bash
source .venv/bin/activate
python -m securevu.main
```

### Webcam demo (no RTSP)

```bash
python -m securevu.main --demo
```

Uses the first enabled camera slot with `rtsp_url: "0"` (local webcam).

### Stop the system

Press `Ctrl+C` in the terminal running `securevu.main`. Workers shut down and FFmpeg recording processes stop.

### Re-download models

```bash
python scripts/download_models.py
```

---

## Demo viewer UI

| Feature | Description |
|---|---|
| Live grid | 4 WebRTC streams, one per camera |
| Alert panel | Polls `GET /events?limit=20` every 3 s |
| New alerts | Highlighted in red on first appearance |
| View clip | Link on alerts that have an event clip attached |
| Health badges | Updated every 10 s from `GET /cameras` |

---

## Architecture

```
RTSP Ingest (1 connection per camera, sub-stream recommended)
    │
    ├─► Stream path @ stream_fps (24)     ← resize + bbox overlay + shared memory
    ├─► Analytics path @ analytics_fps (12)
    │       ├─► Person detection (YOLOv8n) on native frame @ 640×640
    │       │       └─► Face detection (YuNet) on native-res head ROIs
    │       │               └─► Rule engine (zones auto-scaled to stream canvas)
    ├─► Recording path @ record_fps (10)  ← FFmpeg segments when enabled
    ├─► Event clip buffer (ring buffer + pre/post roll)
    └─► WebRTC frame feed @ webrtc_fps (24) via shared memory + seq counter
```

Each enabled camera runs in its own OS process. The main process handles the REST API, WebRTC signaling, SQLite writes, and the demo UI. The worker uses **three independent clocks** (`stream_fps`, `analytics_fps`, `record_fps`) so live streaming does not run at RTSP ingest rate.

---

## Configuration reference

### Global settings — `config/default.yaml`

| Setting | Default | Description |
|---|---|---|
| `analytics_fps` | `12` | Analytics pipeline rate (YOLO → face → rules) |
| `stream_fps` | `30` | Live stream / shared-memory update rate |
| `webrtc_fps` | `30` | WebRTC encode rate in the main process |
| `stream_width` | `960` | Stream / analytics canvas width |
| `stream_height` | `540` | Stream / analytics canvas height |
| `inference_size` | `640` | YOLO letterbox target (**yolov8n.onnx is fixed at 640**) |
| `person_confidence` | `0.27` | Min YOLO confidence for a person detection |
| `face_confidence` | `0.45` | Min YuNet confidence for a face detection |
| `face_min_roi_size` | `24` | Skip face detection if person box is smaller than this (px) |
| `face_head_crop_ratio` | `0.4` | Use upper fraction of person bbox for face search |
| `face_min_upscale_roi` | `128` | Upscale small head ROIs to this min size before YuNet |
| `face_scan_stride` | `2` | Run face detection every N analytics ticks (1 = every tick) |
| `face_alert_cooldown_seconds` | `5` | Min seconds between `face_detected` alerts per camera |
| `overlay_ttl_seconds` | `3.0` | Keep bbox overlays visible for N seconds after last detection |
| `crowd_threshold` | `3` | Alert when person count in crowd ROI reaches this number |
| `dwell_alert_seconds` | `30` | Seconds in dwell zone before loitering alert |
| `event_clip_pre_seconds` | `5` | Seconds of video saved before an alert |
| `event_clip_post_seconds` | `10` | Seconds of video saved after an alert |
| `onnx_threads` | `4` | CPU threads per camera for ONNX inference |
| `min_ingest_fps` | `5` | Below this analytics FPS triggers health alert |
| `health_check_interval` | `30` | Seconds between camera health checks |
| `webrtc_max_streams` | `8` | Max simultaneous WebRTC viewer connections |
| `record_fps` | `10` | FPS for continuous segment recording |
| `continuous_recording_enabled` | `false` | Global default for segmented MP4 recording in `data/recordings/` |
| `event_clip_recording_enabled` | `false` | Global default for alert clip recording in `data/clips/` |
| `api_host` | `0.0.0.0` | API bind address |
| `api_port` | `8000` | API port |
| `data_dir` | `data` | Root for recordings, clips, and database |

### Per-camera settings — `config/cameras.yaml`

| Field | Description |
|---|---|
| `id` | Unique camera ID (`cam01`–`cam04`) |
| `name` | Display name in UI |
| `rtsp_url` | RTSP stream URL (overridden by `.env` if set) |
| `enabled` | `true` to start a worker for this camera |
| `continuous_recording` | Per-camera override for continuous recording (inherits global default if omitted) |
| `event_clip_recording` | Per-camera override for event clip recording (inherits global default if omitted) |
| `zones` | Intrusion polygons — alert on first entry |
| `crowd_roi` | Polygon for crowd counting |
| `dwell_zones` | Polygons for loitering detection |
| `presence_regions` | Polygons for occupancy alerts |
| `line_cross` | Lines for directional crossing detection |

---

## Threshold tuning guide

Tune settings in `config/default.yaml` (global) and `config/cameras.yaml` (per-camera). Restart is **not** required for zone or recording changes via API/UI; global YAML changes require a restart.

### Recording toggles — `continuous_recording_enabled` / `event_clip_recording_enabled`

**What it does:** Controls whether workers write segmented MP4 files (`data/recordings/`) and alert clips (`data/clips/`). Effective recording for each camera is `global_enabled AND per_camera_flag`.

**UI:** Open `http://localhost:8000` — global toggles in the header and alerts panel; per-camera **Cont** / **Clip** switches on each camera panel. A red dot indicates active continuous recording.

**API:**

```bash
# Global defaults
curl http://localhost:8000/settings/recording
curl -X PUT http://localhost:8000/settings/recording \
  -H "Content-Type: application/json" \
  -d '{"continuous_recording_enabled": false}'

# Per-camera overrides
curl http://localhost:8000/cameras/cam01/recording
curl -X PUT http://localhost:8000/cameras/cam01/recording \
  -H "Content-Type: application/json" \
  -d '{"event_clip_recording": false}'
```

| Action | Effect |
|---|---|
| Disable continuous recording | Current FFmpeg segment stops immediately; no new segments until re-enabled |
| Disable event clips | Alerts still fire and appear in the UI; `clip_path` stays null; no new clip files |
| Global OFF | All cameras stop that recording type unless a per-camera override is ON |
| Per-camera OFF | Only that camera stops; others unaffected |

Changes hot-reload on the next worker tick — no restart required. Per-camera settings persist to `config/cameras.yaml`.

---

### Person detection — `person_confidence`

**What it does:** Minimum YOLO score to accept a detection as a person.

| Symptom | Action |
|---|---|
| Missed people (especially distant or partial) | **Lower** to `0.35`–`0.45` |
| False positives (poles, mannequins, posters) | **Raise** to `0.55`–`0.65` |

**Typical range:** `0.35` – `0.65`

---

### Person detection — `inference_size`

**What it does:** Resolution YOLO resizes frames to before inference.

| Symptom | Action |
|---|---|
| Missed small/distant people | Keep at `640` or try `800` (slower) |
| High CPU usage on 4 cameras | Lower to `480` (faster, less accurate) |

**Typical range:** `480` (fast) – `640` (balanced) – `800` (accurate)

---

### Face detection — `face_confidence`, `face_min_roi_size`, `face_head_crop_ratio`

**What it does:** YuNet runs on **native-resolution** head crops (upper `face_head_crop_ratio` of each person box), upscaled when smaller than `face_min_upscale_roi`.

| Symptom | Action |
|---|---|
| No face alerts on CCTV footage | Lower `face_confidence` to `0.40`; lower `face_min_roi_size` to `20` |
| Face alerts on non-faces | Raise `face_confidence` to `0.6` |
| High CPU with many people | Raise `face_scan_stride` to `3` or `4` |
| People too far from camera | Faces may still fail — overhead wide shots are inherently hard |

**Typical range:** `face_confidence` `0.40`–`0.6`, `face_min_roi_size` `20`–`40`, `face_head_crop_ratio` `0.35`–`0.5`

---

### Crowd counting — `crowd_threshold` + `crowd_roi`

**What it does:** Counts person detections whose center is inside `crowd_roi`. Alerts once when count ≥ threshold (re-alerts only after count drops below threshold).

| Symptom | Action |
|---|---|
| Crowd alert too early | **Raise** `crowd_threshold` (e.g. `8`–`10`) |
| Crowd alert never fires | **Lower** threshold; verify `crowd_roi` polygon covers the area |
| Alerts from entire frame | Shrink `crowd_roi` to the actual monitoring area |

**Important:** Polygon coordinates must match your stream resolution (e.g. `1920×1080`). The default full-frame placeholder will count all people in view.

---

### Loitering — `dwell_alert_seconds` + `dwell_zones`

**What it does:** Tracks a person inside a `dwell_zones` polygon. Fires `loitering` after they stay for N seconds.

| Symptom | Action |
|---|---|
| Alert fires too quickly | **Raise** `dwell_alert_seconds` (e.g. `60`–`120`) |
| People loiter but no alert | Lower to `15`–`20`; verify dwell polygon is correct |
| Alert on people just passing through | Raise dwell time or shrink the zone |

**Typical range:** `15` (aggressive) – `120` (conservative) seconds

---

### Zone intrusion — `zones` in `cameras.yaml`

**What it does:** Fires `zone_intrusion` when a person's foot-point (bottom-center of bounding box) enters a polygon for the first time.

| Symptom | Action |
|---|---|
| No intrusion alerts | Add polygons to `zones`; coordinates must match stream resolution |
| Alert on people near but not in zone | Tighten polygon; verify coordinate system |

Update zones at runtime without restart:

```bash
curl -X PUT http://localhost:8000/cameras/cam01/zones \
  -H "Content-Type: application/json" \
  -d '{
    "zones": [{"name": "restricted", "points": [[100,100],[500,100],[500,400],[100,400]]}]
  }'
```

---

### Analytics performance — `analytics_fps` and `onnx_threads`

**What it does:** Controls how often the pipeline runs and how many CPU threads each camera worker uses.

| Cameras | `analytics_fps` | `onnx_threads` | Notes |
|---|---|---|---|
| 1 | `10`–`15` | `4` | Comfortable headroom |
| 2 | `10` | `4` | Default |
| 3–4 | `8`–`10` | `3`–`4` | One worker per camera |

| Symptom | Action |
|---|---|
| High CPU (>80%) | Lower `analytics_fps` to `8`; reduce `onnx_threads` to `3` |
| Slow alert response (>3 s) | Raise `analytics_fps` to `12`–`15` (if CPU allows) |
| Missed fast-moving people | Raise `analytics_fps` |

---

### Event clips — `event_clip_pre_seconds` / `event_clip_post_seconds`

| Symptom | Action |
|---|---|
| Clip starts too late (misses beginning of event) | Raise `event_clip_pre_seconds` to `8`–`10` |
| Clip file too large | Lower `event_clip_post_seconds` to `5`–`8` |

---

### Camera health — `min_ingest_fps` / `health_check_interval`

Health checks run every `health_check_interval` seconds (not gated by motion). Alerts fire only when the issue set **changes** (no spam).

| Symptom | Action |
|---|---|
| False "fps_low" alerts on busy CPU | Lower `min_ingest_fps` to `3` |
| Health alerts too infrequent | Lower `health_check_interval` to `15` |

> Health blur/frozen thresholds are hardcoded in `health/monitor.py` (`blur_threshold=50`, `black_threshold=10`). Adjust there if needed.

---

### Recording — `record_fps`

Controls continuous segment recording frame rate (re-encoded from shared ingest frames).

| Symptom | Action |
|---|---|
| Recording files too large | Lower to `5`–`8` |
| Choppy playback | Raise to `15` (more CPU/disk) |

Segments saved to `data/recordings/{camera_id}/segment_YYYYMMDD_HHMMSS.mp4` every 5 minutes.

---

## Zone configuration

Polygon points are `[x, y]` pixel coordinates. You may define them in **native stream resolution** (e.g. `1920×1080` on main stream or `640×480` on sub-stream). On the first frame, the worker **auto-scales** zones to the analytics canvas (`stream_width` × `stream_height`, default `640×480`).

**Recommended:** Use sub-stream RTSP URLs (`subtype=1`) and define zones in `640×480` for clarity. See `config/cameras.example.yaml`.

### Example — intrusion + dwell + line cross

```yaml
zones:
  - name: restricted_area
    points: [[100, 100], [800, 100], [800, 600], [100, 600]]

dwell_zones:
  - name: lobby
    points: [[200, 200], [600, 200], [600, 500], [200, 500]]

presence_regions:
  - name: server_room_door
    points: [[300, 150], [500, 150], [500, 400], [300, 400]]

line_cross:
  - name: entry_line
    start: [0, 540]
    end: [1920, 540]

crowd_roi:
  points: [[0, 0], [1920, 0], [1920, 1080], [0, 1080]]
```

See `config/cameras.example.yaml` for a full annotated example.

---

## API endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | 4-camera WebRTC viewer + live alerts |
| `GET` | `/health` | Service health |
| `GET` | `/cameras` | List cameras with health status |
| `GET` | `/events` | List alerts (`?camera_id=&event_type=&limit=`) |
| `GET` | `/events/{id}` | Event detail + metadata |
| `GET` | `/events/{id}/clip` | Download event clip MP4 |
| `GET` | `/cameras/{id}/zones` | Get zone configuration |
| `PUT` | `/cameras/{id}/zones` | Update zones (hot-reload, no restart) |
| `GET` | `/cameras/{id}/health` | Camera health metrics |
| `POST` | `/webrtc/offer` | WebRTC signaling |

---

## Output files

| Path | Contents |
|---|---|
| `data/db/securevu.db` | SQLite — all alerts and health records |
| `data/clips/{camera_id}_{event_id}.mp4` | Event clips (pre + post roll) |
| `data/recordings/{camera_id}/segment_*.mp4` | Continuous 5-minute segments |
| `models/` | Downloaded ONNX weights (not in git) |

---

## Single-camera mode (cam03 reference)

Use this profile to validate detection and all rule types on **one channel** before scaling to 4 cameras.

**Setup:**

1. In `config/cameras.yaml`, set `enabled: true` only for `cam03` (others `false`).
2. Keep `models.person: models/yolov8n.onnx` (CPU-only, no model swap).
3. Ensure `.env` `RTSP_URL_3` points at the main stream (`subtype=0`) for best image quality.
4. Restart: `python -m securevu.main`
5. Open `http://localhost:8000` — viewer shows **one large tile** for the enabled camera.

**Key behavior:**

- **YOLO every analytics tick** — no motion gate; seated people scanned continuously.
- **Native-res face crops** — YuNet uses full RTSP resolution head ROIs, not the stream canvas.
- **Overlay TTL** (`overlay_ttl_seconds: 3`) keeps bounding boxes visible between empty frames.
- **Zone auto-scale** maps native stream coords (e.g. 960×1080) to the stream canvas (960×540).

**cam03 example rules** (tune polygons after visual check):

| Rule | Config key | Alert type |
|------|------------|------------|
| Intrusion | `zones` | `zone_intrusion` |
| Loitering | `dwell_zones` | `loitering` |
| Line cross | `line_cross` | `line_cross` |
| Region presence | `presence_regions` | `region_presence` |
| Crowd | `crowd_roi` + `crowd_threshold: 3` | `crowd_threshold` |

**Validate:**

```bash
python scripts/test_rtsp.py --cam 3
python scripts/benchmark_pipeline.py --duration 30 --camera-id cam03
```

**Targets:** analytics ~9–12 FPS, pipeline &lt; 150 ms, seated people boxed within 2–3 s.

---

## CPU tuning (4 cameras)

Target deployment: **AMD Ryzen 9 3950X, 54 GB RAM**

```yaml
# config/default.yaml — recommended starting point for 4 cameras + viewer
analytics_fps: 8
stream_fps: 24
webrtc_fps: 24
inference_size: 640
onnx_threads: 2
webrtc_max_streams: 4
record_fps: 10
```

Tips:

- Use **sub-stream** RTSP (`subtype=1`) for 4-camera deployments
- Thread budget: `enabled_cameras × onnx_threads ≤ physical CPU cores`
- Lower `analytics_fps` or raise `face_scan_stride` to reduce CPU on multi-camera setups
- One RTSP connection per camera (analytics + recording + WebRTC share the same ingest)
- WebRTC viewer opens 4 encode streams — run the demo on the target hardware, not a low-power laptop
- Benchmark: `python scripts/benchmark_pipeline.py --duration 30`
- Use an SSD for `data/` to avoid recording I/O bottlenecks

---

## Troubleshooting

| Problem | Likely cause | Fix |
|---|---|---|
| `test_rtsp.py` fails all channels | NVR unreachable or wrong credentials | `ping 192.168.2.25`; verify username/password; check port 554 |
| `test_rtsp.py` fails one channel | Channel disabled on NVR | Enable channel in NVR web UI; try `subtype=1` for sub-stream |
| Black video in viewer | WebRTC not connected yet | Wait 10–15 s; check browser console; verify worker logs |
| No alerts when person visible | High thresholds or missing zones | Lower `person_confidence` to `0.25`–`0.30`; verify zone polygons |
| Too many false alerts | Low thresholds or full-frame crowd ROI | Raise `person_confidence`; shrink `crowd_roi` |
| `database is locked` | Rare SQLite contention | Restart; WAL mode is enabled — should not recur |
| High CPU | 4 cameras, main stream, or viewer + analytics | Use `subtype=1`; lower `analytics_fps` to `6–8`; set `onnx_threads: 2` |
| Zone rules never fire | Coordinates wrong resolution | Zones auto-scale on first frame; verify with `test_rtsp.py` resolution |
| `face_detected` spam | No cooldown in old builds | Set `face_alert_cooldown_seconds: 5` (default) |
| macOS dylib warning (OpenCV/av) | Known conflict on macOS | Safe to ignore for dev; deploy on Linux for demo |
| Zone change not applied | Used YAML edit without API | Use `PUT /cameras/{id}/zones` or restart after YAML edit |
| 8 RTSP connections on NVR | Old build with dual ingest | Ensure you are on the latest code (single ingest) |

---

## Demo validation checklist

Run through this list before a stakeholder demo:

- [ ] `python scripts/benchmark_pipeline.py --duration 30` — loop rate ≈ RTSP FPS, analytics ≈ `analytics_fps`
- [ ] `python -m securevu.main` — 4 worker processes start, no errors
- [ ] `http://localhost:8000` — 4 live video tiles visible
- [ ] Walk in front of a camera — alert appears in sidebar within ~3 seconds
- [ ] Alert has **View clip** link after ~10 seconds (post-roll completes)
- [ ] `GET http://localhost:8000/events` — events listed with metadata
- [ ] `PUT /cameras/cam01/zones` — new zone applies without restart
- [ ] NVR connection count = **4** (not 8)
- [ ] CPU usage stable on target hardware (< 70% on 3950X)

---

## Alert types

| Type | Trigger |
|---|---|
| `zone_intrusion` | Person enters a configured intrusion polygon |
| `region_presence` | Person appears in a monitored region (entry only) |
| `crowd_threshold` | Person count in crowd ROI reaches threshold |
| `loitering` | Person stays in dwell zone longer than `dwell_alert_seconds` |
| `line_cross` | Tracked person crosses a configured line |
| `face_detected` | Face found inside a person bounding box |
| `camera_health_degraded` | Frozen frame, black frame, blur, or low FPS detected |

---

## Project layout

```
POC-SecureVU/
├── .env                    RTSP URLs (gitignored)
├── .env.example            RTSP URL template
├── config/
│   ├── default.yaml        Global thresholds
│   └── cameras.yaml        Per-camera config (gitignored)
├── models/                 ONNX weights (gitignored)
├── scripts/
│   ├── setup.sh            One-command bootstrap
│   ├── download_models.py  Model downloader
│   └── test_rtsp.py        RTSP connectivity test
├── src/securevu/           Application source
│   └── static/index.html   Demo viewer UI
└── data/                   Runtime output (gitignored)
    ├── recordings/         Continuous segments
    ├── clips/              Event clips
    └── db/securevu.db      Alerts database
```

---

## License

Internal PoC — not for production use without further hardening.
