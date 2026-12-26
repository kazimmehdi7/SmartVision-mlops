# SmartVision

[![CI](https://github.com/kazimmehdi7/smartvision-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/kazimmehdi7/smartvision-mlops/actions/workflows/ci.yml)

Real-time video analytics: SmartVision detects objects with YOLOv8, follows them with DeepSORT,
and reports counts, line crossings, dwell times and an activity heatmap in a live web dashboard.

![Cars on a road being detected, tracked and counted](docs/demo.gif)

## Features

- **Video input** from uploaded files, a webcam, or a phone or IP camera
- **Tracking** with stable IDs, plus counts per class and in each direction across a line
- **Dwell time** measured on the video's own clock, so processing speed does not distort it
- **Separate sessions**, so several videos can run at once without sharing state
- **Monitoring** with Prometheus metrics and a ready-made Grafana dashboard
- **Experiment scripts** for fine-tuning and evaluation, tracked in MLflow
- **CI** that lints, tests and builds everything, then starts the containers and checks they respond

![Dashboard with the live stream and statistics](docs/dashboard.jpg)

## Quick start

With Docker:

```bash
docker compose up --build
```

Open <http://localhost:8080> and choose a video. To add Prometheus and Grafana
(<http://localhost:3000>):

```bash
docker compose --profile monitoring up --build
```

Without Docker you need Python 3.12 and Node 22. Start the API:

```bash
pip install -e ".[dev]"
uvicorn smartvision.api:create_app --factory
```

Then start the dashboard in a second terminal and open <http://localhost:5173>:

```bash
cd frontend && npm install && npm run dev
```

Use this setup for a webcam, because the API container has no access to one.

To annotate a file without the web app:

```bash
smartvision input.mp4 output.mp4
```

## How it works

```mermaid
flowchart LR
    source[File, webcam or IP camera] --> detect[YOLOv8 detection]
    detect --> track[DeepSORT tracking]
    track --> analytics[Analytics]
    analytics --> overlay[Overlay]
    overlay -->|MJPEG| dashboard[React dashboard]
    analytics -->|JSON| dashboard
    detect -.-> metrics[Prometheus and Grafana]
    track -.-> metrics
```

The models are loaded once at startup and shared. Each session has its own tracker and
statistics, and frees its camera when the viewer disconnects.

| Path | Contents |
|---|---|
| `src/smartvision/` | Pipeline, API and command-line tool |
| `frontend/` | React dashboard, served by nginx in Docker |
| `scripts/` | Training, evaluation and benchmarking |
| `monitoring/` | Prometheus and Grafana configuration |
| `tests/` | Unit, API and end-to-end tests |

### API

| Endpoint | Purpose |
|---|---|
| `POST /api/sessions/upload` | Create a session from a video file |
| `POST /api/sessions/webcam` | Create a session from the server's webcam |
| `POST /api/sessions/camera` | Create a session from a camera URL |
| `GET /api/sessions/{id}/stream` | Process the video and stream annotated frames |
| `GET /api/sessions/{id}/analytics` | Current statistics |
| `GET /api/sessions/{id}/heatmap` | Activity heatmap as a JPEG |
| `DELETE /api/sessions/{id}` | Stop and delete the upload |
| `GET /health`, `GET /metrics` | Health check and Prometheus metrics |

Interactive documentation is at <http://localhost:8000/docs>. Settings are environment variables,
listed in [`.env.example`](.env.example).

## Results

### Speed

Median time per frame on a 4-core 2.1 GHz Xeon, without a GPU, for 100 frames of 1280×720
traffic video. Video decoding is not included.

| Model | Detect (ms) | Track (ms) | Render + JPEG (ms) | Total (ms) | FPS |
|---|---:|---:|---:|---:|---:|
| YOLOv8n | 30.1 | 22.7 | 3.6 | 56.3 | 17.8 |
| YOLOv8n, ONNX Runtime | 29.1 | 45.1 | 3.8 | 78.0 | 12.8 |
| YOLOv8s | 66.9 | 26.7 | 3.7 | 97.3 | 10.3 |
| YOLOv8m | 152.6 | 29.7 | 3.9 | 186.2 | 5.4 |

ONNX Runtime did not speed up detection here, and tracking ran slower beside it, so PyTorch is the
default.

Including decoding, the pipeline runs at 13.9 FPS on that clip, up from 6.4 FPS in the first
version of this project. Most of the gain comes from the re-identification network: it now runs
without gradient tracking and on 128 px crops instead of 224 px. On three test clips the smaller
crops gave exactly the same track IDs and line crossings.

### Accuracy

YOLOv8n measured with `scripts/evaluate.py` on all 5,000 images of COCO val2017, at 640 px:

| mAP50-95 | mAP50 | Precision | Recall |
|---:|---:|---:|---:|
| 36.9% | 51.9% | 63.5% | 47.5% |

Ultralytics publishes 37.3% mAP50-95 for the same weights.

### Reproduce

```bash
pip install -e ".[ml]"
python scripts/benchmark.py clip.mp4 --weights models/yolov8n.pt models/yolov8n.onnx
python scripts/evaluate.py --data configs/coco-val2017.yaml
```

The evaluation downloads about 1 GB on first use.

## Fine-tuning

The app uses weights pretrained on COCO. To adapt it to your own data, pass an
[Ultralytics dataset file](https://docs.ultralytics.com/datasets/detect/):

```bash
python scripts/train.py --data dataset.yaml --epochs 50
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

The run's parameters, metrics and best weights are saved in MLflow. Serve the new model by setting
`SMARTVISION_WEIGHTS` to its path.

## Development

```bash
ruff check . && ruff format --check .
pytest                    # add -m "not model" to skip tests that need real weights
cd frontend && npm run lint && npm run build
```

## Limitations

- The API has no authentication. Compose publishes it on localhost only; put it behind an
  authenticating proxy before exposing it.
- Camera URLs are checked before use, but a host that redirects or changes its DNS afterwards could
  get past the check. Another reason not to expose the API publicly.
- Tracking quality has not been scored against labelled video (MOTA or HOTA). An object hidden for
  longer than about a second usually gets a new ID and is counted again.
- One API process handles all sessions and shares one detector, so simultaneous streams slow each
  other down.

## Author

Built by **Kazim Mehdi** ([@kazimmehdi7](https://github.com/kazimmehdi7)).
