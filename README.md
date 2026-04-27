# SmolVLM2 Edge Vision Agent

> Made Autonomously Using **NEO** — Your Autonomous AI Engineering Agent
> [https://heyneo.com](https://heyneo.com)

[![Install for VS Code](https://img.shields.io/badge/NEO-VS%20Code%20Extension-blue?logo=visualstudiocode&logoColor=white)](https://marketplace.visualstudio.com/items?itemName=NeoResearchInc.heyneo)
[![Install for Cursor](https://img.shields.io/badge/NEO-Cursor%20Extension-purple?logo=cursor&logoColor=white)](https://marketplace.cursorapi.com/items/?itemName=NeoResearchInc.heyneo)

---

## Project Overview

A practical, fully offline edge vision agent built around **SmolVLM2-2.2B**, a 2.2B-parameter multimodal model designed to run on CPU-only hardware (16GB RAM, no GPU required).

The agent:

- Ingests a **live webcam feed** OR an **image folder** as input.
- Performs **continuous visual monitoring** — frame-difference based motion detection that triggers VLM analysis only on scene changes.
- **Describes new objects**, reads **text from images** (receipts, whiteboards, signs), and logs everything as structured observations.
- Persists observations to a **local SQLite database** with timestamps, thumbnails, descriptions, and confidence scores.
- Exposes a **FastAPI web dashboard** with live feed, latest observations, and a searchable log.
- Runs entirely **offline** — no API costs, no network calls (model auto-downloads on first run).

Use cases: home security camera analysis, document digitization pipelines, accessibility tools.

## Architecture

```mermaid
flowchart LR
    subgraph Input["Input Source"]
        CAM[Webcam<br/>cv2.VideoCapture]
        FOLDER[Image Folder]
    end

    subgraph Agent["VisionAgent — src/agent.py"]
        MD["MotionDetector<br/>OpenCV frame diff<br/>(threshold trigger)"]
        VE["VisionEngine<br/>src/vision.py<br/>SmolVLM2-2.2B-Instruct"]
    end

    subgraph Storage["Local Storage"]
        DB[(SQLite<br/>data/observations.db)]
        THUMBS[data/thumbnails/]
    end

    subgraph UI["Dashboard — src/dashboard.py"]
        FAPI[FastAPI + uvicorn<br/>:8080]
        ROUTES["/  /api/stats<br/>/api/observations<br/>/api/search"]
    end

    CAM --> MD
    FOLDER --> MD
    MD -- "scene changed" --> VE
    VE -- "description + confidence" --> DB
    VE -- "frame thumbnail" --> THUMBS
    DB --> FAPI
    THUMBS --> FAPI
    FAPI --> ROUTES
```

## Prerequisites

- **Python**: 3.11 or newer
- **RAM**: 16GB minimum for the real model; less is fine in `--mock` mode
- **Disk**: ~5GB free for the model cache
- **OS**: Linux, macOS, or WSL2 on Windows (uses OpenCV; webcam requires native camera access)
- **No GPU required** — SmolVLM2-2.2B is designed for CPU inference

## Installation

```bash
git clone https://github.com/dakshjain-1616/smolvlm2-edge-agent.git
cd smolvlm2-edge-agent
make install                                  # pip install -e .
cp .env.example .env                          # then edit values as needed
```

## Configuration

Every tunable is configurable via CLI flags AND environment variables. CLI flags take precedence.

| Variable | CLI flag | Type | Default | Description |
|---|---|---|---|---|
| `MODEL_NAME` | `--model` | str | `HuggingFaceTB/SmolVLM2-2.2B-Instruct` | HuggingFace model id (April 2026 release). |
| `USE_MOCK_MODE` | `--mock` | bool | `false` | Bypass model loading; deterministic stub responses. |
| `MODEL_CACHE_DIR` | — | path | `./models` | Where the HF model is cached on disk. |
| `DB_PATH` | `--db-path` | path | `./data/observations.db` | SQLite database file. |
| `FRAME_DIFF_THRESHOLD` | `--threshold` | float | `0.15` | Motion sensitivity (0–1). Higher = less sensitive. |
| `MIN_CONFIDENCE` | `--min-confidence` | float | `0.5` | Minimum VLM confidence to log an observation. |
| `PROCESSING_INTERVAL` | `--interval` | float | `1.0` | Seconds between frame samples. |
| `MAX_OBSERVATIONS` | — | int | `10000` | Cap on stored rows; older observations are pruned. |
| `DASHBOARD_HOST` | `--host` | str | `0.0.0.0` | FastAPI bind host. |
| `DASHBOARD_PORT` | `--port` | int | `8080` | FastAPI port. |
| `INPUT_SOURCE` | `--input` / `-i` | str | `0` | Camera index (`0`, `1`, …) or path to image folder. |
| `OUTPUT_DIR` | `--output-dir` | path | `./data/observations/` | Where observation artifacts are written. |
| `THUMBNAIL_DIR` | — | path | `./data/thumbnails/` | Where frame thumbnails are saved. |
| `LOG_LEVEL` | `--log-level` | str | `INFO` | Python logging level. |
| `LOG_FILE` | `--log-file` | path | `./data/agent.log` | Optional log file. |

## Usage

### Quick start (mock mode, no model download)

```bash
mkdir -p data/test_images
python3 -m src --mock --input ./data/test_images --duration 30
```

This runs the agent for 30 seconds against the `data/test_images/` folder using the mock VLM, populates `data/observations.db`, and writes thumbnails to `data/thumbnails/`.

### Run against a webcam

```bash
python3 -m src --input 0 --port 8080
```

Camera index `0` is the default device. Use `1`, `2`, … for additional cameras. Open `http://localhost:8080` in a browser to see the live dashboard.

### Run against an image folder

```bash
python3 -m src --input ./images --interval 2.0
```

Iterates over `./images` at 2-second intervals.

### Dashboard only (read-mode)

```bash
python3 -m src --mode dashboard --port 8080
```

Serves the dashboard against an existing `data/observations.db` without running the agent.

## API Reference

The FastAPI dashboard exposes the following endpoints:

| Method | Path | Returns |
|---|---|---|
| `GET` | `/` | HTML dashboard (live feed + recent observations). |
| `GET` | `/api/stats` | `{"total_observations": int, "status": "active" \| "idle"}` |
| `GET` | `/api/observations?limit=50&offset=0` | Paginated list of observations: `[{id, timestamp, description, confidence, thumbnail_path}]` |
| `GET` | `/api/search?q=<term>` | Full-text search over observation descriptions. |
| `GET` | `/api/thumbnail/{id}` | Returns the JPEG thumbnail bytes for an observation. |
| `GET` | `/health` | `{"status": "ok"}` — liveness probe. |

## Models Used

| Model | Provider | Role | Notes |
|---|---|---|---|
| `HuggingFaceTB/SmolVLM2-2.2B-Instruct` | HuggingFaceTB | Vision-language inference | April 2026 release, 2.2B params, CPU-friendly, ~180K downloads in launch week. The default `--model` argument and `MODEL_NAME` env var both point here. |

No other models are referenced in code, config, or docs.

## Testing

```bash
make test                  # python3 -m pytest tests/ -v
make lint                  # ruff check src/ tests/ --fix
make typecheck             # mypy src/ --ignore-missing-imports
```

Test coverage:

- `tests/test_db.py` — 10 tests (SQLite schema, CRUD, search)
- `tests/test_vision.py` — 6 tests (mock VLM, prompt rendering)
- `tests/test_agent.py` — 9 tests (motion detection, agent loop)
- `tests/test_dashboard.py` — 6 tests (HTTP route handlers)
- `tests/test_cli.py` — 7 tests (argparse, env-var loading)

**Total: 36 tests, all passing.** No skipped tests. The VLM is mocked in every test so no model download is triggered during `make test`.

## Project Structure

```
smolvlm2-edge-agent/
├── src/
│   ├── __init__.py
│   ├── __main__.py              # python -m src entry point
│   ├── agent.py                 # MotionDetector + VisionAgent
│   ├── vision.py                # VisionEngine (SmolVLM2 wrapper, with MockVisionEngine)
│   ├── db.py                    # SQLite Database class
│   ├── dashboard.py              # FastAPI app factory + route handlers
│   └── cli.py                   # argparse + env loading
├── tests/                        # 36 pytest tests, VLM fully mocked
├── data/.gitkeep                 # observations.db, thumbnails/, test_images/ land here
├── models/.gitkeep               # HF model cache
├── pyproject.toml                # ruff + mypy config + console_script
├── requirements.txt              # pinned runtime deps
├── Makefile                      # install, test, lint, typecheck, run, clean
├── .env.example                  # documented env vars
├── .gitignore
├── BUILD_NOTES.md                # build/verification trace
└── PUBLISH.md                    # exact GitHub push commands
```

## Contributing

PRs welcome. Before submitting:

```bash
make lint && make typecheck && make test
```

All three must pass with zero errors.

## License

MIT — see [LICENSE](LICENSE) (add one before publishing).
