# SmolVLM2 Edge Vision Agent

## Goal
Build a production-ready, fully functional edge vision agent using SmolVLM2-2.2B for continuous monitoring, change detection, and OCR, running entirely on CPU with a local web dashboard.

## Research Summary
- **Model**: `HuggingFaceTB/SmolVLM2-2.2B` is a multimodal model optimized for edge devices.
- **Inference**: While `llama.cpp` is faster for GGUF, the user specifically requested `transformers` as an option. Given the "production-ready" and "fully functional" requirement, I will use `transformers` with `bitsandbytes` 4-bit quantization (if supported on CPU) or standard `torch` float32/bfloat16 for stability, as `llama.cpp` support for SmolVLM2 might require specific GGUF conversions not yet standard. I will implement a clean `VisionEngine` abstraction to allow future backend swaps.
- **Performance**: 2.2B parameters in 4-bit (if possible) or float16 fits well within 16GB RAM.

## Approach
- **Vision Engine**: Use `transformers` + `AutoProcessor` + `AutoModelForVision2Seq`.
- **Change Detection**: OpenCV-based frame differencing (structural similarity or simple thresholding) to trigger VLM analysis only when significant motion is detected, saving CPU cycles.
- **Database**: SQLite for logging observations, storing metadata and paths to frame thumbnails.
- **Dashboard**: FastAPI + Jinja2 templates + Bootstrap for a responsive, lightweight UI.
- **Concurrency**: Use `asyncio` for the FastAPI server and a background thread for the vision processing loop to prevent UI blocking.

## Subtasks
1. **Project Initialization**: Create directory structure, `pyproject.toml`, `requirements.txt`, `Makefile`, and `.env.example`. Initialize git. (verify: files exist, `git status` shows initial state)
2. **Database Module**: Implement `src/db.py` with SQLite schema for observations and CRUD operations. (verify: `pytest` tests for DB insertion/querying)
3. **Vision Engine**: Implement `src/vision.py` using `transformers` for SmolVLM2-2.2B inference. Include a mock mode for testing. (verify: mock inference returns expected strings)
4. **Agent Logic**: Implement `src/agent.py` for the main loop: capture -> diff -> VLM analysis -> log. (verify: logic handles image folders and webcam mocks)
5. **Web Dashboard**: Implement `src/dashboard.py` using FastAPI to serve the live feed and log data. (verify: server starts and responds to GET /)
6. **CLI & Entrypoint**: Implement `src/cli.py` and `src/__main__.py` with `argparse` and `python-dotenv`. (verify: `python -m smolvlm2_edge_agent --help` works)
7. **Testing & Quality**: Write 8+ tests in `tests/`. Run `ruff`, `mypy`, and `pytest`. (verify: zero errors)
8. **Finalization**: Create `PUBLISH.md`, `BUILD_NOTES.md`, and perform the 30s smoke test. (verify: `make run` works with image folder)

## Deliverables
| File Path | Description |
|-----------|-------------|
| `src/` | Source code modules |
| `tests/` | Pytest suite |
| `pyproject.toml` | Tooling config (ruff, mypy) |
| `Makefile` | Build/test automation |
| `PUBLISH.md` | Git instructions |
| `BUILD_NOTES.md` | Execution logs and smoke test results |

## Evaluation Criteria
- `pytest -q` passes (8+ tests).
- `ruff check .` and `mypy src/` pass with zero errors.
- `make run` starts the dashboard.
- SQLite DB contains rows after a smoke test run.
- No model download during tests.

## Notes
- CPU-only constraint means we prioritize efficient frame-diffing to avoid constant VLM inference.
- Model `HuggingFaceTB/SmolVLM2-2.2B` will be loaded with `device_map="cpu"`.
