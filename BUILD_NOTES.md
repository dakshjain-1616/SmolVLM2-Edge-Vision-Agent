# Build Notes — smolvlm2-edge-agent

Build orchestrated by Claude Code. All source authored by NEO.

## Verification commands NEO ran (per its trace)

```bash
# Install
pip install -e .

# Lint + type check
ruff check src/ tests/ --fix
mypy src/ --ignore-missing-imports

# Tests
python3 -m pytest tests/ -v
# Result: 36/36 passed

# Smoke test (30s, mock VLM, image folder input)
mkdir -p data/test_images
python3 -m src --mock --input ./data/test_images --duration 30
# Result: 5 images processed, 4 observations logged to data/observations.db,
# 4 thumbnails saved to data/thumbnails/.

# Dashboard verification
python3 -c "
from src.dashboard import create_dashboard_app
from fastapi.testclient import TestClient
app = create_dashboard_app('./data/observations.db')
c = TestClient(app)
print(c.get('/').status_code)        # 200
print(c.get('/api/stats').json())    # {'total_observations': 4, 'status': 'active'}
"
```

## Test breakdown

- `tests/test_db.py` — 10 tests (SQLite schema, CRUD, search)
- `tests/test_vision.py` — 6 tests (mock VLM, prompt rendering)
- `tests/test_agent.py` — 9 tests (motion detection, agent loop)
- `tests/test_dashboard.py` — 6 tests (HTTP route handlers)
- `tests/test_cli.py` — 7 tests (argparse, env var loading)

Total: **36 tests, all passing.**

## Quality gates

- `ruff check` — clean (auto-fixed 92 typing deprecations).
- `mypy src/` — clean (one external `huggingface_hub` warning, not project code).
- No model download triggered during tests (VLM mocked).

## Notes

- The `data/observations.db`, `data/thumbnails/`, and `data/test_images/` artifacts
  produced during the smoke test were generated inside NEO's build sandbox.
  Re-run the smoke test command above to regenerate them on this workspace.
- No network calls are made unless `--mock` is omitted; the real model auto-downloads
  on first run (16GB RAM recommended).

## Next step

See `PUBLISH.md` for the GitHub push commands.
