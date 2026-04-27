# SmolVLM2 Edge Vision Agent - Publication Guide

## Overview

The SmolVLM2 Edge Vision Agent is a production-ready Python application that performs real-time video analysis using the SmolVLM2-2.2B vision language model. It features motion detection, intelligent frame differencing, and a web dashboard for monitoring observations.

## Features

- **Real-time Motion Detection**: OpenCV-based frame differencing with configurable thresholds
- **VLM Integration**: Uses HuggingFaceTB/SmolVLM2-2.2B-Instruct for image analysis
- **Mock Mode**: Test without downloading large models
- **SQLite Database**: Persistent storage of observations with search capabilities
- **Web Dashboard**: FastAPI-based dashboard with live feed, logs, and search
- **CLI Interface**: Full command-line interface with environment variable support

## Installation

```bash
# Clone or extract the project
cd /root/27_all5/projects/smolvlm2-edge-agent

# Install dependencies
pip install -e . --break-system-packages

# Or use the Makefile
make install
```

## Quick Start

### 1. Run with Mock Mode (No Model Download)

```bash
# Process an image folder with mock VLM
python -m src --mock --input ./data/test_images --duration 30

# Or use the CLI directly
edge-vision --mock --input ./data/test_images --duration 30
```

### 2. Start the Dashboard

```bash
# In a separate terminal
edge-vision --mode dashboard --port 8080

# Access at http://localhost:8080
```

### 3. Run with Real Model (Requires GPU/CPU with sufficient RAM)

```bash
# Configure environment
cp .env.example .env
# Edit .env to set your preferences

# Run the agent
edge-vision --input 0  # Use camera 0
```

## Configuration

Create a `.env` file:

```bash
MODEL_NAME=HuggingFaceTB/SmolVLM2-2.2B-Instruct
DB_PATH=./data/observations.db
USE_MOCK_MODE=true
LOG_LEVEL=INFO
DASHBOARD_PORT=8080
DASHBOARD_HOST=0.0.0.0
```

## CLI Usage

```bash
edge-vision --help

# Options:
#   --mode {agent,dashboard}    Run mode (default: agent)
#   --input, -i                 Input source: camera index or image folder
#   --mock                      Use mock VLM mode
#   --model                     HuggingFace model name
#   --db-path                   Path to SQLite database
#   --motion-threshold          Motion detection threshold (default: 0.15)
#   --min-confidence            Minimum confidence for observations (default: 0.5)
#   --interval                  Seconds between VLM calls (default: 1.0)
#   --duration                  Duration to run in seconds
#   --port                      Dashboard port (default: 8080)
#   --host                      Dashboard host (default: 0.0.0.0)
#   --log-level                 Logging level (DEBUG, INFO, WARNING, ERROR)
```

## Testing

```bash
# Run all tests
make test

# Or directly
python -m pytest tests/ -v

# Run linting
make lint

# Run type checking
make typecheck
```

## Project Structure

```
/root/27_all5/projects/smolvlm2-edge-agent/
├── src/
│   ├── __init__.py          # Package initialization
│   ├── __main__.py          # Entry point
│   ├── cli.py               # CLI argument parsing
│   ├── db.py                # SQLite database operations
│   ├── vision.py            # VisionEngine with VLM integration
│   ├── agent.py             # Main processing loop
│   └── dashboard.py         # FastAPI web dashboard
├── tests/
│   ├── test_db.py           # Database tests (10 tests)
│   ├── test_vision.py       # Vision engine tests (6 tests)
│   ├── test_agent.py        # Agent tests (9 tests)
│   ├── test_dashboard.py    # Dashboard tests (6 tests)
│   └── test_cli.py          # CLI tests (7 tests)
├── data/                    # Data directory
├── models/                  # Model cache directory
├── pyproject.toml           # Project configuration
├── requirements.txt         # Dependencies
├── Makefile                 # Build automation
└── .env.example             # Environment template
```

## API Endpoints

When running in dashboard mode:

- `GET /` - Main dashboard HTML
- `GET /api/health` - Health check
- `GET /api/stats` - Statistics (total observations, status)
- `GET /api/observations` - List observations (supports search, limit, offset)
- `GET /thumbnail/{path}` - Serve thumbnail images

## Database Schema

```sql
CREATE TABLE observations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    thumbnail_path TEXT NOT NULL,
    description TEXT NOT NULL,
    confidence REAL NOT NULL
);

CREATE INDEX idx_timestamp ON observations(timestamp);
CREATE INDEX idx_confidence ON observations(confidence);
```

## License

MIT License - See LICENSE file for details.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Run tests: `make test`
4. Submit a pull request

## Support

For issues and feature requests, please use the GitHub issue tracker.
