"""Dashboard module for SmolVLM2 Edge Vision Agent."""

import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from .db import Database

logger = logging.getLogger(__name__)

DASHBOARD_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>SmolVLM2 Edge Vision Dashboard</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: #1a1a2e;
            color: #eee;
            min-height: 100vh;
        }
        .header {
            background: #16213e;
            padding: 1rem 2rem;
            border-bottom: 2px solid #0f3460;
        }
        .header h1 {
            color: #e94560;
            font-size: 1.5rem;
        }
        .container {
            max-width: 1400px;
            margin: 0 auto;
            padding: 2rem;
        }
        .stats-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 1rem;
            margin-bottom: 2rem;
        }
        .stat-card {
            background: #16213e;
            padding: 1.5rem;
            border-radius: 8px;
            border: 1px solid #0f3460;
        }
        .stat-card h3 {
            color: #e94560;
            font-size: 0.9rem;
            margin-bottom: 0.5rem;
            text-transform: uppercase;
        }
        .stat-card .value {
            font-size: 2rem;
            font-weight: bold;
        }
        .search-section {
            background: #16213e;
            padding: 1.5rem;
            border-radius: 8px;
            margin-bottom: 2rem;
            border: 1px solid #0f3460;
        }
        .search-section input {
            width: 100%;
            padding: 0.75rem;
            border: 1px solid #0f3460;
            border-radius: 4px;
            background: #1a1a2e;
            color: #eee;
            font-size: 1rem;
        }
        .search-section input:focus {
            outline: none;
            border-color: #e94560;
        }
        .observations-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(300px, 1fr));
            gap: 1rem;
        }
        .observation-card {
            background: #16213e;
            border-radius: 8px;
            overflow: hidden;
            border: 1px solid #0f3460;
            transition: transform 0.2s;
        }
        .observation-card:hover {
            transform: translateY(-4px);
            border-color: #e94560;
        }
        .observation-card img {
            width: 100%;
            height: 200px;
            object-fit: cover;
            background: #0f3460;
        }
        .observation-card .content {
            padding: 1rem;
        }
        .observation-card .timestamp {
            color: #888;
            font-size: 0.8rem;
            margin-bottom: 0.5rem;
        }
        .observation-card .description {
            margin-bottom: 0.5rem;
            line-height: 1.4;
        }
        .observation-card .confidence {
            display: inline-block;
            background: #e94560;
            color: white;
            padding: 0.25rem 0.5rem;
            border-radius: 4px;
            font-size: 0.8rem;
        }
        .no-results {
            text-align: center;
            padding: 3rem;
            color: #888;
        }
        .refresh-btn {
            background: #e94560;
            color: white;
            border: none;
            padding: 0.75rem 1.5rem;
            border-radius: 4px;
            cursor: pointer;
            font-size: 1rem;
            margin-bottom: 1rem;
        }
        .refresh-btn:hover {
            background: #c73e54;
        }
        .status-indicator {
            display: inline-block;
            width: 10px;
            height: 10px;
            border-radius: 50%;
            margin-right: 0.5rem;
        }
        .status-active {
            background: #4ade80;
            animation: pulse 2s infinite;
        }
        @keyframes pulse {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.5; }
        }
    </style>
</head>
<body>
    <div class="header">
        <h1>🔍 SmolVLM2 Edge Vision Dashboard</h1>
    </div>
    <div class="container">
        <div class="stats-grid">
            <div class="stat-card">
                <h3>Total Observations</h3>
                <div class="value" id="total-observations">{{ total_count }}</div>
            </div>
            <div class="stat-card">
                <h3>Status</h3>
                <div class="value">
                    <span class="status-indicator status-active"></span>Active
                </div>
            </div>
        </div>
        
        <div class="search-section">
            <input type="text" id="search-input" placeholder="Search observations..." 
                   value="{{ search_query }}" onkeyup="handleSearch(event)">
        </div>
        
        <button class="refresh-btn" onclick="refreshData()">🔄 Refresh</button>
        
        <div class="observations-grid" id="observations-grid">
            {% for obs in observations %}
            <div class="observation-card">
                <img src="/thumbnail/{{ obs.thumbnail_path }}" 
                     alt="Observation {{ obs.id }}"
                     onerror="this.src='data:image/svg+xml,<svg xmlns=%22http://www.w3.org/2000/svg%22 width=%22300%22 height=%22200%22><rect fill=%22%230f3460%22 width=%22300%22 height=%22200%22/><text fill=%22%23888%22 x=%2250%%22 y=%2250%%22 text-anchor=%22middle%22>Image not found</text></svg>'">
                <div class="content">
                    <div class="timestamp">{{ obs.timestamp.strftime('%Y-%m-%d %H:%M:%S') }}</div>
                    <div class="description">{{ obs.description }}</div>
                    <span class="confidence">{{ "%.0f" | format(obs.confidence * 100) }}% confidence</span>
                </div>
            </div>
            {% endfor %}
        </div>
        
        {% if not observations %}
        <div class="no-results">
            <p>No observations found. Start the agent to begin collecting data.</p>
        </div>
        {% endif %}
    </div>
    
    <script>
        function handleSearch(event) {
            if (event.key === 'Enter') {
                const query = document.getElementById('search-input').value;
                window.location.href = query ? '/?search=' + encodeURIComponent(query) : '/';
            }
        }
        
        function refreshData() {
            window.location.reload();
        }
        
        setInterval(() => {
            window.location.reload();
        }, 30000);
    </script>
</body>
</html>
"""


def create_dashboard_app(db_path: str, thumbnail_dir: str) -> FastAPI:
    """Create and configure the FastAPI dashboard application."""
    app = FastAPI(
        title="SmolVLM2 Edge Vision Dashboard",
        description="Real-time vision agent dashboard",
        version="0.1.0"
    )
    
    db = Database(db_path)
    thumbnail_path = Path(thumbnail_dir)
    
    @app.get("/", response_class=HTMLResponse)
    async def dashboard(
        request: Request,
        search: Optional[str] = Query(None, description="Search query")
    ) -> HTMLResponse:
        """Render the main dashboard page."""
        try:
            if search:
                observations = db.search_observations(search, limit=50)
            else:
                observations = db.get_all_observations(limit=50)
            
            total_count = db.get_observation_count()
            
            import jinja2
            template = jinja2.Template(DASHBOARD_TEMPLATE)
            html = template.render(
                observations=observations,
                total_count=total_count,
                search_query=search or ""
            )
            
            return HTMLResponse(content=html)
            
        except Exception as e:
            logger.error(f"Error rendering dashboard: {e}")
            raise HTTPException(status_code=500, detail=str(e))
    
    @app.get("/api/observations")
    async def get_observations(
        limit: int = Query(100, ge=1, le=1000),
        offset: int = Query(0, ge=0),
        search: Optional[str] = Query(None)
    ) -> JSONResponse:
        """Get observations as JSON API."""
        try:
            if search:
                observations = db.search_observations(search, limit=limit)
            else:
                observations = db.get_all_observations(limit=limit, offset=offset)
            
            return JSONResponse(content=[
                {
                    "id": obs.id,
                    "timestamp": obs.timestamp.isoformat(),
                    "thumbnail_path": obs.thumbnail_path,
                    "description": obs.description,
                    "confidence": obs.confidence
                }
                for obs in observations
            ])
            
        except Exception as e:
            logger.error(f"Error fetching observations: {e}")
            raise HTTPException(status_code=500, detail=str(e))
    
    @app.get("/api/stats")
    async def get_stats() -> JSONResponse:
        """Get dashboard statistics."""
        try:
            total = db.get_observation_count()
            return JSONResponse(content={
                "total_observations": total,
                "status": "active",
                "timestamp": datetime.now().isoformat()
            })
        except Exception as e:
            logger.error(f"Error fetching stats: {e}")
            raise HTTPException(status_code=500, detail=str(e))
    
    @app.get("/thumbnail/{path:path}")
    async def get_thumbnail(path: str) -> StreamingResponse:
        """Serve thumbnail images."""
        try:
            full_path = thumbnail_path / path
            
            if not full_path.exists():
                raise HTTPException(status_code=404, detail="Thumbnail not found")
            
            def iterfile():
                with open(full_path, "rb") as f:
                    yield from f
            
            return StreamingResponse(
                iterfile(),
                media_type="image/jpeg"
            )
            
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Error serving thumbnail: {e}")
            raise HTTPException(status_code=500, detail=str(e))
    
    @app.get("/api/health")
    async def health_check() -> JSONResponse:
        """Health check endpoint."""
        return JSONResponse(content={
            "status": "healthy",
            "timestamp": datetime.now().isoformat()
        })
    
    return app


def run_dashboard(
    db_path: str,
    thumbnail_dir: str,
    host: str = "0.0.0.0",
    port: int = 8080,
    debug: bool = False
) -> None:
    """Run the dashboard server."""
    import uvicorn
    
    app = create_dashboard_app(db_path, thumbnail_dir)
    
    logger.info(f"Starting dashboard server on {host}:{port}")
    
    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level="debug" if debug else "info"
    )
