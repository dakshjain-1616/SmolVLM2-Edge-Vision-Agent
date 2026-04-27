"""Tests for dashboard module."""

import tempfile
from datetime import datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.dashboard import create_dashboard_app
from src.db import Database, Observation


class TestDashboard:
    """Test suite for Dashboard."""
    
    @pytest.fixture
    def temp_db(self):
        """Create a temporary database with sample data."""
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name
        db = Database(db_path)
        
        # Add some sample observations
        for i in range(5):
            obs = Observation(
                timestamp=datetime(2024, 1, 15, 10, i, 0),
                thumbnail_path=f"thumb_{i}.jpg",
                description=f"Test observation {i}",
                confidence=0.7 + i * 0.05
            )
            db.add_observation(obs)
        
        yield db_path
        
        import os
        if os.path.exists(db_path):
            os.unlink(db_path)
    
    @pytest.fixture
    def temp_thumbnail_dir(self, tmp_path):
        """Create a temporary thumbnail directory."""
        thumb_dir = tmp_path / "thumbnails"
        thumb_dir.mkdir()
        
        # Create a dummy thumbnail file
        from PIL import Image
        img = Image.new('RGB', (100, 100), color='red')
        img.save(thumb_dir / "thumb_0.jpg")
        
        return str(thumb_dir)
    
    @pytest.fixture
    def client(self, temp_db, temp_thumbnail_dir):
        """Create a test client."""
        app = create_dashboard_app(temp_db, temp_thumbnail_dir)
        return TestClient(app)
    
    def test_dashboard_root(self, client):
        """Test dashboard root endpoint."""
        response = client.get("/")
        
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        # Check that observation data is in the HTML
        assert b"Test observation" in response.content
    
    def test_api_observations(self, client):
        """Test observations API endpoint."""
        response = client.get("/api/observations")
        
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) == 5
        
        # Check structure of first observation
        obs = data[0]
        assert "id" in obs
        assert "timestamp" in obs
        assert "thumbnail_path" in obs
        assert "description" in obs
        assert "confidence" in obs
    
    def test_api_observations_with_limit(self, client):
        """Test observations API with limit."""
        response = client.get("/api/observations?limit=3")
        
        assert response.status_code == 200
        data = response.json()
        assert len(data) == 3
    
    def test_api_observations_with_search(self, client):
        """Test observations API with search."""
        response = client.get("/api/observations?search=observation%200")
        
        assert response.status_code == 200
        data = response.json()
        assert len(data) >= 1
        assert all("observation 0" in obs["description"].lower() for obs in data)
    
    def test_api_stats(self, client):
        """Test stats API endpoint."""
        response = client.get("/api/stats")
        
        assert response.status_code == 200
        data = response.json()
        
        assert "total_observations" in data
        assert data["total_observations"] == 5
        assert "status" in data
        assert data["status"] == "active"
        assert "timestamp" in data
    
    def test_api_health(self, client):
        """Test health check endpoint."""
        response = client.get("/api/health")
        
        assert response.status_code == 200
        data = response.json()
        
        assert data["status"] == "healthy"
        assert "timestamp" in data
    
    def test_thumbnail_endpoint(self, client, temp_thumbnail_dir):
        """Test thumbnail serving endpoint."""
        response = client.get("/thumbnail/thumb_0.jpg")
        
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/jpeg"
    
    def test_thumbnail_not_found(self, client):
        """Test thumbnail endpoint with non-existent file."""
        response = client.get("/thumbnail/nonexistent.jpg")
        
        assert response.status_code == 404
    
    def test_dashboard_with_search(self, client):
        """Test dashboard with search query."""
        response = client.get("/?search=observation%200")
        
        assert response.status_code == 200
        assert b"observation 0" in response.content.lower()
