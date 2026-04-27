"""Tests for database module."""

import os
import tempfile
from datetime import datetime
from pathlib import Path

import pytest

from src.db import Database, Observation


class TestDatabase:
    """Test suite for Database class."""
    
    @pytest.fixture
    def temp_db(self):
        """Create a temporary database for testing."""
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name
        db = Database(db_path)
        yield db
        # Cleanup
        if os.path.exists(db_path):
            os.unlink(db_path)
    
    def test_database_initialization(self, temp_db):
        """Test database is initialized correctly."""
        assert temp_db.db_path.exists()
        assert temp_db.get_observation_count() == 0
    
    def test_add_observation(self, temp_db):
        """Test adding an observation."""
        obs = Observation(
            timestamp=datetime.now(),
            thumbnail_path="/path/to/thumb.jpg",
            description="Test observation",
            confidence=0.85
        )
        
        obs_id = temp_db.add_observation(obs)
        
        assert obs_id == 1
        assert temp_db.get_observation_count() == 1
    
    def test_get_observation(self, temp_db):
        """Test retrieving a single observation."""
        obs = Observation(
            timestamp=datetime(2024, 1, 15, 10, 30, 0),
            thumbnail_path="/path/to/thumb.jpg",
            description="Test observation",
            confidence=0.85
        )
        
        obs_id = temp_db.add_observation(obs)
        retrieved = temp_db.get_observation(obs_id)
        
        assert retrieved is not None
        assert retrieved.id == obs_id
        assert retrieved.description == "Test observation"
        assert retrieved.confidence == 0.85
        assert retrieved.thumbnail_path == "/path/to/thumb.jpg"
    
    def test_get_observation_not_found(self, temp_db):
        """Test retrieving non-existent observation."""
        result = temp_db.get_observation(999)
        assert result is None
    
    def test_get_all_observations(self, temp_db):
        """Test retrieving all observations."""
        # Add multiple observations
        for i in range(5):
            obs = Observation(
                timestamp=datetime.now(),
                thumbnail_path=f"/path/to/thumb{i}.jpg",
                description=f"Observation {i}",
                confidence=0.7 + i * 0.05
            )
            temp_db.add_observation(obs)
        
        observations = temp_db.get_all_observations(limit=10)
        
        assert len(observations) == 5
        # Should be sorted by timestamp descending
        assert observations[0].description == "Observation 4"
    
    def test_get_all_observations_pagination(self, temp_db):
        """Test pagination of observations."""
        for i in range(10):
            obs = Observation(
                timestamp=datetime.now(),
                thumbnail_path=f"/path/to/thumb{i}.jpg",
                description=f"Observation {i}",
                confidence=0.7
            )
            temp_db.add_observation(obs)
        
        page1 = temp_db.get_all_observations(limit=5, offset=0)
        page2 = temp_db.get_all_observations(limit=5, offset=5)
        
        assert len(page1) == 5
        assert len(page2) == 5
        assert page1[0].description == "Observation 9"
        assert page2[0].description == "Observation 4"
    
    def test_search_observations(self, temp_db):
        """Test searching observations."""
        observations = [
            ("A person walking", 0.8),
            ("A car parked", 0.75),
            ("A person sitting", 0.9),
            ("A dog running", 0.85),
        ]
        
        for desc, conf in observations:
            obs = Observation(
                timestamp=datetime.now(),
                thumbnail_path="/path/to/thumb.jpg",
                description=desc,
                confidence=conf
            )
            temp_db.add_observation(obs)
        
        results = temp_db.search_observations("person")
        
        assert len(results) == 2
        assert all("person" in r.description.lower() for r in results)
    
    def test_search_observations_with_confidence(self, temp_db):
        """Test searching with confidence filter."""
        observations = [
            ("A person walking", 0.8),
            ("A person sitting", 0.9),
            ("A person standing", 0.4),
        ]
        
        for desc, conf in observations:
            obs = Observation(
                timestamp=datetime.now(),
                thumbnail_path="/path/to/thumb.jpg",
                description=desc,
                confidence=conf
            )
            temp_db.add_observation(obs)
        
        results = temp_db.search_observations("person", min_confidence=0.7)
        
        assert len(results) == 2
        assert all(r.confidence >= 0.7 for r in results)
    
    def test_delete_observation(self, temp_db):
        """Test deleting an observation."""
        obs = Observation(
            timestamp=datetime.now(),
            thumbnail_path="/path/to/thumb.jpg",
            description="To be deleted",
            confidence=0.8
        )
        
        obs_id = temp_db.add_observation(obs)
        assert temp_db.get_observation_count() == 1
        
        deleted = temp_db.delete_observation(obs_id)
        
        assert deleted is True
        assert temp_db.get_observation_count() == 0
        assert temp_db.get_observation(obs_id) is None
    
    def test_delete_observation_not_found(self, temp_db):
        """Test deleting non-existent observation."""
        result = temp_db.delete_observation(999)
        assert result is False
    
    def test_clear_all(self, temp_db):
        """Test clearing all observations."""
        for i in range(5):
            obs = Observation(
                timestamp=datetime.now(),
                thumbnail_path=f"/path/to/thumb{i}.jpg",
                description=f"Observation {i}",
                confidence=0.8
            )
            temp_db.add_observation(obs)
        
        count = temp_db.clear_all()
        
        assert count == 5
        assert temp_db.get_observation_count() == 0
