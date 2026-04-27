"""Tests for agent module."""

import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from src.agent import MotionDetector, VisionAgent
from src.db import Database, Observation
from src.vision import VisionEngine


class TestMotionDetector:
    """Test suite for MotionDetector class."""
    
    @pytest.fixture
    def detector(self):
        """Create a motion detector."""
        return MotionDetector(threshold=0.15, min_area=500)
    
    @pytest.fixture
    def sample_frame(self):
        """Create a sample video frame."""
        # Create a 640x480 BGR frame (OpenCV format)
        return np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    def test_initialization(self, detector):
        """Test motion detector initialization."""
        assert detector.threshold == 0.15
        assert detector.min_area == 500
        assert detector.prev_gray is None
    
    def test_first_frame_no_motion(self, detector, sample_frame):
        """Test that first frame never triggers motion."""
        motion_detected, motion_score = detector.detect(sample_frame)
        
        assert motion_detected is False
        assert motion_score == 0.0
        assert detector.prev_gray is not None
    
    def test_no_motion_similar_frames(self, detector, sample_frame):
        """Test that similar frames don't trigger motion."""
        # First frame
        detector.detect(sample_frame)
        
        # Second identical frame
        motion_detected, motion_score = detector.detect(sample_frame.copy())
        
        # Should not detect motion for identical frames
        assert motion_detected is False
        assert motion_score == 0.0
    
    def test_motion_detection(self, detector):
        """Test motion detection with different frames."""
        # First frame - black
        frame1 = np.zeros((480, 640, 3), dtype=np.uint8)
        detector.detect(frame1)
        
        # Second frame - white (significant difference)
        frame2 = np.ones((480, 640, 3), dtype=np.uint8) * 255
        motion_detected, motion_score = detector.detect(frame2)
        
        # Should detect motion
        assert motion_detected is True
        assert motion_score > 0.0
    
    def test_reset(self, detector, sample_frame):
        """Test motion detector reset."""
        detector.detect(sample_frame)
        assert detector.prev_gray is not None
        
        detector.reset()
        assert detector.prev_gray is None


class TestVisionAgent:
    """Test suite for VisionAgent class."""
    
    @pytest.fixture
    def temp_db(self):
        """Create a temporary database."""
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name
        db = Database(db_path)
        yield db
        import os
        if os.path.exists(db_path):
            os.unlink(db_path)
    
    @pytest.fixture
    def mock_engine(self):
        """Create a mock vision engine."""
        return VisionEngine(use_mock=True)
    
    @pytest.fixture
    def agent(self, temp_db, mock_engine, tmp_path):
        """Create a vision agent."""
        output_dir = tmp_path / "observations"
        thumbnail_dir = tmp_path / "thumbnails"
        
        return VisionAgent(
            db=temp_db,
            vision_engine=mock_engine,
            motion_threshold=0.15,
            min_confidence=0.5,
            processing_interval=0.1,
            output_dir=output_dir,
            thumbnail_dir=thumbnail_dir
        )
    
    @pytest.fixture
    def sample_frame(self):
        """Create a sample video frame."""
        return np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    def test_initialization(self, agent, temp_db, mock_engine):
        """Test agent initialization."""
        assert agent.db == temp_db
        assert agent.vision_engine == mock_engine
        assert agent.motion_detector is not None
        assert agent.min_confidence == 0.5
        assert agent.running is False
    
    def test_process_frame_no_motion(self, agent, sample_frame):
        """Test processing frame without motion."""
        # First frame won't trigger motion
        result = agent.process_frame(sample_frame)
        assert result is None
    
    def test_process_frame_with_motion(self, agent):
        """Test processing frame with motion."""
        # First frame - black
        frame1 = np.zeros((480, 640, 3), dtype=np.uint8)
        agent.process_frame(frame1)
        
        # Second frame - white (triggers motion)
        frame2 = np.ones((480, 640, 3), dtype=np.uint8) * 255
        
        # Wait for processing interval
        import time
        time.sleep(0.15)
        
        result = agent.process_frame(frame2)
        
        # Should return an observation
        assert result is not None
        assert isinstance(result, Observation)
        assert result.confidence >= agent.min_confidence
    
    def test_save_thumbnail(self, agent, sample_frame):
        """Test thumbnail saving."""
        timestamp = datetime.now()
        thumbnail_path = agent._save_thumbnail(sample_frame, timestamp)
        
        assert thumbnail_path.exists()
        assert thumbnail_path.suffix == ".jpg"
        assert thumbnail_path.parent == agent.thumbnail_dir
    
    def test_get_stats(self, agent, sample_frame):
        """Test getting statistics."""
        # Process some frames
        agent.process_frame(sample_frame)
        
        stats = agent.get_stats()
        
        assert "frames_processed" in stats
        assert stats["frames_processed"] >= 1
    
    def test_stop(self, agent):
        """Test stopping the agent."""
        agent.running = True
        agent.stop()
        assert agent.running is False


class TestVisionAgentImageFolder:
    """Test suite for VisionAgent image folder processing."""
    
    @pytest.fixture
    def temp_db(self):
        """Create a temporary database."""
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name
        db = Database(db_path)
        yield db
        import os
        if os.path.exists(db_path):
            os.unlink(db_path)
    
    @pytest.fixture
    def mock_engine(self):
        """Create a mock vision engine."""
        return VisionEngine(use_mock=True)
    
    @pytest.fixture
    def image_folder(self, tmp_path):
        """Create a folder with test images."""
        folder = tmp_path / "test_images"
        folder.mkdir()
        
        # Create some test images
        from PIL import Image
        for i in range(3):
            img = Image.new('RGB', (100, 100), color=['red', 'green', 'blue'][i])
            img.save(folder / f"test_{i}.jpg")
        
        return folder
    
    @pytest.fixture
    def agent(self, temp_db, mock_engine, tmp_path):
        """Create a vision agent."""
        output_dir = tmp_path / "observations"
        thumbnail_dir = tmp_path / "thumbnails"
        
        return VisionAgent(
            db=temp_db,
            vision_engine=mock_engine,
            motion_threshold=0.01,  # Low threshold for testing
            min_confidence=0.1,  # Low confidence for testing
            processing_interval=0.01,
            output_dir=output_dir,
            thumbnail_dir=thumbnail_dir
        )
    
    def test_process_image_folder(self, agent, image_folder):
        """Test processing an image folder."""
        observations = agent.process_image_folder(image_folder, delay=0)
        
        assert isinstance(observations, list)
        # Should process all images
        assert len(observations) > 0
    
    def test_process_image_folder_not_found(self, agent):
        """Test processing non-existent folder."""
        with pytest.raises(FileNotFoundError):
            agent.process_image_folder("/nonexistent/folder")
    
    def test_process_image_folder_empty(self, agent, tmp_path):
        """Test processing empty folder."""
        empty_folder = tmp_path / "empty"
        empty_folder.mkdir()
        
        observations = agent.process_image_folder(empty_folder)
        
        assert observations == []
