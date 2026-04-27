"""Tests for vision module."""

import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.vision import VisionEngine


class TestVisionEngine:
    """Test suite for VisionEngine class."""
    
    @pytest.fixture
    def mock_engine(self):
        """Create a mock vision engine."""
        return VisionEngine(use_mock=True)
    
    @pytest.fixture
    def sample_image(self):
        """Create a sample image for testing."""
        # Create a simple RGB image
        img = Image.new('RGB', (100, 100), color='red')
        return img
    
    @pytest.fixture
    def sample_numpy_image(self):
        """Create a sample numpy image (BGR format like OpenCV)."""
        # Create BGR image (OpenCV format)
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img[:, :, 2] = 255  # Red in BGR
        return img
    
    def test_mock_mode_initialization(self, mock_engine):
        """Test that mock mode initializes correctly."""
        assert mock_engine.use_mock is True
        assert mock_engine.is_ready() is True
        assert mock_engine.model is None
        assert mock_engine.processor is None
    
    def test_mock_analyze_returns_string(self, mock_engine, sample_image):
        """Test that mock analyze returns a string description."""
        description, confidence = mock_engine.analyze(sample_image)
        
        assert isinstance(description, str)
        assert len(description) > 0
        assert isinstance(confidence, float)
        assert 0.0 <= confidence <= 1.0
    
    def test_mock_analyze_returns_different_responses(self, mock_engine, sample_image):
        """Test that mock returns different responses."""
        responses = set()
        for _ in range(10):
            desc, _ = mock_engine.analyze(sample_image)
            responses.add(desc)
        
        # Should have multiple different responses
        assert len(responses) > 1
    
    def test_mock_analyze_with_numpy_array(self, mock_engine, sample_numpy_image):
        """Test mock analyze with numpy array input."""
        description, confidence = mock_engine.analyze(sample_numpy_image)
        
        assert isinstance(description, str)
        assert isinstance(confidence, float)
    
    def test_mock_analyze_with_image_path(self, mock_engine):
        """Test mock analyze with image file path."""
        # Create a temporary image file
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
            img = Image.new('RGB', (100, 100), color='blue')
            img.save(f.name)
            img_path = f.name
        
        try:
            description, confidence = mock_engine.analyze(img_path)
            
            assert isinstance(description, str)
            assert isinstance(confidence, float)
        finally:
            Path(img_path).unlink(missing_ok=True)
    
    def test_mock_analyze_with_custom_prompt(self, mock_engine, sample_image):
        """Test mock analyze with custom prompt."""
        prompt = "What objects are in this image?"
        description, confidence = mock_engine.analyze(sample_image, prompt=prompt)
        
        assert isinstance(description, str)
        assert isinstance(confidence, float)
    
    def test_mock_confidence_range(self, mock_engine, sample_image):
        """Test that mock confidence is within valid range."""
        for _ in range(20):
            _, confidence = mock_engine.analyze(sample_image)
            assert 0.0 <= confidence <= 1.0
    
    def test_mock_counter_increments(self, mock_engine, sample_image):
        """Test that mock counter increments correctly."""
        initial_counter = mock_engine._mock_counter
        
        mock_engine.analyze(sample_image)
        assert mock_engine._mock_counter == initial_counter + 1
        
        mock_engine.analyze(sample_image)
        assert mock_engine._mock_counter == initial_counter + 2
    
    def test_to_pil_with_pil_image(self, mock_engine, sample_image):
        """Test _to_pil with PIL Image input."""
        result = mock_engine._to_pil(sample_image)
        assert isinstance(result, Image.Image)
    
    def test_to_pil_with_numpy_array(self, mock_engine, sample_numpy_image):
        """Test _to_pil with numpy array input."""
        result = mock_engine._to_pil(sample_numpy_image)
        assert isinstance(result, Image.Image)
        assert result.size == (100, 100)
    
    def test_to_pil_with_file_path(self, mock_engine):
        """Test _to_pil with file path input."""
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
            img = Image.new('RGB', (50, 50), color='green')
            img.save(f.name)
            img_path = f.name
        
        try:
            result = mock_engine._to_pil(img_path)
            assert isinstance(result, Image.Image)
            assert result.size == (50, 50)
        finally:
            Path(img_path).unlink(missing_ok=True)
    
    def test_to_pil_invalid_input(self, mock_engine):
        """Test _to_pil with invalid input."""
        with pytest.raises(ValueError):
            mock_engine._to_pil(12345)  # Invalid type
    
    def test_model_name_attribute(self, mock_engine):
        """Test that model_name is set correctly."""
        assert mock_engine.model_name == "HuggingFaceTB/SmolVLM2-2.2B-Instruct"
    
    def test_custom_model_name(self):
        """Test initialization with custom model name."""
        engine = VisionEngine(
            model_name="custom/model",
            use_mock=True
        )
        assert engine.model_name == "custom/model"
