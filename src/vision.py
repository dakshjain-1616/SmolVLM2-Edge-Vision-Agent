"""Vision module for SmolVLM2 Edge Vision Agent."""

import logging
from pathlib import Path
from typing import Optional, Union

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


class VisionEngine:
    """Vision Language Model engine using SmolVLM2-2.2B."""
    
    def __init__(
        self,
        model_name: str = "HuggingFaceTB/SmolVLM2-2.2B-Instruct",
        use_mock: bool = False,
        device: Optional[str] = None,
        cache_dir: Optional[Union[str, Path]] = None
    ) -> None:
        """Initialize the vision engine."""
        self.model_name = model_name
        self.use_mock = use_mock
        self.device = device
        self.cache_dir = Path(cache_dir) if cache_dir else None
        
        self.model = None
        self.processor = None
        self._mock_counter = 0
        
        if not use_mock:
            self._load_model()
        else:
            logger.info("VisionEngine running in MOCK mode")
    
    def _load_model(self) -> None:
        """Load the SmolVLM2 model and processor."""
        try:
            from transformers import AutoProcessor, AutoModelForVision2Seq
            
            logger.info(f"Loading model: {self.model_name}")
            
            load_kwargs = {}
            if self.cache_dir:
                load_kwargs["cache_dir"] = str(self.cache_dir)
            
            self.processor = AutoProcessor.from_pretrained(
                self.model_name,
                **load_kwargs
            )
            
            self.model = AutoModelForVision2Seq.from_pretrained(
                self.model_name,
                torch_dtype="auto",
                device_map=self.device or "auto",
                **load_kwargs
            )
            
            logger.info("Model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            logger.warning("Falling back to mock mode")
            self.use_mock = True
    
    def analyze(
        self,
        image: Union[np.ndarray, Image.Image, str, Path],
        prompt: Optional[str] = None
    ) -> tuple[str, float]:
        """Analyze an image and return description with confidence."""
        if self.use_mock:
            return self._mock_analyze(image, prompt)
        
        return self._real_analyze(image, prompt)
    
    def _mock_analyze(
        self,
        image: Union[np.ndarray, Image.Image, str, Path],
        prompt: Optional[str] = None
    ) -> tuple[str, float]:
        """Mock inference for testing."""
        self._mock_counter += 1
        
        mock_responses = [
            "A person walking in a hallway",
            "An office desk with a computer monitor",
            "A car parked on the street",
            "A dog sitting on a couch",
            "A bookshelf with various books",
            "A kitchen with modern appliances",
            "A garden with flowers and plants",
            "A street intersection with traffic lights",
        ]
        
        response = mock_responses[self._mock_counter % len(mock_responses)]
        confidence = 0.7 + (self._mock_counter % 3) * 0.1
        
        logger.debug(f"Mock analysis {self._mock_counter}: {response}")
        return response, confidence
    
    def _real_analyze(
        self,
        image: Union[np.ndarray, Image.Image, str, Path],
        prompt: Optional[str] = None
    ) -> tuple[str, float]:
        """Real VLM inference using SmolVLM2."""
        import torch
        
        pil_image = self._to_pil(image)
        
        if prompt is None:
            prompt = "Describe what you see in this image."
        
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_image},
                    {"type": "text", "text": prompt}
                ]
            }
        ]
        
        inputs = self.processor(
            text=self.processor.apply_chat_template(messages, add_generation_prompt=True),
            images=pil_image,
            return_tensors="pt"
        )
        
        if self.device:
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
        elif hasattr(self.model, 'device'):
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=100,
                do_sample=False,
                num_beams=1
            )
        
        response = self.processor.batch_decode(
            outputs,
            skip_special_tokens=True
        )[0]
        
        if "Assistant:" in response:
            response = response.split("Assistant:")[-1].strip()
        
        confidence = 0.85
        
        logger.debug(f"Analysis result: {response}")
        return response, confidence
    
    def _to_pil(
        self,
        image: Union[np.ndarray, Image.Image, str, Path]
    ) -> Image.Image:
        """Convert various image formats to PIL Image."""
        if isinstance(image, Image.Image):
            return image
        
        if isinstance(image, (str, Path)):
            return Image.open(image).convert("RGB")
        
        if isinstance(image, np.ndarray):
            if len(image.shape) == 3 and image.shape[2] == 3:
                import cv2
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            return Image.fromarray(image)
        
        raise ValueError(f"Unsupported image type: {type(image)}")
    
    def is_ready(self) -> bool:
        """Check if the engine is ready for inference."""
        if self.use_mock:
            return True
        return self.model is not None and self.processor is not None
