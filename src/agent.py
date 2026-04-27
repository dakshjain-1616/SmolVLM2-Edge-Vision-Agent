"""Agent module for SmolVLM2 Edge Vision Agent."""

import logging
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Union

import cv2
import numpy as np

from .db import Database, Observation
from .vision import VisionEngine

logger = logging.getLogger(__name__)


class MotionDetector:
    """Detects motion between frames using frame differencing."""
    
    def __init__(self, threshold: float = 0.15, min_area: int = 500) -> None:
        """Initialize motion detector."""
        self.threshold = threshold
        self.min_area = min_area
        self.prev_gray: Optional[np.ndarray] = None
    
    def detect(self, frame: np.ndarray) -> tuple[bool, float]:
        """Detect motion in the current frame."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)
        
        if self.prev_gray is None:
            self.prev_gray = gray
            return False, 0.0
        
        frame_diff = cv2.absdiff(self.prev_gray, gray)
        _, thresh = cv2.threshold(frame_diff, 25, 255, cv2.THRESH_BINARY)
        thresh = cv2.dilate(thresh, None, iterations=2)
        
        contours, _ = cv2.findContours(
            thresh.copy(),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        total_area = sum(cv2.contourArea(c) for c in contours)
        motion_score = total_area / (frame.shape[0] * frame.shape[1])
        
        motion_detected = False
        for contour in contours:
            if cv2.contourArea(contour) >= self.min_area:
                motion_detected = True
                break
        
        if motion_score > self.threshold:
            motion_detected = True
        
        self.prev_gray = gray
        
        return motion_detected, motion_score
    
    def reset(self) -> None:
        """Reset the motion detector state."""
        self.prev_gray = None


class VisionAgent:
    """Main vision agent for processing video streams or image folders."""
    
    def __init__(
        self,
        db: Database,
        vision_engine: VisionEngine,
        motion_threshold: float = 0.15,
        min_confidence: float = 0.5,
        processing_interval: float = 1.0,
        output_dir: Union[str, Path] = "./data/observations",
        thumbnail_dir: Union[str, Path] = "./data/thumbnails"
    ) -> None:
        """Initialize the vision agent."""
        self.db = db
        self.vision_engine = vision_engine
        self.motion_detector = MotionDetector(threshold=motion_threshold)
        self.min_confidence = min_confidence
        self.processing_interval = processing_interval
        self.output_dir = Path(output_dir)
        self.thumbnail_dir = Path(thumbnail_dir)
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.thumbnail_dir.mkdir(parents=True, exist_ok=True)
        
        self.last_process_time = 0.0
        self.running = False
        self.stats = {
            "frames_processed": 0,
            "observations_made": 0,
            "motion_events": 0,
            "start_time": None
        }
    
    def process_frame(self, frame: np.ndarray) -> Optional[Observation]:
        """Process a single frame."""
        self.stats["frames_processed"] += 1
        
        motion_detected, motion_score = self.motion_detector.detect(frame)
        
        if not motion_detected:
            return None
        
        self.stats["motion_events"] += 1
        
        current_time = time.time()
        if current_time - self.last_process_time < self.processing_interval:
            return None
        
        try:
            description, confidence = self.vision_engine.analyze(frame)
            
            if confidence < self.min_confidence:
                logger.debug(f"Confidence {confidence:.2f} below threshold")
                return None
            
            timestamp = datetime.now()
            thumbnail_path = self._save_thumbnail(frame, timestamp)
            
            observation = Observation(
                timestamp=timestamp,
                thumbnail_path=str(thumbnail_path),
                description=description,
                confidence=confidence
            )
            
            observation_id = self.db.add_observation(observation)
            observation.id = observation_id
            
            self.stats["observations_made"] += 1
            self.last_process_time = current_time
            
            logger.info(
                f"Observation {observation_id}: {description} "
                f"(confidence: {confidence:.2f})"
            )
            
            return observation
            
        except Exception as e:
            logger.error(f"Error processing frame: {e}")
            return None
    
    def _save_thumbnail(
        self,
        frame: np.ndarray,
        timestamp: datetime
    ) -> Path:
        """Save a thumbnail of the frame."""
        filename = timestamp.strftime("%Y%m%d_%H%M%S_%f") + ".jpg"
        thumbnail_path = self.thumbnail_dir / filename
        
        height, width = frame.shape[:2]
        max_size = 320
        if width > height:
            new_width = max_size
            new_height = int(height * max_size / width)
        else:
            new_height = max_size
            new_width = int(width * max_size / height)
        
        thumbnail = cv2.resize(frame, (new_width, new_height))
        cv2.imwrite(str(thumbnail_path), thumbnail)
        
        return thumbnail_path
    
    def process_video_stream(
        self,
        source: Union[int, str],
        duration: Optional[float] = None
    ) -> None:
        """Process a video stream (camera or video file)."""
        cap = cv2.VideoCapture(source)
        
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video source: {source}")
        
        self.running = True
        self.stats["start_time"] = datetime.now()
        start_time = time.time()
        
        logger.info(f"Started processing video stream from {source}")
        
        try:
            while self.running:
                ret, frame = cap.read()
                
                if not ret:
                    logger.info("End of video stream")
                    break
                
                self.process_frame(frame)
                
                if duration and (time.time() - start_time) >= duration:
                    logger.info(f"Reached duration limit: {duration}s")
                    break
                
                time.sleep(0.01)
                
        finally:
            cap.release()
            self.running = False
            logger.info("Video stream processing stopped")
    
    def process_image_folder(
        self,
        folder_path: Union[str, Path],
        pattern: str = "*.jpg",
        delay: float = 1.0
    ) -> List[Observation]:
        """Process images from a folder."""
        folder = Path(folder_path)
        
        if not folder.exists():
            raise FileNotFoundError(f"Folder not found: {folder}")
        
        image_paths = []
        for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp"]:
            image_paths.extend(folder.glob(ext))
            image_paths.extend(folder.glob(ext.upper()))
        
        if not image_paths:
            logger.warning(f"No images found in {folder}")
            return []
        
        image_paths.sort()
        logger.info(f"Found {len(image_paths)} images to process")
        
        observations = []
        self.running = True
        self.stats["start_time"] = datetime.now()
        
        for image_path in image_paths:
            if not self.running:
                break
            
            try:
                frame = cv2.imread(str(image_path))
                
                if frame is None:
                    logger.warning(f"Could not load image: {image_path}")
                    continue
                
                observation = self.process_frame(frame)
                
                if observation:
                    observations.append(observation)
                
                if delay > 0:
                    time.sleep(delay)
                    
            except Exception as e:
                logger.error(f"Error processing {image_path}: {e}")
        
        self.running = False
        logger.info(f"Processed {len(image_paths)} images, made {len(observations)} observations")
        
        return observations
    
    def stop(self) -> None:
        """Stop the agent processing loop."""
        self.running = False
        logger.info("Agent stop requested")
    
    def get_stats(self) -> dict:
        """Get processing statistics."""
        stats = self.stats.copy()
        
        if stats["start_time"]:
            elapsed = (datetime.now() - stats["start_time"]).total_seconds()
            stats["elapsed_seconds"] = elapsed
            
            if elapsed > 0:
                stats["fps"] = stats["frames_processed"] / elapsed
        
        return stats
