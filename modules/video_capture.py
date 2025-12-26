"""
Video Capture Module
Handles webcam input and frame processing
"""
import cv2
import numpy as np
from typing import Optional, Tuple


class VideoCapture:
    """
    Video capture and preprocessing for sign language recognition
    """
    
    def __init__(self, 
                 camera_index: int = 0,
                 width: int = 640,
                 height: int = 480,
                 fps: int = 30):
        """
        Initialize video capture
        
        Args:
            camera_index: Camera device index
            width: Frame width
            height: Frame height
            fps: Frames per second
        """
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.fps = fps
        self.cap = None
        
    def start(self) -> bool:
        """
        Start video capture
        
        Returns:
            True if successful, False otherwise
        """
        self.cap = cv2.VideoCapture(self.camera_index)
        
        if not self.cap.isOpened():
            return False
        
        # Set properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)
        
        return True
    
    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read a frame from camera
        
        Returns:
            Tuple of (success, frame)
        """
        if self.cap is None:
            return False, None
        
        ret, frame = self.cap.read()
        
        if ret:
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
        
        return ret, frame
    
    def release(self):
        """Release video capture resources"""
        if self.cap is not None:
            self.cap.release()
    
    def is_opened(self) -> bool:
        """Check if camera is opened"""
        return self.cap is not None and self.cap.isOpened()


def preprocess_frame(frame: np.ndarray, target_size: Tuple[int, int] = (64, 64)) -> np.ndarray:
    """
    Preprocess frame for model input
    
    Args:
        frame: Input frame
        target_size: Target size for resizing
        
    Returns:
        Preprocessed frame
    """
    # Resize
    resized = cv2.resize(frame, target_size)
    
    # Normalize to [0, 1]
    normalized = resized.astype(np.float32) / 255.0
    
    return normalized


def draw_text(frame: np.ndarray, 
              text: str, 
              position: Tuple[int, int],
              font_scale: float = 1.0,
              color: Tuple[int, int, int] = (255, 255, 255),
              thickness: int = 2) -> np.ndarray:
    """
    Draw text on frame with background
    
    Args:
        frame: Input frame
        text: Text to draw
        position: (x, y) position
        font_scale: Font scale
        color: Text color (B, G, R)
        thickness: Text thickness
        
    Returns:
        Frame with text
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    # Get text size
    (text_width, text_height), baseline = cv2.getTextSize(
        text, font, font_scale, thickness
    )
    
    x, y = position
    
    # Draw background rectangle
    cv2.rectangle(
        frame,
        (x - 5, y - text_height - 5),
        (x + text_width + 5, y + baseline + 5),
        (0, 0, 0),
        -1
    )
    
    # Draw text
    cv2.putText(
        frame,
        text,
        (x, y),
        font,
        font_scale,
        color,
        thickness
    )
    
    return frame
