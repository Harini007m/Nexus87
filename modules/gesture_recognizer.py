"""
Gesture Recognition Module
Real-time sign language gesture recognition using trained model
"""
import numpy as np
import tensorflow as tf
from tensorflow import keras
from collections import deque
from typing import Optional, Tuple, List
import time


class GestureRecognizer:
    """
    Real-time gesture recognition using CNN model
    """
    
    def __init__(self, 
                 model_path: str,
                 labels_path: str,
                 confidence_threshold: float = 0.7,
                 buffer_size: int = 5):
        """
        Initialize gesture recognizer
        
        Args:
            model_path: Path to trained model (.h5 file)
            labels_path: Path to class labels file
            confidence_threshold: Minimum confidence for prediction
            buffer_size: Number of predictions to average
        """
        self.model_path = model_path
        self.labels_path = labels_path
        self.confidence_threshold = confidence_threshold
        self.buffer_size = buffer_size
        
        # Load model and labels
        self.model = self._load_model()
        self.classes = self._load_labels()
        
        # Prediction buffer for smoothing
        self.prediction_buffer = deque(maxlen=buffer_size)
        
        # Tracking
        self.last_prediction = None
        self.last_prediction_time = 0
        self.sentence = []
        
    def _load_model(self) -> keras.Model:
        """Load trained model"""
        try:
            model = keras.models.load_model(self.model_path)
            print(f"Model loaded from {self.model_path}")
            return model
        except Exception as e:
            print(f"Error loading model: {e}")
            raise
    
    def _load_labels(self) -> List[str]:
        """Load class labels"""
        try:
            with open(self.labels_path, 'r') as f:
                labels = [line.strip() for line in f.readlines()]
            print(f"Loaded {len(labels)} classes: {labels}")
            return labels
        except Exception as e:
            print(f"Error loading labels: {e}")
            raise
    
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for model input
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            Preprocessed image ready for model
        """
        # Already normalized in video_capture module
        # Just add batch dimension
        return np.expand_dims(image, axis=0)
    
    def predict(self, image: np.ndarray) -> Tuple[Optional[str], float]:
        """
        Predict sign language gesture
        
        Args:
            image: Preprocessed image
            
        Returns:
            Tuple of (predicted_class, confidence)
        """
        # Preprocess
        input_image = self.preprocess_image(image)
        
        # Predict
        predictions = self.model.predict(input_image, verbose=0)[0]
        
        # Get top prediction
        predicted_idx = np.argmax(predictions)
        confidence = predictions[predicted_idx]
        
        # Add to buffer
        self.prediction_buffer.append((predicted_idx, confidence))
        
        # Average predictions in buffer
        avg_prediction = self._get_averaged_prediction()
        
        if avg_prediction is not None:
            predicted_class = self.classes[avg_prediction[0]]
            avg_confidence = avg_prediction[1]
            
            # Only return if confidence is above threshold
            if avg_confidence >= self.confidence_threshold:
                return predicted_class, avg_confidence
        
        return None, 0.0
    
    def _get_averaged_prediction(self) -> Optional[Tuple[int, float]]:
        """
        Get averaged prediction from buffer
        
        Returns:
            Tuple of (class_idx, confidence) or None
        """
        if len(self.prediction_buffer) == 0:
            return None
        
        # Count occurrences of each class
        class_counts = {}
        for class_idx, confidence in self.prediction_buffer:
            if class_idx not in class_counts:
                class_counts[class_idx] = []
            class_counts[class_idx].append(confidence)
        
        # Find most common class
        most_common_class = max(class_counts.items(), 
                               key=lambda x: len(x[1]))[0]
        
        # Average confidence for that class
        avg_confidence = np.mean(class_counts[most_common_class])
        
        return most_common_class, avg_confidence
    
    def predict_with_landmarks(self, landmarks: np.ndarray) -> Tuple[Optional[str], float]:
        """
        Predict using hand landmarks directly (alternative to image-based)
        
        Args:
            landmarks: Normalized hand landmarks (63,)
            
        Returns:
            Tuple of (predicted_class, confidence)
        """
        # This method would be used if you train a model on landmarks instead of images
        # For now, we'll use image-based prediction
        raise NotImplementedError("Landmark-based prediction not implemented yet")
    
    def update_sentence(self, predicted_class: str, delay: float = 2.0) -> bool:
        """
        Update sentence with new prediction
        
        Args:
            predicted_class: Predicted sign
            delay: Minimum delay between adding same sign
            
        Returns:
            True if sentence was updated
        """
        current_time = time.time()
        
        # Avoid adding same sign repeatedly
        if (predicted_class != self.last_prediction or 
            current_time - self.last_prediction_time > delay):
            
            self.sentence.append(predicted_class)
            self.last_prediction = predicted_class
            self.last_prediction_time = current_time
            return True
        
        return False
    
    def get_sentence(self) -> str:
        """
        Get current sentence as string
        
        Returns:
            Sentence string
        """
        return ' '.join(self.sentence)
    
    def clear_sentence(self):
        """Clear current sentence"""
        self.sentence = []
        self.last_prediction = None
    
    def reset_buffer(self):
        """Reset prediction buffer"""
        self.prediction_buffer.clear()


class LandmarkGestureRecognizer:
    """
    Gesture recognition using hand landmarks (lightweight alternative)
    """
    
    def __init__(self, model_path: str, labels_path: str):
        """
        Initialize landmark-based recognizer
        
        Args:
            model_path: Path to landmark-based model
            labels_path: Path to class labels
        """
        self.model = keras.models.load_model(model_path)
        
        with open(labels_path, 'r') as f:
            self.classes = [line.strip() for line in f.readlines()]
    
    def predict(self, landmarks: np.ndarray) -> Tuple[str, float]:
        """
        Predict gesture from landmarks
        
        Args:
            landmarks: Normalized landmarks (63,)
            
        Returns:
            Tuple of (predicted_class, confidence)
        """
        # Add batch dimension
        input_landmarks = np.expand_dims(landmarks, axis=0)
        
        # Predict
        predictions = self.model.predict(input_landmarks, verbose=0)[0]
        
        # Get top prediction
        predicted_idx = np.argmax(predictions)
        confidence = predictions[predicted_idx]
        predicted_class = self.classes[predicted_idx]
        
        return predicted_class, confidence


# Utility functions for gesture recognition

def get_top_k_predictions(predictions: np.ndarray, 
                          classes: List[str], 
                          k: int = 3) -> List[Tuple[str, float]]:
    """
    Get top-k predictions
    
    Args:
        predictions: Model predictions
        classes: Class names
        k: Number of top predictions
        
    Returns:
        List of (class, confidence) tuples
    """
    top_k_idx = np.argsort(predictions)[-k:][::-1]
    top_k = [(classes[idx], predictions[idx]) for idx in top_k_idx]
    return top_k


def smooth_predictions(prediction_history: deque, 
                       window_size: int = 5) -> Optional[str]:
    """
    Smooth predictions using majority voting
    
    Args:
        prediction_history: Deque of recent predictions
        window_size: Window size for smoothing
        
    Returns:
        Most common prediction in window
    """
    if len(prediction_history) < window_size:
        return None
    
    recent = list(prediction_history)[-window_size:]
    
    # Count occurrences
    counts = {}
    for pred in recent:
        counts[pred] = counts.get(pred, 0) + 1
    
    # Return most common
    return max(counts.items(), key=lambda x: x[1])[0]
