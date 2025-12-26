"""
Hand Detection Module using MediaPipe
Detects hand landmarks from video frames
"""
import cv2
import mediapipe as mp
import numpy as np
from typing import Optional, List, Tuple


class HandDetector:
    """
    Hand detection and landmark extraction using MediaPipe Hands
    """
    
    def __init__(self, 
                 max_num_hands: int = 1,
                 min_detection_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5):
        """
        Initialize MediaPipe Hands
        
        Args:
            max_num_hands: Maximum number of hands to detect
            min_detection_confidence: Minimum confidence for hand detection
            min_tracking_confidence: Minimum confidence for hand tracking
        """
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        
    def detect_hands(self, frame: np.ndarray) -> Tuple[Optional[np.ndarray], bool]:
        """
        Detect hands in a frame
        
        Args:
            frame: Input BGR image from OpenCV
            
        Returns:
            Tuple of (results, hands_detected)
        """
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process the frame
        results = self.hands.process(rgb_frame)
        
        hands_detected = results.multi_hand_landmarks is not None
        
        return results, hands_detected
    
    def extract_landmarks(self, results) -> Optional[np.ndarray]:
        """
        Extract hand landmarks as numpy array
        
        Args:
            results: MediaPipe results object
            
        Returns:
            Numpy array of shape (21, 3) containing x, y, z coordinates
            or None if no hands detected
        """
        if not results.multi_hand_landmarks:
            return None
        
        # Get first hand landmarks
        hand_landmarks = results.multi_hand_landmarks[0]
        
        # Extract coordinates
        landmarks = []
        for landmark in hand_landmarks.landmark:
            landmarks.append([landmark.x, landmark.y, landmark.z])
        
        return np.array(landmarks)
    
    def extract_flattened_landmarks(self, results) -> Optional[np.ndarray]:
        """
        Extract hand landmarks as flattened 1D array
        
        Args:
            results: MediaPipe results object
            
        Returns:
            Flattened numpy array of shape (63,) or None if no hands detected
        """
        landmarks = self.extract_landmarks(results)
        
        if landmarks is None:
            return None
        
        return landmarks.flatten()
    
    def normalize_landmarks(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Normalize landmarks to be translation and scale invariant
        
        Args:
            landmarks: Array of shape (21, 3) or (63,)
            
        Returns:
            Normalized landmarks
        """
        # Reshape if flattened
        if landmarks.shape == (63,):
            landmarks = landmarks.reshape(21, 3)
        
        # Calculate wrist position (landmark 0)
        wrist = landmarks[0]
        
        # Translate to origin (wrist at 0, 0)
        normalized = landmarks - wrist
        
        # Calculate scale (max distance from wrist)
        distances = np.linalg.norm(normalized, axis=1)
        max_distance = np.max(distances)
        
        # Avoid division by zero
        if max_distance > 0:
            normalized = normalized / max_distance
        
        return normalized.flatten()
    
    def draw_landmarks(self, frame: np.ndarray, results) -> np.ndarray:
        """
        Draw hand landmarks on the frame
        
        Args:
            frame: Input frame
            results: MediaPipe results object
            
        Returns:
            Frame with drawn landmarks
        """
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                self.mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_drawing_styles.get_default_hand_landmarks_style(),
                    self.mp_drawing_styles.get_default_hand_connections_style()
                )
        
        return frame
    
    def get_hand_region(self, frame: np.ndarray, results) -> Optional[np.ndarray]:
        """
        Extract bounding box region of detected hand
        
        Args:
            frame: Input frame
            results: MediaPipe results object
            
        Returns:
            Cropped hand region or None
        """
        if not results.multi_hand_landmarks:
            return None
        
        h, w, _ = frame.shape
        hand_landmarks = results.multi_hand_landmarks[0]
        
        # Get bounding box
        x_coords = [landmark.x for landmark in hand_landmarks.landmark]
        y_coords = [landmark.y for landmark in hand_landmarks.landmark]
        
        x_min = int(min(x_coords) * w)
        x_max = int(max(x_coords) * w)
        y_min = int(min(y_coords) * h)
        y_max = int(max(y_coords) * h)
        
        # Add padding
        padding = 20
        x_min = max(0, x_min - padding)
        x_max = min(w, x_max + padding)
        y_min = max(0, y_min - padding)
        y_max = min(h, y_max + padding)
        
        # Crop region
        hand_region = frame[y_min:y_max, x_min:x_max]
        
        return hand_region
    
    def close(self):
        """Release resources"""
        self.hands.close()


# Example usage
if __name__ == "__main__":
    # Initialize detector
    detector = HandDetector()
    
    # Open webcam
    cap = cv2.VideoCapture(0)
    
    print("Hand Detection Test - Press 'q' to quit")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Detect hands
        results, hands_detected = detector.detect_hands(frame)
        
        if hands_detected:
            # Draw landmarks
            frame = detector.draw_landmarks(frame, results)
            
            # Extract and print landmarks
            landmarks = detector.extract_flattened_landmarks(results)
            normalized = detector.normalize_landmarks(landmarks)
            
            cv2.putText(frame, "Hand Detected!", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "No Hand Detected", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        # Display
        cv2.imshow('Hand Detection', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    detector.close()
