"""
Configuration file for Sign Language Recognition System
"""
import os

# Project Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'models')
DATA_DIR = os.path.join(BASE_DIR, 'data')
STATIC_DIR = os.path.join(BASE_DIR, 'static')
TEMPLATES_DIR = os.path.join(BASE_DIR, 'templates')

# Model Configuration
MODEL_PATH = os.path.join(MODEL_DIR, 'sign_language_model.h5')
LABELS_PATH = os.path.join(MODEL_DIR, 'labels.txt')

# Sign Language Classes (ASL Alphabet + Common Words)
SIGN_CLASSES = [
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
    'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
    'HELLO', 'THANK_YOU', 'YES', 'NO', 'PLEASE', 'SORRY'
]

# MediaPipe Configuration
MEDIAPIPE_CONFIDENCE = 0.5
MEDIAPIPE_TRACKING_CONFIDENCE = 0.5
MAX_NUM_HANDS = 1

# Model Hyperparameters
IMG_SIZE = 64
SEQUENCE_LENGTH = 30  # For LSTM (dynamic gestures)
LANDMARK_FEATURES = 63  # 21 landmarks × 3 coordinates (x, y, z)

# Video Configuration
CAMERA_INDEX = 0  # Try 0, 1, or 2 if camera doesn't work
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
FPS = 30

# Text-to-Speech Configuration
TTS_ENGINE = 'pyttsx3'  # Options: 'pyttsx3' (offline), 'gtts' (online)
TTS_RATE = 150
TTS_VOLUME = 1.0

# Prediction Configuration
PREDICTION_THRESHOLD = 0.7
BUFFER_SIZE = 5  # Frames to average predictions
SENTENCE_DELAY = 2.0  # Seconds between adding to sentence

# Dataset Configuration
TRAIN_SPLIT = 0.8
VAL_SPLIT = 0.1
TEST_SPLIT = 0.1
BATCH_SIZE = 32
EPOCHS = 50

# Flask Configuration
DEBUG = True
HOST = '0.0.0.0'
PORT = 5000
SECRET_KEY = 'your-secret-key-change-in-production'
