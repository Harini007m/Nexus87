"""
Flask Backend Application
Main application for real-time sign language recognition
"""
import os
import sys
import cv2
import numpy as np
from flask import Flask, render_template, Response, jsonify, request
from flask_cors import CORS
import base64
import json

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import *
from modules import (
    HandDetector, VideoCapture, GestureRecognizer,
    TextToSpeech, preprocess_frame, draw_text
)

# Initialize Flask app
app = Flask(__name__, 
            static_folder='static',
            template_folder='templates')
CORS(app)
app.config['SECRET_KEY'] = SECRET_KEY

# Global variables
video_capture = None
hand_detector = None
gesture_recognizer = None
tts_engine = None
is_running = False


def initialize_modules():
    """Initialize all system modules"""
    global video_capture, hand_detector, gesture_recognizer, tts_engine
    
    print("Initializing modules...")
    
    # Video capture
    video_capture = VideoCapture(
        camera_index=CAMERA_INDEX,
        width=FRAME_WIDTH,
        height=FRAME_HEIGHT,
        fps=FPS
    )
    
    # Hand detector
    hand_detector = HandDetector(
        max_num_hands=MAX_NUM_HANDS,
        min_detection_confidence=MEDIAPIPE_CONFIDENCE,
        min_tracking_confidence=MEDIAPIPE_TRACKING_CONFIDENCE
    )
    
    # Gesture recognizer (check if model exists)
    if os.path.exists(MODEL_PATH) and os.path.exists(LABELS_PATH):
        gesture_recognizer = GestureRecognizer(
            model_path=MODEL_PATH,
            labels_path=LABELS_PATH,
            confidence_threshold=PREDICTION_THRESHOLD,
            buffer_size=BUFFER_SIZE
        )
        print("Gesture recognizer loaded successfully!")
    else:
        print(f"Warning: Model not found at {MODEL_PATH}")
        print("Please train the model first using train_model.py")
        gesture_recognizer = None
    
    # Text-to-speech
    tts_engine = TextToSpeech(rate=TTS_RATE, volume=TTS_VOLUME)
    
    print("All modules initialized successfully!")


def generate_frames():
    """Generate video frames for streaming"""
    global is_running
    
    if not video_capture.start():
        print("Error: Could not open camera")
        return
    
    is_running = True
    
    while is_running:
        # Read frame
        ret, frame = video_capture.read_frame()
        if not ret:
            break
        
        # Detect hands
        results, hands_detected = hand_detector.detect_hands(frame)
        
        # Draw landmarks
        if hands_detected:
            frame = hand_detector.draw_landmarks(frame, results)
            
            # Gesture recognition
            if gesture_recognizer is not None:
                # Get hand region
                hand_region = hand_detector.get_hand_region(frame, results)
                
                if hand_region is not None and hand_region.size > 0:
                    # Preprocess for model
                    processed = preprocess_frame(hand_region, (IMG_SIZE, IMG_SIZE))
                    
                    # Predict
                    predicted_sign, confidence = gesture_recognizer.predict(processed)
                    
                    if predicted_sign:
                        # Display prediction
                        text = f"{predicted_sign} ({confidence:.2f})"
                        frame = draw_text(frame, text, (10, 50), 
                                        font_scale=1.2, color=(0, 255, 0), thickness=2)
                        
                        # Update sentence
                        if gesture_recognizer.update_sentence(predicted_sign, SENTENCE_DELAY):
                            # Speak the sign
                            tts_engine.speak(predicted_sign)
            
            # Status
            status_text = "Hand Detected"
            color = (0, 255, 0)
        else:
            status_text = "No Hand Detected"
            color = (0, 0, 255)
        
        # Draw status
        frame = draw_text(frame, status_text, (10, 30), color=color)
        
        # Display sentence
        if gesture_recognizer:
            sentence = gesture_recognizer.get_sentence()
            if sentence:
                frame = draw_text(frame, f"Sentence: {sentence}", 
                                (10, frame.shape[0] - 20), 
                                font_scale=0.8, color=(255, 255, 0))
        
        # Encode frame
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        
        # Yield frame
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    
    video_capture.release()


@app.route('/')
def index():
    """Render main page"""
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    """Video streaming route"""
    return Response(generate_frames(),
                   mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/start', methods=['POST'])
def start_recognition():
    """Start recognition"""
    global is_running
    is_running = True
    return jsonify({'status': 'started'})


@app.route('/stop', methods=['POST'])
def stop_recognition():
    """Stop recognition"""
    global is_running
    is_running = False
    return jsonify({'status': 'stopped'})


@app.route('/clear_sentence', methods=['POST'])
def clear_sentence():
    """Clear current sentence"""
    if gesture_recognizer:
        gesture_recognizer.clear_sentence()
    return jsonify({'status': 'cleared'})


@app.route('/get_sentence', methods=['GET'])
def get_sentence():
    """Get current sentence"""
    if gesture_recognizer:
        sentence = gesture_recognizer.get_sentence()
        return jsonify({'sentence': sentence})
    return jsonify({'sentence': ''})


@app.route('/speak', methods=['POST'])
def speak_text():
    """Speak custom text"""
    data = request.json
    text = data.get('text', '')
    
    if text and tts_engine:
        tts_engine.speak(text, blocking=False)
        return jsonify({'status': 'speaking', 'text': text})
    
    return jsonify({'status': 'error', 'message': 'No text provided'})


@app.route('/settings', methods=['GET', 'POST'])
def settings():
    """Get or update settings"""
    if request.method == 'POST':
        data = request.json
        
        # Update TTS settings
        if 'tts_rate' in data and tts_engine:
            tts_engine.set_rate(int(data['tts_rate']))
        
        if 'tts_volume' in data and tts_engine:
            tts_engine.set_volume(float(data['tts_volume']))
        
        return jsonify({'status': 'updated'})
    
    # GET settings
    settings_data = {
        'tts_rate': TTS_RATE,
        'tts_volume': TTS_VOLUME,
        'confidence_threshold': PREDICTION_THRESHOLD,
        'model_loaded': gesture_recognizer is not None
    }
    
    return jsonify(settings_data)


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'camera': video_capture is not None,
        'hand_detector': hand_detector is not None,
        'gesture_recognizer': gesture_recognizer is not None,
        'tts': tts_engine is not None,
        'model_path': MODEL_PATH,
        'model_exists': os.path.exists(MODEL_PATH) if MODEL_PATH else False
    })


@app.errorhandler(404)
def not_found(error):
    """404 error handler"""
    return jsonify({'error': 'Not found'}), 404


@app.errorhandler(500)
def internal_error(error):
    """500 error handler"""
    return jsonify({'error': 'Internal server error'}), 500


def cleanup():
    """Cleanup resources"""
    global video_capture, hand_detector, tts_engine, is_running
    
    print("\nCleaning up...")
    is_running = False
    
    if video_capture:
        video_capture.release()
    
    if hand_detector:
        hand_detector.close()
    
    if tts_engine:
        tts_engine.shutdown()
    
    print("Cleanup complete!")


if __name__ == '__main__':
    try:
        # Create necessary directories
        os.makedirs(MODEL_DIR, exist_ok=True)
        os.makedirs(DATA_DIR, exist_ok=True)
        os.makedirs(STATIC_DIR, exist_ok=True)
        os.makedirs(TEMPLATES_DIR, exist_ok=True)
        
        # Initialize modules
        initialize_modules()
        
        # Run Flask app
        print("\n" + "=" * 50)
        print("Sign Language Recognition System")
        print("=" * 50)
        print(f"Server starting on http://{HOST}:{PORT}")
        print("Press Ctrl+C to stop")
        print("=" * 50 + "\n")
        
        app.run(host=HOST, port=PORT, debug=DEBUG, threaded=True)
        
    except KeyboardInterrupt:
        print("\n\nShutting down...")
    finally:
        cleanup()
