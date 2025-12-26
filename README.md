# Real-Time Sign Language to Text & Speech System

A complete AI-powered system for recognizing sign language gestures in real-time and converting them to text and speech.

## 🎯 Features

- **Real-time Hand Detection**: Uses MediaPipe for accurate hand landmark detection
- **AI-Powered Recognition**: CNN-based deep learning model for gesture classification
- **Text Output**: Converts recognized signs into readable text
- **Speech Synthesis**: Text-to-speech conversion for audio output
- **Web Interface**: Modern, responsive Flask-based web application
- **Multiple Sign Support**: Alphabets (A-Z), numbers, and common words

## 📋 System Requirements

- Python 3.8 or higher
- Webcam
- Windows/Linux/Mac OS

## 🛠️ Tech Stack

### Backend
- **Python 3.8+**
- **Flask** - Web framework
- **OpenCV** - Video capture and processing
- **MediaPipe** - Hand landmark detection
- **TensorFlow** - Deep learning model
- **pyttsx3** - Text-to-speech (offline)

### Frontend
- **HTML5/CSS3/JavaScript**
- **Responsive Design**

### AI/ML
- **CNN** (Convolutional Neural Network) for static signs
- **MediaPipe Hands** for hand tracking
- **TensorFlow/Keras** for model training

## 📂 Project Structure

```
Nexus87/
├── app.py                      # Main Flask application
├── config.py                   # Configuration file
├── requirements.txt            # Python dependencies
├── train_model.py             # Model training script
├── collect_dataset.py         # Dataset collection tool
├── modules/
│   ├── __init__.py
│   ├── hand_detector.py       # Hand detection module
│   ├── video_capture.py       # Video capture module
│   ├── gesture_recognizer.py  # Gesture recognition module
│   ├── dataset.py             # Dataset handling
│   └── tts.py                 # Text-to-speech module
├── models/
│   ├── sign_language_model.h5 # Trained model (after training)
│   └── labels.txt             # Class labels
├── data/
│   └── train/                 # Training dataset
│       ├── A/
│       ├── B/
│       └── ...
├── static/
│   ├── css/
│   │   └── style.css
│   └── js/
│       └── app.js
└── templates/
    └── index.html
```

## 🚀 Installation

### 1. Clone the Repository

```bash
cd d:\nexus87\Nexus87
```

### 2. Create Virtual Environment

```bash
python -m venv venv
```

### 3. Activate Virtual Environment

**Windows:**
```bash
venv\Scripts\activate
```

**Linux/Mac:**
```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

## 📊 Dataset Preparation

### Option 1: Collect Your Own Dataset

Use the built-in dataset collection tool:

```bash
python collect_dataset.py
```

Follow the on-screen instructions to collect images for different sign classes.

### Option 2: Use Existing Dataset

Download an ASL dataset (e.g., from Kaggle) and organize it as:

```
data/train/
├── A/
│   ├── img1.jpg
│   ├── img2.jpg
│   └── ...
├── B/
│   └── ...
└── ...
```

## 🧠 Model Training

After preparing your dataset:

```bash
python train_model.py
```

This will:
1. Load and preprocess the dataset
2. Split data into train/validation/test sets
3. Train the CNN model
4. Save the trained model to `models/sign_language_model.h5`
5. Generate performance plots

**Training Parameters** (in `config.py`):
- `IMG_SIZE = 64` - Input image size
- `BATCH_SIZE = 32` - Batch size
- `EPOCHS = 50` - Training epochs

## 🎮 Running the Application

### Start the Flask Server

```bash
python app.py
```

The application will be available at: `http://localhost:5000`

### Using the Web Interface

1. **Open Browser**: Navigate to `http://localhost:5000`
2. **Start Recognition**: Click the "Start" button
3. **Show Signs**: Display hand signs in front of the camera
4. **View Results**: 
   - Real-time predictions appear on screen
   - Recognized signs form sentences
   - Audio output speaks the recognized signs

### Controls

- **Start**: Begin recognition
- **Stop**: Pause recognition
- **Clear Sentence**: Clear current sentence
- **Speak Sentence**: Read out the full sentence

## 📝 System Modules

### 1. Video Capture Module
- Captures live video from webcam
- Preprocesses frames for processing
- Handles frame display and overlays

### 2. Hand Detection Module
- Uses MediaPipe Hands
- Detects 21 hand landmarks
- Works without gloves or markers
- Extracts hand region from frame

### 3. Feature Extraction Module
- Converts landmarks to numerical vectors
- Normalizes coordinates
- Removes background dependency

### 4. Gesture Recognition Module
- Trained CNN model
- Predicts sign classes
- Smooths predictions using buffer
- Manages sentence formation

### 5. Text-to-Speech Module
- Converts recognized text to speech
- Configurable rate and volume
- Offline operation (pyttsx3)

## ⚙️ Configuration

Edit `config.py` to customize:

```python
# Model Settings
IMG_SIZE = 64
PREDICTION_THRESHOLD = 0.7
BUFFER_SIZE = 5

# Camera Settings
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# TTS Settings
TTS_RATE = 150
TTS_VOLUME = 1.0

# Signs to Recognize
SIGN_CLASSES = ['A', 'B', 'C', ..., 'HELLO', 'THANK_YOU']
```

## 🧪 Testing Individual Modules

### Test Hand Detection
```bash
python modules/hand_detector.py
```

### Test Text-to-Speech
```bash
python modules/tts.py
```

## 📈 Model Performance

After training, check:
- **Training History**: `models/plots/training_history.png`
- **Confusion Matrix**: `models/plots/confusion_matrix.png`
- **Test Accuracy**: Printed in console

## 🔧 Troubleshooting

### Camera Not Working
- Check if camera is connected
- Try different `CAMERA_INDEX` in `config.py`
- Close other applications using the camera

### Model Not Found
- Run `python train_model.py` first
- Check if `models/sign_language_model.h5` exists

### Low Accuracy
- Collect more training data
- Increase training epochs
- Improve lighting conditions
- Ensure consistent hand positioning

### TTS Not Working (Windows)
```bash
pip install pywin32
```

## 📚 API Endpoints

- `GET /` - Main page
- `GET /video_feed` - Video stream
- `POST /start` - Start recognition
- `POST /stop` - Stop recognition
- `POST /clear_sentence` - Clear sentence
- `POST /speak` - Speak custom text
- `GET /get_sentence` - Get current sentence
- `GET /health` - Health check

## 🎓 For Final Year Project

### Important Points for Viva:

1. **Problem Statement**: Communication barrier between hearing-impaired and general public
2. **Solution**: Real-time sign language recognition using AI
3. **Technologies**: OpenCV, MediaPipe, TensorFlow, Flask
4. **Advantages**: 
   - Real-time processing
   - No special equipment needed
   - Offline capable (except model training)
   - Extensible to more signs

### Key Features to Demonstrate:
1. Live hand detection
2. Real-time gesture recognition
3. Sentence formation
4. Text-to-speech output
5. Model training process
6. Web interface

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- Dynamic gesture recognition (LSTM)
- More sign classes
- Mobile application
- Multilingual support
- Better UI/UX

## 📄 License

This project is created for educational purposes.

## 👥 Authors

Nexus87 Team - Final Year Project 2025

## 🙏 Acknowledgments

- MediaPipe by Google
- TensorFlow/Keras
- ASL Dataset contributors
- Flask framework

## 📞 Support

For issues or questions:
1. Check the troubleshooting section
2. Review module documentation
3. Check console logs for errors

---

**Note**: This system is designed for educational purposes and may require fine-tuning for production use. Ensure adequate training data and testing for best results.

## 🎯 Future Enhancements

- [ ] LSTM for dynamic gestures
- [ ] Multi-hand recognition
- [ ] Sign language to sign language translation
- [ ] Mobile app version
- [ ] Cloud deployment
- [ ] Database integration for history
- [ ] Multi-user support
- [ ] Advanced analytics dashboard

---

**Good luck with your project! 🚀**
