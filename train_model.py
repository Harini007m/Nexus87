"""
CNN Model Training Script
Trains a Convolutional Neural Network for sign language classification
"""
import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import *
from modules.dataset import SignLanguageDataset, split_dataset


def build_cnn_model(input_shape: tuple, num_classes: int) -> keras.Model:
    """
    Build CNN model for sign language classification
    
    Args:
        input_shape: Input image shape (height, width, channels)
        num_classes: Number of sign language classes
        
    Returns:
        Compiled Keras model
    """
    model = models.Sequential([
        # First Convolutional Block
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape, padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Second Convolutional Block
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Third Convolutional Block
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Dense Layers
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        
        # Output Layer
        layers.Dense(num_classes, activation='softmax')
    ])
    
    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def plot_training_history(history, output_dir: str):
    """
    Plot training and validation metrics
    
    Args:
        history: Training history object
        output_dir: Directory to save plots
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Plot accuracy
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Val Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    
    # Plot loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_history.png'))
    print(f"Training history plot saved to {output_dir}/training_history.png")


def plot_confusion_matrix(y_true, y_pred, class_names, output_dir: str):
    """
    Plot confusion matrix
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: List of class names
        output_dir: Directory to save plot
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'))
    print(f"Confusion matrix saved to {output_dir}/confusion_matrix.png")


def train_model(data_dir: str, model_output_path: str, labels_output_path: str):
    """
    Complete training pipeline
    
    Args:
        data_dir: Directory containing training data
        model_output_path: Path to save trained model
        labels_output_path: Path to save class labels
    """
    print("=" * 50)
    print("Sign Language Recognition - Model Training")
    print("=" * 50)
    
    # Create model directory if it doesn't exist
    os.makedirs(os.path.dirname(model_output_path), exist_ok=True)
    
    # Load dataset
    print("\n[1] Loading dataset...")
    dataset = SignLanguageDataset(data_dir, img_size=IMG_SIZE)
    images, labels, class_names = dataset.load_from_folders()
    
    print(f"Dataset shape: {images.shape}")
    print(f"Number of classes: {len(class_names)}")
    print(f"Classes: {class_names}")
    
    # Split dataset
    print("\n[2] Splitting dataset...")
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(
        images, labels, train_size=TRAIN_SPLIT, val_size=VAL_SPLIT
    )
    
    # Build model
    print("\n[3] Building CNN model...")
    model = build_cnn_model(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        num_classes=len(class_names)
    )
    model.summary()
    
    # Callbacks
    callbacks = [
        ModelCheckpoint(
            model_output_path,
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        )
    ]
    
    # Train model
    print("\n[4] Training model...")
    history = model.fit(
        X_train, y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=1
    )
    
    # Evaluate model
    print("\n[5] Evaluating model on test set...")
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    
    # Make predictions
    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)
    
    # Classification report
    print("\n[6] Classification Report:")
    print(classification_report(y_test, y_pred, target_names=class_names))
    
    # Plot results
    print("\n[7] Generating plots...")
    plot_output_dir = os.path.join(os.path.dirname(model_output_path), 'plots')
    plot_training_history(history, plot_output_dir)
    plot_confusion_matrix(y_test, y_pred, class_names, plot_output_dir)
    
    # Save class labels
    with open(labels_output_path, 'w') as f:
        for class_name in class_names:
            f.write(f"{class_name}\n")
    print(f"\n[8] Class labels saved to {labels_output_path}")
    
    print("\n" + "=" * 50)
    print("Training completed successfully!")
    print(f"Model saved to: {model_output_path}")
    print(f"Final test accuracy: {test_accuracy * 100:.2f}%")
    print("=" * 50)


if __name__ == "__main__":
    # Example usage
    # You need to prepare your dataset in the following structure:
    # data/
    # ├── A/
    # │   ├── img1.jpg
    # │   ├── img2.jpg
    # │   └── ...
    # ├── B/
    # │   └── ...
    # └── ...
    
    # Update these paths according to your setup
    train_data_dir = os.path.join(DATA_DIR, 'train')
    
    # Check if data directory exists
    if not os.path.exists(train_data_dir):
        print(f"Error: Data directory '{train_data_dir}' not found!")
        print("Please create the dataset with folder structure:")
        print("  data/train/A/*.jpg")
        print("  data/train/B/*.jpg")
        print("  etc.")
        sys.exit(1)
    
    # Train model
    train_model(
        data_dir=train_data_dir,
        model_output_path=MODEL_PATH,
        labels_output_path=LABELS_PATH
    )
