"""
Dataset Preparation and Loading
Handles dataset creation, augmentation, and loading for training
"""
import os
import cv2
import numpy as np
from typing import Tuple, List
from sklearn.model_selection import train_test_split
import pickle


class SignLanguageDataset:
    """
    Dataset handler for sign language recognition
    """
    
    def __init__(self, data_dir: str, img_size: int = 64):
        """
        Initialize dataset handler
        
        Args:
            data_dir: Directory containing dataset
            img_size: Image size for model input
        """
        self.data_dir = data_dir
        self.img_size = img_size
        self.classes = []
        self.class_to_idx = {}
        self.idx_to_class = {}
        
    def load_from_folders(self) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Load dataset from folder structure: data_dir/class_name/*.jpg
        
        Returns:
            Tuple of (images, labels, class_names)
        """
        images = []
        labels = []
        
        # Get all class folders
        class_folders = sorted([d for d in os.listdir(self.data_dir) 
                               if os.path.isdir(os.path.join(self.data_dir, d))])
        
        self.classes = class_folders
        self.class_to_idx = {cls: idx for idx, cls in enumerate(class_folders)}
        self.idx_to_class = {idx: cls for cls, idx in self.class_to_idx.items()}
        
        print(f"Found {len(class_folders)} classes: {class_folders}")
        
        # Load images from each class
        for class_name in class_folders:
            class_path = os.path.join(self.data_dir, class_name)
            class_idx = self.class_to_idx[class_name]
            
            # Get all images in class folder
            image_files = [f for f in os.listdir(class_path) 
                          if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            
            print(f"Loading {len(image_files)} images from {class_name}...")
            
            for img_file in image_files:
                img_path = os.path.join(class_path, img_file)
                
                # Read and preprocess image
                img = cv2.imread(img_path)
                if img is not None:
                    img = cv2.resize(img, (self.img_size, self.img_size))
                    img = img.astype(np.float32) / 255.0
                    
                    images.append(img)
                    labels.append(class_idx)
        
        images = np.array(images)
        labels = np.array(labels)
        
        print(f"Loaded {len(images)} images total")
        
        return images, labels, self.classes
    
    def augment_data(self, images: np.ndarray, labels: np.ndarray,
                     augmentation_factor: int = 3) -> Tuple[np.ndarray, np.ndarray]:
        """
        Augment dataset with transformations
        
        Args:
            images: Input images
            labels: Input labels
            augmentation_factor: Number of augmented versions per image
            
        Returns:
            Augmented (images, labels)
        """
        augmented_images = []
        augmented_labels = []
        
        for img, label in zip(images, labels):
            # Add original
            augmented_images.append(img)
            augmented_labels.append(label)
            
            # Create augmented versions
            for _ in range(augmentation_factor):
                aug_img = self._random_transform(img)
                augmented_images.append(aug_img)
                augmented_labels.append(label)
        
        return np.array(augmented_images), np.array(augmented_labels)
    
    def _random_transform(self, img: np.ndarray) -> np.ndarray:
        """Apply random transformations to image"""
        # Convert to uint8 for transformations
        img_uint8 = (img * 255).astype(np.uint8)
        
        # Random rotation (-15 to 15 degrees)
        angle = np.random.uniform(-15, 15)
        h, w = img_uint8.shape[:2]
        M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
        img_uint8 = cv2.warpAffine(img_uint8, M, (w, h))
        
        # Random brightness
        brightness = np.random.uniform(0.7, 1.3)
        img_uint8 = np.clip(img_uint8 * brightness, 0, 255).astype(np.uint8)
        
        # Random noise
        if np.random.random() > 0.5:
            noise = np.random.normal(0, 5, img_uint8.shape)
            img_uint8 = np.clip(img_uint8 + noise, 0, 255).astype(np.uint8)
        
        # Convert back to float
        return img_uint8.astype(np.float32) / 255.0
    
    def save_processed_data(self, images: np.ndarray, labels: np.ndarray, 
                           classes: List[str], output_path: str):
        """Save processed dataset"""
        data = {
            'images': images,
            'labels': labels,
            'classes': classes,
            'class_to_idx': self.class_to_idx,
            'idx_to_class': self.idx_to_class
        }
        
        with open(output_path, 'wb') as f:
            pickle.dump(data, f)
        
        print(f"Dataset saved to {output_path}")
    
    def load_processed_data(self, input_path: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Load processed dataset"""
        with open(input_path, 'rb') as f:
            data = pickle.load(f)
        
        self.classes = data['classes']
        self.class_to_idx = data['class_to_idx']
        self.idx_to_class = data['idx_to_class']
        
        return data['images'], data['labels'], data['classes']


def split_dataset(images: np.ndarray, labels: np.ndarray,
                  train_size: float = 0.8, val_size: float = 0.1,
                  random_state: int = 42) -> Tuple:
    """
    Split dataset into train, validation, and test sets
    
    Args:
        images: Input images
        labels: Input labels
        train_size: Training set proportion
        val_size: Validation set proportion
        random_state: Random seed
        
    Returns:
        Tuple of (X_train, X_val, X_test, y_train, y_val, y_test)
    """
    # Calculate test size
    test_size = 1.0 - train_size - val_size
    
    # First split: separate test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        images, labels, test_size=test_size, random_state=random_state, stratify=labels
    )
    
    # Second split: separate train and validation
    val_size_adjusted = val_size / (train_size + val_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size_adjusted, random_state=random_state, stratify=y_temp
    )
    
    print(f"Train: {len(X_train)}, Validation: {len(X_val)}, Test: {len(X_test)}")
    
    return X_train, X_val, X_test, y_train, y_val, y_test
