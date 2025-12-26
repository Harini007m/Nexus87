"""
Dataset Collection Script
Collect hand gesture images for training
"""
import cv2
import os
import sys
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules import HandDetector, VideoCapture
from config import DATA_DIR, IMG_SIZE


class DatasetCollector:
    """
    Collect hand gesture images for dataset
    """
    
    def __init__(self, output_dir: str, img_size: int = 64):
        """
        Initialize collector
        
        Args:
            output_dir: Directory to save images
            img_size: Size to resize images
        """
        self.output_dir = output_dir
        self.img_size = img_size
        self.video_capture = VideoCapture()
        self.hand_detector = HandDetector()
        
    def collect_for_class(self, class_name: str, num_images: int = 100):
        """
        Collect images for a specific class
        
        Args:
            class_name: Name of the sign class (e.g., 'A', 'HELLO')
            num_images: Number of images to collect
        """
        # Create class directory
        class_dir = os.path.join(self.output_dir, class_name)
        os.makedirs(class_dir, exist_ok=True)
        
        # Count existing images
        existing = len([f for f in os.listdir(class_dir) 
                       if f.endswith('.jpg')])
        
        print(f"\n{'='*50}")
        print(f"Collecting images for class: {class_name}")
        print(f"Target: {num_images} images")
        print(f"Existing: {existing} images")
        print(f"{'='*50}\n")
        
        # Start video capture
        if not self.video_capture.start():
            print("Error: Could not open camera")
            return
        
        collected = 0
        image_counter = existing
        
        print("Instructions:")
        print("- Press SPACE to capture image")
        print("- Press 'q' to quit")
        print("- Show your hand sign clearly")
        print("\nReady? Starting in 3 seconds...")
        
        cv2.waitKey(3000)
        
        while collected < num_images:
            # Read frame
            ret, frame = self.video_capture.read_frame()
            if not ret:
                break
            
            # Detect hands
            results, hands_detected = self.hand_detector.detect_hands(frame)
            
            # Draw landmarks
            display_frame = frame.copy()
            if hands_detected:
                display_frame = self.hand_detector.draw_landmarks(display_frame, results)
                
                # Get hand region
                hand_region = self.hand_detector.get_hand_region(frame, results)
                
                if hand_region is not None and hand_region.size > 0:
                    # Resize
                    hand_resized = cv2.resize(hand_region, (self.img_size, self.img_size))
                    
                    # Show in corner
                    h, w = display_frame.shape[:2]
                    thumb_size = 150
                    y_offset = h - thumb_size - 10
                    x_offset = 10
                    
                    thumb = cv2.resize(hand_resized, (thumb_size, thumb_size))
                    display_frame[y_offset:y_offset+thumb_size, 
                                x_offset:x_offset+thumb_size] = thumb
                    
                    cv2.putText(display_frame, "Hand Detected - Press SPACE", 
                               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            else:
                cv2.putText(display_frame, "No Hand Detected", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # Progress
            progress_text = f"Class: {class_name} | Collected: {collected}/{num_images}"
            cv2.putText(display_frame, progress_text, 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            
            # Show frame
            cv2.imshow('Dataset Collection', display_frame)
            
            # Key handling
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord(' ') and hands_detected:  # Space bar
                # Save image
                filename = f"{class_name}_{image_counter:04d}.jpg"
                filepath = os.path.join(class_dir, filename)
                
                cv2.imwrite(filepath, hand_resized)
                
                collected += 1
                image_counter += 1
                
                print(f"✓ Captured: {filename} ({collected}/{num_images})")
                
                # Visual feedback
                cv2.waitKey(100)
                
            elif key == ord('q'):
                print("\nCollection cancelled by user")
                break
        
        # Cleanup
        self.video_capture.release()
        cv2.destroyAllWindows()
        
        print(f"\n{'='*50}")
        print(f"Collection complete for class: {class_name}")
        print(f"Total images collected: {collected}")
        print(f"Saved to: {class_dir}")
        print(f"{'='*50}\n")


def main():
    """Main function for dataset collection"""
    print("\n" + "="*60)
    print("Sign Language Dataset Collection Tool")
    print("="*60)
    
    # Configuration
    train_dir = os.path.join(DATA_DIR, 'train')
    os.makedirs(train_dir, exist_ok=True)
    
    collector = DatasetCollector(train_dir, img_size=IMG_SIZE)
    
    print("\nAvailable classes to collect:")
    print("1. Alphabets: A-Z")
    print("2. Numbers: 0-9")
    print("3. Common words: HELLO, THANK_YOU, YES, NO, PLEASE, SORRY")
    print("4. Custom class")
    
    while True:
        print("\n" + "-"*60)
        choice = input("\nEnter choice (1-4) or 'q' to quit: ").strip()
        
        if choice.lower() == 'q':
            print("Exiting...")
            break
        
        if choice == '1':
            # Collect alphabets
            print("\nCollecting alphabet signs (A-Z)")
            for letter in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ':
                response = input(f"\nCollect for letter '{letter}'? (y/n): ")
                if response.lower() == 'y':
                    num_images = int(input("Number of images (default 100): ") or "100")
                    collector.collect_for_class(letter, num_images)
        
        elif choice == '2':
            # Collect numbers
            print("\nCollecting number signs (0-9)")
            for num in '0123456789':
                response = input(f"\nCollect for number '{num}'? (y/n): ")
                if response.lower() == 'y':
                    num_images = int(input("Number of images (default 100): ") or "100")
                    collector.collect_for_class(num, num_images)
        
        elif choice == '3':
            # Collect common words
            words = ['HELLO', 'THANK_YOU', 'YES', 'NO', 'PLEASE', 'SORRY']
            print(f"\nCollecting common words: {', '.join(words)}")
            for word in words:
                response = input(f"\nCollect for '{word}'? (y/n): ")
                if response.lower() == 'y':
                    num_images = int(input("Number of images (default 100): ") or "100")
                    collector.collect_for_class(word, num_images)
        
        elif choice == '4':
            # Custom class
            class_name = input("\nEnter custom class name: ").strip().upper()
            if class_name:
                num_images = int(input("Number of images (default 100): ") or "100")
                collector.collect_for_class(class_name, num_images)
        
        else:
            print("Invalid choice!")
    
    print("\n" + "="*60)
    print("Dataset collection complete!")
    print(f"Images saved to: {train_dir}")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
