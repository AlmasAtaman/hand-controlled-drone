"""
Real-Time Gesture Recognition Test Script

This script tests the trained gesture recognition model in real-time using
a webcam. It displays the detected gesture with confidence scores and provides
visual feedback for model predictions.

Usage:
    python scripts/test_realtime.py

Controls:
    - 'q': Quit application
    - 'r': Reset/recalibrate
    - 'd': Toggle debug info

Author: Gesture Drone Control System
Date: 2025-11-02
"""

import sys
import os
from datetime import datetime
import time

# Add the src/python directory to the Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'python'))

import cv2
import torch
import numpy as np

try:
    from vision.hand_detector import HandDetector
    from vision.feature_extractor import FeatureExtractor
    from ml.model import GestureNet
except ImportError as e:
    print(f"Error importing modules: {e}")
    print("Make sure all required modules are installed")
    sys.exit(1)


class RealtimeGestureRecognizer:
    """
    Real-time gesture recognition application.

    This class manages webcam input, hand detection, feature extraction,
    and gesture prediction using a trained neural network model.

    Attributes:
        detector (HandDetector): Hand detection instance
        feature_extractor (FeatureExtractor): Feature extraction instance
        model (GestureNet): Trained gesture classification model
        device (torch.device): Computation device (CPU or CUDA)
        cap (cv2.VideoCapture): Webcam capture object
        gesture_names (list): List of gesture names
        confidence_threshold (float): Minimum confidence to show prediction
    """

    # Gesture class names
    GESTURE_NAMES = [
        "Idle",
        "Takeoff",
        "Land",
        "Up",
        "Down",
        "Left",
        "Right",
        "Forward",
        "Backward"
    ]

    def __init__(
        self,
        model_path: str = "models/gesture_classifier.pth",
        camera_index: int = 0,
        confidence_threshold: float = 0.85
    ):
        """
        Initialize the Real-time Gesture Recognizer.

        Args:
            model_path (str): Path to trained model file
            camera_index (int): Camera device index (default: 0)
            confidence_threshold (float): Minimum confidence for predictions (default: 0.85)
        """
        print("=" * 70)
        print("Real-Time Gesture Recognition System")
        print("=" * 70)

        self.confidence_threshold = confidence_threshold
        self.gesture_names = self.GESTURE_NAMES

        # Initialize device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")

        # Load trained model
        try:
            print(f"\nLoading model from: {model_path}")
            self.model = GestureNet.load(model_path, device=self.device)
            self.model.eval()  # Set to evaluation mode
            print("✓ Model loaded successfully")
        except Exception as e:
            print(f"✗ Error loading model: {e}")
            print("Please train a model first using: python scripts/train_model.py")
            sys.exit(1)

        # Initialize hand detector
        try:
            self.detector = HandDetector(
                mode=False,
                max_hands=1,  # Detect one hand for simplicity
                detection_confidence=0.7,
                tracking_confidence=0.7
            )
            print("✓ HandDetector initialized")
        except Exception as e:
            print(f"✗ Error initializing HandDetector: {e}")
            sys.exit(1)

        # Initialize feature extractor
        try:
            self.feature_extractor = FeatureExtractor(finger_extension_threshold=0.6)
            print("✓ FeatureExtractor initialized")
        except Exception as e:
            print(f"✗ Error initializing FeatureExtractor: {e}")
            sys.exit(1)

        # Initialize webcam
        try:
            self.cap = cv2.VideoCapture(camera_index)
            if not self.cap.isOpened():
                raise RuntimeError(f"Cannot open camera with index {camera_index}")

            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_FPS, 30)

            print(f"✓ Camera initialized (index: {camera_index})")
        except Exception as e:
            print(f"✗ Error initializing camera: {e}")
            sys.exit(1)

        # Application state
        self.window_name = "Real-Time Gesture Recognition"
        self.show_debug = True
        self.fps = 0
        self.frame_count = 0

        # Prediction smoothing (moving average)
        self.prediction_history = []
        self.history_size = 5

        print("\n✓ System initialized successfully")
        print("\nControls:")
        print("  [q] - Quit")
        print("  [r] - Reset prediction history")
        print("  [d] - Toggle debug info")
        print("=" * 70 + "\n")

    def predict_gesture(self, features: dict) -> tuple:
        """
        Predict gesture from extracted features.

        Args:
            features (dict): Extracted features from FeatureExtractor

        Returns:
            tuple: (gesture_id, gesture_name, confidence)
        """
        try:
            # Extract normalized landmarks
            normalized_landmarks = features['normalized_landmarks']

            # Convert to numpy array and flatten
            feature_vector = np.array(normalized_landmarks).flatten().astype(np.float32)

            # Convert to PyTorch tensor
            feature_tensor = torch.from_numpy(feature_vector).unsqueeze(0).to(self.device)

            # Make prediction
            with torch.no_grad():
                predicted_class, probabilities = self.model.predict(feature_tensor)

            # Get results
            gesture_id = predicted_class[0].item()
            confidence = probabilities[0, gesture_id].item()
            gesture_name = self.gesture_names[gesture_id]

            return gesture_id, gesture_name, confidence

        except Exception as e:
            print(f"Error during prediction: {e}")
            return -1, "Error", 0.0

    def smooth_prediction(self, gesture_id: int, confidence: float) -> tuple:
        """
        Apply temporal smoothing to predictions using moving average.

        Args:
            gesture_id (int): Current predicted gesture ID
            confidence (float): Current prediction confidence

        Returns:
            tuple: (smoothed_gesture_id, smoothed_confidence)
        """
        # Add current prediction to history
        self.prediction_history.append((gesture_id, confidence))

        # Keep only recent predictions
        if len(self.prediction_history) > self.history_size:
            self.prediction_history.pop(0)

        # If we don't have enough history, return current prediction
        if len(self.prediction_history) < 3:
            return gesture_id, confidence

        # Count occurrences of each gesture
        gesture_counts = {}
        confidence_sum = {}

        for pred_id, pred_conf in self.prediction_history:
            if pred_id not in gesture_counts:
                gesture_counts[pred_id] = 0
                confidence_sum[pred_id] = 0.0

            gesture_counts[pred_id] += 1
            confidence_sum[pred_id] += pred_conf

        # Find most common gesture
        most_common = max(gesture_counts.items(), key=lambda x: x[1])
        smoothed_gesture_id = most_common[0]

        # Average confidence for this gesture
        smoothed_confidence = confidence_sum[smoothed_gesture_id] / gesture_counts[smoothed_gesture_id]

        return smoothed_gesture_id, smoothed_confidence

    def get_confidence_color(self, confidence: float) -> tuple:
        """
        Get color based on confidence level.

        Args:
            confidence (float): Confidence value (0.0 - 1.0)

        Returns:
            tuple: BGR color tuple
        """
        if confidence >= 0.90:
            return (0, 255, 0)  # Green
        elif confidence >= 0.70:
            return (0, 255, 255)  # Yellow
        else:
            return (0, 0, 255)  # Red

    def draw_gesture_overlay(
        self,
        frame: np.ndarray,
        gesture_name: str,
        confidence: float,
        show_prediction: bool
    ):
        """
        Draw gesture prediction overlay on frame.

        Args:
            frame (np.ndarray): Input frame
            gesture_name (str): Predicted gesture name
            confidence (float): Prediction confidence
            show_prediction (bool): Whether to show the prediction
        """
        h, w, _ = frame.shape

        # Draw semi-transparent background for gesture display
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 100), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        if show_prediction:
            # Get confidence color
            conf_color = self.get_confidence_color(confidence)

            # Draw gesture name (large text)
            cv2.putText(
                frame,
                f"Gesture: {gesture_name}",
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (255, 255, 255),
                3
            )

            # Draw confidence
            conf_percentage = confidence * 100
            cv2.putText(
                frame,
                f"Confidence: {conf_percentage:.1f}%",
                (20, 85),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                conf_color,
                2
            )

            # Draw confidence bar
            bar_width = int((w - 40) * confidence)
            cv2.rectangle(frame, (20, 90), (20 + bar_width, 95), conf_color, -1)
            cv2.rectangle(frame, (20, 90), (w - 20, 95), (255, 255, 255), 2)

        else:
            # Show "No hand detected" or "Low confidence"
            cv2.putText(
                frame,
                "No hand detected",
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                2
            )

    def draw_debug_info(self, frame: np.ndarray, features: dict = None):
        """
        Draw debug information on frame.

        Args:
            frame (np.ndarray): Input frame
            features (dict): Extracted features (optional)
        """
        h, w, _ = frame.shape

        # Debug panel (bottom left)
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, h - 120), (300, h - 10), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # FPS
        cv2.putText(
            frame,
            f"FPS: {self.fps:.1f}",
            (20, h - 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        # Frame count
        cv2.putText(
            frame,
            f"Frame: {self.frame_count}",
            (20, h - 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

        # Device info
        device_text = "GPU" if self.device.type == 'cuda' else "CPU"
        cv2.putText(
            frame,
            f"Device: {device_text}",
            (20, h - 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

        # Feature info (right side)
        if features is not None:
            finger_states = features['finger_states']
            panel_x = w - 180
            panel_y = 120

            overlay = frame.copy()
            cv2.rectangle(overlay, (panel_x, panel_y), (w - 10, panel_y + 140), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

            cv2.putText(
                frame,
                "Finger States",
                (panel_x + 10, panel_y + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 0),
                1
            )

            finger_names = ['thumb', 'index', 'middle', 'ring', 'pinky']
            for i, finger in enumerate(finger_names):
                state = finger_states.get(finger, False)
                color = (0, 255, 0) if state else (100, 100, 100)
                state_text = "Up" if state else "Down"

                y_pos = panel_y + 45 + (i * 20)
                cv2.putText(
                    frame,
                    f"{finger.capitalize()}: {state_text}",
                    (panel_x + 10, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    color,
                    1
                )

    def run(self):
        """
        Main application loop for real-time gesture recognition.
        """
        print("Starting real-time gesture recognition...")
        print("Show your hand to the camera\n")

        prev_time = time.time()

        try:
            while True:
                # Read frame from webcam
                success, frame = self.cap.read()

                if not success:
                    print("✗ Failed to read frame from camera")
                    break

                # Flip frame horizontally for mirror effect
                frame = cv2.flip(frame, 1)

                # Detect hands
                try:
                    frame, results = self.detector.detect_hands(frame, draw=True)
                except Exception as e:
                    print(f"✗ Error during hand detection: {e}")
                    results = None

                # Process hand and predict gesture
                gesture_name = "Unknown"
                confidence = 0.0
                show_prediction = False
                features = None

                if results and results.multi_hand_landmarks:
                    # Get landmarks from first detected hand
                    landmarks = self.detector.get_hand_landmarks(results, 0)

                    if landmarks:
                        try:
                            # Extract features
                            features = self.feature_extractor.extract_features(landmarks)

                            # Predict gesture
                            gesture_id, gesture_name, confidence = self.predict_gesture(features)

                            # Apply temporal smoothing
                            smoothed_id, smoothed_conf = self.smooth_prediction(gesture_id, confidence)
                            gesture_name = self.gesture_names[smoothed_id]
                            confidence = smoothed_conf

                            # Only show prediction if confidence is high enough
                            if confidence >= self.confidence_threshold:
                                show_prediction = True

                        except Exception as e:
                            print(f"✗ Error during feature extraction/prediction: {e}")
                else:
                    # Clear prediction history when no hand is detected
                    self.prediction_history.clear()

                # Draw gesture overlay
                self.draw_gesture_overlay(frame, gesture_name, confidence, show_prediction)

                # Draw debug info
                if self.show_debug:
                    self.draw_debug_info(frame, features)

                # Calculate FPS
                current_time = time.time()
                time_diff = current_time - prev_time
                self.fps = 1.0 / time_diff if time_diff > 0 else 0
                prev_time = current_time

                # Display frame
                cv2.imshow(self.window_name, frame)

                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF

                if key == ord('q'):
                    print("\nQuitting application...")
                    break
                elif key == ord('r'):
                    print("Reset prediction history")
                    self.prediction_history.clear()
                elif key == ord('d'):
                    self.show_debug = not self.show_debug
                    status = "enabled" if self.show_debug else "disabled"
                    print(f"Debug info {status}")

                self.frame_count += 1

        except KeyboardInterrupt:
            print("\n\nInterrupted by user")

        except Exception as e:
            print(f"\n✗ Unexpected error: {e}")
            import traceback
            traceback.print_exc()

        finally:
            self.cleanup()

    def cleanup(self):
        """
        Clean up resources before exiting.
        """
        print("\nCleaning up resources...")

        try:
            if hasattr(self, 'cap') and self.cap.isOpened():
                self.cap.release()
                print("✓ Camera released")
        except Exception as e:
            print(f"✗ Error releasing camera: {e}")

        try:
            cv2.destroyAllWindows()
            print("✓ Windows closed")
        except Exception as e:
            print(f"✗ Error closing windows: {e}")

        print(f"\nTotal frames processed: {self.frame_count}")
        if self.frame_count > 0 and self.fps > 0:
            avg_fps = self.frame_count / (self.frame_count / self.fps)
            print(f"Average FPS: {avg_fps:.2f}")

        print("\nApplication terminated successfully")


def main():
    """
    Main entry point for the real-time gesture recognition application.
    """
    # Configuration
    MODEL_PATH = "models/gesture_classifier.pth"
    CAMERA_INDEX = 0
    CONFIDENCE_THRESHOLD = 0.85

    # Check if model exists
    if not os.path.exists(MODEL_PATH):
        print(f"✗ Error: Model file not found at {MODEL_PATH}")
        print("\nPlease train a model first:")
        print("  1. Collect data: python scripts/collect_data.py")
        print("  2. Train model: python scripts/train_model.py")
        sys.exit(1)

    # Create and run application
    try:
        app = RealtimeGestureRecognizer(
            model_path=MODEL_PATH,
            camera_index=CAMERA_INDEX,
            confidence_threshold=CONFIDENCE_THRESHOLD
        )
        app.run()

    except Exception as e:
        print(f"\n✗ Fatal error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
