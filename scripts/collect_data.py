"""
Gesture Data Collection Script

This script provides an interactive interface for collecting gesture training data
using a webcam. It allows users to select gestures, collect samples, and monitor
collection progress in real-time.

Usage:
    python scripts/collect_data.py

Controls:
    - 0-8: Select gesture to collect
    - SPACE: Start/stop collecting samples
    - 's': Show collection status
    - 'c': Clear current gesture data
    - 'e': Export summary
    - 'q': Quit application

Author: Gesture Drone Control System
Date: 2025-11-02
"""

import cv2
import sys
import os
from datetime import datetime
import time

# Add the src/python directory to the Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'python'))

try:
    from vision.hand_detector import HandDetector
    from vision.feature_extractor import FeatureExtractor
    from ml.data_collector import DataCollector
except ImportError as e:
    print(f"Error importing modules: {e}")
    print("Make sure all required modules are installed")
    sys.exit(1)


class DataCollectionApp:
    """
    Application class for interactive gesture data collection.

    This class manages the webcam feed, gesture selection, data collection,
    and provides a user-friendly interface for building training datasets.

    Attributes:
        detector (HandDetector): Instance of HandDetector for hand detection
        feature_extractor (FeatureExtractor): Instance for feature extraction
        data_collector (DataCollector): Instance for saving training data
        cap (cv2.VideoCapture): OpenCV video capture object
        current_gesture_id (int): Currently selected gesture ID
        is_collecting (bool): Whether currently collecting samples
        collection_rate (float): Time interval between samples (seconds)
    """

    def __init__(
        self,
        camera_index: int = 0,
        output_dir: str = "data/raw",
        collection_rate: float = 0.1
    ):
        """
        Initialize the Data Collection Application.

        Args:
            camera_index (int): Index of the camera to use (default: 0)
            output_dir (str): Directory for saving training data
            collection_rate (float): Time between samples in seconds (default: 0.1)
        """
        print("=" * 70)
        print("Gesture Data Collection Application")
        print("=" * 70)

        # Initialize components
        try:
            self.detector = HandDetector(
                mode=False,
                max_hands=1,  # Collect one hand at a time
                detection_confidence=0.7,
                tracking_confidence=0.7
            )
            print("✓ HandDetector initialized")

            self.feature_extractor = FeatureExtractor(finger_extension_threshold=0.6)
            print("✓ FeatureExtractor initialized")

            self.data_collector = DataCollector(output_dir=output_dir)
            print("✓ DataCollector initialized")

        except Exception as e:
            print(f"✗ Failed to initialize components: {e}")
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
            print(f"✗ Failed to initialize camera: {e}")
            sys.exit(1)

        # Application state
        self.window_name = "Gesture Data Collection"
        self.current_gesture_id = 0
        self.is_collecting = False
        self.collection_rate = collection_rate
        self.last_collection_time = 0
        self.samples_this_session = 0
        self.session_start_time = None

        print("=" * 70)
        self.print_instructions()
        print("=" * 70)

    def print_instructions(self):
        """Print keyboard controls and instructions."""
        print("\nKeyboard Controls:")
        print("  [0-8]  - Select gesture to collect")
        print("  [SPACE] - Start/Stop collecting samples")
        print("  [s]     - Show collection status")
        print("  [c]     - Clear current gesture data")
        print("  [e]     - Export dataset summary")
        print("  [q]     - Quit application")
        print("\nGestures:")
        for gesture_id in range(9):
            info = self.data_collector.get_gesture_info(gesture_id)
            if info:
                print(f"  [{gesture_id}] {info['name']}: {info['description']}")

    def draw_ui(self, frame):
        """
        Draw user interface elements on the frame.

        Args:
            frame (np.ndarray): The frame to draw on
        """
        h, w, _ = frame.shape

        # Draw main instruction panel (top)
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 140), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # Title
        cv2.putText(
            frame,
            "Gesture Data Collection",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        # Current gesture info
        gesture_info = self.data_collector.get_gesture_info(self.current_gesture_id)
        if gesture_info:
            gesture_text = f"Gesture [{self.current_gesture_id}]: {gesture_info['name'].upper()}"
            cv2.putText(
                frame,
                gesture_text,
                (20, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            desc_text = f"Description: {gesture_info['description']}"
            cv2.putText(
                frame,
                desc_text,
                (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (200, 200, 200),
                1
            )

            samples_text = f"Samples collected: {gesture_info['samples_collected']}"
            cv2.putText(
                frame,
                samples_text,
                (20, 115),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (200, 200, 200),
                1
            )

        # Collection status indicator (bottom left)
        status_y = h - 80
        status_overlay = frame.copy()
        cv2.rectangle(status_overlay, (10, status_y), (250, h - 10), (0, 0, 0), -1)
        cv2.addWeighted(status_overlay, 0.7, frame, 0.3, 0, frame)

        if self.is_collecting:
            status_text = "COLLECTING"
            status_color = (0, 255, 0)  # Green

            # Draw pulsing indicator
            pulse = int(127 + 127 * abs((time.time() * 4) % 2 - 1))
            cv2.circle(frame, (30, status_y + 25), 10, (0, pulse, 0), -1)
        else:
            status_text = "IDLE"
            status_color = (0, 0, 255)  # Red
            cv2.circle(frame, (30, status_y + 25), 10, status_color, -1)

        cv2.putText(
            frame,
            status_text,
            (50, status_y + 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            status_color,
            2
        )

        # Session stats
        cv2.putText(
            frame,
            f"This session: {self.samples_this_session}",
            (20, status_y + 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1
        )

        # Controls hint (bottom right)
        controls_y = h - 80
        controls_x = w - 250
        controls_overlay = frame.copy()
        cv2.rectangle(controls_overlay, (controls_x, controls_y), (w - 10, h - 10), (0, 0, 0), -1)
        cv2.addWeighted(controls_overlay, 0.7, frame, 0.3, 0, frame)

        cv2.putText(
            frame,
            "Controls:",
            (controls_x + 10, controls_y + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 0),
            1
        )
        cv2.putText(
            frame,
            "0-8: Select  SPACE: Collect",
            (controls_x + 10, controls_y + 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (200, 200, 200),
            1
        )
        cv2.putText(
            frame,
            "s: Status  q: Quit",
            (controls_x + 10, controls_y + 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (200, 200, 200),
            1
        )

    def draw_hand_info(self, frame, features, handedness):
        """
        Draw hand detection and feature information on the frame.

        Args:
            frame (np.ndarray): The frame to draw on
            features (dict): Extracted features
            handedness (str): Hand type (Left/Right)
        """
        h, w, _ = frame.shape

        # Draw palm position
        palm_position = features['palm_position']
        palm_x = int(palm_position[0] * w)
        palm_y = int(palm_position[1] * h)

        cv2.circle(frame, (palm_x, palm_y), 12, (255, 0, 255), -1)
        cv2.circle(frame, (palm_x, palm_y), 15, (255, 255, 255), 2)

        # Draw finger states panel (right side)
        panel_x = w - 180
        panel_y = 150

        overlay = frame.copy()
        cv2.rectangle(overlay, (panel_x, panel_y), (w - 10, panel_y + 160), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # Title
        cv2.putText(
            frame,
            f"{handedness} Hand",
            (panel_x + 10, panel_y + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 0),
            1
        )

        # Finger states
        finger_states = features['finger_states']
        finger_names = ['thumb', 'index', 'middle', 'ring', 'pinky']

        for i, finger_name in enumerate(finger_names):
            state = finger_states.get(finger_name, False)
            color = (0, 255, 0) if state else (0, 0, 255)
            state_text = "Up" if state else "Down"

            y_pos = panel_y + 45 + (i * 22)

            cv2.putText(
                frame,
                f"{finger_name.capitalize()}:",
                (panel_x + 10, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (255, 255, 255),
                1
            )

            cv2.putText(
                frame,
                state_text,
                (panel_x + 90, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                color,
                1
            )

    def collect_sample(self, features, handedness):
        """
        Collect and save a training sample.

        Args:
            features (dict): Extracted features
            handedness (str): Hand type (Left/Right)

        Returns:
            bool: True if sample was saved successfully
        """
        current_time = time.time()

        # Check if enough time has passed since last collection
        if current_time - self.last_collection_time < self.collection_rate:
            return False

        # Save the sample
        filepath = self.data_collector.save_sample(
            features=features,
            gesture_id=self.current_gesture_id,
            hand_type=handedness
        )

        if filepath:
            self.last_collection_time = current_time
            self.samples_this_session += 1
            return True

        return False

    def run(self):
        """
        Main application loop for data collection.
        """
        print("\nStarting data collection...")
        print("Position your hand in front of the camera and press keys to control.")

        self.session_start_time = time.time()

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

                # Extract features and collect data if hand is detected
                hand_detected = False
                if results and results.multi_hand_landmarks:
                    for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                        # Get handedness
                        handedness = "Right"
                        if results.multi_handedness and idx < len(results.multi_handedness):
                            handedness = results.multi_handedness[idx].classification[0].label

                        # Get landmarks
                        landmarks = self.detector.get_hand_landmarks(results, idx)

                        if landmarks:
                            try:
                                # Extract features
                                features = self.feature_extractor.extract_features(landmarks)
                                hand_detected = True

                                # Draw hand info
                                self.draw_hand_info(frame, features, handedness)

                                # Collect sample if in collection mode
                                if self.is_collecting:
                                    if self.collect_sample(features, handedness):
                                        # Visual feedback for successful collection
                                        h, w, _ = frame.shape
                                        cv2.circle(frame, (w // 2, h // 2), 30, (0, 255, 0), 3)

                            except Exception as e:
                                print(f"✗ Error extracting features: {e}")

                # Draw UI
                self.draw_ui(frame)

                # Show warning if no hand detected while collecting
                if self.is_collecting and not hand_detected:
                    h, w, _ = frame.shape
                    cv2.putText(
                        frame,
                        "NO HAND DETECTED!",
                        (w // 2 - 150, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.0,
                        (0, 0, 255),
                        2
                    )

                # Display the frame
                cv2.imshow(self.window_name, frame)

                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF

                if key == ord('q'):
                    print("\nQuitting application...")
                    break

                elif key == ord(' '):  # SPACE to toggle collection
                    self.is_collecting = not self.is_collecting
                    status = "started" if self.is_collecting else "stopped"
                    print(f"\nCollection {status} for gesture: {self.data_collector.gesture_names[self.current_gesture_id]}")

                elif key == ord('s'):  # Show status
                    self.data_collector.print_collection_status()

                elif key == ord('c'):  # Clear current gesture
                    print(f"\nClearing data for gesture: {self.data_collector.gesture_names[self.current_gesture_id]}")
                    self.data_collector.clear_gesture_data(self.current_gesture_id)

                elif key == ord('e'):  # Export summary
                    print("\nExporting dataset summary...")
                    self.data_collector.export_summary()

                elif ord('0') <= key <= ord('8'):  # Select gesture 0-8
                    self.current_gesture_id = key - ord('0')
                    self.is_collecting = False  # Stop collecting when switching
                    gesture_name = self.data_collector.gesture_names[self.current_gesture_id]
                    print(f"\nSelected gesture [{self.current_gesture_id}]: {gesture_name}")

        except KeyboardInterrupt:
            print("\n\nInterrupted by user")

        except Exception as e:
            print(f"\n✗ Unexpected error: {e}")

        finally:
            self.cleanup()

    def cleanup(self):
        """Clean up resources before exiting."""
        print("\nCleaning up resources...")

        # Print session summary
        if self.session_start_time:
            duration = time.time() - self.session_start_time
            print(f"\nSession duration: {duration:.1f} seconds")
            print(f"Samples collected this session: {self.samples_this_session}")

        # Release camera
        try:
            if hasattr(self, 'cap') and self.cap.isOpened():
                self.cap.release()
                print("✓ Camera released")
        except Exception as e:
            print(f"✗ Error releasing camera: {e}")

        # Close windows
        try:
            cv2.destroyAllWindows()
            print("✓ Windows closed")
        except Exception as e:
            print(f"✗ Error closing windows: {e}")

        # Final status
        print("\n" + "=" * 70)
        self.data_collector.print_collection_status()
        print("Application terminated successfully")


def main():
    """
    Main entry point for the data collection application.
    """
    # Configuration
    CAMERA_INDEX = 0
    OUTPUT_DIR = "data/raw"
    COLLECTION_RATE = 0.1  # 100ms between samples = ~10 samples/second

    # Create and run the application
    try:
        app = DataCollectionApp(
            camera_index=CAMERA_INDEX,
            output_dir=OUTPUT_DIR,
            collection_rate=COLLECTION_RATE
        )
        app.run()

    except Exception as e:
        print(f"\n✗ Fatal error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
