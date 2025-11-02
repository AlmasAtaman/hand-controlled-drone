"""
Main Test Script for Hand Detection

This script demonstrates the HandDetector class by opening a webcam feed,
detecting hands in real-time, drawing landmarks on the video frames, and
displaying the results in a window.

Usage:
    python main.py

Controls:
    - Press 'q' to quit the application
    - Press 's' to take a screenshot
    - Press 'd' to toggle debug information

Author: Gesture Drone Control System
Date: 2025-11-02
"""

import cv2
import sys
import os
from datetime import datetime

# Add the src/python directory to the Python path to enable imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

try:
    from vision.hand_detector import HandDetector
    from vision.feature_extractor import FeatureExtractor
except ImportError as e:
    print(f"Error importing modules: {e}")
    print("Make sure the vision package is properly installed")
    sys.exit(1)


class HandDetectionApp:
    """
    Application class for real-time hand detection using webcam.

    This class manages the webcam feed, hand detection, and user interface
    for testing the HandDetector functionality.

    Attributes:
        detector (HandDetector): Instance of the HandDetector class
        cap (cv2.VideoCapture): OpenCV video capture object
        window_name (str): Name of the display window
        show_fps (bool): Whether to display FPS counter
        show_debug (bool): Whether to display debug information
    """

    def __init__(
        self,
        camera_index: int = 0,
        max_hands: int = 2,
        detection_confidence: float = 0.7,
        tracking_confidence: float = 0.7
    ):
        """
        Initialize the Hand Detection Application.

        Args:
            camera_index (int): Index of the camera to use (default: 0)
            max_hands (int): Maximum number of hands to detect (default: 2)
            detection_confidence (float): Minimum detection confidence (default: 0.7)
            tracking_confidence (float): Minimum tracking confidence (default: 0.7)
        """
        print("=" * 60)
        print("Hand Detection Test Application")
        print("=" * 60)

        # Initialize HandDetector
        try:
            self.detector = HandDetector(
                mode=False,
                max_hands=max_hands,
                detection_confidence=detection_confidence,
                tracking_confidence=tracking_confidence
            )
            print("✓ HandDetector initialized successfully")
        except Exception as e:
            print(f"✗ Failed to initialize HandDetector: {e}")
            sys.exit(1)

        # Initialize FeatureExtractor
        try:
            self.feature_extractor = FeatureExtractor(finger_extension_threshold=0.6)
            print("✓ FeatureExtractor initialized successfully")
        except Exception as e:
            print(f"✗ Failed to initialize FeatureExtractor: {e}")
            sys.exit(1)

        # Initialize webcam
        try:
            self.cap = cv2.VideoCapture(camera_index)
            if not self.cap.isOpened():
                raise RuntimeError(f"Cannot open camera with index {camera_index}")

            # Set camera properties for better performance
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_FPS, 30)

            print(f"✓ Camera initialized (index: {camera_index})")
        except Exception as e:
            print(f"✗ Failed to initialize camera: {e}")
            sys.exit(1)

        # Application settings
        self.window_name = "Hand Detection - Gesture Drone Control"
        self.show_fps = True
        self.show_debug = True
        self.frame_count = 0
        self.fps = 0

        # Create screenshots directory if it doesn't exist
        self.screenshot_dir = "screenshots"
        os.makedirs(self.screenshot_dir, exist_ok=True)

        print("✓ Application initialized successfully")
        print("\nControls:")
        print("  - Press 'q' to quit")
        print("  - Press 's' to save screenshot")
        print("  - Press 'd' to toggle debug info")
        print("=" * 60)

    def draw_info_panel(self, frame, results, fps):
        """
        Draw information panel on the frame with FPS and hand count.

        Args:
            frame (np.ndarray): The frame to draw on
            results: MediaPipe detection results
            fps (float): Current frames per second
        """
        h, w, _ = frame.shape

        # Create semi-transparent overlay for info panel
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (300, 120), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        # Draw FPS
        if self.show_fps:
            fps_text = f"FPS: {fps:.1f}"
            cv2.putText(
                frame,
                fps_text,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

        # Draw hand count
        hand_count = 0
        if results.multi_hand_landmarks:
            hand_count = len(results.multi_hand_landmarks)

        hand_text = f"Hands Detected: {hand_count}"
        color = (0, 255, 0) if hand_count > 0 else (0, 0, 255)
        cv2.putText(
            frame,
            hand_text,
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )

        # Draw status
        status_text = "Active" if hand_count > 0 else "Waiting..."
        cv2.putText(
            frame,
            status_text,
            (20, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2
        )

    def draw_palm_position(self, frame, palm_position):
        """
        Draw the palm position as a circle on the frame.

        Args:
            frame (np.ndarray): The frame to draw on
            palm_position (tuple): (x, y, z) normalized palm position
        """
        h, w, _ = frame.shape

        # Convert normalized coordinates to pixel coordinates
        palm_x = int(palm_position[0] * w)
        palm_y = int(palm_position[1] * h)

        # Draw palm center as a large circle
        cv2.circle(frame, (palm_x, palm_y), 15, (255, 0, 255), -1)  # Magenta filled circle
        cv2.circle(frame, (palm_x, palm_y), 18, (255, 255, 255), 2)  # White border

        # Draw label
        cv2.putText(
            frame,
            "Palm",
            (palm_x - 20, palm_y - 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2
        )

    def draw_finger_states(self, frame, finger_states, hand_index=0):
        """
        Draw finger state information on the frame.

        Args:
            frame (np.ndarray): The frame to draw on
            finger_states (dict): Dictionary of finger states
            hand_index (int): Index of the hand (for positioning)
        """
        h, w, _ = frame.shape

        # Position for finger state panel (right side of screen)
        panel_x = w - 200
        panel_y = 10 + (hand_index * 200)

        # Create semi-transparent overlay for finger state panel
        overlay = frame.copy()
        cv2.rectangle(overlay, (panel_x, panel_y), (w - 10, panel_y + 180), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        # Draw title
        cv2.putText(
            frame,
            f"Hand {hand_index + 1} Fingers",
            (panel_x + 10, panel_y + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 0),
            1
        )

        # Draw each finger state
        finger_names = ['thumb', 'index', 'middle', 'ring', 'pinky']
        for i, finger_name in enumerate(finger_names):
            state = finger_states.get(finger_name, False)
            color = (0, 255, 0) if state else (0, 0, 255)  # Green if extended, red if bent
            state_text = "Extended" if state else "Bent"

            y_pos = panel_y + 50 + (i * 25)

            # Draw finger name
            cv2.putText(
                frame,
                f"{finger_name.capitalize()}:",
                (panel_x + 10, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                1
            )

            # Draw state
            cv2.putText(
                frame,
                state_text,
                (panel_x + 80, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                color,
                1
            )

    def save_screenshot(self, frame):
        """
        Save the current frame as a screenshot.

        Args:
            frame (np.ndarray): The frame to save
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(self.screenshot_dir, f"hand_detection_{timestamp}.png")

        try:
            cv2.imwrite(filename, frame)
            print(f"✓ Screenshot saved: {filename}")
        except Exception as e:
            print(f"✗ Failed to save screenshot: {e}")

    def run(self):
        """
        Main application loop for hand detection.

        This method runs the main loop that:
        1. Captures frames from the webcam
        2. Detects hands using HandDetector
        3. Draws landmarks and information on the frame
        4. Displays the processed frame
        5. Handles user input
        """
        print("\nStarting hand detection...")
        print("Show your hand(s) to the camera")

        # Variables for FPS calculation
        prev_time = cv2.getTickCount()

        try:
            while True:
                # Read frame from webcam
                success, frame = self.cap.read()

                if not success:
                    print("✗ Failed to read frame from camera")
                    break

                # Flip frame horizontally for mirror effect (more intuitive)
                frame = cv2.flip(frame, 1)

                # Detect hands and draw landmarks
                try:
                    frame, results = self.detector.detect_hands(frame, draw=True)
                except Exception as e:
                    print(f"✗ Error during hand detection: {e}")
                    results = None

                # Calculate FPS
                current_time = cv2.getTickCount()
                time_diff = (current_time - prev_time) / cv2.getTickFrequency()
                self.fps = 1.0 / time_diff if time_diff > 0 else 0
                prev_time = current_time

                # Draw information panel
                if self.show_debug and results:
                    self.draw_info_panel(frame, results, self.fps)

                # Display additional hand information and extract features
                if results and results.multi_hand_landmarks:
                    for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                        # Get handedness (Left/Right)
                        if results.multi_handedness and idx < len(results.multi_handedness):
                            handedness = results.multi_handedness[idx].classification[0].label
                            confidence = results.multi_handedness[idx].classification[0].score

                            # Get landmarks for feature extraction
                            landmarks = self.detector.get_hand_landmarks(results, idx)
                            if landmarks:
                                try:
                                    # Extract features using FeatureExtractor
                                    features = self.feature_extractor.extract_features(landmarks)

                                    # Draw palm position on frame
                                    palm_position = features['palm_position']
                                    self.draw_palm_position(frame, palm_position)

                                    # Draw finger states panel
                                    finger_states = features['finger_states']
                                    self.draw_finger_states(frame, finger_states, idx)

                                    # Print finger states to console (when debug is on)
                                    if self.show_debug and self.frame_count % 30 == 0:  # Print every 30 frames
                                        print(f"\n--- Hand {idx + 1} ({handedness}) ---")
                                        print(f"Finger States:")
                                        for finger, state in finger_states.items():
                                            state_str = "Extended" if state else "Bent"
                                            print(f"  {finger.capitalize()}: {state_str}")
                                        print(f"Palm Position: ({palm_position[0]:.3f}, {palm_position[1]:.3f}, {palm_position[2]:.3f})")

                                        # Print hand orientation
                                        orientation = features['hand_orientation']
                                        print(f"Hand Orientation:")
                                        print(f"  Pitch: {orientation['pitch']:.1f}°")
                                        print(f"  Yaw: {orientation['yaw']:.1f}°")
                                        print(f"  Roll: {orientation['roll']:.1f}°")

                                except Exception as e:
                                    print(f"✗ Error extracting features: {e}")

                                # Display number of landmarks detected
                                if self.show_debug:
                                    debug_text = f"Hand {idx + 1} ({handedness}): {len(landmarks)} landmarks"
                                    y_pos = 150 + (idx * 30)
                                    cv2.putText(
                                        frame,
                                        debug_text,
                                        (20, y_pos),
                                        cv2.FONT_HERSHEY_SIMPLEX,
                                        0.5,
                                        (255, 255, 255),
                                        1
                                    )

                # Display the frame
                cv2.imshow(self.window_name, frame)

                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF

                if key == ord('q'):
                    print("\nQuitting application...")
                    break
                elif key == ord('s'):
                    self.save_screenshot(frame)
                elif key == ord('d'):
                    self.show_debug = not self.show_debug
                    status = "enabled" if self.show_debug else "disabled"
                    print(f"Debug info {status}")

                self.frame_count += 1

        except KeyboardInterrupt:
            print("\n\nInterrupted by user")

        except Exception as e:
            print(f"\n✗ Unexpected error: {e}")

        finally:
            self.cleanup()

    def cleanup(self):
        """
        Clean up resources before exiting.

        Releases the webcam and closes all OpenCV windows.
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
        print("Application terminated successfully")


def main():
    """
    Main entry point for the application.

    Parses command-line arguments and starts the hand detection application.
    """
    # Configuration
    CAMERA_INDEX = 0
    MAX_HANDS = 2
    DETECTION_CONFIDENCE = 0.7
    TRACKING_CONFIDENCE = 0.7

    # Create and run the application
    try:
        app = HandDetectionApp(
            camera_index=CAMERA_INDEX,
            max_hands=MAX_HANDS,
            detection_confidence=DETECTION_CONFIDENCE,
            tracking_confidence=TRACKING_CONFIDENCE
        )
        app.run()

    except Exception as e:
        print(f"\n✗ Fatal error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
