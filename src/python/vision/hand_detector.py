"""
HandDetector Module for Gesture-Controlled Drone System

This module provides a comprehensive hand detection system using MediaPipe Hands
for real-time gesture recognition and tracking. It processes video frames to detect
hand landmarks and provides methods for visualization.

Author: Gesture Drone Control System
Date: 2025-11-02
"""

import cv2
import mediapipe as mp
from typing import Optional, Tuple, List
import numpy as np


class HandDetector:
    """
    A class for detecting and tracking hands in video frames using MediaPipe Hands.

    This class provides real-time hand detection and landmark extraction capabilities
    for gesture-controlled applications. It supports detection of multiple hands and
    provides methods for drawing landmarks on frames.

    Attributes:
        mode (bool): Whether to treat input images as static images or video stream
        max_hands (int): Maximum number of hands to detect
        detection_confidence (float): Minimum confidence value ([0.0, 1.0]) for hand detection
        tracking_confidence (float): Minimum confidence value ([0.0, 1.0]) for hand tracking
        mp_hands: MediaPipe Hands solution object
        hands: MediaPipe Hands detector instance
        mp_draw: MediaPipe drawing utilities for visualization
        mp_drawing_styles: MediaPipe drawing styles for landmarks
    """

    def __init__(
        self,
        mode: bool = False,
        max_hands: int = 2,
        detection_confidence: float = 0.5,
        tracking_confidence: float = 0.5
    ):
        """
        Initialize the HandDetector with specified parameters.

        Args:
            mode (bool): If False, treats input images as a video stream (default).
                        If True, treats input images as static images.
            max_hands (int): Maximum number of hands to detect (default: 2)
            detection_confidence (float): Minimum confidence value ([0.0, 1.0]) for
                                         hand detection to be considered successful (default: 0.5)
            tracking_confidence (float): Minimum confidence value ([0.0, 1.0]) for
                                        hand landmarks to be considered tracked successfully (default: 0.5)

        Raises:
            ValueError: If confidence values are not between 0.0 and 1.0
            RuntimeError: If MediaPipe initialization fails
        """
        try:
            # Validate input parameters
            if not (0.0 <= detection_confidence <= 1.0):
                raise ValueError("detection_confidence must be between 0.0 and 1.0")
            if not (0.0 <= tracking_confidence <= 1.0):
                raise ValueError("tracking_confidence must be between 0.0 and 1.0")
            if max_hands < 1:
                raise ValueError("max_hands must be at least 1")

            # Store configuration parameters
            self.mode = mode
            self.max_hands = max_hands
            self.detection_confidence = detection_confidence
            self.tracking_confidence = tracking_confidence

            # Initialize MediaPipe Hands solution
            self.mp_hands = mp.solutions.hands

            # Create Hands detector instance with specified parameters
            self.hands = self.mp_hands.Hands(
                static_image_mode=self.mode,
                max_num_hands=self.max_hands,
                min_detection_confidence=self.detection_confidence,
                min_tracking_confidence=self.tracking_confidence
            )

            # Initialize MediaPipe drawing utilities for visualization
            self.mp_draw = mp.solutions.drawing_utils
            self.mp_drawing_styles = mp.solutions.drawing_styles

            print(f"HandDetector initialized successfully with max_hands={max_hands}, "
                  f"detection_confidence={detection_confidence}, tracking_confidence={tracking_confidence}")

        except Exception as e:
            raise RuntimeError(f"Failed to initialize HandDetector: {str(e)}")

    def detect_hands(
        self,
        frame: np.ndarray,
        draw: bool = False
    ) -> Tuple[np.ndarray, Optional[object]]:
        """
        Detect hands in the provided frame and optionally draw landmarks.

        This method processes the input frame to detect hands and extract landmarks.
        It converts the frame to RGB (required by MediaPipe), processes it, and
        optionally draws the detected landmarks on the frame.

        Args:
            frame (np.ndarray): Input BGR image frame from OpenCV
            draw (bool): If True, draws landmarks on the frame (default: False)

        Returns:
            Tuple[np.ndarray, Optional[object]]: A tuple containing:
                - frame (np.ndarray): The processed frame (with landmarks if draw=True)
                - results (Optional[object]): MediaPipe detection results containing
                  hand landmarks, or None if detection fails

        Raises:
            ValueError: If the input frame is invalid or empty
            RuntimeError: If hand detection processing fails

        Example:
            >>> detector = HandDetector()
            >>> frame, results = detector.detect_hands(image_frame, draw=True)
            >>> if results.multi_hand_landmarks:
            >>>     print(f"Detected {len(results.multi_hand_landmarks)} hand(s)")
        """
        try:
            # Validate input frame
            if frame is None or frame.size == 0:
                raise ValueError("Invalid input frame: frame is None or empty")

            # Convert BGR (OpenCV format) to RGB (MediaPipe format)
            # MediaPipe requires RGB format for processing
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Process the frame to detect hands
            # This returns hand landmarks and handedness information
            results = self.hands.process(frame_rgb)

            # Optionally draw landmarks on the frame
            if draw and results.multi_hand_landmarks:
                self.draw_landmarks(frame, results)

            return frame, results

        except cv2.error as e:
            raise ValueError(f"OpenCV error while processing frame: {str(e)}")
        except Exception as e:
            raise RuntimeError(f"Error during hand detection: {str(e)}")

    def draw_landmarks(
        self,
        frame: np.ndarray,
        results: object
    ) -> np.ndarray:
        """
        Draw hand landmarks and connections on the frame.

        This method visualizes detected hand landmarks by drawing points for each
        landmark and connections between them. It uses MediaPipe's drawing utilities
        with custom styles for better visualization.

        Args:
            frame (np.ndarray): Input BGR image frame to draw on
            results (object): MediaPipe detection results containing hand landmarks

        Returns:
            np.ndarray: Frame with drawn landmarks and connections

        Raises:
            ValueError: If frame or results are invalid
            RuntimeError: If drawing operation fails

        Note:
            This method modifies the input frame in-place and also returns it.
            Each hand is drawn with:
            - Landmarks (hand keypoints) with specific styling
            - Connections (lines between landmarks) showing hand structure
        """
        try:
            # Validate inputs
            if frame is None or frame.size == 0:
                raise ValueError("Invalid input frame: frame is None or empty")

            if results is None:
                raise ValueError("Invalid results: results is None")

            # Check if any hands were detected
            if results.multi_hand_landmarks:
                # Iterate through each detected hand
                for hand_idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                    # Draw landmarks (keypoints) and connections (skeleton)
                    # Uses MediaPipe's predefined hand connections for accurate visualization
                    self.mp_draw.draw_landmarks(
                        image=frame,
                        landmark_list=hand_landmarks,
                        connections=self.mp_hands.HAND_CONNECTIONS,
                        landmark_drawing_spec=self.mp_drawing_styles.get_default_hand_landmarks_style(),
                        connection_drawing_spec=self.mp_drawing_styles.get_default_hand_connections_style()
                    )

                    # Optionally, draw hand index for multiple hands
                    if self.max_hands > 1:
                        # Get handedness (Left/Right) if available
                        if results.multi_handedness and hand_idx < len(results.multi_handedness):
                            handedness = results.multi_handedness[hand_idx].classification[0].label

                            # Get position for text (using wrist landmark)
                            wrist = hand_landmarks.landmark[self.mp_hands.HandLandmark.WRIST]
                            h, w, _ = frame.shape
                            text_x, text_y = int(wrist.x * w), int(wrist.y * h)

                            # Draw handedness label
                            cv2.putText(
                                frame,
                                f"{handedness}",
                                (text_x - 30, text_y - 20),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.7,
                                (0, 255, 0),
                                2
                            )

            return frame

        except Exception as e:
            raise RuntimeError(f"Error while drawing landmarks: {str(e)}")

    def get_hand_landmarks(
        self,
        results: object,
        hand_index: int = 0
    ) -> Optional[List[Tuple[int, int, int]]]:
        """
        Extract landmark positions for a specific hand.

        This method extracts the (x, y, z) coordinates for all 21 landmarks
        of a detected hand. The coordinates are normalized to the frame dimensions.

        Args:
            results (object): MediaPipe detection results
            hand_index (int): Index of the hand to extract landmarks from (default: 0)

        Returns:
            Optional[List[Tuple[int, int, int]]]: List of 21 landmarks as (x, y, z) tuples,
                                                   or None if no hand detected

        Note:
            Each hand has 21 landmarks representing different parts:
            - WRIST (0)
            - THUMB_CMC (1) through THUMB_TIP (4)
            - INDEX_FINGER_MCP (5) through INDEX_FINGER_TIP (8)
            - MIDDLE_FINGER_MCP (9) through MIDDLE_FINGER_TIP (12)
            - RING_FINGER_MCP (13) through RING_FINGER_TIP (16)
            - PINKY_MCP (17) through PINKY_TIP (20)
        """
        try:
            if results.multi_hand_landmarks:
                if hand_index < len(results.multi_hand_landmarks):
                    hand_landmarks = results.multi_hand_landmarks[hand_index]
                    landmarks_list = []

                    # Extract each landmark's coordinates
                    for landmark in hand_landmarks.landmark:
                        landmarks_list.append((landmark.x, landmark.y, landmark.z))

                    return landmarks_list

            return None

        except Exception as e:
            print(f"Error extracting hand landmarks: {str(e)}")
            return None

    def __del__(self):
        """
        Cleanup method to release MediaPipe resources.

        This destructor ensures that MediaPipe resources are properly released
        when the HandDetector instance is destroyed.
        """
        try:
            if hasattr(self, 'hands'):
                self.hands.close()
                print("HandDetector resources released successfully")
        except Exception as e:
            print(f"Error during cleanup: {str(e)}")


# Example usage and testing
if __name__ == "__main__":
    """
    Example usage of HandDetector class.
    This demonstrates basic initialization and usage patterns.
    """
    print("HandDetector module loaded successfully")
    print("Import this module to use HandDetector class in your application")

    # Example initialization
    try:
        detector = HandDetector(
            mode=False,
            max_hands=2,
            detection_confidence=0.7,
            tracking_confidence=0.7
        )
        print("Example: HandDetector instance created successfully")
    except Exception as e:
        print(f"Example error: {e}")
