"""
FeatureExtractor Module for Hand Gesture Analysis

This module provides feature extraction from MediaPipe hand landmarks for
gesture recognition and drone control. It processes raw landmark data to
extract meaningful features like finger states, palm position, and hand orientation.

Author: Gesture Drone Control System
Date: 2025-11-02
"""

import numpy as np
import math
from typing import List, Tuple, Dict, Optional


class FeatureExtractor:
    """
    A class for extracting features from MediaPipe hand landmarks.

    This class processes the 21 hand landmarks provided by MediaPipe to extract
    useful features for gesture recognition, including finger states, palm position,
    hand orientation, and normalized coordinates.

    MediaPipe Hand Landmarks (21 points):
        WRIST = 0

        THUMB:
        THUMB_CMC = 1
        THUMB_MCP = 2
        THUMB_IP = 3
        THUMB_TIP = 4

        INDEX FINGER:
        INDEX_FINGER_MCP = 5
        INDEX_FINGER_PIP = 6
        INDEX_FINGER_DIP = 7
        INDEX_FINGER_TIP = 8

        MIDDLE FINGER:
        MIDDLE_FINGER_MCP = 9
        MIDDLE_FINGER_PIP = 10
        MIDDLE_FINGER_DIP = 11
        MIDDLE_FINGER_TIP = 12

        RING FINGER:
        RING_FINGER_MCP = 13
        RING_FINGER_PIP = 14
        RING_FINGER_DIP = 15
        RING_FINGER_TIP = 16

        PINKY:
        PINKY_MCP = 17
        PINKY_PIP = 18
        PINKY_DIP = 19
        PINKY_TIP = 20

    Attributes:
        WRIST (int): Wrist landmark index
        THUMB_TIP (int): Thumb tip landmark index
        INDEX_TIP (int): Index finger tip landmark index
        MIDDLE_TIP (int): Middle finger tip landmark index
        RING_TIP (int): Ring finger tip landmark index
        PINKY_TIP (int): Pinky finger tip landmark index
    """

    # MediaPipe landmark indices
    WRIST = 0

    # Thumb landmarks
    THUMB_CMC = 1
    THUMB_MCP = 2
    THUMB_IP = 3
    THUMB_TIP = 4

    # Index finger landmarks
    INDEX_FINGER_MCP = 5
    INDEX_FINGER_PIP = 6
    INDEX_FINGER_DIP = 7
    INDEX_FINGER_TIP = 8

    # Middle finger landmarks
    MIDDLE_FINGER_MCP = 9
    MIDDLE_FINGER_PIP = 10
    MIDDLE_FINGER_DIP = 11
    MIDDLE_FINGER_TIP = 12

    # Ring finger landmarks
    RING_FINGER_MCP = 13
    RING_FINGER_PIP = 14
    RING_FINGER_DIP = 15
    RING_FINGER_TIP = 16

    # Pinky landmarks
    PINKY_MCP = 17
    PINKY_PIP = 18
    PINKY_DIP = 19
    PINKY_TIP = 20

    def __init__(self, finger_extension_threshold: float = 0.6):
        """
        Initialize the FeatureExtractor.

        Args:
            finger_extension_threshold (float): Threshold ratio for determining if
                                               a finger is extended (default: 0.6)
        """
        self.finger_extension_threshold = finger_extension_threshold

        # Define finger landmark chains for each finger
        # Each chain goes from MCP (knuckle) through joints to tip
        self.finger_chains = {
            'thumb': [self.THUMB_CMC, self.THUMB_MCP, self.THUMB_IP, self.THUMB_TIP],
            'index': [self.INDEX_FINGER_MCP, self.INDEX_FINGER_PIP,
                     self.INDEX_FINGER_DIP, self.INDEX_FINGER_TIP],
            'middle': [self.MIDDLE_FINGER_MCP, self.MIDDLE_FINGER_PIP,
                      self.MIDDLE_FINGER_DIP, self.MIDDLE_FINGER_TIP],
            'ring': [self.RING_FINGER_MCP, self.RING_FINGER_PIP,
                    self.RING_FINGER_DIP, self.RING_FINGER_TIP],
            'pinky': [self.PINKY_MCP, self.PINKY_PIP,
                     self.PINKY_DIP, self.PINKY_TIP]
        }

        print(f"FeatureExtractor initialized with threshold={finger_extension_threshold}")

    def extract_features(
        self,
        landmarks: List[Tuple[float, float, float]]
    ) -> Dict[str, any]:
        """
        Extract all features from hand landmarks.

        This is the main method that orchestrates feature extraction from
        MediaPipe hand landmarks.

        Args:
            landmarks (List[Tuple[float, float, float]]): List of 21 landmarks,
                each as (x, y, z) tuple. Coordinates are normalized [0.0, 1.0]

        Returns:
            Dict[str, any]: Dictionary containing extracted features:
                - 'palm_position': (x, y, z) tuple of palm center
                - 'finger_states': dict with finger names and their states (True=extended)
                - 'hand_orientation': dict with pitch and yaw in degrees
                - 'normalized_landmarks': list of normalized landmark positions
                - 'hand_size': estimated hand size for scaling
                - 'finger_tips': dict with fingertip positions
                - 'wrist_position': (x, y, z) tuple of wrist position

        Raises:
            ValueError: If landmarks list is invalid or doesn't contain 21 points

        Example:
            >>> extractor = FeatureExtractor()
            >>> features = extractor.extract_features(hand_landmarks)
            >>> print(features['finger_states'])
            {'thumb': True, 'index': True, 'middle': False, 'ring': False, 'pinky': False}
        """
        # Validate input
        if not landmarks or len(landmarks) != 21:
            raise ValueError(f"Expected 21 landmarks, got {len(landmarks) if landmarks else 0}")

        # Convert to numpy array for easier computation
        landmarks_np = np.array(landmarks)

        # Extract all features
        features = {
            'palm_position': self.calculate_palm_position(landmarks_np),
            'finger_states': self.calculate_finger_states(landmarks_np),
            'hand_orientation': self.calculate_hand_orientation(landmarks_np),
            'normalized_landmarks': self.normalize_landmarks(landmarks_np),
            'hand_size': self.calculate_hand_size(landmarks_np),
            'finger_tips': self.get_finger_tips(landmarks_np),
            'wrist_position': tuple(landmarks_np[self.WRIST])
        }

        return features

    def calculate_palm_position(
        self,
        landmarks: np.ndarray
    ) -> Tuple[float, float, float]:
        """
        Calculate the center position of the palm.

        The palm center is computed as the average of key palm landmarks:
        wrist, and the MCP (knuckle) joints of all fingers.

        Args:
            landmarks (np.ndarray): Array of 21 landmarks

        Returns:
            Tuple[float, float, float]: (x, y, z) coordinates of palm center
        """
        # Use wrist and all MCP joints to define palm center
        palm_landmarks = [
            self.WRIST,
            self.INDEX_FINGER_MCP,
            self.MIDDLE_FINGER_MCP,
            self.RING_FINGER_MCP,
            self.PINKY_MCP
        ]

        # Calculate average position
        palm_points = landmarks[palm_landmarks]
        palm_center = np.mean(palm_points, axis=0)

        return tuple(palm_center)

    def calculate_finger_states(
        self,
        landmarks: np.ndarray
    ) -> Dict[str, bool]:
        """
        Determine whether each finger is extended or bent.

        A finger is considered extended if the distance from its tip to the wrist
        is greater than a threshold ratio of the hand size.

        Args:
            landmarks (np.ndarray): Array of 21 landmarks

        Returns:
            Dict[str, bool]: Dictionary with finger names as keys and
                           boolean states as values (True=extended, False=bent)
        """
        finger_states = {}
        wrist = landmarks[self.WRIST]
        hand_size = self.calculate_hand_size(landmarks)

        for finger_name, chain in self.finger_chains.items():
            # Get the tip and base of the finger
            tip_idx = chain[-1]  # Last point in chain is the tip
            base_idx = chain[0]  # First point is the base (MCP or CMC)

            tip = landmarks[tip_idx]
            base = landmarks[base_idx]

            # For thumb, use different logic due to its unique movement
            if finger_name == 'thumb':
                is_extended = self._is_thumb_extended(landmarks)
            else:
                # For other fingers, check if tip is far from wrist
                # compared to the base distance
                tip_to_wrist_dist = self._euclidean_distance_3d(tip, wrist)
                base_to_wrist_dist = self._euclidean_distance_3d(base, wrist)

                # Finger is extended if tip is significantly farther from wrist than base
                extension_ratio = tip_to_wrist_dist / (base_to_wrist_dist + 1e-6)
                is_extended = extension_ratio > self.finger_extension_threshold

            finger_states[finger_name] = is_extended

        return finger_states

    def _is_thumb_extended(self, landmarks: np.ndarray) -> bool:
        """
        Special logic for determining if thumb is extended.

        The thumb moves differently from other fingers (abduction vs flexion),
        so we use the angle and distance from the index finger's MCP.

        Args:
            landmarks (np.ndarray): Array of 21 landmarks

        Returns:
            bool: True if thumb is extended, False otherwise
        """
        thumb_tip = landmarks[self.THUMB_TIP]
        thumb_mcp = landmarks[self.THUMB_MCP]
        index_mcp = landmarks[self.INDEX_FINGER_MCP]
        wrist = landmarks[self.WRIST]

        # Calculate distance from thumb tip to index MCP
        tip_to_index = self._euclidean_distance_3d(thumb_tip, index_mcp)

        # Calculate distance from thumb MCP to index MCP (base distance)
        mcp_to_index = self._euclidean_distance_3d(thumb_mcp, index_mcp)

        # Thumb is extended if tip is far from index finger base
        # Also check if thumb tip is farther from wrist than thumb MCP
        tip_to_wrist = self._euclidean_distance_3d(thumb_tip, wrist)
        mcp_to_wrist = self._euclidean_distance_3d(thumb_mcp, wrist)

        is_extended = (tip_to_index > mcp_to_index * 0.8) and (tip_to_wrist > mcp_to_wrist)

        return is_extended

    def calculate_hand_orientation(
        self,
        landmarks: np.ndarray
    ) -> Dict[str, float]:
        """
        Calculate hand orientation in terms of pitch and yaw angles.

        Pitch: Rotation around the x-axis (tilting forward/backward)
        Yaw: Rotation around the y-axis (tilting left/right)

        Args:
            landmarks (np.ndarray): Array of 21 landmarks

        Returns:
            Dict[str, float]: Dictionary with 'pitch' and 'yaw' in degrees
        """
        # Use wrist and middle finger MCP to define hand plane
        wrist = landmarks[self.WRIST]
        middle_mcp = landmarks[self.MIDDLE_FINGER_MCP]
        index_mcp = landmarks[self.INDEX_FINGER_MCP]
        pinky_mcp = landmarks[self.PINKY_MCP]

        # Calculate vectors
        # Forward vector: from wrist to middle finger MCP
        forward_vector = middle_mcp - wrist

        # Right vector: from pinky MCP to index MCP
        right_vector = index_mcp - pinky_mcp

        # Calculate pitch (tilt forward/backward)
        # Pitch is the angle of forward vector relative to horizontal plane
        horizontal_dist = math.sqrt(forward_vector[0]**2 + forward_vector[1]**2)
        pitch = math.degrees(math.atan2(forward_vector[2], horizontal_dist))

        # Calculate yaw (tilt left/right)
        # Yaw is the angle of right vector relative to horizontal plane
        yaw = math.degrees(math.atan2(right_vector[2],
                                      math.sqrt(right_vector[0]**2 + right_vector[1]**2)))

        # Calculate roll (rotation around forward axis) using right vector
        roll = math.degrees(math.atan2(right_vector[1], right_vector[0]))

        return {
            'pitch': pitch,
            'yaw': yaw,
            'roll': roll
        }

    def normalize_landmarks(
        self,
        landmarks: np.ndarray
    ) -> List[Tuple[float, float, float]]:
        """
        Normalize landmarks relative to wrist position and hand size.

        This makes the features invariant to hand position and size, which is
        useful for gesture recognition.

        Args:
            landmarks (np.ndarray): Array of 21 landmarks

        Returns:
            List[Tuple[float, float, float]]: List of normalized landmarks
        """
        # Get wrist position as origin
        wrist = landmarks[self.WRIST]

        # Calculate hand size for scaling
        hand_size = self.calculate_hand_size(landmarks)

        # Normalize: translate to wrist origin and scale by hand size
        normalized = []
        for landmark in landmarks:
            # Translate to wrist origin
            translated = landmark - wrist

            # Scale by hand size
            if hand_size > 0:
                scaled = translated / hand_size
            else:
                scaled = translated

            normalized.append(tuple(scaled))

        return normalized

    def calculate_hand_size(self, landmarks: np.ndarray) -> float:
        """
        Calculate an estimate of the hand size.

        Hand size is estimated as the distance from wrist to middle finger MCP,
        which represents the palm length.

        Args:
            landmarks (np.ndarray): Array of 21 landmarks

        Returns:
            float: Estimated hand size (palm length)
        """
        wrist = landmarks[self.WRIST]
        middle_mcp = landmarks[self.MIDDLE_FINGER_MCP]

        # Calculate Euclidean distance
        hand_size = self._euclidean_distance_3d(wrist, middle_mcp)

        return hand_size

    def get_finger_tips(
        self,
        landmarks: np.ndarray
    ) -> Dict[str, Tuple[float, float, float]]:
        """
        Extract positions of all fingertips.

        Args:
            landmarks (np.ndarray): Array of 21 landmarks

        Returns:
            Dict[str, Tuple[float, float, float]]: Dictionary mapping finger names
                                                   to their tip positions
        """
        finger_tips = {
            'thumb': tuple(landmarks[self.THUMB_TIP]),
            'index': tuple(landmarks[self.INDEX_FINGER_TIP]),
            'middle': tuple(landmarks[self.MIDDLE_FINGER_TIP]),
            'ring': tuple(landmarks[self.RING_FINGER_TIP]),
            'pinky': tuple(landmarks[self.PINKY_TIP])
        }

        return finger_tips

    def get_finger_distances(
        self,
        landmarks: np.ndarray
    ) -> Dict[str, float]:
        """
        Calculate distances of each fingertip from the wrist.

        Args:
            landmarks (np.ndarray): Array of 21 landmarks

        Returns:
            Dict[str, float]: Dictionary mapping finger names to their distances
        """
        wrist = landmarks[self.WRIST]
        finger_tips = self.get_finger_tips(landmarks)

        distances = {}
        for finger_name, tip_pos in finger_tips.items():
            distance = self._euclidean_distance_3d(np.array(tip_pos), wrist)
            distances[finger_name] = distance

        return distances

    def calculate_pinch_distance(
        self,
        landmarks: np.ndarray,
        finger1: str = 'thumb',
        finger2: str = 'index'
    ) -> float:
        """
        Calculate distance between two fingertips (useful for pinch gestures).

        Args:
            landmarks (np.ndarray): Array of 21 landmarks
            finger1 (str): Name of first finger (default: 'thumb')
            finger2 (str): Name of second finger (default: 'index')

        Returns:
            float: Distance between the two fingertips

        Raises:
            ValueError: If invalid finger names are provided
        """
        valid_fingers = ['thumb', 'index', 'middle', 'ring', 'pinky']
        if finger1 not in valid_fingers or finger2 not in valid_fingers:
            raise ValueError(f"Finger names must be one of {valid_fingers}")

        finger_tips = self.get_finger_tips(landmarks)
        tip1 = np.array(finger_tips[finger1])
        tip2 = np.array(finger_tips[finger2])

        distance = self._euclidean_distance_3d(tip1, tip2)

        return distance

    @staticmethod
    def _euclidean_distance_3d(
        point1: np.ndarray,
        point2: np.ndarray
    ) -> float:
        """
        Calculate 3D Euclidean distance between two points.

        Args:
            point1 (np.ndarray): First point (x, y, z)
            point2 (np.ndarray): Second point (x, y, z)

        Returns:
            float: Euclidean distance
        """
        return np.sqrt(np.sum((point1 - point2) ** 2))

    @staticmethod
    def _euclidean_distance_2d(
        point1: np.ndarray,
        point2: np.ndarray
    ) -> float:
        """
        Calculate 2D Euclidean distance between two points (ignoring z).

        Args:
            point1 (np.ndarray): First point (x, y, z)
            point2 (np.ndarray): Second point (x, y, z)

        Returns:
            float: 2D Euclidean distance
        """
        return np.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)


# Example usage
if __name__ == "__main__":
    """
    Example usage and testing of FeatureExtractor class.
    """
    print("FeatureExtractor module loaded successfully")
    print("\nExample usage:")

    # Create sample landmarks (21 points with x, y, z coordinates)
    # This is just example data - real data comes from MediaPipe
    sample_landmarks = [
        (0.5, 0.5, 0.0),  # WRIST
        # ... (remaining 20 landmarks would be here)
    ] + [(0.0, 0.0, 0.0)] * 20  # Placeholder landmarks

    try:
        extractor = FeatureExtractor()
        print("✓ FeatureExtractor instance created")
        print("\nTo use this class:")
        print("1. Get landmarks from HandDetector")
        print("2. Call extract_features(landmarks)")
        print("3. Access features dictionary for gesture recognition")
    except Exception as e:
        print(f"Example error: {e}")
