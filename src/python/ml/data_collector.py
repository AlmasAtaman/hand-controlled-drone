"""
DataCollector Module for Gesture Training Data Collection

This module provides functionality for collecting and storing gesture training data
for machine learning model training. It saves feature vectors extracted from hand
landmarks along with their corresponding gesture labels.

Author: Gesture Drone Control System
Date: 2025-11-02
"""

import os
import json
import time
from datetime import datetime
from typing import Dict, Optional, List
import numpy as np


class DataCollector:
    """
    A class for collecting and managing gesture training data.

    This class handles the collection, storage, and organization of gesture
    training samples. Each sample consists of extracted features from hand
    landmarks and a corresponding gesture label.

    Gesture Classes (0-8):
        0: idle - Relaxed hand, no specific gesture
        1: takeoff - Palm up, all fingers extended (open hand facing up)
        2: land - Palm down, all fingers extended (open hand facing down)
        3: up - Index finger pointing up
        4: down - Index finger pointing down
        5: left - Thumb pointing left (hand tilted left)
        6: right - Thumb pointing right (hand tilted right)
        7: forward - Palm pushing forward (hand facing forward)
        8: backward - Palm pulling back (hand facing towards user)

    Attributes:
        output_dir (str): Directory path where training data is saved
        gesture_names (dict): Mapping of gesture IDs to human-readable names
        gesture_descriptions (dict): Detailed descriptions of each gesture
        collection_counts (dict): Count of samples collected for each gesture
    """

    # Gesture class definitions
    GESTURE_CLASSES = {
        0: "idle",
        1: "takeoff",
        2: "land",
        3: "up",
        4: "down",
        5: "left",
        6: "right",
        7: "forward",
        8: "backward"
    }

    GESTURE_DESCRIPTIONS = {
        0: "Relaxed hand, no specific gesture",
        1: "Palm up, all fingers extended",
        2: "Palm down, all fingers extended",
        3: "Index finger pointing up",
        4: "Index finger pointing down",
        5: "Thumb pointing left",
        6: "Thumb pointing right",
        7: "Palm pushing forward",
        8: "Palm pulling back"
    }

    def __init__(self, output_dir: str = "data/raw"):
        """
        Initialize the DataCollector.

        Args:
            output_dir (str): Directory path where training data will be saved
                             (default: "data/raw")

        Raises:
            OSError: If the output directory cannot be created
        """
        self.output_dir = output_dir
        self.gesture_names = self.GESTURE_CLASSES.copy()
        self.gesture_descriptions = self.GESTURE_DESCRIPTIONS.copy()

        # Initialize collection counts for each gesture
        self.collection_counts = {gesture_id: 0 for gesture_id in self.gesture_names.keys()}

        # Create output directory if it doesn't exist
        try:
            os.makedirs(self.output_dir, exist_ok=True)
            print(f"DataCollector initialized")
            print(f"Output directory: {os.path.abspath(self.output_dir)}")
        except OSError as e:
            raise OSError(f"Failed to create output directory: {e}")

        # Load existing collection counts
        self._load_collection_counts()

        # Create metadata file if it doesn't exist
        self._create_metadata_file()

    def _load_collection_counts(self):
        """
        Load existing sample counts from the output directory.

        This method scans the output directory to count existing samples
        for each gesture class.
        """
        try:
            for gesture_id in self.gesture_names.keys():
                gesture_name = self.gesture_names[gesture_id]
                gesture_dir = os.path.join(self.output_dir, gesture_name)

                if os.path.exists(gesture_dir):
                    # Count JSON files in the gesture directory
                    json_files = [f for f in os.listdir(gesture_dir) if f.endswith('.json')]
                    self.collection_counts[gesture_id] = len(json_files)
                    print(f"  Loaded {len(json_files)} existing samples for gesture '{gesture_name}'")

        except Exception as e:
            print(f"Warning: Error loading collection counts: {e}")

    def _create_metadata_file(self):
        """
        Create a metadata file describing the gesture classes and dataset.

        This file serves as documentation for the dataset.
        """
        metadata_path = os.path.join(self.output_dir, "dataset_metadata.json")

        if not os.path.exists(metadata_path):
            metadata = {
                "dataset_name": "Gesture Drone Control Dataset",
                "created_at": datetime.now().isoformat(),
                "num_classes": len(self.gesture_names),
                "gesture_classes": {
                    str(gesture_id): {
                        "name": name,
                        "description": self.gesture_descriptions[gesture_id]
                    }
                    for gesture_id, name in self.gesture_names.items()
                },
                "feature_description": {
                    "palm_position": "3D coordinates (x, y, z) of palm center",
                    "finger_states": "Binary states (extended/bent) for 5 fingers",
                    "hand_orientation": "Pitch, yaw, roll angles in degrees",
                    "normalized_landmarks": "21 landmarks normalized relative to wrist",
                    "hand_size": "Estimated hand size for scaling",
                    "finger_tips": "3D positions of all fingertips",
                    "wrist_position": "3D coordinates of wrist"
                }
            }

            try:
                with open(metadata_path, 'w') as f:
                    json.dump(metadata, f, indent=4)
                print(f"✓ Created metadata file: {metadata_path}")
            except Exception as e:
                print(f"Warning: Could not create metadata file: {e}")

    def save_sample(
        self,
        features: Dict,
        gesture_id: int,
        hand_type: str = "Right"
    ) -> Optional[str]:
        """
        Save a training sample with features and gesture label.

        Args:
            features (Dict): Dictionary of extracted features from FeatureExtractor
            gesture_id (int): Gesture class ID (0-8)
            hand_type (str): Type of hand detected ("Left" or "Right")

        Returns:
            Optional[str]: Path to the saved file, or None if save failed

        Raises:
            ValueError: If gesture_id is invalid
        """
        # Validate gesture ID
        if gesture_id not in self.gesture_names:
            raise ValueError(f"Invalid gesture_id: {gesture_id}. Must be 0-8.")

        # Get gesture name
        gesture_name = self.gesture_names[gesture_id]

        # Create gesture-specific directory
        gesture_dir = os.path.join(self.output_dir, gesture_name)
        os.makedirs(gesture_dir, exist_ok=True)

        # Generate unique filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"{gesture_name}_{timestamp}.json"
        filepath = os.path.join(gesture_dir, filename)

        # Prepare sample data
        sample_data = {
            "timestamp": datetime.now().isoformat(),
            "gesture_id": gesture_id,
            "gesture_name": gesture_name,
            "hand_type": hand_type,
            "features": self._serialize_features(features)
        }

        # Save to JSON file
        try:
            with open(filepath, 'w') as f:
                json.dump(sample_data, f, indent=2)

            # Update collection count
            self.collection_counts[gesture_id] += 1

            return filepath

        except Exception as e:
            print(f"✗ Error saving sample: {e}")
            return None

    def _serialize_features(self, features: Dict) -> Dict:
        """
        Convert features to JSON-serializable format.

        This method handles numpy arrays, booleans, and other non-serializable types.

        Args:
            features (Dict): Dictionary of features from FeatureExtractor

        Returns:
            Dict: JSON-serializable dictionary
        """
        serialized = {}

        for key, value in features.items():
            if isinstance(value, np.ndarray):
                # Convert numpy arrays to lists
                serialized[key] = value.tolist()
            elif isinstance(value, (bool, np.bool_)):
                # Convert booleans (Python and numpy) to int for JSON compatibility
                serialized[key] = int(value)
            elif isinstance(value, tuple):
                # Convert tuples to lists
                serialized[key] = list(value)
            elif isinstance(value, dict):
                # Recursively serialize nested dictionaries
                serialized[key] = self._serialize_features(value)
            elif isinstance(value, list):
                # Handle lists that might contain tuples, numpy arrays, or booleans
                serialized[key] = [
                    int(item) if isinstance(item, (bool, np.bool_)) else
                    list(item) if isinstance(item, (tuple, np.ndarray)) else
                    item
                    for item in value
                ]
            else:
                # Keep as is (int, float, str, None)
                serialized[key] = value

        return serialized

    def get_collection_status(self) -> Dict[int, int]:
        """
        Get the current collection status (sample count per gesture).

        Returns:
            Dict[int, int]: Dictionary mapping gesture IDs to sample counts
        """
        return self.collection_counts.copy()

    def get_gesture_info(self, gesture_id: int) -> Optional[Dict[str, str]]:
        """
        Get information about a specific gesture.

        Args:
            gesture_id (int): Gesture class ID (0-8)

        Returns:
            Optional[Dict[str, str]]: Dictionary with gesture info, or None if invalid
        """
        if gesture_id not in self.gesture_names:
            return None

        return {
            "id": gesture_id,
            "name": self.gesture_names[gesture_id],
            "description": self.gesture_descriptions[gesture_id],
            "samples_collected": self.collection_counts[gesture_id]
        }

    def print_collection_status(self):
        """
        Print a formatted collection status report to the console.
        """
        print("\n" + "=" * 60)
        print("Gesture Data Collection Status")
        print("=" * 60)

        total_samples = sum(self.collection_counts.values())

        for gesture_id in sorted(self.gesture_names.keys()):
            gesture_name = self.gesture_names[gesture_id]
            count = self.collection_counts[gesture_id]
            description = self.gesture_descriptions[gesture_id]

            print(f"\n[{gesture_id}] {gesture_name.upper()}")
            print(f"    Description: {description}")
            print(f"    Samples: {count}")

        print("\n" + "-" * 60)
        print(f"Total samples collected: {total_samples}")
        print("=" * 60 + "\n")

    def load_dataset(self) -> List[Dict]:
        """
        Load all collected samples from the output directory.

        Returns:
            List[Dict]: List of all sample dictionaries

        Note:
            This method is useful for loading the dataset for training.
        """
        all_samples = []

        try:
            for gesture_id, gesture_name in self.gesture_names.items():
                gesture_dir = os.path.join(self.output_dir, gesture_name)

                if not os.path.exists(gesture_dir):
                    continue

                # Load all JSON files from gesture directory
                for filename in os.listdir(gesture_dir):
                    if filename.endswith('.json'):
                        filepath = os.path.join(gesture_dir, filename)

                        try:
                            with open(filepath, 'r') as f:
                                sample = json.load(f)
                                all_samples.append(sample)
                        except Exception as e:
                            print(f"Warning: Could not load {filepath}: {e}")

            print(f"✓ Loaded {len(all_samples)} samples from dataset")
            return all_samples

        except Exception as e:
            print(f"✗ Error loading dataset: {e}")
            return []

    def clear_gesture_data(self, gesture_id: int) -> bool:
        """
        Clear all collected samples for a specific gesture.

        Args:
            gesture_id (int): Gesture class ID to clear

        Returns:
            bool: True if successful, False otherwise

        Warning:
            This operation is irreversible!
        """
        if gesture_id not in self.gesture_names:
            print(f"Invalid gesture_id: {gesture_id}")
            return False

        gesture_name = self.gesture_names[gesture_id]
        gesture_dir = os.path.join(self.output_dir, gesture_name)

        if not os.path.exists(gesture_dir):
            print(f"No data found for gesture '{gesture_name}'")
            return True

        try:
            # Delete all JSON files in the gesture directory
            deleted_count = 0
            for filename in os.listdir(gesture_dir):
                if filename.endswith('.json'):
                    filepath = os.path.join(gesture_dir, filename)
                    os.remove(filepath)
                    deleted_count += 1

            # Update collection count
            self.collection_counts[gesture_id] = 0

            print(f"✓ Cleared {deleted_count} samples for gesture '{gesture_name}'")
            return True

        except Exception as e:
            print(f"✗ Error clearing gesture data: {e}")
            return False

    def export_summary(self, output_path: Optional[str] = None) -> str:
        """
        Export a summary of the dataset to a JSON file.

        Args:
            output_path (Optional[str]): Path to save the summary. If None,
                                        saves to output_dir/summary.json

        Returns:
            str: Path to the saved summary file
        """
        if output_path is None:
            output_path = os.path.join(self.output_dir, "dataset_summary.json")

        summary = {
            "generated_at": datetime.now().isoformat(),
            "output_directory": os.path.abspath(self.output_dir),
            "total_samples": sum(self.collection_counts.values()),
            "num_classes": len(self.gesture_names),
            "samples_per_class": {
                self.gesture_names[gesture_id]: count
                for gesture_id, count in self.collection_counts.items()
            },
            "gesture_descriptions": self.gesture_descriptions
        }

        try:
            with open(output_path, 'w') as f:
                json.dump(summary, f, indent=4)
            print(f"✓ Exported summary to: {output_path}")
            return output_path
        except Exception as e:
            print(f"✗ Error exporting summary: {e}")
            return ""


# Example usage
if __name__ == "__main__":
    """
    Example usage and testing of DataCollector class.
    """
    print("DataCollector module loaded successfully")
    print("\nExample usage:")

    try:
        # Create collector instance
        collector = DataCollector(output_dir="data/raw")

        # Print available gestures
        print("\nAvailable gestures:")
        for gesture_id in range(9):
            info = collector.get_gesture_info(gesture_id)
            if info:
                print(f"  [{info['id']}] {info['name']}: {info['description']}")

        # Print collection status
        collector.print_collection_status()

        print("\nTo use this class:")
        print("1. Extract features using FeatureExtractor")
        print("2. Call save_sample(features, gesture_id)")
        print("3. Use get_collection_status() to track progress")

    except Exception as e:
        print(f"Example error: {e}")
