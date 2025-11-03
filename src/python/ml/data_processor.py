"""
Data Processing Module for Gesture Classification

This module provides dataset loading, preprocessing, and PyTorch DataLoader
creation for training gesture recognition models.

Author: Gesture Drone Control System
Date: 2025-11-02
"""

import os
import json
import numpy as np
from typing import Tuple, Dict, List, Optional
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset, DataLoader


class GestureDataset(Dataset):
    """
    PyTorch Dataset for gesture recognition.

    This dataset loads gesture samples from JSON files and provides
    (features, label) pairs for model training.

    Attributes:
        samples (List[Dict]): List of loaded sample dictionaries
        feature_dim (int): Dimension of feature vectors (63 = 21 landmarks × 3)
    """

    def __init__(self, samples: List[Dict]):
        """
        Initialize the GestureDataset.

        Args:
            samples (List[Dict]): List of sample dictionaries loaded from JSON files
        """
        self.samples = samples
        self.feature_dim = 63  # 21 landmarks × 3 coordinates (x, y, z)

    def __len__(self) -> int:
        """
        Get the number of samples in the dataset.

        Returns:
            int: Number of samples
        """
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Get a single sample from the dataset.

        Args:
            idx (int): Index of the sample

        Returns:
            Tuple[torch.Tensor, int]: (features, label) pair
                - features: Tensor of shape (63,) containing flattened landmarks
                - label: Integer gesture class (0-8)
        """
        sample = self.samples[idx]

        # Extract normalized landmarks (21 points × 3 coordinates)
        normalized_landmarks = sample['features']['normalized_landmarks']

        # Flatten landmarks to 1D feature vector
        features = np.array(normalized_landmarks).flatten().astype(np.float32)

        # Get gesture label
        label = sample['gesture_id']

        # Convert to PyTorch tensors
        features_tensor = torch.from_numpy(features)
        label_tensor = torch.tensor(label, dtype=torch.long)

        return features_tensor, label_tensor


class DataProcessor:
    """
    Data processor for loading and splitting gesture dataset.

    This class handles loading JSON samples, creating train/val/test splits,
    and creating PyTorch DataLoaders for model training.

    Attributes:
        data_dir (str): Directory containing raw gesture data
        all_samples (List[Dict]): All loaded samples
        train_samples (List[Dict]): Training samples
        val_samples (List[Dict]): Validation samples
        test_samples (List[Dict]): Test samples
    """

    def __init__(self, data_dir: str = "data/raw"):
        """
        Initialize the DataProcessor.

        Args:
            data_dir (str): Directory containing raw gesture JSON files
        """
        self.data_dir = data_dir
        self.all_samples = []
        self.train_samples = []
        self.val_samples = []
        self.test_samples = []

        print(f"DataProcessor initialized with data_dir: {data_dir}")

    def load_all_data(self) -> List[Dict]:
        """
        Load all gesture samples from JSON files in data directory.

        Returns:
            List[Dict]: List of all loaded samples

        Raises:
            FileNotFoundError: If data directory doesn't exist
        """
        if not os.path.exists(self.data_dir):
            raise FileNotFoundError(f"Data directory not found: {self.data_dir}")

        print(f"\nLoading data from: {self.data_dir}")
        self.all_samples = []

        # Gesture class names
        gesture_names = [
            "idle", "takeoff", "land", "up", "down",
            "left", "right", "forward", "backward"
        ]

        # Load samples for each gesture class
        for gesture_id, gesture_name in enumerate(gesture_names):
            gesture_dir = os.path.join(self.data_dir, gesture_name)

            if not os.path.exists(gesture_dir):
                print(f"  Warning: Directory not found for gesture '{gesture_name}'")
                continue

            # Count samples for this gesture
            gesture_samples = []

            for filename in os.listdir(gesture_dir):
                if filename.endswith('.json'):
                    filepath = os.path.join(gesture_dir, filename)

                    try:
                        with open(filepath, 'r') as f:
                            sample = json.load(f)
                            gesture_samples.append(sample)
                    except Exception as e:
                        print(f"  Warning: Could not load {filepath}: {e}")

            self.all_samples.extend(gesture_samples)
            print(f"  [{gesture_id}] {gesture_name}: {len(gesture_samples)} samples")

        print(f"\nTotal samples loaded: {len(self.all_samples)}")

        if len(self.all_samples) == 0:
            raise ValueError("No samples loaded! Please collect data first.")

        return self.all_samples

    def create_datasets(
        self,
        test_size: float = 0.15,
        val_size: float = 0.15,
        random_state: int = 42
    ) -> Tuple[GestureDataset, GestureDataset, GestureDataset]:
        """
        Create train/validation/test dataset splits.

        Args:
            test_size (float): Proportion of data for test set (default: 0.15)
            val_size (float): Proportion of training data for validation (default: 0.15)
            random_state (int): Random seed for reproducibility (default: 42)

        Returns:
            Tuple[GestureDataset, GestureDataset, GestureDataset]:
                (train_dataset, val_dataset, test_dataset)

        Raises:
            ValueError: If no samples have been loaded
        """
        if len(self.all_samples) == 0:
            raise ValueError("No samples loaded! Call load_all_data() first.")

        print(f"\nCreating dataset splits...")
        print(f"  Test size: {test_size:.1%}")
        print(f"  Validation size: {val_size:.1%}")

        # Extract labels for stratified splitting
        labels = [sample['gesture_id'] for sample in self.all_samples]

        # First split: separate test set
        train_val_samples, test_samples, train_val_labels, test_labels = train_test_split(
            self.all_samples,
            labels,
            test_size=test_size,
            random_state=random_state,
            stratify=labels
        )

        # Second split: separate validation from training
        train_samples, val_samples, train_labels, val_labels = train_test_split(
            train_val_samples,
            train_val_labels,
            test_size=val_size,
            random_state=random_state,
            stratify=train_val_labels
        )

        # Store splits
        self.train_samples = train_samples
        self.val_samples = val_samples
        self.test_samples = test_samples

        # Create PyTorch datasets
        train_dataset = GestureDataset(train_samples)
        val_dataset = GestureDataset(val_samples)
        test_dataset = GestureDataset(test_samples)

        print(f"\nDataset split complete:")
        print(f"  Training samples: {len(train_dataset)}")
        print(f"  Validation samples: {len(val_dataset)}")
        print(f"  Test samples: {len(test_dataset)}")

        # Print class distribution
        self._print_class_distribution(train_labels, "Training")
        self._print_class_distribution(val_labels, "Validation")
        self._print_class_distribution(test_labels, "Test")

        return train_dataset, val_dataset, test_dataset

    def create_dataloaders(
        self,
        train_dataset: GestureDataset,
        val_dataset: GestureDataset,
        test_dataset: GestureDataset,
        batch_size: int = 32,
        num_workers: int = 0
    ) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """
        Create PyTorch DataLoaders for train/val/test sets.

        Args:
            train_dataset (GestureDataset): Training dataset
            val_dataset (GestureDataset): Validation dataset
            test_dataset (GestureDataset): Test dataset
            batch_size (int): Batch size for DataLoaders (default: 32)
            num_workers (int): Number of worker processes (default: 0)

        Returns:
            Tuple[DataLoader, DataLoader, DataLoader]:
                (train_loader, val_loader, test_loader)
        """
        print(f"\nCreating DataLoaders with batch_size={batch_size}")

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )

        print(f"  Training batches: {len(train_loader)}")
        print(f"  Validation batches: {len(val_loader)}")
        print(f"  Test batches: {len(test_loader)}")

        return train_loader, val_loader, test_loader

    def _print_class_distribution(self, labels: List[int], split_name: str):
        """
        Print the distribution of classes in a dataset split.

        Args:
            labels (List[int]): List of labels
            split_name (str): Name of the split (e.g., "Training")
        """
        gesture_names = [
            "idle", "takeoff", "land", "up", "down",
            "left", "right", "forward", "backward"
        ]

        print(f"\n  {split_name} class distribution:")
        for i in range(9):
            count = labels.count(i)
            percentage = (count / len(labels)) * 100 if len(labels) > 0 else 0
            print(f"    [{i}] {gesture_names[i]}: {count} ({percentage:.1f}%)")

    def get_dataset_statistics(self) -> Dict:
        """
        Get statistics about the loaded dataset.

        Returns:
            Dict: Dictionary containing dataset statistics
        """
        if len(self.all_samples) == 0:
            return {"error": "No samples loaded"}

        labels = [sample['gesture_id'] for sample in self.all_samples]

        stats = {
            "total_samples": len(self.all_samples),
            "num_classes": 9,
            "samples_per_class": {
                i: labels.count(i) for i in range(9)
            },
            "train_samples": len(self.train_samples),
            "val_samples": len(self.val_samples),
            "test_samples": len(self.test_samples),
            "feature_dimension": 63
        }

        return stats


# Example usage
if __name__ == "__main__":
    """
    Example usage of DataProcessor and GestureDataset.
    """
    print("DataProcessor module loaded successfully")
    print("\nExample usage:")

    try:
        # Create processor
        processor = DataProcessor(data_dir="data/raw")

        # Load all data
        samples = processor.load_all_data()

        # Create datasets
        train_dataset, val_dataset, test_dataset = processor.create_datasets(
            test_size=0.15,
            val_size=0.15
        )

        # Create dataloaders
        train_loader, val_loader, test_loader = processor.create_dataloaders(
            train_dataset, val_dataset, test_dataset,
            batch_size=32
        )

        # Get statistics
        stats = processor.get_dataset_statistics()
        print(f"\nDataset Statistics:")
        for key, value in stats.items():
            print(f"  {key}: {value}")

        # Test dataset iteration
        print("\nTesting dataset iteration:")
        features, label = train_dataset[0]
        print(f"  Feature shape: {features.shape}")
        print(f"  Label: {label}")

    except Exception as e:
        print(f"Example error: {e}")
        print("This is expected if no data has been collected yet.")
