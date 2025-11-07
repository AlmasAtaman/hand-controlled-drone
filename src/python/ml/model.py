"""
Neural Network Model for Gesture Classification

This module provides a PyTorch neural network model for classifying
hand gestures from extracted landmark features.

Author: Gesture Drone Control System
Date: 2025-11-02
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
from typing import Optional, Tuple


class GestureNet(nn.Module):
    """
    Neural network for gesture classification.

    This network takes flattened hand landmark features (63 dimensions) and
    classifies them into one of 9 gesture classes.

    Architecture:
        - Input: 63 features (21 landmarks × 3 coordinates)
        - Hidden Layer 1: Linear(63 → 128) + BatchNorm + ReLU + Dropout(0.3)
        - Hidden Layer 2: Linear(128 → 64) + BatchNorm + ReLU + Dropout(0.3)
        - Output Layer: Linear(64 → 9)

    Attributes:
        fc1 (nn.Linear): First fully connected layer
        bn1 (nn.BatchNorm1d): Batch normalization for first layer
        dropout1 (nn.Dropout): Dropout for first layer
        fc2 (nn.Linear): Second fully connected layer
        bn2 (nn.BatchNorm1d): Batch normalization for second layer
        dropout2 (nn.Dropout): Dropout for second layer
        fc3 (nn.Linear): Output layer
    """

    def __init__(
        self,
        input_dim: int = 63,
        hidden_dim1: int = 128,
        hidden_dim2: int = 64,
        num_classes: int = 9,
        dropout_rate: float = 0.3
    ):
        """
        Initialize the GestureNet model.

        Args:
            input_dim (int): Input feature dimension (default: 63)
            hidden_dim1 (int): First hidden layer dimension (default: 128)
            hidden_dim2 (int): Second hidden layer dimension (default: 64)
            num_classes (int): Number of output classes (default: 9)
            dropout_rate (float): Dropout probability (default: 0.3)
        """
        super(GestureNet, self).__init__()

        self.input_dim = input_dim
        self.hidden_dim1 = hidden_dim1
        self.hidden_dim2 = hidden_dim2
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate

        # First hidden layer
        self.fc1 = nn.Linear(input_dim, hidden_dim1)
        self.bn1 = nn.BatchNorm1d(hidden_dim1)
        self.dropout1 = nn.Dropout(dropout_rate)

        # Second hidden layer
        self.fc2 = nn.Linear(hidden_dim1, hidden_dim2)
        self.bn2 = nn.BatchNorm1d(hidden_dim2)
        self.dropout2 = nn.Dropout(dropout_rate)

        # Output layer
        self.fc3 = nn.Linear(hidden_dim2, num_classes)

        # Initialize weights
        self._initialize_weights()

        print(f"GestureNet initialized:")
        print(f"  Input dim: {input_dim}")
        print(f"  Hidden layers: {hidden_dim1} -> {hidden_dim2}")
        print(f"  Output classes: {num_classes}")
        print(f"  Dropout rate: {dropout_rate}")
        print(f"  Total parameters: {self.count_parameters():,}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, 63)

        Returns:
            torch.Tensor: Output logits of shape (batch_size, 9)
        """
        # First hidden layer
        x = self.fc1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout1(x)

        # Second hidden layer
        x = self.fc2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.dropout2(x)

        # Output layer (no activation, raw logits)
        x = self.fc3(x)

        return x

    def _initialize_weights(self):
        """
        Initialize network weights using Xavier/Kaiming initialization.
        """
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def count_parameters(self) -> int:
        """
        Count the number of trainable parameters in the model.

        Returns:
            int: Number of trainable parameters
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def save(
        self,
        filepath: str,
        epoch: Optional[int] = None,
        optimizer_state: Optional[dict] = None,
        metrics: Optional[dict] = None
    ):
        """
        Save the model to a file.

        Args:
            filepath (str): Path to save the model
            epoch (Optional[int]): Current epoch number
            optimizer_state (Optional[dict]): Optimizer state dict
            metrics (Optional[dict]): Training metrics to save

        Raises:
            OSError: If the file cannot be saved
        """
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        # Prepare checkpoint
        checkpoint = {
            'model_state_dict': self.state_dict(),
            'model_config': {
                'input_dim': self.input_dim,
                'hidden_dim1': self.hidden_dim1,
                'hidden_dim2': self.hidden_dim2,
                'num_classes': self.num_classes,
                'dropout_rate': self.dropout_rate
            }
        }

        # Add optional information
        if epoch is not None:
            checkpoint['epoch'] = epoch

        if optimizer_state is not None:
            checkpoint['optimizer_state_dict'] = optimizer_state

        if metrics is not None:
            checkpoint['metrics'] = metrics

        # Save checkpoint
        try:
            torch.save(checkpoint, filepath)
            print(f"✓ Model saved to: {filepath}")
        except Exception as e:
            raise OSError(f"Failed to save model: {e}")

    @classmethod
    def load(
        cls,
        filepath: str,
        device: Optional[torch.device] = None
    ) -> 'GestureNet':
        """
        Load a model from a file.

        Args:
            filepath (str): Path to the saved model
            device (Optional[torch.device]): Device to load the model on

        Returns:
            GestureNet: Loaded model

        Raises:
            FileNotFoundError: If the file doesn't exist
            RuntimeError: If the model cannot be loaded
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")

        try:
            # Load checkpoint
            if device is None:
                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

            checkpoint = torch.load(filepath, map_location=device)

            # Create model with saved configuration
            model_config = checkpoint['model_config']
            model = cls(
                input_dim=model_config['input_dim'],
                hidden_dim1=model_config['hidden_dim1'],
                hidden_dim2=model_config['hidden_dim2'],
                num_classes=model_config['num_classes'],
                dropout_rate=model_config['dropout_rate']
            )

            # Load weights
            model.load_state_dict(checkpoint['model_state_dict'])
            model.to(device)

            print(f"✓ Model loaded from: {filepath}")

            # Print additional info if available
            if 'epoch' in checkpoint:
                print(f"  Trained for {checkpoint['epoch']} epochs")

            if 'metrics' in checkpoint:
                metrics = checkpoint['metrics']
                if 'val_accuracy' in metrics:
                    print(f"  Validation accuracy: {metrics['val_accuracy']:.2f}%")

            return model

        except Exception as e:
            raise RuntimeError(f"Failed to load model: {e}")

    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Make predictions on input data.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, 63) or (63,)

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: (predicted_classes, probabilities)
                - predicted_classes: Tensor of predicted class indices
                - probabilities: Tensor of class probabilities
        """
        self.eval()  # Set to evaluation mode

        with torch.no_grad():
            # Add batch dimension if needed
            if x.dim() == 1:
                x = x.unsqueeze(0)

            # Forward pass
            logits = self.forward(x)

            # Get probabilities and predictions
            probabilities = F.softmax(logits, dim=1)
            predicted_classes = torch.argmax(probabilities, dim=1)

        return predicted_classes, probabilities

    def get_gesture_name(self, class_idx: int) -> str:
        """
        Get the gesture name for a class index.

        Args:
            class_idx (int): Class index (0-8)

        Returns:
            str: Gesture name
        """
        gesture_names = [
            "idle", "takeoff", "land", "up", "down",
            "left", "right", "forward", "backward"
        ]

        if 0 <= class_idx < len(gesture_names):
            return gesture_names[class_idx]
        else:
            return "unknown"


# Example usage
if __name__ == "__main__":
    """
    Example usage and testing of GestureNet model.
    """
    print("GestureNet module loaded successfully")
    print("\nExample usage:")

    # Create model
    model = GestureNet()

    # Print model architecture
    print("\nModel Architecture:")
    print(model)

    # Test forward pass
    print("\nTesting forward pass:")
    batch_size = 4
    input_features = torch.randn(batch_size, 63)
    output = model(input_features)
    print(f"  Input shape: {input_features.shape}")
    print(f"  Output shape: {output.shape}")

    # Test prediction
    print("\nTesting prediction:")
    predicted_classes, probabilities = model.predict(input_features)
    print(f"  Predicted classes: {predicted_classes}")
    print(f"  Probabilities shape: {probabilities.shape}")

    for i in range(batch_size):
        class_idx = predicted_classes[i].item()
        gesture_name = model.get_gesture_name(class_idx)
        confidence = probabilities[i, class_idx].item() * 100
        print(f"  Sample {i}: {gesture_name} (confidence: {confidence:.1f}%)")

    # Test save/load
    print("\nTesting save/load:")
    test_path = "models/test_model.pth"
    model.save(test_path, epoch=10, metrics={'val_accuracy': 95.5})

    # Load model
    loaded_model = GestureNet.load(test_path)
    print("  Model loaded successfully!")

    # Cleanup test file
    if os.path.exists(test_path):
        os.remove(test_path)
        print("  Test file cleaned up")
