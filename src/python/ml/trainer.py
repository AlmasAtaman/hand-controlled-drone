"""
Model Trainer Module for Gesture Classification

This module provides a trainer class for training the gesture recognition model
with progress tracking, validation, and model checkpointing.

Author: Gesture Drone Control System
Date: 2025-11-02
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import os
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm


class Trainer:
    """
    Trainer class for training gesture classification models.

    This class handles the complete training pipeline including:
    - Training epochs with progress bars
    - Validation
    - Model checkpointing
    - Metrics tracking and visualization

    Attributes:
        model (nn.Module): The neural network model
        train_loader (DataLoader): DataLoader for training data
        val_loader (DataLoader): DataLoader for validation data
        device (torch.device): Device to train on (CPU or CUDA)
        optimizer (optim.Optimizer): Optimizer for training
        criterion (nn.Module): Loss function
        history (Dict): Training history (losses and accuracies)
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: Optional[torch.device] = None,
        learning_rate: float = 0.001,
        weight_decay: float = 1e-5
    ):
        """
        Initialize the Trainer.

        Args:
            model (nn.Module): The neural network model to train
            train_loader (DataLoader): DataLoader for training data
            val_loader (DataLoader): DataLoader for validation data
            device (Optional[torch.device]): Device to train on (default: auto-detect)
            learning_rate (float): Learning rate for optimizer (default: 0.001)
            weight_decay (float): L2 regularization weight (default: 1e-5)
        """
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device

        print(f"Trainer initialized on device: {self.device}")

        # Move model to device
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader

        # Initialize optimizer (Adam with weight decay)
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        # Loss function (CrossEntropyLoss for multi-class classification)
        self.criterion = nn.CrossEntropyLoss()

        # Training history
        self.history = {
            'train_loss': [],
            'train_accuracy': [],
            'val_loss': [],
            'val_accuracy': []
        }

        # Best model tracking
        self.best_val_accuracy = 0.0
        self.best_epoch = 0

        print(f"  Optimizer: Adam (lr={learning_rate}, weight_decay={weight_decay})")
        print(f"  Loss function: CrossEntropyLoss")

    def train_epoch(self) -> Tuple[float, float]:
        """
        Train the model for one epoch.

        Returns:
            Tuple[float, float]: (average_loss, accuracy)
        """
        self.model.train()  # Set model to training mode

        running_loss = 0.0
        correct = 0
        total = 0

        # Progress bar
        pbar = tqdm(self.train_loader, desc="Training", leave=False)

        for features, labels in pbar:
            # Move data to device
            features = features.to(self.device)
            labels = labels.to(self.device)

            # Zero gradients
            self.optimizer.zero_grad()

            # Forward pass
            outputs = self.model(features)
            loss = self.criterion(outputs, labels)

            # Backward pass and optimization
            loss.backward()
            self.optimizer.step()

            # Track metrics
            running_loss += loss.item() * features.size(0)

            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100 * correct / total:.2f}%'
            })

        # Calculate epoch metrics
        epoch_loss = running_loss / total
        epoch_accuracy = 100.0 * correct / total

        return epoch_loss, epoch_accuracy

    def validate(self) -> Tuple[float, float]:
        """
        Validate the model on validation set.

        Returns:
            Tuple[float, float]: (average_loss, accuracy)
        """
        self.model.eval()  # Set model to evaluation mode

        running_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc="Validating", leave=False)

            for features, labels in pbar:
                # Move data to device
                features = features.to(self.device)
                labels = labels.to(self.device)

                # Forward pass
                outputs = self.model(features)
                loss = self.criterion(outputs, labels)

                # Track metrics
                running_loss += loss.item() * features.size(0)

                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

                # Update progress bar
                pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'acc': f'{100 * correct / total:.2f}%'
                })

        # Calculate validation metrics
        val_loss = running_loss / total
        val_accuracy = 100.0 * correct / total

        return val_loss, val_accuracy

    def train(
        self,
        epochs: int,
        save_path: str = "models/gesture_classifier.pth",
        save_best_only: bool = True,
        early_stopping_patience: Optional[int] = None
    ) -> Dict[str, List[float]]:
        """
        Train the model for multiple epochs.

        Args:
            epochs (int): Number of epochs to train
            save_path (str): Path to save the best model (default: models/gesture_classifier.pth)
            save_best_only (bool): Only save model when validation accuracy improves
            early_stopping_patience (Optional[int]): Stop if no improvement after N epochs

        Returns:
            Dict[str, List[float]]: Training history
        """
        print("\n" + "=" * 70)
        print("Starting Training")
        print("=" * 70)
        print(f"Epochs: {epochs}")
        print(f"Training samples: {len(self.train_loader.dataset)}")
        print(f"Validation samples: {len(self.val_loader.dataset)}")
        print(f"Save path: {save_path}")
        print("=" * 70 + "\n")

        # Early stopping counter
        epochs_no_improve = 0

        for epoch in range(1, epochs + 1):
            print(f"\nEpoch {epoch}/{epochs}")
            print("-" * 70)

            # Train for one epoch
            train_loss, train_accuracy = self.train_epoch()

            # Validate
            val_loss, val_accuracy = self.validate()

            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['train_accuracy'].append(train_accuracy)
            self.history['val_loss'].append(val_loss)
            self.history['val_accuracy'].append(val_accuracy)

            # Print epoch summary
            print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_accuracy:.2f}%")
            print(f"Val Loss:   {val_loss:.4f} | Val Acc:   {val_accuracy:.2f}%")

            # Check if this is the best model
            improved = val_accuracy > self.best_val_accuracy

            if improved:
                self.best_val_accuracy = val_accuracy
                self.best_epoch = epoch
                epochs_no_improve = 0

                if save_best_only:
                    # Save the best model
                    self.model.save(
                        filepath=save_path,
                        epoch=epoch,
                        optimizer_state=self.optimizer.state_dict(),
                        metrics={
                            'train_loss': train_loss,
                            'train_accuracy': train_accuracy,
                            'val_loss': val_loss,
                            'val_accuracy': val_accuracy
                        }
                    )
                    print(f"✓ New best model saved (Val Acc: {val_accuracy:.2f}%)")
            else:
                epochs_no_improve += 1
                print(f"  No improvement for {epochs_no_improve} epoch(s)")

            # Early stopping check
            if early_stopping_patience is not None and epochs_no_improve >= early_stopping_patience:
                print(f"\nEarly stopping triggered after {epoch} epochs")
                print(f"Best validation accuracy: {self.best_val_accuracy:.2f}% at epoch {self.best_epoch}")
                break

        # Training complete
        print("\n" + "=" * 70)
        print("Training Complete!")
        print("=" * 70)
        print(f"Best validation accuracy: {self.best_val_accuracy:.2f}% at epoch {self.best_epoch}")
        print(f"Final train accuracy: {train_accuracy:.2f}%")
        print(f"Final val accuracy: {val_accuracy:.2f}%")

        # Save final model if not using save_best_only
        if not save_best_only:
            final_path = save_path.replace('.pth', '_final.pth')
            self.model.save(
                filepath=final_path,
                epoch=epoch,
                optimizer_state=self.optimizer.state_dict(),
                metrics={
                    'train_loss': train_loss,
                    'train_accuracy': train_accuracy,
                    'val_loss': val_loss,
                    'val_accuracy': val_accuracy
                }
            )
            print(f"✓ Final model saved to: {final_path}")

        # Plot training curves
        self.plot_training_curves(save_path.replace('.pth', '_training_curves.png'))

        return self.history

    def plot_training_curves(self, save_path: Optional[str] = None):
        """
        Plot training and validation curves.

        Args:
            save_path (Optional[str]): Path to save the plot (default: display only)
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        epochs_range = range(1, len(self.history['train_loss']) + 1)

        # Plot loss
        ax1.plot(epochs_range, self.history['train_loss'], 'b-', label='Train Loss', linewidth=2)
        ax1.plot(epochs_range, self.history['val_loss'], 'r-', label='Val Loss', linewidth=2)
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Loss', fontsize=12)
        ax1.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)

        # Plot accuracy
        ax2.plot(epochs_range, self.history['train_accuracy'], 'b-', label='Train Accuracy', linewidth=2)
        ax2.plot(epochs_range, self.history['val_accuracy'], 'r-', label='Val Accuracy', linewidth=2)
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('Accuracy (%)', fontsize=12)
        ax2.set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)

        # Mark best epoch
        best_epoch_idx = self.best_epoch - 1
        if best_epoch_idx < len(self.history['val_accuracy']):
            ax2.plot(self.best_epoch, self.history['val_accuracy'][best_epoch_idx],
                    'g*', markersize=15, label=f'Best (Epoch {self.best_epoch})')
            ax2.legend(fontsize=10)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Training curves saved to: {save_path}")
        else:
            plt.show()

        plt.close()

    def evaluate(
        self,
        test_loader: DataLoader,
        class_names: Optional[List[str]] = None
    ) -> Dict:
        """
        Evaluate the model on test set.

        Args:
            test_loader (DataLoader): DataLoader for test data
            class_names (Optional[List[str]]): Names of classes for confusion matrix

        Returns:
            Dict: Evaluation metrics
        """
        print("\n" + "=" * 70)
        print("Evaluating on Test Set")
        print("=" * 70)

        self.model.eval()

        all_predictions = []
        all_labels = []
        running_loss = 0.0

        with torch.no_grad():
            pbar = tqdm(test_loader, desc="Testing")

            for features, labels in pbar:
                features = features.to(self.device)
                labels = labels.to(self.device)

                # Forward pass
                outputs = self.model(features)
                loss = self.criterion(outputs, labels)

                running_loss += loss.item() * features.size(0)

                # Get predictions
                _, predicted = torch.max(outputs.data, 1)

                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        # Calculate metrics
        test_loss = running_loss / len(test_loader.dataset)
        correct = sum([1 for p, l in zip(all_predictions, all_labels) if p == l])
        test_accuracy = 100.0 * correct / len(all_labels)

        print(f"\nTest Loss: {test_loss:.4f}")
        print(f"Test Accuracy: {test_accuracy:.2f}%")
        print(f"Correct predictions: {correct}/{len(all_labels)}")

        # Per-class accuracy
        if class_names is None:
            class_names = [f"Class {i}" for i in range(9)]

        print("\nPer-class Accuracy:")
        for i, class_name in enumerate(class_names):
            class_correct = sum([1 for p, l in zip(all_predictions, all_labels) if p == l and l == i])
            class_total = sum([1 for l in all_labels if l == i])
            class_acc = 100.0 * class_correct / class_total if class_total > 0 else 0
            print(f"  [{i}] {class_name}: {class_acc:.2f}% ({class_correct}/{class_total})")

        return {
            'test_loss': test_loss,
            'test_accuracy': test_accuracy,
            'predictions': all_predictions,
            'labels': all_labels
        }


# Example usage
if __name__ == "__main__":
    """
    Example usage of Trainer class.
    """
    print("Trainer module loaded successfully")
    print("This module requires a trained model and data loaders to run examples.")
