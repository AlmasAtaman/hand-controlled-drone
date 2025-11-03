"""
Training Script for Gesture Classification Model

This script trains a neural network model for gesture recognition using
collected hand gesture data.

Usage:
    python scripts/train_model.py

Author: Gesture Drone Control System
Date: 2025-11-02
"""

import sys
import os
from datetime import datetime

# Add the src/python directory to the Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'python'))

import torch

try:
    from ml.data_processor import DataProcessor
    from ml.model import GestureNet
    from ml.trainer import Trainer
except ImportError as e:
    print(f"Error importing modules: {e}")
    print("Make sure all required modules are installed")
    sys.exit(1)


def main():
    """
    Main training function.
    """
    print("=" * 80)
    print(" " * 20 + "GESTURE CLASSIFICATION MODEL TRAINING")
    print("=" * 80)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # ========================================================================
    # Configuration
    # ========================================================================
    CONFIG = {
        'data_dir': 'data/raw',
        'model_save_path': 'models/gesture_classifier.pth',
        'batch_size': 32,
        'epochs': 100,
        'learning_rate': 0.001,
        'test_size': 0.15,
        'val_size': 0.15,
        'random_state': 42,
        'early_stopping_patience': 15
    }

    print("Configuration:")
    for key, value in CONFIG.items():
        print(f"  {key}: {value}")
    print()

    # ========================================================================
    # Step 1: Load and Process Data
    # ========================================================================
    print("=" * 80)
    print("STEP 1: Loading and Processing Data")
    print("=" * 80)

    try:
        # Create data processor
        processor = DataProcessor(data_dir=CONFIG['data_dir'])

        # Load all data
        samples = processor.load_all_data()

        if len(samples) == 0:
            print("\n✗ Error: No samples found!")
            print("Please collect training data first using: python scripts/collect_data.py")
            sys.exit(1)

        # Create datasets
        train_dataset, val_dataset, test_dataset = processor.create_datasets(
            test_size=CONFIG['test_size'],
            val_size=CONFIG['val_size'],
            random_state=CONFIG['random_state']
        )

        # Create dataloaders
        train_loader, val_loader, test_loader = processor.create_dataloaders(
            train_dataset,
            val_dataset,
            test_dataset,
            batch_size=CONFIG['batch_size'],
            num_workers=0  # Set to 0 for Windows compatibility
        )

        print("\n✓ Data loading complete!")

    except Exception as e:
        print(f"\n✗ Error loading data: {e}")
        sys.exit(1)

    # ========================================================================
    # Step 2: Create Model
    # ========================================================================
    print("\n" + "=" * 80)
    print("STEP 2: Creating Neural Network Model")
    print("=" * 80)

    try:
        # Detect device
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"\nUsing device: {device}")

        if device.type == 'cuda':
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

        # Create model
        model = GestureNet(
            input_dim=63,
            hidden_dim1=128,
            hidden_dim2=64,
            num_classes=9,
            dropout_rate=0.3
        )

        print("\n✓ Model created successfully!")

    except Exception as e:
        print(f"\n✗ Error creating model: {e}")
        sys.exit(1)

    # ========================================================================
    # Step 3: Train Model
    # ========================================================================
    print("\n" + "=" * 80)
    print("STEP 3: Training Model")
    print("=" * 80)

    try:
        # Create trainer
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            learning_rate=CONFIG['learning_rate']
        )

        # Train model
        history = trainer.train(
            epochs=CONFIG['epochs'],
            save_path=CONFIG['model_save_path'],
            save_best_only=True,
            early_stopping_patience=CONFIG['early_stopping_patience']
        )

        print("\n✓ Training complete!")

    except KeyboardInterrupt:
        print("\n\n✗ Training interrupted by user")
        sys.exit(1)

    except Exception as e:
        print(f"\n✗ Error during training: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # ========================================================================
    # Step 4: Evaluate on Test Set
    # ========================================================================
    print("\n" + "=" * 80)
    print("STEP 4: Evaluating on Test Set")
    print("=" * 80)

    try:
        # Load best model
        best_model = GestureNet.load(CONFIG['model_save_path'], device=device)

        # Create new trainer with best model for evaluation
        evaluator = Trainer(
            model=best_model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device
        )

        # Evaluate on test set
        gesture_names = [
            "idle", "takeoff", "land", "up", "down",
            "left", "right", "forward", "backward"
        ]

        test_results = evaluator.evaluate(test_loader, class_names=gesture_names)

        print("\n✓ Evaluation complete!")

    except Exception as e:
        print(f"\n✗ Error during evaluation: {e}")
        import traceback
        traceback.print_exc()

    # ========================================================================
    # Summary
    # ========================================================================
    print("\n" + "=" * 80)
    print("TRAINING SUMMARY")
    print("=" * 80)

    print(f"\nDataset:")
    print(f"  Total samples: {len(samples)}")
    print(f"  Training samples: {len(train_dataset)}")
    print(f"  Validation samples: {len(val_dataset)}")
    print(f"  Test samples: {len(test_dataset)}")

    print(f"\nModel:")
    print(f"  Architecture: GestureNet (63 → 128 → 64 → 9)")
    print(f"  Parameters: {model.count_parameters():,}")

    print(f"\nTraining:")
    print(f"  Epochs trained: {len(history['train_loss'])}")
    print(f"  Best epoch: {trainer.best_epoch}")
    print(f"  Best validation accuracy: {trainer.best_val_accuracy:.2f}%")

    if 'test_accuracy' in test_results:
        print(f"\nTest Set Performance:")
        print(f"  Test accuracy: {test_results['test_accuracy']:.2f}%")
        print(f"  Test loss: {test_results['test_loss']:.4f}")

    print(f"\nSaved Files:")
    print(f"  Model: {CONFIG['model_save_path']}")
    curves_path = CONFIG['model_save_path'].replace('.pth', '_training_curves.png')
    print(f"  Training curves: {curves_path}")

    print(f"\nEnd time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)

    print("\n✓ Training script completed successfully!")
    print("\nNext steps:")
    print("  1. Review training curves: check for overfitting/underfitting")
    print("  2. Test the model with real-time inference")
    print("  3. Collect more data if accuracy is low")
    print("  4. Tune hyperparameters if needed")


if __name__ == "__main__":
    main()
