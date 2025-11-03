"""
Machine Learning Package for Gesture-Controlled Drone System

This package contains modules for machine learning-based gesture recognition,
including data collection, model training, and inference.

Modules:
    data_collector: DataCollector class for collecting gesture training data
    data_processor: DataProcessor and GestureDataset for data loading
    model: GestureNet neural network for gesture classification
    trainer: Trainer class for model training and evaluation

Author: Gesture Drone Control System
Date: 2025-11-02
"""

from .data_collector import DataCollector
from .data_processor import DataProcessor, GestureDataset
from .model import GestureNet
from .trainer import Trainer

__all__ = ['DataCollector', 'DataProcessor', 'GestureDataset', 'GestureNet', 'Trainer']
__version__ = '1.0.0'
