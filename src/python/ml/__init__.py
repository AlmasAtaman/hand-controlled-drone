"""
Machine Learning Package for Gesture-Controlled Drone System

This package contains modules for machine learning-based gesture recognition,
including data collection, model training, and inference.

Modules:
    data_collector: DataCollector class for collecting gesture training data

Author: Gesture Drone Control System
Date: 2025-11-02
"""

from .data_collector import DataCollector

__all__ = ['DataCollector']
__version__ = '1.0.0'
