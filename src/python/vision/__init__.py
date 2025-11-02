"""
Vision Package for Gesture-Controlled Drone System

This package contains modules for computer vision-based hand detection and
gesture recognition using MediaPipe and OpenCV.

Modules:
    hand_detector: HandDetector class for real-time hand detection and tracking
    feature_extractor: FeatureExtractor class for extracting features from hand landmarks

Author: Gesture Drone Control System
Date: 2025-11-02
"""

from .hand_detector import HandDetector
from .feature_extractor import FeatureExtractor

__all__ = ['HandDetector', 'FeatureExtractor']
__version__ = '1.0.0'
