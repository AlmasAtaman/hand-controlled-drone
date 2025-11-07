"""
Simulator Package for Gesture-Controlled Drone System

This package contains modules for simulating drone physics and behavior
using PyBullet for safe testing of gesture control systems.

Modules:
    drone_sim: DroneSimulator class for 3D physics-based drone simulation

Author: Gesture Drone Control System
Date: 2025-11-07
"""

from .drone_sim import DroneSimulator

__all__ = ['DroneSimulator']
__version__ = '1.0.0'
