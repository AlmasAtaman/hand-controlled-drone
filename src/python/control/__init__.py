"""
Control Package for Gesture-Controlled Drone System

This package contains modules for translating gestures into drone control
commands with safety features and command management.

Modules:
    command_mapper: CommandMapper class for gesture-to-command translation

Author: Gesture Drone Control System
Date: 2025-11-07
"""

from .command_mapper import CommandMapper

__all__ = ['CommandMapper']
__version__ = '1.0.0'
