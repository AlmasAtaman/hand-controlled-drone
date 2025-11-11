"""
Control Package for Gesture-Controlled Drone System

This package contains modules for translating gestures into drone control
commands with safety features and command management.

Modules:
    command_mapper: CommandMapper class for gesture-to-command translation
    cpp_safety: Python wrapper for C++ safety controller (optional)

Author: Gesture Drone Control System
Date: 2025-11-07
"""

from .command_mapper import CommandMapper

# C++ safety wrapper is optional (requires building C++ library)
try:
    from .cpp_safety import CppSafetyWrapper, CommandProcessor, SafetyController
    __all__ = ['CommandMapper', 'CppSafetyWrapper', 'CommandProcessor', 'SafetyController']
except (ImportError, FileNotFoundError, OSError):
    # C++ library not built yet - that's ok, Python-only mode
    __all__ = ['CommandMapper']

__version__ = '1.0.0'
