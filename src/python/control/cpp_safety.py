"""
Python Wrapper for C++ Safety Controller

This module provides a Pythonic interface to the C++ safety controller library,
handling ctypes details and providing convenient access to command validation
and safety checks.

Author: Gesture Drone Control System
Date: 2025-11-07
"""

import ctypes
import os
import platform
from typing import Optional, Tuple


class CppSafetyWrapper:
    """
    Python wrapper for C++ safety controller library.

    This class loads the C++ shared library and provides convenient methods
    for command validation and safety checks.
    """

    def __init__(self, lib_path: Optional[str] = None):
        """
        Initialize the C++ safety wrapper.

        Args:
            lib_path (Optional[str]): Path to the C++ shared library.
                                     If None, will try to find it automatically.

        Raises:
            FileNotFoundError: If library cannot be found
            OSError: If library cannot be loaded
        """
        if lib_path is None:
            lib_path = self._find_library()

        if not os.path.exists(lib_path):
            raise FileNotFoundError(f"C++ library not found at: {lib_path}")

        try:
            self.lib = ctypes.CDLL(lib_path)
            self._setup_function_signatures()
            print(f"✓ C++ safety library loaded from: {lib_path}")
        except Exception as e:
            raise OSError(f"Failed to load C++ library: {e}")

    def _find_library(self) -> str:
        """
        Attempt to find the C++ library automatically.

        Returns:
            str: Path to the library

        Raises:
            FileNotFoundError: If library cannot be found
        """
        system = platform.system()
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__))
        )))

        search_paths = []

        if system == "Windows":
            search_paths = [
                os.path.join(base_dir, "build", "Release", "drone_control.dll"),
                os.path.join(base_dir, "build", "Debug", "drone_control.dll"),
                os.path.join(base_dir, "build", "libdrone_control.dll"),
            ]
        elif system == "Linux":
            search_paths = [
                os.path.join(base_dir, "build", "libdrone_control.so"),
            ]
        elif system == "Darwin":  # macOS
            search_paths = [
                os.path.join(base_dir, "build", "libdrone_control.dylib"),
            ]

        for path in search_paths:
            if os.path.exists(path):
                return path

        raise FileNotFoundError(
            f"Could not find C++ library. Searched:\n" +
            "\n".join(f"  - {p}" for p in search_paths) +
            "\n\nPlease build the C++ library first (see BUILD_CPP.md)"
        )

    def _setup_function_signatures(self):
        """
        Set up ctypes function signatures for C++ library functions.
        """
        # CommandProcessor functions
        self.lib.CommandProcessor_new.restype = ctypes.c_void_p

        self.lib.CommandProcessor_delete.argtypes = [ctypes.c_void_p]
        self.lib.CommandProcessor_delete.restype = None

        self.lib.CommandProcessor_validateCommand.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int
        ]
        self.lib.CommandProcessor_validateCommand.restype = ctypes.c_int

        self.lib.CommandProcessor_checkRateLimit.argtypes = [ctypes.c_void_p]
        self.lib.CommandProcessor_checkRateLimit.restype = ctypes.c_int

        self.lib.CommandProcessor_smoothValue.argtypes = [
            ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_float
        ]
        self.lib.CommandProcessor_smoothValue.restype = ctypes.c_float

        # SafetyController functions
        self.lib.SafetyController_new.restype = ctypes.c_void_p

        self.lib.SafetyController_newWithLimits.argtypes = [
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int
        ]
        self.lib.SafetyController_newWithLimits.restype = ctypes.c_void_p

        self.lib.SafetyController_delete.argtypes = [ctypes.c_void_p]
        self.lib.SafetyController_delete.restype = None

        self.lib.SafetyController_checkAltitude.argtypes = [
            ctypes.c_void_p, ctypes.c_float
        ]
        self.lib.SafetyController_checkAltitude.restype = ctypes.c_int

        self.lib.SafetyController_checkGeofence.argtypes = [
            ctypes.c_void_p,
            ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_float, ctypes.c_float, ctypes.c_float
        ]
        self.lib.SafetyController_checkGeofence.restype = ctypes.c_int

        self.lib.SafetyController_checkBattery.argtypes = [
            ctypes.c_void_p, ctypes.c_int
        ]
        self.lib.SafetyController_checkBattery.restype = ctypes.c_int

        self.lib.SafetyController_shouldAutoLand.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int
        ]
        self.lib.SafetyController_shouldAutoLand.restype = ctypes.c_int


class CommandProcessor:
    """
    Python wrapper for C++ CommandProcessor.

    Provides command validation, rate limiting, and value smoothing.
    """

    def __init__(self, wrapper: CppSafetyWrapper):
        """
        Initialize CommandProcessor.

        Args:
            wrapper (CppSafetyWrapper): C++ library wrapper
        """
        self.wrapper = wrapper
        self.ptr = wrapper.lib.CommandProcessor_new()

    def __del__(self):
        """Cleanup C++ object."""
        if hasattr(self, 'ptr') and self.ptr:
            self.wrapper.lib.CommandProcessor_delete(self.ptr)

    def validate_command(self, command: str, is_flying: bool) -> bool:
        """
        Validate a command based on flight state.

        Args:
            command (str): Command name
            is_flying (bool): Whether drone is currently flying

        Returns:
            bool: True if command is valid, False otherwise
        """
        result = self.wrapper.lib.CommandProcessor_validateCommand(
            self.ptr,
            command.encode('utf-8'),
            1 if is_flying else 0
        )
        return result == 1

    def check_rate_limit(self) -> bool:
        """
        Check if enough time has passed since last command.

        Returns:
            bool: True if rate limit allows command, False otherwise
        """
        result = self.wrapper.lib.CommandProcessor_checkRateLimit(self.ptr)
        return result == 1

    def smooth_value(self, current: float, target: float, alpha: float = 0.3) -> float:
        """
        Apply exponential smoothing to a value.

        Args:
            current (float): Current value
            target (float): Target value
            alpha (float): Smoothing factor (0.0-1.0)

        Returns:
            float: Smoothed value
        """
        return self.wrapper.lib.CommandProcessor_smoothValue(
            self.ptr, current, target, alpha
        )


class SafetyController:
    """
    Python wrapper for C++ SafetyController.

    Provides safety checks for altitude, geofence, battery, and auto-land triggers.
    """

    def __init__(
        self,
        wrapper: CppSafetyWrapper,
        min_altitude: float = 0.3,
        max_altitude: float = 5.0,
        geofence_radius: float = 5.0,
        min_battery: int = 15
    ):
        """
        Initialize SafetyController.

        Args:
            wrapper (CppSafetyWrapper): C++ library wrapper
            min_altitude (float): Minimum safe altitude in meters
            max_altitude (float): Maximum safe altitude in meters
            geofence_radius (float): Geofence radius in meters
            min_battery (int): Minimum safe battery percentage
        """
        self.wrapper = wrapper
        self.ptr = wrapper.lib.SafetyController_newWithLimits(
            min_altitude, max_altitude, geofence_radius, min_battery
        )

    def __del__(self):
        """Cleanup C++ object."""
        if hasattr(self, 'ptr') and self.ptr:
            self.wrapper.lib.SafetyController_delete(self.ptr)

    def check_altitude(self, altitude: float) -> bool:
        """
        Check if altitude is within safe limits.

        Args:
            altitude (float): Current altitude in meters

        Returns:
            bool: True if altitude is safe, False otherwise
        """
        result = self.wrapper.lib.SafetyController_checkAltitude(
            self.ptr, altitude
        )
        return result == 1

    def check_geofence(
        self,
        position: Tuple[float, float, float],
        origin: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    ) -> bool:
        """
        Check if position is within geofence boundary.

        Args:
            position (Tuple[float, float, float]): Current position (x, y, z)
            origin (Tuple[float, float, float]): Origin position (x, y, z)

        Returns:
            bool: True if within geofence, False otherwise
        """
        result = self.wrapper.lib.SafetyController_checkGeofence(
            self.ptr,
            position[0], position[1], position[2],
            origin[0], origin[1], origin[2]
        )
        return result == 1

    def check_battery(self, battery_level: int) -> bool:
        """
        Check if battery level is safe.

        Args:
            battery_level (int): Battery percentage (0-100)

        Returns:
            bool: True if battery is safe, False otherwise
        """
        result = self.wrapper.lib.SafetyController_checkBattery(
            self.ptr, battery_level
        )
        return result == 1

    def should_auto_land(self, battery_level: int, connection_lost: bool) -> bool:
        """
        Check if drone should auto-land due to critical conditions.

        Args:
            battery_level (int): Battery percentage (0-100)
            connection_lost (bool): Whether connection to controller is lost

        Returns:
            bool: True if should auto-land, False otherwise
        """
        result = self.wrapper.lib.SafetyController_shouldAutoLand(
            self.ptr, battery_level, 1 if connection_lost else 0
        )
        return result == 1


# Example usage
if __name__ == "__main__":
    """
    Example usage of C++ safety wrapper.
    """
    print("C++ Safety Wrapper - Example Usage")
    print("=" * 60)

    try:
        # Initialize wrapper
        wrapper = CppSafetyWrapper()

        # Create command processor
        cmd_processor = CommandProcessor(wrapper)

        # Test command validation
        print("\nCommand Validation:")
        print(f"  'takeoff' when landed: {cmd_processor.validate_command('takeoff', False)}")
        print(f"  'takeoff' when flying: {cmd_processor.validate_command('takeoff', True)}")
        print(f"  'move_up' when flying: {cmd_processor.validate_command('move_up', True)}")
        print(f"  'move_up' when landed: {cmd_processor.validate_command('move_up', False)}")

        # Test rate limiting
        print("\nRate Limiting:")
        print(f"  First command: {cmd_processor.check_rate_limit()}")
        print(f"  Immediate second: {cmd_processor.check_rate_limit()}")

        # Test smoothing
        print("\nValue Smoothing:")
        smoothed = cmd_processor.smooth_value(0.0, 10.0, 0.3)
        print(f"  smooth(0.0, 10.0, 0.3) = {smoothed:.2f}")

        # Create safety controller
        safety = SafetyController(wrapper)

        # Test altitude
        print("\nAltitude Checks:")
        print(f"  1.5m: {safety.check_altitude(1.5)}")
        print(f"  0.1m: {safety.check_altitude(0.1)}")
        print(f"  10.0m: {safety.check_altitude(10.0)}")

        # Test geofence
        print("\nGeofence Checks:")
        print(f"  (2, 2, 1): {safety.check_geofence((2.0, 2.0, 1.0))}")
        print(f"  (10, 10, 1): {safety.check_geofence((10.0, 10.0, 1.0))}")

        # Test battery
        print("\nBattery Checks:")
        print(f"  50%: {safety.check_battery(50)}")
        print(f"  10%: {safety.check_battery(10)}")

        # Test auto-land
        print("\nAuto-Land Triggers:")
        print(f"  Battery 50%, connected: {safety.should_auto_land(50, False)}")
        print(f"  Battery 5%, connected: {safety.should_auto_land(5, False)}")
        print(f"  Battery 50%, disconnected: {safety.should_auto_land(50, True)}")

        print("\n✓ All tests completed successfully!")

    except Exception as e:
        print(f"\n✗ Error: {e}")
        print("\nMake sure to build the C++ library first:")
        print("  mkdir build && cd build")
        print("  cmake ..")
        print("  cmake --build . --config Release")
