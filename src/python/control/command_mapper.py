"""
Command Mapper Module for Gesture-to-Drone Control

This module maps recognized hand gestures to drone control commands with
safety features like confidence thresholds and command queuing.

Author: Gesture Drone Control System
Date: 2025-11-07
"""

import time
from collections import deque
from typing import Optional, Dict, List


class CommandMapper:
    """
    Maps hand gestures to drone control commands.

    This class handles the translation of recognized gestures into drone
    commands, with safety features including confidence thresholds,
    command queuing, and cooldown periods to prevent command spam.

    Attributes:
        gesture_to_command (Dict): Mapping of gesture names to command names
        command_queue (deque): Queue of pending commands
        confidence_threshold (float): Minimum confidence for accepting gestures
        command_cooldown (float): Minimum time between commands in seconds
        last_command_time (float): Timestamp of last command execution
    """

    # Gesture to command mapping
    GESTURE_COMMAND_MAP = {
        'Idle': 'idle',
        'Takeoff': 'takeoff',
        'Land': 'land',
        'Up': 'move_up',
        'Down': 'move_down',
        'Left': 'move_left',
        'Right': 'move_right',
        'Forward': 'move_forward',
        'Backward': 'move_backward'
    }

    def __init__(
        self,
        confidence_threshold: float = 0.85,
        command_cooldown: float = 0.2,
        queue_maxlen: int = 5
    ):
        """
        Initialize the CommandMapper.

        Args:
            confidence_threshold (float): Minimum confidence for accepting gestures (default: 0.85)
            command_cooldown (float): Minimum time between commands in seconds (default: 0.2)
            queue_maxlen (int): Maximum size of command queue (default: 5)
        """
        self.gesture_to_command = self.GESTURE_COMMAND_MAP.copy()
        self.confidence_threshold = confidence_threshold
        self.command_cooldown = command_cooldown
        self.last_command_time = 0.0

        # Command queue (FIFO with max size)
        self.command_queue = deque(maxlen=queue_maxlen)

        # Statistics
        self.total_gestures_processed = 0
        self.total_commands_accepted = 0
        self.total_commands_rejected = 0

        print("CommandMapper initialized:")
        print(f"  Confidence threshold: {confidence_threshold:.1%}")
        print(f"  Command cooldown: {command_cooldown}s")
        print(f"  Queue max size: {queue_maxlen}")

    def map_gesture_to_command(
        self,
        gesture_name: str,
        confidence: float
    ) -> Optional[str]:
        """
        Map a recognized gesture to a drone command.

        This method checks confidence threshold and cooldown period before
        accepting a gesture as a valid command.

        Args:
            gesture_name (str): Name of the recognized gesture
            confidence (float): Confidence score (0.0 - 1.0)

        Returns:
            Optional[str]: Command name if accepted, None if rejected
        """
        self.total_gestures_processed += 1

        # Check if gesture is in mapping
        if gesture_name not in self.gesture_to_command:
            print(f"⚠ Unknown gesture: {gesture_name}")
            self.total_commands_rejected += 1
            return None

        # Check confidence threshold
        if confidence < self.confidence_threshold:
            # Don't spam warnings for low confidence
            if self.total_gestures_processed % 30 == 0:  # Log every 30th rejection
                print(f"⚠ Low confidence: {gesture_name} ({confidence:.1%} < {self.confidence_threshold:.1%})")
            self.total_commands_rejected += 1
            return None

        # Check cooldown period
        current_time = time.time()
        if current_time - self.last_command_time < self.command_cooldown:
            return None

        # Map gesture to command
        command = self.gesture_to_command[gesture_name]

        # Skip idle commands (no action needed)
        if command == 'idle':
            return None

        # Update last command time
        self.last_command_time = current_time
        self.total_commands_accepted += 1

        return command

    def add_to_queue(self, command: str) -> bool:
        """
        Add a command to the command queue.

        Args:
            command (str): Command to add to queue

        Returns:
            bool: True if command was added, False otherwise
        """
        if command is None:
            return False

        # Avoid adding duplicate consecutive commands
        if len(self.command_queue) > 0 and self.command_queue[-1] == command:
            return False

        self.command_queue.append(command)
        return True

    def get_next_command(self) -> Optional[str]:
        """
        Get the next command from the queue.

        Returns:
            Optional[str]: Next command, or None if queue is empty
        """
        if len(self.command_queue) > 0:
            return self.command_queue.popleft()
        return None

    def clear_queue(self):
        """
        Clear all commands from the queue.
        """
        self.command_queue.clear()
        print("Command queue cleared")

    def get_queue_size(self) -> int:
        """
        Get the current size of the command queue.

        Returns:
            int: Number of commands in queue
        """
        return len(self.command_queue)

    def get_statistics(self) -> Dict:
        """
        Get statistics about command mapping.

        Returns:
            Dict: Dictionary containing statistics
        """
        acceptance_rate = (
            self.total_commands_accepted / self.total_gestures_processed * 100
            if self.total_gestures_processed > 0 else 0
        )

        return {
            'total_gestures_processed': self.total_gestures_processed,
            'total_commands_accepted': self.total_commands_accepted,
            'total_commands_rejected': self.total_commands_rejected,
            'acceptance_rate': acceptance_rate,
            'current_queue_size': len(self.command_queue)
        }

    def print_statistics(self):
        """
        Print command mapping statistics.
        """
        stats = self.get_statistics()

        print("\n" + "=" * 70)
        print("Command Mapper Statistics")
        print("=" * 70)
        print(f"Total gestures processed: {stats['total_gestures_processed']}")
        print(f"Commands accepted: {stats['total_commands_accepted']}")
        print(f"Commands rejected: {stats['total_commands_rejected']}")
        print(f"Acceptance rate: {stats['acceptance_rate']:.1f}%")
        print(f"Current queue size: {stats['current_queue_size']}")
        print("=" * 70 + "\n")

    def get_available_gestures(self) -> List[str]:
        """
        Get list of available gesture names.

        Returns:
            List[str]: List of gesture names that can be mapped
        """
        return list(self.gesture_to_command.keys())

    def get_available_commands(self) -> List[str]:
        """
        Get list of available command names.

        Returns:
            List[str]: List of command names
        """
        return list(set(self.gesture_to_command.values()))


# Example usage and testing
if __name__ == "__main__":
    """
    Example usage of CommandMapper.
    """
    print("CommandMapper module loaded successfully")
    print("\nExample usage:")

    try:
        # Create mapper
        mapper = CommandMapper(
            confidence_threshold=0.85,
            command_cooldown=0.2,
            queue_maxlen=5
        )

        print("\nAvailable gestures:")
        for gesture in mapper.get_available_gestures():
            command = mapper.gesture_to_command.get(gesture, 'N/A')
            print(f"  {gesture} → {command}")

        print("\nTesting gesture mapping:")

        # Test high confidence gesture (should accept)
        command = mapper.map_gesture_to_command('Takeoff', 0.95)
        print(f"Gesture: Takeoff (95%) → Command: {command}")
        if command:
            mapper.add_to_queue(command)

        time.sleep(0.3)  # Wait for cooldown

        # Test low confidence gesture (should reject)
        command = mapper.map_gesture_to_command('Up', 0.70)
        print(f"Gesture: Up (70%) → Command: {command}")

        time.sleep(0.3)

        # Test high confidence movement
        command = mapper.map_gesture_to_command('Forward', 0.92)
        print(f"Gesture: Forward (92%) → Command: {command}")
        if command:
            mapper.add_to_queue(command)

        # Test queue
        print(f"\nQueue size: {mapper.get_queue_size()}")
        while mapper.get_queue_size() > 0:
            cmd = mapper.get_next_command()
            print(f"  Executing: {cmd}")

        # Print statistics
        mapper.print_statistics()

    except Exception as e:
        print(f"Example error: {e}")
