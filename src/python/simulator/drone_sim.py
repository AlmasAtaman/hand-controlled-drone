"""
Drone Simulator Module using PyBullet

This module provides a 3D physics-based drone simulator for testing gesture-controlled
drone operations in a safe virtual environment.

Author: Gesture Drone Control System
Date: 2025-11-07
"""

import pybullet as p
import pybullet_data
import numpy as np
import time
from typing import Dict, Tuple, Optional


class DroneSimulator:
    """
    PyBullet-based drone simulator for gesture control testing.

    This class simulates a simple drone with basic physics in a 3D environment.
    It provides movement controls and state tracking for gesture-based flight control.

    Attributes:
        physics_client: PyBullet physics client ID
        drone_id: PyBullet body ID for the drone
        position: Current position [x, y, z] in meters
        velocity: Current velocity [vx, vy, vz] in m/s
        yaw: Current yaw angle in radians
        is_flying: Whether the drone is currently airborne
        max_altitude: Maximum flight altitude in meters
        min_altitude: Minimum flight altitude in meters
        max_velocity: Maximum movement velocity in m/s
    """

    def __init__(
        self,
        gui_mode: bool = True,
        max_altitude: float = 5.0,
        min_altitude: float = 0.3,
        max_velocity: float = 2.0
    ):
        """
        Initialize the drone simulator.

        Args:
            gui_mode (bool): Whether to use GUI mode (True) or headless (False)
            max_altitude (float): Maximum flight altitude in meters (default: 5.0)
            min_altitude (float): Minimum flight altitude in meters (default: 0.3)
            max_velocity (float): Maximum movement velocity in m/s (default: 2.0)
        """
        print("=" * 70)
        print("Initializing Drone Simulator")
        print("=" * 70)

        # Safety limits
        self.max_altitude = max_altitude
        self.min_altitude = min_altitude
        self.max_velocity = max_velocity

        # Drone state
        self.position = np.array([0.0, 0.0, 0.0])  # [x, y, z]
        self.velocity = np.array([0.0, 0.0, 0.0])  # [vx, vy, vz]
        self.yaw = 0.0  # Yaw angle in radians
        self.is_flying = False

        # Movement speed (m/s per command)
        self.movement_speed = 0.5

        # Initialize PyBullet
        try:
            if gui_mode:
                self.physics_client = p.connect(p.GUI)
                print("✓ PyBullet GUI initialized")
            else:
                self.physics_client = p.connect(p.DIRECT)
                print("✓ PyBullet headless mode initialized")

            # Set up the simulation environment
            p.setAdditionalSearchPath(pybullet_data.getDataPath())
            p.setGravity(0, 0, -9.81)
            p.setTimeStep(1.0 / 240.0)  # 240 Hz physics simulation

            # Load ground plane
            self.plane_id = p.loadURDF("plane.urdf")

            # Create simple drone (box shape)
            self._create_drone()

            # Configure camera view
            if gui_mode:
                p.resetDebugVisualizerCamera(
                    cameraDistance=3.0,
                    cameraYaw=45,
                    cameraPitch=-30,
                    cameraTargetPosition=[0, 0, 1]
                )

            print(f"✓ Drone created at position: {self.position}")
            print(f"  Max altitude: {self.max_altitude}m")
            print(f"  Min altitude: {self.min_altitude}m")
            print(f"  Max velocity: {self.max_velocity}m/s")
            print("=" * 70)

        except Exception as e:
            print(f"✗ Error initializing simulator: {e}")
            raise

    def _create_drone(self):
        """
        Create a simple drone representation using a box shape.
        """
        # Drone dimensions
        drone_size = [0.3, 0.3, 0.1]  # Width, depth, height

        # Create collision shape
        collision_shape = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=[s / 2 for s in drone_size]
        )

        # Create visual shape (red drone)
        visual_shape = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[s / 2 for s in drone_size],
            rgbaColor=[1, 0, 0, 1]  # Red color
        )

        # Create multi-body
        self.drone_id = p.createMultiBody(
            baseMass=1.0,
            baseCollisionShapeIndex=collision_shape,
            baseVisualShapeIndex=visual_shape,
            basePosition=[0, 0, 0.05]  # Start just above ground
        )

        # Disable default damping for more responsive control
        p.changeDynamics(
            self.drone_id,
            -1,
            linearDamping=0.9,
            angularDamping=0.9
        )

    def takeoff(self) -> bool:
        """
        Command the drone to take off.

        Returns:
            bool: True if takeoff was successful, False if already flying
        """
        if not self.is_flying:
            self.is_flying = True
            self.position[2] = self.min_altitude
            print(f"✈ TAKEOFF - Altitude: {self.position[2]:.2f}m")
            return True
        else:
            print("⚠ Already flying")
            return False

    def land(self) -> bool:
        """
        Command the drone to land.

        Returns:
            bool: True if landing was successful, False if already landed
        """
        if self.is_flying:
            self.is_flying = False
            self.position[2] = 0.0
            self.velocity = np.array([0.0, 0.0, 0.0])
            print(f"↓ LAND - Drone landed")
            return True
        else:
            print("⚠ Already on ground")
            return False

    def move_up(self, speed: Optional[float] = None):
        """
        Move the drone upward.

        Args:
            speed (Optional[float]): Movement speed (default: self.movement_speed)
        """
        if not self.is_flying:
            print("⚠ Cannot move - Drone not flying")
            return

        speed = speed or self.movement_speed
        new_altitude = self.position[2] + speed * 0.1  # Scale for smoother movement

        if new_altitude <= self.max_altitude:
            self.position[2] = new_altitude
            print(f"↑ UP - Altitude: {self.position[2]:.2f}m")
        else:
            self.position[2] = self.max_altitude
            print(f"⚠ Maximum altitude reached: {self.max_altitude}m")

    def move_down(self, speed: Optional[float] = None):
        """
        Move the drone downward.

        Args:
            speed (Optional[float]): Movement speed (default: self.movement_speed)
        """
        if not self.is_flying:
            print("⚠ Cannot move - Drone not flying")
            return

        speed = speed or self.movement_speed
        new_altitude = self.position[2] - speed * 0.1

        if new_altitude >= self.min_altitude:
            self.position[2] = new_altitude
            print(f"↓ DOWN - Altitude: {self.position[2]:.2f}m")
        else:
            self.position[2] = self.min_altitude
            print(f"⚠ Minimum altitude reached: {self.min_altitude}m")

    def move_forward(self, speed: Optional[float] = None):
        """
        Move the drone forward (positive Y direction).

        Args:
            speed (Optional[float]): Movement speed (default: self.movement_speed)
        """
        if not self.is_flying:
            print("⚠ Cannot move - Drone not flying")
            return

        speed = speed or self.movement_speed
        self.position[1] += speed * 0.1
        print(f"→ FORWARD - Position: ({self.position[0]:.2f}, {self.position[1]:.2f}, {self.position[2]:.2f})")

    def move_backward(self, speed: Optional[float] = None):
        """
        Move the drone backward (negative Y direction).

        Args:
            speed (Optional[float]): Movement speed (default: self.movement_speed)
        """
        if not self.is_flying:
            print("⚠ Cannot move - Drone not flying")
            return

        speed = speed or self.movement_speed
        self.position[1] -= speed * 0.1
        print(f"← BACKWARD - Position: ({self.position[0]:.2f}, {self.position[1]:.2f}, {self.position[2]:.2f})")

    def move_left(self, speed: Optional[float] = None):
        """
        Move the drone left (negative X direction).

        Args:
            speed (Optional[float]): Movement speed (default: self.movement_speed)
        """
        if not self.is_flying:
            print("⚠ Cannot move - Drone not flying")
            return

        speed = speed or self.movement_speed
        self.position[0] -= speed * 0.1
        print(f"← LEFT - Position: ({self.position[0]:.2f}, {self.position[1]:.2f}, {self.position[2]:.2f})")

    def move_right(self, speed: Optional[float] = None):
        """
        Move the drone right (positive X direction).

        Args:
            speed (Optional[float]): Movement speed (default: self.movement_speed)
        """
        if not self.is_flying:
            print("⚠ Cannot move - Drone not flying")
            return

        speed = speed or self.movement_speed
        self.position[0] += speed * 0.1
        print(f"→ RIGHT - Position: ({self.position[0]:.2f}, {self.position[1]:.2f}, {self.position[2]:.2f})")

    def update(self):
        """
        Update the drone's position in the physics simulation.

        This method applies the current position to the PyBullet simulation.
        """
        # Update drone position in PyBullet
        p.resetBasePositionAndOrientation(
            self.drone_id,
            [self.position[0], self.position[1], self.position[2]],
            p.getQuaternionFromEuler([0, 0, self.yaw])
        )

    def step(self):
        """
        Advance the physics simulation by one time step (1/240 second).

        This should be called regularly to maintain simulation accuracy.
        """
        self.update()
        p.stepSimulation()

    def get_state(self) -> Dict:
        """
        Get the current state of the drone.

        Returns:
            Dict: Dictionary containing drone state information:
                - position: [x, y, z] position in meters
                - velocity: [vx, vy, vz] velocity in m/s
                - yaw: Yaw angle in radians
                - is_flying: Boolean indicating flight status
                - altitude: Current altitude (z-coordinate)
        """
        return {
            'position': self.position.copy(),
            'velocity': self.velocity.copy(),
            'yaw': self.yaw,
            'is_flying': self.is_flying,
            'altitude': self.position[2],
            'x': self.position[0],
            'y': self.position[1],
            'z': self.position[2]
        }

    def reset(self):
        """
        Reset the drone to its initial state.
        """
        self.position = np.array([0.0, 0.0, 0.0])
        self.velocity = np.array([0.0, 0.0, 0.0])
        self.yaw = 0.0
        self.is_flying = False
        self.update()
        print("↻ Drone reset to initial position")

    def close(self):
        """
        Clean up and close the simulator.
        """
        try:
            p.disconnect(self.physics_client)
            print("✓ Simulator closed successfully")
        except Exception as e:
            print(f"✗ Error closing simulator: {e}")


# Example usage and testing
if __name__ == "__main__":
    """
    Example usage of DroneSimulator.
    """
    print("DroneSimulator module loaded successfully")
    print("\nExample usage:")

    try:
        # Create simulator
        sim = DroneSimulator(gui_mode=True)

        # Test takeoff
        sim.takeoff()

        # Test movements
        print("\nTesting movements...")
        for i in range(50):
            sim.move_up()
            sim.step()
            time.sleep(1/240)

        for i in range(30):
            sim.move_forward()
            sim.step()
            time.sleep(1/240)

        for i in range(30):
            sim.move_right()
            sim.step()
            time.sleep(1/240)

        # Get state
        state = sim.get_state()
        print(f"\nCurrent state: {state}")

        # Land
        time.sleep(1)
        sim.land()
        sim.step()

        # Keep window open
        print("\nPress Ctrl+C to exit...")
        while True:
            sim.step()
            time.sleep(1/240)

    except KeyboardInterrupt:
        print("\nExiting...")
        sim.close()

    except Exception as e:
        print(f"Example error: {e}")