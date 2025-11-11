"""
Gesture-Controlled Drone Simulation with C++ Safety Layer

This script integrates hand gesture recognition with a 3D drone simulator
and adds a C++ safety validation layer for enhanced safety and performance.

Features:
- Real-time gesture recognition
- 3D physics simulation with PyBullet
- C++ safety controller (command validation, rate limiting, altitude/geofence checks)
- Graceful degradation if C++ library is not available

Usage:
    python scripts/run_simulation_with_cpp.py

Controls:
    - 'q': Quit application
    - 'r': Reset drone position
    - 's': Show statistics
    - 'd': Toggle debug info

Author: Gesture Drone Control System
Date: 2025-11-10
"""

import sys
import os
from datetime import datetime
import time
import threading
import queue

# Add the src/python directory to the Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'python'))

import cv2
import torch
import numpy as np

try:
    from vision.hand_detector import HandDetector
    from vision.feature_extractor import FeatureExtractor
    from ml.model import GestureNet
    from control.command_mapper import CommandMapper
    from simulator.drone_sim import DroneSimulator
except ImportError as e:
    print(f"Error importing modules: {e}")
    print("Make sure all required modules are installed")
    sys.exit(1)

# Try to import C++ safety components
try:
    from control.cpp_safety import CppSafetyWrapper, CommandProcessor, SafetyController
    CPP_AVAILABLE = True
except Exception as e:
    print(f"Note: C++ safety library not available: {e}")
    print("Running without C++ safety layer (Python-only mode)")
    CPP_AVAILABLE = False


class GestureDroneController:
    """
    Main controller class integrating gesture recognition with drone simulation
    and optional C++ safety validation layer.

    This class manages two concurrent threads:
    1. Vision thread: Captures video, detects gestures, generates commands
    2. Simulator thread: Executes commands and updates drone simulation

    Attributes:
        detector (HandDetector): Hand detection instance
        feature_extractor (FeatureExtractor): Feature extraction instance
        model (GestureNet): Trained gesture classification model
        command_mapper (CommandMapper): Gesture-to-command mapper
        drone_sim (DroneSimulator): Drone simulator instance
        command_queue (queue.Queue): Thread-safe command queue
        running (bool): Flag to control thread execution
        vision_thread (threading.Thread): Thread for vision processing
        simulator_thread (threading.Thread): Thread for simulator loop
        use_cpp_safety (bool): Whether C++ safety layer is active
        cpp_wrapper (CppSafetyWrapper): C++ library wrapper (if available)
        cpp_command (CommandProcessor): C++ command processor (if available)
        cpp_safety (SafetyController): C++ safety controller (if available)
        commands_validated (int): Count of commands validated by C++ layer
        commands_blocked (int): Count of commands blocked by C++ layer
    """

    def __init__(
        self,
        model_path: str = "models/gesture_classifier.pth",
        camera_index: int = 0,
        use_cpp_safety: bool = True
    ):
        """
        Initialize the Gesture Drone Controller.

        Args:
            model_path (str): Path to trained model file
            camera_index (int): Camera device index (default: 0)
            use_cpp_safety (bool): Enable C++ safety layer if available
        """
        print("=" * 80)
        print(" " * 15 + "GESTURE-CONTROLLED DRONE SIMULATOR")
        print(" " * 20 + "with C++ Safety Layer")
        print("=" * 80)
        print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

        # Thread control
        self.running = False
        self.command_queue = queue.Queue(maxsize=10)

        # Application state
        self.show_debug = True
        self.fps = 0
        self.frame_count = 0

        # Current gesture info
        self.current_gesture = "None"
        self.current_confidence = 0.0

        # C++ Safety tracking
        self.use_cpp_safety = use_cpp_safety and CPP_AVAILABLE
        self.cpp_wrapper = None
        self.cpp_command = None
        self.cpp_safety = None
        self.commands_validated = 0
        self.commands_blocked = 0
        self.last_blocked_reason = ""

        # Initialize C++ safety layer
        if self.use_cpp_safety:
            print("Initializing C++ Safety Layer...")
            try:
                self.cpp_wrapper = CppSafetyWrapper()
                self.cpp_command = CommandProcessor(self.cpp_wrapper)

                # Create safety controller with custom limits matching DroneSimulator
                self.cpp_safety = SafetyController(
                    self.cpp_wrapper,
                    min_altitude=0.3,
                    max_altitude=5.0,
                    geofence_radius=10.0,  # 10m radius
                    min_battery=15
                )

                print("✓ C++ Safety Layer initialized")
                print("  - Command validation: ENABLED")
                print("  - Rate limiting: 200ms cooldown")
                print("  - Altitude limits: 0.3m - 5.0m")
                print("  - Geofence radius: 10.0m")
                print("  - Auto-land battery: <10%")
            except Exception as e:
                print(f"✗ Failed to initialize C++ safety: {e}")
                print("Falling back to Python-only mode")
                self.use_cpp_safety = False
        else:
            print("C++ Safety Layer: DISABLED (using Python-only mode)")

        # Initialize device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"\nDevice: {self.device}")

        # Load trained model
        print(f"\nLoading model from: {model_path}")
        try:
            self.model = GestureNet.load(model_path, device=self.device)
            self.model.eval()
            print("✓ Model loaded successfully")
        except Exception as e:
            print(f"✗ Error loading model: {e}")
            print("Please train a model first using: python scripts/train_model.py")
            sys.exit(1)

        # Initialize hand detector
        print("\nInitializing vision components...")
        try:
            self.detector = HandDetector(
                mode=False,
                max_hands=1,
                detection_confidence=0.7,
                tracking_confidence=0.7
            )
            print("✓ HandDetector initialized")
        except Exception as e:
            print(f"✗ Error initializing HandDetector: {e}")
            sys.exit(1)

        # Initialize feature extractor
        try:
            self.feature_extractor = FeatureExtractor(finger_extension_threshold=0.6)
            print("✓ FeatureExtractor initialized")
        except Exception as e:
            print(f"✗ Error initializing FeatureExtractor: {e}")
            sys.exit(1)

        # Initialize command mapper
        print("\nInitializing control system...")
        try:
            self.command_mapper = CommandMapper(
                confidence_threshold=0.85,
                command_cooldown=0.2,
                queue_maxlen=5
            )
            print("✓ CommandMapper initialized")
        except Exception as e:
            print(f"✗ Error initializing CommandMapper: {e}")
            sys.exit(1)

        # Initialize webcam
        print("\nInitializing camera...")
        try:
            self.cap = cv2.VideoCapture(camera_index)
            if not self.cap.isOpened():
                raise RuntimeError(f"Cannot open camera with index {camera_index}")

            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_FPS, 30)

            print(f"✓ Camera initialized (index: {camera_index})")
        except Exception as e:
            print(f"✗ Error initializing camera: {e}")
            sys.exit(1)

        # Initialize drone simulator
        print("\nInitializing drone simulator...")
        try:
            self.drone_sim = DroneSimulator(
                gui_mode=True,
                max_altitude=5.0,
                min_altitude=0.3,
                max_velocity=2.0
            )
            print("✓ DroneSimulator initialized")
        except Exception as e:
            print(f"✗ Error initializing DroneSimulator: {e}")
            sys.exit(1)

        self.window_name = "Gesture-Controlled Drone (C++ Safety)"

        print("\n" + "=" * 80)
        print("✓ All systems initialized successfully!")
        print("=" * 80)
        print("\nControls:")
        print("  [q] - Quit")
        print("  [r] - Reset drone")
        print("  [s] - Show statistics")
        print("  [d] - Toggle debug info")
        print("\nGestures:")
        for gesture in self.command_mapper.get_available_gestures():
            command = self.command_mapper.gesture_to_command.get(gesture, 'N/A')
            print(f"  {gesture} -> {command}")
        print("=" * 80 + "\n")

    def process_gesture(self, frame: np.ndarray) -> None:
        """
        Process a frame to detect gestures and generate commands.

        Args:
            frame (np.ndarray): Input video frame
        """
        try:
            # Detect hands
            frame, results = self.detector.detect_hands(frame, draw=True)

            if results and results.multi_hand_landmarks:
                # Get landmarks from first detected hand
                landmarks = self.detector.get_hand_landmarks(results, 0)

                if landmarks:
                    # Extract features
                    features = self.feature_extractor.extract_features(landmarks)

                    # Predict gesture
                    normalized_landmarks = features['normalized_landmarks']
                    feature_vector = np.array(normalized_landmarks).flatten().astype(np.float32)
                    feature_tensor = torch.from_numpy(feature_vector).unsqueeze(0).to(self.device)

                    with torch.no_grad():
                        predicted_class, probabilities = self.model.predict(feature_tensor)

                    gesture_id = predicted_class[0].item()
                    confidence = probabilities[0, gesture_id].item()
                    gesture_name = self.model.get_gesture_name(gesture_id).capitalize()

                    # Update current gesture info
                    self.current_gesture = gesture_name
                    self.current_confidence = confidence

                    # Map gesture to command
                    command = self.command_mapper.map_gesture_to_command(gesture_name, confidence)

                    # Add command to queue if valid
                    if command:
                        try:
                            self.command_queue.put_nowait(command)
                        except queue.Full:
                            pass  # Queue full, skip this command

            else:
                self.current_gesture = "No hand"
                self.current_confidence = 0.0

        except Exception as e:
            print(f"✗ Error processing gesture: {e}")

    def execute_command(self, command: str) -> None:
        """
        Execute a drone command with C++ safety validation.

        Args:
            command (str): Command to execute
        """
        try:
            # Get current drone state
            state = self.drone_sim.get_state()
            is_flying = state['is_flying']
            altitude = state['altitude']
            position = (state['x'], state['y'], state['z'])

            # C++ Safety Layer Validation
            if self.use_cpp_safety:
                # 1. Validate command is appropriate for current flight state
                if not self.cpp_command.validate_command(command, is_flying):
                    self.commands_blocked += 1
                    self.last_blocked_reason = f"Invalid command '{command}' for flight state"
                    print(f"[C++ Safety] ✗ {self.last_blocked_reason}")
                    return

                # 2. Check rate limiting (200ms cooldown)
                if not self.cpp_command.check_rate_limit():
                    # Silent rejection - rate limited
                    return

                # 3. Check altitude limits if flying
                if is_flying and not self.cpp_safety.check_altitude(altitude):
                    self.commands_blocked += 1
                    self.last_blocked_reason = f"Altitude {altitude:.2f}m out of bounds [0.3-5.0m]"
                    print(f"[C++ Safety] ✗ {self.last_blocked_reason}")
                    return

                # 4. Check geofence if flying
                if is_flying and not self.cpp_safety.check_geofence(position, (0.0, 0.0, 0.0)):
                    distance = (position[0]**2 + position[1]**2)**0.5
                    self.commands_blocked += 1
                    self.last_blocked_reason = f"Outside geofence (distance: {distance:.1f}m)"
                    print(f"[C++ Safety] ✗ {self.last_blocked_reason}")
                    return

                # 5. Check if auto-land required (simulated battery at 100% for now)
                battery_level = 100
                connection_lost = False
                if self.cpp_safety.should_auto_land(battery_level, connection_lost):
                    print("[C++ Safety] ⚠ AUTO-LAND triggered!")
                    command = 'land'

                # Command passed all safety checks
                self.commands_validated += 1

            # Execute the command
            if command == 'takeoff':
                self.drone_sim.takeoff()
                print(f"[Command] ✈ TAKEOFF - Altitude: {self.drone_sim.get_state()['altitude']:.2f}m")
            elif command == 'land':
                self.drone_sim.land()
                print(f"[Command] ⬇ LAND")
            elif command == 'move_up':
                self.drone_sim.move_up()
                print(f"[Command] ↑ UP - Altitude: {self.drone_sim.get_state()['altitude']:.2f}m")
            elif command == 'move_down':
                self.drone_sim.move_down()
                print(f"[Command] ↓ DOWN - Altitude: {self.drone_sim.get_state()['altitude']:.2f}m")
            elif command == 'move_forward':
                self.drone_sim.move_forward()
                state = self.drone_sim.get_state()
                print(f"[Command] → FORWARD - Pos: ({state['x']:.1f}, {state['y']:.1f})")
            elif command == 'move_backward':
                self.drone_sim.move_backward()
                state = self.drone_sim.get_state()
                print(f"[Command] ← BACKWARD - Pos: ({state['x']:.1f}, {state['y']:.1f})")
            elif command == 'move_left':
                self.drone_sim.move_left()
                state = self.drone_sim.get_state()
                print(f"[Command] ← LEFT - Pos: ({state['x']:.1f}, {state['y']:.1f})")
            elif command == 'move_right':
                self.drone_sim.move_right()
                state = self.drone_sim.get_state()
                print(f"[Command] → RIGHT - Pos: ({state['x']:.1f}, {state['y']:.1f})")
            else:
                print(f"[Command] ⚠ Unknown: {command}")

        except Exception as e:
            print(f"✗ Error executing command '{command}': {e}")

    def draw_overlay(self, frame: np.ndarray) -> None:
        """
        Draw information overlay on video frame with C++ safety status.

        Args:
            frame (np.ndarray): Input frame
        """
        h, w, _ = frame.shape

        # Main status panel (top) - taller to accommodate C++ safety info
        overlay = frame.copy()
        overlay_height = 170 if self.use_cpp_safety else 140
        cv2.rectangle(overlay, (0, 0), (w, overlay_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # Title
        cv2.putText(
            frame,
            "Gesture-Controlled Drone Simulator",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        # Current gesture
        gesture_color = self.get_confidence_color(self.current_confidence)
        cv2.putText(
            frame,
            f"Gesture: {self.current_gesture}",
            (20, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            gesture_color,
            2
        )

        # Confidence
        if self.current_confidence > 0:
            cv2.putText(
                frame,
                f"Confidence: {self.current_confidence * 100:.1f}%",
                (20, 95),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                gesture_color,
                2
            )

        # Drone status
        drone_state = self.drone_sim.get_state()
        status_text = "FLYING" if drone_state['is_flying'] else "LANDED"
        status_color = (0, 255, 0) if drone_state['is_flying'] else (0, 0, 255)

        cv2.putText(
            frame,
            f"Drone: {status_text}",
            (20, 125),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            status_color,
            2
        )

        # C++ Safety Status
        if self.use_cpp_safety:
            safety_color = (0, 255, 0)  # Green when active
            cv2.putText(
                frame,
                "C++ Safety: ACTIVE",
                (20, 155),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                safety_color,
                2
            )

            # Safety stats
            total_commands = self.commands_validated + self.commands_blocked
            if total_commands > 0:
                cv2.putText(
                    frame,
                    f"Valid: {self.commands_validated} / Blocked: {self.commands_blocked}",
                    (300, 155),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1
                )
        else:
            cv2.putText(
                frame,
                "C++ Safety: DISABLED",
                (20, 155),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),  # Red when disabled
                2
            )

        # Altitude
        if drone_state['is_flying']:
            cv2.putText(
                frame,
                f"Altitude: {drone_state['altitude']:.2f}m",
                (350, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

            # Position
            cv2.putText(
                frame,
                f"Pos: ({drone_state['x']:.1f}, {drone_state['y']:.1f})",
                (350, 95),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )

        # Debug info (bottom left)
        if self.show_debug:
            debug_overlay = frame.copy()
            debug_height = 110 if self.use_cpp_safety else 80
            cv2.rectangle(debug_overlay, (10, h - debug_height), (280, h - 10), (0, 0, 0), -1)
            cv2.addWeighted(debug_overlay, 0.7, frame, 0.3, 0, frame)

            y_pos = h - debug_height + 30
            cv2.putText(
                frame,
                f"FPS: {self.fps:.1f}",
                (20, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1
            )

            cv2.putText(
                frame,
                f"Queue: {self.command_queue.qsize()}/10",
                (20, y_pos + 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )

            # Show last blocked reason if C++ safety active
            if self.use_cpp_safety and self.last_blocked_reason:
                cv2.putText(
                    frame,
                    f"Last blocked:",
                    (20, y_pos + 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (0, 0, 255),
                    1
                )
                # Truncate long reasons
                reason = self.last_blocked_reason[:35]
                cv2.putText(
                    frame,
                    reason,
                    (20, y_pos + 65),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.35,
                    (0, 0, 255),
                    1
                )

    def get_confidence_color(self, confidence: float) -> tuple:
        """
        Get color based on confidence level.

        Args:
            confidence (float): Confidence value (0.0 - 1.0)

        Returns:
            tuple: BGR color tuple
        """
        if confidence >= 0.90:
            return (0, 255, 0)  # Green
        elif confidence >= 0.70:
            return (0, 255, 255)  # Yellow
        else:
            return (0, 0, 255)  # Red

    def run_vision(self) -> None:
        """
        Vision processing thread - captures video and processes gestures.
        """
        print("Vision thread started")

        prev_time = time.time()

        while self.running:
            try:
                # Read frame from webcam
                success, frame = self.cap.read()

                if not success:
                    print("✗ Failed to read frame from camera")
                    break

                # Flip frame horizontally for mirror effect
                frame = cv2.flip(frame, 1)

                # Process gesture
                self.process_gesture(frame)

                # Draw overlay
                self.draw_overlay(frame)

                # Calculate FPS
                current_time = time.time()
                time_diff = current_time - prev_time
                self.fps = 1.0 / time_diff if time_diff > 0 else 0
                prev_time = current_time

                # Display frame
                cv2.imshow(self.window_name, frame)

                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF

                if key == ord('q'):
                    print("\nQuitting...")
                    self.running = False
                    break
                elif key == ord('r'):
                    print("\nResetting drone...")
                    self.drone_sim.reset()
                elif key == ord('s'):
                    self.print_statistics()
                elif key == ord('d'):
                    self.show_debug = not self.show_debug
                    status = "enabled" if self.show_debug else "disabled"
                    print(f"Debug info {status}")

                self.frame_count += 1

            except Exception as e:
                print(f"✗ Error in vision thread: {e}")
                break

        print("Vision thread stopped")

    def run_simulation(self) -> None:
        """
        Simulator thread - executes commands and updates simulation.
        """
        print("Simulator thread started")

        while self.running:
            try:
                # Check for commands in queue
                try:
                    command = self.command_queue.get(timeout=0.01)
                    self.execute_command(command)
                except queue.Empty:
                    pass

                # Step simulation (240 Hz)
                self.drone_sim.step()
                time.sleep(1.0 / 240.0)

            except Exception as e:
                print(f"✗ Error in simulator thread: {e}")
                break

        print("Simulator thread stopped")

    def print_statistics(self) -> None:
        """
        Print comprehensive statistics including C++ safety stats.
        """
        print("\n" + "=" * 80)
        print("STATISTICS")
        print("=" * 80)

        # Command mapper statistics
        self.command_mapper.print_statistics()

        # C++ Safety statistics
        if self.use_cpp_safety:
            print("\nC++ Safety Layer:")
            total = self.commands_validated + self.commands_blocked
            if total > 0:
                block_rate = (self.commands_blocked / total) * 100
                print(f"  Commands validated: {self.commands_validated}")
                print(f"  Commands blocked: {self.commands_blocked}")
                print(f"  Block rate: {block_rate:.1f}%")
            else:
                print("  No commands processed yet")

        print("=" * 80 + "\n")

    def run(self) -> None:
        """
        Main run method - starts both threads and manages execution.
        """
        print("\nStarting gesture-controlled drone simulation...")
        if self.use_cpp_safety:
            print("C++ Safety Layer is ACTIVE")
        print("Show your hand to the camera to control the drone\n")

        self.running = True

        # Create and start threads
        self.vision_thread = threading.Thread(target=self.run_vision, daemon=True)
        self.simulator_thread = threading.Thread(target=self.run_simulation, daemon=True)

        try:
            self.vision_thread.start()
            self.simulator_thread.start()

            # Wait for threads to complete
            self.vision_thread.join()
            self.simulator_thread.join()

        except KeyboardInterrupt:
            print("\n\nInterrupted by user")
            self.running = False

        except Exception as e:
            print(f"\n✗ Unexpected error: {e}")
            import traceback
            traceback.print_exc()
            self.running = False

        finally:
            self.cleanup()

    def cleanup(self) -> None:
        """
        Clean up resources before exiting.
        """
        print("\nCleaning up resources...")

        self.running = False

        # Wait for threads to finish
        if hasattr(self, 'vision_thread') and self.vision_thread.is_alive():
            self.vision_thread.join(timeout=2.0)

        if hasattr(self, 'simulator_thread') and self.simulator_thread.is_alive():
            self.simulator_thread.join(timeout=2.0)

        # Release camera
        try:
            if hasattr(self, 'cap') and self.cap.isOpened():
                self.cap.release()
                print("✓ Camera released")
        except Exception as e:
            print(f"✗ Error releasing camera: {e}")

        # Close windows
        try:
            cv2.destroyAllWindows()
            print("✓ Windows closed")
        except Exception as e:
            print(f"✗ Error closing windows: {e}")

        # Close simulator
        try:
            if hasattr(self, 'drone_sim'):
                self.drone_sim.close()
        except Exception as e:
            print(f"✗ Error closing simulator: {e}")

        # Print final statistics
        print("\n" + "=" * 80)
        print("SESSION SUMMARY")
        print("=" * 80)
        print(f"Total frames processed: {self.frame_count}")
        if self.frame_count > 0 and self.fps > 0:
            duration = self.frame_count / self.fps
            print(f"Session duration: {duration:.1f}s")
            print(f"Average FPS: {self.fps:.1f}")

        # Command statistics
        self.command_mapper.print_statistics()

        # C++ Safety statistics
        if self.use_cpp_safety:
            print("\nC++ Safety Layer Performance:")
            total = self.commands_validated + self.commands_blocked
            if total > 0:
                block_rate = (self.commands_blocked / total) * 100
                print(f"  Total commands processed: {total}")
                print(f"  Commands validated: {self.commands_validated} ({100-block_rate:.1f}%)")
                print(f"  Commands blocked: {self.commands_blocked} ({block_rate:.1f}%)")
                print(f"\n  Safety interventions prevented {self.commands_blocked} unsafe operations")
            else:
                print("  No commands processed")

        print("\nApplication terminated successfully")
        print("=" * 80)


def main():
    """
    Main entry point for the gesture-controlled drone simulation with C++ safety.
    """
    MODEL_PATH = "models/gesture_classifier.pth"
    CAMERA_INDEX = 0

    # Check if model exists
    if not os.path.exists(MODEL_PATH):
        print(f"✗ Error: Model file not found at {MODEL_PATH}")
        print("\nPlease train a model first:")
        print("  1. Collect data: python scripts/collect_data.py")
        print("  2. Train model: python scripts/train_model.py")
        sys.exit(1)

    # Create and run controller
    try:
        controller = GestureDroneController(
            model_path=MODEL_PATH,
            camera_index=CAMERA_INDEX,
            use_cpp_safety=True  # Enable C++ safety layer
        )
        controller.run()

    except Exception as e:
        print(f"\n✗ Fatal error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
