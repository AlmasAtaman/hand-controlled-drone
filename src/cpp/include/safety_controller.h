/**
 * @file safety_controller.h
 * @brief Safety checks and constraints for drone operation
 *
 * This module provides comprehensive safety checks including altitude limits,
 * geofence boundaries, battery monitoring, and auto-land triggers to ensure
 * safe drone operation.
 *
 * @author Gesture Drone Control System
 * @date 2025-11-07
 */

#ifndef SAFETY_CONTROLLER_H
#define SAFETY_CONTROLLER_H

#include <cmath>
#include <iostream>

namespace drone_control {

/**
 * @struct Position
 * @brief 3D position in space
 *
 * Represents a position with x, y, z coordinates in meters.
 */
struct Position {
    float x;  ///< X coordinate (meters)
    float y;  ///< Y coordinate (meters)
    float z;  ///< Z coordinate / altitude (meters)

    /**
     * @brief Default constructor - initializes to origin
     */
    Position() : x(0.0f), y(0.0f), z(0.0f) {}

    /**
     * @brief Construct position with coordinates
     */
    Position(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
};

/**
 * @struct SafetyLimits
 * @brief Configurable safety limits for drone operation
 *
 * Defines boundaries and thresholds for safe drone operation including
 * altitude limits, geofence radius, and battery thresholds.
 */
struct SafetyLimits {
    float min_altitude;      ///< Minimum safe altitude (meters), default: 0.3m
    float max_altitude;      ///< Maximum safe altitude (meters), default: 5.0m
    float geofence_radius;   ///< Maximum horizontal distance from origin (meters), default: 5.0m
    int min_battery;         ///< Minimum safe battery level (percent), default: 15%

    /**
     * @brief Default constructor with safe default values
     */
    SafetyLimits()
        : min_altitude(0.3f),
          max_altitude(5.0f),
          geofence_radius(5.0f),
          min_battery(15) {}

    /**
     * @brief Construct with custom limits
     */
    SafetyLimits(float min_alt, float max_alt, float geofence, int min_bat)
        : min_altitude(min_alt),
          max_altitude(max_alt),
          geofence_radius(geofence),
          min_battery(min_bat) {}
};

/**
 * @class SafetyController
 * @brief Enforces safety constraints for drone operation
 *
 * The SafetyController monitors drone state and enforces safety limits
 * including altitude bounds, geofence boundaries, battery levels, and
 * auto-land triggers for critical situations.
 *
 * Example usage:
 * @code
 *   SafetyLimits limits;
 *   SafetyController safety(limits);
 *
 *   if (!safety.checkAltitude(drone_altitude)) {
 *       // Altitude violation - take corrective action
 *   }
 *
 *   if (safety.shouldAutoLand(battery_level, connection_ok)) {
 *       // Initiate emergency landing
 *   }
 * @endcode
 */
class SafetyController {
public:
    /**
     * @brief Default constructor with standard safety limits
     *
     * Initializes controller with default safety limits:
     * - Min altitude: 0.3m
     * - Max altitude: 5.0m
     * - Geofence radius: 5.0m
     * - Min battery: 15%
     */
    SafetyController();

    /**
     * @brief Constructor with custom safety limits
     *
     * @param limits Custom safety limits configuration
     */
    explicit SafetyController(const SafetyLimits& limits);

    /**
     * @brief Check if altitude is within safe limits
     *
     * Verifies that the drone altitude is between minimum and maximum
     * allowed values. Prints warning to stderr if out of bounds.
     *
     * @param altitude Current drone altitude in meters
     * @return true if altitude is within safe limits, false otherwise
     *
     * @note Prints specific warning for too low or too high violations
     */
    bool checkAltitude(float altitude) const;

    /**
     * @brief Check if position is within geofence boundary
     *
     * Calculates 2D distance from origin and verifies it's within the
     * allowed geofence radius. The Z coordinate (altitude) is not considered
     * in the geofence check.
     *
     * @param pos Current drone position
     * @param origin Reference origin point (typically takeoff location)
     * @return true if within geofence, false otherwise
     *
     * @note Prints warning with distance information if outside geofence
     */
    bool checkGeofence(const Position& pos, const Position& origin) const;

    /**
     * @brief Check if battery level is safe
     *
     * Monitors battery level and provides warnings at different thresholds:
     * - Below 30%: Warning message
     * - Below min_battery: Critical message, returns false
     *
     * @param battery_level Current battery percentage (0-100)
     * @return true if battery is above minimum safe level, false otherwise
     *
     * @note Prints warnings to stderr at 30% and critical threshold
     */
    bool checkBattery(int battery_level) const;

    /**
     * @brief Determine if drone should auto-land
     *
     * Checks critical conditions that require immediate landing:
     * - Battery below 10% (critical low)
     * - Connection to controller lost
     *
     * @param battery_level Current battery percentage (0-100)
     * @param connection_lost Whether connection to controller is lost
     * @return true if auto-land should be triggered, false otherwise
     *
     * @note This is a critical safety feature for emergency situations
     */
    bool shouldAutoLand(int battery_level, bool connection_lost) const;

    /**
     * @brief Get current safety limits
     *
     * @return const reference to SafetyLimits configuration
     */
    const SafetyLimits& getLimits() const { return limits_; }

    /**
     * @brief Update safety limits
     *
     * @param limits New safety limits to apply
     */
    void setLimits(const SafetyLimits& limits) { limits_ = limits; }

private:
    /// Current safety limits configuration
    SafetyLimits limits_;

    /**
     * @brief Calculate 2D Euclidean distance between two positions
     *
     * Computes horizontal distance ignoring altitude (Z coordinate).
     * Uses formula: sqrt((x2-x1)^2 + (y2-y1)^2)
     *
     * @param p1 First position
     * @param p2 Second position
     * @return 2D distance in meters
     */
    float distance(const Position& p1, const Position& p2) const;
};

} // namespace drone_control

#endif // SAFETY_CONTROLLER_H
