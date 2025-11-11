/**
 * @file safety_controller.cpp
 * @brief Implementation of SafetyController class
 *
 * @author Gesture Drone Control System
 * @date 2025-11-07
 */

#include "safety_controller.h"

namespace drone_control {

SafetyController::SafetyController()
    : limits_()
{
    // Uses default SafetyLimits constructor values
}

SafetyController::SafetyController(const SafetyLimits& limits)
    : limits_(limits)
{
}

bool SafetyController::checkAltitude(float altitude) const {
    if (altitude < limits_.min_altitude) {
        std::cerr << "[SafetyController] WARNING: Altitude too low! "
                  << "Current: " << altitude << "m, "
                  << "Minimum: " << limits_.min_altitude << "m"
                  << std::endl;
        return false;
    }

    if (altitude > limits_.max_altitude) {
        std::cerr << "[SafetyController] WARNING: Altitude too high! "
                  << "Current: " << altitude << "m, "
                  << "Maximum: " << limits_.max_altitude << "m"
                  << std::endl;
        return false;
    }

    return true;
}

bool SafetyController::checkGeofence(const Position& pos, const Position& origin) const {
    float dist = distance(pos, origin);

    if (dist > limits_.geofence_radius) {
        std::cerr << "[SafetyController] WARNING: Outside geofence! "
                  << "Distance: " << dist << "m, "
                  << "Limit: " << limits_.geofence_radius << "m, "
                  << "Position: (" << pos.x << ", " << pos.y << ")"
                  << std::endl;
        return false;
    }

    return true;
}

bool SafetyController::checkBattery(int battery_level) const {
    // Warning at 30%
    if (battery_level <= 30 && battery_level > limits_.min_battery) {
        std::cerr << "[SafetyController] WARNING: Low battery: "
                  << battery_level << "%"
                  << std::endl;
    }

    // Critical check
    if (battery_level < limits_.min_battery) {
        std::cerr << "[SafetyController] CRITICAL: Battery critically low! "
                  << battery_level << "% (minimum: " << limits_.min_battery << "%)"
                  << std::endl;
        return false;
    }

    return true;
}

bool SafetyController::shouldAutoLand(int battery_level, bool connection_lost) const {
    // Auto-land trigger 1: Critical battery (below 10%)
    if (battery_level < 10) {
        std::cerr << "[SafetyController] AUTO-LAND: Critical battery level ("
                  << battery_level << "%)"
                  << std::endl;
        return true;
    }

    // Auto-land trigger 2: Connection lost
    if (connection_lost) {
        std::cerr << "[SafetyController] AUTO-LAND: Connection to controller lost"
                  << std::endl;
        return true;
    }

    return false;
}

float SafetyController::distance(const Position& p1, const Position& p2) const {
    // Calculate 2D Euclidean distance (ignoring Z/altitude)
    float dx = p2.x - p1.x;
    float dy = p2.y - p1.y;
    return std::sqrt(dx * dx + dy * dy);
}

} // namespace drone_control
