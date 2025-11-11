/**
 * @file c_exports.cpp
 * @brief C-style export functions for Python ctypes interface
 *
 * This file provides C-compatible wrapper functions for the C++ classes
 * to enable calling from Python via ctypes. All functions use C linkage
 * and handle C++ objects through opaque void pointers.
 *
 * @author Gesture Drone Control System
 * @date 2025-11-07
 */

#include "command_processor.h"
#include "safety_controller.h"
#include "export_macros.h"

using namespace drone_control;

// ============================================================================
// CommandProcessor C Exports
// ============================================================================

extern "C" {

/**
 * @brief Create a new CommandProcessor instance
 * @return Opaque pointer to CommandProcessor object
 */
DRONE_CONTROL_API void* CommandProcessor_new() {
    return new CommandProcessor();
}

/**
 * @brief Delete a CommandProcessor instance
 * @param ptr Pointer to CommandProcessor object
 */
DRONE_CONTROL_API void CommandProcessor_delete(void* ptr) {
    delete static_cast<CommandProcessor*>(ptr);
}

/**
 * @brief Validate a command
 * @param ptr Pointer to CommandProcessor object
 * @param command Command name (null-terminated C string)
 * @param is_flying Whether drone is currently flying
 * @return 1 if valid, 0 if invalid
 */
DRONE_CONTROL_API int CommandProcessor_validateCommand(void* ptr, const char* command, int is_flying) {
    if (!ptr || !command) return 0;

    CommandProcessor* processor = static_cast<CommandProcessor*>(ptr);
    return processor->validateCommand(std::string(command), is_flying != 0) ? 1 : 0;
}

/**
 * @brief Check rate limit
 * @param ptr Pointer to CommandProcessor object
 * @return 1 if rate limit allows command, 0 otherwise
 */
DRONE_CONTROL_API int CommandProcessor_checkRateLimit(void* ptr) {
    if (!ptr) return 0;

    CommandProcessor* processor = static_cast<CommandProcessor*>(ptr);
    return processor->checkRateLimit() ? 1 : 0;
}

/**
 * @brief Apply value smoothing
 * @param ptr Pointer to CommandProcessor object (can be NULL)
 * @param current Current value
 * @param target Target value
 * @param alpha Smoothing factor (0.0-1.0)
 * @return Smoothed value
 */
DRONE_CONTROL_API float CommandProcessor_smoothValue(void* ptr, float current, float target, float alpha) {
    // Can work without object instance (stateless function)
    if (ptr) {
        CommandProcessor* processor = static_cast<CommandProcessor*>(ptr);
        return processor->smoothValue(current, target, alpha);
    } else {
        // Fallback: direct calculation if no object provided
        alpha = (alpha < 0.0f) ? 0.0f : (alpha > 1.0f) ? 1.0f : alpha;
        return alpha * target + (1.0f - alpha) * current;
    }
}

// ============================================================================
// SafetyController C Exports
// ============================================================================

/**
 * @brief Create a new SafetyController with default limits
 * @return Opaque pointer to SafetyController object
 */
DRONE_CONTROL_API void* SafetyController_new() {
    return new SafetyController();
}

/**
 * @brief Create a new SafetyController with custom limits
 * @param min_alt Minimum altitude (meters)
 * @param max_alt Maximum altitude (meters)
 * @param geofence Geofence radius (meters)
 * @param min_bat Minimum battery percentage
 * @return Opaque pointer to SafetyController object
 */
DRONE_CONTROL_API void* SafetyController_newWithLimits(float min_alt, float max_alt,
                                      float geofence, int min_bat) {
    SafetyLimits limits(min_alt, max_alt, geofence, min_bat);
    return new SafetyController(limits);
}

/**
 * @brief Delete a SafetyController instance
 * @param ptr Pointer to SafetyController object
 */
DRONE_CONTROL_API void SafetyController_delete(void* ptr) {
    delete static_cast<SafetyController*>(ptr);
}

/**
 * @brief Check altitude
 * @param ptr Pointer to SafetyController object
 * @param altitude Current altitude (meters)
 * @return 1 if within limits, 0 otherwise
 */
DRONE_CONTROL_API int SafetyController_checkAltitude(void* ptr, float altitude) {
    if (!ptr) return 0;

    SafetyController* safety = static_cast<SafetyController*>(ptr);
    return safety->checkAltitude(altitude) ? 1 : 0;
}

/**
 * @brief Check geofence
 * @param ptr Pointer to SafetyController object
 * @param x Current X position
 * @param y Current Y position
 * @param z Current Z position (altitude)
 * @param origin_x Origin X position
 * @param origin_y Origin Y position
 * @param origin_z Origin Z position
 * @return 1 if within geofence, 0 otherwise
 */
DRONE_CONTROL_API int SafetyController_checkGeofence(void* ptr,
                                    float x, float y, float z,
                                    float origin_x, float origin_y, float origin_z) {
    if (!ptr) return 0;

    SafetyController* safety = static_cast<SafetyController*>(ptr);
    Position current(x, y, z);
    Position origin(origin_x, origin_y, origin_z);

    return safety->checkGeofence(current, origin) ? 1 : 0;
}

/**
 * @brief Check battery level
 * @param ptr Pointer to SafetyController object
 * @param battery_level Current battery percentage (0-100)
 * @return 1 if battery is safe, 0 otherwise
 */
DRONE_CONTROL_API int SafetyController_checkBattery(void* ptr, int battery_level) {
    if (!ptr) return 0;

    SafetyController* safety = static_cast<SafetyController*>(ptr);
    return safety->checkBattery(battery_level) ? 1 : 0;
}

/**
 * @brief Check if auto-land should be triggered
 * @param ptr Pointer to SafetyController object
 * @param battery_level Current battery percentage (0-100)
 * @param connection_lost Whether connection is lost (1=lost, 0=ok)
 * @return 1 if should auto-land, 0 otherwise
 */
DRONE_CONTROL_API int SafetyController_shouldAutoLand(void* ptr, int battery_level, int connection_lost) {
    if (!ptr) return 0;

    SafetyController* safety = static_cast<SafetyController*>(ptr);
    return safety->shouldAutoLand(battery_level, connection_lost != 0) ? 1 : 0;
}

} // extern "C"
