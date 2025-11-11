/**
 * @file command_processor.h
 * @brief Command validation and processing for drone control
 *
 * This module provides command validation, rate limiting, and value smoothing
 * for safe drone operation. It ensures commands are valid for the current
 * flight state and enforces timing constraints to prevent command spam.
 *
 * @author Gesture Drone Control System
 * @date 2025-11-07
 */

#ifndef COMMAND_PROCESSOR_H
#define COMMAND_PROCESSOR_H

#include <string>
#include <map>
#include <chrono>

namespace drone_control {

/**
 * @class CommandProcessor
 * @brief Validates and processes drone control commands
 *
 * The CommandProcessor class provides command validation based on flight state,
 * rate limiting to prevent command spam, and value smoothing for stable control.
 *
 * Example usage:
 * @code
 *   CommandProcessor processor;
 *   if (processor.validateCommand("takeoff", false) && processor.checkRateLimit()) {
 *       // Execute takeoff command
 *   }
 * @endcode
 */
class CommandProcessor {
public:
    /**
     * @brief Default constructor
     *
     * Initializes the command processor with default rate limit (200ms) and
     * sets up the valid commands map.
     */
    CommandProcessor();

    /**
     * @brief Validates a command based on current flight state
     *
     * Checks if the command exists and is appropriate for the current flight
     * state. Some commands require the drone to be flying, while others require
     * it to be landed.
     *
     * Flight-required commands: move_up, move_down, move_left, move_right,
     *                          move_forward, move_backward, land
     * Ground-required commands: takeoff
     * Always valid: idle
     *
     * @param command The command name to validate
     * @param is_flying Whether the drone is currently flying
     * @return true if command is valid for current state, false otherwise
     *
     * @note Prints error message to stderr if command is invalid
     */
    bool validateCommand(const std::string& command, bool is_flying) const;

    /**
     * @brief Checks if enough time has passed since last command
     *
     * Enforces a minimum time interval between commands to prevent
     * command spam and ensure stable drone operation.
     *
     * @return true if rate limit allows command, false otherwise
     *
     * @note Updates last_command_time_ when returning true
     * @note Default rate limit is 200ms
     */
    bool checkRateLimit();

    /**
     * @brief Applies exponential smoothing to a value
     *
     * Uses exponential moving average to smooth control values for
     * more stable drone movement. Formula: alpha*target + (1-alpha)*current
     *
     * @param current Current value
     * @param target Target value
     * @param alpha Smoothing factor (0.0-1.0), higher = faster response
     * @return Smoothed value between current and target
     *
     * @note Alpha of 0.3 gives smooth transitions, 1.0 gives instant change
     */
    float smoothValue(float current, float target, float alpha = 0.3f) const;

    /**
     * @brief Get the current rate limit in milliseconds
     *
     * @return Rate limit duration in milliseconds
     */
    std::chrono::milliseconds getRateLimit() const { return rate_limit_; }

    /**
     * @brief Set a new rate limit
     *
     * @param limit_ms New rate limit in milliseconds
     */
    void setRateLimit(std::chrono::milliseconds limit_ms) { rate_limit_ = limit_ms; }

private:
    /// Last time a command was processed
    std::chrono::steady_clock::time_point last_command_time_;

    /// Minimum time between commands
    std::chrono::milliseconds rate_limit_;

    /// Map of valid commands to whether they require flying state
    /// Key: command name, Value: true if requires flying, false if requires landed
    std::map<std::string, bool> valid_commands_;

    /**
     * @brief Initialize the valid commands map
     *
     * Sets up which commands require flying state and which require landed state.
     */
    void initializeCommands();
};

} // namespace drone_control

#endif // COMMAND_PROCESSOR_H
