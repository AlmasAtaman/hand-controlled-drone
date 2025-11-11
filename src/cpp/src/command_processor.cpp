/**
 * @file command_processor.cpp
 * @brief Implementation of CommandProcessor class
 *
 * @author Gesture Drone Control System
 * @date 2025-11-07
 */

#include "command_processor.h"
#include <iostream>
#include <algorithm>

namespace drone_control {

CommandProcessor::CommandProcessor()
    : last_command_time_(std::chrono::steady_clock::now() - std::chrono::milliseconds(201)),
      rate_limit_(200) // 200ms minimum between commands
{
    initializeCommands();
}

void CommandProcessor::initializeCommands() {
    // Commands that require the drone to be flying (true)
    valid_commands_["move_up"] = true;
    valid_commands_["move_down"] = true;
    valid_commands_["move_left"] = true;
    valid_commands_["move_right"] = true;
    valid_commands_["move_forward"] = true;
    valid_commands_["move_backward"] = true;
    valid_commands_["land"] = true;

    // Commands that require the drone to be on the ground (false)
    valid_commands_["takeoff"] = false;

    // Commands that can be executed in any state (using true as default)
    valid_commands_["idle"] = true;
}

bool CommandProcessor::validateCommand(const std::string& command, bool is_flying) const {
    // Check if command exists
    auto it = valid_commands_.find(command);
    if (it == valid_commands_.end()) {
        std::cerr << "[CommandProcessor] ERROR: Unknown command '" << command << "'" << std::endl;
        return false;
    }

    // Special case for idle - always valid
    if (command == "idle") {
        return true;
    }

    bool requires_flying = it->second;

    // Check if flight state matches command requirements
    if (requires_flying && !is_flying) {
        std::cerr << "[CommandProcessor] ERROR: Command '" << command
                  << "' requires drone to be flying" << std::endl;
        return false;
    }

    if (!requires_flying && is_flying && command == "takeoff") {
        std::cerr << "[CommandProcessor] ERROR: Cannot takeoff - drone is already flying"
                  << std::endl;
        return false;
    }

    return true;
}

bool CommandProcessor::checkRateLimit() {
    auto now = std::chrono::steady_clock::now();
    auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        now - last_command_time_
    );

    if (elapsed < rate_limit_) {
        // Rate limit not met - too soon
        return false;
    }

    // Update last command time
    last_command_time_ = now;
    return true;
}

float CommandProcessor::smoothValue(float current, float target, float alpha) const {
    // Clamp alpha to valid range [0, 1]
    alpha = std::max(0.0f, std::min(1.0f, alpha));

    // Apply exponential moving average
    // Formula: smoothed = alpha * target + (1 - alpha) * current
    return alpha * target + (1.0f - alpha) * current;
}

} // namespace drone_control
