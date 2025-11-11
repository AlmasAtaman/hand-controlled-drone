/**
 * @file test_command_processor.cpp
 * @brief Unit tests for CommandProcessor class
 *
 * @author Gesture Drone Control System
 * @date 2025-11-07
 */

#include "command_processor.h"
#include <gtest/gtest.h>
#include <thread>
#include <chrono>

using namespace drone_control;

/**
 * @class CommandProcessorTest
 * @brief Test fixture for CommandProcessor tests
 */
class CommandProcessorTest : public ::testing::Test {
protected:
    CommandProcessor processor;
};

// ============================================================================
// Command Validation Tests
// ============================================================================

/**
 * @test ValidateValidCommand
 * @brief Test that valid commands in correct flight state are accepted
 */
TEST_F(CommandProcessorTest, ValidateValidCommand) {
    // Movement commands should be valid when flying
    EXPECT_TRUE(processor.validateCommand("move_up", true));
    EXPECT_TRUE(processor.validateCommand("move_down", true));
    EXPECT_TRUE(processor.validateCommand("move_left", true));
    EXPECT_TRUE(processor.validateCommand("move_right", true));
    EXPECT_TRUE(processor.validateCommand("move_forward", true));
    EXPECT_TRUE(processor.validateCommand("move_backward", true));
    EXPECT_TRUE(processor.validateCommand("land", true));
}

/**
 * @test ValidateTakeoffWhenFlying
 * @brief Test that takeoff command is rejected when already flying
 */
TEST_F(CommandProcessorTest, ValidateTakeoffWhenFlying) {
    // Takeoff should fail when already flying
    EXPECT_FALSE(processor.validateCommand("takeoff", true));
}

/**
 * @test ValidateTakeoffWhenLanded
 * @brief Test that takeoff command is accepted when on ground
 */
TEST_F(CommandProcessorTest, ValidateTakeoffWhenLanded) {
    // Takeoff should succeed when not flying
    EXPECT_TRUE(processor.validateCommand("takeoff", false));
}

/**
 * @test ValidateMoveWhenNotFlying
 * @brief Test that movement commands are rejected when not flying
 */
TEST_F(CommandProcessorTest, ValidateMoveWhenNotFlying) {
    // Movement commands should fail when not flying
    EXPECT_FALSE(processor.validateCommand("move_up", false));
    EXPECT_FALSE(processor.validateCommand("move_down", false));
    EXPECT_FALSE(processor.validateCommand("move_left", false));
    EXPECT_FALSE(processor.validateCommand("move_right", false));
    EXPECT_FALSE(processor.validateCommand("move_forward", false));
    EXPECT_FALSE(processor.validateCommand("move_backward", false));
}

/**
 * @test ValidateIdleCommand
 * @brief Test that idle command is always valid
 */
TEST_F(CommandProcessorTest, ValidateIdleCommand) {
    // Idle should be valid in any state
    EXPECT_TRUE(processor.validateCommand("idle", true));
    EXPECT_TRUE(processor.validateCommand("idle", false));
}

/**
 * @test ValidateUnknownCommand
 * @brief Test that unknown commands are rejected
 */
TEST_F(CommandProcessorTest, ValidateUnknownCommand) {
    // Unknown commands should fail
    EXPECT_FALSE(processor.validateCommand("invalid_command", true));
    EXPECT_FALSE(processor.validateCommand("flip", false));
    EXPECT_FALSE(processor.validateCommand("", true));
}

// ============================================================================
// Rate Limiting Tests
// ============================================================================

/**
 * @test RateLimiting
 * @brief Test that rate limit enforces minimum time between commands
 */
TEST_F(CommandProcessorTest, RateLimiting) {
    // First command should pass
    EXPECT_TRUE(processor.checkRateLimit());

    // Immediate second command should fail (within 200ms)
    EXPECT_FALSE(processor.checkRateLimit());

    // Wait for rate limit to expire (250ms > 200ms)
    std::this_thread::sleep_for(std::chrono::milliseconds(250));

    // Command should now pass
    EXPECT_TRUE(processor.checkRateLimit());
}

/**
 * @test RateLimitMultipleCommands
 * @brief Test rate limiting across multiple rapid commands
 */
TEST_F(CommandProcessorTest, RateLimitMultipleCommands) {
    // First command passes
    EXPECT_TRUE(processor.checkRateLimit());

    // Try 5 rapid commands - all should fail
    for (int i = 0; i < 5; ++i) {
        EXPECT_FALSE(processor.checkRateLimit());
    }

    // Wait and verify recovery
    std::this_thread::sleep_for(std::chrono::milliseconds(250));
    EXPECT_TRUE(processor.checkRateLimit());
}

// ============================================================================
// Value Smoothing Tests
// ============================================================================

/**
 * @test CommandSmoothing
 * @brief Test exponential smoothing function
 */
TEST_F(CommandProcessorTest, CommandSmoothing) {
    // Test with alpha = 0.3
    float current = 0.0f;
    float target = 10.0f;
    float alpha = 0.3f;

    float smoothed = processor.smoothValue(current, target, alpha);

    // Expected: 0.3 * 10 + 0.7 * 0 = 3.0
    EXPECT_FLOAT_EQ(smoothed, 3.0f);
}

/**
 * @test SmoothingWithDifferentAlpha
 * @brief Test smoothing with various alpha values
 */
TEST_F(CommandProcessorTest, SmoothingWithDifferentAlpha) {
    float current = 5.0f;
    float target = 10.0f;

    // Alpha = 0 should return current value
    EXPECT_FLOAT_EQ(processor.smoothValue(current, target, 0.0f), 5.0f);

    // Alpha = 1 should return target value
    EXPECT_FLOAT_EQ(processor.smoothValue(current, target, 1.0f), 10.0f);

    // Alpha = 0.5 should return average
    EXPECT_FLOAT_EQ(processor.smoothValue(current, target, 0.5f), 7.5f);
}

/**
 * @test SmoothingAlphaClamping
 * @brief Test that alpha is clamped to valid range [0, 1]
 */
TEST_F(CommandProcessorTest, SmoothingAlphaClamping) {
    float current = 5.0f;
    float target = 10.0f;

    // Alpha > 1 should be clamped to 1
    EXPECT_FLOAT_EQ(processor.smoothValue(current, target, 2.0f), 10.0f);

    // Alpha < 0 should be clamped to 0
    EXPECT_FLOAT_EQ(processor.smoothValue(current, target, -1.0f), 5.0f);
}

/**
 * @test SmoothingConvergence
 * @brief Test that smoothing converges to target over iterations
 */
TEST_F(CommandProcessorTest, SmoothingConvergence) {
    float current = 0.0f;
    float target = 100.0f;
    float alpha = 0.3f;

    // Apply smoothing 10 times
    for (int i = 0; i < 10; ++i) {
        current = processor.smoothValue(current, target, alpha);
    }

    // After 10 iterations, should be close to target
    EXPECT_GT(current, 90.0f);  // Should be > 90% of target
    EXPECT_LT(current, 100.0f); // But not quite at target yet
}
