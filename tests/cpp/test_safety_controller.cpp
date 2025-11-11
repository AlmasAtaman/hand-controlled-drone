/**
 * @file test_safety_controller.cpp
 * @brief Unit tests for SafetyController class
 *
 * @author Gesture Drone Control System
 * @date 2025-11-07
 */

#include "safety_controller.h"
#include <gtest/gtest.h>

using namespace drone_control;

/**
 * @class SafetyControllerTest
 * @brief Test fixture for SafetyController tests
 */
class SafetyControllerTest : public ::testing::Test {
protected:
    SafetyController safety;
    Position origin;

    void SetUp() override {
        // Default origin at (0, 0, 0)
        origin = Position(0.0f, 0.0f, 0.0f);
    }
};

// ============================================================================
// Altitude Tests
// ============================================================================

/**
 * @test AltitudeWithinLimits
 * @brief Test that valid altitudes pass the check
 */
TEST_F(SafetyControllerTest, AltitudeWithinLimits) {
    // Test various valid altitudes
    EXPECT_TRUE(safety.checkAltitude(0.3f));  // Min altitude
    EXPECT_TRUE(safety.checkAltitude(1.0f));  // Low altitude
    EXPECT_TRUE(safety.checkAltitude(2.5f));  // Mid altitude
    EXPECT_TRUE(safety.checkAltitude(5.0f));  // Max altitude
}

/**
 * @test AltitudeTooLow
 * @brief Test that altitudes below minimum are rejected
 */
TEST_F(SafetyControllerTest, AltitudeTooLow) {
    EXPECT_FALSE(safety.checkAltitude(0.1f));   // Below minimum
    EXPECT_FALSE(safety.checkAltitude(0.0f));   // At ground
    EXPECT_FALSE(safety.checkAltitude(-0.5f));  // Below ground
}

/**
 * @test AltitudeTooHigh
 * @brief Test that altitudes above maximum are rejected
 */
TEST_F(SafetyControllerTest, AltitudeTooHigh) {
    EXPECT_FALSE(safety.checkAltitude(5.5f));   // Slightly over
    EXPECT_FALSE(safety.checkAltitude(10.0f));  // Well over
    EXPECT_FALSE(safety.checkAltitude(100.0f)); // Very high
}

/**
 * @test AltitudeBoundaries
 * @brief Test altitude boundary conditions
 */
TEST_F(SafetyControllerTest, AltitudeBoundaries) {
    const SafetyLimits& limits = safety.getLimits();

    // Test exact boundaries
    EXPECT_TRUE(safety.checkAltitude(limits.min_altitude));
    EXPECT_TRUE(safety.checkAltitude(limits.max_altitude));

    // Test just outside boundaries
    EXPECT_FALSE(safety.checkAltitude(limits.min_altitude - 0.01f));
    EXPECT_FALSE(safety.checkAltitude(limits.max_altitude + 0.01f));
}

// ============================================================================
// Geofence Tests
// ============================================================================

/**
 * @test GeofenceWithinBounds
 * @brief Test that positions within geofence pass
 */
TEST_F(SafetyControllerTest, GeofenceWithinBounds) {
    // Positions well within 5m radius
    EXPECT_TRUE(safety.checkGeofence(Position(0.0f, 0.0f, 1.0f), origin));
    EXPECT_TRUE(safety.checkGeofence(Position(2.0f, 2.0f, 1.0f), origin));
    EXPECT_TRUE(safety.checkGeofence(Position(3.0f, 0.0f, 2.0f), origin));
    EXPECT_TRUE(safety.checkGeofence(Position(0.0f, 4.0f, 1.5f), origin));
}

/**
 * @test GeofenceAtBoundary
 * @brief Test positions at geofence boundary
 */
TEST_F(SafetyControllerTest, GeofenceAtBoundary) {
    // Position exactly at 5m radius
    EXPECT_TRUE(safety.checkGeofence(Position(5.0f, 0.0f, 1.0f), origin));
    EXPECT_TRUE(safety.checkGeofence(Position(0.0f, 5.0f, 1.0f), origin));

    // Position at 5m using Pythagorean theorem: 3-4-5 triangle
    EXPECT_TRUE(safety.checkGeofence(Position(3.0f, 4.0f, 1.0f), origin));
}

/**
 * @test GeofenceOutOfBounds
 * @brief Test that positions outside geofence are rejected
 */
TEST_F(SafetyControllerTest, GeofenceOutOfBounds) {
    // Positions beyond 5m radius
    EXPECT_FALSE(safety.checkGeofence(Position(10.0f, 0.0f, 1.0f), origin));
    EXPECT_FALSE(safety.checkGeofence(Position(0.0f, 10.0f, 1.0f), origin));
    EXPECT_FALSE(safety.checkGeofence(Position(6.0f, 6.0f, 1.0f), origin));
    EXPECT_FALSE(safety.checkGeofence(Position(-8.0f, 0.0f, 1.0f), origin));
}

/**
 * @test GeofenceIgnoresAltitude
 * @brief Test that geofence is 2D only (ignores Z coordinate)
 */
TEST_F(SafetyControllerTest, GeofenceIgnoresAltitude) {
    // Same XY position at different altitudes should give same result
    Position pos1(3.0f, 0.0f, 0.5f);
    Position pos2(3.0f, 0.0f, 10.0f);

    bool result1 = safety.checkGeofence(pos1, origin);
    bool result2 = safety.checkGeofence(pos2, origin);

    EXPECT_EQ(result1, result2);
    EXPECT_TRUE(result1); // Both should pass (3m from origin)
}

/**
 * @test GeofenceWithDifferentOrigin
 * @brief Test geofence with non-zero origin
 */
TEST_F(SafetyControllerTest, GeofenceWithDifferentOrigin) {
    Position custom_origin(5.0f, 5.0f, 0.0f);

    // Position close to custom origin
    EXPECT_TRUE(safety.checkGeofence(Position(6.0f, 6.0f, 1.0f), custom_origin));

    // Position far from custom origin
    EXPECT_FALSE(safety.checkGeofence(Position(15.0f, 15.0f, 1.0f), custom_origin));
}

// ============================================================================
// Battery Tests
// ============================================================================

/**
 * @test BatteryNormal
 * @brief Test that normal battery levels pass
 */
TEST_F(SafetyControllerTest, BatteryNormal) {
    EXPECT_TRUE(safety.checkBattery(100)); // Full
    EXPECT_TRUE(safety.checkBattery(75));  // Good
    EXPECT_TRUE(safety.checkBattery(50));  // Half
    EXPECT_TRUE(safety.checkBattery(30));  // Low (warning but passes)
    EXPECT_TRUE(safety.checkBattery(20));  // Low
}

/**
 * @test BatteryCritical
 * @brief Test that critically low battery is rejected
 */
TEST_F(SafetyControllerTest, BatteryCritical) {
    // Below 15% minimum
    EXPECT_FALSE(safety.checkBattery(14));
    EXPECT_FALSE(safety.checkBattery(10));
    EXPECT_FALSE(safety.checkBattery(5));
    EXPECT_FALSE(safety.checkBattery(0));
}

/**
 * @test BatteryBoundary
 * @brief Test battery at exact minimum threshold
 */
TEST_F(SafetyControllerTest, BatteryBoundary) {
    const SafetyLimits& limits = safety.getLimits();

    // At minimum should pass
    EXPECT_TRUE(safety.checkBattery(limits.min_battery));

    // Just below minimum should fail
    EXPECT_FALSE(safety.checkBattery(limits.min_battery - 1));
}

/**
 * @test BatteryCustomLimits
 * @brief Test battery with custom safety limits
 */
TEST_F(SafetyControllerTest, BatteryCustomLimits) {
    SafetyLimits custom_limits;
    custom_limits.min_battery = 25; // Higher minimum
    SafetyController custom_safety(custom_limits);

    // 20% should fail with 25% minimum
    EXPECT_FALSE(custom_safety.checkBattery(20));

    // 25% should pass
    EXPECT_TRUE(custom_safety.checkBattery(25));
}

// ============================================================================
// Auto-Land Tests
// ============================================================================

/**
 * @test AutoLandNormal
 * @brief Test that normal conditions don't trigger auto-land
 */
TEST_F(SafetyControllerTest, AutoLandNormal) {
    // Normal battery, connection OK
    EXPECT_FALSE(safety.shouldAutoLand(50, false));
    EXPECT_FALSE(safety.shouldAutoLand(100, false));
    EXPECT_FALSE(safety.shouldAutoLand(20, false));
}

/**
 * @test AutoLandLowBattery
 * @brief Test that low battery triggers auto-land
 */
TEST_F(SafetyControllerTest, AutoLandLowBattery) {
    // Battery below 10% should trigger auto-land
    EXPECT_TRUE(safety.shouldAutoLand(9, false));
    EXPECT_TRUE(safety.shouldAutoLand(5, false));
    EXPECT_TRUE(safety.shouldAutoLand(1, false));
    EXPECT_TRUE(safety.shouldAutoLand(0, false));
}

/**
 * @test AutoLandBatteryBoundary
 * @brief Test auto-land battery boundary (10%)
 */
TEST_F(SafetyControllerTest, AutoLandBatteryBoundary) {
    // At 10% should not trigger
    EXPECT_FALSE(safety.shouldAutoLand(10, false));

    // Below 10% should trigger
    EXPECT_TRUE(safety.shouldAutoLand(9, false));
}

/**
 * @test AutoLandConnectionLost
 * @brief Test that connection loss triggers auto-land
 */
TEST_F(SafetyControllerTest, AutoLandConnectionLost) {
    // Connection lost should trigger auto-land regardless of battery
    EXPECT_TRUE(safety.shouldAutoLand(100, true));
    EXPECT_TRUE(safety.shouldAutoLand(50, true));
    EXPECT_TRUE(safety.shouldAutoLand(20, true));
}

/**
 * @test AutoLandMultipleConditions
 * @brief Test auto-land with multiple critical conditions
 */
TEST_F(SafetyControllerTest, AutoLandMultipleConditions) {
    // Both low battery AND connection lost
    EXPECT_TRUE(safety.shouldAutoLand(5, true));

    // Either condition alone should trigger
    EXPECT_TRUE(safety.shouldAutoLand(5, false));  // Just low battery
    EXPECT_TRUE(safety.shouldAutoLand(50, true));  // Just connection lost
}

// ============================================================================
// Custom Limits Tests
// ============================================================================

/**
 * @test CustomLimitsConstruction
 * @brief Test SafetyController with custom limits
 */
TEST_F(SafetyControllerTest, CustomLimitsConstruction) {
    SafetyLimits custom(0.5f, 10.0f, 20.0f, 20);
    SafetyController custom_safety(custom);

    const SafetyLimits& limits = custom_safety.getLimits();

    EXPECT_FLOAT_EQ(limits.min_altitude, 0.5f);
    EXPECT_FLOAT_EQ(limits.max_altitude, 10.0f);
    EXPECT_FLOAT_EQ(limits.geofence_radius, 20.0f);
    EXPECT_EQ(limits.min_battery, 20);
}

/**
 * @test CustomLimitsEnforcement
 * @brief Test that custom limits are properly enforced
 */
TEST_F(SafetyControllerTest, CustomLimitsEnforcement) {
    SafetyLimits custom(1.0f, 3.0f, 2.0f, 30);
    SafetyController custom_safety(custom);

    // Test custom altitude limits
    EXPECT_FALSE(custom_safety.checkAltitude(0.5f));  // Below custom min
    EXPECT_TRUE(custom_safety.checkAltitude(2.0f));   // Within custom range
    EXPECT_FALSE(custom_safety.checkAltitude(5.0f));  // Above custom max

    // Test custom geofence
    EXPECT_TRUE(custom_safety.checkGeofence(Position(1.0f, 1.0f, 1.0f), origin));
    EXPECT_FALSE(custom_safety.checkGeofence(Position(3.0f, 3.0f, 1.0f), origin));

    // Test custom battery minimum
    EXPECT_FALSE(custom_safety.checkBattery(25));  // Below custom min (30%)
    EXPECT_TRUE(custom_safety.checkBattery(35));   // Above custom min
}
