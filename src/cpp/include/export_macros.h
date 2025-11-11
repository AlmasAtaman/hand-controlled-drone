/**
 * @file export_macros.h
 * @brief Cross-platform DLL/shared library export macros
 *
 * This header provides platform-specific macros for exporting symbols
 * from the shared library. On Windows, uses __declspec(dllexport/dllimport),
 * on other platforms, uses default visibility.
 *
 * @author Gesture Drone Control System
 * @date 2025-11-07
 */

#ifndef EXPORT_MACROS_H
#define EXPORT_MACROS_H

// Platform detection and export/import macros
#ifdef _WIN32
  // Windows: Use __declspec for DLL export/import
  #ifdef BUILDING_DRONE_CONTROL
    // Building the library - export symbols
    #define DRONE_CONTROL_API __declspec(dllexport)
  #else
    // Using the library - import symbols
    #define DRONE_CONTROL_API __declspec(dllimport)
  #endif
#else
  // Linux/macOS/Unix: Use default visibility
  #ifdef __GNUC__
    // GCC/Clang: Explicitly set visibility
    #define DRONE_CONTROL_API __attribute__((visibility("default")))
  #else
    // Other compilers: No special decoration needed
    #define DRONE_CONTROL_API
  #endif
#endif

#endif // EXPORT_MACROS_H
