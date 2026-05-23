#pragma once

#include <vector>
#include <string>
#include <map>

#include "Landmark.hpp"

// Result of one detected hand.
struct HandDetection {
    std::vector<Landmark> landmarks;   // 21 landmarks
    std::string handedness;            // "Right" or "Left"
    float confidence;                  // detection confidence
};

// Result for one finger.
struct FingerState {
    bool bent = false;
    double bendPercent = 0.0;
    double currentAngle = 0.0;
};

// Calibration data for one finger.
struct FingerCalibration {
    double extendedAngle = 0.0;   // angle when hand is open
    double fistAngle = 0.0;       // angle when hand is closed
    bool calibrated = false;
};

// Full hand calibration.
struct HandCalibration {
    std::map<std::string, FingerCalibration> fingers;

    double palmSign = 0.0;
    bool palmCalibrated = false;
};
