#include "Calibration.hpp"

#include <iostream>

#include "FingerAngles.hpp"

// Computes the approximate orientation sign of the palm plane.
//
// We use:
// - wrist
// - base of index finger
// - base of pinky finger
//
// The sign changes when the hand orientation flips.
double palmNormalSign(const std::vector<Landmark>& lm) {
    Landmark wrist = lm[0];
    Landmark indexBase = lm[5];
    Landmark pinkyBase = lm[17];

    double v1x = indexBase.x - wrist.x;
    double v1y = indexBase.y - wrist.y;

    double v2x = pinkyBase.x - wrist.x;
    double v2y = pinkyBase.y - wrist.y;

    double crossZ = v1x * v2y - v1y * v2x;

    if (crossZ >= 0.0) {
        return 1.0;
    } else {
        return -1.0;
    }
}

// Saves the current orientation as "palm".
void calibratePalm(
    HandCalibration& calibration,
    const std::vector<Landmark>& lm
) {
    calibration.palmSign = palmNormalSign(lm);
    calibration.palmCalibrated = true;

    std::cout << "[CALIBRATION] Palm orientation saved." << std::endl;
}

// Saves the angles of the fully open hand.
void calibrateOpenHand(
    HandCalibration& calibration,
    const std::vector<Landmark>& lm
) {
    std::map<std::string, double> angles = getCurrentFingerAngles(lm);

    for (const auto& item : angles) {
        const std::string& fingerName = item.first;
        double angle = item.second;

        calibration.fingers[fingerName].extendedAngle = angle;
    }

    std::cout << "[CALIBRATION] Open hand angles saved." << std::endl;
}

// Saves the angles of the fully closed fist.
void calibrateFist(
    HandCalibration& calibration,
    const std::vector<Landmark>& lm
) {
    std::map<std::string, double> angles = getCurrentFingerAngles(lm);

    for (const auto& item : angles) {
        const std::string& fingerName = item.first;
        double angle = item.second;

        calibration.fingers[fingerName].fistAngle = angle;
        calibration.fingers[fingerName].calibrated = true;
    }

    std::cout << "[CALIBRATION] Fist angles saved." << std::endl;
}

std::string classifyPalmBack(
    const std::vector<Landmark>& lm,
    const HandCalibration& calibration
) {
    if (!calibration.palmCalibrated) {
        return "not calibrated";
    }

    double currentSign = palmNormalSign(lm);

    if (currentSign == calibration.palmSign) {
        return "palm";
    } else {
        return "back of hand";
    }
}
