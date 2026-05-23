#include "FingerAnalysis.hpp"

#include <cmath>

#include "FingerAngles.hpp"
#include "MathUtils.hpp"

// Converts the current angle into a bending percentage using calibration.
FingerState calculateFingerState(
    const std::string& fingerName,
    double currentAngle,
    const HandCalibration& calibration
) {
    FingerState state;
    state.currentAngle = currentAngle;

    auto it = calibration.fingers.find(fingerName);

    if (it == calibration.fingers.end() || !it->second.calibrated) {
        state.bent = false;
        state.bendPercent = 0.0;
        return state;
    }

    double extended = it->second.extendedAngle;
    double fist = it->second.fistAngle;

    double denominator = extended - fist;

    if (std::abs(denominator) < 1e-6) {
        state.bendPercent = 0.0;
    } else {
        state.bendPercent =
            ((extended - currentAngle) / denominator) * 100.0;
    }

    state.bendPercent = clampDouble(state.bendPercent, 0.0, 100.0);

    // Threshold used to decide if the finger is considered bent.
    state.bent = state.bendPercent > 35.0;

    return state;
}

// Analyzes all fingers using calibration.
std::map<std::string, FingerState> analyzeFingersWithCalibration(
    const std::vector<Landmark>& lm,
    const HandCalibration& calibration
) {
    std::map<std::string, FingerState> results;

    std::map<std::string, double> currentAngles = getCurrentFingerAngles(lm);

    for (const auto& item : currentAngles) {
        const std::string& fingerName = item.first;
        double angle = item.second;

        results[fingerName] = calculateFingerState(
            fingerName,
            angle,
            calibration
        );
    }

    return results;
}
