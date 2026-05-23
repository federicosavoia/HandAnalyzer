#pragma once

#include <map>
#include <string>
#include <vector>

#include "Landmark.hpp"
#include "HandTypes.hpp"

FingerState calculateFingerState(
    const std::string& fingerName,
    double currentAngle,
    const HandCalibration& calibration
);

std::map<std::string, FingerState> analyzeFingersWithCalibration(
    const std::vector<Landmark>& lm,
    const HandCalibration& calibration
);
