#pragma once

#include <vector>
#include <string>

#include "Landmark.hpp"
#include "HandTypes.hpp"

double palmNormalSign(const std::vector<Landmark>& lm);

void calibratePalm(
    HandCalibration& calibration,
    const std::vector<Landmark>& lm
);

void calibrateOpenHand(
    HandCalibration& calibration,
    const std::vector<Landmark>& lm
);

void calibrateFist(
    HandCalibration& calibration,
    const std::vector<Landmark>& lm
);

std::string classifyPalmBack(
    const std::vector<Landmark>& lm,
    const HandCalibration& calibration
);
