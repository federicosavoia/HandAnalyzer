#pragma once

#include <vector>
#include <map>
#include <string>

#include "Landmark.hpp"

double getLongFingerMainAngle(
    const std::vector<Landmark>& lm,
    int mcp,
    int pip,
    int dip
);

double getThumbMainAngle(const std::vector<Landmark>& lm);

std::map<std::string, double> getCurrentFingerAngles(
    const std::vector<Landmark>& lm
);
