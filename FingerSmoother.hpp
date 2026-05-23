#pragma once

#include <map>
#include <string>

// Real-time hand tracking is noisy.
// The bending percentage can jump frame by frame.
// To reduce noise, we use exponential smoothing.
class FingerSmoother {
private:
    std::map<std::string, double> previousValues;
    double alpha;

public:
    FingerSmoother(double smoothingFactor = 0.35);

    double smooth(const std::string& fingerName, double currentValue);
};
