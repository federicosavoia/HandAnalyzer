#include "FingerSmoother.hpp"

FingerSmoother::FingerSmoother(double smoothingFactor) {
    alpha = smoothingFactor;
}

double FingerSmoother::smooth(const std::string& fingerName, double currentValue) {
    if (previousValues.find(fingerName) == previousValues.end()) {
        previousValues[fingerName] = currentValue;
        return currentValue;
    }

    double previous = previousValues[fingerName];

    double smoothed =
        alpha * currentValue +
        (1.0 - alpha) * previous;

    previousValues[fingerName] = smoothed;

    return smoothed;
}
