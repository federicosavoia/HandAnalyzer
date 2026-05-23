#include "FingerAngles.hpp"

#include "MathUtils.hpp"

// Returns the main bending angle for a long finger.
// For index, middle, ring, and pinky we mainly use the PIP joint.
double getLongFingerMainAngle(
    const std::vector<Landmark>& lm,
    int mcp,
    int pip,
    int dip
) {
    return angleABC(lm[mcp], lm[pip], lm[dip]);
}

// Returns the main bending angle for the thumb.
// The thumb is anatomically different, so we use the IP angle.
double getThumbMainAngle(const std::vector<Landmark>& lm) {
    return angleABC(lm[2], lm[3], lm[4]);
}

// Gets the current main angle for every finger.
std::map<std::string, double> getCurrentFingerAngles(
    const std::vector<Landmark>& lm
) {
    std::map<std::string, double> angles;

    angles["Thumb"] = getThumbMainAngle(lm);
    angles["Index"] = getLongFingerMainAngle(lm, 5, 6, 7);
    angles["Middle"] = getLongFingerMainAngle(lm, 9, 10, 11);
    angles["Ring"] = getLongFingerMainAngle(lm, 13, 14, 15);
    angles["Pinky"] = getLongFingerMainAngle(lm, 17, 18, 19);

    return angles;
}
