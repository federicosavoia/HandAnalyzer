#include "MathUtils.hpp"

#include <cmath>
#include <algorithm>

// Converts a normalized landmark into an image pixel.
cv::Point toPixel(const Landmark& lm, int width, int height) {
    return cv::Point(
        static_cast<int>(lm.x * width),
        static_cast<int>(lm.y * height)
    );
}

// Clamps a value between a minimum and a maximum.
double clampDouble(double value, double minValue, double maxValue) {
    return std::max(minValue, std::min(maxValue, value));
}

// Calculates the angle ABC.
// B is the vertex of the angle.
double angleABC(const Landmark& A, const Landmark& B, const Landmark& C) {
    double ABx = A.x - B.x;
    double ABy = A.y - B.y;
    double ABz = A.z - B.z;

    double CBx = C.x - B.x;
    double CBy = C.y - B.y;
    double CBz = C.z - B.z;

    double dot = ABx * CBx + ABy * CBy + ABz * CBz;

    double normAB = std::sqrt(ABx * ABx + ABy * ABy + ABz * ABz);
    double normCB = std::sqrt(CBx * CBx + CBy * CBy + CBz * CBz);

    if (normAB == 0.0 || normCB == 0.0) {
        return 180.0;
    }

    double cosTheta = dot / (normAB * normCB);

    // Numerical safety.
    cosTheta = clampDouble(cosTheta, -1.0, 1.0);

    double angleRad = std::acos(cosTheta);
    double angleDeg = angleRad * 180.0 / CV_PI;

    return angleDeg;
}
