#pragma once

#include <opencv2/opencv.hpp>

#include "Landmark.hpp"

cv::Point toPixel(const Landmark& lm, int width, int height);

double clampDouble(double value, double minValue, double maxValue);

double angleABC(const Landmark& A, const Landmark& B, const Landmark& C);
