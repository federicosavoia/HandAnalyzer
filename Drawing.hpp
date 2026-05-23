#pragma once

#include <opencv2/opencv.hpp>
#include <vector>
#include <map>
#include <string>

#include "Landmark.hpp"
#include "HandTypes.hpp"

void drawLandmarks(
    cv::Mat& frame,
    const std::vector<Landmark>& lm
);

void drawAnalysis(
    cv::Mat& frame,
    const std::string& view,
    const std::map<std::string, FingerState>& fingerStates,
    const HandCalibration& calibration
);
