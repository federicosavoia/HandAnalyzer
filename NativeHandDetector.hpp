#pragma once

#include <opencv2/opencv.hpp>

#include <string>
#include <vector>

#include "HandTypes.hpp"
#include "PalmDetector.hpp"
#include "HandLandmarkDetector.hpp"

class NativeHandDetector {
private:
    PalmDetector palmDetector;
    HandLandmarkDetector landmarkDetector;
    bool ready = false;

public:
    bool initialize(
        const std::string& palmModelPath,
        const std::string& handLandmarkModelPath
    );

    std::vector<HandDetection> detect(const cv::Mat& frame);
};
