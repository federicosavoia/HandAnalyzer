#pragma once

#include <opencv2/opencv.hpp>
#include <vector>

struct Anchor {
    float xCenter = 0.0f;
    float yCenter = 0.0f;
    float width = 1.0f;
    float height = 1.0f;
};

struct PalmDetection {
    float score = 0.0f;
    cv::Rect2f bbox;
    std::vector<cv::Point2f> keypoints;
    cv::RotatedRect rotatedROI;
};
