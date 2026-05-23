#pragma once

#include <opencv2/opencv.hpp>
#include <vector>

#include "HandTypes.hpp"

// This is the only function that depends on your MediaPipe installation.
//
// You must connect this function to MediaPipe Hand Landmarker.
//
// It must return:
//
// - landmarks: 21 points
// - handedness: "Right" or "Left"
// - confidence: score
std::vector<HandDetection> detectHandsWithMediaPipe(
    const cv::Mat& frame
);
