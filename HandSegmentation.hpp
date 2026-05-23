#pragma once

#include <opencv2/opencv.hpp>
#include <vector>

#include "Landmark.hpp"

cv::Mat createPixelHandMaskGrabCut(
    const cv::Mat& frame,
    const std::vector<Landmark>& lm
);

cv::Mat applyMaskToFrame(
    const cv::Mat& frame,
    const cv::Mat& mask
);
