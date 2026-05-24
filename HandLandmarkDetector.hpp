#pragma once

#include <opencv2/opencv.hpp>

#include <string>
#include <vector>

#include "Landmark.hpp"
#include "PalmDetectionTypes.hpp"
#include "TFLiteModel.hpp"

class HandLandmarkDetector {
private:
    TFLiteModel model;
    bool loaded = false;

private:
    std::vector<float> preprocessRotatedROI(
        const cv::Mat& frame,
        const cv::RotatedRect& rotatedROI,
        int inputWidth,
        int inputHeight,
        cv::Mat& inverseTransform
    ) const;

    cv::Point2f mapPointBackToFrame(
        float x,
        float y,
        const cv::Mat& inverseTransform
    ) const;

    float normalizeCoordinate(float value, int inputSize) const;

public:
    bool load(const std::string& modelPath);

    bool detectInPalmROI(
        const cv::Mat& frame,
        const PalmDetection& palm,
        std::vector<Landmark>& landmarks,
        float& confidence
    );
};
