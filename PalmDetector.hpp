#pragma once

#include <opencv2/opencv.hpp>

#include <string>
#include <vector>

#include "TFLiteModel.hpp"
#include "PalmDetectionTypes.hpp"

class PalmDetector {
private:
    TFLiteModel model;
    bool loaded = false;
    int inputWidth = 0;
    int inputHeight = 0;
    std::vector<Anchor> anchors;
    float scoreThreshold = 0.65f;
    float nmsThreshold = 0.30f;

private:
    std::vector<Anchor> generateAnchors() const;
    std::vector<float> preprocess(const cv::Mat& frame) const;
    float sigmoid(float x) const;
    float intersectionOverUnion(const cv::Rect2f& a, const cv::Rect2f& b) const;
    std::vector<PalmDetection> nonMaximumSuppression(const std::vector<PalmDetection>& detections) const;
    PalmDetection decodeDetection(
        const std::vector<float>& boxData,
        const std::vector<float>& scoreData,
        int anchorIndex,
        int boxSize,
        int scoreSize,
        const cv::Size& frameSize
    ) const;
    cv::RotatedRect detectionToRotatedROI(const PalmDetection& detection, const cv::Size& frameSize) const;

public:
    bool load(const std::string& modelPath);
    bool detectBest(const cv::Mat& frame, PalmDetection& bestDetection);
};
