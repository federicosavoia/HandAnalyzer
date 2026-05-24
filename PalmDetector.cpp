#include "PalmDetector.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

bool PalmDetector::load(const std::string& modelPath) {
    loaded = model.load(modelPath);

    if (!loaded) {
        std::cerr << "[PalmDetector] Error: model loading failed." << std::endl;
        return false;
    }

    inputWidth = model.getInputWidth();
    inputHeight = model.getInputHeight();

    if (inputWidth <= 0 || inputHeight <= 0) {
        std::cerr << "[PalmDetector] Error: invalid model input shape." << std::endl;
        return false;
    }

    anchors = generateAnchors();

    std::cout << "[PalmDetector] Input size: " << inputWidth << " x " << inputHeight << std::endl;
    std::cout << "[PalmDetector] Generated anchors: " << anchors.size() << std::endl;

    return true;
}

std::vector<Anchor> PalmDetector::generateAnchors() const {
    std::vector<Anchor> generated;
    std::vector<int> strides = {8, 16, 16, 16};

    for (int stride : strides) {
        int featureMapWidth = static_cast<int>(std::ceil(static_cast<float>(inputWidth) / stride));
        int featureMapHeight = static_cast<int>(std::ceil(static_cast<float>(inputHeight) / stride));

        for (int y = 0; y < featureMapHeight; y++) {
            for (int x = 0; x < featureMapWidth; x++) {
                Anchor a;
                a.xCenter = (static_cast<float>(x) + 0.5f) / static_cast<float>(featureMapWidth);
                a.yCenter = (static_cast<float>(y) + 0.5f) / static_cast<float>(featureMapHeight);
                a.width = 1.0f;
                a.height = 1.0f;
                generated.push_back(a);
            }
        }
    }

    return generated;
}

std::vector<float> PalmDetector::preprocess(const cv::Mat& frame) const {
    cv::Mat rgb;
    cv::cvtColor(frame, rgb, cv::COLOR_BGR2RGB);

    cv::Mat resized;
    cv::resize(rgb, resized, cv::Size(inputWidth, inputHeight));

    cv::Mat floatImage;
    resized.convertTo(floatImage, CV_32FC3, 1.0 / 255.0);

    std::vector<float> inputData;
    inputData.reserve(inputWidth * inputHeight * 3);

    for (int y = 0; y < inputHeight; y++) {
        for (int x = 0; x < inputWidth; x++) {
            cv::Vec3f pixel = floatImage.at<cv::Vec3f>(y, x);
            inputData.push_back(pixel[0]);
            inputData.push_back(pixel[1]);
            inputData.push_back(pixel[2]);
        }
    }

    return inputData;
}

float PalmDetector::sigmoid(float x) const {
    return 1.0f / (1.0f + std::exp(-x));
}

float PalmDetector::intersectionOverUnion(const cv::Rect2f& a, const cv::Rect2f& b) const {
    float x1 = std::max(a.x, b.x);
    float y1 = std::max(a.y, b.y);
    float x2 = std::min(a.x + a.width, b.x + b.width);
    float y2 = std::min(a.y + a.height, b.y + b.height);

    float intersectionWidth = std::max(0.0f, x2 - x1);
    float intersectionHeight = std::max(0.0f, y2 - y1);
    float intersectionArea = intersectionWidth * intersectionHeight;
    float unionArea = a.area() + b.area() - intersectionArea;

    if (unionArea <= 0.0f) return 0.0f;
    return intersectionArea / unionArea;
}

std::vector<PalmDetection> PalmDetector::nonMaximumSuppression(const std::vector<PalmDetection>& detections) const {
    std::vector<PalmDetection> sorted = detections;

    std::sort(sorted.begin(), sorted.end(), [](const PalmDetection& a, const PalmDetection& b) {
        return a.score > b.score;
    });

    std::vector<PalmDetection> result;
    std::vector<bool> removed(sorted.size(), false);

    for (size_t i = 0; i < sorted.size(); i++) {
        if (removed[i]) continue;
        result.push_back(sorted[i]);

        for (size_t j = i + 1; j < sorted.size(); j++) {
            if (removed[j]) continue;
            float iou = intersectionOverUnion(sorted[i].bbox, sorted[j].bbox);
            if (iou > nmsThreshold) removed[j] = true;
        }
    }

    return result;
}

PalmDetection PalmDetector::decodeDetection(
    const std::vector<float>& boxData,
    const std::vector<float>& scoreData,
    int anchorIndex,
    int boxSize,
    int scoreSize,
    const cv::Size& frameSize
) const {
    PalmDetection detection;
    const Anchor& anchor = anchors[anchorIndex];

    int boxOffset = anchorIndex * boxSize;
    int scoreOffset = anchorIndex * scoreSize;

    float rawScore = scoreData[scoreOffset];
    float score = sigmoid(rawScore);
    detection.score = score;

    float xCenter = boxData[boxOffset + 0] / static_cast<float>(inputWidth) * anchor.width + anchor.xCenter;
    float yCenter = boxData[boxOffset + 1] / static_cast<float>(inputHeight) * anchor.height + anchor.yCenter;
    float width = boxData[boxOffset + 2] / static_cast<float>(inputWidth) * anchor.width;
    float height = boxData[boxOffset + 3] / static_cast<float>(inputHeight) * anchor.height;

    float xMin = xCenter - width / 2.0f;
    float yMin = yCenter - height / 2.0f;

    detection.bbox = cv::Rect2f(
        xMin * frameSize.width,
        yMin * frameSize.height,
        width * frameSize.width,
        height * frameSize.height
    );

    int numKeypoints = (boxSize - 4) / 2;

    for (int k = 0; k < numKeypoints; k++) {
        float keyX = boxData[boxOffset + 4 + k * 2 + 0] / static_cast<float>(inputWidth) * anchor.width + anchor.xCenter;
        float keyY = boxData[boxOffset + 4 + k * 2 + 1] / static_cast<float>(inputHeight) * anchor.height + anchor.yCenter;

        detection.keypoints.push_back(cv::Point2f(keyX * frameSize.width, keyY * frameSize.height));
    }

    detection.rotatedROI = detectionToRotatedROI(detection, frameSize);

    return detection;
}

cv::RotatedRect PalmDetector::detectionToRotatedROI(const PalmDetection& detection, const cv::Size& frameSize) const {
    cv::Point2f center(
        detection.bbox.x + detection.bbox.width / 2.0f,
        detection.bbox.y + detection.bbox.height / 2.0f
    );

    float size = std::max(detection.bbox.width, detection.bbox.height);
    size *= 2.4f;

    float angleDegrees = 0.0f;

    if (detection.keypoints.size() >= 2) {
        cv::Point2f p0 = detection.keypoints[0];
        cv::Point2f p1 = detection.keypoints[1];
        float dx = p1.x - p0.x;
        float dy = p1.y - p0.y;

        if (std::abs(dx) > 1e-3f || std::abs(dy) > 1e-3f) {
            float angleRad = std::atan2(dy, dx);
            angleDegrees = angleRad * 180.0f / static_cast<float>(M_PI);
        }
    }

    return cv::RotatedRect(center, cv::Size2f(size, size), angleDegrees);
}

bool PalmDetector::detectBest(const cv::Mat& frame, PalmDetection& bestDetection) {
    if (!loaded || frame.empty()) return false;

    std::vector<float> inputData = preprocess(frame);
    if (!model.setInputData(inputData)) return false;
    if (!model.invoke()) return false;

    std::vector<float> output0 = model.getOutputData(0);
    std::vector<float> output1 = model.getOutputData(1);

    if (output0.empty() || output1.empty()) {
        std::cerr << "[PalmDetector] Error: missing model outputs." << std::endl;
        return false;
    }

    std::vector<float> boxData;
    std::vector<float> scoreData;

    int boxSize = 18;
    int scoreSize = 1;

    if (output0.size() % boxSize == 0 && output1.size() == output0.size() / boxSize) {
        boxData = output0;
        scoreData = output1;
    } else if (output1.size() % boxSize == 0 && output0.size() == output1.size() / boxSize) {
        boxData = output1;
        scoreData = output0;
    } else {
        std::cerr << "[PalmDetector] Error: unexpected output shapes." << std::endl;
        std::cerr << "Output 0 size: " << output0.size() << std::endl;
        std::cerr << "Output 1 size: " << output1.size() << std::endl;
        return false;
    }

    int numBoxes = static_cast<int>(boxData.size()) / boxSize;

    if (numBoxes > static_cast<int>(anchors.size())) {
        std::cerr << "[PalmDetector] Warning: model boxes > anchors. Using minimum count." << std::endl;
        numBoxes = static_cast<int>(anchors.size());
    }

    std::vector<PalmDetection> detections;

    for (int i = 0; i < numBoxes; i++) {
        PalmDetection detection = decodeDetection(boxData, scoreData, i, boxSize, scoreSize, frame.size());
        if (detection.score >= scoreThreshold) {
            detections.push_back(detection);
        }
    }

    if (detections.empty()) return false;

    std::vector<PalmDetection> nmsDetections = nonMaximumSuppression(detections);
    if (nmsDetections.empty()) return false;

    bestDetection = nmsDetections[0];
    return true;
}
