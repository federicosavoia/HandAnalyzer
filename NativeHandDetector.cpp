#include "NativeHandDetector.hpp"

#include <iostream>

bool NativeHandDetector::initialize(
    const std::string& palmModelPath,
    const std::string& handLandmarkModelPath
) {
    bool palmOK = palmDetector.load(palmModelPath);
    bool landmarkOK = landmarkDetector.load(handLandmarkModelPath);

    ready = palmOK && landmarkOK;

    if (!ready) {
        std::cerr << "[NativeHandDetector] Error: initialization failed." << std::endl;
        return false;
    }

    std::cout << "[NativeHandDetector] Palm + Landmark detectors initialized." << std::endl;
    return true;
}

std::vector<HandDetection> NativeHandDetector::detect(const cv::Mat& frame) {
    std::vector<HandDetection> hands;

    if (!ready || frame.empty()) return hands;

    PalmDetection palm;
    bool palmFound = palmDetector.detectBest(frame, palm);

    if (!palmFound) return hands;

    std::vector<Landmark> landmarks;
    float confidence = 0.0f;

    bool landmarksFound = landmarkDetector.detectInPalmROI(frame, palm, landmarks, confidence);

    if (!landmarksFound || landmarks.size() != 21) return hands;

    HandDetection hand;
    hand.landmarks = landmarks;
    hand.handedness = "Right";
    hand.confidence = confidence;

    hands.push_back(hand);
    return hands;
}
