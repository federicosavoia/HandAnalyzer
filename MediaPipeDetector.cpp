#include "MediaPipeDetector.hpp"

// ============================================================
// MEDIAPIPE DETECTOR PLACEHOLDER
// ============================================================
//
// This function is intentionally left as a placeholder.
//
// Until this function is connected to your real MediaPipe C++ setup,
// the program compiles but does not detect hands.
//
// Expected logic:
//
// 1. Convert OpenCV frame from BGR to RGB.
// 2. Create MediaPipe image object.
// 3. Run HandLandmarker.
// 4. For each detected hand:
//      - read 21 landmarks
//      - read handedness
//      - push HandDetection into vector
// 5. Return vector.
std::vector<HandDetection> detectHandsWithMediaPipe(const cv::Mat& frame) {
    std::vector<HandDetection> hands;

    // TODO: CONNECT MEDIAPIPE HERE.

    return hands;
}
