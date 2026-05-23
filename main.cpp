#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <map>
#include <string>

#include "HandTypes.hpp"
#include "Calibration.hpp"
#include "FingerAnalysis.hpp"
#include "FingerSmoother.hpp"
#include "HandSegmentation.hpp"
#include "Drawing.hpp"
#include "MediaPipeDetector.hpp"

int main() {
    cv::VideoCapture cap(0);

    if (!cap.isOpened()) {
        std::cerr << "Error: could not open webcam." << std::endl;
        return -1;
    }

    HandCalibration calibration;
    FingerSmoother smoother(0.35);

    std::cout << "======================================" << std::endl;
    std::cout << "RIGHT HAND ANALYZER" << std::endl;
    std::cout << "======================================" << std::endl;
    std::cout << "Controls:" << std::endl;
    std::cout << "p = calibrate palm orientation" << std::endl;
    std::cout << "o = calibrate open hand" << std::endl;
    std::cout << "f = calibrate fist" << std::endl;
    std::cout << "q = quit" << std::endl;
    std::cout << "======================================" << std::endl;

    while (true) {
        cv::Mat frame;
        cap >> frame;

        if (frame.empty()) {
            std::cerr << "Error: empty frame." << std::endl;
            break;
        }

        // Mirror mode for webcam use.
        // This makes the interaction feel natural.
        cv::flip(frame, frame, 1);

        // 1. Detect hands.
        std::vector<HandDetection> hands = detectHandsWithMediaPipe(frame);

        bool foundRightHand = false;
        HandDetection rightHand;

        for (const auto& hand : hands) {
            if (hand.handedness == "Right" && hand.landmarks.size() == 21) {
                rightHand = hand;
                foundRightHand = true;
                break;
            }
        }

        if (foundRightHand) {
            const std::vector<Landmark>& lm = rightHand.landmarks;

            // 2. Pixel-to-pixel segmentation.
            cv::Mat handMask = createPixelHandMaskGrabCut(frame, lm);
            cv::Mat segmentedHand = applyMaskToFrame(frame, handMask);

            // 3. Palm/back classification.
            std::string view = classifyPalmBack(lm, calibration);

            // 4. Finger bending estimation.
            std::map<std::string, FingerState> fingerStates =
                analyzeFingersWithCalibration(lm, calibration);

            // Apply smoothing to bending percentage.
            for (auto& item : fingerStates) {
                item.second.bendPercent =
                    smoother.smooth(item.first, item.second.bendPercent);

                item.second.bent = item.second.bendPercent > 35.0;
            }

            // 5. Draw results.
            drawLandmarks(frame, lm);
            drawAnalysis(frame, view, fingerStates, calibration);

            cv::imshow("Original + Analysis", frame);
            cv::imshow("Pixel Hand Mask", handMask);
            cv::imshow("Segmented Hand", segmentedHand);

            // 6. Keyboard commands.
            char key = static_cast<char>(cv::waitKey(1));

            if (key == 'p') {
                calibratePalm(calibration, lm);
            } else if (key == 'o') {
                calibrateOpenHand(calibration, lm);
            } else if (key == 'f') {
                calibrateFist(calibration, lm);
            } else if (key == 'q') {
                break;
            }
        } else {
            cv::putText(
                frame,
                "Right hand not detected",
                cv::Point(20, 30),
                cv::FONT_HERSHEY_SIMPLEX,
                0.8,
                cv::Scalar(0, 0, 255),
                2
            );

            cv::putText(
                frame,
                "Connect detectHandsWithMediaPipe() to MediaPipe",
                cv::Point(20, 65),
                cv::FONT_HERSHEY_SIMPLEX,
                0.6,
                cv::Scalar(0, 255, 255),
                2
            );

            cv::imshow("Original + Analysis", frame);

            char key = static_cast<char>(cv::waitKey(1));

            if (key == 'q') {
                break;
            }
        }
    }

    cap.release();
    cv::destroyAllWindows();

    return 0;
}
