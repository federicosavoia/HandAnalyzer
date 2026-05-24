#include "HandLandmarkDetector.hpp"

#include <iostream>

bool HandLandmarkDetector::load(const std::string& modelPath) {
    loaded = model.load(modelPath);

    if (!loaded) {
        std::cerr << "[HandLandmarkDetector] Error: model loading failed." << std::endl;
        return false;
    }

    return true;
}

std::vector<float> HandLandmarkDetector::preprocessRotatedROI(
    const cv::Mat& frame,
    const cv::RotatedRect& rotatedROI,
    int inputWidth,
    int inputHeight,
    cv::Mat& inverseTransform
) const {
    cv::Point2f srcPoints[4];
    rotatedROI.points(srcPoints);

    cv::Point2f dstPoints[4] = {
        cv::Point2f(0.0f, static_cast<float>(inputHeight - 1)),
        cv::Point2f(0.0f, 0.0f),
        cv::Point2f(static_cast<float>(inputWidth - 1), 0.0f),
        cv::Point2f(static_cast<float>(inputWidth - 1), static_cast<float>(inputHeight - 1))
    };

    cv::Mat transform = cv::getAffineTransform(srcPoints, dstPoints);
    cv::invertAffineTransform(transform, inverseTransform);

    cv::Mat warped;
    cv::warpAffine(
        frame,
        warped,
        transform,
        cv::Size(inputWidth, inputHeight),
        cv::INTER_LINEAR,
        cv::BORDER_REPLICATE
    );

    cv::Mat rgb;
    cv::cvtColor(warped, rgb, cv::COLOR_BGR2RGB);

    cv::Mat floatImage;
    rgb.convertTo(floatImage, CV_32FC3, 1.0 / 255.0);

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

cv::Point2f HandLandmarkDetector::mapPointBackToFrame(
    float x,
    float y,
    const cv::Mat& inverseTransform
) const {
    double a00 = inverseTransform.at<double>(0, 0);
    double a01 = inverseTransform.at<double>(0, 1);
    double a02 = inverseTransform.at<double>(0, 2);
    double a10 = inverseTransform.at<double>(1, 0);
    double a11 = inverseTransform.at<double>(1, 1);
    double a12 = inverseTransform.at<double>(1, 2);

    float frameX = static_cast<float>(a00 * x + a01 * y + a02);
    float frameY = static_cast<float>(a10 * x + a11 * y + a12);

    return cv::Point2f(frameX, frameY);
}

float HandLandmarkDetector::normalizeCoordinate(float value, int inputSize) const {
    if (value > 1.5f) {
        return value / static_cast<float>(inputSize);
    }
    return value;
}

bool HandLandmarkDetector::detectInPalmROI(
    const cv::Mat& frame,
    const PalmDetection& palm,
    std::vector<Landmark>& landmarks,
    float& confidence
) {
    landmarks.clear();
    confidence = 0.0f;

    if (!loaded || frame.empty()) return false;

    int inputWidth = model.getInputWidth();
    int inputHeight = model.getInputHeight();
    int inputChannels = model.getInputChannels();

    if (inputWidth <= 0 || inputHeight <= 0 || inputChannels != 3) {
        std::cerr << "[HandLandmarkDetector] Error: invalid model input shape." << std::endl;
        return false;
    }

    cv::Mat inverseTransform;
    std::vector<float> inputData = preprocessRotatedROI(
        frame,
        palm.rotatedROI,
        inputWidth,
        inputHeight,
        inverseTransform
    );

    if (!model.setInputData(inputData)) return false;
    if (!model.invoke()) return false;

    std::vector<float> output = model.getOutputData(0);

    if (output.size() < 63) {
        std::cerr << "[HandLandmarkDetector] Error: output too small." << std::endl;
        std::cerr << "Output size: " << output.size() << std::endl;
        return false;
    }

    landmarks.reserve(21);

    for (int i = 0; i < 21; i++) {
        float rawX = output[i * 3 + 0];
        float rawY = output[i * 3 + 1];
        float rawZ = output[i * 3 + 2];

        float nx = normalizeCoordinate(rawX, inputWidth);
        float ny = normalizeCoordinate(rawY, inputHeight);

        float inputX = nx * static_cast<float>(inputWidth);
        float inputY = ny * static_cast<float>(inputHeight);

        cv::Point2f framePoint = mapPointBackToFrame(inputX, inputY, inverseTransform);

        Landmark lm;
        lm.x = framePoint.x / static_cast<float>(frame.cols);
        lm.y = framePoint.y / static_cast<float>(frame.rows);
        lm.z = rawZ / static_cast<float>(inputWidth);

        landmarks.push_back(lm);
    }

    confidence = palm.score;
    return true;
}
