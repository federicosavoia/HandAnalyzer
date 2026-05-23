#include "HandSegmentation.hpp"

#include <iostream>
#include <algorithm>

#include "MathUtils.hpp"

// This function creates a true pixel-level mask:
//
// white pixel = hand
// black pixel = background
//
// The landmarks are used to initialize GrabCut:
//
// - outside the hand rectangle = sure background
// - inside hand rectangle = probable background
// - convex hull of landmarks = probable foreground
// - small circles around landmarks = sure foreground
//
// Then GrabCut refines the segmentation pixel by pixel.
cv::Mat createPixelHandMaskGrabCut(
    const cv::Mat& frame,
    const std::vector<Landmark>& lm
) {
    int width = frame.cols;
    int height = frame.rows;

    std::vector<cv::Point> points;

    for (const auto& p : lm) {
        points.push_back(toPixel(p, width, height));
    }

    if (points.size() < 21) {
        return cv::Mat::zeros(height, width, CV_8UC1);
    }

    // 1. Compute convex hull around the hand landmarks.
    std::vector<cv::Point> hull;
    cv::convexHull(points, hull);

    cv::Rect handRect = cv::boundingRect(hull);

    // Add margin around the hand.
    int margin = 50;

    handRect.x = std::max(0, handRect.x - margin);
    handRect.y = std::max(0, handRect.y - margin);
    handRect.width = std::min(width - handRect.x, handRect.width + 2 * margin);
    handRect.height = std::min(height - handRect.y, handRect.height + 2 * margin);

    if (handRect.width <= 0 || handRect.height <= 0) {
        return cv::Mat::zeros(height, width, CV_8UC1);
    }

    // 2. Initialize GrabCut mask.
    cv::Mat grabMask(frame.size(), CV_8UC1, cv::Scalar(cv::GC_BGD));

    // Inside the rectangle: probable background.
    grabMask(handRect).setTo(cv::Scalar(cv::GC_PR_BGD));

    // Convex hull: probable foreground.
    std::vector<std::vector<cv::Point>> hulls = { hull };
    cv::fillPoly(grabMask, hulls, cv::Scalar(cv::GC_PR_FGD));

    // Around landmarks: sure foreground.
    for (const auto& p : points) {
        cv::circle(
            grabMask,
            p,
            12,
            cv::Scalar(cv::GC_FGD),
            -1
        );
    }

    // Palm area: sure foreground.
    cv::Point wrist = points[0];
    cv::Point indexBase = points[5];
    cv::Point pinkyBase = points[17];

    cv::Point palmCenter(
        (wrist.x + indexBase.x + pinkyBase.x) / 3,
        (wrist.y + indexBase.y + pinkyBase.y) / 3
    );

    cv::circle(
        grabMask,
        palmCenter,
        30,
        cv::Scalar(cv::GC_FGD),
        -1
    );

    // 3. Run GrabCut.
    cv::Mat bgModel;
    cv::Mat fgModel;

    try {
        cv::grabCut(
            frame,
            grabMask,
            handRect,
            bgModel,
            fgModel,
            3,
            cv::GC_INIT_WITH_MASK
        );
    } catch (const cv::Exception& e) {
        std::cerr << "GrabCut error: " << e.what() << std::endl;
        return cv::Mat::zeros(height, width, CV_8UC1);
    }

    // 4. Convert GrabCut labels into binary mask.
    cv::Mat binaryMask =
        (grabMask == cv::GC_FGD) |
        (grabMask == cv::GC_PR_FGD);

    binaryMask.convertTo(binaryMask, CV_8UC1, 255);

    // 5. Clean the mask.
    cv::Mat kernel = cv::getStructuringElement(
        cv::MORPH_ELLIPSE,
        cv::Size(5, 5)
    );

    cv::morphologyEx(binaryMask, binaryMask, cv::MORPH_OPEN, kernel);
    cv::morphologyEx(binaryMask, binaryMask, cv::MORPH_CLOSE, kernel);

    return binaryMask;
}

// Applies the binary mask to the frame.
cv::Mat applyMaskToFrame(const cv::Mat& frame, const cv::Mat& mask) {
    cv::Mat segmented = cv::Mat::zeros(frame.size(), frame.type());
    frame.copyTo(segmented, mask);
    return segmented;
}
