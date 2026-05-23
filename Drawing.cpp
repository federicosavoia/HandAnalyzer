#include "Drawing.hpp"

#include "MathUtils.hpp"

void drawLandmarks(
    cv::Mat& frame,
    const std::vector<Landmark>& lm
) {
    int width = frame.cols;
    int height = frame.rows;

    std::vector<std::pair<int, int>> connections = {
        {0,1}, {1,2}, {2,3}, {3,4},
        {0,5}, {5,6}, {6,7}, {7,8},
        {0,9}, {9,10}, {10,11}, {11,12},
        {0,13}, {13,14}, {14,15}, {15,16},
        {0,17}, {17,18}, {18,19}, {19,20},
        {5,9}, {9,13}, {13,17}
    };

    // Draw skeleton lines.
    for (const auto& c : connections) {
        cv::Point p1 = toPixel(lm[c.first], width, height);
        cv::Point p2 = toPixel(lm[c.second], width, height);

        cv::line(
            frame,
            p1,
            p2,
            cv::Scalar(0, 255, 0),
            2
        );
    }

    // Draw landmark points.
    for (int i = 0; i < static_cast<int>(lm.size()); i++) {
        cv::Point p = toPixel(lm[i], width, height);

        cv::circle(
            frame,
            p,
            4,
            cv::Scalar(0, 0, 255),
            -1
        );

        cv::putText(
            frame,
            std::to_string(i),
            p + cv::Point(5, -5),
            cv::FONT_HERSHEY_SIMPLEX,
            0.35,
            cv::Scalar(255, 255, 255),
            1
        );
    }
}

void drawAnalysis(
    cv::Mat& frame,
    const std::string& view,
    const std::map<std::string, FingerState>& fingerStates,
    const HandCalibration& calibration
) {
    int y = 30;

    cv::putText(
        frame,
        "View: " + view,
        cv::Point(20, y),
        cv::FONT_HERSHEY_SIMPLEX,
        0.8,
        cv::Scalar(0, 255, 255),
        2
    );

    y += 35;

    for (const auto& item : fingerStates) {
        const std::string& fingerName = item.first;
        const FingerState& state = item.second;

        std::string status = state.bent ? "bent" : "straight";

        std::string text =
            fingerName + ": " +
            std::to_string(static_cast<int>(state.bendPercent)) +
            "% - " +
            status +
            " - angle: " +
            std::to_string(static_cast<int>(state.currentAngle));

        cv::putText(
            frame,
            text,
            cv::Point(20, y),
            cv::FONT_HERSHEY_SIMPLEX,
            0.55,
            cv::Scalar(255, 255, 255),
            2
        );

        y += 28;
    }

    y += 15;

    std::string palmStatus =
        calibration.palmCalibrated ?
        "Palm calibration: OK" :
        "Palm calibration: missing";

    cv::putText(
        frame,
        palmStatus,
        cv::Point(20, y),
        cv::FONT_HERSHEY_SIMPLEX,
        0.55,
        calibration.palmCalibrated ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 0, 255),
        2
    );

    y += 28;

    bool fingerCalibrationOK = true;

    std::vector<std::string> requiredFingers = {
        "Thumb", "Index", "Middle", "Ring", "Pinky"
    };

    for (const auto& name : requiredFingers) {
        auto it = calibration.fingers.find(name);

        if (it == calibration.fingers.end() || !it->second.calibrated) {
            fingerCalibrationOK = false;
            break;
        }
    }

    std::string fingerStatus =
        fingerCalibrationOK ?
        "Finger calibration: OK" :
        "Finger calibration: missing";

    cv::putText(
        frame,
        fingerStatus,
        cv::Point(20, y),
        cv::FONT_HERSHEY_SIMPLEX,
        0.55,
        fingerCalibrationOK ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 0, 255),
        2
    );
}
