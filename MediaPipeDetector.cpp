#include "MediaPipeDetector.hpp"
#include "NativeHandDetector.hpp"

#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

static NativeHandDetector detector;
static bool initialized = false;

static bool fileExists(const std::string& path) {
    FILE* file = nullptr;

#ifdef _MSC_VER
    fopen_s(&file, path.c_str(), "rb");
#else
    file = fopen(path.c_str(), "rb");
#endif

    if (file) {
        fclose(file);
        return true;
    }

    return false;
}

static std::string findModelPath(const std::string& filename) {
    std::vector<std::string> candidates = {
        "models/" + filename,
        "../models/" + filename,
        "../../models/" + filename,
        "../../../models/" + filename
    };

    for (const std::string& path : candidates) {
        if (fileExists(path)) {
            return path;
        }
    }

    return "models/" + filename;
}

std::vector<HandDetection> detectHandsWithMediaPipe(const cv::Mat& frame) {
    /*
        Same public function name used by your original main.cpp.

        Internally, this is no longer the empty MediaPipe placeholder.
        It now uses the native C++ detector built with:
        - palm_detection.tflite
        - hand_landmark.tflite
    */

    if (!initialized) {
        std::string palmModelPath = findModelPath("palm_detection.tflite");
        std::string landmarkModelPath = findModelPath("hand_landmark.tflite");

        std::cout << "[MediaPipeDetector] Palm model: " << palmModelPath << std::endl;
        std::cout << "[MediaPipeDetector] Landmark model: " << landmarkModelPath << std::endl;

        initialized = detector.initialize(palmModelPath, landmarkModelPath);

        if (!initialized) {
            std::cerr << "[MediaPipeDetector] Error: detector initialization failed." << std::endl;
        }
    }

    if (!initialized) return {};

    return detector.detect(frame);
}
