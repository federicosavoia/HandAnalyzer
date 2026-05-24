#pragma once

#include <memory>
#include <string>
#include <vector>

#include "tensorflow/lite/interpreter.h"
#include "tensorflow/lite/model_builder.h"

class TFLiteModel {
private:
    std::unique_ptr<tflite::FlatBufferModel> model;
    std::unique_ptr<tflite::Interpreter> interpreter;

public:
    bool load(const std::string& modelPath);
    bool isLoaded() const;
    int getInputWidth() const;
    int getInputHeight() const;
    int getInputChannels() const;
    bool setInputData(const std::vector<float>& inputData);
    bool invoke();
    std::vector<float> getOutputData(int outputIndex) const;
    int getOutputCount() const;
};
