#include "TFLiteModel.hpp"

#include <iostream>

#include "tensorflow/lite/interpreter_builder.h"
#include "tensorflow/lite/kernels/register.h"

bool TFLiteModel::load(const std::string& modelPath) {
    model = tflite::FlatBufferModel::BuildFromFile(modelPath.c_str());

    if (!model) {
        std::cerr << "[TFLiteModel] Error: cannot load model: " << modelPath << std::endl;
        return false;
    }

    tflite::ops::builtin::BuiltinOpResolver resolver;
    tflite::InterpreterBuilder builder(*model, resolver);
    builder(&interpreter);

    if (!interpreter) {
        std::cerr << "[TFLiteModel] Error: cannot create interpreter." << std::endl;
        return false;
    }

    if (interpreter->AllocateTensors() != kTfLiteOk) {
        std::cerr << "[TFLiteModel] Error: AllocateTensors failed." << std::endl;
        return false;
    }

    std::cout << "[TFLiteModel] Loaded model: " << modelPath << std::endl;
    std::cout << "[TFLiteModel] Input size: "
              << getInputWidth() << " x "
              << getInputHeight() << " x "
              << getInputChannels() << std::endl;
    std::cout << "[TFLiteModel] Output tensors: " << getOutputCount() << std::endl;

    return true;
}

bool TFLiteModel::isLoaded() const {
    return interpreter != nullptr;
}

int TFLiteModel::getInputWidth() const {
    if (!interpreter) return 0;
    int inputIndex = interpreter->inputs()[0];
    TfLiteTensor* tensor = interpreter->tensor(inputIndex);
    if (!tensor || tensor->dims->size < 4) return 0;
    return tensor->dims->data[2];
}

int TFLiteModel::getInputHeight() const {
    if (!interpreter) return 0;
    int inputIndex = interpreter->inputs()[0];
    TfLiteTensor* tensor = interpreter->tensor(inputIndex);
    if (!tensor || tensor->dims->size < 4) return 0;
    return tensor->dims->data[1];
}

int TFLiteModel::getInputChannels() const {
    if (!interpreter) return 0;
    int inputIndex = interpreter->inputs()[0];
    TfLiteTensor* tensor = interpreter->tensor(inputIndex);
    if (!tensor || tensor->dims->size < 4) return 0;
    return tensor->dims->data[3];
}

bool TFLiteModel::setInputData(const std::vector<float>& inputData) {
    if (!interpreter) {
        std::cerr << "[TFLiteModel] Error: interpreter not loaded." << std::endl;
        return false;
    }

    int inputIndex = interpreter->inputs()[0];
    TfLiteTensor* inputTensor = interpreter->tensor(inputIndex);

    if (!inputTensor) {
        std::cerr << "[TFLiteModel] Error: input tensor not found." << std::endl;
        return false;
    }

    if (inputTensor->type != kTfLiteFloat32) {
        std::cerr << "[TFLiteModel] Error: this version expects a float32 input model." << std::endl;
        return false;
    }

    int expectedSize = 1;
    for (int i = 0; i < inputTensor->dims->size; i++) {
        expectedSize *= inputTensor->dims->data[i];
    }

    if (static_cast<int>(inputData.size()) != expectedSize) {
        std::cerr << "[TFLiteModel] Error: input size mismatch." << std::endl;
        std::cerr << "Expected: " << expectedSize << std::endl;
        std::cerr << "Received: " << inputData.size() << std::endl;
        return false;
    }

    float* input = interpreter->typed_tensor<float>(inputIndex);
    for (size_t i = 0; i < inputData.size(); i++) {
        input[i] = inputData[i];
    }

    return true;
}

bool TFLiteModel::invoke() {
    if (!interpreter) {
        std::cerr << "[TFLiteModel] Error: interpreter not loaded." << std::endl;
        return false;
    }

    if (interpreter->Invoke() != kTfLiteOk) {
        std::cerr << "[TFLiteModel] Error: Invoke failed." << std::endl;
        return false;
    }

    return true;
}

std::vector<float> TFLiteModel::getOutputData(int outputIndex) const {
    std::vector<float> outputData;
    if (!interpreter) return outputData;

    if (outputIndex < 0 || outputIndex >= static_cast<int>(interpreter->outputs().size())) {
        return outputData;
    }

    int tensorIndex = interpreter->outputs()[outputIndex];
    TfLiteTensor* outputTensor = interpreter->tensor(tensorIndex);
    if (!outputTensor) return outputData;

    if (outputTensor->type != kTfLiteFloat32) {
        std::cerr << "[TFLiteModel] Warning: output tensor is not float32." << std::endl;
        return outputData;
    }

    int outputSize = 1;
    for (int i = 0; i < outputTensor->dims->size; i++) {
        outputSize *= outputTensor->dims->data[i];
    }

    const float* output = interpreter->typed_tensor<float>(tensorIndex);
    outputData.resize(outputSize);

    for (int i = 0; i < outputSize; i++) {
        outputData[i] = output[i];
    }

    return outputData;
}

int TFLiteModel::getOutputCount() const {
    if (!interpreter) return 0;
    return static_cast<int>(interpreter->outputs().size());
}
