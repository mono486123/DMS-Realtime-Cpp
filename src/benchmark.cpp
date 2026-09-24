#include <iostream>
#include <vector>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <cmath>
#include <onnxruntime_cxx_api.h>

// 取得檔案大小 (KB)
double getFileSizeKB(const std::string& filePath) {
    std::ifstream in(filePath, std::ifstream::ate | std::ifstream::binary);
    if (!in.is_open()) return 0.0;
    return static_cast<double>(in.tellg()) / 1024.0;
}

// 評測單一模型
void benchmarkModel(Ort::Env& env, const std::string& modelName, const std::string& modelPath) {
    double fileSize = getFileSizeKB(modelPath);
    if (fileSize == 0.0) {
        std::cout << "❌ 找不到檔案: " << modelPath << std::endl;
        return;
    }

    Ort::SessionOptions sessionOptions;
    sessionOptions.SetIntraOpNumThreads(1); // 固定的單核心測試，結果最準
    Ort::Session session(env, modelPath.c_str(), sessionOptions);

    // 模擬 64x64 [-1, 1] 灰階影像輸入 (1, 1, 64, 64)
    std::vector<float> inputValues(1 * 1 * 64 * 64, 0.5f); 
    std::vector<int64_t> inputShape = {1, 1, 64, 64};
    Ort::MemoryInfo memInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
        memInfo, inputValues.data(), inputValues.size(), inputShape.data(), inputShape.size());

    const char* inputNames[] = {"input"};
    const char* outputNames[] = {"output"};

    // 1. 熱身 (Warm-up) 100 次，避開 CPU 剛發動的脈衝誤差
    for (int i = 0; i < 100; ++i) {
        auto out = session.Run(Ort::RunOptions{nullptr}, inputNames, &inputTensor, 1, outputNames, 1);
    }

    // 2. 正式計時推論 1000 次
    const int iterations = 1000;
    auto start = std::chrono::high_resolution_clock::now();

    float sampleClosedProb = 0.0f;
    for (int i = 0; i < iterations; ++i) {
        auto outputTensors = session.Run(Ort::RunOptions{nullptr}, inputNames, &inputTensor, 1, outputNames, 1);
        
        if (i == 0) { // 記錄第一筆預測輸出值
            float* outData = outputTensors[0].GetTensorMutableData<float>();
            float closedLogit = outData[0];
            float openLogit   = outData[1];
            float maxLogit    = std::max(openLogit, closedLogit);
            sampleClosedProb  = std::exp(closedLogit - maxLogit) / (std::exp(openLogit - maxLogit) + std::exp(closedLogit - maxLogit));
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    double totalTimeMs = std::chrono::duration<double, std::milli>(end - start).count();
    double avgLatencyMs = totalTimeMs / iterations;
    double fps = 1000.0 / avgLatencyMs;

    // 印出結果
    std::cout << std::left << std::setw(22) << modelName
              << std::right << std::setw(10) << std::fixed << std::setprecision(2) << fileSize << " KB"
              << std::setw(12) << std::setprecision(3) << avgLatencyMs << " ms"
              << std::setw(10) << std::setprecision(1) << fps << " FPS"
              << std::setw(14) << std::setprecision(2) << (sampleClosedProb * 100.0f) << " %"
              << std::endl;
}

int main() {
    std::cout << "=========================================================================\n";
    std::cout << "               DMS 眼睛辨識三版本模型效能評測（ONNX Runtime）\n";
    std::cout << "=========================================================================\n";
    std::cout << std::left << std::setw(22) << "模型版本"
              << std::right << std::setw(13) << "檔案大小"
              << std::setw(15) << "平均推論耗時"
              << std::setw(10) << "極限 FPS"
              << std::setw(17) << "測試輸出機率"
              << std::endl;
    std::cout << "-------------------------------------------------------------------------\n";

    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "Benchmark");

    std::string basePath = "models/";
    benchmarkModel(env, "1. 初版 (FP32)",         basePath + "eye_model.onnx");
    benchmarkModel(env, "2. 中間 (結構化剪枝)",   basePath + "eye_model_pruned.onnx");
    benchmarkModel(env, "3. 最終 (剪枝+INT8量化)", basePath + "eye_model_static_quant.onnx");

    std::cout << "=========================================================================\n";
    return 0;
}