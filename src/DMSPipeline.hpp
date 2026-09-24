#ifndef DMS_PIPELINE_HPP
#define DMS_PIPELINE_HPP

#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <iomanip>
#include <sstream>
#include <memory>
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <onnxruntime_cxx_api.h> // 引入 ONNX Runtime C++ Header

struct DMSConfig {
    std::string faceModelPath = "models/face_detection_yunet_2022mar.onnx";
    std::string eyeModelPath  = "models/eye_model_static_quant.onnx";
    std::string streamUrl     = "http://10.111.19.213:8080/video";
};

class DMSPipeline {
public:
    DMSConfig config;

    bool init() {
        std::cout << "🔍 正在載入模型..." << std::endl;
        
        // 1. 人臉偵測：繼續使用 OpenCV FaceDetectorYN
        faceDetector = cv::FaceDetectorYN::create(config.faceModelPath, "", cv::Size(320, 320));
        if (faceDetector.empty()) return false;

        // 2. 眼睛辨識：使用 ONNX Runtime 載入 INT8 靜態量化模型
        try {
            ortEnv = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "DMS_EyeInference");
            ortSessionOptions = std::make_unique<Ort::SessionOptions>();
            
            // 可選：限制 CPU 執行緒數以提升效能穩定度
            ortSessionOptions->SetIntraOpNumThreads(1);
            
            ortEyeSession = std::make_unique<Ort::Session>(*ortEnv, config.eyeModelPath.c_str(), *ortSessionOptions);
        } catch (const std::exception& e) {
            std::cerr << "❌ ONNX Runtime 模型載入失敗: " << e.what() << std::endl;
            return false;
        }

        std::cout << "✅ 模型載入成功（眼睛模型已由 ONNX Runtime 接管）！" << std::endl;
        return true;
    }

    void processFrame(cv::Mat& frame) {
        if (frame.empty()) return;

        int64 frameStart = cv::getTickCount();

        cv::resize(frame, frame, cv::Size(640, 480));

        faceDetector->setInputSize(frame.size());
        cv::Mat faces;
        faceDetector->detect(frame, faces);

        for (int i = 0; i < faces.rows; i++) {
            int x = static_cast<int>(faces.at<float>(i, 0));
            int y = static_cast<int>(faces.at<float>(i, 1));
            int w = static_cast<int>(faces.at<float>(i, 2));
            int h = static_cast<int>(faces.at<float>(i, 3));

            cv::rectangle(frame, cv::Rect(x, y, w, h), cv::Scalar(0, 255, 0), 2);
            cv::putText(frame, "Face Detected", cv::Point(x, y - 10),
                        cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 2);

            int re_x = static_cast<int>(faces.at<float>(i, 4));
            int re_y = static_cast<int>(faces.at<float>(i, 5));
            cv::circle(frame, cv::Point(re_x, re_y), 3, cv::Scalar(0, 0, 255), -1);

            int eyeSize = static_cast<int>(w * 0.30);
            cv::Rect rightEyeRect(re_x - eyeSize / 2, re_y - eyeSize / 2, eyeSize, eyeSize);
            rightEyeRect &= cv::Rect(0, 0, frame.cols, frame.rows);
            cv::rectangle(frame, rightEyeRect, cv::Scalar(0, 255, 255), 1);

            cv::Mat eyeROI = frame(rightEyeRect);
            if (!eyeROI.empty()) {
                processEyeROI(eyeROI, frame, re_x, re_y);
            }
        }

        // ⏱️ FPS 平均值計算
        int64 frameEnd = cv::getTickCount();
        double currentFrameMs = (frameEnd - frameStart) * 1000.0 / cv::getTickFrequency();
        
        totalFrameTimeMs += currentFrameMs;
        frameCount++;

        if (frameCount >= 100) {
            displayFrameMs = totalFrameTimeMs / 100.0;
            displayFPS     = 1000.0 / displayFrameMs;
            totalFrameTimeMs = 0.0;
            frameCount       = 0;
        }

        std::stringstream ss;
        ss << "FPS (100x Avg): " << std::fixed << std::setprecision(1) << displayFPS 
           << " (" << std::setprecision(2) << displayFrameMs << " ms)";
        cv::putText(frame, ss.str(), cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 0.65, cv::Scalar(0, 255, 255), 2);
    }

private:
    cv::Ptr<cv::FaceDetectorYN> faceDetector;

    // ONNX Runtime 相關物件
    std::unique_ptr<Ort::Env> ortEnv;
    std::unique_ptr<Ort::SessionOptions> ortSessionOptions;
    std::unique_ptr<Ort::Session> ortEyeSession;

    // ⏱️ 眼睛推論統計累加器
    int eyeCount = 0;
    double totalEyeTimeMs = 0.0;
    double displayEyeTimeMs = 0.0;

    // ⏱️ 整體 FPS 統計累加器
    int frameCount = 0;
    double totalFrameTimeMs = 0.0;
    double displayFrameMs   = 0.0;
    double displayFPS       = 0.0;

    void processEyeROI(const cv::Mat& eyeROI, cv::Mat& frame, int re_x, int re_y) {
        // 1. 預處理：轉灰階 -> 64x64
        cv::Mat grayEye;
        cv::cvtColor(eyeROI, grayEye, cv::COLOR_BGR2GRAY);
        cv::resize(grayEye, grayEye, cv::Size(64, 64));

        // 2. 填充至 ONNX Runtime Tensor Buffer (64x64, 正規化至 [-1, 1])
        std::vector<float> inputTensorValues(1 * 1 * 64 * 64);
        for (int r = 0; r < 64; ++r) {
            for (int c = 0; c < 64; ++c) {
                float pixel = static_cast<float>(grayEye.at<uchar>(r, c));
                inputTensorValues[r * 64 + c] = (pixel / 127.5f) - 1.0f;
            }
        }

        std::vector<int64_t> inputShape = {1, 1, 64, 64};
        Ort::MemoryInfo memoryInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
            memoryInfo, inputTensorValues.data(), inputTensorValues.size(), inputShape.data(), inputShape.size());

        const char* inputNames[] = {"input"};
        const char* outputNames[] = {"output"};

        // 3. 執行推論並計時
        int64 t0 = cv::getTickCount();
        auto outputTensors = ortEyeSession->Run(Ort::RunOptions{nullptr}, inputNames, &inputTensor, 1, outputNames, 1);
        int64 t1 = cv::getTickCount();

        double eyeInferenceMs = (t1 - t0) * 1000.0 / cv::getTickFrequency();

        totalEyeTimeMs += eyeInferenceMs;
        eyeCount++;

        if (eyeCount >= 100) {
            displayEyeTimeMs = totalEyeTimeMs / 100.0;
            totalEyeTimeMs = 0.0;
            eyeCount = 0;
        }

        // 4. 解析推論結果 Logits
        float* outputData = outputTensors[0].GetTensorMutableData<float>();
        float closedLogit = outputData[0];
        float openLogit   = outputData[1];

        // Softmax 計算開閉眼機率
        float maxLogit   = std::max(openLogit, closedLogit);
        float expOpen    = std::exp(openLogit - maxLogit);
        float expClosed  = std::exp(closedLogit - maxLogit);
        float closedProb = expClosed / (expOpen + expClosed);

        // 5. UI 繪製
        std::stringstream ss;
        ss << "EyeInfer (100x Avg): " << std::fixed << std::setprecision(3) << displayEyeTimeMs << " ms";
        cv::putText(frame, ss.str(), cv::Point(re_x + 20, re_y - 110),
                    cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(255, 255, 0), 1);

        std::string scoreText = "Score: " + std::to_string(closedProb * 100.0f).substr(0, 4) + "%";
        cv::Point textPos(re_x + 20, re_y - 130);
        cv::putText(frame, scoreText, textPos, cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0), 3);
        cv::putText(frame, scoreText, textPos, cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);

        cv::Point statusPos(re_x, re_y - 150);
        if (closedProb > 0.5f) {
            cv::putText(frame, "Eye Closed!", statusPos, cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 255), 2);
        } else {
            cv::putText(frame, "Eye Open", statusPos, cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 2);
        }
    }
};

#endif