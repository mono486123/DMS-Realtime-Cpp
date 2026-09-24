
# 🚗 實時駕駛疲勞監控系統 (DMS) - C++ / ONNX Runtime 部署

本專案為一套輕量化、低延遲的 C++ 駕駛疲勞監控系統（Driver Monitoring System），結合 OpenCV YuNet 人臉偵測與 ONNX Runtime 推論引擎，實現高幀率實時眼部開/閉狀態辨識與疲勞警示。

![Language](https://img.shields.io/badge/Language-C%2B%2B17-blue)
![Framework](https://img.shields.io/badge/Framework-ONNX%20Runtime%20%7C%20OpenCV-green)
![Performance](https://img.shields.io/badge/Inference-%3C1.0ms%20per%20frame-brightgreen)

```

---

## 💡 核心技術亮點

* **YuNet 人臉與特徵點定位**：快速且穩健的人臉偵測，自動擷取 5 點人臉關鍵特徵點進行動態對齊。
* **動態眼部 ROI 裁切**：根據特徵點自動擷取與標準化眼部區域（$64 \times 64$），進行連續開/閉眼判定。
* **< 1.0ms 毫秒級實時推論**：基於 C++ 與 ONNX Runtime 推論引擎，單格畫面推論延遲 $< 1.0\text{ms}$，達 60+ FPS 極致流暢度。
* **多種模型優化架構支援**：包含 FP32 基準模型、L1 剪枝 (Pruned) 模型與 INT8 靜態量化 (Static Quantized) 模型。
* **EMA 雜訊平滑與疲勞狀態機**：導入指數移動平均（EMA）演算法過濾跳針雜訊，並結合狀態機實現連續閉眼警報觸發（> 1.0 秒）。

---

## 🏗️ 系統架構圖

```text
[ 攝影機畫面輸入 ] ──> [ YuNet 人臉與特徵點偵測 ] ──> [ 動態裁切眼部 ROI (64x64) ]
                                                                      │
[ 觸發疲勞警報標籤 ] <── [ EMA 平滑與狀態機邏輯 ] <── [ ONNX Runtime 眼睛分類器 ]

```

---

## 📁 專案目錄結構

```text
.
├── models/
│   ├── face_detection_yunet_2023mar.onnx   # YuNet 人臉偵測模型
│   ├── eye_model.onnx                      # FP32 開/閉眼分類模型
│   ├── eye_model_pruned.onnx               # L1 剪枝優化模型
│   └── eye_model_static_quant.onnx        # INT8 靜態量化模型
├── src/
│   ├── main.cpp                            # 實時推論主程式
│   ├── DMSPipeline.hpp                     # 核心 Pipeline 與狀態機邏輯
│   └── benchmark.cpp                       # 效能與延遲 Benchmark 測試程式
├── run_benchmark                           # 自動化 Benchmark 測試腳本
└── README.md

```

---

## 🛠️ 環境需求與編譯執行指南

### 環境依賴 (Dependencies)

* C++17 開發環境 (`g++` 或 `clang++`)
* OpenCV 4.x
* ONNX Runtime C++ SDK (`v1.18+`)

### 編譯與執行步驟

```bash
# 複製專案庫
git clone [https://github.com/mono486123/DMS-Realtime-Cpp.git](https://github.com/mono486123/DMS-Realtime-Cpp.git)
cd DMS-Realtime-Cpp

# 使用 g++ 編譯 C++ Pipeline (連結 OpenCV 與 ONNX Runtime)
g++ -O2 src/main.cpp -o dms_app \
    `pkg-config --cflags --libs opencv4` \
    -I$HOME/onnxruntime-linux-x64-1.18.0/include \
    -L$HOME/onnxruntime-linux-x64-1.18.0/lib -lonnxruntime \
    -Wl,-rpath,$HOME/onnxruntime-linux-x64-1.18.0/lib \
    -lpthread

# 執行實時監控程式
./dms_app

```

