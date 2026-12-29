# 駕駛眼睛狀態偵測 (DMS)

用鏡頭即時判斷駕駛的眼睛是開還是閉，作為疲勞偵測的第一步。以 C++17、OpenCV 和 ONNX Runtime 執行。

![Language](https://img.shields.io/badge/Language-C%2B%2B17-blue)
![Framework](https://img.shields.io/badge/Framework-ONNX%20Runtime%20%7C%20OpenCV-green)

## 流程

```text
攝影機畫面 → YuNet 找臉和眼睛位置 → 裁下右眼 → 灰階 64×64 → 分類模型 → 畫面顯示開眼或閉眼
```

- 閉眼機率超過 50% 顯示 `Eye Closed!`，否則顯示 `Eye Open`。
- 畫面上會顯示最近 100 張的平均處理時間和 FPS。

## 目前還沒做到

- 每張畫面各自判斷，還沒有平滑處理，也沒有「連續閉眼幾秒就警報」。
- 只看右眼。
- 還沒有整理準確率和速度的實測數字。

## 模型

| 檔案 | 說明 | 大小 |
|---|---|---|
| `models/eye_model.onnx` | 原始版本 (FP32) | 2,195 KB |
| `models/eye_model_pruned.onnx` | 剪枝版本，檔案大小幾乎不變 | 2,195 KB |
| `models/eye_model_static_quant.onnx` | 剪枝加 INT8 量化，主程式使用這個 | 560 KB |
| `models/face_detection_yunet_2022mar.onnx` | YuNet 人臉偵測，主程式使用這個 | 345 KB |

## 檔案

```text
models/                 模型
src/main.cpp            主程式
src/DMSPipeline.hpp     找臉、裁眼睛、分類、畫面顯示
src/benchmark.cpp       比較三個眼睛模型的大小和推論時間
```

## 編譯與執行

需要 C++17 編譯器、OpenCV 4.x、ONNX Runtime C++ SDK。以下以 Linux 和 ONNX Runtime 1.18.0 為例。

先把 `src/DMSPipeline.hpp` 裡的 `streamUrl` 改成自己的攝影機網址，再執行：

```bash
git clone https://github.com/mono486123/DMS-Realtime-Cpp.git
cd DMS-Realtime-Cpp

export ORT=$HOME/onnxruntime-linux-x64-1.18.0

g++ -std=c++17 -O2 src/main.cpp -o dms_app \
    $(pkg-config --cflags --libs opencv4) \
    -I$ORT/include -L$ORT/lib -lonnxruntime \
    -Wl,-rpath,$ORT/lib -lpthread

./dms_app
```

按 `Esc` 或 `Q` 結束。

比較三個模型的速度：

```bash
g++ -std=c++17 -O2 src/benchmark.cpp -o benchmark \
    -I$ORT/include -L$ORT/lib -lonnxruntime \
    -Wl,-rpath,$ORT/lib -lpthread

./benchmark
```
