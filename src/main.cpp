#include <iostream>
#include <opencv2/opencv.hpp>
#include "DMSPipeline.hpp" // 引用剛剛封裝好的 Header 檔

int main() {
    std::cout << "🚀 啟動 DMS 眼睛狀態辨識系統..." << std::endl;

    // 1. 建立管線物件，並載入模型
    DMSPipeline pipeline;
    if (!pipeline.init()) {
        std::cerr << "❌ 初始化失敗，程式終止！" << std::endl;
        return -1;
    }

    // 2. 開啟攝影機（設定檔裡面的網址可以直接拿來用）
    cv::VideoCapture cap(pipeline.config.streamUrl, cv::CAP_FFMPEG);
    if (!cap.isOpened()) {
        std::cerr << "❌ 無法開啟攝影機串流：" << pipeline.config.streamUrl << std::endl;
        return -1;
    }
    std::cout << "✅ 攝影機成功開啟！按下 [ESC] 或 [Q] 可退出程式。" << std::endl;

    // 3. 主迴圈：拿圖 -> 丟給管線處理 -> 顯示
    cv::Mat frame;
    while (cap.isOpened()) {
        cap >> frame;
        if (frame.empty()) break;

        // 🔥 關鍵：原本寫在迴圈裡的 80 行人臉/眼睛辨識 code，現在縮成這 1 行！
        pipeline.processFrame(frame);

        // 顯示結果
        cv::imshow("DMS Window", frame);

        int key = cv::waitKey(1);
        if (key == 27 || key == 'q' || key == 'Q') break;
    }

    cap.release();
    cv::destroyAllWindows();
    return 0; // 正常結束
}