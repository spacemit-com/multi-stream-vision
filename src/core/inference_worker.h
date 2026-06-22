#pragma once

#include <chrono>
#include <functional>
#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <condition_variable>
#include <vector>
#include <onnxruntime_cxx_api.h>
#include "app/config.h"
#include "pipeline.h"

class InferenceWorker {
public:
    struct InferResult {
        std::vector<Pipeline::DetectionResult> detections;
        float preprocessMs = 0;
        float inferMs = 0;
        float postprocessMs = 0;
        float totalMs = 0;
    };

    using ResultCallback = std::function<void(InferResult)>;

    InferenceWorker(int channelId, const Config &config,
                    const std::string &inputName,
                    const std::string &outputName);
    ~InferenceWorker();

    // 异步提交：推理在调用线程执行，后处理在独立线程执行后回调。
    void submitInfer(const std::shared_ptr<Ort::Session> &session,
                     const Pipeline::FrameResult &frameResult,
                     ResultCallback callback);
    int channelId() const { return channelId_; }

private:
    struct PostTask {
        std::vector<float> tensorData;
        int64_t numOut;
        int64_t numAnchors;
        int imgCols;
        int imgRows;
        float letterboxScale = 1.0f;
        int letterboxPadX = 0;
        int letterboxPadY = 0;
        float preprocessMs;
        float inferMs;
        ResultCallback callback;
    };

    void postLoop();

    int channelId_;
    const Config &config_;
    std::string inputName_;
    std::string outputName_;
    int skipCounter_ = 0;

    std::thread postThread_;
    std::queue<PostTask> postQueue_;
    std::mutex postMutex_;
    std::condition_variable postCv_;
    bool postRunning_ = false;

    std::chrono::high_resolution_clock::time_point lastInferTime_;
    bool hasLastInfer_ = false;
};
