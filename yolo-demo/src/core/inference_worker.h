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
#include "model_catalog.h"
#include "pipeline.h"

class InferenceWorker {
public:
    struct InferResult {
        std::vector<Pipeline::DetectionResult> detections;
        float decodeQueueMs = 0;
        float preprocessWaitMs = 0;
        float preprocessMs = 0;
        float inferQueueMs = 0;
        float sessionIdleMs = 0;
        int runActive = 0;
        float inferMs = 0;
        float ortSetupMs = 0;
        float ortRunMs = 0;
        float outputCopyMs = 0;
        float postprocessMs = 0;
        float totalMs = 0;
    };

    using ResultCallback = std::function<void(InferResult)>;

    InferenceWorker(int channelId, const Config &config,
                    const std::string &inputName,
                    const std::vector<std::string> &outputNames,
                    const std::vector<std::vector<int64_t>> &outputShapes,
                    PostprocessKind postprocessKind,
                    bool applyClassFilter);
    ~InferenceWorker();

    // 异步提交：推理在调用线程执行，后处理在独立线程执行后回调。
    void submitInfer(const std::shared_ptr<Ort::Session> &session,
                     const Pipeline::FrameResult &frameResult,
                     ResultCallback callback);
    int channelId() const { return channelId_; }

private:
    struct PostTask {
        std::vector<Ort::Value> outputs;
        const float *outputData = nullptr;
        std::shared_ptr<void> outputGuard;
        int imgCols;
        int imgRows;
        float letterboxScale = 1.0f;
        int letterboxPadX = 0;
        int letterboxPadY = 0;
        float decodeQueueMs = 0;
        float preprocessWaitMs = 0;
        float preprocessMs;
        float inferQueueMs = 0;
        float sessionIdleMs = 0;
        int runActive = 0;
        float inferMs;
        float ortSetupMs = 0;
        float ortRunMs = 0;
        float outputCopyMs = 0;
        ResultCallback callback;
    };

    void postLoop();

    int channelId_;
    const Config &config_;
    std::string inputName_;
    std::vector<std::string> outputNames_;
    std::vector<const char *> outputNamePointers_;
    std::vector<std::vector<int64_t>> outputShapes_;
    PostprocessKind postprocessKind_ = PostprocessKind::Decoded;
    bool applyClassFilter_ = true;
    size_t outputElementCount_ = 0;

    struct OutputSlot {
        std::vector<float> data;
        bool inUse = false;
    };
    std::vector<OutputSlot> outputSlots_;
    std::mutex outputMutex_;

    std::queue<PostTask> postQueue_;
    std::mutex postMutex_;
    std::condition_variable postCv_;
    bool postRunning_ = false;
    std::thread postThread_;
};
