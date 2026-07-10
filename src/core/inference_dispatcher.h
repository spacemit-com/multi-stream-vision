#pragma once

#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <thread>
#include <vector>
#include <onnxruntime_cxx_api.h>
#include "core/inference_worker.h"

class PreprocessStage;

class InferenceDispatcher {
public:
    using ResultCallback =
        std::function<void(int channelId, InferenceWorker::InferResult result)>;

    ~InferenceDispatcher();

    void start(int numSessions,
               std::vector<std::shared_ptr<Ort::Session>> *sessions,
               std::vector<std::unique_ptr<InferenceWorker>> *workers,
               PreprocessStage *preprocessStage,
               ResultCallback callback);
    void requestStop();
    void stop();

private:
    void inferLoop(int sessionId);

    std::vector<std::shared_ptr<Ort::Session>> *sessions_ = nullptr;
    std::vector<std::unique_ptr<InferenceWorker>> *workers_ = nullptr;
    PreprocessStage *preprocessStage_ = nullptr;
    ResultCallback callback_;

    int roundRobinCursor_ = 0;
    std::vector<std::thread> threads_;
    std::vector<std::chrono::steady_clock::time_point> sessionLastDone_;
    std::atomic<int> activeRuns_{0};
    std::atomic<bool> running_{false};
};
