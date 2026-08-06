#include "inference_dispatcher.h"

#include "core/preprocess_stage.h"
#include <chrono>
#include <utility>

InferenceDispatcher::~InferenceDispatcher()
{
    stop();
}

void InferenceDispatcher::start(
    int numSessions,
    std::vector<std::shared_ptr<Ort::Session>> *sessions,
    std::vector<std::unique_ptr<InferenceWorker>> *workers,
    PreprocessStage *preprocessStage,
    ResultCallback callback)
{
    stop();

    sessions_ = sessions;
    workers_ = workers;
    preprocessStage_ = preprocessStage;
    callback_ = std::move(callback);
    roundRobinCursor_ = 0;
    activeRuns_ = 0;
    running_ = true;

    const auto now = std::chrono::steady_clock::now();
    sessionLastDone_.assign(static_cast<size_t>(numSessions), now);
    threads_.clear();
    threads_.reserve(static_cast<size_t>(numSessions));
    for (int sessionId = 0; sessionId < numSessions; ++sessionId) {
        threads_.emplace_back(&InferenceDispatcher::inferLoop, this, sessionId);
    }
}

void InferenceDispatcher::requestStop()
{
    running_ = false;
    if (preprocessStage_) {
        preprocessStage_->wakeReadyWaiters();
    }
}

void InferenceDispatcher::stop()
{
    requestStop();
    for (auto &thread : threads_) {
        if (thread.joinable()) thread.join();
    }
    threads_.clear();
    sessionLastDone_.clear();
    activeRuns_ = 0;
    roundRobinCursor_ = 0;
    sessions_ = nullptr;
    workers_ = nullptr;
    preprocessStage_ = nullptr;
    callback_ = nullptr;
}

void InferenceDispatcher::inferLoop(int sessionId)
{
    while (running_.load()) {
        Pipeline::FrameResult frame;
        int channelId = -1;
        if (!preprocessStage_ ||
            !preprocessStage_->waitPopReady(running_, roundRobinCursor_, frame, channelId)) {
            break;
        }
        preprocessStage_->notifyReadySlotOpened();

        if (!workers_ || !sessions_) continue;
        if (channelId < 0 || channelId >= static_cast<int>(workers_->size())) continue;
        if (sessionId < 0 || sessionId >= static_cast<int>(sessions_->size())) continue;

        auto session = (*sessions_)[static_cast<size_t>(sessionId)];
        const auto inferStart = std::chrono::steady_clock::now();
        if (frame.readyQueuedAt != std::chrono::steady_clock::time_point{}) {
            frame.inferQueueMs =
                std::chrono::duration<float, std::milli>(inferStart - frame.readyQueuedAt).count();
        }
        if (sessionId >= 0 && sessionId < static_cast<int>(sessionLastDone_.size()) &&
            sessionLastDone_[static_cast<size_t>(sessionId)] !=
                std::chrono::steady_clock::time_point{}) {
            frame.sessionIdleMs =
                std::chrono::duration<float, std::milli>(
                    inferStart - sessionLastDone_[static_cast<size_t>(sessionId)]).count();
        }
        frame.runActive = activeRuns_.fetch_add(1) + 1;

        ResultCallback callback = callback_;
        (*workers_)[static_cast<size_t>(channelId)]->submitInfer(
            session, frame,
            [callback, channelId](InferenceWorker::InferResult result) mutable {
                if (callback) {
                    callback(channelId, std::move(result));
                }
            });

        activeRuns_.fetch_sub(1);
        if (sessionId >= 0 && sessionId < static_cast<int>(sessionLastDone_.size())) {
            sessionLastDone_[static_cast<size_t>(sessionId)] = std::chrono::steady_clock::now();
        }
    }
}
