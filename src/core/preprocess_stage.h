#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <memory>
#include <mutex>
#include <opencv2/core.hpp>
#include <queue>
#include <thread>
#include <vector>
#include "app/config.h"
#include "core/pipeline.h"
#include "utils/nv12_opencl_preprocessor.h"

class PreprocessStage {
public:
    bool start(const Config &config, int channelCount,
               int preprocessorCount, int tensorSlotCount);
    void stop();

    bool enqueue(Pipeline::FrameResult frame);
    bool waitPopReady(std::atomic<bool> &running,
                      int &roundRobinCursor,
                      Pipeline::FrameResult &frame,
                      int &channelId);
    void notifyReadySlotOpened();
    void wakeReadyWaiters();

private:
    struct HeapTensorSlot {
        cv::Mat tensor;
        bool inUse = false;
    };

    struct HeapState {
        std::vector<std::vector<HeapTensorSlot>> pools;
        std::mutex mutex;
    };

    void preprocessLoop(int preprocessorId);
    void clearInputQueuesLocked();
    void clearReadyQueuesLocked();

    static constexpr size_t kReadyQueueDepth = 1;

    const Config *config_ = nullptr;
    std::vector<std::unique_ptr<Nv12OpenClPreprocessor>> preprocessors_;
    std::vector<std::queue<Pipeline::FrameResult>> inputQueues_;
    std::vector<std::queue<Pipeline::FrameResult>> readyQueues_;
    std::shared_ptr<HeapState> heapState_;

    std::mutex inputMutex_;
    std::mutex readyMutex_;
    std::condition_variable inputCv_;
    std::condition_variable readyCv_;
    std::vector<std::thread> threads_;
    std::atomic<bool> running_{false};
    std::atomic<bool> accepting_{false};
};
