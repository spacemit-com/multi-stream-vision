#include "preprocess_stage.h"

#include "preprocess_scheduler.h"
#include "utils/logger.h"
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>

bool PreprocessStage::start(const Config &config, int channelCount,
                            int preprocessorCount, int tensorSlotCount)
{
    stop();

    if (channelCount <= 0 || preprocessorCount <= 0 || tensorSlotCount <= 0) {
        return false;
    }

    config_ = &config;
    inputQueues_.clear();
    inputQueues_.resize(static_cast<size_t>(channelCount));
    readyQueues_.clear();
    readyQueues_.resize(static_cast<size_t>(channelCount));

    heapState_ = std::make_shared<HeapState>();
    heapState_->pools.resize(static_cast<size_t>(channelCount));
    for (auto &pool : heapState_->pools) {
        pool.resize(4);
    }

    preprocessors_.clear();
    preprocessors_.reserve(static_cast<size_t>(preprocessorCount));
    for (int i = 0; i < preprocessorCount; ++i) {
        auto preprocessor = std::make_unique<Nv12OpenClPreprocessor>();
        if (!preprocessor->init(config, tensorSlotCount)) {
            LOG_ERROR("Failed to initialize NV12 dma-buf OpenCL preprocess");
            stop();
            return false;
        }
        preprocessors_.push_back(std::move(preprocessor));
    }
    LOG_INFO("OpenCL preprocessors=" + std::to_string(preprocessorCount) +
             " tensor_slots_each=" + std::to_string(tensorSlotCount));

    running_ = true;
    accepting_ = true;
    threads_.clear();
    threads_.reserve(static_cast<size_t>(preprocessorCount));
    for (int i = 0; i < preprocessorCount; ++i) {
        threads_.emplace_back(&PreprocessStage::preprocessLoop, this, i);
    }

    return true;
}

void PreprocessStage::stop()
{
    accepting_ = false;
    running_ = false;

    {
        std::lock_guard<std::mutex> lk(inputMutex_);
        clearInputQueuesLocked();
    }
    {
        std::lock_guard<std::mutex> lk(readyMutex_);
        clearReadyQueuesLocked();
    }

    inputCv_.notify_all();
    readyCv_.notify_all();

    for (auto &thread : threads_) {
        if (thread.joinable()) thread.join();
    }
    threads_.clear();

    {
        std::lock_guard<std::mutex> lk(inputMutex_);
        clearInputQueuesLocked();
    }
    {
        std::lock_guard<std::mutex> lk(readyMutex_);
        clearReadyQueuesLocked();
    }

    preprocessors_.clear();
    config_ = nullptr;
}

bool PreprocessStage::enqueue(Pipeline::FrameResult frame)
{
    const int ch = frame.channelId;
    {
        std::lock_guard<std::mutex> lk(inputMutex_);
        if (!accepting_.load() || ch < 0 ||
            ch >= static_cast<int>(inputQueues_.size())) {
            return false;
        }
        auto &q = inputQueues_[static_cast<size_t>(ch)];
        if (!q.empty()) q.pop();
        q.push(std::move(frame));
    }
    inputCv_.notify_all();
    return true;
}

bool PreprocessStage::waitPopReady(std::atomic<bool> &running,
                                   int &roundRobinCursor,
                                   Pipeline::FrameResult &frame,
                                   int &channelId)
{
    channelId = -1;
    std::unique_lock<std::mutex> lk(readyMutex_);
    auto anyReady = [this] {
        for (auto &q : readyQueues_) {
            if (!q.empty()) return true;
        }
        return false;
    };
    readyCv_.wait(lk, [&] { return !running.load() || anyReady(); });
    if (!running.load()) return false;

    const int n = static_cast<int>(readyQueues_.size());
    for (int i = 0; i < n; ++i) {
        const int c = (roundRobinCursor + i) % n;
        auto &q = readyQueues_[static_cast<size_t>(c)];
        if (!q.empty()) {
            frame = std::move(q.front());
            q.pop();
            roundRobinCursor = (c + 1) % n;
            channelId = c;
            return true;
        }
    }
    return true;
}

void PreprocessStage::notifyReadySlotOpened()
{
    inputCv_.notify_all();
}

void PreprocessStage::wakeReadyWaiters()
{
    readyCv_.notify_all();
}

void PreprocessStage::preprocessLoop(int preprocessorId)
{
    const int workerCount = static_cast<int>(preprocessors_.size());
    if (preprocessorId < 0 || preprocessorId >= workerCount || !config_) return;

    std::vector<int> assignedChannels;
    for (int ch = preprocessorId; ch < static_cast<int>(inputQueues_.size()); ch += workerCount) {
        assignedChannels.push_back(ch);
    }
    if (assignedChannels.empty()) return;

    size_t nextChannelIdx = 0;
    while (true) {
        Pipeline::FrameResult frame;
        int ch = -1;
        {
            std::unique_lock<std::mutex> lk(inputMutex_);
            inputCv_.wait(lk, [this, &assignedChannels] {
                if (!running_.load()) return true;
                size_t probeCursor = 0;
                return selectNextPreprocessChannel(
                    assignedChannels, probeCursor,
                    [this](int c) { return !inputQueues_[static_cast<size_t>(c)].empty(); },
                    [this](int c) {
                        std::lock_guard<std::mutex> readyLk(readyMutex_);
                        return readyQueues_[static_cast<size_t>(c)].size() >= kReadyQueueDepth;
                    }) >= 0;
            });
            if (!running_.load()) break;
            ch = selectNextPreprocessChannel(
                assignedChannels, nextChannelIdx,
                [this](int c) { return !inputQueues_[static_cast<size_t>(c)].empty(); },
                [this](int c) {
                    std::lock_guard<std::mutex> readyLk(readyMutex_);
                    return readyQueues_[static_cast<size_t>(c)].size() >= kReadyQueueDepth;
                });
            if (ch >= 0) {
                auto &q = inputQueues_[static_cast<size_t>(ch)];
                frame = std::move(q.front());
                q.pop();
            }
            if (ch < 0) continue;
        }

        const auto preStart = std::chrono::steady_clock::now();
        if (frame.algorithmQueuedAt != std::chrono::steady_clock::time_point{}) {
            frame.preprocessWaitMs =
                std::chrono::duration<float, std::milli>(preStart - frame.algorithmQueuedAt).count();
        }

        try {
            const auto preprocessCallStart = std::chrono::steady_clock::now();
            auto &preprocessor = preprocessors_[static_cast<size_t>(preprocessorId)];
            auto pp = preprocessor->preprocess(
                frame.nv12DmaFd, frame.nv12Width, frame.nv12Height,
                frame.nv12Stride, *config_);
            if (!running_.load()) {
                pp.tensorGuard.reset();
                frame.nv12Guard.reset();
                continue;
            }

            int heapSlotIdx = -1;
            HeapTensorSlot *heapSlot = nullptr;
            auto heapState = heapState_;
            {
                std::lock_guard<std::mutex> lk(heapState->mutex);
                auto &pool = heapState->pools[static_cast<size_t>(ch)];
                for (int i = 0; i < static_cast<int>(pool.size()); ++i) {
                    if (!pool[static_cast<size_t>(i)].inUse) {
                        heapSlotIdx = i;
                        heapSlot = &pool[static_cast<size_t>(i)];
                        heapSlot->inUse = true;
                        break;
                    }
                }
                if (heapSlot) {
                    bool sameShape = heapSlot->tensor.dims == pp.tensor.dims &&
                                     heapSlot->tensor.type() == pp.tensor.type();
                    for (int d = 0; sameShape && d < pp.tensor.dims; ++d) {
                        sameShape = heapSlot->tensor.size[d] == pp.tensor.size[d];
                    }
                    if (!sameShape) {
                        std::vector<int> sizes(static_cast<size_t>(pp.tensor.dims));
                        for (int d = 0; d < pp.tensor.dims; ++d) {
                            sizes[static_cast<size_t>(d)] = pp.tensor.size[d];
                        }
                        heapSlot->tensor.create(pp.tensor.dims, sizes.data(), pp.tensor.type());
                    }
                }
            }
            if (!heapSlot) {
                pp.tensorGuard.reset();
                throw std::runtime_error("heap tensor pool exhausted");
            }

            std::memcpy(heapSlot->tensor.data, pp.tensor.data,
                        pp.tensor.total() * pp.tensor.elemSize());
            frame.preprocessed = heapSlot->tensor;
            frame.tensorGuard = std::shared_ptr<void>(
                heapSlot->tensor.data,
                [heapState, ch, heapSlotIdx](void *) {
                    std::lock_guard<std::mutex> lk(heapState->mutex);
                    if (ch >= 0 && ch < static_cast<int>(heapState->pools.size()) &&
                        heapSlotIdx >= 0 &&
                        heapSlotIdx < static_cast<int>(heapState->pools[static_cast<size_t>(ch)].size())) {
                        heapState->pools[static_cast<size_t>(ch)][static_cast<size_t>(heapSlotIdx)].inUse = false;
                    }
                });
            pp.tensorGuard.reset();
            const auto preprocessCallEnd = std::chrono::steady_clock::now();
            frame.letterboxScale = pp.scale;
            frame.letterboxPadX = pp.padX;
            frame.letterboxPadY = pp.padY;
            frame.preprocessMs =
                std::chrono::duration<float, std::milli>(preprocessCallEnd - preprocessCallStart).count();
        } catch (const std::exception &e) {
            LOG_WARN("Preprocess failed (ch=" + std::to_string(ch) + "): " + e.what());
            continue;
        }
        frame.nv12Guard.reset();

        if (!running_.load()) continue;
        {
            std::lock_guard<std::mutex> lk(readyMutex_);
            auto &q = readyQueues_[static_cast<size_t>(ch)];
            while (q.size() >= kReadyQueueDepth) q.pop();
            frame.readyQueuedAt = std::chrono::steady_clock::now();
            q.push(std::move(frame));
        }
        readyCv_.notify_one();
    }
}

void PreprocessStage::clearInputQueuesLocked()
{
    for (auto &q : inputQueues_) {
        std::queue<Pipeline::FrameResult> empty;
        std::swap(q, empty);
    }
}

void PreprocessStage::clearReadyQueuesLocked()
{
    for (auto &q : readyQueues_) {
        std::queue<Pipeline::FrameResult> empty;
        std::swap(q, empty);
    }
}
