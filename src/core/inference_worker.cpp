#include "inference_worker.h"
#include "postprocessor.h"
#include "utils/logger.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <stdexcept>

InferenceWorker::InferenceWorker(
    int channelId, const Config &config,
    const std::string &inputName,
    const std::vector<std::string> &outputNames,
    const std::vector<std::vector<int64_t>> &outputShapes,
    PostprocessKind postprocessKind,
    bool applyClassFilter)
    : channelId_(channelId)
    , config_(config)
    , inputName_(inputName)
    , outputNames_(outputNames)
    , outputShapes_(outputShapes)
    , postprocessKind_(postprocessKind)
    , applyClassFilter_(applyClassFilter)
    , postRunning_(true)
    , postThread_(&InferenceWorker::postLoop, this)
{
    // Cache the C string views once; outputNames_ is immutable after
    // construction, so the pointers remain valid for every inference.
    outputNamePointers_.reserve(outputNames_.size());
    for (const auto &name : outputNames_) {
        outputNamePointers_.push_back(name.c_str());
    }

    // Keep the zero-copy-style reusable output pool for fixed, single-output
    // models. Multi-output DFL heads use ORT-owned buffers because every branch
    // has a different shape.
    if (outputNames_.size() != 1 || outputShapes_.size() != 1 ||
        outputShapes_[0].empty()) {
        return;
    }

    bool fixedOutput = true;
    size_t elementCount = 1;
    for (int64_t dim : outputShapes_[0]) {
        if (dim <= 0) {
            fixedOutput = false;
            break;
        }
        elementCount *= static_cast<size_t>(dim);
    }
    if (fixedOutput) {
        outputElementCount_ = elementCount;
        outputSlots_.resize(4);
        for (auto &slot : outputSlots_) {
            slot.data.resize(outputElementCount_);
        }
    }
}

InferenceWorker::~InferenceWorker()
{
    {
        std::lock_guard<std::mutex> lk(postMutex_);
        postRunning_ = false;
    }
    postCv_.notify_all();
    if (postThread_.joinable()) postThread_.join();
}

void InferenceWorker::submitInfer(const std::shared_ptr<Ort::Session> &session,
                                  const Pipeline::FrameResult &frameResult,
                                  ResultCallback callback)
{
    if (!session || outputNamePointers_.empty()) {
        callback(InferResult{});
        return;
    }

    const auto &preCfg = config_.preprocess();
    const int inputW = preCfg.imageWidth;
    const int inputH = preCfg.imageHeight;
    const int origW = frameResult.origWidth > 0 ? frameResult.origWidth : inputW;
    const int origH = frameResult.origHeight > 0 ? frameResult.origHeight : inputH;
    if (frameResult.preprocessed.empty()) {
        callback(InferResult{});
        return;
    }

    PostTask task;
    task.decodeQueueMs = frameResult.decodeQueueMs;
    task.preprocessWaitMs = frameResult.preprocessWaitMs;
    task.inferQueueMs = frameResult.inferQueueMs;
    task.sessionIdleMs = frameResult.sessionIdleMs;
    task.runActive = frameResult.runActive;
    try {
        cv::Mat blob = frameResult.preprocessed;
        const float preprocessMs = frameResult.preprocessMs;

        auto t1 = std::chrono::high_resolution_clock::now();
        std::array<int64_t, 4> inputShape = {1, 3, inputH, inputW};
        auto memInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        auto inputTensor = Ort::Value::CreateTensor<float>(
            memInfo, blob.ptr<float>(), blob.total(),
            inputShape.data(), inputShape.size());

        const char *inNames[] = {inputName_.c_str()};
        int outputSlotIdx = -1;
        OutputSlot *outputSlot = nullptr;
        if (outputElementCount_ > 0) {
            std::lock_guard<std::mutex> lk(outputMutex_);
            for (int i = 0; i < static_cast<int>(outputSlots_.size()); ++i) {
                if (!outputSlots_[static_cast<size_t>(i)].inUse) {
                    outputSlots_[static_cast<size_t>(i)].inUse = true;
                    outputSlotIdx = i;
                    outputSlot = &outputSlots_[static_cast<size_t>(i)];
                    break;
                }
            }
        }

        auto tRunStart = std::chrono::high_resolution_clock::now();
        std::vector<Ort::Value> outputs;
        if (outputSlot) {
            const auto &shape = outputShapes_[0];
            auto outputTensor = Ort::Value::CreateTensor<float>(
                memInfo, outputSlot->data.data(), outputSlot->data.size(),
                shape.data(), shape.size());
            tRunStart = std::chrono::high_resolution_clock::now();
            try {
                session->Run(Ort::RunOptions{nullptr},
                             inNames, &inputTensor, 1,
                             outputNamePointers_.data(), &outputTensor, 1);
            } catch (...) {
                std::lock_guard<std::mutex> lk(outputMutex_);
                outputSlots_[static_cast<size_t>(outputSlotIdx)].inUse = false;
                throw;
            }
        } else {
            tRunStart = std::chrono::high_resolution_clock::now();
            outputs = session->Run(
                Ort::RunOptions{nullptr}, inNames, &inputTensor, 1,
                outputNamePointers_.data(), outputNamePointers_.size());
        }
        auto t2 = std::chrono::high_resolution_clock::now();

        if (outputSlot) {
            task.outputData = outputSlot->data.data();
            task.outputGuard = std::shared_ptr<void>(
                outputSlot->data.data(),
                [this, outputSlotIdx](void *) {
                    std::lock_guard<std::mutex> lk(outputMutex_);
                    outputSlots_[static_cast<size_t>(outputSlotIdx)].inUse = false;
                });
        } else {
            task.outputs = std::move(outputs);
        }

        task.outputCopyMs = 0.0f;
        task.imgCols = origW;
        task.imgRows = origH;
        task.letterboxScale = frameResult.letterboxScale;
        task.letterboxPadX = frameResult.letterboxPadX;
        task.letterboxPadY = frameResult.letterboxPadY;
        task.preprocessMs = preprocessMs;
        task.inferMs = std::chrono::duration<float, std::milli>(t2 - t1).count();
        task.ortSetupMs =
            std::chrono::duration<float, std::milli>(tRunStart - t1).count();
        task.ortRunMs =
            std::chrono::duration<float, std::milli>(t2 - tRunStart).count();
    } catch (const std::exception &e) {
        LOG_WARN("Inference failed (ch=" + std::to_string(channelId_) +
                 "): " + e.what());
        callback(InferResult{});
        return;
    }
    task.callback = std::move(callback);

    PostTask droppedTask;
    bool dropped = false;
    {
        std::lock_guard<std::mutex> lk(postMutex_);
        // Keep only the newest waiting frame. This bounds retained ORT outputs;
        // a 13-output segmentation frame is roughly 9 MiB before postprocess.
        if (!postQueue_.empty()) {
            droppedTask = std::move(postQueue_.front());
            postQueue_.pop();
            dropped = true;
        }
        postQueue_.push(std::move(task));
    }
    if (dropped && droppedTask.callback) {
        droppedTask.callback(InferResult{});
    }
    postCv_.notify_one();
}

void InferenceWorker::postLoop()
{
    while (true) {
        PostTask task;
        {
            std::unique_lock<std::mutex> lk(postMutex_);
            postCv_.wait(lk, [this] {
                return !postQueue_.empty() || !postRunning_;
            });
            if (!postRunning_ && postQueue_.empty()) break;
            task = std::move(postQueue_.front());
            postQueue_.pop();
        }

        try {
            auto postStart = std::chrono::high_resolution_clock::now();
            std::vector<TensorView> tensors;
            std::vector<std::vector<int64_t>> dynamicShapes;
            if (!task.outputs.empty()) {
                tensors.reserve(task.outputs.size());
                const bool useCachedShapes =
                    outputShapes_.size() == task.outputs.size() &&
                    std::all_of(outputShapes_.begin(), outputShapes_.end(),
                                [](const auto &shape) {
                                    return !shape.empty() &&
                                           std::all_of(
                                               shape.begin(), shape.end(),
                                               [](int64_t dim) { return dim > 0; });
                                });
                if (!useCachedShapes) dynamicShapes.reserve(task.outputs.size());
                for (size_t i = 0; i < task.outputs.size(); ++i) {
                    const std::vector<int64_t> *shape = nullptr;
                    if (useCachedShapes) {
                        shape = &outputShapes_[i];
                    } else {
                        auto info = task.outputs[i].GetTensorTypeAndShapeInfo();
                        dynamicShapes.push_back(info.GetShape());
                        shape = &dynamicShapes.back();
                    }
                    tensors.push_back(
                        TensorView{task.outputs[i].GetTensorData<float>(), shape});
                }
            } else {
                if (outputShapes_.empty() || outputShapes_[0].empty()) {
                    throw std::runtime_error("missing fixed output shape");
                }
                tensors.push_back(
                    TensorView{task.outputData, &outputShapes_[0]});
            }

            PostprocessFrameInfo frame;
            frame.imageWidth = task.imgCols;
            frame.imageHeight = task.imgRows;
            frame.letterboxScale = task.letterboxScale;
            frame.letterboxPadX = task.letterboxPadX;
            frame.letterboxPadY = task.letterboxPadY;

            InferResult result;
            result.detections = runPostprocess(
                tensors, config_, postprocessKind_, applyClassFilter_, frame);
            result.decodeQueueMs = task.decodeQueueMs;
            result.preprocessWaitMs = task.preprocessWaitMs;
            result.preprocessMs = task.preprocessMs;
            result.inferQueueMs = task.inferQueueMs;
            result.sessionIdleMs = task.sessionIdleMs;
            result.runActive = task.runActive;
            result.inferMs = task.inferMs;
            result.ortSetupMs = task.ortSetupMs;
            result.ortRunMs = task.ortRunMs;
            result.outputCopyMs = task.outputCopyMs;

            const auto postEnd = std::chrono::high_resolution_clock::now();
            result.postprocessMs = std::chrono::duration<float, std::milli>(
                postEnd - postStart).count();
            result.totalMs = result.decodeQueueMs + result.preprocessWaitMs +
                             result.preprocessMs + result.inferQueueMs +
                             result.inferMs + result.outputCopyMs +
                             result.postprocessMs;
            task.callback(std::move(result));
        } catch (const std::exception &e) {
            LOG_WARN("Postprocess failed (ch=" + std::to_string(channelId_) +
                     "): " + e.what());
            if (task.callback) task.callback(InferResult{});
        }
    }
}
