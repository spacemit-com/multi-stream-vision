#include "inference_worker.h"
#include "utils/logger.h"
#include <chrono>
#include <opencv2/dnn.hpp>

InferenceWorker::InferenceWorker(int channelId, const Config &config,
                                 const std::string &inputName,
                                 const std::string &outputName,
                                 const std::vector<int64_t> &outputShape)
    : channelId_(channelId)
    , config_(config)
    , inputName_(inputName)
    , outputName_(outputName)
    , outputShape_(outputShape)
    , postRunning_(true)
    , postThread_(&InferenceWorker::postLoop, this)
{
    bool fixedOutput = outputShape_.size() == 3;
    size_t elementCount = 1;
    for (int64_t dim : outputShape_) {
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
    if (!session) { callback(InferResult{}); return; }

    const auto &preCfg = config_.preprocess();
    const int inputW = preCfg.imageWidth;
    const int inputH = preCfg.imageHeight;

    // 前处理由各路 GPU OpenCL 前处理线程产出，这里直接用预处理张量
    // 缺张量则直接跳过该帧。
    const int origW = frameResult.origWidth  > 0 ? frameResult.origWidth  : inputW;
    const int origH = frameResult.origHeight > 0 ? frameResult.origHeight : inputH;
    if (frameResult.preprocessed.empty()) {
        callback(InferResult{}); return;
    }

    PostTask task;
    task.decodeQueueMs = frameResult.decodeQueueMs;
    task.preprocessWaitMs = frameResult.preprocessWaitMs;
    task.inferQueueMs = frameResult.inferQueueMs;
    task.sessionIdleMs = frameResult.sessionIdleMs;
    task.runActive = frameResult.runActive;
    try {
        cv::Mat blob = frameResult.preprocessed;
        float preprocessMs = frameResult.preprocessMs;

        // ── 推理 ────────────────────────────────────────────────
        auto t1 = std::chrono::high_resolution_clock::now();
        std::array<int64_t, 4> inputShape = {1, 3, inputH, inputW};
        auto memInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        auto inputTensor = Ort::Value::CreateTensor<float>(
            memInfo, blob.ptr<float>(), blob.total(),
            inputShape.data(), inputShape.size());

        const char *inNames[]  = {inputName_.c_str()};
        const char *outNames[] = {outputName_.c_str()};
        int outputSlotIdx = -1;
        OutputSlot *outputSlot = nullptr;
        if (outputElementCount_ > 0) {
            std::lock_guard<std::mutex> lk(outputMutex_);
            for (int i = 0; i < static_cast<int>(outputSlots_.size()); ++i) {
                if (!outputSlots_[i].inUse) {
                    outputSlots_[i].inUse = true;
                    outputSlotIdx = i;
                    outputSlot = &outputSlots_[i];
                    break;
                }
            }
        }

        auto tRunStart = std::chrono::high_resolution_clock::now();
        std::vector<Ort::Value> outputs;
        if (outputSlot) {
            auto outputTensor = Ort::Value::CreateTensor<float>(
                memInfo, outputSlot->data.data(), outputSlot->data.size(),
                outputShape_.data(), outputShape_.size());
            tRunStart = std::chrono::high_resolution_clock::now();
            try {
                session->Run(Ort::RunOptions{nullptr},
                             inNames, &inputTensor, 1,
                             outNames, &outputTensor, 1);
            } catch (...) {
                std::lock_guard<std::mutex> lk(outputMutex_);
                if (outputSlotIdx >= 0 &&
                    outputSlotIdx < static_cast<int>(outputSlots_.size())) {
                    outputSlots_[outputSlotIdx].inUse = false;
                }
                throw;
            }
        } else {
            tRunStart = std::chrono::high_resolution_clock::now();
            outputs = session->Run(Ort::RunOptions{nullptr},
                                   inNames, &inputTensor, 1,
                                   outNames, 1);
        }
        auto t2 = std::chrono::high_resolution_clock::now();
        float inferMs = std::chrono::duration<float, std::milli>(t2 - t1).count();
        float ortSetupMs = std::chrono::duration<float, std::milli>(tRunStart - t1).count();
        float ortRunMs = std::chrono::duration<float, std::milli>(t2 - tRunStart).count();

        // ── 取输出，组装后处理任务 ────────────────────────────────
        int64_t num_out = 0;
        int64_t num_anchors = 0;
        if (outputSlot) {
            num_out = outputShape_[1];
            num_anchors = outputShape_[2];
            task.outputData = outputSlot->data.data();
            task.outputGuard = std::shared_ptr<void>(
                outputSlot->data.data(),
                [this, outputSlotIdx](void *) {
                    std::lock_guard<std::mutex> lk(outputMutex_);
                    if (outputSlotIdx >= 0 &&
                        outputSlotIdx < static_cast<int>(outputSlots_.size())) {
                        outputSlots_[outputSlotIdx].inUse = false;
                    }
                });
        } else {
            auto shape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
            num_out = shape[1];
            num_anchors = shape[2];
            task.outputs = std::move(outputs);
            task.outputData = task.outputs[0].GetTensorData<float>();
        }
        task.outputCopyMs = 0.0f;
        task.numOut      = num_out;
        task.numAnchors  = num_anchors;
        task.imgCols     = origW;
        task.imgRows     = origH;
        task.letterboxScale = frameResult.letterboxScale;
        task.letterboxPadX = frameResult.letterboxPadX;
        task.letterboxPadY = frameResult.letterboxPadY;
        task.preprocessMs = preprocessMs;
        task.inferMs     = inferMs;
        task.ortSetupMs = ortSetupMs;
        task.ortRunMs = ortRunMs;
    } catch (const std::exception &e) {
        LOG_WARN("Inference failed (ch=" + std::to_string(channelId_) +
                 "): " + e.what());
        callback(InferResult{});
        return;
    }
    task.callback    = std::move(callback);

    {
        std::lock_guard<std::mutex> lk(postMutex_);
        postQueue_.push(std::move(task));
    }
    postCv_.notify_one();
}

void InferenceWorker::postLoop()
{
    std::vector<float> bestScores;
    std::vector<int> bestClassIds;

    while (true) {
        PostTask task;
        {
            std::unique_lock<std::mutex> lk(postMutex_);
            postCv_.wait(lk, [this] { return !postQueue_.empty() || !postRunning_; });
            if (!postRunning_ && postQueue_.empty()) break;
            task = std::move(postQueue_.front());
            postQueue_.pop();
        }

      try {
        auto t2 = std::chrono::high_resolution_clock::now();

        const auto &postCfg   = config_.postprocess();
        const int64_t num_anchors = task.numAnchors;
        const int64_t num_out     = task.numOut;
        const int     num_classes = static_cast<int>(num_out - 4);
        const int inputW = config_.preprocess().imageWidth;
        const int inputH = config_.preprocess().imageHeight;
        const float fallbackScaleX = static_cast<float>(task.imgCols) / inputW;
        const float fallbackScaleY = static_cast<float>(task.imgRows) / inputH;
        const bool hasLetterbox = task.letterboxScale > 0.0f;
        const float *data = task.outputData;

        std::vector<cv::Rect> cvBoxes;
        std::vector<float>    cvScores;
        std::vector<int>      cvClassIds;
        bestScores.assign(static_cast<size_t>(num_anchors), -1.f);
        bestClassIds.assign(static_cast<size_t>(num_anchors), -1);

        if (postCfg.classFilter.empty()) {
            for (int c = 0; c < num_classes; ++c) {
                const float *scores = data + (4 + c) * num_anchors;
                for (int64_t a = 0; a < num_anchors; ++a) {
                    const size_t idx = static_cast<size_t>(a);
                    if (scores[a] > bestScores[idx]) {
                        bestScores[idx] = scores[a];
                        bestClassIds[idx] = c;
                    }
                }
            }
        } else {
            for (int f : postCfg.classFilter) {
                if (f < 0 || f >= num_classes) continue;
                const float *scores = data + (4 + f) * num_anchors;
                for (int64_t a = 0; a < num_anchors; ++a) {
                    const size_t idx = static_cast<size_t>(a);
                    if (scores[a] > bestScores[idx]) {
                        bestScores[idx] = scores[a];
                        bestClassIds[idx] = f;
                    }
                }
            }
        }

        for (int64_t a = 0; a < num_anchors; ++a) {
            const size_t idx = static_cast<size_t>(a);
            float best = bestScores[idx];
            int cls = bestClassIds[idx];
            if (best < config_.model().confThreshold) continue;
            float cx = data[0 * num_anchors + a], cy = data[1 * num_anchors + a];
            float w  = data[2 * num_anchors + a], h  = data[3 * num_anchors + a];
            float x0 = cx - w / 2.f;
            float y0 = cy - h / 2.f;
            float x1 = cx + w / 2.f;
            float y1 = cy + h / 2.f;
            if (hasLetterbox) {
                x0 = (x0 - task.letterboxPadX) * task.letterboxScale;
                x1 = (x1 - task.letterboxPadX) * task.letterboxScale;
                y0 = (y0 - task.letterboxPadY) * task.letterboxScale;
                y1 = (y1 - task.letterboxPadY) * task.letterboxScale;
            } else {
                x0 *= fallbackScaleX;
                x1 *= fallbackScaleX;
                y0 *= fallbackScaleY;
                y1 *= fallbackScaleY;
            }
            int bx = static_cast<int>(x0);
            int by = static_cast<int>(y0);
            int bw = static_cast<int>(x1 - x0);
            int bh = static_cast<int>(y1 - y0);
            if (bw < postCfg.minBoxSize || bh < postCfg.minBoxSize) continue;
            cvBoxes.emplace_back(bx, by, bw, bh);
            cvScores.push_back(best);
            cvClassIds.push_back(cls);
        }

        std::vector<int> indices;
        if (!cvBoxes.empty())
            cv::dnn::NMSBoxes(cvBoxes, cvScores, config_.model().confThreshold,
                              config_.model().iouThreshold, indices);

        InferResult result;
        result.decodeQueueMs = task.decodeQueueMs;
        result.preprocessWaitMs = task.preprocessWaitMs;
        result.preprocessMs = task.preprocessMs;
        result.inferQueueMs = task.inferQueueMs;
        result.sessionIdleMs = task.sessionIdleMs;
        result.runActive = task.runActive;
        result.inferMs      = task.inferMs;
        result.ortSetupMs = task.ortSetupMs;
        result.ortRunMs = task.ortRunMs;
        result.outputCopyMs = task.outputCopyMs;
        for (int idx : indices) {
            const auto &r = cvBoxes[idx];
            Pipeline::DetectionResult det;
            det.x1      = static_cast<float>(std::max(0, r.x));
            det.y1      = static_cast<float>(std::max(0, r.y));
            det.x2      = static_cast<float>(std::min(task.imgCols, r.x + r.width));
            det.y2      = static_cast<float>(std::min(task.imgRows, r.y + r.height));
            det.score   = cvScores[idx];
            det.classId = cvClassIds[idx];
            result.detections.push_back(det);
            if (static_cast<int>(result.detections.size()) >= postCfg.maxDetections) break;
        }

        auto t3 = std::chrono::high_resolution_clock::now();
        result.postprocessMs = std::chrono::duration<float, std::milli>(t3 - t2).count();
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
