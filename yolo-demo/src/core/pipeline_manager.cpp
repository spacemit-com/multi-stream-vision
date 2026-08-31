#include "pipeline_manager.h"
#include "display_frame_handoff.h"
#include "preprocess_stage.h"
#include "utils/logger.h"
#include <onnxruntime_cxx_api.h>
#include "spacemit_ort_env.h"
#include <QMetaObject>
#include <algorithm>
#include <cstdlib>
#include <unordered_map>

namespace {

std::shared_ptr<Ort::Session> createSession(Ort::Env &env, const std::string &modelPath,
                                            int intraThreads)
{
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(1);
    std::unordered_map<std::string, std::string> epOpts;
    epOpts["SPACEMIT_EP_INTRA_THREAD_NUM"] = std::to_string(intraThreads);
    try {
        SessionOptionsSpaceMITEnvInit(opts, epOpts);
    } catch (const Ort::Exception &e) {
        LOG_WARN("SpaceMIT EP unavailable, fallback to CPU: " + std::string(e.what()));
    }
    return std::make_shared<Ort::Session>(env, modelPath.c_str(), opts);
}

} // namespace

PipelineManager::PipelineManager(const Config &config, ModelManager &modelManager, QObject *parent)
    : QObject(parent)
    , config_(config)
    , modelManager_(modelManager)
    , displayEnabled_(config.display().mode == "video")
{
    displayHandoff_ = std::make_unique<DisplayFrameHandoff>();
    connect(displayHandoff_.get(), &DisplayFrameHandoff::frameReady,
            this, &PipelineManager::displayFrameReady);
    connect(displayHandoff_.get(), &DisplayFrameHandoff::framesCleared,
            this, &PipelineManager::displayFramesCleared);
}

PipelineManager::~PipelineManager()
{
    stop();
}

bool PipelineManager::start(int numChannels)
{
    if (running_) {
        stop();
    }

    const auto &sources = config_.streams().sources;
    int count = std::min(numChannels, static_cast<int>(sources.size()));

    LOG_INFO("Starting " + std::to_string(count) + " pipelines");

    const auto *modelInfo = modelManager_.currentModel();
    if (!modelInfo || !modelInfo->downloaded) {
        LOG_ERROR("Model not available: " + config_.model().id);
        return false;
    }

    const int numSessions = std::max(1, config_.inference().numSessions);
    const int intraThreads = std::max(1, config_.inference().intraThreads);
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "yolo-demo");

    if (numSessions * intraThreads > 8) {
        LOG_WARN("num_sessions(" + std::to_string(numSessions) + ") * intra_threads(" +
                 std::to_string(intraThreads) + ") > 8 TCM blocks; EP may fail if TCM is exhausted");
    }

    sessions_.clear();
    sessions_.reserve(numSessions);
    try {
        for (int s = 0; s < numSessions; ++s) {
            sessions_.push_back(createSession(env, modelInfo->modelPath, intraThreads));
            LOG_INFO("ORT Session " + std::to_string(s) + " created: " + modelInfo->modelPath);
        }
    } catch (const std::exception &e) {
        LOG_ERROR("Failed to load model: " + std::string(e.what()));
        sessions_.clear();
        return false;
    }

    Ort::AllocatorWithDefaultOptions alloc;
    inputName_ = sessions_[0]->GetInputNameAllocated(0, alloc).get();
    outputNames_.clear();
    outputShapes_.clear();
    const size_t outputCount = sessions_[0]->GetOutputCount();
    outputNames_.reserve(outputCount);
    outputShapes_.reserve(outputCount);
    for (size_t outputIndex = 0; outputIndex < outputCount; ++outputIndex) {
        outputNames_.push_back(
            sessions_[0]->GetOutputNameAllocated(outputIndex, alloc).get());
        try {
            // Keep TypeInfo alive while reading TensorTypeAndShapeInfo. Chaining
            // these calls leaves the latter referring to a destroyed temporary
            // with the ONNX Runtime version shipped on the board.
            auto typeInfo = sessions_[0]->GetOutputTypeInfo(outputIndex);
            auto tensorInfo = typeInfo.GetTensorTypeAndShapeInfo();
            outputShapes_.push_back(tensorInfo.GetShape());
        } catch (const std::exception &e) {
            LOG_WARN("Failed to query output shape for " + outputNames_.back() +
                     ", fallback to ORT allocated output: " + e.what());
            outputShapes_.emplace_back();
        }
    }
    if (!modelInfo->spec) {
        LOG_ERROR("Model has no runtime specification: " + modelInfo->id);
        return false;
    }
    const auto &requestedOutputs = modelInfo->spec->requestedOutputs;
    if (!requestedOutputs.empty()) {
        std::vector<std::string> selectedNames;
        std::vector<std::vector<int64_t>> selectedShapes;
        selectedNames.reserve(requestedOutputs.size());
        selectedShapes.reserve(requestedOutputs.size());
        for (size_t outputIndex : requestedOutputs) {
            if (outputIndex >= outputNames_.size()) {
                LOG_ERROR("Requested output index is out of range for " +
                          modelInfo->id);
                return false;
            }
            selectedNames.push_back(std::move(outputNames_[outputIndex]));
            selectedShapes.push_back(std::move(outputShapes_[outputIndex]));
        }
        outputNames_ = std::move(selectedNames);
        outputShapes_ = std::move(selectedShapes);
    }
    LOG_INFO("Model output count: " + std::to_string(outputNames_.size()));

    for (int i = 0; i < count; i++) {
        auto worker = std::make_unique<InferenceWorker>(
            i, config_, inputName_, outputNames_, outputShapes_,
            modelInfo->spec->postprocess,
            modelInfo->spec->applyClassFilter);
        workers_.push_back(std::move(worker));
    }

    const int preprocessorCount = std::min(2, std::max(1, count));
    // Slots are handed directly from OpenCL to ORT. When all slots are in use,
    // preprocessing applies backpressure instead of allocating a second tensor
    // pool or dropping into a full-frame memcpy.
    const int tensorSlotCount = std::max(8, numSessions);

    // Stats must be ready before pipelines can emit frameProcessed.
    stats_.resize(count);
    const auto statsStart = std::chrono::steady_clock::now();
    for (auto &s : stats_) {
        resetChannelStats(s, statsStart);
    }

    if (displayEnabled_) {
        displayHandoff_->reset(count);
    } else {
        displayHandoff_->stopAndClear();
    }
    preprocessStage_ = std::make_unique<PreprocessStage>();
    if (!preprocessStage_->start(config_, count, preprocessorCount, tensorSlotCount)) {
        LOG_ERROR("Failed to start preprocess stage");
        stop();
        return false;
    }

    for (int i = 0; i < count; i++) {
        auto pipeline = std::make_unique<Pipeline>(i, config_);
        pipeline->setDisplayEnabled(displayEnabled_);

        connect(pipeline.get(), &Pipeline::displayFrameReady,
                displayHandoff_.get(), &DisplayFrameHandoff::onDecodedFrame,
                Qt::DirectConnection);

        // Direct connection keeps decode-thread work to a lightweight enqueue.
        connect(pipeline.get(), &Pipeline::frameProcessed,
                this, &PipelineManager::onFrameProcessed, Qt::DirectConnection);

        if (!pipeline->start(sources[i])) {
            LOG_ERROR("Failed to start pipeline " + std::to_string(i));
            stop();
            return false;
        }
        pipelines_.push_back(std::move(pipeline));
    }

    inferenceDispatcher_ = std::make_unique<InferenceDispatcher>();
    inferenceDispatcher_->start(
        numSessions, &sessions_, &workers_, preprocessStage_.get(),
        [this](int channelId, InferenceWorker::InferResult inferResult) {
            QMetaObject::invokeMethod(
                this,
                [this, channelId, inferResult = std::move(inferResult)]() mutable {
                    handleInferResult(channelId, std::move(inferResult));
                },
                Qt::QueuedConnection);
        });

    running_ = true;
    LOG_INFO("All pipelines started with " + std::to_string(numSessions) + " parallel sessions");
    return true;
}

void PipelineManager::setDisplayEnabled(bool enabled)
{
    if (displayEnabled_ == enabled) return;

    displayEnabled_ = enabled;
    if (enabled) {
        displayHandoff_->reset(static_cast<int>(pipelines_.size()));
        for (auto &pipeline : pipelines_) {
            pipeline->setDisplayEnabled(true);
        }
    } else {
        for (auto &pipeline : pipelines_) {
            pipeline->setDisplayEnabled(false);
        }
        // Release the latest frame held by the handoff immediately. This also
        // invalidates already queued UI deliveries through its generation id.
        displayHandoff_->stopAndClear();
    }
}

void PipelineManager::stop()
{
    const bool hasResources = running_ || !pipelines_.empty() ||
                              preprocessStage_ || inferenceDispatcher_ ||
                              !workers_.empty() || !sessions_.empty();
    if (!hasResources) return;

    LOG_INFO("Stopping all pipelines...");
    displayHandoff_->stopAndClear();

    if (inferenceDispatcher_) {
        inferenceDispatcher_->requestStop();
    }
    if (inferenceDispatcher_) {
        inferenceDispatcher_->stop();
        inferenceDispatcher_.reset();
    }

    // No inference thread may retain an OpenCL tensor slot after this point.
    if (preprocessStage_) {
        preprocessStage_->stop();
    }

    // VDEC streamoff happens after queued/in-flight NV12 users are gone.
    for (auto &p : pipelines_) {
        p->stop();
    }
    pipelines_.clear();

    preprocessStage_.reset();

    workers_.clear();
    sessions_.clear();
    stats_.clear();
    running_ = false;
}

void PipelineManager::onFrameProcessed(const Pipeline::FrameResult &result)
{
    if (!preprocessStage_) return;

    const auto now = std::chrono::steady_clock::now();
    Pipeline::FrameResult frame = result;
    if (frame.algorithmQueuedAt != std::chrono::steady_clock::time_point{}) {
        frame.decodeQueueMs =
            std::chrono::duration<float, std::milli>(now - frame.algorithmQueuedAt).count();
    }
    frame.algorithmQueuedAt = now;
    preprocessStage_->enqueue(std::move(frame));
}
void PipelineManager::handleInferResult(int ch, InferenceWorker::InferResult inferResult)
{
    static const bool logResultDetails =
        std::getenv("YOLO_LOG_RESULT_DETAILS") != nullptr;
    if (logResultDetails) {
        size_t keypointCount = 0;
        size_t contourCount = 0;
        for (const auto &detection : inferResult.detections) {
            keypointCount += detection.keypoints.size();
            contourCount += detection.maskContours.size();
        }
        LOG_INFO("RESULT ch=" + std::to_string(ch) +
                 " det=" + std::to_string(inferResult.detections.size()) +
                 " keypoints=" + std::to_string(keypointCount) +
                 " contours=" + std::to_string(contourCount));
    }
    if (ch >= 0 && ch < static_cast<int>(stats_.size())) {
        auto &s = stats_[ch];
        addInferResult(s, inferResult);
        auto now = std::chrono::steady_clock::now();
        auto elapsed = std::chrono::duration<float>(now - s.lastStatTime).count();
        if (elapsed >= config_.performance().statsIntervalMs / 1000.0f) {
            s.fps = s.frameCount / elapsed;
            LOG_INFO(formatPerfLine(ch, s));
            resetInterval(s, now);
            emit statsUpdated(ch, s.fps, s.detectionCount, s.latencyMs);
        }
    }
    emit detectionsReady(ch, inferResult.detections);
}
