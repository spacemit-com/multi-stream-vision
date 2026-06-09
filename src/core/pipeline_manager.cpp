#include "pipeline_manager.h"
#include "utils/frame_converter.h"
#include "utils/logger.h"
#include <onnxruntime_cxx_api.h>
#include "spacemit_ort_env.h"
#include <QTimer>
#include <algorithm>
#include <thread>
#include <unordered_map>

namespace {

std::shared_ptr<Ort::Session> createSession(Ort::Env &env, const std::string &modelPath)
{
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(1);
    std::unordered_map<std::string, std::string> epOpts;
    epOpts["SPACEMIT_EP_INTRA_THREAD_NUM"] = "2";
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
{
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
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "yolo-demo");

    sessions_.clear();
    sessions_.reserve(numSessions);
    try {
        for (int s = 0; s < numSessions; ++s) {
            sessions_.push_back(createSession(env, modelInfo->modelPath));
            LOG_INFO("ORT Session " + std::to_string(s) + " created: " + modelInfo->modelPath);
        }
    } catch (const std::exception &e) {
        LOG_ERROR("Failed to load model: " + std::string(e.what()));
        sessions_.clear();
        return false;
    }

    Ort::AllocatorWithDefaultOptions alloc;
    inputName_  = sessions_[0]->GetInputNameAllocated(0, alloc).get();
    outputName_ = sessions_[0]->GetOutputNameAllocated(0, alloc).get();

    for (int i = 0; i < count; i++) {
        auto worker = std::make_unique<InferenceWorker>(i, config_, inputName_, outputName_);
        workers_.push_back(std::move(worker));
    }

    // 共享 BGR 池槽位数：按通道数放大，覆盖每路在飞 buffer。
    // 每帧的 BGR slot 被 bufGuard 零拷贝持有，贯穿：队列(深度 kMaxQueuePerChannel)
    // + 刚产出待入队(1) + worker 推理在途 + 后处理在途。后两者由 numSessions 决定，
    // 且 worker 线程在通道间共享，故按 numSessions 额外预留双倍 slot 做余量，
    // 避免 9 路高负载下槽位恰好用尽触发 "pool exhausted, drop frame"。
    const int bgrSlotCount =
        count * (static_cast<int>(kMaxQueuePerChannel) + 1) + numSessions * 2 + 4;

    for (int i = 0; i < count; i++) {
        auto pipeline = std::make_unique<Pipeline>(i, config_);
        pipeline->setBgrPool(&sharedBgrPool_, bgrSlotCount);

        connect(pipeline.get(), &Pipeline::displayFrameReady,
                this, &PipelineManager::displayFrameReady);

        connect(pipeline.get(), &Pipeline::frameProcessed,
                this, &PipelineManager::onFrameProcessed);

        if (!pipeline->start(sources[i])) {
            LOG_ERROR("Failed to start pipeline " + std::to_string(i));
            stop();
            return false;
        }
        pipelines_.push_back(std::move(pipeline));
    }

    stats_.resize(count);
    for (auto &s : stats_) {
        s.lastStatTime = std::chrono::steady_clock::now();
    }

    channelQueues_.clear();
    channelQueues_.resize(count);
    rrIndex_ = 0;

    inferWorkerCount_ = numSessions;
    inferRunning_ = true;
    inferThreads_.clear();
    inferThreads_.reserve(numSessions);
    for (int s = 0; s < numSessions; ++s) {
        inferThreads_.emplace_back(&PipelineManager::inferLoop, this, s);
    }

    running_ = true;
    LOG_INFO("All pipelines started with " + std::to_string(numSessions) + " parallel sessions");
    return true;
}

void PipelineManager::stop()
{
    LOG_INFO("Stopping all pipelines...");
    for (auto &p : pipelines_) {
        p->stop();
    }
    pipelines_.clear();

    {
        std::lock_guard<std::mutex> lk(queueMutex_);
        inferRunning_ = false;
    }
    queueCv_.notify_all();
    for (auto &t : inferThreads_) {
        if (t.joinable()) t.join();
    }
    inferThreads_.clear();

    workers_.clear();
    sessions_.clear();
    stats_.clear();
    inferWorkerCount_ = 0;
    running_ = false;
}

void PipelineManager::onFrameProcessed(const Pipeline::FrameResult &result)
{
    int ch = result.channelId;
    std::lock_guard<std::mutex> lk(queueMutex_);
    if (ch < 0 || ch >= static_cast<int>(channelQueues_.size())) return;
    auto &q = channelQueues_[ch];
    if (q.size() >= kMaxQueuePerChannel) q.pop();
    q.push(result);
    queueCv_.notify_all();
}

void PipelineManager::inferLoop(int sessionId)
{
    while (true) {
        Pipeline::FrameResult frame;
        {
            std::unique_lock<std::mutex> lk(queueMutex_);
            queueCv_.wait(lk, [this] {
                if (!inferRunning_) return true;
                for (auto &q : channelQueues_) if (!q.empty()) return true;
                return false;
            });
            if (!inferRunning_) break;

            int n = static_cast<int>(channelQueues_.size());
            bool found = false;
            for (int i = 0; i < n; i++) {
                int ch = (rrIndex_ + i) % n;
                if (!channelQueues_[ch].empty()) {
                    frame = std::move(channelQueues_[ch].front());
                    channelQueues_[ch].pop();
                    rrIndex_ = (ch + 1) % n;
                    found = true;
                    break;
                }
            }
            if (!found) continue;
        }

        int ch = frame.channelId;
        if (ch < 0 || ch >= static_cast<int>(workers_.size())) continue;
        if (sessionId < 0 || sessionId >= static_cast<int>(sessions_.size())) continue;

        auto session = sessions_[sessionId];
        workers_[ch]->submitInfer(session, frame, [this, ch](InferenceWorker::InferResult inferResult) {
            QMetaObject::invokeMethod(this, [this, ch, inferResult]() {
                if (ch < static_cast<int>(stats_.size())) {
                    auto &s = stats_[ch];
                    s.frameCount++;
                    s.detectionCount = static_cast<int>(inferResult.detections.size());
                    s.latencyMs = inferResult.totalMs;
                    auto now = std::chrono::steady_clock::now();
                    auto elapsed = std::chrono::duration<float>(now - s.lastStatTime).count();
                    if (elapsed >= config_.performance().statsIntervalMs / 1000.0f) {
                        s.fps = s.frameCount / elapsed;
                        s.frameCount = 0;
                        s.lastStatTime = now;
                        emit statsUpdated(ch, s.fps, s.detectionCount, s.latencyMs);
                    }
                }
                emit detectionsReady(ch, inferResult.detections);
            }, Qt::QueuedConnection);
        });
    }
}
