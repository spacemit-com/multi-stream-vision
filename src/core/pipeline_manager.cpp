#include "pipeline_manager.h"
#include "utils/frame_converter.h"
#include "utils/logger.h"
#include <vision_service.h>
#include <QTimer>
#include <thread>

PipelineManager::PipelineManager(const Config &config, QObject *parent)
    : QObject(parent)
    , config_(config)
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
    printf("@@@@@PipelineManager::start numChannels=%d\n", numChannels);

    const auto &sources = config_.streams().sources;
    int count = std::min(numChannels, static_cast<int>(sources.size()));

    LOG_INFO("Starting " + std::to_string(count) + " pipelines");

    // Create shared VisionService instance (NPU hardware concurrency is limited)
    const auto &modelCfg = config_.model();
    std::string configPath = modelCfg.configDir + "/" + modelCfg.id + ".yaml";
    try {
        sharedService_ = VisionService::Create(configPath, "", false);
    } catch (const std::exception &e) {
        LOG_ERROR("Failed to create VisionService: " + std::string(e.what()));
        return false;
    }
    if (!sharedService_) {
        LOG_ERROR("VisionService creation returned null, config: " + configPath);
        return false;
    }
    serviceMutex_ = std::make_shared<std::mutex>();
    LOG_INFO("Shared VisionService created, model: " + modelCfg.id);

    // Create inference workers sharing the single VisionService
    for (int i = 0; i < count; i++) {
        auto worker = std::make_unique<InferenceWorker>(
            i, config_, sharedService_, serviceMutex_);
        workers_.push_back(std::move(worker));
    }

    // Create and start pipelines
    for (int i = 0; i < count; i++) {
        auto pipeline = std::make_unique<Pipeline>(i, config_);

        // 显示通路：YUV 底图直接透传到 UI (每帧)
        connect(pipeline.get(), &Pipeline::displayFrameReady,
                this, &PipelineManager::displayFrameReady);

        // 算法通路：帧 → 推理 worker → 检测框
        connect(pipeline.get(), &Pipeline::frameProcessed,
                this, &PipelineManager::onFrameProcessed);

        if (!pipeline->start(sources[i])) {
            LOG_ERROR("Failed to start pipeline " + std::to_string(i));
            stop();
            return false;
        }
        pipelines_.push_back(std::move(pipeline));
    }

    // Init stats
    stats_.resize(count);
    for (auto &s : stats_) {
        s.lastStatTime = std::chrono::steady_clock::now();
    }

    // 启动推理线程（单线程串行消费，NPU无竞争）
    inferRunning_ = true;
    inferThread_ = std::thread(&PipelineManager::inferLoop, this);

    running_ = true;
    LOG_INFO("All pipelines started");
    return true;
}

void PipelineManager::stop()
{
    LOG_INFO("Stopping all pipelines...");
    for (auto &p : pipelines_) {
        p->stop();
    }
    pipelines_.clear();

    // 停止推理线程
    {
        std::lock_guard<std::mutex> lk(queueMutex_);
        inferRunning_ = false;
    }
    queueCv_.notify_all();
    if (inferThread_.joinable()) inferThread_.join();

    workers_.clear();
    sharedService_.reset();
    serviceMutex_.reset();
    stats_.clear();
    running_ = false;
}

void PipelineManager::onFrameProcessed(const Pipeline::FrameResult &result)
{
    std::lock_guard<std::mutex> lk(queueMutex_);
    // 队列满时丢弃最旧帧，防止延迟积压
    if (inferQueue_.size() >= kMaxQueueSize) inferQueue_.pop();
    inferQueue_.push(result);
    queueCv_.notify_one();
}

void PipelineManager::inferLoop()
{
    while (true) {
        Pipeline::FrameResult frame;
        {
            std::unique_lock<std::mutex> lk(queueMutex_);
            queueCv_.wait(lk, [this] {
                return !inferQueue_.empty() || !inferRunning_;
            });
            if (!inferRunning_ && inferQueue_.empty()) break;
            frame = std::move(inferQueue_.front());
            inferQueue_.pop();
        }

        int ch = frame.channelId;
        if (ch < 0 || ch >= static_cast<int>(workers_.size())) continue;

        auto inferResult = workers_[ch]->infer(frame);

        // 打印推理结果
        printf("@@@@@[ch=%d] detections=%zu\n", ch, inferResult.detections.size());
        for (size_t i = 0; i < inferResult.detections.size(); i++) {
            const auto &d = inferResult.detections[i];
            printf("  [%zu] cls=%d score=%.3f x1=%.1f y1=%.1f x2=%.1f y2=%.1f trackId=%d\n",
                   i, d.classId, d.score, d.x1, d.y1, d.x2, d.y2, d.trackId);
        }

        // 回到主线程更新 stats 并发射信号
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
    }
}
