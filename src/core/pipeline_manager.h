#pragma once

#include <QObject>
#include <memory>
#include <thread>
#include <queue>
#include <condition_variable>
#include <mutex>
#include <vector>
#include "pipeline.h"
#include "inference_worker.h"
#include "core/yuv_frame.h"
#include "app/config.h"

class VisionService;

/**
 * @brief 多路Pipeline管理
 *
 * 管理N路Pipeline的生命周期，协调StreamManager和推理资�?
 */
class PipelineManager : public QObject {
    Q_OBJECT

public:
    PipelineManager(const Config &config, QObject *parent = nullptr);
    ~PipelineManager();

    bool start(int numChannels);
    void stop();
    bool isRunning() const { return running_; }

signals:
    /// 显示通路：透传某路 YUV 底图 (每帧)
    void displayFrameReady(int channelId, const YuvFrame &frame);
    /// 算法通路：某路检测框更新 (降频)
    void detectionsReady(int channelId,
                         const std::vector<Pipeline::DetectionResult> &detections);
    void statsUpdated(int channelId, float fps,
                      int detectionCount, float latencyMs);

private:
    void onFrameProcessed(const Pipeline::FrameResult &result);
    void updateStats();
    void inferLoop();

    const Config &config_;
    bool running_ = false;

    std::vector<std::unique_ptr<Pipeline>> pipelines_;
    std::vector<std::unique_ptr<InferenceWorker>> workers_;

    // 共享推理资源 (NPU硬件并发有限)
    std::shared_ptr<VisionService> sharedService_;
    std::shared_ptr<std::mutex> serviceMutex_;

    // Statistics
    struct ChannelStats {
        float fps = 0;
        int detectionCount = 0;
        float latencyMs = 0;
        uint64_t frameCount = 0;
        std::chrono::time_point<std::chrono::steady_clock> lastStatTime;
    };
    std::vector<ChannelStats> stats_;

    // 推理线程
    static constexpr size_t kMaxQueueSize = 8;
    std::queue<Pipeline::FrameResult> inferQueue_;
    std::mutex queueMutex_;
    std::condition_variable queueCv_;
    std::thread inferThread_;
    bool inferRunning_ = false;
    int inferWorkerCount_ = 0;
};
