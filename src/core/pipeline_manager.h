#pragma once

#include <QObject>
#include <chrono>
#include <thread>
#include <queue>
#include <condition_variable>
#include <mutex>
#include <vector>
#include <onnxruntime_cxx_api.h>
#include "pipeline.h"
#include "inference_worker.h"
#include "model_manager.h"
#include "core/yuv_frame.h"
#include "app/config.h"

/**
 * @brief 多路Pipeline管理
 *
 * 管理N路Pipeline的生命周期，协调StreamManager和推理资源
 */
class PipelineManager : public QObject {
    Q_OBJECT

public:
    PipelineManager(const Config &config, ModelManager &modelManager, QObject *parent = nullptr);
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
    void inferLoop(int sessionId);

    const Config &config_;
    ModelManager &modelManager_;
    bool running_ = false;

    // 所有通道共享的单一 V2D BGR 池（避免每路一个 VB pool 触发池数量上限）。
    // 必须声明在 pipelines_/workers_ 之前，以保证析构时晚于它们——
    // 在飞的 FrameResult.bufGuard 释放回调会访问池内槽位。
    BgrPool sharedBgrPool_;

    std::vector<std::unique_ptr<Pipeline>> pipelines_;
    std::vector<std::unique_ptr<InferenceWorker>> workers_;

    std::vector<std::shared_ptr<Ort::Session>> sessions_;
    std::string inputName_;
    std::string outputName_;

    // Statistics
    struct ChannelStats {
        float fps = 0;
        int detectionCount = 0;
        float latencyMs = 0;
        uint64_t frameCount = 0;
        std::chrono::time_point<std::chrono::steady_clock> lastStatTime;
    };
    std::vector<ChannelStats> stats_;

    // 推理线程池
    static constexpr size_t kMaxQueuePerChannel = 2;
    std::vector<std::queue<Pipeline::FrameResult>> channelQueues_;
    int rrIndex_ = 0;
    std::mutex queueMutex_;
    std::condition_variable queueCv_;
    std::vector<std::thread> inferThreads_;
    bool inferRunning_ = false;
    int inferWorkerCount_ = 0;
};
