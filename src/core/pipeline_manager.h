#pragma once

#include <QObject>
#include <chrono>
#include <thread>
#include <queue>
#include <condition_variable>
#include <mutex>
#include <atomic>
#include <vector>
#include <onnxruntime_cxx_api.h>
#include "pipeline.h"
#include "inference_worker.h"
#include "model_manager.h"
#include "core/yuv_frame.h"
#include "app/config.h"
#include "utils/nv12_opencl_preprocessor.h"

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
    void preprocessLoop(int channelId);
    void inferLoop(int sessionId);

    const Config &config_;
    ModelManager &modelManager_;
    bool running_ = false;

    std::unique_ptr<Nv12OpenClPreprocessor> openClPreprocessor_;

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

    // ===== 三级流水线（解码 / 每路独立前处理 / 推理，逐级解耦）=====
    // 1) 解码线程(Pipeline::onFrame → onFrameProcessed, Qt::DirectConnection)：每帧发显示，
    //    并把待推理帧的 NV12 信息塞进本通道输入队列 channelQueues_[ch]（深度1, 替换最新）。
    //    这一步极轻、不阻塞 → 解码/显示跑满源帧率。
    // 2) 每通道一个前处理线程 preprocessLoop(ch)：取本通道 NV12 → OpenCL 前处理 → clone 到堆
    //    （随即释放 CMA 槽）→ 存入本通道就绪队列 readyQueues_[ch]（深度1, 替换最新）。
    // 3) 推理线程 inferLoop：4 个 session 以共享游标 inferRr_ 平均轮询各通道就绪队列 → 仅 Run。
    // 两级队列均深度1：新帧直接替换旧帧，保证下游永远拿到该路最新帧。
    std::vector<std::queue<Pipeline::FrameResult>> channelQueues_;  // 每通道 NV12 输入, 深度1
    std::mutex queueMutex_;
    std::condition_variable queueCv_;
    std::vector<std::thread> preprocessThreads_;                    // 每通道一个

    std::vector<std::queue<Pipeline::FrameResult>> readyQueues_;    // 每通道就绪(堆张量), 深度1
    int inferRr_ = 0;                                               // 跨通道轮询游标(4 session 共享)
    std::mutex inferQueueMutex_;
    std::condition_variable inferQueueCv_;
    std::vector<std::thread> inferThreads_;

    std::atomic<bool> inferRunning_{false};
};
