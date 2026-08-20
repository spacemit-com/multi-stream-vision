#pragma once

#include <QObject>
#include <atomic>
#include <chrono>
#include <memory>
#include <string>
#include <functional>
#include <opencv2/core.hpp>
#include "app/config.h"
#include "core/frame_rate_limiter.h"
#include "core/yuv_frame.h"

struct DecodedFrame;
class FileSource;

/**
 * @brief 单路视频处理管道
 *
 * 数据流: RTSP → DEMUX → VDEC → [前处理 → 推理 → 后处理] → 显示/统计
 *
 * 前处理流程:
 *   1. dmabuf fd → cv::Mat (NV12→BGR色彩转换)
 *   2. letterbox缩放到模型尺寸 (保持宽高比)
 *   3. BGR→RGB通道转换 (按模型要求)
 *   4. 归一化: (pixel - mean) / std
 *   5. HWC→CHW格式转换 (如果模型需要)
 *
 * 后处理流程:
 *   1. 模型输出解析 (bbox坐标、confidence、class_id)
 *   2. confidence阈值过滤
 *   3. NMS非极大值抑制 (standard/soft/diou)
 *   4. 坐标逆变换 (letterbox → 原始尺寸)
 *   5. 最小框尺寸过滤
 *   6. 类别过滤 (可选)
 *   7. 目标跟踪 (可选, bytetrack/ocsort)
 *   8. 结果封装为DetectionResult
 */
class Pipeline : public QObject {
    Q_OBJECT

public:
    struct Keypoint {
        float x = 0.0f;
        float y = 0.0f;
        float score = 0.0f;
    };

    struct DetectionResult {
        float x1, y1, x2, y2;  // 原始图像坐标
        float score;
        int classId;
        int trackId = -1;      // 跟踪ID (-1=无跟踪)
        std::string label;
        std::vector<Keypoint> keypoints;
        // Keep compact polygons instead of copying full-resolution masks
        // through the queued Qt signal path.
        std::vector<std::vector<cv::Point2f>> maskContours;
    };

    struct FrameResult {
        int channelId;
        cv::Mat preprocessed;                   // Preprocessed NCHW float tensor.
        int nv12DmaFd = -1;
        int nv12Width = 0;
        int nv12Height = 0;
        int nv12Stride = 0;
        int origWidth = 0;                      // 预处理前 BGR 帧宽(用于坐标还原)
        int origHeight = 0;
        float letterboxScale = 1.0f;
        int letterboxPadX = 0;
        int letterboxPadY = 0;
        std::vector<DetectionResult> detections;
        float decodeQueueMs = 0;
        float preprocessWaitMs = 0;
        float preprocessMs = 0;
        float inferQueueMs = 0;
        float sessionIdleMs = 0;
        int runActive = 0;
        float inferMs = 0;
        float outputCopyMs = 0;
        float postprocessMs = 0;
        float totalMs = 0;
        uint64_t frameId = 0;
        // Keeps the decoded NV12 buffer alive only until preprocessing finishes.
        std::shared_ptr<void> nv12Guard;
        // Keeps the OpenCL output dma-buf slot alive until synchronous ORT
        // inference has consumed the tensor.
        std::shared_ptr<void> tensorGuard;
        std::chrono::steady_clock::time_point algorithmQueuedAt;
        std::chrono::steady_clock::time_point readyQueuedAt;
    };

    Pipeline(int channelId, const Config &config, QObject *parent = nullptr);
    ~Pipeline();

    bool start(const std::string &rtspUrl);
    void stop();
    bool isRunning() const { return running_.load(); }
    int channelId() const { return channelId_; }
    void setDisplayEnabled(bool enabled) {
        if (enabled) {
            displayRateResetRequested_.store(true, std::memory_order_release);
        }
        displayEnabled_.store(enabled, std::memory_order_release);
    }

signals:
    /// 显示通路：每帧都发射，携带解码出的 NV12 原始帧（用于直接显示）
    void displayFrameReady(int channelId, const YuvFrame &frame);
    /// 算法通路：按降频策略发射，携带待推理帧的 NV12 dmabuf 信息
    void frameProcessed(const Pipeline::FrameResult &result);
    void errorOccurred(int channelId, const QString &error);

private:
    void onFrame(const DecodedFrame &frame, std::function<void()> release = {});

    int channelId_;
    const Config &config_;
    std::atomic<bool> running_{false};
    std::atomic<bool> displayEnabled_{true};
    std::atomic<bool> displayRateResetRequested_{false};
    std::string sourceUrl_;   // RTSP URL or file path
    uint64_t frameCount_ = 0;
    FrameRateLimiter displayRateLimiter_;

    // File source (for local video file decoding + loop)
    std::unique_ptr<FileSource> fileSource_;

    // 算法通路降频：每 inferStride_ 帧送一次推理 (1=每帧, 3=每3帧推一次)
    int inferStride_ = 1;
    uint64_t inferCounter_ = 0;
    uint64_t decodedStatCount_ = 0;
    uint64_t algorithmStatCount_ = 0;
    std::chrono::steady_clock::time_point lastPipelineStatTime_;
};

// 队列连接(跨线程信号槽)所需的元类型注册声明
Q_DECLARE_METATYPE(Pipeline::FrameResult)
Q_DECLARE_METATYPE(Pipeline::DetectionResult)
Q_DECLARE_METATYPE(std::vector<Pipeline::DetectionResult>)
