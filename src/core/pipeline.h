#pragma once

#include <QObject>
#include <atomic>
#include <memory>
#include <string>
#include <functional>
#include <opencv2/core.hpp>
#include "app/config.h"
#include "core/yuv_frame.h"
#include "utils/frame_converter.h"

// Forward declarations for MPP types
struct StreamFrameInfo;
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
    struct DetectionResult {
        float x1, y1, x2, y2;  // 原始图像坐标
        float score;
        int classId;
        int trackId = -1;      // 跟踪ID (-1=无跟踪)
        std::string label;
    };

    struct FrameResult {
        int channelId;
        cv::Mat frame;                          // 原始帧 (用于显示)
        cv::Mat preprocessed;                   // 前处理后 (用于调试)
        std::vector<DetectionResult> detections;
        float preprocessMs = 0;
        float inferMs = 0;
        float postprocessMs = 0;
        float totalMs = 0;
        uint64_t frameId = 0;
        std::shared_ptr<void> bufGuard;
    };

    Pipeline(int channelId, const Config &config, QObject *parent = nullptr);
    ~Pipeline();

    bool start(const std::string &rtspUrl);
    void stop();
    bool isRunning() const { return running_.load(); }
    int channelId() const { return channelId_; }

    /// 注入所有通道共享的 V2D BGR 池（由 PipelineManager 持有）及槽位总数
    void setBgrPool(BgrPool *pool, int slotCount) {
        sharedBgrPool_ = pool;
        bgrSlotCount_ = slotCount;
    }

signals:
    /// 显示通路：每帧都发射，携带解码出的 NV12 原始帧（用于直接显示）
    void displayFrameReady(int channelId, const YuvFrame &frame);
    /// 算法通路：按降频策略发射，携带待推理的 BGR 帧
    void frameProcessed(const Pipeline::FrameResult &result);
    void errorOccurred(int channelId, const QString &error);

private:
    // MPP StreamManager frame callback
    static int frameCallback(StreamFrameInfo *frame, void *userData);
    void onFrame(StreamFrameInfo *frame, std::function<void()> release = {});

    // 前处理
    cv::Mat preprocess(const cv::Mat &inputBGR);
    cv::Mat letterboxResize(const cv::Mat &src, int targetW, int targetH,
                            cv::Scalar padColor, float &scale, int &padX, int &padY);

    // 后处理
    std::vector<DetectionResult> postprocess(
        const std::vector<DetectionResult> &rawDetections,
        float scale, int padX, int padY,
        int origWidth, int origHeight);

    int channelId_;
    const Config &config_;
    std::atomic<bool> running_{false};
    std::string sourceUrl_;   // RTSP URL or file path
    uint64_t frameCount_ = 0;

    // File source (for local video file decoding + loop)
    std::unique_ptr<FileSource> fileSource_;

    // Letterbox逆变换参数 (每帧更新)
    float letterboxScale_ = 1.0f;
    int letterboxPadX_ = 0;
    int letterboxPadY_ = 0;

    // 算法通路降频：每 inferStride_ 帧送一次推理 (1=每帧, 3=每3帧推一次)
    int inferStride_ = 1;
    uint64_t inferCounter_ = 0;

    // 共享 V2D BGR 池（所属权在 PipelineManager），所有通道共用一个池
    BgrPool *sharedBgrPool_ = nullptr;
    int bgrSlotCount_ = kBgrSlots;
};

// 队列连接(跨线程信号槽)所需的元类型注册声明
Q_DECLARE_METATYPE(Pipeline::FrameResult)
Q_DECLARE_METATYPE(Pipeline::DetectionResult)
Q_DECLARE_METATYPE(std::vector<Pipeline::DetectionResult>)
