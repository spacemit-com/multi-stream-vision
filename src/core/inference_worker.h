#pragma once

#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include "app/config.h"
#include "pipeline.h"

// Forward declaration
class VisionService;

/**
 * @brief 推理工作线程
 *
 * 多路共享VisionService实例（NPU硬件并发数有限），通过互斥锁串行推理。
 * 接收前处理后的帧，执行推理，返回后处理结果。
 *
 * 推理流程:
 *   1. 接收预处理帧 (cv::Mat, float32, [640,640,3])
 *   2. 加锁后调用 VisionService::InferImage()
 *   3. 获取原始检测结果 (模型输出空间坐标)
 *   4. 后处理: 过滤+坐标还原
 *   5. 返回最终DetectionResult列表
 */
class InferenceWorker {
public:
    struct InferResult {
        std::vector<Pipeline::DetectionResult> detections;
        float preprocessMs = 0;   // 前处理耗时
        float inferMs = 0;        // 纯推理耗时
        float postprocessMs = 0;  // 后处理耗时
        float totalMs = 0;        // 总耗时
    };

    /// 共享模式构造: 多个worker共用service和mutex
    InferenceWorker(int channelId, const Config &config,
                    std::shared_ptr<VisionService> sharedService,
                    std::shared_ptr<std::mutex> serviceMutex);
    ~InferenceWorker();

    InferResult infer(const Pipeline::FrameResult &frameResult);

    int channelId() const { return channelId_; }

private:
    int channelId_;
    const Config &config_;
    std::shared_ptr<VisionService> service_;
    std::shared_ptr<std::mutex> serviceMutex_;

    // Skip frame counter
    int skipCounter_ = 0;
};
