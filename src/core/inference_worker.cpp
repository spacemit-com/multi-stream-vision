#include "inference_worker.h"
#include "utils/logger.h"
#include <chrono>
#include <vision_service.h>  // ai-sdk
#include <opencv2/imgcodecs.hpp>

InferenceWorker::InferenceWorker(int channelId, const Config &config,
                                 std::shared_ptr<VisionService> sharedService,
                                 std::shared_ptr<std::mutex> serviceMutex)
    : channelId_(channelId)
    , config_(config)
    , service_(std::move(sharedService))
    , serviceMutex_(std::move(serviceMutex))
{
}

InferenceWorker::~InferenceWorker() = default;

InferenceWorker::InferResult InferenceWorker::infer(const Pipeline::FrameResult &frameResult)
{
    InferResult result;
    result.preprocessMs = frameResult.preprocessMs;

    // Skip frame logic
    if (config_.inference().skipFrames > 0) {
        skipCounter_++;
        if (skipCounter_ <= config_.inference().skipFrames) {
            return result;  // Skip this frame
        }
        skipCounter_ = 0;
    }

    if (!service_) {
        return result;
    }

    auto start = std::chrono::high_resolution_clock::now();
    printf("@@@@@InferenceWorker[%d] running inference...\n", channelId_);

    // === DEBUG: 保存前5帧 ===
    static std::atomic<int> saveCount{0};
    if (saveCount < 5) {
        int idx = saveCount++;
        std::string path = "/tmp/infer_ch" + std::to_string(channelId_) +
                           "_" + std::to_string(idx) +
                           "_type" + std::to_string(frameResult.frame.type()) + ".png";
        cv::imwrite(path, frameResult.frame);printf("@@@@@saved frame: %s\n", path.c_str());
    }
    // === END DEBUG ===

    // Call VisionService::InferImage (加锁，NPU硬件串行)
    std::vector<VisionServiceResult> visionResults;
    VisionServiceStatus status;
    {
        std::lock_guard<std::mutex> lock(*serviceMutex_);
        status = service_->InferImage(
            frameResult.frame,  // 原始BGR帧，VisionService内部会做前处理
            &visionResults,
            config_.model().confThreshold,
            config_.model().iouThreshold);
    }

    auto inferEnd = std::chrono::high_resolution_clock::now();
    result.inferMs = std::chrono::duration<float, std::milli>(inferEnd - start).count();

    if (status != VISION_SERVICE_OK) {
        LOG_ERROR("InferenceWorker[" + std::to_string(channelId_) +
                  "] inference failed: " + std::to_string(static_cast<int>(status)));
        return result;
    }

    // Get timing info from VisionService
    // VisionServiceTiming timing = service_->GetLastTiming();
    // result.inferMs = timing.model_infer_ms;

    // ===== 后处理: VisionServiceResult → DetectionResult =====
    auto postStart = std::chrono::high_resolution_clock::now();

    const auto &postCfg = config_.postprocess();
    int origW = frameResult.frame.cols;
    int origH = frameResult.frame.rows;

    for (const auto &vr : visionResults) {
        // VisionService returns 0-score for empty slots
        if (vr.score <= 0) break;

        Pipeline::DetectionResult det;
        det.x1 = vr.x1;
        det.y1 = vr.y1;
        det.x2 = vr.x2;
        det.y2 = vr.y2;
        det.score = vr.score;
        det.classId = vr.label;
        det.trackId = vr.track_id;

        // 最小框尺寸过滤
        float boxW = det.x2 - det.x1;
        float boxH = det.y2 - det.y1;
        if (boxW < postCfg.minBoxSize || boxH < postCfg.minBoxSize) {
            continue;
        }

        // 类别过滤
        if (!postCfg.classFilter.empty()) {
            bool found = false;
            for (int cls : postCfg.classFilter) {
                if (cls == det.classId) { found = true; break; }
            }
            if (!found) continue;
        }

        // Clamp坐标
        det.x1 = std::max(0.0f, std::min(det.x1, static_cast<float>(origW)));
        det.y1 = std::max(0.0f, std::min(det.y1, static_cast<float>(origH)));
        det.x2 = std::max(0.0f, std::min(det.x2, static_cast<float>(origW)));
        det.y2 = std::max(0.0f, std::min(det.y2, static_cast<float>(origH)));

        result.detections.push_back(det);

        if (static_cast<int>(result.detections.size()) >= postCfg.maxDetections) {
            break;
        }
    }

    auto postEnd = std::chrono::high_resolution_clock::now();
    result.postprocessMs = std::chrono::duration<float, std::milli>(postEnd - postStart).count();
    result.totalMs = result.preprocessMs + result.inferMs + result.postprocessMs;

    

    printf("@@@@@InferenceWorker[%d] detections=%zu infer=%.1fms\n",
           channelId_, result.detections.size(), result.inferMs);
    for (size_t i = 0; i < result.detections.size(); i++) {
        const auto &d = result.detections[i];
        printf("  [%zu] cls=%d score=%.3f box=(%.1f,%.1f,%.1f,%.1f)\n",
               i, d.classId, d.score, d.x1, d.y1, d.x2, d.y2);
    }
    fflush(stdout);

    return result;
}
