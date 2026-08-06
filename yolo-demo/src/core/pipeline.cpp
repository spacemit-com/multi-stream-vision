#include "pipeline.h"
#include "file_source.h"
#include "utils/logger.h"
#include <chrono>
#include <opencv2/imgproc.hpp>

Pipeline::Pipeline(int channelId, const Config &config, QObject *parent)
    : QObject(parent)
    , channelId_(channelId)
    , config_(config)
    , displayEnabled_(config.display().mode == "video")
    , displayRateLimiter_(config.performance().displayFps)
{
    // 算法通路降频：根据解码帧率 / 推理目标帧率计算跳帧步长
    // inferFps <= 0 表示每帧都推理 (inferStride_ = 1)
    const int decodeFps = config_.performance().decodeFps;
    const int inferFps = config_.inference().inferFps;
    if (inferFps > 0 && decodeFps > inferFps) {
        inferStride_ = decodeFps / inferFps;
        if (inferStride_ < 1) inferStride_ = 1;
    } else {
        inferStride_ = 1;
    }
}

Pipeline::~Pipeline()
{
    stop();
}

bool Pipeline::start(const std::string &source)
{
    sourceUrl_ = source;
    running_ = true;
    frameCount_ = 0;
    decodedStatCount_ = 0;
    algorithmStatCount_ = 0;
    displayRateLimiter_.reset();
    lastPipelineStatTime_ = std::chrono::steady_clock::now();

    // 判断输入源类型：本地文件 or RTSP流
    if (StreamsConfig::isFileSource(source)) {
        // 本地文件模式: 创建FileSource进行解码+循环播放
        // 利用VDEC硬件缩放直接输出模型所需分辨率，避免CPU resize开销
        const int decodeFps = config_.performance().decodeFps;
        const int scaleW = 640;
        const int scaleH = 360;
        fileSource_ = std::make_unique<FileSource>(channelId_, source, decodeFps, true,
                                                   scaleW, scaleH);
        fileSource_->setFrameCallback([this](const DecodedFrame &frame, std::function<void()> release) {
            this->onFrame(frame, std::move(release));
        });
        if (!fileSource_->start()) {
            LOG_ERROR("Pipeline[" + std::to_string(channelId_) +
                      "] Failed to start file source: " + source);
            running_ = false;
            return false;
        }
        LOG_INFO("Pipeline[" + std::to_string(channelId_) +
                 "] started (file): " + source);
    } else {
        // RTSP模式: 由StreamManager外部驱动帧回调
        LOG_INFO("Pipeline[" + std::to_string(channelId_) +
                 "] started (rtsp): " + source);
    }

    return true;
}

void Pipeline::stop()
{
    running_ = false;

    if (fileSource_) {
        fileSource_->stop();
        fileSource_.reset();
    }

    LOG_INFO("Pipeline[" + std::to_string(channelId_) + "] stopped");
}

void Pipeline::onFrame(const DecodedFrame &frame, std::function<void()> release)
{
    if (!running_) {
        if (release) release();
        return;
    }

    const uint64_t frameId = frameCount_++;
    decodedStatCount_++;
    const int width = static_cast<int>(frame.width);
    const int height = static_cast<int>(frame.height);
    const int stride = frame.stride > 0 ? static_cast<int>(frame.stride) : width;
    std::shared_ptr<void> nv12Guard;
    if (release) {
        nv12Guard = std::shared_ptr<void>(
            frame.virAddr,
            [rel = std::move(release)](void *) mutable { if (rel) rel(); });
    }
    bool displayFrame = false;
    if (displayEnabled_.load(std::memory_order_acquire)) {
        if (displayRateResetRequested_.exchange(false, std::memory_order_acq_rel)) {
            displayRateLimiter_.reset();
        }
        displayFrame = displayRateLimiter_.shouldRun(std::chrono::steady_clock::now());
    }

    // Do not construct or retain a YuvFrame when display is disabled/throttled.
    // This removes the stride-fix copy and the CPU-to-GL texture upload for
    // frames that cannot be presented.
    if (displayFrame && frame.virAddr != nullptr) {
        YuvFrame yuv;
        if (stride == width) {
            yuv.width = width;
            yuv.height = height;
            yuv.frameId = frameId;
            yuv.pts = frame.pts;
            yuv.data = std::shared_ptr<uint8_t[]>(
                static_cast<uint8_t *>(frame.virAddr),
                [guard = nv12Guard](uint8_t *) mutable { guard.reset(); });
        } else {
            yuv = YuvFrame::copyFromNV12(
                static_cast<const uint8_t *>(frame.virAddr),
                stride, width, height, frameId, frame.pts);
        }
        if (yuv.isValid()) {
            emit displayFrameReady(channelId_, yuv);
        }
    } else if (displayFrame) {
        nv12Guard.reset();
        LOG_ERROR("Pipeline[" + std::to_string(channelId_) +
                  "] frame virAddr is null, cannot display");
        return;
    }

    // ===== 算法通路：按降频策略决定是否送推理 =====
    if ((inferCounter_++ % inferStride_) != 0) {
        if (stride != width) nv12Guard.reset();
        return;
    }
    algorithmStatCount_++;
    const auto now = std::chrono::steady_clock::now();
    const float statElapsed = std::chrono::duration<float>(now - lastPipelineStatTime_).count();
    if (statElapsed >= config_.performance().statsIntervalMs / 1000.0f) {
        LOG_INFO("PIPE ch=" + std::to_string(channelId_) +
                 " decoded_fps=" + std::to_string(decodedStatCount_ / statElapsed) +
                 " alg_in_fps=" + std::to_string(algorithmStatCount_ / statElapsed) +
                 " infer_stride=" + std::to_string(inferStride_) +
                 " frame_id=" + std::to_string(frameId));
        decodedStatCount_ = 0;
        algorithmStatCount_ = 0;
        lastPipelineStatTime_ = now;
    }
    FrameResult result;
    result.channelId = channelId_;
    result.nv12DmaFd = frame.dmaFd;
    result.nv12Width = width;
    result.nv12Height = height;
    result.nv12Stride = stride;
    result.origWidth = width;
    result.origHeight = height;
    result.frameId = frameId;
    result.nv12Guard = nv12Guard;
    result.algorithmQueuedAt = now;

    emit frameProcessed(result);
}
