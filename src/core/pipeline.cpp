#include "pipeline.h"
#include "file_source.h"
#include "utils/frame_converter.h"
#include "utils/logger.h"
#include <chrono>
#include <opencv2/imgproc.hpp>

// MPP headers (undef MIN/MAX to avoid redefinition with OpenCV)
#undef MIN
#undef MAX
extern "C" {
#include "stream/mpp_stream_manager.h"
}

Pipeline::Pipeline(int channelId, const Config &config, QObject *parent)
    : QObject(parent)
    , channelId_(channelId)
    , config_(config)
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

    // 判断输入源类型：本地文件 or RTSP流
    if (StreamsConfig::isFileSource(source)) {
        // 本地文件模式: 创建FileSource进行解码+循环播放
        // 利用VDEC硬件缩放直接输出模型所需分辨率，避免CPU resize开销
        const int decodeFps = config_.performance().decodeFps;
        const int scaleW = config_.preprocess().imageWidth;
        const int scaleH = config_.preprocess().imageHeight;
        fileSource_ = std::make_unique<FileSource>(channelId_, source, decodeFps, true,
                                                   scaleW, scaleH);
        fileSource_->setFrameCallback([this](StreamFrameInfo *frame, std::function<void()> release) {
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

int Pipeline::frameCallback(StreamFrameInfo *frame, void *userData)
{
    auto *self = static_cast<Pipeline *>(userData);
    if (self && self->running_) {
        self->onFrame(frame);
    }
    return 0;
}

void Pipeline::onFrame(StreamFrameInfo *frame, std::function<void()> release)
{
    if (!running_) return;

    const uint64_t frameId = frameCount_++;
    // ===== 显示通路：零拷贝包装 NV12，释放延迟到 YuvFrame 析构 =====
    if (frame->virAddr != nullptr) {
        int stride = frame->stride > 0 ? static_cast<int>(frame->stride)
                                       : static_cast<int>(frame->width);
        YuvFrame yuv = YuvFrame::wrapVirAddr(
            static_cast<const uint8_t *>(frame->virAddr),
            stride,
            static_cast<int>(frame->width), static_cast<int>(frame->height),
            frameId, frame->pts,
            std::move(release));
        if (yuv.isValid()) {
            emit displayFrameReady(channelId_, yuv);
        }
    } else {
        if (release) release();
        LOG_ERROR("Pipeline[" + std::to_string(channelId_) +
                  "] frame virAddr is null, cannot display");
    }

    // ===== 算法通路：按降频策略决定是否送推理 =====
    if ((inferCounter_++ % inferStride_) != 0) {
        return;
    }
#if 1
    // 算法通路需要 BGR 帧，使用 V2D 硬件 CSC (NV12 → BGR)
    std::shared_ptr<void> bufGuard;
    if (!sharedBgrPool_) {
        LOG_ERROR("Pipeline[" + std::to_string(channelId_) +
                  "] shared BGR pool not set");
        return;
    }
    cv::Mat bgrFrame = FrameConverter::dmabufToBGR_V2D(
        frame->dmaFd, frame->width, frame->height, frame->stride,
        *sharedBgrPool_, bgrSlotCount_, bufGuard);
    if (bgrFrame.empty()) {
        emit errorOccurred(channelId_, "Frame conversion failed");
        return;
    }

    // 发射帧处理完成信号 (BGR 帧交给 InferenceWorker)
    // printf("@@@@@Pipeline[%d] bgrFrame=%dx%d ch=%d type=%d\n",
    //        channelId_, bgrFrame.cols, bgrFrame.rows, bgrFrame.channels(), bgrFrame.type()); fflush(stdout);
    FrameResult result;
    result.channelId = channelId_;
    result.frame = bgrFrame;
    result.frameId = frameId;
    result.bufGuard = bufGuard;

    emit frameProcessed(result);
#endif
}

// =============================================================================
// 前处理流程
// =============================================================================

cv::Mat Pipeline::preprocess(const cv::Mat &inputBGR)
{
    const auto &cfg = config_.preprocess();

    // Step 1: Letterbox缩放 (保持宽高比，padding到目标尺寸)
    float scale;
    int padX, padY;
    cv::Scalar padColor(cfg.letterboxColor[0], cfg.letterboxColor[1], cfg.letterboxColor[2]);

    //printf("@@@@@ letterbox %d pixelFormat=%s normalize=%d mean=[%.2f, %.2f, %.2f] std=[%.2f, %.2f, %.2f]\n",
    //       cfg.letterbox, cfg.pixelFormat.c_str(), cfg.normalize,
    //       cfg.mean[0], cfg.mean[1], cfg.mean[2],
    //       cfg.std[0], cfg.std[1], cfg.std[2]);

    cv::Mat resized;
    if (cfg.letterbox) {
        resized = letterboxResize(inputBGR, cfg.imageWidth, cfg.imageHeight,
                                  padColor, scale, padX, padY);
        // 保存逆变换参数
        letterboxScale_ = scale;
        letterboxPadX_ = padX;
        letterboxPadY_ = padY;
    } else {
        cv::resize(inputBGR, resized, cv::Size(cfg.imageWidth, cfg.imageHeight));
        letterboxScale_ = static_cast<float>(cfg.imageWidth) / inputBGR.cols;
        letterboxPadX_ = 0;
        letterboxPadY_ = 0;
    }

    // Step 2: 色彩空间转换 (BGR → RGB, 如果模型需要)
    cv::Mat colorConverted;
    if (cfg.pixelFormat == "RGB") {
        cv::cvtColor(resized, colorConverted, cv::COLOR_BGR2RGB);
    } else {
        colorConverted = resized;  // BGR直接使用
    }

    // Step 3: 归一化 (uint8 → float32, 应用mean/std)
    cv::Mat normalized;
    if (cfg.normalize) {
        colorConverted.convertTo(normalized, CV_32FC3, 1.0 / 255.0);
        // 减均值、除标准差
        if (cfg.mean.size() == 3 && cfg.std.size() == 3) {
            cv::Mat channels[3];
            cv::split(normalized, channels);
            for (int i = 0; i < 3; i++) {
                channels[i] = (channels[i] - cfg.mean[i]) / cfg.std[i];
            }
            cv::merge(channels, 3, normalized);
        }
    } else {
        colorConverted.convertTo(normalized, CV_32FC3);
    }

    return normalized;
}

cv::Mat Pipeline::letterboxResize(const cv::Mat &src, int targetW, int targetH,
                                  cv::Scalar padColor, float &scale,
                                  int &padX, int &padY)
{
    int srcW = src.cols;
    int srcH = src.rows;
    //printf("@@@@@letterboxResize...\n");

    // 计算缩放比例 (取较小值以保持宽高比)
    float scaleW = static_cast<float>(targetW) / srcW;
    float scaleH = static_cast<float>(targetH) / srcH;
    scale = std::min(scaleW, scaleH);

    // 缩放后的尺寸
    int newW = static_cast<int>(srcW * scale);
    int newH = static_cast<int>(srcH * scale);

    // 计算padding
    padX = (targetW - newW) / 2;
    padY = (targetH - newH) / 2;

    // 缩放
    cv::Mat resized;
    cv::resize(src, resized, cv::Size(newW, newH), 0, 0, cv::INTER_LINEAR);

    // 创建目标图像并填充
    cv::Mat dst(targetH, targetW, src.type(), padColor);
    resized.copyTo(dst(cv::Rect(padX, padY, newW, newH)));

    return dst;
}

// =============================================================================
// 后处理流程
// =============================================================================

std::vector<Pipeline::DetectionResult> Pipeline::postprocess(
    const std::vector<DetectionResult> &rawDetections,
    float scale, int padX, int padY,
    int origWidth, int origHeight)
{
    const auto &cfg = config_.postprocess();
    std::vector<DetectionResult> results;
    results.reserve(rawDetections.size());

    for (const auto &det : rawDetections) {
        // Step 1: Confidence阈值过滤
        if (det.score < config_.model().confThreshold) {
            continue;
        }

        // Step 2: 坐标逆变换 (letterbox空间 → 原始图像空间)
        DetectionResult r;
        r.x1 = (det.x1 - padX) / scale;
        r.y1 = (det.y1 - padY) / scale;
        r.x2 = (det.x2 - padX) / scale;
        r.y2 = (det.y2 - padY) / scale;

        // Clamp到图像边界
        r.x1 = std::max(0.0f, std::min(r.x1, static_cast<float>(origWidth)));
        r.y1 = std::max(0.0f, std::min(r.y1, static_cast<float>(origHeight)));
        r.x2 = std::max(0.0f, std::min(r.x2, static_cast<float>(origWidth)));
        r.y2 = std::max(0.0f, std::min(r.y2, static_cast<float>(origHeight)));

        // Step 3: 最小框尺寸过滤
        float boxW = r.x2 - r.x1;
        float boxH = r.y2 - r.y1;
        if (boxW < cfg.minBoxSize || boxH < cfg.minBoxSize) {
            continue;
        }

        // Step 4: 类别过滤
        if (!cfg.classFilter.empty()) {
            bool found = false;
            for (int cls : cfg.classFilter) {
                if (cls == det.classId) { found = true; break; }
            }
            if (!found) continue;
        }

        r.score = det.score;
        r.classId = det.classId;
        r.trackId = det.trackId;
        r.label = det.label;
        results.push_back(r);

        // Step 5: 最大检测数限制
        if (static_cast<int>(results.size()) >= cfg.maxDetections) {
            break;
        }
    }

    return results;
}
