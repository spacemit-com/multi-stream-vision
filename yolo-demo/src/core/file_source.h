#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <thread>

struct DecodedFrame {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t stride = 0;
    uint64_t pts = 0;
    int dmaFd = -1;
    void *virAddr = nullptr;
};

/**
 * @brief 本地视频文件解码源
 *
 * 封装 MPP DEMUX (DEMUX_INPUT_FILE) + VDEC 解码管线，
 * 将本地视频文件（MP4/TS/FLV）解码为 NV12 帧，
 * 通过回调输出工程内部的 DecodedFrame，避免依赖非公开 StreamManager 头文件。
 *
 * 支持循环播放：文件播放到 EOF 后自动 seek 到开头重新播放。
 * 支持帧率控制：按指定 FPS 节流输出。
 *
 * 数据流: 本地文件 → DEMUX → VDEC → DecodedFrame回调 → Pipeline::onFrame()
 */
class FileSource {
public:
    /// 帧回调：frame 指针 + 释放函数（调用者负责在帧数据使用完毕后触发）
    using FrameCallback = std::function<void(const DecodedFrame &frame, std::function<void()> release)>;

    /**
     * @brief 构造文件源
     * @param channelId   通道ID（对应Pipeline通道）
     * @param filePath    本地视频文件路径
     * @param decodeFps   解码帧率限制（0=不限制，按文件原始帧率）
     * @param loop        是否循环播放
     * @param scaleWidth  解码输出缩放宽度（0=不缩放，保持原始分辨率）
     * @param scaleHeight 解码输出缩放高度（0=不缩放，保持原始分辨率）
     */
    FileSource(int channelId, const std::string &filePath,
               int decodeFps = 30, bool loop = true,
               int scaleWidth = 0, int scaleHeight = 0);
    ~FileSource();

    /// 设置帧输出回调
    void setFrameCallback(FrameCallback cb) { frameCallback_ = std::move(cb); }

    /// 启动解码（创建DEMUX/VDEC通道，启动解码线程）
    bool start();

    /// 停止解码（停止线程，销毁通道）
    void stop();

    bool isRunning() const { return running_.load(); }
    int channelId() const { return channelId_; }
    const std::string &filePath() const { return filePath_; }

private:
    /// 解码线程主函数
    void decodeLoop();

    /// 初始化 DEMUX + VDEC 通道
    bool initMpp();

    /// 销毁 DEMUX + VDEC 通道
    void deinitMpp();

    int channelId_;
    std::string filePath_;
    int decodeFps_;
    bool loop_;
    int scaleWidth_ = 0;
    int scaleHeight_ = 0;
    std::atomic<bool> running_{false};

    FrameCallback frameCallback_;
    std::unique_ptr<std::thread> decodeThread_;

    // MPP handles
    void *demuxCtx_ = nullptr;   // DemuxCtx* (low-level context for seek/loop)
    int vdecChnId_ = -1;
    bool mppInitialized_ = false;
    bool vdecEnabled_ = false;

    // Stream info (filled after open)
    uint32_t videoWidth_ = 0;
    uint32_t videoHeight_ = 0;
    uint32_t videoFps_ = 0;
};
