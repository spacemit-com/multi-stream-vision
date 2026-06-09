#include "file_source.h"
#include "utils/logger.h"
#include <chrono>
#include <cstring>
#include <thread>

// MPP headers
extern "C" {
#include "demux/demux_api.h"
#include "demux/demux_type.h"
#include "vdec/vdec_api.h"
#include "vdec/vdec_type.h"
#include "sys/sys_type.h"
#include "sys/sys_api.h"
#include "sys/vb_api.h"
#include "stream/mpp_stream_manager.h"  // StreamFrameInfo

// Low-level demux context API (for file seek/loop support)
typedef struct _DemuxCtx DemuxCtx;
DemuxCtx *Demux_Create(const char *pszUrl);
void Demux_Destroy(DemuxCtx *pCtx);
int Demux_Open(DemuxCtx *pCtx, int bPreferTcp, unsigned int u32TimeoutMs);
void Demux_Close(DemuxCtx *pCtx);
int Demux_GetStreamInfoCtx(DemuxCtx *pCtx, DemuxStreamInfo *pstInfo);
int Demux_ReadPacket(DemuxCtx *pCtx, DemuxPacket *pstPkt);
int Demux_Seek(DemuxCtx *pCtx, long long s64PtsUs);
long long Demux_GetDuration(DemuxCtx *pCtx);
}

// VDEC channel offset to avoid collision with StreamManager
// VDEC_MAX_CHN = 64, StreamManager uses 0~N, we use 32+ for file sources
static constexpr int FILE_VDEC_CHN_OFFSET = 32;

// DEMUX error code for EOF
#ifndef ERR_DEMUX_NO_STREAM
#define ERR_DEMUX_NO_STREAM (-1003)
#endif

FileSource::FileSource(int channelId, const std::string &filePath,
                       int decodeFps, bool loop,
                       int scaleWidth, int scaleHeight)
    : channelId_(channelId)
    , filePath_(filePath)
    , decodeFps_(decodeFps)
    , loop_(loop)
    , scaleWidth_(scaleWidth)
    , scaleHeight_(scaleHeight)
{
}

FileSource::~FileSource()
{
    stop();
}

bool FileSource::start()
{
    if (running_) {
        LOG_WARN("FileSource[" + std::to_string(channelId_) + "] already running");
        return true;
    }

    if (!initMpp()) {
        LOG_ERROR("FileSource[" + std::to_string(channelId_) +
                  "] Failed to init MPP pipeline");
        return false;
    }

    running_ = true;
    decodeThread_ = std::make_unique<std::thread>(&FileSource::decodeLoop, this);

    LOG_INFO("FileSource[" + std::to_string(channelId_) + "] started: " + filePath_);
    return true;
}

void FileSource::stop()
{
    if (!running_) return;

    running_ = false;

    if (decodeThread_ && decodeThread_->joinable()) {
        decodeThread_->join();
    }
    decodeThread_.reset();

    deinitMpp();

    LOG_INFO("FileSource[" + std::to_string(channelId_) + "] stopped");
}

// =============================================================================
// MPP Initialization: Low-level Demux context (for seek/loop) + VDEC channel
// =============================================================================

bool FileSource::initMpp()
{
    // Allocate VDEC channel ID (offset to avoid StreamManager collision)
    vdecChnId_ = channelId_ + FILE_VDEC_CHN_OFFSET;

    // --- Create low-level demux context (supports seek for loop) ---
    demuxCtx_ = static_cast<void *>(Demux_Create(filePath_.c_str()));
    if (!demuxCtx_) {
        LOG_ERROR("FileSource[" + std::to_string(channelId_) +
                  "] Demux_Create failed: " + filePath_);
        return false;
    }

    int ret = Demux_Open(static_cast<DemuxCtx *>(demuxCtx_), 0, 5000);
    if (ret != 0) {
        LOG_ERROR("FileSource[" + std::to_string(channelId_) +
                  "] Demux_Open failed: " + std::to_string(ret));
        Demux_Destroy(static_cast<DemuxCtx *>(demuxCtx_));
        demuxCtx_ = nullptr;
        return false;
    }

    // --- Get stream info ---
    DemuxStreamInfo streamInfo;
    memset(&streamInfo, 0, sizeof(streamInfo));
    ret = Demux_GetStreamInfoCtx(static_cast<DemuxCtx *>(demuxCtx_), &streamInfo);
    if (ret == 0) {
        videoWidth_ = streamInfo.u32Width;
        videoHeight_ = streamInfo.u32Height;
        videoFps_ = streamInfo.u32Fps;
        LOG_INFO("FileSource[" + std::to_string(channelId_) +
                 "] Stream: " + std::to_string(videoWidth_) + "x" +
                 std::to_string(videoHeight_) + " @ " +
                 std::to_string(videoFps_) + "fps");
    } else {
        LOG_WARN("FileSource[" + std::to_string(channelId_) +
                 "] GetStreamInfo failed, using defaults");
    }

    // --- Init MPP subsystems (idempotent) ---
    SYS_Init();
    VB_Init();
    VDEC_Init();

    // --- Create VDEC channel ---
    VdecChnAttr vdecAttr;
    memset(&vdecAttr, 0, sizeof(vdecAttr));

    switch (streamInfo.eCodecType) {
    case DEMUX_CODEC_H265:
        vdecAttr.eCodecType = MPP_STREAM_CODEC_H265;
        break;
    case DEMUX_CODEC_MJPEG:
        vdecAttr.eCodecType = MPP_STREAM_CODEC_MJPEG;
        break;
    case DEMUX_CODEC_H264:
    default:
        vdecAttr.eCodecType = MPP_STREAM_CODEC_H264;
        break;
    }
    vdecAttr.eOutputPixelFormat = MPP_PIXEL_FORMAT_NV12;
    vdecAttr.u32Align = 16;
    vdecAttr.u32Width = videoWidth_;
    vdecAttr.u32Height = videoHeight_;
    vdecAttr.bIsInterlaced = 0;
    vdecAttr.bIsFrameReordering = 1;
    vdecAttr.u32RotateDegree = 0;
    vdecAttr.bDispErrorFrame = 0;

    // 启用解码器硬件缩放 — 直接输出模型需要的分辨率
    if (scaleWidth_ > 0 && scaleHeight_ > 0) {
        vdecAttr.stScale.bScaleEnable = 1;
        vdecAttr.stScale.u32Width = scaleWidth_;
        vdecAttr.stScale.u32Height = scaleHeight_;
        vdecAttr.stScale.u32Align = 16;
        LOG_INFO("FileSource[" + std::to_string(channelId_) +
                 "] VDEC scale enabled: " + std::to_string(videoWidth_) + "x" +
                 std::to_string(videoHeight_) + " -> " +
                 std::to_string(scaleWidth_) + "x" + std::to_string(scaleHeight_));
    } else {
        vdecAttr.stScale.bScaleEnable = 0;
        vdecAttr.stScale.u32Width = 0;
        vdecAttr.stScale.u32Height = 0;
        vdecAttr.stScale.u32Align = 0;
    }

    ret = VDEC_CreateChn(vdecChnId_, &vdecAttr);
    if (ret != 0) {
        LOG_ERROR("FileSource[" + std::to_string(channelId_) +
                  "] VDEC_CreateChn failed: " + std::to_string(ret));
        Demux_Close(static_cast<DemuxCtx *>(demuxCtx_));
        Demux_Destroy(static_cast<DemuxCtx *>(demuxCtx_));
        demuxCtx_ = nullptr;
        return false;
    }

    ret = VDEC_EnableChn(vdecChnId_);
    if (ret != 0) {
        LOG_ERROR("FileSource[" + std::to_string(channelId_) +
                  "] VDEC_EnableChn failed: " + std::to_string(ret));
        VDEC_DestroyChn(vdecChnId_);
        Demux_Close(static_cast<DemuxCtx *>(demuxCtx_));
        Demux_Destroy(static_cast<DemuxCtx *>(demuxCtx_));
        demuxCtx_ = nullptr;
        return false;
    }

    LOG_INFO("FileSource[" + std::to_string(channelId_) + "] MPP pipeline initialized");
    return true;
}

void FileSource::deinitMpp()
{
    if (vdecChnId_ >= 0) {
        //VDEC_Flush(vdecChnId_);
        VDEC_DisableChn(vdecChnId_);
        VDEC_DestroyChn(vdecChnId_);
        vdecChnId_ = -1;
    }

    if (demuxCtx_) {
        Demux_Close(static_cast<DemuxCtx *>(demuxCtx_));
        Demux_Destroy(static_cast<DemuxCtx *>(demuxCtx_));
        demuxCtx_ = nullptr;
    }
}

// =============================================================================
// Decode Loop: DEMUX ReadPacket → VDEC SendStream → VDEC GetFrame → Callback
// =============================================================================

void FileSource::decodeLoop()
{
    LOG_INFO("FileSource[" + std::to_string(channelId_) + "] decode thread started");

    // Frame interval for rate control
    const int targetFps = (decodeFps_ > 0) ? decodeFps_ : ((videoFps_ > 0) ? videoFps_ : 30);
    const auto frameInterval = std::chrono::microseconds(1000000 / targetFps);
    uint64_t frameIndex = 0;

    while (running_) {
        auto loopStart = std::chrono::steady_clock::now();

        // --- 1. Read packet from demux context ---
        DemuxPacket pkt;
        memset(&pkt, 0, sizeof(pkt));

        int ret = Demux_ReadPacket(static_cast<DemuxCtx *>(demuxCtx_), &pkt);
        if (ret == ERR_DEMUX_NO_STREAM || ret != 0) {
            // EOF or error
            if (loop_ && ret == ERR_DEMUX_NO_STREAM) {
                LOG_INFO("FileSource[" + std::to_string(channelId_) +
                         "] EOF reached, looping...");
                // Seek to beginning for loop playback
                Demux_Seek(static_cast<DemuxCtx *>(demuxCtx_), 0);
                //VDEC_Flush(vdecChnId_);
                //VDEC_Reset(vdecChnId_);
                continue;
            } else {
                LOG_INFO("FileSource[" + std::to_string(channelId_) +
                         "] EOF/error (ret=" + std::to_string(ret) + "), stopping");
                break;
            }
        }

        // Skip non-video packets (e.g., audio AAC)
        if (pkt.eCodecType == DEMUX_CODEC_AAC ||
            pkt.eCodecType == DEMUX_CODEC_UNKNOWN) {
            continue;
        }

        // --- 2. Send compressed packet to VDEC ---
        StreamBufferInfo streamBuf;
        memset(&streamBuf, 0, sizeof(streamBuf));
        streamBuf.pu8Addr = pkt.pu8Data;
        streamBuf.u32Size = pkt.u32Size;
        streamBuf.bKeyFrame = pkt.bKeyFrame;
        streamBuf.bEndOfStream = 0;
        streamBuf.u64PTS = pkt.u64PTS;
        streamBuf.u32Width = pkt.u32Width;
        streamBuf.u32Height = pkt.u32Height;

        // Map codec type
        switch (pkt.eCodecType) {
        case DEMUX_CODEC_H265:
            streamBuf.eCodecType = MPP_STREAM_CODEC_H265;
            break;
        case DEMUX_CODEC_MJPEG:
            streamBuf.eCodecType = MPP_STREAM_CODEC_MJPEG;
            break;
        default:
            streamBuf.eCodecType = MPP_STREAM_CODEC_H264;
            break;
        }

        ret = VDEC_SendStream(vdecChnId_, &streamBuf, 100);  // 100ms timeout
        if (ret != 0) {
            // Queue full or error, skip this packet
            continue;
        }

        // --- 3. Try to get decoded frame ---
        VideoFrameInfo frameInfo;
        memset(&frameInfo, 0, sizeof(frameInfo));

        ret = VDEC_GetFrame(vdecChnId_, &frameInfo, 100);  // 100ms timeout
        if (ret != 0) {
            // No frame ready yet (decoder buffering), continue feeding
            continue;
        }

        // --- 4. Construct StreamFrameInfo and invoke callback ---
        if (frameCallback_) {
            StreamFrameInfo sfi;
            memset(&sfi, 0, sizeof(sfi));
            sfi.streamId = channelId_;
            sfi.frameIndex = frameIndex++;
            // Width/height from VDEC output frame info
            sfi.width = frameInfo.stVdecFrameInfo.stCommFrameInfo.u32Width;
            sfi.height = frameInfo.stVdecFrameInfo.stCommFrameInfo.u32Height;
            if (sfi.width == 0) sfi.width = videoWidth_;
            if (sfi.height == 0) sfi.height = videoHeight_;
            sfi.pts = frameInfo.stVFrame.u64PTS;
            sfi.dmaFd = static_cast<uint32_t>(frameInfo.stVFrame.u32Fd[0]);
            sfi.virAddr = reinterpret_cast<void *>(frameInfo.stVFrame.ulPlaneVirAddr[0]);
            sfi.stride = frameInfo.stVFrame.u32PlaneStride[0];
            sfi.bufferId = frameInfo.ulBufferId;
            sfi.useOutputFrame = 0;

            int chnId = vdecChnId_;
            uint64_t bufId = frameInfo.ulBufferId;
            frameCallback_(&sfi, [chnId, bufId]() {
                VDEC_ReleaseFrame(chnId, bufId);
            });
        }

        // Release is now deferred to YuvFrame destructor via the lambda above

        // --- 6. Frame rate control ---
        auto loopEnd = std::chrono::steady_clock::now();
        auto elapsed = loopEnd - loopStart;
        if (elapsed < frameInterval) {
            std::this_thread::sleep_for(frameInterval - elapsed);
        }
    }

    LOG_INFO("FileSource[" + std::to_string(channelId_) + "] decode thread exiting");
}
