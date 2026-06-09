// MPP/V2D headers first to avoid MIN/MAX redefinition with Qt/OpenCV
#undef MIN
#undef MAX
extern "C" {
#include "sys/vb_api.h"
#include "sys/sys_type.h"
#include "v2d/v2d_api.h"
}
#undef MIN
#undef MAX

#include "frame_converter.h"
#include "logger.h"
#include <opencv2/imgproc.hpp>
#include <sys/mman.h>
#include <unistd.h>
#include <atomic>
#include <memory>

bool BgrPool::init(int w, int h, int slotCount) {
    if (slotCount < 1) slotCount = 1;
    std::lock_guard<std::mutex> lk(initMtx_);
    // 幂等：已按相同尺寸初始化则直接复用（多路解码线程并发首帧调用）
    if (poolId && w == width && h == height &&
        static_cast<int>(bufs.size()) == slotCount) return true;
    destroy();
    bufs.resize(slotCount);
    VbPoolCfg cfg{};
    cfg.u32BufSize = static_cast<U32>(w * h * 3);
    cfg.u32BufCnt  = static_cast<U32>(slotCount);
    cfg.eModId     = MPP_ID_V2D;
    cfg.eRemapMode = VBUF_REMAP_MODE_CACHED;
    poolId = VB_CreatePool(&cfg);
    if (!poolId) return false;
    for (int i = 0; i < slotCount; ++i) {
        bufs[i].buffId = VB_GetBuffer(poolId, 1000);
        if (!bufs[i].buffId) { destroy(); return false; }
        if (VB_GetDmaBufFd(bufs[i].buffId, &bufs[i].fd) != 0) { destroy(); return false; }
        if (VB_GetVirAddr(bufs[i].buffId, &bufs[i].vir) != 0)  { destroy(); return false; }
    }
    width = w; height = h;
    return true;
}

int BgrPool::acquire() {
    for (size_t i = 0; i < bufs.size(); ++i) {
        bool exp = false;
        if (bufs[i].inUse.compare_exchange_strong(exp, true))
            return static_cast<int>(i);
    }
    return -1;
}

void BgrPool::destroy() {
    for (auto &b : bufs) {
        if (b.buffId) { VB_ReleaseBuffer(b.buffId); b.buffId = 0; }
        b.fd = -1; b.vir = nullptr; b.inUse.store(false);
    }
    bufs.clear();
    if (poolId) { VB_DestroyPool(poolId); poolId = 0; }
    width = height = 0;
}

cv::Mat FrameConverter::dmabufToBGR(int dmaFd, int width, int height)
{
    if (dmaFd < 0 || width <= 0 || height <= 0) {
        LOG_ERROR("Invalid dmabuf params: fd=" + std::to_string(dmaFd) +
                  " w=" + std::to_string(width) + " h=" + std::to_string(height));
        return {};
    }

    // NV12: Y plane (width * height) + UV plane (width * height / 2)
    size_t nv12Size = width * height * 3 / 2;

    // Map the dmabuf fd to user space
    void *ptr = mmap(nullptr, nv12Size, PROT_READ, MAP_SHARED, dmaFd, 0);
    if (ptr == MAP_FAILED) {
        LOG_ERROR("mmap dmabuf failed, fd=" + std::to_string(dmaFd));
        return {};
    }

    // Construct NV12 Mat
    cv::Mat nv12(height * 3 / 2, width, CV_8UC1, ptr);

    cv::Mat bgr;
    cv::cvtColor(nv12, bgr, cv::COLOR_YUV2BGR_NV12);

    // Unmap (bgr has its own copy of data after cvtColor)
    munmap(ptr, nv12Size);

    return bgr;
}

cv::Mat FrameConverter::dmabufToBGR_V2D(int dmaFd, int width, int height,
                                        int stride, BgrPool &pool, int slotCount,
                                        std::shared_ptr<void> &outGuard)
{
    if (dmaFd < 0 || width <= 0 || height <= 0) return {};

    if (!pool.init(width, height, slotCount)) {
        LOG_ERROR("V2D BGR pool init failed");
        return {};
    }

    const int idx = pool.acquire();
    if (idx < 0) {
        // 槽位瞬时用尽：回退到 CPU 转换而非丢帧。CPU 路径自带数据拷贝、
        // 不占用 V2D slot，outGuard 留空即可（cv::Mat 拥有自身缓冲）。
        LOG_WARN("V2D BGR pool exhausted, fallback to CPU convert");
        outGuard.reset();
        return dmabufToBGR(dmaFd, width, height);
    }
    BgrSlot &slot = pool.bufs[idx];
    const int srcStride = (stride > 0) ? stride : width;

    VideoFrameInfo src{};
    src.stCommFrameInfo.u32Width     = static_cast<U32>(width);
    src.stCommFrameInfo.u32Height    = static_cast<U32>(height);
    src.stCommFrameInfo.ePixelFormat = MPP_PIXEL_FORMAT_NV12;
    src.stVFrame.u32PlaneNum         = 2;
    src.stVFrame.u32PlaneStride[0]   = static_cast<U32>(srcStride);
    src.stVFrame.u32PlaneSize[0]     = static_cast<U32>(srcStride * height);
    src.stVFrame.u32Fd[0]            = static_cast<UL>(dmaFd);
    src.stVFrame.u32PlaneStride[1]   = static_cast<U32>(srcStride);
    src.stVFrame.u32PlaneSize[1]     = static_cast<U32>(srcStride * height / 2);
    src.stVFrame.u32Fd[1]            = static_cast<UL>(dmaFd);

    VideoFrameInfo dst{};
    dst.stCommFrameInfo.u32Width     = static_cast<U32>(width);
    dst.stCommFrameInfo.u32Height    = static_cast<U32>(height);
    dst.stCommFrameInfo.ePixelFormat = MPP_PIXEL_FORMAT_BGR_888;
    dst.stVFrame.u32PlaneNum         = 1;
    dst.stVFrame.u32PlaneStride[0]   = static_cast<U32>(width * 3);
    dst.stVFrame.u32PlaneSize[0]     = static_cast<U32>(width * height * 3);
    dst.stVFrame.u32Fd[0]            = static_cast<UL>(slot.fd);
    dst.ulPoolId                     = pool.poolId;
    dst.ulBufferId                   = slot.buffId;

    V2DHandle handle = 0;
    if (V2D_BeginJob(&handle) != V2D_OK) {
        slot.inUse.store(false);
        LOG_ERROR("V2D_BeginJob failed");
        return {};
    }
    if (V2D_ConvertFrame(handle, &src, &dst) != V2D_OK) {
        V2D_CancelJob(handle);
        slot.inUse.store(false);
        LOG_ERROR("V2D_ConvertFrame failed");
        return {};
    }
    if (V2D_EndJob(handle) != V2D_OK) {
        slot.inUse.store(false);
        LOG_ERROR("V2D_EndJob failed");
        return {};
    }

    outGuard = std::shared_ptr<void>(slot.vir,
                   [&pool, idx](void*) { pool.bufs[idx].inUse.store(false); });
    return cv::Mat(height, width, CV_8UC3, slot.vir,
                   static_cast<size_t>(width * 3));
}

QImage FrameConverter::matToQImage(const cv::Mat &mat)
{
    if (mat.empty()) {
        return {};
    }

    switch (mat.type()) {
    case CV_8UC3: {
        cv::Mat rgb;
        cv::cvtColor(mat, rgb, cv::COLOR_BGR2RGB);
        QImage img(rgb.data, rgb.cols, rgb.rows, rgb.step,
                   QImage::Format_RGB888);
        return img.copy();  // Deep copy (rgb goes out of scope)
    }
    case CV_8UC1: {
        QImage img(mat.data, mat.cols, mat.rows, mat.step,
                   QImage::Format_Grayscale8);
        return img.copy();
    }
    default:
        LOG_ERROR("Unsupported Mat type: " + std::to_string(mat.type()));
        return {};
    }
}

void FrameConverter::drawOSD(cv::Mat &frame, const std::string &text, int x, int y)
{
    cv::putText(frame, text, cv::Point(x, y),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 1);
}
