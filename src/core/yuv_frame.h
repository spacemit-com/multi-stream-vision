#pragma once

#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <QMetaType>

/**
 * @brief 独立持有的 NV12 帧（显示通路用）
 *
 * VDEC 解码帧在回调返回后会被立即 VDEC_ReleaseFrame，因此显示通路
 * 不能异步持有 virAddr/dmaFd/bufferId。本结构在帧回调内把 NV12 数据
 * 深拷贝出来（连续紧凑布局：Y plane 后紧跟 UV plane），之后可安全地
 * 跨线程传递给 OpenGL 渲染控件。
 *
 * 内存布局 (紧凑, stride == width):
 *   [0 .. w*h)        Y  plane  (w x h,   1 byte/pixel)
 *   [w*h .. w*h*3/2)  UV plane  (w x h/2, 交错 U/V)
 *
 * 通过 std::shared_ptr 持有数据，拷贝 YuvFrame 仅增加引用计数，
 * 适合在 Qt 信号槽（队列连接）中按值传递。
 */
struct YuvFrame {
    std::shared_ptr<uint8_t[]> data;  ///< 紧凑 NV12 数据 (w*h*3/2 字节)
    int width = 0;                    ///< 帧宽
    int height = 0;                   ///< 帧高
    uint64_t frameId = 0;             ///< 帧序号
    uint64_t pts = 0;                 ///< 显示时间戳 (us)

    bool isValid() const {
        return data != nullptr && width > 0 && height > 0;
    }

    size_t ySize() const { return static_cast<size_t>(width) * height; }
    size_t uvSize() const { return static_cast<size_t>(width) * height / 2; }
    size_t totalSize() const { return ySize() + uvSize(); }

    const uint8_t *yPlane() const { return data.get(); }
    const uint8_t *uvPlane() const { return data.get() + ySize(); }

    /**
     * @brief 从带 stride 的源 NV12 缓冲拷贝出紧凑 NV12 帧
     * @param srcY      源 Y plane 起始地址
     * @param srcStride 源行跨距（字节）。若 == width 则整块拷贝
     * @param w/h       帧宽高
     *
     * NV12 假设 UV plane 紧跟在 Y plane 之后，且与 Y 使用相同 stride
     * （MPP VDEC NV12 输出的常见布局）。UV plane 行数为 h/2。
     */
    static YuvFrame copyFromNV12(const uint8_t *srcY, int srcStride,
                                 int w, int h,
                                 uint64_t frameId = 0, uint64_t pts = 0) {
        YuvFrame f;
        if (srcY == nullptr || w <= 0 || h <= 0) {
            return f;
        }
        f.width = w;
        f.height = h;
        f.frameId = frameId;
        f.pts = pts;
        f.data = std::shared_ptr<uint8_t[]>(new uint8_t[f.totalSize()]);

        uint8_t *dst = f.data.get();
        if (srcStride == w) {
            // 紧凑布局：Y + UV 一次性拷贝
            std::memcpy(dst, srcY, f.totalSize());
        } else {
            // 带 padding：逐行拷贝 Y plane
            for (int row = 0; row < h; ++row) {
                std::memcpy(dst + static_cast<size_t>(row) * w,
                            srcY + static_cast<size_t>(row) * srcStride, w);
            }
            // UV plane 紧跟 Y plane 之后，行数 h/2，stride 同 srcStride
            const uint8_t *srcUV = srcY + static_cast<size_t>(srcStride) * h;
            uint8_t *dstUV = dst + f.ySize();
            for (int row = 0; row < h / 2; ++row) {
                std::memcpy(dstUV + static_cast<size_t>(row) * w,
                            srcUV + static_cast<size_t>(row) * srcStride, w);
            }
        }
        return f;
    }

    /**
     * @brief 零拷贝（stride==width）或拷贝后立即释放（stride!=width）
     * @param stride    源行跨距（字节）。== width 时零拷贝，否则退回 copyFromNV12
     * @param onRelease 负责调用 VDEC_ReleaseFrame，释放时机由 YuvFrame 生命周期决定
     */
    static YuvFrame wrapVirAddr(const uint8_t *virAddr, int stride, int w, int h,
                                uint64_t frameId, uint64_t pts,
                                std::function<void()> onRelease) {
        if (!virAddr || w <= 0 || h <= 0) { if (onRelease) onRelease(); return {}; }
        if (stride == w) {
            // 零拷贝：shared_ptr 不释放内存，仅在析构时触发 onRelease
            YuvFrame f;
            f.width = w;  f.height = h;
            f.frameId = frameId;  f.pts = pts;
            f.data = std::shared_ptr<uint8_t[]>(
                const_cast<uint8_t *>(virAddr),
                [rel = std::move(onRelease)](uint8_t *) mutable { if (rel) rel(); });
            return f;
        } else {
            // stride != width：拷贝出紧凑布局，立即释放 VDEC buffer
            YuvFrame f = copyFromNV12(virAddr, stride, w, h, frameId, pts);
            if (onRelease) onRelease();
            return f;
        }
    }
};

Q_DECLARE_METATYPE(YuvFrame)
