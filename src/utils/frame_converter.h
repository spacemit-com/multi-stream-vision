#pragma once

#include <QImage>
#include <memory>
#include <atomic>
#include <mutex>
#include <vector>
#include <opencv2/core.hpp>

constexpr int kBgrSlots = 3;  // 单路场景默认槽位数（回退值）

struct BgrSlot {
    unsigned long buffId = 0;
    int  fd  = -1;
    void *vir = nullptr;
    std::atomic<bool> inUse{false};

    BgrSlot() = default;
    // std::atomic 不可拷贝/移动，需手动定义以便放入 std::vector。
    // 仅在 init/destroy（无并发）时构造，普通 load 即可。
    BgrSlot(BgrSlot &&o) noexcept
        : buffId(o.buffId), fd(o.fd), vir(o.vir),
          inUse(o.inUse.load(std::memory_order_relaxed)) {}
    BgrSlot &operator=(BgrSlot &&o) noexcept {
        buffId = o.buffId; fd = o.fd; vir = o.vir;
        inUse.store(o.inUse.load(std::memory_order_relaxed),
                    std::memory_order_relaxed);
        return *this;
    }
};

// 共享 V2D BGR 缓冲池：所有通道共用一个池，避免每路一个 VB pool 触发 VB 池数量上限。
// 槽位数可变，按通道数放大以避免 exhausted。
struct BgrPool {
    unsigned long poolId = 0;
    std::vector<BgrSlot> bufs;
    int width = 0, height = 0;

    // slotCount: 池内槽位数量（首次初始化时确定）
    bool init(int w, int h, int slotCount);
    int  acquire();
    void destroy();
    ~BgrPool() { destroy(); }

private:
    std::mutex initMtx_;  // 保护并发首次 init（多路解码线程）
};

class FrameConverter {
public:
    static cv::Mat dmabufToBGR(int dmaFd, int width, int height);

    static cv::Mat dmabufToBGR_V2D(int dmaFd, int width, int height,
                                   int stride, BgrPool &pool, int slotCount,
                                   std::shared_ptr<void> &outGuard);

    static QImage matToQImage(const cv::Mat &mat);
    static void drawOSD(cv::Mat &frame, const std::string &text, int x, int y);
};
