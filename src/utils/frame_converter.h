#pragma once

#include <QImage>
#include <opencv2/core.hpp>

/**
 * @brief 帧格式转换工具
 *
 * 提供 dmabuf fd → cv::Mat 和 cv::Mat → QImage 转换
 */
class FrameConverter {
public:
    /**
     * @brief 将MPP dmabuf fd映射为cv::Mat (NV12 → BGR)
     *
     * 流程:
     *   1. mmap dmabuf fd 获取NV12原始数据指针
     *   2. 构造cv::Mat (height*1.5, width, CV_8UC1) 代表NV12
     *   3. cvtColor(NV12 → BGR)
     *   4. 返回BGR Mat (不释放mmap，由调用者配合BufferPool管理)
     */
    static cv::Mat dmabufToBGR(int dmaFd, int width, int height);

    /**
     * @brief cv::Mat (BGR) → QImage (RGB888)
     *
     * 深拷贝数据，确保QImage生命周期独立于Mat
     */
    static QImage matToQImage(const cv::Mat &mat);

    /**
     * @brief 在cv::Mat上绘制检测结果OSD
     */
    static void drawOSD(cv::Mat &frame, const std::string &text, int x, int y);
};
