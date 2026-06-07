#include "frame_converter.h"
#include "logger.h"
#include <opencv2/imgproc.hpp>
#include <sys/mman.h>
#include <unistd.h>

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

    // Convert NV12 → BGR
    cv::Mat bgr;
    cv::cvtColor(nv12, bgr, cv::COLOR_YUV2BGR_NV12);

    // Unmap (bgr has its own copy of data after cvtColor)
    munmap(ptr, nv12Size);

    return bgr;
}

QImage FrameConverter::matToQImage(const cv::Mat &mat)
{
    if (mat.empty()) {
        return {};
    }

    switch (mat.type()) {
    case CV_8UC3: {
        // BGR → RGB for QImage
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
