#pragma once

#include <condition_variable>
#include <memory>
#include <mutex>
#include <opencv2/core.hpp>

class Config;

class Nv12OpenClPreprocessor {
public:
    struct Result {
        cv::Mat tensor;
        std::shared_ptr<void> tensorGuard;
        float scale = 1.0f;
        int padX = 0;
        int padY = 0;
        float preprocessMs = 0.0f;
    };

    Nv12OpenClPreprocessor();
    ~Nv12OpenClPreprocessor();

    Nv12OpenClPreprocessor(const Nv12OpenClPreprocessor &) = delete;
    Nv12OpenClPreprocessor &operator=(const Nv12OpenClPreprocessor &) = delete;

    bool init(const Config &config, int slotCount);

    Result preprocess(int dmaFd, int width, int height, int stride,
                      const Config &config);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::mutex mutex_;
    std::condition_variable slotCv_;
};
