#pragma once

#include <chrono>
#include <cstdint>
#include <string>
#include "core/inference_worker.h"

struct ChannelStats {
    float fps = 0;
    int detectionCount = 0;
    float latencyMs = 0;
    uint64_t frameCount = 0;
    uint64_t timingCount = 0;
    double decodeQueueMsSum = 0;
    double preprocessWaitMsSum = 0;
    double preprocessMsSum = 0;
    double inferQueueMsSum = 0;
    double sessionIdleMsSum = 0;
    double runActiveSum = 0;
    double inferMsSum = 0;
    double ortSetupMsSum = 0;
    double ortRunMsSum = 0;
    double outputCopyMsSum = 0;
    double postprocessMsSum = 0;
    double totalMsSum = 0;
    std::chrono::time_point<std::chrono::steady_clock> lastStatTime;
};

void resetChannelStats(ChannelStats &stats,
                       std::chrono::steady_clock::time_point now);
void addInferResult(ChannelStats &stats,
                    const InferenceWorker::InferResult &result);
std::string formatPerfLine(int channelId, const ChannelStats &stats);
void resetInterval(ChannelStats &stats,
                   std::chrono::steady_clock::time_point now);
