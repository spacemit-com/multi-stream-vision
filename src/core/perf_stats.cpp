#include "perf_stats.h"

#include <string>

void resetChannelStats(ChannelStats &stats,
                       std::chrono::steady_clock::time_point now)
{
    stats = ChannelStats{};
    stats.lastStatTime = now;
}

void addInferResult(ChannelStats &stats,
                    const InferenceWorker::InferResult &result)
{
    stats.frameCount++;
    stats.detectionCount = static_cast<int>(result.detections.size());
    stats.latencyMs = result.totalMs;
    stats.timingCount++;
    stats.decodeQueueMsSum += result.decodeQueueMs;
    stats.preprocessWaitMsSum += result.preprocessWaitMs;
    stats.preprocessMsSum += result.preprocessMs;
    stats.inferQueueMsSum += result.inferQueueMs;
    stats.sessionIdleMsSum += result.sessionIdleMs;
    stats.runActiveSum += result.runActive;
    stats.inferMsSum += result.inferMs;
    stats.ortSetupMsSum += result.ortSetupMs;
    stats.ortRunMsSum += result.ortRunMs;
    stats.outputCopyMsSum += result.outputCopyMs;
    stats.postprocessMsSum += result.postprocessMs;
    stats.totalMsSum += result.totalMs;
}

std::string formatPerfLine(int channelId, const ChannelStats &stats)
{
    const double n = stats.timingCount > 0
        ? static_cast<double>(stats.timingCount)
        : 1.0;
    return "PERF ch=" + std::to_string(channelId) +
           " fps=" + std::to_string(stats.fps) +
           " decode_q=" + std::to_string(stats.decodeQueueMsSum / n) +
           " pre_wait=" + std::to_string(stats.preprocessWaitMsSum / n) +
           " pre=" + std::to_string(stats.preprocessMsSum / n) +
           " infer_q=" + std::to_string(stats.inferQueueMsSum / n) +
           " sess_idle=" + std::to_string(stats.sessionIdleMsSum / n) +
           " run_active=" + std::to_string(stats.runActiveSum / n) +
           " infer=" + std::to_string(stats.inferMsSum / n) +
           " out_copy=" + std::to_string(stats.outputCopyMsSum / n) +
           " post=" + std::to_string(stats.postprocessMsSum / n) +
           " total=" + std::to_string(stats.totalMsSum / n) +
           " det=" + std::to_string(stats.detectionCount) +
           " ort_setup=" + std::to_string(stats.ortSetupMsSum / n) +
           " ort_run=" + std::to_string(stats.ortRunMsSum / n);
}

void resetInterval(ChannelStats &stats,
                   std::chrono::steady_clock::time_point now)
{
    stats.frameCount = 0;
    stats.timingCount = 0;
    stats.decodeQueueMsSum = 0;
    stats.preprocessWaitMsSum = 0;
    stats.preprocessMsSum = 0;
    stats.inferQueueMsSum = 0;
    stats.sessionIdleMsSum = 0;
    stats.runActiveSum = 0;
    stats.inferMsSum = 0;
    stats.ortSetupMsSum = 0;
    stats.ortRunMsSum = 0;
    stats.outputCopyMsSum = 0;
    stats.postprocessMsSum = 0;
    stats.totalMsSum = 0;
    stats.lastStatTime = now;
}
