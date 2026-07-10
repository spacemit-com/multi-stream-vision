#include "preprocess_scheduler.h"

int selectNextPreprocessChannel(
    const std::vector<int> &assignedChannels,
    size_t &nextChannelIdx,
    const std::function<bool(int)> &hasInput,
    const std::function<bool(int)> &readyFull)
{
    if (assignedChannels.empty()) return -1;

    const size_t start = nextChannelIdx % assignedChannels.size();
    for (size_t i = 0; i < assignedChannels.size(); ++i) {
        const size_t idx = (start + i) % assignedChannels.size();
        const int ch = assignedChannels[idx];
        if (hasInput(ch) && !readyFull(ch)) {
            nextChannelIdx = (idx + 1) % assignedChannels.size();
            return ch;
        }
    }
    return -1;
}
