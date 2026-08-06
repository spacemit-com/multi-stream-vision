#pragma once

#include <cstddef>
#include <functional>
#include <vector>

int selectNextPreprocessChannel(
    const std::vector<int> &assignedChannels,
    size_t &nextChannelIdx,
    const std::function<bool(int)> &hasInput,
    const std::function<bool(int)> &readyFull);
