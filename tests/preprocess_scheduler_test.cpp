#include "core/preprocess_scheduler.h"

#include <cstddef>
#include <iostream>
#include <vector>

namespace {

bool expectEq(const char *name, size_t actual, size_t expected)
{
    if (actual == expected) return true;
    std::cerr << name << ": expected " << expected << ", got " << actual << "\n";
    return false;
}

bool expectEq(const char *name, int actual, int expected)
{
    if (actual == expected) return true;
    std::cerr << name << ": expected " << expected << ", got " << actual << "\n";
    return false;
}

bool skips_full_ready_channels()
{
    const std::vector<int> assigned = {0, 2, 4, 6};
    std::vector<bool> hasInput(7, false);
    std::vector<bool> readyFull(7, false);
    hasInput[2] = true;
    readyFull[2] = true;
    hasInput[4] = true;

    size_t cursor = 1;
    const int selected = selectNextPreprocessChannel(
        assigned, cursor,
        [&](int ch) { return hasInput[ch]; },
        [&](int ch) { return readyFull[ch]; });

    return expectEq("selected", selected, 4) &&
           expectEq("cursor", cursor, static_cast<size_t>(3));
}

bool returns_minus_one_when_all_ready_queues_full()
{
    const std::vector<int> assigned = {1, 3, 5};
    std::vector<bool> hasInput(6, false);
    std::vector<bool> readyFull(6, false);
    for (int ch : assigned) {
        hasInput[ch] = true;
        readyFull[ch] = true;
    }

    size_t cursor = 2;
    const int selected = selectNextPreprocessChannel(
        assigned, cursor,
        [&](int ch) { return hasInput[ch]; },
        [&](int ch) { return readyFull[ch]; });

    return expectEq("selected", selected, -1) &&
           expectEq("cursor", cursor, static_cast<size_t>(2));
}

} // namespace

int main()
{
    bool ok = true;
    ok = skips_full_ready_channels() && ok;
    ok = returns_minus_one_when_all_ready_queues_full() && ok;
    return ok ? 0 : 1;
}
