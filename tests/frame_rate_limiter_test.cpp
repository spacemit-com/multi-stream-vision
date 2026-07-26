#include "core/frame_rate_limiter.h"

#include <chrono>
#include <iostream>

namespace {

bool expect(const char *name, bool actual, bool expected)
{
    if (actual == expected) return true;
    std::cerr << name << ": expected " << expected << ", got " << actual << "\n";
    return false;
}

bool limits_to_configured_rate()
{
    FrameRateLimiter limiter(25);
    const auto start = FrameRateLimiter::Clock::time_point{};

    bool ok = true;
    ok = expect("first frame", limiter.shouldRun(start), true) && ok;
    ok = expect("frame before 40ms",
                limiter.shouldRun(start + std::chrono::milliseconds(39)), false) && ok;
    ok = expect("frame at 40ms",
                limiter.shouldRun(start + std::chrono::milliseconds(40)), true) && ok;
    ok = expect("no catch-up burst",
                limiter.shouldRun(start + std::chrono::milliseconds(41)), false) && ok;
    return ok;
}

bool zero_means_unlimited()
{
    FrameRateLimiter limiter(0);
    const auto start = FrameRateLimiter::Clock::time_point{};
    return expect("unlimited first", limiter.shouldRun(start), true) &&
           expect("unlimited same timestamp", limiter.shouldRun(start), true);
}

} // namespace

int main()
{
    bool ok = true;
    ok = limits_to_configured_rate() && ok;
    ok = zero_means_unlimited() && ok;
    return ok ? 0 : 1;
}
