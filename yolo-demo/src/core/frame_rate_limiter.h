#pragma once

#include <chrono>

class FrameRateLimiter {
public:
    using Clock = std::chrono::steady_clock;

    explicit FrameRateLimiter(int maxFps = 0)
    {
        setMaxFps(maxFps);
    }

    void setMaxFps(int maxFps)
    {
        if (maxFps <= 0) {
            interval_ = Clock::duration::zero();
        } else {
            interval_ = std::chrono::duration_cast<Clock::duration>(
                std::chrono::duration<double>(1.0 / static_cast<double>(maxFps)));
        }
        reset();
    }

    void reset()
    {
        nextFrameAt_ = Clock::time_point{};
    }

    bool shouldRun(Clock::time_point now)
    {
        if (interval_ == Clock::duration::zero()) {
            return true;
        }
        if (nextFrameAt_ != Clock::time_point{} && now < nextFrameAt_) {
            return false;
        }

        // Reschedule from "now" so a stalled UI does not produce a catch-up burst.
        nextFrameAt_ = now + interval_;
        return true;
    }

private:
    Clock::duration interval_{};
    Clock::time_point nextFrameAt_{};
};
