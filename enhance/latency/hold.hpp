#pragma once
// Frame generation shows only so many images a second. When that holds the game back and not the GPU, Anti-Lag sees no
// reason to wait, and finished frames lie waiting for their flip. So the game thread itself waits before it reads the
// input. It loses no images, so it belongs to frame generation and not to the player's choice.
// From SOTR Native's latency.cpp and pairing.hpp. sotr::holdFrames() of sotr/render.hpp sets the pace.
#include <algorithm>
#include <chrono>

namespace gravel::latency {
// RHI thread, once per frame: how long earlier images on their way to the display have blocked that thread.
void blocked(std::chrono::nanoseconds);

inline constexpr std::chrono::nanoseconds inputReserve = std::chrono::microseconds(2500);
// The time from one input to the next. `shortest` is what the presenter allows per frame, `queue` is what blocked() got:
// that much later the last frame could have been simulated. The reserve keeps a slow frame from missing its flip.
inline std::chrono::nanoseconds heldFrame(std::chrono::nanoseconds shortest, std::chrono::nanoseconds queue) {
    return shortest + std::clamp((queue - inputReserve) / 16, -shortest / 100, shortest / 24);
}

// Whether the display holds the game back and not the GPU, by the last thirty or so frames.
class DisplayLimit {
public:
    // `shortest` as above, zero without a limit. `frame` is what the last one took.
    bool judge(std::chrono::nanoseconds shortest, std::chrono::nanoseconds frame) {
        // It takes a moment to see that the display is the limit, but only a few frames to see that it is not.
        if (shortest != limit) limit = average = shortest, limits = true;
        average += (std::min(frame, 2 * limit) - average) / 32;
        // Near the ceiling a second limiter can drain the reserve in one sleep: hold through that margin.
        const auto margin = std::clamp(inputReserve, limit / 10, limit / 4);
        return limits = limit.count() && average <= limit + (limits ? margin : margin / 2);
    }

private:
    std::chrono::nanoseconds limit{}, average{};
    bool limits{};
};
} // namespace gravel::latency
