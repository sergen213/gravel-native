#include "core.hpp"
#include "AntiLag.hpp"
#include "latency/hold.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <unistd.h>
#include <utility>

namespace gravel::latency {
namespace {
using Markers = ou::render::AntiLagMarkers;
using Clock = std::chrono::steady_clock;

struct Driver {
    VkDevice device{};
    PFN_vkAntiLagUpdateAMD update{};

    void operator()(Markers::Call call, uint64_t frame) const {
        const bool off = call == Markers::Call::Off;
        const VkAntiLagPresentationInfoAMD info{VK_STRUCTURE_TYPE_ANTI_LAG_PRESENTATION_INFO_AMD, nullptr,
            call == Markers::Call::Input ? VK_ANTI_LAG_STAGE_INPUT_AMD : VK_ANTI_LAG_STAGE_PRESENT_AMD, frame};
        const VkAntiLagDataAMD data{VK_STRUCTURE_TYPE_ANTI_LAG_DATA_AMD, nullptr,
            off ? VK_ANTI_LAG_MODE_OFF_AMD : VK_ANTI_LAG_MODE_ON_AMD, 0, off ? nullptr : &info};
        update(device, &data);
    }
};

std::mutex lock;
std::condition_variable idle;
Driver driver; // Empty while Anti-Lag is off. Only enable() changes it.
Markers markers; // As the last sample left them.
// UE can have a frame on its game, its render and its RHI thread. Each waits here with its own number for its present.
std::array<Markers, 3> ready;
unsigned queued{}, unpaired{};
bool sampling{}; // The game thread is in the driver, without the lock.

// GRAVEL_LATENCY_LOG=1: one line a second. Under the lock.
const bool logging = [] {
    const char* value = std::getenv("GRAVEL_LATENCY_LOG");
    return value && *value == '1';
}();
struct Counts {
    Clock::time_point start = Clock::now();
    unsigned inputs{}, presents{}, paired{}, full{}, retired{}, inputThreads{};
    unsigned since{}, perPresent[3]{}; // Inputs since the last present, and how often that was 0, 1 or more.
    long held{}, waited{}; // Microseconds.
};
Counts counts;
pid_t inputThread{};

long microseconds(Clock::duration time) {
    return std::chrono::duration_cast<std::chrono::microseconds>(time).count();
}

void report() {
    const auto elapsed = microseconds(Clock::now() - counts.start) / 1000;
    if (elapsed < 1000) return;
    std::fprintf(stderr, "[Gravel] Latency ms=%ld on=%d presents=%u tid=%d inputs=%u tid=%d changes=%u "
                 "inputs/present 0:%u 1:%u 2+:%u paired=%u queued=%u full=%u retired=%u held_us=%ld wait_us=%ld\n",
                 elapsed, driver.update != nullptr, counts.presents, gettid(), counts.inputs, inputThread,
                 counts.inputThreads, counts.perPresent[0], counts.perPresent[1], counts.perPresent[2], counts.paired,
                 queued, counts.full, counts.retired, counts.held, counts.waited);
    counts = {};
}

class Hold {
    std::atomic<std::chrono::nanoseconds> shortest{}, queue{};
    Clock::time_point last{}; // Only the game thread uses these.
    DisplayLimit display;
    bool limits{};

public:
    void limit(std::chrono::nanoseconds frame) { shortest.store(frame, std::memory_order_relaxed); }
    void blocked(std::chrono::nanoseconds time) { queue.store(time, std::memory_order_relaxed); }
    Clock::duration wait() {
        const auto now = Clock::now();
        const auto frame = shortest.load(std::memory_order_relaxed);
        const auto begin = limits && frame.count()
            ? std::max(now, last + heldFrame(frame, queue.load(std::memory_order_relaxed))) : now;
        limits = display.judge(frame, begin - last);
        last = begin;
        if (begin > now) {
            std::this_thread::sleep_until(begin - std::chrono::microseconds(100));
            while (Clock::now() < begin) __builtin_ia32_pause(); // The scheduler wakes up late.
        }
        return begin - now;
    }
} hold;

// Under the lock, while nobody samples.
void turnOff(const Driver& retiring) {
    queued = unpaired = 0;
    markers.beginInput(false, retiring);
}
} // namespace

void enable(bool on) {
    std::unique_lock guard(lock);
    if (on == (driver.update != nullptr)) return;
    if (on) {
        driver = {device().device, vkAntiLagUpdateAMD};
        static bool said;
        if (driver.update) std::fprintf(stderr, "[Gravel] AMD Anti-Lag 2 on\n");
        else if (!std::exchange(said, true)) std::fprintf(stderr, "[Gravel] Anti-Lag 2 off: no VK_AMD_anti_lag\n");
        return;
    }
    const auto retiring = std::exchange(driver, {}); // Lets no new sample in.
    idle.wait(guard, [] { return !sampling; });
    turnOff(retiring);
    std::fprintf(stderr, "[Gravel] AMD Anti-Lag 2 off\n");
}

void blocked(std::chrono::nanoseconds time) { hold.blocked(time); }

void sampleInput() {
    const auto held = hold.wait();
    std::unique_lock guard(lock);
    if (logging) {
        counts.inputThreads += std::exchange(inputThread, gettid()) != gettid();
        ++counts.inputs;
        ++counts.since;
        counts.held += microseconds(held);
        counts.full += driver.update && queued == ready.size();
    }
    if (!driver.update || sampling || queued == ready.size()) return;

    // The driver's sleep must not hold up a present.
    const auto send = driver;
    auto next = markers;
    sampling = true;
    guard.unlock();
    const auto begin = Clock::now();
    next.beginInput(true, send);
    const auto waited = Clock::now() - begin;
    guard.lock();
    counts.waited += microseconds(waited);
    ready[queued++] = markers = next;
    unpaired = 0;
    sampling = false;
    guard.unlock();
    idle.notify_all();
}

void beforePresent() {
    std::unique_lock guard(lock);
    if (logging) {
        report();
        ++counts.presents;
        ++counts.perPresent[std::min(std::exchange(counts.since, 0u), 2u)];
        counts.paired += queued != 0;
    }
    if (queued) {
        auto sample = ready[0];
        std::move(ready.begin() + 1, ready.begin() + queued--, ready.begin());
        guard.unlock();
        sample.beforePresent(driver);
    } else if (!sampling && markers.on() && ++unpaired == 2) {
        // The driver's ring has eight slots and each present takes one, also a generated one. Only an input frees them,
        // and a loading screen has none. The next input starts again.
        ++counts.retired;
        turnOff(driver);
    }
}
} // namespace gravel::latency

void sotr::holdFrames(std::chrono::nanoseconds shortest, std::chrono::nanoseconds) {
    gravel::latency::hold.limit(shortest);
}
