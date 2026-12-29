#pragma once
// UE hands over the start of its next frame while images of the last one still wait for their flip. A flip cannot
// interrupt a command buffer, so behind such work it comes late. The gate decides which submits wait instead.
#include "core.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>

namespace gravel {
class Gate {
public:
    using Clock = std::chrono::steady_clock;
    // Submits of a frame that are measured. UE makes 5 to 15.
    static constexpr uint32_t positions = 16;

    void measure(uint32_t position, Clock::duration time) {
        auto& cost = costs[position];
        cost = cost.count() ? (cost + time) / 2 : time;
    }
    Clock::duration cost(uint32_t position) const { return position < positions ? costs[position] : Clock::duration{}; }

    // The GPU is through with everything that came before the submits of the new frame, or will be at `when`.
    void idle(Clock::time_point when) { free = when + sent; }
    void frame() { sent = {}; }

    // Whether to submit now, with the next flip due at `flip`. What does not fit delays that flip, and what waits
    // leaves the GPU idle until then: take the shorter one of both. True also counts it as submitted.
    bool passes(uint32_t position, Clock::time_point now, Clock::time_point flip) {
        const auto start = std::max(free, now), end = start + cost(position);
        if (end - flip > std::max(flip - start, Clock::duration{})) return false;
        submitted(position, now);
        return true;
    }
    void submitted(uint32_t position, Clock::time_point now) {
        free = std::max(free, now) + cost(position);
        sent += cost(position);
    }

private:
    std::array<Clock::duration, positions> costs{};
    Clock::time_point free{};
    Clock::duration sent{};
};

// GPU time of each submit. Costs two timestamps per submit and never waits.
class SubmitTimer {
public:
    // A part belongs to one frame. acquire() has waited for the third frame before the last one, so the fourth is free.
    static constexpr uint32_t parts = 4;

    bool open() {
        const auto& d = device();
        VkPhysicalDeviceProperties properties;
        vkGetPhysicalDeviceProperties(d.physical, &properties);
        if (!properties.limits.timestampComputeAndGraphics) return false;
        tick = properties.limits.timestampPeriod;
        VkQueryPoolCreateInfo queryInfo{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        queryInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
        queryInfo.queryCount = marks;
        const VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, queueFamily()};
        if (vkCreateQueryPool(d.device, &queryInfo, nullptr, &queries) != VK_SUCCESS ||
            vkCreateCommandPool(d.device, &poolInfo, nullptr, &pool) != VK_SUCCESS) return false;
        const VkCommandBufferAllocateInfo buffers{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool,
                                                  VK_COMMAND_BUFFER_LEVEL_PRIMARY, marks};
        if (vkAllocateCommandBuffers(d.device, &buffers, commands.data()) != VK_SUCCESS) return false;
        const VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        for (uint32_t i = 0; i < marks; ++i) {
            if (vkBeginCommandBuffer(commands[i], &begin) != VK_SUCCESS) return false;
            if (i % 2 == 0) vkCmdResetQueryPool(commands[i], queries, i, 2);
            // Behind all earlier work, so that the difference is what this submit adds.
            vkCmdWriteTimestamp(commands[i], VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries, i);
            if (vkEndCommandBuffer(commands[i]) != VK_SUCCESS) return false;
        }
        return ready = true;
    }
    void close() { // The device is idle.
        vkDestroyQueryPool(device().device, queries, nullptr);
        vkDestroyCommandPool(device().device, pool, nullptr);
        *this = {};
    }

    // The next frame begins. Reads the frame whose place it takes.
    void next(Gate& gate) {
        if (!ready) return;
        part = (part + 1) % parts;
        for (uint32_t i = 0; i < Gate::positions; ++i) {
            if (!(used[part] >> i & 1)) continue;
            uint64_t t[2];
            if (vkGetQueryPoolResults(device().device, queries, mark(i), 2, sizeof t, t, sizeof *t, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS)
                gate.measure(i, std::chrono::nanoseconds(int64_t(double(t[1] - t[0]) * tick)));
        }
        used[part] = 0;
    }
    // Null: not measured. Otherwise the commands before and after the submit at this position of the frame.
    const VkCommandBuffer* around(uint32_t position) {
        if (!ready || position >= Gate::positions) return nullptr;
        used[part] |= 1u << position;
        return &commands[mark(position)];
    }

private:
    static constexpr uint32_t marks = parts * Gate::positions * 2;
    uint32_t mark(uint32_t position) const { return (part * Gate::positions + position) * 2; }

    VkQueryPool queries{};
    VkCommandPool pool{};
    std::array<VkCommandBuffer, marks> commands{};
    std::array<uint32_t, parts> used{};
    uint32_t part{};
    float tick{};
    bool ready{};
};
} // namespace gravel
