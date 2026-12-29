#include "scene.hpp"
#include <cstdio>
#include <cstdlib>
#include <iterator>

// What the ray scene costs on the GPU, with GRAVEL_PROFILE or GRAVEL_RAYS=check. Every stage waits for what is in front
// of it, so its time is its own.
namespace gravel::rays {
namespace {
constexpr uint32_t parts = 8, window = 300, queries = 2 * uint32_t(Stage::Count);
constexpr const char* names[]{"meshes", "instances", "rays", "settle", "blur", "full size", "sun rays", "sun mask"};
static_assert(std::size(names) == size_t(Stage::Count));
struct Clock {
    VkQueryPool pool{};
    float period{};
    uint32_t part{}, frames{}, used[parts]{}; // Stages of a part that have begun.
    uint64_t uses[parts]{};
    double sum[size_t(Stage::Count)]{}, last[size_t(Stage::Count)]{};
    bool failed{}, active{};
} timer;

bool wanted() {
    static const bool value = std::getenv("GRAVEL_PROFILE") || checking();
    return value && !timer.failed;
}
bool open() {
    if (timer.pool) return true;
    VkPhysicalDeviceProperties properties;
    vkGetPhysicalDeviceProperties(device().physical, &properties);
    timer.period = properties.limits.timestampPeriod;
    const VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_TIMESTAMP, parts * queries};
    timer.failed = vkCreateQueryPool(device().device, &info, nullptr, &timer.pool) != VK_SUCCESS;
    return !timer.failed;
}
void report() {
    char line[256];
    int at = 0;
    double all = 0;
    for (size_t i = 0; i < std::size(names); ++i) {
        timer.last[i] = timer.sum[i] / timer.frames;
        timer.sum[i] = 0;
        all += timer.last[i];
        if (timer.last[i] > 0 && at >= 0 && size_t(at) < sizeof(line))
            at += std::snprintf(line + at, sizeof(line) - size_t(at), ", %s %.2f", names[i], timer.last[i]);
    }
    std::fprintf(stderr, "[Gravel] Ray cost per frame: %.2f ms%s\n", all, at > 0 ? line : "");
    timer.frames = 0;
}
} // namespace

void frameTiming() {
    if (!wanted() || !open()) return;
    for (uint32_t i = 0; i < parts; ++i) {
        if (!timer.uses[i] || !sotr::completed(timer.uses[i])) continue;
        timer.uses[i] = 0;
        for (uint32_t stage = 0; stage < uint32_t(Stage::Count); ++stage) {
            uint64_t ticks[2];
            if (timer.used[i] >> stage & 1 &&
                vkGetQueryPoolResults(device().device, timer.pool, i * queries + 2 * stage, 2, sizeof(ticks), ticks, 8,
                                      VK_QUERY_RESULT_64_BIT) == VK_SUCCESS)
                timer.sum[stage] += double(ticks[1] - ticks[0]) * timer.period * 1e-6;
        }
        if (++timer.frames == window) report();
    }
    timer.part = (timer.part + 1) % parts;
    timer.active = !timer.uses[timer.part]; // Otherwise the GPU is far behind.
    if (!timer.active) return;
    timer.used[timer.part] = 0;
    timer.uses[timer.part] = sotr::frameValue();
}
void begin(VkCommandBuffer cmd, Stage stage) {
    if (!timer.active) return;
    const auto first = timer.part * queries + 2 * uint32_t(stage);
    vkCmdResetQueryPool(cmd, timer.pool, first, 2);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, timer.pool, first);
}
void end(VkCommandBuffer cmd, Stage stage) {
    if (!timer.active) return;
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, timer.pool, timer.part * queries + 2 * uint32_t(stage) + 1);
    timer.used[timer.part] |= 1u << uint32_t(stage);
}
double milliseconds(Stage stage) { return timer.last[size_t(stage)]; }
void closeTiming() {
    vkDestroyQueryPool(device().device, timer.pool, nullptr);
    timer = {};
}
} // namespace gravel::rays
