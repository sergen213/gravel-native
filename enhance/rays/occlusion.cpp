#include "scene.hpp"
#include "rays_trace.comp.h"
#include "rays_settle.comp.h"
#include "rays_spread.comp.h"
#include "rays_fill.comp.h"

#include <cstdio>
#include <iterator>

namespace gravel::rays {
namespace {
struct Push { // As in rays_occlusion.glsl.
    VkOffset2D origin;
    VkExtent2D size;
    uint32_t frame, known;
};
struct State {
    Kernel kernel;
    sotr::Block memory; // Two halves of guides and of settled values, and the rays.
    VkExtent2D size{};
    uint64_t build{}; // That the last picture came from. 0: none.
    uint32_t frame{};
    bool refused{};
} state;

bool refuse(const char* why) {
    if (!state.refused) std::fprintf(stderr, "[Gravel] Ray traced ambient occlusion: %s; keeping UE's\n", why);
    state.refused = true;
    return false;
}
} // namespace

bool occlusion(VkCommandBuffer cmd, const Picture& depth, const Picture& normals, const VkRect2D& rect, const Picture& target) {
    const auto& world = scene();
    // Without a base pass in this frame there is nothing to trace: a menu, or the GPU was far behind.
    if (!working() || !world.structure || world.frame != sotr::frameValue()) return false;
    if (const char* why = refusal(rect, {{depth, VK_FORMAT_D32_SFLOAT_S8_UINT}, {normals, VK_FORMAT_A2B10G10R10_UNORM_PACK32},
                                         {target, VK_FORMAT_R8_UNORM}})) return refuse(why);
    constexpr auto image = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    constexpr auto buffer = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    if (state.kernel.passes.empty() &&
        !make(state.kernel, {image, image, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                             buffer, buffer, buffer, buffer, buffer, buffer, buffer}, sizeof(Push),
              {{rays_trace, sizeof(rays_trace)}, {rays_settle, sizeof(rays_settle)}, {rays_spread, sizeof(rays_spread)},
               {rays_fill, sizeof(rays_fill)}})) {
        stop("the driver refused the shaders of the ambient occlusion");
        return false;
    }
    const auto& gpu = device();
    const VkExtent2D halves{(rect.extent.width + 1) / 2, (rect.extent.height + 1) / 2};
    const VkDeviceSize pixels = VkDeviceSize(halves.width) * halves.height;
    // Every part starts at a multiple of 256, which any storage buffer allows.
    const auto part = [](VkDeviceSize n) { return (n + 255) & ~VkDeviceSize(255); };
    const VkDeviceSize guideBytes = pixels * 8, valueBytes = pixels * 4, bytes = 2 * part(guideBytes) + 3 * part(valueBytes);
    const VkImageView views[]{ownView(depth), ownView(normals), ownView(target)};
    if (!views[0] || !views[1] || !views[2]) return refuse("the driver refused a view");
    const bool resized = state.size.width != rect.extent.width || state.size.height != rect.extent.height;
    if (state.memory.size < bytes) {
        retire(gpu, state.memory);
        if (!createBlock(gpu, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, state.memory)) {
            stop("not enough video memory for the ambient occlusion");
            return false;
        }
        std::fprintf(stderr, "[Gravel] Ray traced ambient occlusion: %ux%u rays\n", halves.width, halves.height);
    }
    // The camera of an older build is kept for a few more of them. After a longer gap everything starts anew.
    const bool known = state.build && !resized && world.build - state.build < cameraSlots;
    const uint32_t half = ++state.frame & 1;
    const auto guides = [&](uint32_t i) { return Slot{{}, {state.memory.buffer, i * part(guideBytes), guideBytes}}; };
    const auto values = [&](uint32_t i) {
        return Slot{{}, {state.memory.buffer, 2 * part(guideBytes) + i * part(valueBytes), valueBytes}};
    };
    const Push push{rect.offset, rect.extent, state.frame, known};
    // In the order of the bindings. Each buffer is exactly as long as what the shaders may read.
    constexpr auto shown = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    constexpr auto read = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    const Slot slots[]{{{{}, views[0], shown}, {}}, {{{}, views[1], read}, {}}, {}, {{{}, views[2], VK_IMAGE_LAYOUT_GENERAL}, {}},
                       {{}, cameraOf(world.build)}, {{}, cameraOf(known ? state.build : world.build)},
                       guides(half), guides(half ^ 1), values(2), values(half), values(half ^ 1)};
    state.size = rect.extent;
    state.build = world.build;

    const Turn turns[]{{target, VK_IMAGE_LAYOUT_GENERAL}, {depth, shown}, {normals, read}};
    turn(cmd, turns, sotr::anyWrite, sotr::computeRead | sotr::computeWrite | sotr::traceRead, false);
    bind(cmd, state.kernel, slots, &push, sizeof(push));
    constexpr Stage stages[]{Stage::Rays, Stage::Settle, Stage::Blur, Stage::Fill};
    for (uint32_t i = 0; i < std::size(stages); ++i) {
        if (i) sotr::barrier(cmd, sotr::computeWrite, sotr::computeRead | sotr::computeWrite);
        run(cmd, state.kernel, i, stages[i], i == 3 ? rect.extent : halves);
    }
    turn(cmd, turns, sotr::computeWrite, anyUse, true);
    return true;
}

void restOcclusion() {
    retire(device(), state.memory);
    state.build = 0;
}
void closeOcclusion() {
    destroy(state.kernel);
    if (state.memory.buffer) destroyBlock(device().device, state.memory);
    state = {};
}
} // namespace gravel::rays
