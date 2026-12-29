#include "scene.hpp"
#include "rays_sun.comp.h"
#include "rays_shade.comp.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iterator>

namespace gravel::rays {
namespace {
struct Push { // As in rays_sun.glsl.
    VkOffset2D origin;
    VkExtent2D size;
    float toSun[4];
};
struct State {
    Kernel kernel;
    sotr::Block memory; // The half pixels, then the new mask.
    float last[3]{}; // The direction in the log.
    uint32_t said{};
    bool refused{};
} state;

bool refuse(const char* why) {
    if (!state.refused) std::fprintf(stderr, "[Gravel] Ray traced contact shadows: %s; keeping UE's shadows as they are\n", why);
    state.refused = true;
    return false;
}
} // namespace

bool shadows(VkCommandBuffer cmd, const Picture& depth, const Picture& mask, const float (&toSun)[3], const VkRect2D& rect) {
    const auto& world = scene();
    if (!working() || !world.structure || world.frame != sotr::frameValue()) return false;
    if (const char* why = refusal(rect, {{depth, VK_FORMAT_D32_SFLOAT_S8_UINT}, {mask, VK_FORMAT_B8G8R8A8_UNORM}})) return refuse(why);
    const float length = toSun[0] * toSun[0] + toSun[1] * toSun[1] + toSun[2] * toSun[2];
    if (!(std::abs(length - 1) < 0.01f)) return refuse("the light has no direction");
    constexpr auto image = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    constexpr auto buffer = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    if (state.kernel.passes.empty() &&
        !make(state.kernel, {image, image, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, buffer, buffer, buffer}, sizeof(Push),
              {{rays_sun, sizeof(rays_sun)}, {rays_shade, sizeof(rays_shade)}})) {
        stop("the driver refused the shaders of the contact shadows");
        return false;
    }
    const auto& gpu = device();
    const VkExtent2D halves{(rect.extent.width + 1) / 2, (rect.extent.height + 1) / 2};
    const VkDeviceSize halfBytes = VkDeviceSize(halves.width) * halves.height * 8, second = (halfBytes + 255) & ~VkDeviceSize(255),
                       pixelBytes = VkDeviceSize(rect.extent.width) * rect.extent.height * 4;
    const VkImageView views[]{ownView(depth), ownView(mask)};
    if (!views[0] || !views[1]) return refuse("the driver refused a view");
    if (state.memory.size < second + pixelBytes) {
        retire(gpu, state.memory);
        if (!createBlock(gpu, second + pixelBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, state.memory)) {
            stop("not enough video memory for the contact shadows");
            return false;
        }
    }
    // Every scene has a light of its own. Not again for less than 3 degrees, and not without end.
    if (toSun[0] * state.last[0] + toSun[1] * state.last[1] + toSun[2] * state.last[2] < 0.9986f && state.said < 50) {
        constexpr float degrees = 57.29578f;
        std::copy_n(toSun, 3, state.last);
        ++state.said;
        std::fprintf(stderr, "[Gravel] Ray traced contact shadows: %ux%u, sun at yaw %.0f, elevation %.0f\n", rect.extent.width,
                     rect.extent.height, std::atan2(toSun[1], toSun[0]) * degrees, std::asin(std::clamp(toSun[2], -1.f, 1.f)) * degrees);
    }
    const Push push{rect.offset, rect.extent, {toSun[0], toSun[1], toSun[2], 0}};
    constexpr auto shown = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    constexpr auto read = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    const Slot slots[]{{{{}, views[0], shown}, {}}, {{{}, views[1], read}, {}}, {}, {{}, cameraOf(world.build)},
                       {{}, {state.memory.buffer, 0, halfBytes}}, {{}, {state.memory.buffer, second, pixelBytes}}};
    const Turn turns[]{{depth, shown}, {mask, read}};
    turn(cmd, turns, sotr::anyWrite, sotr::computeRead | sotr::computeWrite | sotr::traceRead, false);
    bind(cmd, state.kernel, slots, &push, sizeof(push));
    run(cmd, state.kernel, 0, Stage::Sun, halves);
    sotr::barrier(cmd, sotr::computeWrite, sotr::computeRead | sotr::computeWrite);
    begin(cmd, Stage::Shade); // With the copy back: UE's mask cannot be written by a shader.
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, state.kernel.passes[1]);
    vkCmdDispatch(cmd, (rect.extent.width + 7) / 8, (rect.extent.height + 7) / 8, 1);
    const auto memory = sotr::memoryBarrier(sotr::computeWrite, sotr::transferRead);
    constexpr auto filled = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    auto change = sotr::imageBarrier(mask.image, read, filled, sotr::computeRead, sotr::transferWrite);
    sotr::barrier(cmd, {&memory, 1}, {&change, 1});
    const VkBufferImageCopy copy{second, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {rect.offset.x, rect.offset.y, 0},
                                 {rect.extent.width, rect.extent.height, 1}};
    vkCmdCopyBufferToImage(cmd, state.memory.buffer, mask.image, filled, 1, &copy);
    end(cmd, Stage::Shade);
    change = sotr::imageBarrier(mask.image, filled, mask.layout, sotr::transferWrite, anyUse);
    sotr::barrier(cmd, {}, {&change, 1});
    turn(cmd, {turns, 1}, sotr::computeRead, anyUse, true);
    return true;
}

void restSun() { retire(device(), state.memory); }
void closeSun() {
    destroy(state.kernel);
    if (state.memory.buffer) destroyBlock(device().device, state.memory);
    state = {};
}
} // namespace gravel::rays
