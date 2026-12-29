#include "gpu.hpp"
#include "sotr/sync.hpp"
#include "inputs.comp.h"

#include <cmath>
#include <cstdio>

namespace gravel {
namespace {
struct {
    Pass pass;
    sotr::Picture depth, motion;
    uint64_t serial{};
    bool failed{};
} own;

bool fail(const char* what) {
    std::fprintf(stderr, "[Gravel] Upscaling and frame generation off: could not create %s for their inputs\n", what);
    own.failed = true;
    return false;
}
Picture shown(const sotr::Image& i) { return {i.image, i.view, i.format, i.size, i.layout}; }
} // namespace

bool prepare(VkCommandBuffer cb, const SceneInputs& in, Prepared& out) {
    ++own.serial; // A frame that fails below leaves a gap, which resets every history.
    if (own.failed) return false;
    constexpr auto uniform = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    constexpr auto sampled = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    constexpr auto storage = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    if (!own.pass && !own.pass.open(inputs, {uniform, sampled, sampled, storage, storage}, sizeof in.rect)) return fail("a shader");
    const auto size = in.rect.extent;
    const bool fresh = !same(own.depth.image.size, size);
    if (fresh) {
        sotr::retire(device(), own.depth);
        sotr::retire(device(), own.motion);
        if (!createImage(size, VK_FORMAT_R32_SFLOAT, VK_IMAGE_USAGE_TRANSFER_SRC_BIT, own.depth) ||
            !createImage(size, VK_FORMAT_R16G16_SFLOAT, VK_IMAGE_USAGE_TRANSFER_SRC_BIT, own.motion)) return fail("images");
    }

    // UE made its images readable for its own shaders, not for this one. The last frame may still read ours.
    const auto ready = sotr::memoryBarrier(sotr::anyWrite, sotr::computeRead | sotr::computeWrite);
    VkImageMemoryBarrier2 first[2];
    uint32_t count = 0;
    for (auto* image : {&own.depth.image, &own.motion.image}) {
        if (image->layout == VK_IMAGE_LAYOUT_GENERAL) continue;
        first[count++] = sotr::imageBarrier(image->image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, sotr::untouched, sotr::computeWrite);
        image->layout = VK_IMAGE_LAYOUT_GENERAL;
    }
    sotr::barrier(cb, {&ready, 1}, {first, count});
    own.pass.run(cb, {in.view, {in.depth.view, in.depth.layout}, {in.velocity.view, in.velocity.layout},
                      {own.depth.image.view, VK_IMAGE_LAYOUT_GENERAL}, {own.motion.image.view, VK_IMAGE_LAYOUT_GENERAL}},
                 &in.rect, size);
    sotr::barrier(cb, sotr::computeWrite, sotr::computeRead);

    const auto row = [&](uint32_t i) { return in.rows + 4 * i; }; // 24 to 27 are the projection.
    out.depth = shown(own.depth.image);
    out.motion = shown(own.motion.image);
    out.jitterX = row(26)[0] * float(size.width) / 2;
    out.jitterY = row(26)[1] * float(size.height) / -2;
    out.nearPlane = row(27)[2] / 100;
    out.farPlane = 100'000; // UE has none. FSR's formulas differ from an infinite one by a millionth here.
    out.verticalFov = 2 * std::atan(1 / row(25)[1]);
    out.serial = own.serial;
    out.reset = in.cut || fresh;
    return true;
}

void closeInputs() {
    own.pass.close();
    sotr::destroyPicture(device().device, own.depth);
    sotr::destroyPicture(device().device, own.motion);
    own = {};
}
} // namespace gravel
