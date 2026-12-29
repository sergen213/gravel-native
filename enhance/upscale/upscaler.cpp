#include "gpu.hpp"
#include "sotr/fsr4.hpp"
#include "sotr/sync.hpp"
#include "decode.comp.h"
#include "encode.comp.h"
#include <FidelityFX/host/ffx_fsr3upscaler.h>
#include <FidelityFX/host/backends/vk/ffx_vk.h>
#include <yami_ffx_vulkan.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <memory>
#include <new>
#include <utility>

namespace gravel::upscaler {
namespace {
using Clock = std::chrono::steady_clock;

struct Failure {
    const char* operation;
    int code;
};
void check(int result, const char* operation) {
    if (result != 0) throw Failure{operation, result};
}
void create(VkExtent2D size, VkFormat format, VkImageUsageFlags transfer, sotr::Picture& out) {
    if (!createImage(size, format, transfer, out)) throw Failure{"create an image", VK_ERROR_OUT_OF_DEVICE_MEMORY};
}

FfxResource resource(VkImage image, VkFormat format, VkExtent2D size, VkImageUsageFlags usage, FfxResourceStates state) {
    VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = format;
    info.extent = {size.width, size.height, 1};
    info.mipLevels = info.arrayLayers = 1;
    info.usage = usage;
    return ffxGetResourceVK(image, ffxGetImageResourceDescriptionVK(image, info), nullptr, state);
}
FfxResource ours(const sotr::Picture& p) {
    return resource(p.image.image, p.image.format, p.image.size, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                    FFX_RESOURCE_STATE_UNORDERED_ACCESS);
}
FfxResource input(const sotr::Image& i) { // Without a storage usage the SDK does not make a view for it on every dispatch.
    return resource(i.image, i.format, i.size, VK_IMAGE_USAGE_SAMPLED_BIT,
                    i.layout == VK_IMAGE_LAYOUT_GENERAL ? FFX_RESOURCE_STATE_GENERIC_READ : FFX_RESOURCE_STATE_COMPUTE_READ);
}
sotr::Image borrowed(const Picture& p) { return {p.image, p.view, p.size, p.format, p.layout}; }

// One upscaler for one pair of sizes.
struct Context {
    const Scaler scaler;
    const VkExtent2D render, display;
    sotr::Picture color, dilatedDepth, dilatedMotion, previousDepth, output, finished; // Linear except the last one.
    std::unique_ptr<std::byte[]> scratch;
    std::unique_ptr<FfxFsr3UpscalerContext> fsr3;
    sotr::Fsr4 fsr4;
    Clock::time_point lastTime{};
    uint64_t lastSerial{};
    bool history{};

    Context(Scaler s, VkExtent2D from, VkExtent2D to) : scaler(s), render(from), display(to) {}
    Context(const Context&) = delete;
    ~Context() {
        if (fsr3) ffxFsr3UpscalerContextDestroy(fsr3.get());
        for (auto* p : {&color, &dilatedDepth, &dilatedMotion, &previousDepth, &output, &finished}) sotr::destroyPicture(device().device, *p);
    }

    void open() {
        create(display, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_TRANSFER_SRC_BIT, output);
        if (scaler != Scaler::Fsr3) {
            check(fsr4.create(device(), render, display, scaler == Scaler::Fsr4Lite), "create FSR 4.1.2");
            return;
        }
        if (!yami_ffx_load_vulkan(vkGetInstanceProcAddr, device().instance))
            throw Failure{"load Vulkan functions for FSR 3.1.4", VK_ERROR_INITIALIZATION_FAILED};
        // FSR clears these with vkCmdClearColorImage.
        create(render, VK_FORMAT_R32_SFLOAT, VK_IMAGE_USAGE_TRANSFER_DST_BIT, dilatedDepth);
        create(render, VK_FORMAT_R16G16_SFLOAT, VK_IMAGE_USAGE_TRANSFER_DST_BIT, dilatedMotion);
        create(render, VK_FORMAT_R32_UINT, VK_IMAGE_USAGE_TRANSFER_DST_BIT, previousDepth);
        VkDeviceContext vk{device().device, device().physical, yami_ffx_device_proc};
        const size_t bytes = ffxGetScratchMemorySizeVK(device().physical, FFX_FSR3UPSCALER_CONTEXT_COUNT);
        scratch = std::make_unique<std::byte[]>(bytes);
        FfxFsr3UpscalerContextDescription desc{};
        check(ffxGetInterfaceVK(&desc.backendInterface, ffxGetDeviceVK(&vk), scratch.get(), bytes, FFX_FSR3UPSCALER_CONTEXT_COUNT),
              "open the FidelityFX backend");
        yami_ffx_clamp_capabilities(desc.backendInterface);
        desc.maxRenderSize = {render.width, render.height};
        desc.maxUpscaleSize = {display.width, display.height};
        desc.flags = FFX_FSR3UPSCALER_ENABLE_HIGH_DYNAMIC_RANGE;
        auto context = std::make_unique_for_overwrite<FfxFsr3UpscalerContext>();
        check(ffxFsr3UpscalerContextCreate(context.get(), &desc), "create FSR 3.1.4");
        fsr3 = std::move(context);
    }

    // Leaves the picture in `output`.
    void dispatch(VkCommandBuffer cb, const Prepared& in, const sotr::Image& from) {
        const auto now = Clock::now();
        const bool reset = in.reset || !history || in.serial != lastSerial + 1;
        const float milliseconds = reset ? 1000.f / 60.f :
            std::clamp(std::chrono::duration<float, std::milli>(now - lastTime).count(), 0.1f, 1000.f);
        const auto depth = borrowed(in.depth), motion = borrowed(in.motion);
        if (fsr4) {
            sotr::TemporalFrame frame{};
            frame.camera = {in.jitterX, in.jitterY, in.nearPlane, in.farPlane, in.verticalFov};
            check(fsr4.dispatch(cb, frame, from, depth, motion, output.image, milliseconds, reset), "run FSR 4.1.2");
        } else {
            FfxFsr3UpscalerDispatchDescription up{};
            up.commandList = ffxGetCommandListVK(cb);
            up.color = input(from);
            up.depth = input(depth);
            up.motionVectors = input(motion);
            up.dilatedDepth = ours(dilatedDepth);
            up.dilatedMotionVectors = ours(dilatedMotion);
            up.reconstructedPrevNearestDepth = ours(previousDepth);
            up.output = ours(output);
            up.jitterOffset = {in.jitterX, in.jitterY};
            up.motionVectorScale = {float(render.width), float(render.height)};
            up.renderSize = {render.width, render.height};
            up.upscaleSize = {display.width, display.height};
            up.frameTimeDelta = milliseconds;
            up.preExposure = 1.f;
            up.reset = reset;
            up.cameraNear = in.nearPlane;
            up.cameraFar = in.farPlane;
            up.cameraFovAngleVertical = in.verticalFov;
            up.viewSpaceToMetersFactor = 1.f;
            check(ffxFsr3UpscalerContextDispatch(fsr3.get(), &up), "run FSR 3.1.4");
            if (!history)
                std::fprintf(stderr, "[Gravel] FSR 3.1.4: %ux%u -> %ux%u\n", render.width, render.height, display.width, display.height);
        }
        history = true;
        lastTime = now;
        lastSerial = in.serial;
    }
};

struct State {
    Pass decode, encode;
    std::unique_ptr<Context> active;
    std::vector<std::pair<uint64_t, std::unique_ptr<Context>>> old; // With the frame that may still use it.
    bool fsr4Failed{}, failed{};

    void replace(std::unique_ptr<Context> next) {
        if (active) old.emplace_back(sotr::frameValue(), std::move(active));
        active = std::move(next);
    }
};
// Never destroyed: a game that ends without vkDestroyDevice would run Vulkan calls from static destructors.
State& own = *new State;

void run(VkCommandBuffer cb, const Prepared& in, const Picture& color, const VkRect2D& rect, const Picture& target, VkExtent2D display,
         bool encoded, Scaler scaler) {
    constexpr auto sampled = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, storage = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    const struct { VkRect2D rect; uint32_t encoded; } source{rect, encoded};
    const auto render = rect.extent;
    if (!own.active || own.active->scaler != scaler || !same(own.active->render, render) || !same(own.active->display, display)) {
        own.replace(std::make_unique<Context>(scaler, render, display));
        own.active->open();
    }
    auto& c = *own.active;
    const bool direct = !encoded && !rect.offset.x && !rect.offset.y && same(color.size, render);
    if (!direct) {
        if (!own.decode && !own.decode.open(decode, {sampled, storage}, sizeof source))
            throw Failure{"create the colour shader", VK_ERROR_INITIALIZATION_FAILED};
        if (!c.color.image.image) create(render, VK_FORMAT_R16G16B16A16_SFLOAT, 0, c.color);
    }
    if (encoded) {
        if (!own.encode && !own.encode.open(encode, {sampled, storage}, 0))
            throw Failure{"create the display shader", VK_ERROR_INITIALIZATION_FAILED};
        if (!c.finished.image.image) create(display, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_TRANSFER_SRC_BIT, c.finished);
    }

    // UE's colour, and our images, which the last frame may still copy.
    const auto ready = sotr::memoryBarrier(sotr::anyWrite, sotr::effectUse);
    VkImageMemoryBarrier2 first[6];
    uint32_t count = 0;
    for (auto* p : {&c.color, &c.dilatedDepth, &c.dilatedMotion, &c.previousDepth, &c.output, &c.finished}) {
        auto& image = p->image;
        if (!image.image || image.layout == VK_IMAGE_LAYOUT_GENERAL) continue;
        image.layout = VK_IMAGE_LAYOUT_GENERAL;
        first[count++] = sotr::imageBarrier(image.image, VK_IMAGE_LAYOUT_UNDEFINED, image.layout, sotr::untouched, sotr::effectUse);
    }
    sotr::barrier(cb, {&ready, 1}, {first, count});
    if (!direct) {
        own.decode.run(cb, {{color.view, color.layout}, {c.color.image.view, VK_IMAGE_LAYOUT_GENERAL}}, &source, render);
        sotr::barrier(cb, sotr::computeWrite, sotr::computeRead);
    }
    c.dispatch(cb, in, direct ? borrowed(color) : c.color.image);

    if (encoded) {
        sotr::barrier(cb, sotr::effectWrite, sotr::computeRead);
        own.encode.run(cb, {{c.output.image.view, VK_IMAGE_LAYOUT_GENERAL}, {c.finished.image.view, VK_IMAGE_LAYOUT_GENERAL}}, nullptr, display);
    }

    // UE's images have no storage usage, and its back buffer has blue first, which a blit turns round.
    const auto written = sotr::memoryBarrier(sotr::effectWrite, sotr::transferRead);
    auto turn = sotr::imageBarrier(target.image, target.layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, sotr::anyWrite, sotr::transferWrite);
    sotr::barrier(cb, {&written, 1}, {&turn, 1});
    constexpr VkImageSubresourceLayers layer{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    const VkOffset2D at = encoded ? VkOffset2D{} : rect.offset;
    const int32_t width = int32_t(display.width), height = int32_t(display.height);
    const VkImageBlit region{layer, {{}, {width, height, 1}}, layer, {{at.x, at.y, 0}, {at.x + width, at.y + height, 1}}};
    vkCmdBlitImage(cb, (encoded ? c.finished : c.output).image.image, VK_IMAGE_LAYOUT_GENERAL, target.image,
                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region, VK_FILTER_NEAREST);
    constexpr sotr::Use anyUse{VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT};
    turn = sotr::imageBarrier(target.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, target.layout, sotr::transferWrite, anyUse);
    sotr::barrier(cb, {}, {&turn, 1});
}
} // namespace

bool record(VkCommandBuffer cb, Scaler scaler, const Prepared& in, const Picture& color, const VkRect2D& rect,
            const Picture& target, bool encoded) {
    std::erase_if(own.old, [](const auto& c) { return sotr::completed(c.first); });
    if (scaler == Scaler::Off) own.replace(nullptr);
    const auto render = rect.extent, display = encoded ? target.size : render;
    const bool fits = encoded ? target.format == VK_FORMAT_B8G8R8A8_UNORM || target.format == VK_FORMAT_R8G8B8A8_UNORM
                              : target.format == VK_FORMAT_R16G16B16A16_SFLOAT;
    // UE can also render more than it shows, and two scenes of different sizes into one frame after a resize.
    if (own.failed || scaler == Scaler::Off || !fits || !same(in.depth.size, render) || render.width > display.width ||
        render.height > display.height) return false;
    while (true) {
        // FSR 4's first pass gives random results at odd output sizes.
        if (own.fsr4Failed || display.width % 2 || display.height % 2) scaler = Scaler::Fsr3;
        Failure failure;
        try {
            run(cb, in, color, rect, target, display, encoded, scaler);
            return true;
        } catch (const Failure& f) {
            failure = f;
        } catch (const std::bad_alloc&) {
            failure = {"allocate memory", VK_ERROR_OUT_OF_HOST_MEMORY};
        }
        std::fprintf(stderr, "[Gravel] Could not %s (%d), %s\n", failure.operation, failure.code,
                     scaler == Scaler::Fsr3 ? "upscaling is off" : "using FSR 3.1.4");
        own.replace(nullptr); // Its commands may already be recorded.
        if (scaler == Scaler::Fsr3) {
            own.failed = true;
            return false;
        }
        own.fsr4Failed = true;
    }
}

void close() {
    own.active.reset();
    own.old.clear();
    own.decode.close();
    own.encode.close();
    own = {};
    closeInputs();
}
} // namespace gravel::upscaler
