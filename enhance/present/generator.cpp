#include "generator.hpp"
#include "sotr/sync.hpp"
#include "upscale/gpu.hpp"
#include <FidelityFX/host/ffx_frameinterpolation.h>
#include <FidelityFX/host/ffx_opticalflow.h>
#include <FidelityFX/host/backends/vk/ffx_vk.h>
#include <yami_ffx_vulkan.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <memory>
#include <new>
#include <utility>

// The interpolation shaders that know more than the middle between two frames, see sotr/fsr3.patch.
extern "C" FfxErrorCode interpolationBlob(FfxEffect, FfxPass, FfxBindStage, uint32_t options, FfxShaderBlob*);
extern "C" FfxErrorCode ffxGetPermutationBlobByIndex(FfxEffect, FfxPass, FfxBindStage, uint32_t options, FfxShaderBlob*);

namespace gravel::generator {
namespace {
using Clock = std::chrono::steady_clock;
constexpr VkImageSubresourceLayers layer{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
constexpr auto transfer = FFX_BACKBUFFER_TRANSFER_FUNCTION_SRGB; // UE's finished picture.

struct Failure {
    const char* operation;
    int code;
};
void check(int result, const char* operation) {
    if (result != 0) throw Failure{operation, result};
}
void create(VkExtent2D size, VkFormat format, VkImageUsageFlags usage, sotr::Picture& out) {
    if (!createImage(size, format, usage, out)) throw Failure{"create an image", VK_ERROR_OUT_OF_DEVICE_MEMORY};
}

// Without a storage usage the SDK does not make a view for it on every dispatch.
FfxResource resource(VkImage image, VkFormat format, VkExtent2D size, VkImageUsageFlags usage, FfxResourceStates state) {
    VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = format;
    info.extent = {size.width, size.height, 1};
    info.mipLevels = info.arrayLayers = 1;
    info.usage = usage;
    return ffxGetResourceVK(image, ffxGetImageResourceDescriptionVK(image, info), nullptr, state);
}
FfxResource written(const sotr::Image& i) {
    return resource(i.image, i.format, i.size, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, FFX_RESOURCE_STATE_UNORDERED_ACCESS);
}
FfxResource read(const sotr::Image& i) {
    return resource(i.image, i.format, i.size, VK_IMAGE_USAGE_SAMPLED_BIT,
                    i.layout == VK_IMAGE_LAYOUT_GENERAL ? FFX_RESOURCE_STATE_UNORDERED_ACCESS : FFX_RESOURCE_STATE_COMPUTE_READ);
}
FfxResource read(const Picture& p) { return read(sotr::Image{p.image, p.view, p.size, p.format, p.layout}); }

// Everything for one pair of sizes.
struct Context {
    const VkExtent2D render, display;
    const VkFormat format;
    sotr::Picture clean, dilatedDepth, dilatedMotion, previousDepth, generated;
    std::unique_ptr<std::byte[]> scratch;
    FfxInterface backend{};
    std::unique_ptr<FfxOpticalflowContext> flow;
    std::unique_ptr<FfxFrameInterpolationContext> interpolation;
    uint32_t shared{};
    bool sharedCreated{};
    FfxResourceInternal flowVector{-1}, sceneChange{-1};
    Clock::time_point last{};
    uint64_t serial{}; // Of the frame that the history shows.

    Context(VkExtent2D from, VkExtent2D to, VkFormat f) : render(from), display(to), format(f) {}
    Context(const Context&) = delete;
    ~Context() {
        for (auto* r : {&flowVector, &sceneChange})
            if (r->internalIndex >= 0) backend.fpDestroyResource(&backend, *r, shared);
        if (sharedCreated) backend.fpDestroyBackendContext(&backend, shared);
        if (interpolation) ffxFrameInterpolationContextDestroy(interpolation.get());
        if (flow) ffxOpticalflowContextDestroy(flow.get());
        for (auto* p : {&clean, &dilatedDepth, &dilatedMotion, &previousDepth, &generated}) sotr::destroyPicture(device().device, *p);
    }

    void open() {
        create(display, format, VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, clean);
        create(display, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_TRANSFER_SRC_BIT, generated);
        // The SDK clears these with vkCmdClearColorImage.
        create(render, VK_FORMAT_R32_SFLOAT, VK_IMAGE_USAGE_TRANSFER_DST_BIT, dilatedDepth);
        create(render, VK_FORMAT_R16G16_SFLOAT, VK_IMAGE_USAGE_TRANSFER_DST_BIT, dilatedMotion);
        create(render, VK_FORMAT_R32_UINT, VK_IMAGE_USAGE_TRANSFER_DST_BIT, previousDepth);

        if (!yami_ffx_load_vulkan(vkGetInstanceProcAddr, device().instance))
            throw Failure{"load its Vulkan functions", VK_ERROR_INITIALIZATION_FAILED};
        VkDeviceContext vk{device().device, device().physical, yami_ffx_device_proc};
        constexpr size_t contexts = FFX_OPTICALFLOW_CONTEXT_COUNT + FFX_FRAMEINTERPOLATION_CONTEXT_COUNT + 1;
        const size_t bytes = ffxGetScratchMemorySizeVK(device().physical, contexts);
        scratch = std::make_unique<std::byte[]>(bytes);
        check(ffxGetInterfaceVK(&backend, ffxGetDeviceVK(&vk), scratch.get(), bytes, contexts), "open the FidelityFX backend");
        yami_ffx_clamp_capabilities(backend);
        backend.fpGetPermutationBlobByIndex = [](FfxEffect effect, FfxPass pass, FfxBindStage stage, uint32_t options, FfxShaderBlob* out) {
            return (effect == FFX_EFFECT_FRAMEINTERPOLATION ? interpolationBlob : ffxGetPermutationBlobByIndex)(effect, pass, stage, options, out);
        };

        FfxOpticalflowContextDescription of{};
        of.backendInterface = backend;
        of.resolution = {display.width, display.height};
        auto optical = std::make_unique_for_overwrite<FfxOpticalflowContext>();
        check(ffxOpticalflowContextCreate(optical.get(), &of), "create the optical flow");
        flow = std::move(optical);
        FfxFrameInterpolationContextDescription fi{};
        fi.backendInterface = backend;
        fi.maxRenderSize = {render.width, render.height};
        fi.displaySize = {display.width, display.height};
        fi.backBufferFormat = fi.previousInterpolationSourceFormat = ffxGetSurfaceFormatVK(format);
        auto context = std::make_unique_for_overwrite<FfxFrameInterpolationContext>();
        check(ffxFrameInterpolationContextCreate(context.get(), &fi), "create the frame interpolation");
        interpolation = std::move(context);
        check(backend.fpCreateBackendContext(&backend, FFX_EFFECT_SHAREDRESOURCES, nullptr, &shared), "share the optical flow");
        sharedCreated = true;
        FfxOpticalflowSharedResourceDescriptions outputs{};
        check(ffxOpticalflowGetSharedResourceDescriptions(flow.get(), &outputs), "describe the optical flow");
        check(backend.fpCreateResource(&backend, &outputs.opticalFlowVector, shared, &flowVector), "create the flow vectors");
        check(backend.fpCreateResource(&backend, &outputs.opticalFlowSCD, shared, &sceneChange), "create the scene change");
    }

    // Our own images start without a layout. UE's last writes and our last reads come before everything that follows.
    void begin(VkCommandBuffer cb) {
        const auto ready = sotr::memoryBarrier(sotr::anyWrite, sotr::effectUse);
        VkImageMemoryBarrier2 first[4];
        uint32_t count = 0;
        for (auto* p : {&dilatedDepth, &dilatedMotion, &previousDepth, &generated}) {
            auto& image = p->image;
            if (image.layout == VK_IMAGE_LAYOUT_GENERAL) continue;
            image.layout = VK_IMAGE_LAYOUT_GENERAL;
            first[count++] = sotr::imageBarrier(image.image, VK_IMAGE_LAYOUT_UNDEFINED, image.layout, sotr::untouched, sotr::effectUse);
        }
        sotr::barrier(cb, {&ready, 1}, {first, count});
    }

    void prepare(VkCommandBuffer cb, const Prepared& in, float milliseconds, bool reset) {
        FfxFrameInterpolationPrepareDescription prep{};
        prep.commandList = ffxGetCommandListVK(cb);
        prep.renderSize = {render.width, render.height};
        prep.jitterOffset = {in.jitterX, in.jitterY};
        prep.motionVectorScale = {float(render.width), float(render.height)};
        prep.frameTimeDelta = milliseconds;
        prep.cameraNear = in.nearPlane;
        prep.cameraFar = in.farPlane;
        prep.viewSpaceToMetersFactor = 1;
        prep.cameraFovAngleVertical = in.verticalFov;
        prep.depth = read(in.depth);
        prep.motionVectors = read(in.motion);
        prep.frameID = in.serial;
        prep.dilatedDepth = written(dilatedDepth.image);
        prep.dilatedMotionVectors = written(dilatedMotion.image);
        prep.reconstructedPrevDepth = written(previousDepth.image);
        check(ffxFrameInterpolationPrepare(interpolation.get(), &prep), "prepare the frame interpolation");

        FfxOpticalflowDispatchDescription of{};
        of.commandList = prep.commandList;
        of.color = read(clean.image);
        of.opticalFlowVector = backend.fpGetResource(&backend, flowVector);
        of.opticalFlowSCD = backend.fpGetResource(&backend, sceneChange);
        of.reset = reset;
        of.backbufferTransferFunction = transfer;
        check(ffxOpticalflowContextDispatch(flow.get(), &of), "run the optical flow");
    }

    void interpolate(VkCommandBuffer cb, const Prepared& in, VkImage finished, float milliseconds, bool reset, float at, bool lastImage) {
        FfxFrameInterpolationDispatchDescription fi{};
        fi.commandList = ffxGetCommandListVK(cb);
        fi.displaySize = {display.width, display.height};
        fi.renderSize = {render.width, render.height};
        fi.currentBackBuffer = resource(finished, format, display, VK_IMAGE_USAGE_SAMPLED_BIT, FFX_RESOURCE_STATE_COPY_SRC);
        fi.currentBackBuffer_HUDLess = read(clean.image);
        fi.output = written(generated.image);
        fi.interpolationRect = {0, 0, int(display.width), int(display.height)};
        // Ask again after the optical flow: its first use took the flag for the undefined layout.
        fi.opticalFlowVector = backend.fpGetResource(&backend, flowVector);
        fi.opticalFlowSceneChangeDetection = backend.fpGetResource(&backend, sceneChange);
        fi.opticalFlowBlockSize = 8;
        fi.opticalFlowScale = {1.f / float(display.width), 1.f / float(display.height)};
        fi.cameraNear = in.nearPlane;
        fi.cameraFar = in.farPlane;
        fi.cameraFovAngleVertical = in.verticalFov;
        fi.viewSpaceToMetersFactor = 1;
        fi.frameTimeDelta = milliseconds;
        fi.reset = reset;
        fi.backBufferTransferFunction = transfer;
        fi.frameID = in.serial;
        fi.interpolationTime = at;
        fi.lastImage = lastImage;
        fi.dilatedDepth = read(dilatedDepth.image);
        fi.dilatedMotionVectors = read(dilatedMotion.image);
        fi.reconstructedPrevDepth = read(previousDepth.image);
        check(ffxFrameInterpolationDispatch(interpolation.get(), &fi), "run the frame interpolation");
    }
};

struct State {
    std::unique_ptr<Context> active;
    std::vector<std::pair<uint64_t, std::unique_ptr<Context>>> old; // With the frame that may still use it.
    Prepared prepared{};
    uint32_t images{}; // Zero when nothing is kept.
    bool failed{};
};
// Never destroyed: a game that ends without vkDestroyDevice would run Vulkan calls from static destructors.
State& own = *new State;

template <class Work> bool attempt(Work work) {
    Failure failure;
    try {
        work();
        return true;
    } catch (const Failure& f) {
        failure = f;
    } catch (const std::bad_alloc&) {
        failure = {"allocate memory", VK_ERROR_OUT_OF_HOST_MEMORY};
    }
    std::fprintf(stderr, "[Gravel] Frame generation off: could not %s (%d)\n", failure.operation, failure.code);
    own.failed = true;
    own.images = 0;
    return false;
}

bool fresh() { return own.prepared.reset || !own.active->serial || own.prepared.serial != own.active->serial + 1; }
} // namespace

bool keep(VkCommandBuffer cb, const Prepared& in, const Picture& back, uint32_t images) {
    collect();
    own.images = 0;
    if (own.failed || !images) return false;
    auto& c = own.active;
    if (!c || !same(c->render, in.depth.size) || !same(c->display, back.size) || c->format != back.format) {
        release();
        c = std::make_unique<Context>(in.depth.size, back.size, back.format);
        if (!attempt([&] { c->open(); })) return false;
    }

    auto& clean = c->clean.image;
    clean.layout = VK_IMAGE_LAYOUT_GENERAL;
    constexpr sotr::Use anyUse{VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT};
    // The last present may still read the clean picture.
    VkImageMemoryBarrier2 turn[]{
        sotr::imageBarrier(back.image, back.layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, sotr::anyWrite, sotr::transferRead),
        sotr::imageBarrier(clean.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, sotr::anyWrite, sotr::transferWrite)};
    sotr::barrier(cb, {}, turn);
    const VkImageCopy whole{layer, {}, layer, {}, {back.size.width, back.size.height, 1}};
    vkCmdCopyImage(cb, back.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, clean.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &whole);
    turn[0] = sotr::imageBarrier(back.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, back.layout, {sotr::transferRead.stages, 0}, anyUse);
    turn[1] = sotr::imageBarrier(clean.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, clean.layout, sotr::transferWrite, sotr::effectUse);
    sotr::barrier(cb, {}, turn);
    own.prepared = in;
    own.images = std::min(images, most);
    return true;
}

void release() {
    if (own.active) own.old.emplace_back(sotr::frameValue(), std::move(own.active));
    own.images = 0;
}
void collect() {
    std::erase_if(own.old, [](const auto& c) { return sotr::completed(c.first); });
}

Turn take(VkExtent2D size, VkFormat format) {
    if (!own.images) return {};
    if (!same(own.active->display, size) || own.active->format != format) {
        own.images = 0;
        return {};
    }
    return {true, fresh() ? 0 : own.images};
}

bool record(VkCommandBuffer cb, VkImage finished, std::span<const Screen> screens) {
    own.images = 0;
    auto& c = *own.active;
    const auto& in = own.prepared;
    const bool reset = fresh();
    const auto now = Clock::now();
    const float milliseconds = reset ? 1000.f / 60 : std::clamp(std::chrono::duration<float, std::milli>(now - c.last).count(), 0.1f, 1000.f);
    c.last = now;
    c.serial = in.serial;
    return attempt([&] {
        c.begin(cb);
        c.prepare(cb, in, milliseconds, reset);
        if (screens.empty()) c.interpolate(cb, in, finished, milliseconds, reset, 0.5f, true); // For the history alone.
        for (uint32_t i = 0; i < screens.size(); ++i) {
            c.interpolate(cb, in, finished, milliseconds, reset, float(i + 1) / float(screens.size() + 1), i + 1 == screens.size());
            const auto made = sotr::memoryBarrier(sotr::effectWrite, sotr::transferRead);
            auto turn = sotr::imageBarrier(screens[i].image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                           sotr::anyWrite, sotr::transferWrite);
            sotr::barrier(cb, {&made, 1}, {&turn, 1});
            const auto from = c.display, to = screens[i].size;
            const VkImageBlit whole{layer, {{}, {int32_t(from.width), int32_t(from.height), 1}},
                                    layer, {{}, {int32_t(to.width), int32_t(to.height), 1}}};
            vkCmdBlitImage(cb, c.generated.image.image, VK_IMAGE_LAYOUT_GENERAL, screens[i].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           1, &whole, VK_FILTER_LINEAR);
            const auto used = sotr::memoryBarrier({sotr::transferRead.stages, 0}, sotr::effectUse);
            turn = sotr::imageBarrier(screens[i].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                                      sotr::transferWrite, sotr::untouched);
            sotr::barrier(cb, {&used, 1}, {&turn, 1});
        }
    });
}

void close() {
    own.active.reset();
    own.old.clear();
    own = {};
}
} // namespace gravel::generator
