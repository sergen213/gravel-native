// The presenter and the frame generator with a stand-in for UE, on a surface without a window.
// Presented pictures are read back. present_check cost: only the GPU time and memory at 3840x2160.
#include "generator.hpp"
#include "gate.hpp"
#include "check.hpp"
#include "sotr/completion.hpp"
#include "sotr/memory.hpp"
#include "sotr/sync.hpp"
#include "upscale/gpu.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <thread>
#include <utility>
#include <vector>

#define CHECK(...) do { if (!(__VA_ARGS__)) { std::fprintf(stderr, "check.cpp:%d, frame %u: %s\n", __LINE__, frame, #__VA_ARGS__); std::_Exit(1); } } while (0)
#define TRY(...) CHECK((__VA_ARGS__) == VK_SUCCESS)

namespace {
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;
constexpr VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
constexpr VkDeviceSize most = 800 * 600 * 4;
uint32_t frame;
VkDevice device;
VkQueue queue;
VkCommandPool pool;
VkSurfaceKHR surface;
float tick;
VkExtent2D size{320, 180}, window = size;

VkCommandBuffer commands(VkCommandPool from = pool) {
    const VkCommandBufferAllocateInfo one{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, from, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VkCommandBuffer cb;
    TRY(vkAllocateCommandBuffers(device, &one, &cb));
    return cb;
}
void begin(VkCommandBuffer cb) {
    const VkCommandBufferBeginInfo info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    TRY(vkBeginCommandBuffer(cb, &info));
}
void move(VkCommandBuffer cb, VkImage image, VkImageLayout from, VkImageLayout to, sotr::Use before, sotr::Use after) {
    const auto b = sotr::imageBarrier(image, from, to, before, after);
    sotr::barrier(cb, {}, {&b, 1});
}
VkBufferImageCopy region(VkRect2D to, VkDeviceSize offset = 0, uint32_t row = 0) {
    return {offset, row, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {to.offset.x, to.offset.y, 0}, {to.extent.width, to.extent.height, 1}};
}

// ---- Between the presenter and the driver.
PFN_vkCreateSwapchainKHR realCreate;
PFN_vkGetSwapchainImagesKHR realImages;
PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR realSurface;
PFN_vkAcquireNextImageKHR realAcquire;
PFN_vkQueuePresentKHR realPresent;
PFN_vkQueueSubmit realSubmit;
VkExtent2D screenSize;
uint32_t screensAsked, gameAsks; // Images: of the real swapchain now, and as UE wants them.
std::vector<VkImage> screens;
uint32_t outdated; // The next acquires that find a changed window.
std::thread::id game;
std::atomic<uint32_t> late; // Submits of UE that the presenter's thread has sent.

// Looking makes the queue idle. Otherwise the frames overlap.
enum { Free, Painted, Shots, Times } look;
uint32_t flips, seen;
uint32_t wanted; // Generated images per rendered one.
sotr::Block back;
VkCommandBuffer readBack;
std::vector<std::vector<uint8_t>> shots;
// When the queue gets to the work behind each flip.
constexpr uint32_t mostTimes = 1024;
VkQueryPool times;
std::vector<VkCommandBuffer> stamps;

VKAPI_ATTR VkResult VKAPI_CALL surfaceOf(VkPhysicalDevice physical, VkSurfaceKHR s, VkSurfaceCapabilitiesKHR* out) {
    const auto result = realSurface(physical, s, out);
    out->currentExtent = window; // As under X11. A surface without a window has none.
    return result;
}
VKAPI_ATTR VkResult VKAPI_CALL createScreens(VkDevice d, const VkSwapchainCreateInfoKHR* info, const VkAllocationCallbacks* a, VkSwapchainKHR* out) {
    screenSize = info->imageExtent;
    screensAsked = info->minImageCount;
    return realCreate(d, info, a, out);
}
VKAPI_ATTR VkResult VKAPI_CALL imagesOf(VkDevice d, VkSwapchainKHR chain, uint32_t* count, VkImage* out) {
    const auto result = realImages(d, chain, count, out);
    if (out) screens.assign(out, out + *count);
    return result;
}
VKAPI_ATTR VkResult VKAPI_CALL acquireScreen(VkDevice d, VkSwapchainKHR chain, uint64_t timeout, VkSemaphore s, VkFence f, uint32_t* index) {
    if (outdated) return --outdated, VK_ERROR_OUT_OF_DATE_KHR;
    return realAcquire(d, chain, timeout, s, f, index);
}
VKAPI_ATTR VkResult VKAPI_CALL submitWork(VkQueue q, uint32_t count, const VkSubmitInfo* info, VkFence fence) {
    if (std::this_thread::get_id() != game) ++late;
    return realSubmit(q, count, info, fence);
}
void send(VkCommandBuffer cb) {
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cb;
    TRY(realSubmit(queue, 1, &submit, VK_NULL_HANDLE));
}

struct Pixel { uint8_t b, g, r, a; };
Pixel painted(uint32_t x, uint32_t y, VkExtent2D of, uint32_t number) {
    return {uint8_t(x * 255 / of.width), uint8_t(y * 255 / of.height), uint8_t(number * 37), 255};
}
VKAPI_ATTR VkResult VKAPI_CALL presentScreen(VkQueue q, const VkPresentInfoKHR* info) {
    CHECK(screensAsked > gameAsks || std::this_thread::get_id() == game);
    if (look == Times) {
        const auto result = realPresent(q, info);
        CHECK(flips < mostTimes);
        send(stamps[flips++]);
        return result;
    }
    ++flips;
    if (look == Free) return realPresent(q, info);
    ++seen;
    TRY(vkQueueWaitIdle(q));
    const auto image = screens[info->pImageIndices[0]];
    begin(readBack);
    move(readBack, image, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, sotr::anyWrite, sotr::transferRead);
    const auto whole = region({{}, screenSize});
    vkCmdCopyImageToBuffer(readBack, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, back.buffer, 1, &whole);
    move(readBack, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, sotr::transferRead, sotr::untouched);
    sotr::barrier(readBack, sotr::transferWrite, sotr::hostRead);
    TRY(vkEndCommandBuffer(readBack));
    send(readBack);
    TRY(vkQueueWaitIdle(q));
    const auto* bytes = reinterpret_cast<const uint8_t*>(back.map);
    if (look == Shots) {
        shots.emplace_back(bytes, bytes + screenSize.width * screenSize.height * 4);
        return realPresent(q, info);
    }
    // A blit mixes neighbours, a copy must not change anything.
    const int allowed = gravel::same(screenSize, size) ? 0 : 3;
    for (uint32_t y = 0; y < screenSize.height; ++y)
        for (uint32_t x = 0; x < screenSize.width; ++x) {
            Pixel got;
            std::memcpy(&got, bytes + (y * screenSize.width + x) * 4, 4);
            const auto want = painted(x, y, screenSize, frame);
            CHECK(std::abs(got.b - want.b) <= allowed && std::abs(got.g - want.g) <= allowed && got.r == want.r && got.a == want.a);
        }
    return realPresent(q, info);
}

// ---- UE.
struct Work {
    std::array<VkCommandBuffer, 3> cb; // Of the submits of a frame.
    VkSemaphore acquired, finished;
    VkFence taken;
    std::array<VkFence, 3> done;
    sotr::Block picture;
};
std::array<Work, 3> works;
VkSwapchainKHR chain;
std::array<VkImage, 3> pictures;

void open(float hz = 60) {
    VkSwapchainCreateInfoKHR info{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    info.surface = surface;
    info.minImageCount = gameAsks;
    info.imageFormat = VK_FORMAT_B8G8R8A8_UNORM;
    info.imageExtent = size;
    info.imageArrayLayers = 1;
    info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    info.preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    info.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    info.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    info.oldSwapchain = chain;
    const auto old = chain;
    gravel::presenter::expect(wanted);
    TRY(gravel::presenter::create(&info, &chain, hz));
    if (old) gravel::presenter::destroy(old);
    uint32_t count{};
    TRY(gravel::presenter::images(chain, &count, nullptr));
    CHECK(count == pictures.size());
    TRY(gravel::presenter::images(chain, &count, pictures.data()));
    for (auto image : pictures) CHECK(gravel::presenter::owns(image));
}
Work& next() {
    auto& work = works[frame % works.size()];
    std::vector<VkFence> all(work.done.begin(), work.done.end());
    all.push_back(work.taken);
    TRY(gravel::presenter::waitFences(device, uint32_t(all.size()), all.data(), VK_TRUE, 5'000'000'000));
    for (auto fence : all) TRY(gravel::presenter::fenceStatus(device, fence));
    gravel::presenter::forgetFences(uint32_t(all.size()), all.data());
    TRY(vkResetFences(device, uint32_t(all.size()), all.data()));
    return work;
}
// The first two submits, where UE draws its scene.
void draw(Work& work, const std::function<void(VkCommandBuffer, uint32_t)>& record, bool gated = true) {
    for (uint32_t i = 0; i < 2; ++i) {
        begin(work.cb[i]);
        if (record) record(work.cb[i], i);
        TRY(vkEndCommandBuffer(work.cb[i]));
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &work.cb[i];
        if (gated) {
            TRY(gravel::submit(queue, 1, &submit, work.done[i]));
        } else {
            std::lock_guard lock(gravel::queueAccess());
            TRY(sotr::submitPlain(queue, 1, &submit, work.done[i]));
        }
    }
}
// The last one, with the copy to the swapchain. `record` leaves the source in the layout TRANSFER_SRC, null uses the buffer.
void finish(Work& work, const std::function<void(VkCommandBuffer)>& record, VkImage source) {
    uint32_t index;
    TRY(gravel::presenter::acquire(queue, chain, work.acquired, work.taken, &index));
    TRY(gravel::presenter::waitFences(device, 1, &work.taken, VK_TRUE, UINT64_MAX)); // As UE does.
    const VkFence either[]{work.done[2], work.taken}; // The first belongs to a submit that comes below.
    TRY(gravel::presenter::waitFences(device, 2, either, VK_FALSE, 0));
    CHECK(gravel::presenter::waitFences(device, 2, either, VK_TRUE, 1000) == VK_TIMEOUT);
    const auto cb = work.cb[2];
    begin(cb);
    if (record) record(cb);
    move(cb, pictures[index], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, {sotr::transferWrite.stages, 0}, sotr::transferWrite);
    if (source) {
        const VkImageCopy whole{{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {}, {size.width, size.height, 1}};
        vkCmdCopyImage(cb, source, VK_IMAGE_LAYOUT_GENERAL, pictures[index], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &whole);
    } else {
        const auto whole = region({{}, size});
        vkCmdCopyBufferToImage(cb, work.picture.buffer, pictures[index], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &whole);
    }
    move(cb, pictures[index], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, sotr::transferWrite, sotr::untouched);
    TRY(vkEndCommandBuffer(cb));
    constexpr VkPipelineStageFlags stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    const VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 1, &work.acquired, &stage, 1, &cb, 1, &work.finished};
    TRY(gravel::submit(queue, 1, &submit, work.done[2]));
    VkResult each = VK_NOT_READY;
    const VkPresentInfoKHR info{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR, nullptr, 1, &work.finished, 1, &chain, &index, &each};
    gravel::presenter::expect(wanted);
    TRY(gravel::presenter::present(queue, &info));
    TRY(each);
    CHECK(gravel::framePresented(queue));
}

// ---- Without generation: UE's pictures come out as they are, also when the window changes.
void passThrough() {
    constexpr uint32_t frames = 300;
    open();
    for (frame = 0; frame < frames; ++frame) {
        if (frame == 100) { // UE follows a new window size.
            size = window = {640, 360};
            open();
        }
        if (frame == 200) { // The window changes, and UE does not know yet.
            window = {500, 300};
            outdated = 1;
        }
        if (frame == 250) { // Now it does.
            size = window;
            open();
        }
        look = frame / 10 % 2 ? Free : Painted;
        auto& work = next();
        for (uint32_t y = 0; y < size.height; ++y)
            for (uint32_t x = 0; x < size.width; ++x) {
                const auto pixel = painted(x, y, size, frame);
                std::memcpy(work.picture.map + (y * size.width + x) * 4, &pixel, 4);
            }
        draw(work, {});
        finish(work, {}, {});
    }
    CHECK(flips == frames && !outdated && screensAsked == gameAsks);
    std::printf("pass-through: %u frames, %u pictures read back and as painted\n", flips, seen);
}

// ---- With generation: a scene that moves to the right under an interface that stands still.
struct Scene {
    sotr::Picture proxy, depth, motion;
    gravel::Prepared prepared{};
    float step; // Pixels per frame.

    Scene(VkExtent2D of, float pixels) : Scene(of, pixels, of) {}
    Scene(VkExtent2D of, float pixels, VkExtent2D render) : step(pixels) {
        constexpr auto usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        CHECK(gravel::createImage(of, VK_FORMAT_B8G8R8A8_UNORM, usage, proxy));
        CHECK(gravel::createImage(render, VK_FORMAT_R32_SFLOAT, usage, depth));
        CHECK(gravel::createImage(render, VK_FORMAT_R16G16_SFLOAT, usage, motion));
        const auto shown = [&](const sotr::Picture& p) { return gravel::Picture{p.image.image, p.image.view, p.image.format, render, VK_IMAGE_LAYOUT_GENERAL}; };
        prepared.depth = shown(depth);
        prepared.motion = shown(motion);
        prepared.nearPlane = 0.1f;
        prepared.farPlane = 100'000;
        prepared.verticalFov = 1;
    }
    ~Scene() {
        gravel::waitIdle(device);
        for (auto* p : {&proxy, &depth, &motion}) sotr::destroyPicture(device, *p);
    }
    gravel::Picture back() const { return {proxy.image.image, proxy.image.view, proxy.image.format, proxy.image.size, VK_IMAGE_LAYOUT_GENERAL}; }
    void record(VkCommandBuffer cb, VkBuffer from, const VkBufferImageCopy& what) {
        ++prepared.serial;
        const VkImageSubresourceRange all{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        for (auto* p : {&proxy, &depth, &motion}) move(cb, p->image.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, sotr::anyWrite, sotr::transferWrite);
        vkCmdCopyBufferToImage(cb, from, proxy.image.image, VK_IMAGE_LAYOUT_GENERAL, 1, &what);
        const VkClearColorValue far{.float32 = {0.99f}}, moves{.float32 = {-step / float(proxy.image.size.width), 0}};
        vkCmdClearColorImage(cb, depth.image.image, VK_IMAGE_LAYOUT_GENERAL, &far, 1, &all);
        vkCmdClearColorImage(cb, motion.image.image, VK_IMAGE_LAYOUT_GENERAL, &moves, 1, &all);
        sotr::barrier(cb, sotr::transferWrite, sotr::effectUse);
    }
};
// No two places look alike, and between two pixels it is as smooth as a picture after TAA.
float texture(float x, float y, uint32_t channel) {
    const float c = float(channel);
    return 128 + 40 * std::sin(x * 0.031f + 1.7f * std::sin(y * 0.043f + c)) + 35 * std::sin(x * 0.117f + y * 0.071f + 2 * c) +
           30 * std::sin(x * 0.29f - y * 0.23f + 1.3f * std::sin(x * 0.013f));
}
constexpr VkRect2D interfaceArea{{40, 40}, {160, 60}};
uint8_t interfacePixel(uint32_t x, uint32_t y) { return (x / 3 + y / 2) % 2 ? 255 : 0; }

double videoMemory() {
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    VkPhysicalDeviceMemoryProperties2 memory{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &budget};
    vkGetPhysicalDeviceMemoryProperties2(gravel::device().physical, &memory);
    VkDeviceSize sum = 0;
    for (uint32_t i = 0; i < memory.memoryProperties.memoryHeapCount; ++i)
        if (memory.memoryProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) sum += budget.heapUsage[i];
    return double(sum) / (1 << 20);
}

// `wants` has the images between two rendered ones for each frame. Zero is a frame of a menu, or the option is off.
void generation(const char* name, const std::vector<uint32_t>& wants, uint32_t cutAt, uint32_t pausedAt, float step) {
    size = window = {640, 360};
    wanted = wants[0];
    open(0);
    Scene scene(size, step);
    shots.clear();
    look = Shots;
    std::vector<std::pair<uint32_t, float>> expected; // Frame, and when before it.
    const VkDeviceSize interfaceAt = size.width * size.height * 4;
    bool history = false;
    uint32_t room = wanted;
    double most = 0;
    for (frame = 0; frame < wants.size(); ++frame) {
        wanted = wants[frame];
        auto& work = next();
        auto* to = reinterpret_cast<uint8_t*>(work.picture.map);
        for (uint32_t y = 0; y < size.height; ++y)
            for (uint32_t x = 0; x < size.width; ++x)
                for (uint32_t c = 0; c < 4; ++c)
                    to[(y * size.width + x) * 4 + c] = c == 3 ? 255 : uint8_t(std::lround(texture(float(x) - scene.step * float(frame), float(y), c)));
        for (uint32_t y = 0; y < interfaceArea.extent.height; ++y)
            for (uint32_t x = 0; x < interfaceArea.extent.width; ++x)
                std::memset(to + interfaceAt + (y * interfaceArea.extent.width + x) * 4, interfacePixel(x, y), 4);
        // Two consecutive frames make an image, and a swapchain with room for it comes a frame after the request.
        const bool kept = wanted && frame != pausedAt;
        const auto images = kept && history && frame != cutAt ? std::min(wanted, room) : 0;
        for (uint32_t i = 0; i < images; ++i) expected.push_back({frame, 1 - float(i + 1) / float(images + 1)});
        expected.push_back({frame, 0});
        history = kept && room;
        room = wanted;
        draw(work, {});
        finish(work, [&](VkCommandBuffer cb) {
            scene.record(cb, work.picture.buffer, region({{}, size}));
            scene.prepared.reset = frame == cutAt;
            if (kept) CHECK(gravel::presenter::withoutInterface(cb, scene.prepared, scene.back(), wanted));
            sotr::barrier(cb, sotr::effectWrite, sotr::transferWrite);
            const auto above = region(interfaceArea, interfaceAt);
            vkCmdCopyBufferToImage(cb, work.picture.buffer, scene.proxy.image.image, VK_IMAGE_LAYOUT_GENERAL, 1, &above);
            sotr::barrier(cb, sotr::transferWrite, sotr::transferRead);
        }, scene.proxy.image.image);
        most = std::max(most, videoMemory());
        CHECK(!kept || frame < 1 || screensAsked >= gameAsks + std::min(wants[frame - 1], wanted));
    }
    TRY(gravel::waitIdle(device));
    CHECK(shots.size() == expected.size());
    if (!wanted) {
        CHECK(screensAsked == gameAsks && videoMemory() < most - 10);
        std::printf("%s: %.0f MB less video memory once it is off\n", name, most - videoMemory());
    }

    float worst = 0, least = 1e9f;
    int interfaceError = 0;
    for (size_t s = 0; s < shots.size(); ++s) {
        const auto [number, before] = expected[s];
        frame = number;
        double error = 0, toLast = 0, toNext = 0;
        uint64_t count = 0;
        for (uint32_t y = 16; y < size.height - 16; ++y)
            for (uint32_t x = 48; x < size.width - 48; ++x) {
                const auto* got = &shots[s][(y * size.width + x) * 4];
                const uint32_t ix = x - uint32_t(interfaceArea.offset.x), iy = y - uint32_t(interfaceArea.offset.y);
                if (ix < interfaceArea.extent.width && iy < interfaceArea.extent.height) {
                    for (uint32_t c = 0; c < 3; ++c) interfaceError = std::max(interfaceError, std::abs(got[c] - interfacePixel(ix, iy)));
                    continue;
                }
                if (ix + 8 < interfaceArea.extent.width + 16 && iy + 8 < interfaceArea.extent.height + 16) continue;
                if (before == 0) // Untouched.
                    for (uint32_t c = 0; c < 3; ++c)
                        CHECK(got[c] == std::lround(texture(float(x) - scene.step * float(number), float(y), c)));
                const auto value = [&](float at) { return texture(float(x) - scene.step * at, float(y), 1); };
                error += std::abs(float(got[1]) - value(float(number) - before));
                toLast += std::abs(float(got[1]) - value(float(number) - 1));
                toNext += std::abs(float(got[1]) - value(float(number)));
                ++count;
            }
        const float e = float(error / double(count)), neighbours = float(std::min(toLast, toNext) / double(count));
        if (before == 0) continue;
        worst = std::max(worst, e);
        least = std::min(least, neighbours);
        // Between the two, at its own time, and not one of them or a mix.
        CHECK(e < 2 && e < neighbours / 3);
    }
    CHECK(interfaceError <= 1);
    std::printf("%s: %zu pictures in order, the rendered ones as they were; generated ones miss their moment by %.2f of 255, and both rendered ones by %.2f or more; interface off by %d\n",
                name, shots.size(), worst, least, interfaceError);
}

// ---- Under load: is each flip in time, although UE already sends the next frame?
sotr::Picture heavy[2];
void burn(VkCommandBuffer cb, uint32_t copies) {
    for (auto& p : heavy) move(cb, p.image.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, sotr::anyWrite, sotr::transferWrite | sotr::transferRead);
    for (uint32_t i = 0; i < copies; ++i) {
        const VkImageCopy whole{{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {}, {3840, 2160, 1}};
        vkCmdCopyImage(cb, heavy[i % 2].image.image, VK_IMAGE_LAYOUT_GENERAL, heavy[1 - i % 2].image.image, VK_IMAGE_LAYOUT_GENERAL, 1, &whole);
        sotr::barrier(cb, sotr::transferWrite, sotr::transferWrite | sotr::transferRead);
    }
}
void load(uint32_t generated, bool gated, int hz) {
    size = window = {640, 360};
    wanted = generated;
    open(float(hz));
    Scene scene(size, 6);
    begin(readBack);
    vkCmdResetQueryPool(readBack, times, 0, mostTimes);
    TRY(vkEndCommandBuffer(readBack));
    send(readBack);
    flips = 0;
    late = 0;
    look = Times;
    constexpr uint32_t frames = 150;
    const auto start = Clock::now();
    for (frame = 0; frame < frames; ++frame) {
        auto& work = next();
        draw(work, [&](VkCommandBuffer cb, uint32_t i) { burn(cb, i ? 24 : 8); }, gated);
        finish(work, [&](VkCommandBuffer cb) {
            burn(cb, 16);
            scene.record(cb, work.picture.buffer, region({{}, size}));
            CHECK(gravel::presenter::withoutInterface(cb, scene.prepared, scene.back(), generated));
            sotr::barrier(cb, sotr::effectWrite, sotr::transferRead);
        }, scene.proxy.image.image);
    }
    TRY(gravel::waitIdle(device));
    const float each = std::chrono::duration<float, std::milli>(Clock::now() - start).count() / frames;
    look = Free;
    CHECK(flips == (frames - 1) * (generated + 1) + 1);
    std::vector<uint64_t> at(flips);
    TRY(vkGetQueryPoolResults(device, times, 0, flips, at.size() * 8, at.data(), 8, VK_QUERY_RESULT_64_BIT));
    std::vector<float> gaps;
    for (uint32_t i = flips / 3; i + 1 < flips; ++i) gaps.push_back(float(double(at[i + 1] - at[i]) * tick / 1e6)); // After the start.
    const float mean = std::accumulate(gaps.begin(), gaps.end(), 0.f) / float(gaps.size());
    float off = 0;
    for (auto g : gaps) off += std::abs(g - mean) / float(gaps.size());
    std::ranges::sort(gaps);
    std::printf("load %ux at %d Hz, gate %s: %.2f ms per rendered frame; flips every %.2f ms, on average %.2f ms off, 95 %% below %.2f; %u submits held\n",
                generated + 1, hz, gated ? "on" : "off", each, mean, off, gaps[gaps.size() * 95 / 100], late.load());
    CHECK(gated || !late);
    CHECK(hz ? std::abs(mean * 0.98f * float(hz) / 1000 - 1) < 0.03f : !gated || late); // The display's limit, or work that had to wait.
}

// ---- Without memory for the generation the pictures go on alone.
void failure() {
    size = window = {320, 180};
    wanted = 1;
    open();
    Scene scene(size, 6);
    const auto real = std::exchange(vkCreateImage, [](VkDevice, const VkImageCreateInfo*, const VkAllocationCallbacks*, VkImage*) { return VK_ERROR_OUT_OF_DEVICE_MEMORY; });
    flips = 0;
    for (frame = 0; frame < 6; ++frame) {
        auto& work = next();
        draw(work, {});
        finish(work, [&](VkCommandBuffer cb) {
            scene.record(cb, work.picture.buffer, region({{}, size}));
            CHECK(!gravel::presenter::withoutInterface(cb, scene.prepared, scene.back(), 1));
            sotr::barrier(cb, sotr::transferWrite, sotr::transferRead);
        }, scene.proxy.image.image);
    }
    vkCreateImage = real;
    TRY(gravel::waitIdle(device));
    CHECK(flips == frame);
}

// ---- The rule of the gate.
void gate() {
    gravel::Gate g;
    const Clock::time_point zero{1s};
    g.measure(0, 2ms);
    g.measure(1, 5ms);
    g.measure(2, 9ms);
    g.frame();
    g.idle(zero);
    CHECK(g.passes(0, zero, zero + 8ms) && g.passes(1, zero, zero + 8ms)); // 7 ms of work fit into 8.
    CHECK(!g.passes(2, zero, zero + 8ms)); // The flip would come 8 ms late, waiting costs 1.
    CHECK(g.passes(2, zero + 8ms, zero + 16ms)); // 1 ms too long, but waiting would waste 8.
    CHECK(g.passes(gravel::Gate::positions, zero, zero + 100ms));
    g.frame();
    g.idle(zero + 20ms);
    CHECK(!g.passes(1, zero, zero + 20ms)); // The flip is due as soon as the GPU is free.
}

// ---- GPU time and memory at 4K, generation alone.
void cost(VkExtent2D render) {
    constexpr VkExtent2D full{3840, 2160};
    constexpr uint32_t wide = 3840 + 1024, frames = 120, warm = 60;
    Scene scene(full, 8, render);
    sotr::Block pattern;
    CHECK(sotr::createBlock(gravel::device(), VkDeviceSize(wide) * full.height * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host, pattern));
    for (uint32_t y = 0; y < full.height; ++y)
        for (uint32_t x = 0; x < wide; ++x) {
            const uint8_t p[]{uint8_t(texture(float(x), float(y), 0)), uint8_t(texture(float(x), float(y), 1)), uint8_t(texture(float(x), float(y), 2)), 255};
            std::memcpy(pattern.map + (y * wide + x) * 4, p, 4);
        }
    sotr::Picture targets[2];
    for (auto& p : targets) CHECK(gravel::createImage(full, VK_FORMAT_B8G8R8A8_UNORM, VK_IMAGE_USAGE_TRANSFER_DST_BIT, p));
    const auto cb = commands();
    gravel::waitIdle(device);
    gravel::generator::close();
    const auto before = videoMemory();
    double grown = 0;
    for (uint32_t images = 1; images <= 2; ++images) {
        double sums[2]{};
        for (frame = 0; frame < frames; ++frame) {
            begin(cb);
            vkCmdResetQueryPool(cb, times, 0, 4);
            burn(cb, 60); // Or the card stays at a low clock.
            scene.record(cb, pattern.buffer, region({{}, full}, (1024 - 8 * VkDeviceSize(frame)) * 4, wide));
            constexpr auto bottom = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
            vkCmdWriteTimestamp(cb, bottom, times, 0);
            CHECK(gravel::generator::keep(cb, scene.prepared, scene.back(), images));
            vkCmdWriteTimestamp(cb, bottom, times, 1);
            const auto proxy = scene.proxy.image.image; // Nothing above it here. The shader compares all the same.
            move(cb, proxy, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, sotr::anyWrite, sotr::effectUse);
            const auto turn = gravel::generator::take(full, VK_FORMAT_B8G8R8A8_UNORM);
            CHECK(turn.any && (turn.images == images || !frame));
            const gravel::generator::Screen screen[]{{targets[0].image.image, full}, {targets[1].image.image, full}};
            vkCmdWriteTimestamp(cb, bottom, times, 2);
            CHECK(gravel::generator::record(cb, proxy, {screen, turn.images}));
            vkCmdWriteTimestamp(cb, bottom, times, 3);
            TRY(vkEndCommandBuffer(cb));
            send(cb);
            TRY(vkQueueWaitIdle(queue));
            CHECK(gravel::framePresented(queue));
            uint64_t t[4];
            TRY(vkGetQueryPoolResults(device, times, 0, 4, sizeof t, t, 8, VK_QUERY_RESULT_64_BIT));
            if (frame >= warm)
                for (int i : {0, 1}) sums[i] += double(t[2 * i + 1] - t[2 * i]) * tick / 1e6 / (frames - warm);
        }
        if (images == 1) grown = videoMemory() - before;
        std::printf("3840x2160 from %ux%u, %ux: keep %.2f ms, generate %.2f ms\n", render.width, render.height, images + 1, sums[0], sums[1]);
    }
    std::printf("%.0f MB of video memory for generation\n", grown);
    for (auto& p : targets) sotr::destroyPicture(device, p);
    sotr::destroyBlock(device, pattern);
}
} // namespace

int main(int argc, char** argv) {
    const bool onlyCost = argc > 1 && !std::strcmp(argv[1], "cost");
    gate();
    setenv("VK_VALIDATION_VALIDATE_SYNC", "1", 1);
    check::Gpu gpu(false, {VK_KHR_SURFACE_EXTENSION_NAME, VK_EXT_HEADLESS_SURFACE_EXTENSION_NAME}, {VK_KHR_SWAPCHAIN_EXTENSION_NAME});
    device = gpu.device;
    queue = gpu.queue;
    game = std::this_thread::get_id();
    const VkHeadlessSurfaceCreateInfoEXT headless{VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT};
    TRY(vkCreateHeadlessSurfaceEXT(gpu.instance, &headless, nullptr, &surface));
    VkBool32 shows;
    TRY(vkGetPhysicalDeviceSurfaceSupportKHR(gpu.physical, gpu.family, surface, &shows));
    CHECK(shows);
    VkSurfaceCapabilitiesKHR limits;
    TRY(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(gpu.physical, surface, &limits));
    gameAsks = std::max(3u, limits.minImageCount);
    VkPhysicalDeviceProperties properties;
    vkGetPhysicalDeviceProperties(gpu.physical, &properties);
    tick = properties.limits.timestampPeriod;
    realCreate = std::exchange(vkCreateSwapchainKHR, createScreens);
    realImages = std::exchange(vkGetSwapchainImagesKHR, imagesOf);
    realSurface = std::exchange(vkGetPhysicalDeviceSurfaceCapabilitiesKHR, surfaceOf);
    realAcquire = std::exchange(vkAcquireNextImageKHR, acquireScreen);
    realPresent = std::exchange(vkQueuePresentKHR, presentScreen);
    realSubmit = std::exchange(vkQueueSubmit, submitWork);

    const VkCommandPoolCreateInfo resettable{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, gpu.family};
    TRY(vkCreateCommandPool(device, &resettable, nullptr, &pool));
    VkCommandPool flipPool; // The presenter's thread records with it, too.
    TRY(vkCreateCommandPool(device, &resettable, nullptr, &flipPool));
    readBack = commands(flipPool);
    VkQueryPoolCreateInfo queries{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    queries.queryType = VK_QUERY_TYPE_TIMESTAMP;
    queries.queryCount = mostTimes;
    TRY(vkCreateQueryPool(device, &queries, nullptr, &times));
    for (auto& p : heavy)
        CHECK(gravel::createImage({3840, 2160}, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, p));
    if (onlyCost) {
        for (VkExtent2D render : {VkExtent2D{3840, 2160}, {2560, 1440}}) cost(render);
    } else {
        for (uint32_t i = 0; i < mostTimes; ++i) {
            const auto cb = stamps.emplace_back(commands());
            const VkCommandBufferBeginInfo again{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            TRY(vkBeginCommandBuffer(cb, &again));
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, times, i);
            TRY(vkEndCommandBuffer(cb));
        }
        CHECK(sotr::createBlock(gravel::device(), most, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, back));
        const VkSemaphoreCreateInfo semaphore{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        const VkFenceCreateInfo signaled{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, VK_FENCE_CREATE_SIGNALED_BIT};
        for (auto& work : works) {
            for (auto& cb : work.cb) cb = commands();
            for (auto* s : {&work.acquired, &work.finished}) TRY(vkCreateSemaphore(device, &semaphore, nullptr, s));
            TRY(vkCreateFence(device, &signaled, nullptr, &work.taken));
            for (auto& f : work.done) TRY(vkCreateFence(device, &signaled, nullptr, &f));
            CHECK(sotr::createBlock(gravel::device(), most, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host, work.picture));
        }
        passThrough();
        generation("2x", std::vector<uint32_t>(16, 1), 6, 10, 6);
        generation("3x", std::vector<uint32_t>(16, 2), 6, 10, 9);
        std::vector<uint32_t> switched;
        for (uint32_t images : {0, 1, 2, 0, 2, 1, 0}) switched.insert(switched.end(), 7, images);
        generation("off, 2x, 3x, off, 3x, 2x, off", switched, ~0u, ~0u, 6);
        for (uint32_t generated : {1, 2})
            for (bool gated : {false, true}) load(generated, gated, 0);
        load(1, true, 100);
        failure();
        TRY(gravel::waitIdle(device));
        gravel::presenter::destroy(chain);
        for (auto image : pictures) CHECK(!gravel::presenter::owns(image));
        for (auto& work : works) {
            for (auto s : {work.acquired, work.finished}) vkDestroySemaphore(device, s, nullptr);
            vkDestroyFence(device, work.taken, nullptr);
            for (auto f : work.done) vkDestroyFence(device, f, nullptr);
            sotr::destroyBlock(device, work.picture);
        }
        sotr::destroyBlock(device, back);
    }
    for (auto& p : heavy) sotr::destroyPicture(device, p);
    vkDestroyQueryPool(device, times, nullptr);
    for (auto one : {pool, flipPool}) vkDestroyCommandPool(device, one, nullptr);
    vkDestroySurfaceKHR(gpu.instance, surface, nullptr);
    return gpu.finish();
}
