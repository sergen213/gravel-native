#include "gate.hpp"
#include "generator.hpp"
#include "latency/hold.hpp"
#include "sotr/cadence.hpp"
#include "sotr/completion.hpp"
#include "sotr/frames.hpp"
#include "sotr/memory.hpp"
#include "sotr/sync.hpp"

#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstdio>
#include <iterator>
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <utility>
#include <vector>

namespace gravel::presenter {
namespace {
// UE 4.17 has fixed arrays for three images.
constexpr uint32_t shown = 3;
using generator::most;
using Clock = std::chrono::steady_clock;

// What UE takes for an image of the swapchain.
struct Slot {
    VkImage image{};
    VkDeviceMemory memory{};
    // For the real image that this one is copied to, unless UE's own does it, and for those of the generated ones.
    std::array<VkSemaphore, 1 + most> acquired{};
    uint32_t screen{}; // The first of them, once acquired.
    bool held{};
    VkCommandBuffer generation{};
    uint64_t copied{}; // Completion point of everything submitted for its present.
};
// The real swapchain and what depends on its images.
struct Screens {
    VkSwapchainKHR chain{};
    VkExtent2D size{};
    VkCommandPool pool{};
    std::vector<VkImage> images;
    std::vector<VkSemaphore> ready;      // One per image: free again once that image has been acquired again.
    std::vector<VkCommandBuffer> copies; // [slot * images.size() + image]. A slot is not reused before its copy is done.
};
struct Chain {
    VkSwapchainCreateInfoKHR asked{};
    int hz{};
    uint32_t generated{}; // That `screens` has room for.
    std::array<Slot, shown> slots;
    VkCommandPool pool{}; // Of the generation.
    Screens screens;
    uint32_t next{};
    std::vector<VkSemaphore> waits;
    std::vector<VkPipelineStageFlags> stages;
};
std::vector<std::unique_ptr<Chain>> chains;

VkSwapchainKHR handle(Chain& chain) { return reinterpret_cast<VkSwapchainKHR>(&chain); }
Chain* find(VkSwapchainKHR wanted) {
    for (auto& chain : chains)
        if (handle(*chain) == wanted) return chain.get();
    return nullptr;
}

VkResult failed(const char* what, VkResult result) {
    std::fprintf(stderr, "[Gravel] Presenter: %s failed: %d\n", what, result);
    return result;
}

VkResult createSlot(const VkSwapchainCreateInfoKHR& asked, VkCommandPool pool, Slot& slot) {
    const auto& d = device();
    VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = asked.imageFormat;
    info.extent = {asked.imageExtent.width, asked.imageExtent.height, 1};
    info.mipLevels = info.arrayLayers = 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.usage = asked.imageUsage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    if (const auto result = vkCreateImage(d.device, &info, nullptr, &slot.image); result != VK_SUCCESS) return result;
    VkMemoryRequirements needs;
    vkGetImageMemoryRequirements(d.device, slot.image, &needs);
    slot.memory = sotr::allocateMemory(d, needs, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!slot.memory) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    if (const auto result = vkBindImageMemory(d.device, slot.image, slot.memory, 0); result != VK_SUCCESS) return result;
    const VkSemaphoreCreateInfo semaphore{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    for (auto& acquired : slot.acquired)
        if (const auto result = vkCreateSemaphore(d.device, &semaphore, nullptr, &acquired); result != VK_SUCCESS) return result;
    const VkCommandBufferAllocateInfo buffer{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    return vkAllocateCommandBuffers(d.device, &buffer, &slot.generation);
}

VkResult recordCopy(VkCommandBuffer cmd, VkImage from, VkExtent2D fromSize, VkImage to, VkExtent2D toSize) {
    const VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    if (const auto result = vkBeginCommandBuffer(cmd, &begin); result != VK_SUCCESS) return result;
    // Starts at the stage where the submission waits for the image.
    const auto before = sotr::imageBarrier(to, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                           {sotr::transferWrite.stages, 0}, sotr::transferWrite);
    sotr::barrier(cmd, {}, {&before, 1});
    constexpr VkImageSubresourceLayers layer{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    if (fromSize.width == toSize.width && fromSize.height == toSize.height) {
        const VkImageCopy whole{layer, {}, layer, {}, {toSize.width, toSize.height, 1}};
        vkCmdCopyImage(cmd, from, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, to, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &whole);
    } else {
        const VkImageBlit whole{layer, {{}, {int32_t(fromSize.width), int32_t(fromSize.height), 1}},
                                layer, {{}, {int32_t(toSize.width), int32_t(toSize.height), 1}}};
        vkCmdBlitImage(cmd, from, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, to, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &whole, VK_FILTER_LINEAR);
    }
    const auto after = sotr::imageBarrier(to, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                                          sotr::transferWrite, sotr::untouched);
    sotr::barrier(cmd, {}, {&after, 1});
    return vkEndCommandBuffer(cmd);
}

// The device is idle.
void closeScreens(Screens& screens) {
    const auto d = device().device;
    for (auto semaphore : screens.ready) vkDestroySemaphore(d, semaphore, nullptr);
    vkDestroyCommandPool(d, screens.pool, nullptr);
    vkDestroySwapchainKHR(d, screens.chain, nullptr);
    screens = {};
}

VkResult openScreens(Chain& chain, VkSwapchainKHR old) {
    const auto& d = device();
    auto& screens = chain.screens;
    VkSurfaceCapabilitiesKHR surface;
    auto result = vkGetPhysicalDeviceSurfaceCapabilitiesKHR(d.physical, chain.asked.surface, &surface);
    if (result != VK_SUCCESS) return failed("reading the surface", result);
    auto info = chain.asked;
    info.oldSwapchain = old;
    if (surface.currentExtent.width != UINT32_MAX) info.imageExtent = surface.currentExtent;
    if (chain.generated)
        info.minImageCount = sotr::swapchainImages(std::max(info.minImageCount, shown), surface.minImageCount, surface.maxImageCount, chain.generated);
    info.imageUsage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    result = vkCreateSwapchainKHR(d.device, &info, nullptr, &screens.chain);
    if (result != VK_SUCCESS) return failed("creating the swapchain", result);
    screens.size = info.imageExtent;

    uint32_t count{};
    result = vkGetSwapchainImagesKHR(d.device, screens.chain, &count, nullptr);
    screens.images.resize(count);
    if (result == VK_SUCCESS) result = vkGetSwapchainImagesKHR(d.device, screens.chain, &count, screens.images.data());
    if (result != VK_SUCCESS) return failed("reading the swapchain", result);

    screens.ready.resize(count);
    const VkSemaphoreCreateInfo semaphore{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    for (auto& ready : screens.ready)
        if (result == VK_SUCCESS) result = vkCreateSemaphore(d.device, &semaphore, nullptr, &ready);
    const VkCommandPoolCreateInfo pool{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, queueFamily()};
    if (result == VK_SUCCESS) result = vkCreateCommandPool(d.device, &pool, nullptr, &screens.pool);
    screens.copies.resize(shown * count);
    const VkCommandBufferAllocateInfo buffers{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, screens.pool,
                                              VK_COMMAND_BUFFER_LEVEL_PRIMARY, shown * count};
    if (result == VK_SUCCESS) result = vkAllocateCommandBuffers(d.device, &buffers, screens.copies.data());
    for (uint32_t i = 0; i < screens.copies.size() && result == VK_SUCCESS; ++i)
        result = recordCopy(screens.copies[i], chain.slots[i / count].image, chain.asked.imageExtent, screens.images[i % count], screens.size);
    if (result != VK_SUCCESS) return failed("preparing the copies", result);
    std::fprintf(stderr, "[Gravel] Presenter: %ux%u on %u images of %ux%u\n", chain.asked.imageExtent.width,
                 chain.asked.imageExtent.height, count, screens.size.width, screens.size.height);
    return VK_SUCCESS;
}

// The window changed under the swapchain, and no flip is outstanding. UE only hears of it from the window system and keeps its images until then.
VkResult reopenScreens(Chain& chain) {
    if (const auto result = waitIdle(device().device); result != VK_SUCCESS) return result;
    auto old = std::exchange(chain.screens, {});
    const auto result = openScreens(chain, old.chain);
    closeScreens(old);
    if (result != VK_SUCCESS) closeScreens(chain.screens);
    return result;
}

void close(Chain& chain) {
    waitIdle(device().device);
    closeScreens(chain.screens);
    vkDestroyCommandPool(device().device, chain.pool, nullptr);
    for (auto& slot : chain.slots) {
        for (auto semaphore : slot.acquired) vkDestroySemaphore(device().device, semaphore, nullptr);
        vkDestroyImage(device().device, slot.image, nullptr);
        vkFreeMemory(device().device, slot.memory, nullptr);
    }
}

// ---- From here on two threads: UE's, and the one that shows what a present left behind.
// Lock order: State::mutex, then queueAccess().
struct Held { // A submit of UE that waits for a flip.
    VkQueue queue;
    std::vector<VkCommandBuffer> commands;
    VkFence fence;
    uint32_t position;
};
struct State {
    std::mutex mutex;
    std::condition_variable_any changed;
    std::jthread worker;
    // The images of one present, in the order of their flips. The rendered one is the last.
    struct {
        VkQueue queue{};
        VkSwapchainKHR chain{};
        std::array<uint32_t, most + 1> screens{};
        std::array<VkSemaphore, most + 1> ready{};
        uint32_t images{}; // Generated ones.
        int hz{};
        uint64_t copied{};
        Clock::time_point due{}; // The next flip. An estimate until the GPU has finished them.
        bool busy{};
        Clock::time_point drawn{}; // When the GPU had finished them. The flips come after.
    } pending;
    VkResult result{}; // Of the flips. An error ends the chain or the device.
    sotr::Cadence cadence; // The worker's while busy.
    Gate gate;
    SubmitTimer timer;
    std::vector<Held> held; // Only while busy.
    std::vector<VkFence> arrived; // UE's acquire fences that are signalled only here.
    bool heldAny{};         // For this pending.

    // UE's thread alone.
    uint32_t expected{}; // Images between two rendered ones, by expect().
    bool active{};       // The last present generated something, so the submits are watched.
    uint32_t position{}; // Of the next submit in its frame.
    Clock::duration blocked{};
    unsigned long long real{}, generated{}, missed{};
};
// Never destroyed: the worker may still run when the game leaves without vkDestroyDevice.
State& own = *new State;

void waitUntil(Clock::time_point target) {
    // Only spin for the scheduler's wake-up margin.
    const auto wake = target - std::chrono::microseconds(200);
    if (Clock::now() < wake) std::this_thread::sleep_until(wake);
    while (Clock::now() < target) __builtin_ia32_pause();
}

// The caller holds the mutex.
VkResult send(VkQueue queue, uint32_t count, const VkSubmitInfo* submits, VkFence fence, uint32_t position) {
    std::lock_guard lock(queueAccess());
    const auto* marks = own.active && count == 1 && submits->commandBufferCount ? own.timer.around(position) : nullptr;
    if (!marks) return sotr::submitPlain(queue, count, submits, fence);
    std::vector<VkCommandBuffer> commands{marks[0]};
    commands.insert(commands.end(), submits->pCommandBuffers, submits->pCommandBuffers + submits->commandBufferCount);
    commands.push_back(marks[1]);
    auto timed = *submits;
    timed.commandBufferCount = uint32_t(commands.size());
    timed.pCommandBuffers = commands.data();
    return sotr::submitPlain(queue, 1, &timed, fence);
}
// After a flip: what fits in front of the next one, or everything. The caller holds the mutex.
void release(bool all) {
    size_t count = 0;
    for (; count < own.held.size() && own.result != VK_ERROR_DEVICE_LOST; ++count) {
        const auto& h = own.held[count];
        if (all) own.gate.submitted(h.position, Clock::now());
        else if (!own.gate.passes(h.position, Clock::now(), own.pending.due)) break;
        VkSubmitInfo info{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        info.commandBufferCount = uint32_t(h.commands.size());
        info.pCommandBuffers = h.commands.data();
        if (const auto result = send(h.queue, 1, &info, h.fence, h.position); result != VK_SUCCESS) {
            // UE believes that this is on its way. Nothing can be saved.
            failed("submitting held work", result);
            own.result = VK_ERROR_DEVICE_LOST;
        }
    }
    own.held.erase(own.held.begin(), own.held.begin() + ptrdiff_t(count));
}
bool lost() { return own.result == VK_ERROR_DEVICE_LOST; }

void showImages(std::stop_token stop) {
    std::unique_lock lock(own.mutex);
    auto& p = own.pending;
    auto& cadence = own.cadence;
    while (own.changed.wait(lock, stop, [&] { return p.busy; })) {
        lock.unlock();
        const auto finished = sotr::waitPoint(p.copied);
        lock.lock();
        const auto now = Clock::now();
        p.drawn = now;
        if (finished != VK_SUCCESS) own.result = finished;
        own.gate.idle(now);
        p.due = cadence.generatedDeadline(now, p.hz, p.images);
        sotr::holdFrames(cadence.shortest() * int(p.images + 1));
        auto last = cadence.real;
        for (uint32_t i = 0; i <= p.images && !lost(); ++i) {
            const auto due = p.due;
            lock.unlock();
            waitUntil(due);
            lock.lock();
            const VkPresentInfoKHR flip{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR, nullptr, 1, &p.ready[i], 1, &p.chain, &p.screens[i], nullptr};
            const auto start = Clock::now();
            VkResult result;
            {
                std::lock_guard access(queueAccess());
                result = vkQueuePresentKHR(p.queue, &flip);
            }
            // The next present replaces a swapchain that no longer fits.
            if (result != VK_SUBOPTIMAL_KHR && result != VK_ERROR_OUT_OF_DATE_KHR && result != VK_SUCCESS) own.result = result;
            const auto before = std::exchange(last, cadence.handoff(start, Clock::now()));
            p.due = cadence.nextDeadline(last, before);
            if (i < p.images) release(false);
            own.changed.notify_all();
        }
        cadence.real = last;
        cadence.overlapped = std::exchange(own.heldAny, false);
        release(true);
        p.busy = false;
        own.changed.notify_all();
    }
}

// Adds what UE has just waited for the display, without the time the GPU still drew. The caller holds the mutex.
void waited(Clock::time_point start) {
    const auto drawn = own.pending.drawn;
    if (drawn != Clock::time_point{}) own.blocked += std::max(Clock::now() - std::max(start, drawn), Clock::duration{});
}

// Until every flip is out and nothing is held. That time is UE's to spend elsewhere, see latency/hold.hpp.
VkResult join() {
    std::unique_lock lock(own.mutex);
    if (own.pending.busy) {
        const auto start = Clock::now();
        own.changed.wait(lock, [] { return !own.pending.busy; });
        waited(start);
    }
    return own.result;
}

// No generated images from here on, until the next one.
void rest() {
    if (!std::exchange(own.active, false)) return;
    own.cadence = {};
    sotr::holdFrames({});
}

bool usable(VkResult result) { return result == VK_SUCCESS || result == VK_SUBOPTIMAL_KHR; }

// The real image for a rendered picture. Waits as long as the display wants.
VkResult acquireScreen(Chain& chain, Slot& slot, VkSemaphore semaphore, VkFence fence) {
    const auto once = [&] {
        return vkAcquireNextImageKHR(device().device, chain.screens.chain, UINT64_MAX, semaphore, fence, &slot.screen);
    };
    auto result = chain.screens.chain ? once() : VK_ERROR_OUT_OF_DATE_KHR;
    if (result == VK_ERROR_OUT_OF_DATE_KHR) {
        result = reopenScreens(chain);
        if (result == VK_SUCCESS) result = once();
    }
    slot.held = usable(result);
    return slot.held ? VK_SUCCESS : failed("acquiring an image", result);
}
} // namespace

VkResult drain() {
    const auto result = join();
    return result == VK_ERROR_DEVICE_LOST ? result : VK_SUCCESS;
}

VkResult create(const VkSwapchainCreateInfoKHR* info, VkSwapchainKHR* out, float displayHz) {
    drain();
    own.result = VK_SUCCESS;
    auto chain = std::make_unique<Chain>();
    chain->asked = *info;
    chain->asked.pNext = nullptr; // UE passes nothing here, and it would not outlive this call.
    chain->hz = int(displayHz + 0.5f);
    chain->generated = own.expected;
    const auto* before = find(info->oldSwapchain);
    const VkCommandPoolCreateInfo pool{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
                                       VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, queueFamily()};
    auto result = vkCreateCommandPool(device().device, &pool, nullptr, &chain->pool);
    for (auto& slot : chain->slots)
        if (result == VK_SUCCESS) result = createSlot(*info, chain->pool, slot);
    if (result != VK_SUCCESS) failed("creating the images for UE", result);
    else result = openScreens(*chain, before ? before->screens.chain : info->oldSwapchain);
    if (result != VK_SUCCESS) {
        close(*chain);
        return result;
    }
    *out = handle(*chain);
    chains.push_back(std::move(chain));
    return VK_SUCCESS;
}

VkResult images(VkSwapchainKHR wanted, uint32_t* count, VkImage* out) {
    if (!out) {
        *count = shown;
        return VK_SUCCESS;
    }
    const auto& slots = find(wanted)->slots;
    *count = std::min(*count, shown);
    for (uint32_t i = 0; i < *count; ++i) out[i] = slots[i].image;
    return *count < shown ? VK_INCOMPLETE : VK_SUCCESS;
}

VkResult acquire(VkQueue queue, VkSwapchainKHR wanted, VkSemaphore semaphore, VkFence fence, uint32_t* index) {
    auto& chain = *find(wanted);
    auto& slot = chain.slots[chain.next];
    if (chain.generated != own.expected) { // Here, because no real image is acquired now.
        if (!own.expected) {
            drain();
            rest();
            generator::release();
        }
        chain.generated = own.expected;
        if (const auto result = reopenScreens(chain); result != VK_SUCCESS) return result;
    }
    if (const auto result = sotr::waitPoint(slot.copied); result != VK_SUCCESS) return result;
    // Without generation UE waits for the display where it would with a real swapchain, and on the same objects: its last
    // submit waits for the semaphore, and the copy in present() for that submit. Otherwise present() waits.
    if (!chain.generated) {
        generator::collect();
        if (const auto result = acquireScreen(chain, slot, semaphore, fence); result != VK_SUCCESS) return result;
    } else {
        VkSubmitInfo signal{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        signal.signalSemaphoreCount = semaphore ? 1 : 0;
        signal.pSignalSemaphores = &semaphore;
        {
            // Independent of UE's work, so it may overtake what is held.
            std::lock_guard lock(queueAccess());
            if (const auto result = sotr::submitPlain(queue, 1, &signal, VK_NULL_HANDLE); result != VK_SUCCESS) return result;
        }
        // UE waits for its fence at once. From the queue it would only come after everything submitted before, but the
        // image is free now.
        if (fence) {
            std::lock_guard lock(own.mutex);
            own.arrived.push_back(fence);
        }
    }
    *index = chain.next;
    chain.next = (chain.next + 1) % shown;
    return VK_SUCCESS;
}

VkResult submit(VkQueue queue, uint32_t count, const VkSubmitInfo* submits, VkFence fence) {
    std::unique_lock lock(own.mutex);
    const auto position = own.position++;
    auto& p = own.pending;
    if (own.active && p.busy) {
        const bool plain = count == 1 && !submits->pNext && !submits->waitSemaphoreCount && !submits->signalSemaphoreCount;
        while (p.busy && !lost() && (!own.held.empty() || !own.gate.passes(position, Clock::now(), p.due))) {
            if (plain) {
                own.held.push_back({queue, {submits->pCommandBuffers, submits->pCommandBuffers + submits->commandBufferCount}, fence, position});
                own.heldAny = true;
                return VK_SUCCESS;
            }
            // The end of the frame. Its present would have to wait for the same flips.
            const auto start = Clock::now();
            own.changed.wait(lock);
            waited(start);
        }
        if (lost()) return VK_ERROR_DEVICE_LOST;
    }
    return send(queue, count, submits, fence, position);
}

VkResult fenceStatus(VkDevice vk, VkFence fence) {
    {
        std::lock_guard lock(own.mutex);
        if (lost()) return VK_ERROR_DEVICE_LOST;
        if (std::ranges::find(own.arrived, fence) != own.arrived.end()) return VK_SUCCESS;
        if (std::ranges::any_of(own.held, [&](const Held& h) { return h.fence == fence; })) return VK_NOT_READY;
    }
    return vkGetFenceStatus(vk, fence);
}

VkResult waitFences(VkDevice vk, uint32_t count, const VkFence* fences, VkBool32 all, uint64_t timeout) {
    std::unique_lock lock(own.mutex);
    std::vector<VkFence> others;
    const auto arrived = [](VkFence fence) { return std::ranges::find(own.arrived, fence) != own.arrived.end(); };
    if (!lost() && std::any_of(fences, fences + count, arrived)) {
        if (!all) return VK_SUCCESS;
        std::remove_copy_if(fences, fences + count, std::back_inserter(others), arrived);
        if (others.empty()) return VK_SUCCESS;
        fences = others.data();
        count = uint32_t(others.size());
    }
    // Every flip is at most some milliseconds away, so there is no shorter way for a wait for any of them.
    const auto held = [&] {
        return !lost() && std::ranges::any_of(own.held, [&](const Held& h) { return std::find(fences, fences + count, h.fence) != fences + count; });
    };
    if (held()) {
        const auto start = Clock::now();
        const auto passed = [&] { return uint64_t(std::chrono::nanoseconds(Clock::now() - start).count()); };
        while (held() && passed() < timeout)
            own.changed.wait_for(lock, std::chrono::nanoseconds(std::min<uint64_t>(timeout - passed(), 1'000'000'000)));
        waited(start);
        if (held()) return VK_TIMEOUT;
        if (timeout != UINT64_MAX) timeout -= std::min(timeout, passed());
    }
    if (lost()) return VK_ERROR_DEVICE_LOST;
    lock.unlock();
    return vkWaitForFences(vk, count, fences, all, timeout);
}

void forgetFences(uint32_t count, const VkFence* fences) {
    std::lock_guard lock(own.mutex);
    if (own.arrived.empty()) return;
    std::erase_if(own.arrived, [&](VkFence fence) { return std::find(fences, fences + count, fence) != fences + count; });
}

VkResult present(VkQueue queue, const VkPresentInfoKHR* info) {
    auto& chain = *find(info->pSwapchains[0]);
    auto& screens = chain.screens;
    const auto index = info->pImageIndices[0];
    auto& slot = chain.slots[index];
    const auto done = [&](VkResult result) {
        if (info->pResults) *info->pResults = result;
        return result;
    };
    if (const auto result = join(); result != VK_SUCCESS) return done(failed("showing the last images", result));
    own.timer.next(own.gate);
    own.position = 0;
    const auto start = Clock::now();

    const bool early = std::exchange(slot.held, false); // By acquire(), with UE's semaphore.
    if (!early) {
        const auto result = acquireScreen(chain, slot, slot.acquired[0], VK_NULL_HANDLE);
        slot.held = false;
        if (result != VK_SUCCESS) return done(result);
    }
    std::array<uint32_t, most + 1> screen{slot.screen};

    // The generated ones may use what is left. Without a free image the display is behind, and a wait only makes that worse.
    auto turn = generator::take(chain.asked.imageExtent, chain.asked.imageFormat);
    turn.any = turn.any && chain.generated; // The switch comes a frame later than the request.
    turn.images = std::min(turn.images, chain.generated);
    uint32_t extra = 0;
    std::array<generator::Screen, most> targets{};
    while (extra < turn.images && usable(vkAcquireNextImageKHR(device().device, screens.chain, 20'000'000, slot.acquired[1 + extra],
                                                               VK_NULL_HANDLE, &screen[1 + extra]))) {
        targets[extra] = {screens.images[screen[1 + extra]], screens.size};
        ++extra;
    }
    own.blocked += Clock::now() - start;

    const auto copyTo = [&](uint32_t to) { return screens.copies[index * screens.images.size() + to]; };
    std::array<VkCommandBuffer, most + 1> commands{copyTo(screen[0])};
    uint32_t count = 1;
    if (turn.any) {
        const VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        if (vkBeginCommandBuffer(slot.generation, &begin) == VK_SUCCESS && generator::record(slot.generation, slot.image, {targets.data(), extra}) &&
            vkEndCommandBuffer(slot.generation) == VK_SUCCESS) {
            commands[count++] = slot.generation;
        } else {
            // Those images are ours already, so they show the rendered picture.
            for (uint32_t i = 1; i <= extra; ++i) commands[count++] = copyTo(screen[i]);
        }
    }

    chain.waits.assign(info->pWaitSemaphores, info->pWaitSemaphores + info->waitSemaphoreCount);
    chain.waits.insert(chain.waits.end(), slot.acquired.begin() + early, slot.acquired.begin() + 1 + extra);
    chain.stages.assign(chain.waits.size(), VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    std::array<VkSemaphore, most + 1> ready{};
    for (uint32_t i = 0; i <= extra; ++i) ready[i] = screens.ready[screen[i]];
    const VkSubmitInfo work{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, uint32_t(chain.waits.size()), chain.waits.data(), chain.stages.data(),
                            count, commands.data(), extra + 1, ready.data()};
    VkResult result;
    {
        std::lock_guard lock(queueAccess());
        result = sotr::submitPoint(queue, &work, VK_NULL_HANDLE);
    }
    if (result != VK_SUCCESS) return done(failed("copying the picture", result));
    slot.copied = sotr::lastPoint();
    ++own.real;
    own.generated += extra;
    own.missed += turn.images - extra;

    if (extra) {
        if (!own.worker.joinable()) {
            if (!own.timer.open()) std::fprintf(stderr, "[Gravel] Frame generation: no timestamps, flips may come late\n");
            own.worker = std::jthread(showImages);
        }
        if (!std::exchange(own.active, true))
            std::fprintf(stderr, "[Gravel] Frame generation on: %u of %u images, display %d Hz\n", extra, extra + 1, chain.hz);
        latency::blocked(std::exchange(own.blocked, {}));
        std::lock_guard lock(own.mutex);
        auto& p = own.pending;
        std::rotate(screen.begin(), screen.begin() + 1, screen.begin() + 1 + extra);
        std::rotate(ready.begin(), ready.begin() + 1, ready.begin() + 1 + extra);
        const auto& c = own.cadence;
        const auto now = Clock::now();
        const auto finished = std::max(now, c.ready + int(extra + 1) * c.spacing); // As long after the last one as that took.
        p = {queue, screens.chain, screen, ready, extra, chain.hz, slot.copied, std::max(finished, c.real + c.spacing), true};
        own.gate.frame();
        own.gate.idle(finished);
        own.changed.notify_all();
        return done(VK_SUCCESS);
    }

    if (turn.any) own.cadence.ready = Clock::now(), own.cadence.real = {}; // A cut. The next pair starts a new rhythm.
    else rest();
    own.blocked = {};
    const VkPresentInfoKHR flip{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR, nullptr, 1, ready.data(), 1, &screens.chain, screen.data(), nullptr};
    {
        std::lock_guard lock(queueAccess());
        result = vkQueuePresentKHR(queue, &flip);
    }
    // The next present replaces the swapchain. UE 4.17 would take either as fatal.
    if (result == VK_ERROR_OUT_OF_DATE_KHR || result == VK_SUBOPTIMAL_KHR) result = VK_SUCCESS;
    return done(result);
}

void destroy(VkSwapchainKHR wanted) {
    const auto it = std::ranges::find_if(chains, [&](auto& chain) { return handle(*chain) == wanted; });
    if (it == chains.end()) return;
    drain();
    rest();
    if (own.generated)
        std::fprintf(stderr, "[Gravel] Frame generation: %llu rendered, %llu generated, %llu without a free image\n",
                     own.real, own.generated, own.missed);
    close(**it);
    chains.erase(it);
}

void close() {
    own.worker = {};
    own.timer.close();
    own.arrived.clear();
    generator::close();
    own.result = VK_SUCCESS;
}

bool owns(VkImage image) {
    for (const auto& chain : chains)
        for (const auto& slot : chain->slots)
            if (slot.image == image) return true;
    return false;
}

void expect(uint32_t generated) { own.expected = std::min(generated, most); }

bool withoutInterface(VkCommandBuffer cb, const Prepared& in, const Picture& back, uint32_t generated) {
    return generator::keep(cb, in, back, generated);
}
} // namespace gravel::presenter
