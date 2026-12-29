#include <atomic>
#include <chrono>
#include <dirent.h>
#include <mutex>
#include <sys/stat.h>
#include <thread>
#include <unordered_map>

// The offline shaders retain D3D clip-space Y. Keep the framebuffer rectangle
// fixed while mapping +Y to its top, including nonzero viewport origins.
static VkViewport clipViewport(VkViewport viewport) {
  if (viewport.height > 0) {
    viewport.y += viewport.height;
    viewport.height = -viewport.height;
  }
  return viewport;
}

static void WIN win_vkCmdSetViewport(VkCommandBuffer cmd, uint32_t first, uint32_t count,
    const VkViewport* viewports) {
  for (uint32_t i = 0; i < count; ++i) {
    const auto viewport = clipViewport(viewports[i]);
    vkCmdSetViewport(cmd, first + i, 1, &viewport);
  }
}

// UE4.17 clears every WSI image on enumeration, before ownership. Its actual
// present path discards that clear with UNDEFINED followed by a full copy.
static std::mutex imageMutex;
static std::unordered_map<VkImage, VkSwapchainKHR> unacquired;
struct Swapchain {
  VkExtent2D extent;
  std::vector<VkImage> images;
};
static std::unordered_map<VkSwapchainKHR, Swapchain> swapchains;
static std::unordered_map<VkImage, bool> pendingUploads;
static std::atomic<bool> hasUnacquired, hasUploads;

// The driver's functions, or those of gravel-enhance.so in their place, see frame.inc.
static struct {
  PFN_vkCreateSwapchainKHR create = vkCreateSwapchainKHR;
  PFN_vkGetSwapchainImagesKHR images = vkGetSwapchainImagesKHR;
  PFN_vkDestroySwapchainKHR destroy = vkDestroySwapchainKHR;
  PFN_vkAcquireNextImageKHR acquire = vkAcquireNextImageKHR;
  PFN_vkQueuePresentKHR present = vkQueuePresentKHR;
  PFN_vkQueueSubmit submit = vkQueueSubmit;
  PFN_vkWaitForFences wait = vkWaitForFences;
} wsi;

static VkResult WIN win_vkCreateSwapchainKHR(VkDevice device, const VkSwapchainCreateInfoKHR* info,
    const VkAllocationCallbacks* allocator, VkSwapchainKHR* chain) {
  requireDefaultAllocator(allocator);
  VkResult result = wsi.create(device, info, nullptr, chain);
  if (result == VK_SUCCESS && info->imageFormat == VK_FORMAT_B8G8R8A8_UNORM) {
    std::lock_guard lock(imageMutex);
    swapchains[*chain].extent = info->imageExtent;
  }
  return result;
}

static VkResult WIN win_vkGetSwapchainImagesKHR(VkDevice device, VkSwapchainKHR chain,
    uint32_t* count, VkImage* images) {
  VkResult result = wsi.images(device, chain, count, images);
  if (images && (result == VK_SUCCESS || result == VK_INCOMPLETE)) {
    std::lock_guard lock(imageMutex);
    auto it = swapchains.find(chain);
    if (it != swapchains.end() && result == VK_SUCCESS)
      it->second.images.assign(images, images + *count);
    for (uint32_t i = 0; i < *count; ++i) unacquired.emplace(images[i], chain);
    hasUnacquired = !unacquired.empty();
  }
  return result;
}

static void finishInitialization(VkSwapchainKHR chain) {
  if (!hasUnacquired) return;
  std::lock_guard lock(imageMutex);
  for (auto it = unacquired.begin(); it != unacquired.end();) {
    if (it->second == chain) it = unacquired.erase(it);
    else ++it;
  }
  hasUnacquired = !unacquired.empty();
}

static bool initializing(VkImage image) {
  if (!hasUnacquired) return false;
  std::lock_guard lock(imageMutex);
  return unacquired.count(image) != 0;
}

static void WIN win_vkDestroySwapchainKHR(VkDevice device, VkSwapchainKHR chain,
    const VkAllocationCallbacks* allocator) {
  requireDefaultAllocator(allocator);
  finishInitialization(chain);
  {
    std::lock_guard lock(imageMutex);
    swapchains.erase(chain);
  }
  wsi.destroy(device, chain, nullptr);
}

static thread_local VkCommandBuffer fallbackClear;
static void finishFallbackClear(VkCommandBuffer cmd, VkImageMemoryBarrier& b, VkPipelineStageFlags& dst) {
  if (cmd != fallbackClear || b.image != fallbackImage || !fullParticleBarrier(b) ||
      b.oldLayout != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL || b.newLayout != VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL ||
      b.srcAccessMask != VK_ACCESS_TRANSFER_WRITE_BIT ||
      b.dstAccessMask != (VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT)) return;
  b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
  b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  dst |= VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
  fallbackClear = VK_NULL_HANDLE;
  fallbackImage = VK_NULL_HANDLE;
}

static void WIN win_vkCmdClearColorImage(VkCommandBuffer cmd, VkImage image, VkImageLayout layout,
    const VkClearColorValue* color, uint32_t count, const VkImageSubresourceRange* ranges) {
  if (layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL && initializing(image)) return;
  vkCmdClearColorImage(cmd, image, layout, color, count, ranges);
  if (layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL && image == fallbackImage && count == 1 &&
      !color->uint32[0] && !color->uint32[1] && !color->uint32[2] && !color->uint32[3])
    fallbackClear = cmd;
}

// The movie player can draw a newly allocated dynamic BGRA texture before
// decoding its first frame. Only bound, not-yet-transitioned uploads need a clear.
static bool dynamicTexture(const VkImageCreateInfo& info) {
  return info.format == VK_FORMAT_B8G8R8A8_UNORM && info.imageType == VK_IMAGE_TYPE_2D &&
      info.mipLevels == 1 && info.arrayLayers == 1 && !info.flags &&
      info.initialLayout == VK_IMAGE_LAYOUT_UNDEFINED &&
      info.usage == (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
}

static void forgetUpload(VkImage image) {
  if (!hasUploads) return;
  std::lock_guard lock(imageMutex);
  if (pendingUploads.erase(image) && pendingUploads.empty()) hasUploads = false;
}

static VkResult WIN win_vkBindImageMemory(VkDevice device, VkImage image, VkDeviceMemory memory,
    VkDeviceSize offset) {
  VkResult result = vkBindImageMemory(device, image, memory, offset);
  if (result == VK_SUCCESS && hasUploads) {
    std::lock_guard lock(imageMutex);
    auto it = pendingUploads.find(image);
    if (it != pendingUploads.end()) it->second = true;
  }
  return result;
}

static void initializeUploads(VkCommandBuffer cmd) {
  if (!hasUploads) return;
  std::lock_guard lock(imageMutex);
  for (auto it = pendingUploads.begin(); it != pendingUploads.end();) {
    if (!it->second) { ++it; continue; }
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = it->first;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &b);
    VkClearColorValue clear{};
    vkCmdClearColorImage(cmd, b.image, b.newLayout, &clear, 1, &b.subresourceRange);
    b.oldLayout = b.newLayout;
    b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    b.srcAccessMask = b.dstAccessMask;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &b);
    it = pendingUploads.erase(it);
  }
  hasUploads = !pendingUploads.empty();
}

// Slate ends in shader-read layout. UE's presentation copy assumes color
// attachment layout on both sides. Match only that same-command-buffer pair.
struct PresentCopy {
  VkCommandBuffer cmd{};
  VkImage source{};
  bool acquired{}, copying{};
  VkImage destination{};
  VkExtent2D extent{};

  bool needsBlit(VkCommandBuffer current, VkImage src, VkImage dst, const VkImageCopy& r) const {
    return copying && cmd == current && source == src && destination == dst &&
        (r.extent.width != extent.width || r.extent.height != extent.height) &&
        !r.srcOffset.x && !r.srcOffset.y && !r.srcOffset.z &&
        !r.dstOffset.x && !r.dstOffset.y && !r.dstOffset.z && r.extent.depth == 1;
  }

  void transition(VkCommandBuffer current, VkImageMemoryBarrier& b) {
    if (b.oldLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL &&
        b.newLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
      *this = {current, b.image};
    } else if (cmd == current && source == b.image) {
      if (acquired && !copying && b.oldLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL &&
          b.newLayout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
        b.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b.srcAccessMask |= VK_ACCESS_SHADER_READ_BIT;
        copying = true;
      } else {
        if (copying && b.oldLayout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL &&
            b.newLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) {
          b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
          b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        }
        *this = {};
      }
    }
  }
};
static thread_local PresentCopy presentCopy;
static thread_local VkCommandBuffer renderPass;
// UE calls its post-translucency weather event before ending the scene pass.
// If it has drawn already, composite rain only after restoring depth/stencil.
static thread_local struct {
  VkCommandBuffer cmd;
  weather::Targets scene;
  WeatherPush push;
  float seconds;
} pendingRain;
// The light pass prepares the next shadow mask or volume targets after its last draw.
static thread_local std::vector<VkImageMemoryBarrier> nextTargets;
static constexpr VkPipelineStageFlags targetSource = VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT |
    VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
static constexpr VkPipelineStageFlags targetDestination = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
// Gravel can record setup transitions inside an otherwise empty LOAD pass.
// Defer its begin until the first attachment operation, keeping setup outside.
static thread_local VkRenderPassBeginInfo pendingPass;
static thread_local VkClearValue pendingClear;
static bool beginPendingPass(VkCommandBuffer cmd, bool ending = false) {
  if (cmd == renderPass && pendingPass.renderPass) {
    // A trail snapshot is legal only before the first native attachment operation.
    if (raceSample.phase == RaceSample::DrawFB) raceSample = {};
    boundDepth.begin(cmd, &pendingPass);
    particlePass.begin(cmd, pendingPass);
    if (auto image = blurPass.consume(cmd, pendingPass))
      BlurPass::sampleColor(cmd, image, nextTargets);
    if (auto image = lightShaft.consume(cmd, pendingPass))
      BlurPass::sampleColor(cmd, image, nextTargets);
    // Only End can prove the deferred pass had no attachment operations.
    const bool skip = ending && !pendingPass.clearValueCount && !boundDepth.cmd &&
        replaceEmptyPass(cmd, pendingPass.renderPass);
    if (!skip) vkCmdBeginRenderPass(cmd, &pendingPass, VK_SUBPASS_CONTENTS_INLINE);
    pendingPass.renderPass = VK_NULL_HANDLE;
    return !skip;
  }
  return true;
}

// WSI can wait forever for an image after a failed submit on Gravel's only device.
static std::atomic<VkResult> submitFailure{VK_SUCCESS};

static void resetSubmitStatus() {
  submitFailure.store(VK_SUCCESS, std::memory_order_relaxed);
}

static VkResult submitStatus(VkResult status) {
  if (status == VK_ERROR_DEVICE_LOST) submitFailure.store(status, std::memory_order_relaxed);
  return status;
}

static VkResult WIN win_vkAcquireNextImageKHR(VkDevice device, VkSwapchainKHR chain, uint64_t timeout,
    VkSemaphore semaphore, VkFence fence, uint32_t* index) {
  const auto failure = submitFailure.load(std::memory_order_relaxed);
  if (failure != VK_SUCCESS) return failure;
  auto result = wsi.acquire(device, chain, timeout, semaphore, fence, index);
  if (result == VK_SUCCESS || result == VK_SUBOPTIMAL_KHR) {
    finishInitialization(chain);
    presentCopy.acquired = true;
    std::lock_guard lock(imageMutex);
    auto it = swapchains.find(chain);
    if (it != swapchains.end() && *index < it->second.images.size()) {
      presentCopy.destination = it->second.images[*index];
      presentCopy.extent = it->second.extent;
    }
  }
  return result;
}

// UE 4.17 treats SUBOPTIMAL on present as a fatal error. RADV has already
// presented the image; eON recreates the chain when the window settles.
static constexpr VkResult presentStatus(VkResult status) {
  return status == VK_SUBOPTIMAL_KHR ? VK_SUCCESS : status;
}

// The career intro is a 30 Hz Theora film. Other 1920x1088 streams can be
// in-world screens, so require both a fresh upload and the actual open film.
static std::atomic<bool> movieUpload;
static struct stat introMovie;

// The launcher starts in the private game root. UE later changes to Binaries/Win64.
static bool identifyIntro() {
  return stat("gravel/Content/Movies/TV_SHOW_INTRO.mp4", &introMovie) == 0;
}

struct IntroPacing {
  using Clock = std::chrono::steady_clock;
  static constexpr auto period = std::chrono::nanoseconds(1000000000 / 30);
  Clock::time_point next{}, retry{}, lastUpload{};
  int fd = -1;

  bool matches(int candidate) const {
    struct stat file;
    return fstat(candidate, &file) == 0 && file.st_dev == introMovie.st_dev && file.st_ino == introMovie.st_ino;
  }

  bool playing(Clock::time_point now) {
    if (fd >= 0 && matches(fd)) return true;
    fd = -1;
    if (now < retry) return false;
    retry = now + std::chrono::seconds(1);
    if (!introMovie.st_ino) return false;
    DIR* files = opendir("/proc/self/fd");
    if (!files) return false;
    while (auto* entry = readdir(files)) {
      if (entry->d_name[0] == '.') continue;
      int candidate = std::atoi(entry->d_name);
      if (matches(candidate)) {
        fd = candidate;
        break;
      }
    }
    closedir(files);
    return fd >= 0;
  }

  Clock::time_point deadline(Clock::time_point now, bool uploaded) {
    if (uploaded) lastUpload = now;
    // Repeated frames need pacing too. Never carry a stale upload into gameplay.
    if (now - lastUpload >= 3 * period || !playing(now)) {
      fd = -1;
      next = {};
      return {};
    }
    if (now > next + period) next = now;
    return std::exchange(next, next + period);
  }
};

static bool filmPlaying;  // As of the last present.

static VkResult WIN win_vkQueuePresentKHR(VkQueue queue, const VkPresentInfoKHR* info) {
  auto status = submitStatus(presentStatus(wsi.present(queue, info)));
  constantRing.present(queue, wsi);
  static thread_local IntroPacing intro;
  bool uploaded = movieUpload.load(std::memory_order_relaxed) && movieUpload.exchange(false);
  if (status == VK_SUCCESS && (uploaded || intro.fd >= 0)) {
    auto now = IntroPacing::Clock::now();
    auto due = intro.deadline(now, uploaded);
    if (due > now) std::this_thread::sleep_until(due);
  }
  filmPlaying = intro.fd >= 0;
  return status;
}

static bool copyStreamedMips(VkCommandBuffer, VkImage, VkImage, uint32_t, const VkImageCopy*);

// eON's decorated render size can differ from the X11 client area after
// the intro. Scale the whole frame instead of copying beyond the WSI image.
static void WIN win_vkCmdCopyImage(VkCommandBuffer cmd, VkImage src, VkImageLayout srcLayout,
    VkImage dst, VkImageLayout dstLayout, uint32_t count, const VkImageCopy* regions) {
  if (count == 1 && presentCopy.needsBlit(cmd, src, dst, regions[0])) {
    VkImageBlit blit{};
    blit.srcSubresource = regions->srcSubresource;
    blit.dstSubresource = regions->dstSubresource;
    blit.srcOffsets[1] = {int32_t(regions->extent.width), int32_t(regions->extent.height), 1};
    blit.dstOffsets[1] = {int32_t(presentCopy.extent.width), int32_t(presentCopy.extent.height), 1};
    vkCmdBlitImage(cmd, src, srcLayout, dst, dstLayout, 1, &blit, VK_FILTER_LINEAR);
    return;
  }
  if (count > 1 && srcLayout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL &&
      dstLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL && copyStreamedMips(cmd, src, dst, count, regions))
    return;
  vkCmdCopyImage(cmd, src, srcLayout, dst, dstLayout, count, regions);
}

// The recording thread can see the next begin without having seen the
// previous end (particle substeps). Setup belongs before that first LOAD.
static void flushTargets(VkCommandBuffer cmd) {
  if (nextTargets.empty()) return;
  for (auto& target : nextTargets) fixScratchBarrier(target);
  vkCmdPipelineBarrier(cmd, targetSource, targetDestination, 0, 0, nullptr, 0, nullptr,
                       uint32_t(nextTargets.size()), nextTargets.data());
  nextTargets.clear();
}

static void WIN win_vkCmdBeginRenderPass(VkCommandBuffer cmd, const VkRenderPassBeginInfo* info,
    VkSubpassContents contents) {
  presentCopy = {};
  initializeUploads(cmd);
  const bool defer = !info->pNext && contents == VK_SUBPASS_CONTENTS_INLINE &&
      (!info->clearValueCount || deferDepthClear(*info));
  raceSample.pass(cmd, *info, defer);
  if (cmd == renderPass) flushTargets(cmd);
  if (defer) {
    pendingPass = *info;
    pendingPass.pClearValues = nullptr;
    if (info->clearValueCount) {
      // The distortion pass clears color before UE binds its sampled depth.
      pendingClear = *info->pClearValues;
      pendingPass.pClearValues = &pendingClear;
    }
  } else {
    blurPass = {};
    vkCmdBeginRenderPass(cmd, info, contents);
  }
  renderPass = cmd;
}

static void WIN win_vkCmdEndRenderPass(VkCommandBuffer cmd) {
  if (beginPendingPass(cmd, true)) vkCmdEndRenderPass(cmd);
  raceSample.end(cmd);
  lightShaft = {};
  boundDepth.finish(cmd);
  renderPass = VK_NULL_HANDLE;
  if (pendingRain.cmd == cmd) {
    auto result = weather::precipitation(skyDevice, cmd, pendingRain.scene, pendingRain.push, pendingRain.seconds);
    if (result != VK_SUCCESS) {
      fprintf(stderr, "[Gravel] Precipitation recording failed: %d\n", result);
      std::_Exit(1);
    }
    pendingRain.cmd = VK_NULL_HANDLE;
  }
  particlePass.finish(nextTargets);
  flushTargets(cmd);
}

static void WIN win_vkCmdPipelineBarrier(VkCommandBuffer cmd, VkPipelineStageFlags src,
    VkPipelineStageFlags dst, VkDependencyFlags flags, uint32_t memoryCount,
    const VkMemoryBarrier* memory, uint32_t bufferCount, const VkBufferMemoryBarrier* buffers,
    uint32_t count, const VkImageMemoryBarrier* images) {
  raceSample.barrier(cmd, count, images);
  if (count == 1 && !flags && !memoryCount && !bufferCount && scratchMipTransition(images[0])) return;
  if (hasPendingCubes)
    for (uint32_t i = 0; i < count; ++i)
      initializeCubeTail(cmd, images[i], count == 1 && cmd != renderPass && !flags && !memoryCount && !bufferCount);
  VkImageMemoryBarrier local[4];
  std::vector<VkImageMemoryBarrier> overflow;
  auto* fixed = local;
  if (count && cmd == renderPass && !pendingPass.renderPass && !memoryCount && !bufferCount && !flags) {
    constexpr auto reads = VK_ACCESS_INPUT_ATTACHMENT_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
    // The already-sampled reflection and light textures have no intervening writes.
    if (barrierStages(src, reads, true) == VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT &&
        std::all_of(images, images + count, [](const auto& b) {
          return !b.pNext && b.oldLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL &&
                 b.newLayout == b.oldLayout && b.srcAccessMask == reads && b.dstAccessMask == reads &&
                 b.srcQueueFamilyIndex == b.dstQueueFamilyIndex;
        })) return;
    const auto& b = images[0];
    // UE prepares the next light-shaft target during a different texture's
    // clear pass. Preserve the write dependency, but emit it outside the pass.
    const bool nextColor = count == 1 && b.oldLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL &&
        b.newLayout == b.oldLayout && b.srcAccessMask == VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT &&
        b.dstAccessMask == b.srcAccessMask && fullParticleBarrier(b) &&
        barrierStages(src, b.srcAccessMask, true) == VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT &&
        barrierStages(dst, b.dstAccessMask, false) == targetDestination;
    if (nextColor || (count == 1 && nextScratchTarget(b))) {
      auto& target = nextTargets.emplace_back(b);
      if (nextColor) target.dstAccessMask |= VK_ACCESS_COLOR_ATTACHMENT_READ_BIT;
      return;
    }
    if (count == 1 && src == VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT &&
        barrierStages(dst, b.dstAccessMask, false) == targetDestination && particlePass.defer(b, nextTargets))
      return;
    if (count == 1 && barrierStages(src, reads, true) == targetSource &&
        barrierStages(dst, b.dstAccessMask, false) == targetDestination &&
        !b.pNext && b.oldLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL &&
        b.newLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL && b.srcAccessMask == reads &&
        b.dstAccessMask == VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT && b.srcQueueFamilyIndex == b.dstQueueFamilyIndex) {
      blurPass.barrier(cmd, count, images);
      nextTargets.push_back(b);
      return;
    }
  }
  if (count == 1) {
    const auto& b = images[0];
    if (((b.oldLayout == VK_IMAGE_LAYOUT_UNDEFINED && b.newLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) ||
         (b.oldLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL && b.newLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)) &&
        initializing(b.image))
      return;
    local[0] = b;
    if (fallbackClear) finishFallbackClear(cmd, local[0], dst);
    if (cmd != renderPass && !flags && !memoryCount && !bufferCount)
      captureBarrier(local[0], src, dst);
    presentCopy.transition(cmd, local[0]);
  } else if (count) {
    if (count > std::size(local)) {
      overflow.resize(count);
      fixed = overflow.data();
    }
    std::copy_n(images, count, fixed);
  }
  computeBarriers(fixed, count, src, dst);
  if (count) images = fixed;
  for (uint32_t i = 0; i < count; ++i) {
    const auto prior = fixed[i].oldLayout;
    fixScratchBarrier(fixed[i]);
    if (fixed[i].oldLayout != prior && fixed[i].oldLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
      src |= VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    if (images[i].subresourceRange.aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT) {
      std::lock_guard lock(depthMutex);
      auto it = depthLayouts.find(images[i].image);
      if (it != depthLayouts.end()) it->second = images[i].newLayout;
    }
    // Both upload registries contain only single-mip, single-layer color images.
    const auto& range = images[i].subresourceRange;
    if ((range.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) && !range.baseMipLevel && !range.baseArrayLayer) {
      observeParticleBarrier(images[i]);
      forgetUpload(images[i].image);
    }
    src = barrierStages(src, images[i].srcAccessMask, true);
    dst = barrierStages(dst, images[i].dstAccessMask, false);
  }
  // A suppressed read-to-read dependency does not interrupt a blur sequence.
  blurPass.barrier(cmd, count, images);
  vkCmdPipelineBarrier(cmd, src, dst, flags, memoryCount, memory, bufferCount, buffers, count, images);
  if (skyDevice && count && !renderPass) {
    if (skyCommands.cmd != cmd) skyCommands = {cmd};
    for (uint32_t i = 0; i < count; ++i) {
      const auto& b = images[i];
      if (b.newLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) skyCommands.color = b.image;
      if (b.newLayout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL) skyCommands.depth = b.image;
    }
  }
}

static VkResult WIN win_vkQueueSubmit(VkQueue queue, uint32_t count, const VkSubmitInfo* submits, VkFence fence) {
  // The first use of an acquired image is a transfer, not bottom-of-pipe.
  VkSubmitInfo copy;
  VkPipelineStageFlags wait = VK_PIPELINE_STAGE_TRANSFER_BIT;
  if (count == 1 && submits[0].waitSemaphoreCount == 1 &&
      *submits[0].pWaitDstStageMask == VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT) {
    copy = submits[0];
    copy.pWaitDstStageMask = &wait;
    submits = &copy;
  }
  const auto status = submitStatus(wsi.submit(queue, count, submits, fence));
  if (status == VK_SUCCESS) constantRing.submitting(queue, count, submits, wsi);
  return status;
}
