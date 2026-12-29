// Reflections, distortion masks and decals sample depth while writing stencil. UE's
// original render pass uses a writable layout for both aspects.
static constexpr auto depthAttachment = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
static constexpr auto depthRead = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
static constexpr auto depthMixed = VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL;
static std::mutex depthMutex;
struct MixedPass {
  VkRenderPass pass;
  bool samplesLater;
  bool deferClear;
};
static std::unordered_map<VkRenderPass, MixedPass> mixedPasses;
static std::unordered_map<VkRenderPass, VkSubpassDependency> emptyPassDependencies;
static std::unordered_map<VkFramebuffer, VkImage> framebufferDepth;
static std::unordered_map<VkImage, VkImageLayout> depthLayouts;

// Only untouched LOAD/STORE passes with no layout or subpass work can be skipped.
static bool emptyLoadStore(const VkRenderPassCreateInfo& info) {
  if (info.pNext || info.flags || info.dependencyCount || info.subpassCount != 1 || !info.attachmentCount)
    return false;
  const auto& sub = info.pSubpasses[0];
  if (sub.flags || sub.pipelineBindPoint != VK_PIPELINE_BIND_POINT_GRAPHICS || sub.inputAttachmentCount ||
      sub.pResolveAttachments || sub.preserveAttachmentCount ||
      sub.colorAttachmentCount + (sub.pDepthStencilAttachment != nullptr) != info.attachmentCount)
    return false;
  for (uint32_t i = 0; i < info.attachmentCount; ++i) {
    const bool depth = i == sub.colorAttachmentCount;
    const auto& ref = depth ? *sub.pDepthStencilAttachment : sub.pColorAttachments[i];
    const auto& a = info.pAttachments[i];
    if (ref.attachment != i || ref.layout != (depth ? depthAttachment : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) ||
        a.flags || a.samples != VK_SAMPLE_COUNT_1_BIT || a.initialLayout != ref.layout || a.finalLayout != ref.layout ||
        a.loadOp != VK_ATTACHMENT_LOAD_OP_LOAD || a.storeOp != VK_ATTACHMENT_STORE_OP_STORE)
      return false;
    if (depth && a.format != VK_FORMAT_D16_UNORM &&
        (a.format != VK_FORMAT_D32_SFLOAT_S8_UINT || a.stencilLoadOp != VK_ATTACHMENT_LOAD_OP_LOAD ||
         a.stencilStoreOp != VK_ATTACHMENT_STORE_OP_STORE))
      return false;
  }
  return true;
}

static bool replaceEmptyPass(VkCommandBuffer cmd, VkRenderPass pass) {
  VkSubpassDependency dep;
  {
    std::lock_guard lock(depthMutex);
    auto it = emptyPassDependencies.find(pass);
    if (it == emptyPassDependencies.end()) return false;
    dep = it->second;
  }
  // Keep the external STORE -> LOAD dependency without opening the framebuffer.
  VkMemoryBarrier memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, dep.srcAccessMask, dep.dstAccessMask};
  vkCmdPipelineBarrier(cmd, dep.srcStageMask, dep.dstStageMask, dep.dependencyFlags,
                       1, &memory, 0, nullptr, 0, nullptr);
  return true;
}

static bool canSampleDepth(const VkRenderPassCreateInfo& info) {
  if ((info.attachmentCount != 2 && info.attachmentCount != 5) || info.subpassCount != 1 || info.dependencyCount)
    return false;
  const auto& sub = info.pSubpasses[0];
  const auto index = info.attachmentCount - 1;
  if (sub.colorAttachmentCount != index) return false;
  const auto& depth = info.pAttachments[index];
  if (index == 4) {
    // Decals can start with a stencil-only draw before the first depth sample.
    constexpr VkFormat formats[] = {VK_FORMAT_B10G11R11_UFLOAT_PACK32, VK_FORMAT_A2B10G10R10_UNORM_PACK32,
                                    VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_B8G8R8A8_SRGB};
    if (sub.inputAttachmentCount || sub.pResolveAttachments || depth.samples != VK_SAMPLE_COUNT_1_BIT ||
        depth.storeOp != VK_ATTACHMENT_STORE_OP_STORE) return false;
    for (uint32_t i = 0; i < index; ++i) {
      const auto& color = info.pAttachments[i];
      if (sub.pColorAttachments[i].attachment != i || color.format != formats[i] ||
          color.samples != VK_SAMPLE_COUNT_1_BIT || color.loadOp != VK_ATTACHMENT_LOAD_OP_LOAD ||
          color.storeOp != VK_ATTACHMENT_STORE_OP_STORE) return false;
    }
  }
  return sub.pDepthStencilAttachment && sub.pDepthStencilAttachment->attachment == index &&
      sub.pDepthStencilAttachment->layout == depthAttachment &&
      depth.format == VK_FORMAT_D32_SFLOAT_S8_UINT && depth.initialLayout == depthAttachment &&
      depth.finalLayout == depthAttachment && depth.loadOp == VK_ATTACHMENT_LOAD_OP_LOAD &&
      depth.stencilLoadOp == VK_ATTACHMENT_LOAD_OP_LOAD && depth.stencilStoreOp == VK_ATTACHMENT_STORE_OP_STORE;
}

static VkResult WIN win_vkCreateRenderPass(VkDevice device, const VkRenderPassCreateInfo* info,
    const VkAllocationCallbacks* allocator, VkRenderPass* pass) {
  requireDefaultAllocator(allocator);
  auto local = *info;
  // UE reopens shadow and G-buffer attachments with LOAD and no barrier.
  // Unchanged layouts don't order a previous STORE against the next LOAD.
  VkSubpassDependency dependency{};
  if (info->subpassCount == 1 && !info->dependencyCount && info->attachmentCount) {
    const auto& sub = info->pSubpasses[0];
    dependency.srcSubpass = VK_SUBPASS_EXTERNAL;
    dependency.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
    if (sub.colorAttachmentCount) {
      dependency.srcStageMask |= VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
      dependency.srcAccessMask |= VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
      dependency.dstAccessMask |= VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    }
    if (sub.pDepthStencilAttachment && sub.pDepthStencilAttachment->attachment != VK_ATTACHMENT_UNUSED) {
      dependency.srcStageMask |= VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
      dependency.srcAccessMask |= VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
      dependency.dstAccessMask |= VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    }
    if (dependency.srcStageMask) {
      dependency.dstStageMask = dependency.srcStageMask;
      local.dependencyCount = 1;
      local.pDependencies = &dependency;
    }
  }
  auto result = vkCreateRenderPass(device, &local, nullptr, pass);
  if (result != VK_SUCCESS) return result;
  if (emptyLoadStore(*info)) {
    std::lock_guard lock(depthMutex);
    emptyPassDependencies.emplace(*pass, dependency);
  }
  if (!canSampleDepth(*info)) return result;
  VkAttachmentDescription attachments[5];
  std::copy_n(info->pAttachments, info->attachmentCount, attachments);
  auto sub = info->pSubpasses[0];
  const auto index = sub.pDepthStencilAttachment->attachment;
  attachments[index].initialLayout = attachments[index].finalLayout = depthMixed;
  attachments[index].storeOp = VK_ATTACHMENT_STORE_OP_NONE;
  VkAttachmentReference ref{index, depthMixed};
  sub.pDepthStencilAttachment = &ref;
  local.pSubpasses = &sub;
  local.pAttachments = attachments;
  VkRenderPass mixed;
  result = vkCreateRenderPass(device, &local, nullptr, &mixed);
  if (result != VK_SUCCESS) {
    {
      std::lock_guard lock(depthMutex);
      emptyPassDependencies.erase(*pass);
    }
    vkDestroyRenderPass(device, *pass, nullptr);
    *pass = VK_NULL_HANDLE;
    return result;
  }
  std::lock_guard lock(depthMutex);
  const auto& color = attachments[0];
  const auto& depth = info->pAttachments[index];
  const bool storedPair = color.samples == VK_SAMPLE_COUNT_1_BIT && depth.samples == VK_SAMPLE_COUNT_1_BIT &&
      color.storeOp == VK_ATTACHMENT_STORE_OP_STORE && depth.storeOp == VK_ATTACHMENT_STORE_OP_STORE &&
      sub.pColorAttachments[0].attachment == 0 && !sub.inputAttachmentCount && !sub.pResolveAttachments;
  const bool samplesLater = storedPair && color.loadOp == VK_ATTACHMENT_LOAD_OP_LOAD &&
      (color.format == VK_FORMAT_B8G8R8A8_UNORM || color.format == VK_FORMAT_R16G16B16A16_SFLOAT ||
       color.format == VK_FORMAT_B10G11R11_UFLOAT_PACK32);
  const bool deferClear = storedPair && color.format == VK_FORMAT_B8G8R8A8_UNORM &&
      color.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR;
  mixedPasses.emplace(*pass, MixedPass{mixed, samplesLater, deferClear});
  return VK_SUCCESS;
}

// Distortion clears color before binding its first draw. Wait for the actual
// depth descriptor; an empty clear pass still uses the original layout.
static bool deferDepthClear(const VkRenderPassBeginInfo& info) {
  if (info.clearValueCount != 1) return false;
  std::lock_guard lock(depthMutex);
  auto it = mixedPasses.find(info.renderPass);
  return it != mixedPasses.end() && it->second.deferClear && framebufferDepth.count(info.framebuffer);
}

static void WIN win_vkDestroyRenderPass(VkDevice device, VkRenderPass pass, const VkAllocationCallbacks* allocator) {
  requireDefaultAllocator(allocator);
  VkRenderPass mixed{};
  {
    std::lock_guard lock(depthMutex);
    emptyPassDependencies.erase(pass);
    auto it = mixedPasses.find(pass);
    if (it != mixedPasses.end()) {
      mixed = it->second.pass;
      mixedPasses.erase(it);
    }
  }
  if (mixed) vkDestroyRenderPass(device, mixed, nullptr);
  vkDestroyRenderPass(device, pass, nullptr);
}

// A half-size render area alone does not rule out rendering into a region
// of scene color. Keep the actual single attachment to exclude feedback.
static std::unordered_map<VkFramebuffer, VkImage> singleAttachments;

static VkResult WIN win_vkCreateFramebuffer(VkDevice device, const VkFramebufferCreateInfo* info,
    const VkAllocationCallbacks* allocator, VkFramebuffer* framebuffer) {
  requireDefaultAllocator(allocator);
  auto result = vkCreateFramebuffer(device, info, nullptr, framebuffer);
  if (result == VK_SUCCESS && info->attachmentCount == 1 && info->pAttachments) {
    auto image = storageImage(info->pAttachments[0]);
    std::lock_guard lock(depthMutex);
    singleAttachments.emplace(*framebuffer, image);
  }
  if (result == VK_SUCCESS && (info->attachmentCount == 2 || info->attachmentCount == 5) && info->pAttachments) {
    auto image = storageImage(info->pAttachments[info->attachmentCount - 1]);
    std::lock_guard lock(depthMutex);
    if (depthLayouts.count(image)) framebufferDepth.emplace(*framebuffer, image);
  }
  return result;
}

static void WIN win_vkDestroyFramebuffer(VkDevice device, VkFramebuffer framebuffer,
    const VkAllocationCallbacks* allocator) {
  requireDefaultAllocator(allocator);
  {
    std::lock_guard lock(depthMutex);
    framebufferDepth.erase(framebuffer);
    singleAttachments.erase(framebuffer);
  }
  vkDestroyFramebuffer(device, framebuffer, nullptr);
}

static void depthBarrier(VkCommandBuffer cmd, VkImage image, VkImageLayout old, VkImageLayout next) {
  VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  b.image = image;
  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1, 0, 1};
  b.oldLayout = old;
  b.newLayout = next;
  constexpr auto tests = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
  constexpr auto stages = tests | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
  constexpr auto access = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
  b.srcAccessMask = old == depthRead ? VK_ACCESS_SHADER_READ_BIT : access;
  b.dstAccessMask = next == depthRead ? VK_ACCESS_SHADER_READ_BIT : access;
  if (old == depthMixed) b.srcAccessMask |= VK_ACCESS_SHADER_READ_BIT;
  if (next == depthMixed) b.dstAccessMask |= VK_ACCESS_SHADER_READ_BIT;
  vkCmdPipelineBarrier(cmd, stages, stages, 0, 0, nullptr, 0, nullptr, 1, &b);
}

struct DepthSample {
  VkDescriptorSet set{};
  VkImage image{};
  VkCommandBuffer cmd{};
  VkImageLayout temporary{};

  void begin(VkCommandBuffer current, VkRenderPassBeginInfo* pass) {
    if (cmd || (!pass && !image)) return;
    {
      std::lock_guard lock(depthMutex);
      auto fb = pass ? framebufferDepth.find(pass->framebuffer) : framebufferDepth.end();
      auto mixed = fb != framebufferDepth.end() ? mixedPasses.find(pass->renderPass) : mixedPasses.end();
      // Shadow projection, particles, decals and packed scene color can first sample
      // depth several draws in. The traced LOAD/STORE passes never write it.
      if (mixed != mixedPasses.end() && mixed->second.samplesLater) image = fb->second;
      if (!image) return;
      auto it = depthLayouts.find(image);
      if (it == depthLayouts.end() || it->second != depthAttachment) return;
      temporary = depthRead;
      if (fb != framebufferDepth.end() && fb->second == image) {
        if (mixed == mixedPasses.end()) return;
        pass->renderPass = mixed->second.pass;
        temporary = depthMixed;
      }
    }
    cmd = current;
    depthBarrier(cmd, image, depthAttachment, temporary);
  }

  void finish(VkCommandBuffer current) {
    if (cmd == current) depthBarrier(cmd, image, temporary, depthAttachment);
    *this = {};
  }
};
static thread_local DepthSample writtenDepth, boundDepth;
