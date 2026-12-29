// UE's velocity and histogram UAVs are also color targets. The pool initializes
// them in COLOR_ATTACHMENT, but the first compute bind assumes GENERAL.
struct ComputeTarget {
  VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
  VkExtent3D extent{};

  void transition(VkImageMemoryBarrier& b, VkPipelineStageFlags& src, VkPipelineStageFlags& dst) {
    constexpr auto general = VK_IMAGE_LAYOUT_GENERAL;
    constexpr auto color = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    constexpr auto read = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    constexpr auto compute = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    if (b.oldLayout != VK_IMAGE_LAYOUT_UNDEFINED && b.oldLayout != layout &&
        (layout == general || layout == color || layout == read)) {
      b.oldLayout = layout;
      if (layout == general) {
        b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        src |= compute;
      } else if (layout == color) {
        b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        src |= VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
      } else {
        b.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
        src |= VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT | compute;
      }
    }
    if (b.newLayout == general || b.newLayout == color) {
      if ((dst & compute) && (b.dstAccessMask & VK_ACCESS_SHADER_WRITE_BIT))
        b.newLayout = general;
      else if ((dst & VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT) && b.dstAccessMask == VK_ACCESS_SHADER_READ_BIT)
        b.newLayout = read;
    }
    layout = b.newLayout;
  }
};

static std::mutex computeMutex;
static std::unordered_map<VkImage, ComputeTarget> computeTargets;

static bool computeTarget(const VkImageCreateInfo& info) {
  constexpr auto usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
  return info.imageType == VK_IMAGE_TYPE_2D && info.mipLevels == 1 && info.arrayLayers == 1 &&
         (info.usage & usage) == usage;
}

static void computeBarriers(VkImageMemoryBarrier* images, uint32_t count,
    VkPipelineStageFlags& src, VkPipelineStageFlags& dst) {
  if (!count) return;
  std::lock_guard lock(computeMutex);
  for (uint32_t i = 0; i < count; ++i) {
    auto it = computeTargets.find(images[i].image);
    if (it != computeTargets.end()) it->second.transition(images[i], src, dst);
  }
}

// The directional light-shaft downsample reads t0 depth and t1 scene HDR
// into a separate half-size framebuffer. UE transitions only the depth.
static thread_local struct {
  VkDescriptorSet written{};
  VkImageView view{};
  VkCommandBuffer bound{};

  void observe(uint32_t count, const VkWriteDescriptorSet* writes) {
    written = {};
    if (count != 8 || writes[4].dstBinding != 2 || writes[5].dstBinding != 3 ||
        writes[4].dstSet != writes[5].dstSet || writes[6].descriptorType != VK_DESCRIPTOR_TYPE_SAMPLER ||
        writes[7].descriptorType != VK_DESCRIPTOR_TYPE_SAMPLER) return;
    for (auto i : {4, 5}) {
      const auto& w = writes[i];
      if (w.descriptorType != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER || w.descriptorCount != 1 ||
          w.dstArrayElement || w.pImageInfo->imageLayout != (i == 4 ? depthRead : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL))
        return;
    }
    written = writes[5].dstSet;
    view = writes[5].pImageInfo->imageView;
  }

  VkImage consume(VkCommandBuffer cmd, const VkRenderPassBeginInfo& pass) {
    if (std::exchange(bound, VK_NULL_HANDLE) != cmd || pass.renderArea.offset.x || pass.renderArea.offset.y)
      return {};
    auto image = storageImage(view);
    {
      std::lock_guard lock(depthMutex);
      auto fb = singleAttachments.find(pass.framebuffer);
      if (fb == singleAttachments.end() || !fb->second || fb->second == image) return {};
    }
    std::lock_guard lock(computeMutex);
    auto it = computeTargets.find(image);
    if (it == computeTargets.end() || it->second.layout != VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) return {};
    const auto& extent = it->second.extent;
    const auto& area = pass.renderArea.extent;
    return extent.width == 2 * area.width && extent.height == 2 * area.height ? image : VK_NULL_HANDLE;
  }
} lightShaft;

// UE updates one compute set immediately before binding it on the recording thread.
static thread_local std::vector<std::pair<VkDescriptorSet, VkImage>> storageBindings;
static void observeWrites(uint32_t count, const VkWriteDescriptorSet* writes) {
  storageBindings.clear();
  writtenDepth = {};
  particlePass.written = {};
  blurPass.observe(count, writes);
  lightShaft.observe(count, writes);
  for (uint32_t i = 0; i < count; ++i) {
    const auto& w = writes[i];
    particlePass.observe(w);
    if (w.descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER &&
        w.descriptorCount == 1 && w.pImageInfo->imageLayout == depthRead)
      writtenDepth = {w.dstSet, storageImage(w.pImageInfo->imageView)};
    if (w.descriptorType != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) continue;
    for (uint32_t j = 0; j < w.descriptorCount; ++j)
      storageBindings.emplace_back(w.dstSet, storageImage(w.pImageInfo[j].imageView));
  }
}

static void WIN win_vkCmdBindDescriptorSets(VkCommandBuffer cmd, VkPipelineBindPoint point,
    VkPipelineLayout layout, uint32_t first, uint32_t count, const VkDescriptorSet* sets,
    uint32_t offsets, const uint32_t* dynamic) {
  if (point == VK_PIPELINE_BIND_POINT_GRAPHICS) {
    raceSample.bind(cmd, first, count, sets);
    particlePass.bind(cmd, first, count, sets);
    blurPass.bind(cmd, first, count, sets);
    lightShaft.bound = !first && count == 4 && lightShaft.written && sets[3] == lightShaft.written ?
        cmd : VK_NULL_HANDLE;
    lightShaft.written = {};
  }
  if (!boundDepth.cmd && writtenDepth.set && std::find(sets, sets + count, writtenDepth.set) != sets + count)
    boundDepth = writtenDepth;
  if (point == VK_PIPELINE_BIND_POINT_COMPUTE && count == 1) {
    for (const auto& [set, image] : storageBindings) {
      if (sets[0] != set) continue;
      VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
      {
        std::lock_guard lock(computeMutex);
        auto it = computeTargets.find(image);
        if (it == computeTargets.end() || it->second.layout != VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) continue;
        b.oldLayout = it->second.layout;
        it->second.layout = b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
      }
      b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      b.image = image;
      b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
      b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
      b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    }
  }
  constantRing.record(cmd);
  vkCmdBindDescriptorSets(cmd, point, layout, first, count, sets, offsets, dynamic);
}

// UE resets the light-grid allocators with transfer writes between shader-only barriers.
static constexpr VkBufferMemoryBarrier counterResetBarrier(VkBuffer buffer, VkDeviceSize offset,
    VkDeviceSize size, uint32_t data) {
  if (size != sizeof(uint32_t) || data != 0) return {};
  return {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
          VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, buffer, offset, size};
}

static void WIN win_vkCmdFillBuffer(VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset,
    VkDeviceSize size, uint32_t data) {
  auto b = counterResetBarrier(buffer, offset, size, data);
  if (!b.size) return vkCmdFillBuffer(cmd, buffer, offset, size, data);

  constexpr auto compute = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
  constexpr auto transfer = VK_PIPELINE_STAGE_TRANSFER_BIT;
  vkCmdPipelineBarrier(cmd, compute, transfer, 0, 0, nullptr, 1, &b, 0, nullptr);
  vkCmdFillBuffer(cmd, buffer, offset, size, data);
  std::swap(b.srcAccessMask, b.dstAccessMask);
  vkCmdPipelineBarrier(cmd, transfer, compute, 0, 0, nullptr, 1, &b, 0, nullptr);
}

static void WIN win_vkCmdDispatch(VkCommandBuffer cmd, uint32_t x, uint32_t y, uint32_t z) {
  boundDepth.begin(cmd, nullptr);
  vkCmdDispatch(cmd, x, y, z);
  boundDepth.finish(cmd);
}
