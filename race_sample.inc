// Waterdrops/TrailMaterial samples its own just-cleared destination on the
// first race frame. A layout change alone would invalidate the attachment.
static constexpr VkFormat trailFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
static constexpr VkImageSubresourceRange trailRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

static bool raceTarget(const VkImageCreateInfo& info) {
  constexpr auto usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                         VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  return !info.flags && !info.pNext && info.format == trailFormat && info.usage == usage &&
      info.imageType == VK_IMAGE_TYPE_2D && info.extent.width == info.extent.height &&
      info.extent.depth == 1 && info.mipLevels == 1 && info.arrayLayers == 1 &&
      info.samples == VK_SAMPLE_COUNT_1_BIT && info.tiling == VK_IMAGE_TILING_OPTIMAL &&
      info.initialLayout == VK_IMAGE_LAYOUT_UNDEFINED;
}

struct TrailSnapshot {
  VkImage image{};
  VkDeviceMemory memory{};
  VkImageView view{};

  void destroy(VkDevice device) const {
    if (view) vkDestroyImageView(device, view, nullptr);
    if (image) vkDestroyImage(device, image, nullptr);
    if (memory) vkFreeMemory(device, memory, nullptr);
  }

  VkResult create(VkDevice device, VkExtent3D extent) {
    VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = trailFormat;
    info.extent = extent;
    info.mipLevels = info.arrayLayers = 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    VkResult result = vkCreateImage(device, &info, nullptr, &image);
    if (result != VK_SUCCESS) { image = {}; return result; }
    VkMemoryRequirements requirements;
    vkGetImageMemoryRequirements(device, image, &requirements);
    VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocation.allocationSize = requirements.size;
    allocation.memoryTypeIndex = raceMemory.memoryTypeCount;
    for (uint32_t i = 0; i < raceMemory.memoryTypeCount; ++i) {
      const auto flags = raceMemory.memoryTypes[i].propertyFlags;
      if (!(requirements.memoryTypeBits & (1u << i)) ||
          (flags & (VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT | VK_MEMORY_PROPERTY_PROTECTED_BIT))) continue;
      allocation.memoryTypeIndex = i;
      if (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) break;
    }
    if (allocation.memoryTypeIndex == raceMemory.memoryTypeCount) return VK_ERROR_FEATURE_NOT_PRESENT;
    result = vkAllocateMemory(device, &allocation, nullptr, &memory);
    if (result != VK_SUCCESS) { memory = {}; return result; }
    result = vkBindImageMemory(device, image, memory, 0);
    if (result != VK_SUCCESS) return result;
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = trailFormat;
    vi.subresourceRange = trailRange;
    result = vkCreateImageView(device, &vi, nullptr, &view);
    if (result != VK_SUCCESS) view = {};
    return result;
  }

  void copy(VkCommandBuffer cmd, VkImage source, VkExtent3D extent) const {
    constexpr auto color = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    constexpr auto output = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    constexpr auto fragment = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    constexpr auto transfer = VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkImageMemoryBarrier barriers[2]{};
    for (auto& b : barriers) {
      b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
      b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      b.subresourceRange = trailRange;
    }
    auto& src = barriers[0];
    auto& dst = barriers[1];
    src.image = source;
    src.oldLayout = color;
    src.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    src.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    src.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    dst.image = image;
    dst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, output | fragment, transfer, 0, 0, nullptr, 0, nullptr, 2, barriers);
    VkImageCopy region{};
    region.srcSubresource = region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.extent = extent;
    vkCmdCopyImage(cmd, source, src.newLayout, image, dst.newLayout, 1, &region);
    src.oldLayout = src.newLayout;
    src.newLayout = color;
    src.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    src.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    dst.oldLayout = dst.newLayout;
    dst.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    dst.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    dst.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, transfer, output | fragment, 0, 0, nullptr, 0, nullptr, 2, barriers);
  }
};

static struct RaceImages {
  struct Target { uint32_t side; TrailSnapshot snapshot; };
  std::mutex mutex;
  std::unordered_map<VkImage, Target> targets;

  void track(VkImage image, const VkImageCreateInfo& info) {
    if (!raceTarget(info)) return;
    std::lock_guard lock(mutex);
    targets.emplace(image, Target{info.extent.width, {}});
  }

  void forget(VkDevice device, VkImage image) {
    TrailSnapshot snapshot;
    {
      std::lock_guard lock(mutex);
      auto it = targets.find(image);
      if (it == targets.end()) return;
      snapshot = it->second.snapshot;
      targets.erase(it);
    }
    snapshot.destroy(device);
  }

  VkImageView capture(VkDevice device, VkCommandBuffer cmd, VkImage image, uint32_t side) {
    TrailSnapshot snapshot;
    {
      std::lock_guard lock(mutex);
      auto it = targets.find(image);
      if (it == targets.end() || it->second.side != side) return {};
      snapshot = it->second.snapshot;
    }
    const VkExtent3D extent{side, side, 1};
    if (!snapshot.view) {
      auto result = snapshot.create(device, extent);
      if (result != VK_SUCCESS) {
        snapshot.destroy(device);
        fprintf(stderr, "[Gravel] Cannot snapshot water trail: %d\n", result);
        std::exit(1);  // Continuing would submit an invalid feedback loop.
      }
      // The recording thread owns this target until submission.
      std::lock_guard lock(mutex);
      targets.find(image)->second.snapshot = snapshot;
    }
    snapshot.copy(cmd, image, extent);
    return snapshot.view;
  }
} raceImages;

static bool raceDescriptors(uint32_t count, const VkWriteDescriptorSet* writes) {
  if (count != 11 || writes[0].dstSet == writes[2].dstSet) return false;
  for (uint32_t i = 0; i < count; ++i) {
    const auto& w = writes[i];
    const auto type = i < 5 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER :
                      i < 8 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_SAMPLER;
    if (w.pNext || w.dstArrayElement || w.descriptorCount != 1 || w.descriptorType != type ||
        w.dstSet != writes[i < 2 ? 0 : 2].dstSet || w.dstBinding != (i < 2 ? i : i - 2)) return false;
    if (type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER &&
        w.pImageInfo->imageLayout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) return false;
  }
  return true;
}

struct RaceSample {
  enum Phase { Idle, Initial, Clearing, Cleared, Readable, Color, DrawFB } phase{};
  VkCommandBuffer cmd{};
  VkImage image{};
  uint32_t side{};
  VkDevice device{};
  VkDescriptorSet vertex{}, fragment{};
  VkDescriptorImageInfo sample{};

  void barrier(VkCommandBuffer current, uint32_t count, const VkImageMemoryBarrier* images) {
    if (!count) return;
    constexpr auto color = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    constexpr auto read = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    const auto& b = images[0];
    const auto& r = b.subresourceRange;
    if (count == 1 && !b.pNext && b.srcQueueFamilyIndex == b.dstQueueFamilyIndex &&
        r.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT && !r.baseMipLevel && r.levelCount == 1 &&
        !r.baseArrayLayer && r.layerCount == 1) {
      if (b.oldLayout == VK_IMAGE_LAYOUT_UNDEFINED && b.newLayout == color &&
          b.dstAccessMask == VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT) {
        *this = {Initial, current, b.image};
        return;
      }
      if (cmd == current && image == b.image) {
        if (phase == Cleared && b.oldLayout == color && b.newLayout == read) {
          phase = Readable;
          return;
        }
        if (phase == Readable && b.oldLayout == read && b.newLayout == color) {
          phase = Color;
          return;
        }
      }
    }
    *this = {};
  }

  void pass(VkCommandBuffer current, const VkRenderPassBeginInfo& info, bool deferred) {
    const auto& area = info.renderArea;
    const bool clear = phase == Initial && info.clearValueCount == 1;
    const bool load = phase == Color && deferred && !info.clearValueCount;
    if ((clear || load) && cmd == current && !area.offset.x && !area.offset.y &&
        area.extent.width == area.extent.height && (clear || side == area.extent.width)) {
      std::lock_guard lock(depthMutex);
      auto it = singleAttachments.find(info.framebuffer);
      if (it != singleAttachments.end() && it->second == image) {
        side = area.extent.width;
        phase = clear ? Clearing : DrawFB;
        return;
      }
    }
    *this = {};
  }

  void end(VkCommandBuffer current) {
    if (cmd == current && phase == Clearing) phase = Cleared;
    else *this = {};
  }

  void bind(VkCommandBuffer current, uint32_t first, uint32_t count, const VkDescriptorSet* sets) {
    if (phase != DrawFB) return;
    if (current == cmd && !first && count == 4 && fragment && sets[0] == vertex && sets[3] == fragment) {
      // Update before the native bind: afterwards changing the set invalidates the recording.
      if (auto view = raceImages.capture(device, cmd, image, side)) {
        sample.imageView = view;
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = fragment;
        w.dstBinding = 4;
        w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w.descriptorCount = 1;
        w.pImageInfo = &sample;
        vkUpdateDescriptorSets(device, 1, &w, 0, nullptr);
      }
    }
    *this = {};
  }
};
static thread_local RaceSample raceSample;

static void raceWrites(VkDevice device, uint32_t count, const VkWriteDescriptorSet* writes, uint32_t copies) {
  if (raceSample.phase != RaceSample::DrawFB) return;
  raceSample.fragment = {};
  if (copies || !raceDescriptors(count, writes) || storageImage(writes[6].pImageInfo->imageView) != raceSample.image)
    return;
  raceSample.device = device;
  raceSample.vertex = writes[0].dstSet;
  raceSample.fragment = writes[6].dstSet;
  raceSample.sample = *writes[6].pImageInfo;
}
