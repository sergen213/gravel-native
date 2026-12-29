// The particle simulation clears two BGRA attributes, samples one in the
// two-target update, then LOADs both in the four-target injection pass.
static constexpr bool particleAttribute(const VkImageCreateInfo& info) {
  constexpr auto usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
  return !info.flags && !info.pNext && info.imageType == VK_IMAGE_TYPE_2D &&
      info.format == VK_FORMAT_B8G8R8A8_UNORM && info.usage == usage &&
      info.extent.width == 1024 && info.extent.height == 1024 && info.extent.depth == 1 &&
      info.mipLevels == 1 && info.arrayLayers == 1 && info.samples == VK_SAMPLE_COUNT_1_BIT &&
      info.tiling == VK_IMAGE_TILING_OPTIMAL && info.sharingMode == VK_SHARING_MODE_EXCLUSIVE &&
      info.initialLayout == VK_IMAGE_LAYOUT_UNDEFINED;
}

static std::mutex particleMutex;
static std::unordered_map<VkImage, VkImageLayout> particleUploads;
static std::atomic<bool> hasParticleUploads{};

static constexpr bool fullParticleBarrier(const VkImageMemoryBarrier& b) {
  const auto& r = b.subresourceRange;
  return !b.pNext && b.srcQueueFamilyIndex == VK_QUEUE_FAMILY_IGNORED &&
      b.dstQueueFamilyIndex == VK_QUEUE_FAMILY_IGNORED && r.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT &&
      !r.baseMipLevel && r.levelCount == 1 && !r.baseArrayLayer && r.layerCount == 1;
}

// Retire candidates on any use other than the initial transfer -> color setup.
static void observeParticleBarrier(const VkImageMemoryBarrier& b) {
  if (!hasParticleUploads) return;
  std::lock_guard lock(particleMutex);
  auto it = particleUploads.find(b.image);
  if (it == particleUploads.end()) return;
  if (fullParticleBarrier(b) && it->second == b.oldLayout &&
      ((b.oldLayout == VK_IMAGE_LAYOUT_UNDEFINED && b.newLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) ||
       (b.oldLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL && b.newLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL &&
        (b.srcAccessMask & VK_ACCESS_TRANSFER_WRITE_BIT))))
    it->second = b.newLayout;
  else {
    particleUploads.erase(it);
    if (particleUploads.empty()) hasParticleUploads = false;
  }
}

struct ParticlePass {
  VkDescriptorSet written{};
  VkImageView view{};
  VkCommandBuffer bound{};
  VkImageView boundView{};
  VkImage sampled{};
  bool returning{};

  void observe(const VkWriteDescriptorSet& w) {
    if (w.dstBinding == 5 && !w.dstArrayElement && w.descriptorCount == 1 &&
        w.descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER &&
        w.pImageInfo->imageLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
      written = w.dstSet;
      view = w.pImageInfo->imageView;
    }
  }

  void bind(VkCommandBuffer cmd, uint32_t first, uint32_t count, const VkDescriptorSet* sets) {
    bound = !first && count == 4 && written && sets[3] == written ? cmd : VK_NULL_HANDLE;
    boundView = view;
    written = VK_NULL_HANDLE;
  }

  void begin(VkCommandBuffer cmd, const VkRenderPassBeginInfo& pass) {
    if (cmd != bound) return;
    bound = VK_NULL_HANDLE;
    const auto& area = pass.renderArea;
    if (area.offset.x || area.offset.y || area.extent.width != 1024 || area.extent.height != 1024) return;
    auto image = storageImage(boundView);
    {
      std::lock_guard lock(particleMutex);
      auto it = particleUploads.find(image);
      if (it == particleUploads.end() || it->second != VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) return;
    }
    sampled = image;
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.image = image;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    b.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
  }

  bool defer(const VkImageMemoryBarrier& b, std::vector<VkImageMemoryBarrier>& targets) {
    if (!sampled || b.oldLayout != VK_IMAGE_LAYOUT_UNDEFINED ||
        b.newLayout != VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL || b.srcAccessMask ||
        b.dstAccessMask != VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT || !fullParticleBarrier(b)) return false;
    std::lock_guard lock(particleMutex);
    auto it = particleUploads.find(b.image);
    if (it == particleUploads.end() || it->second != VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) return false;
    // UNDEFINED would discard the clear even though the next pass loads it.
    if (b.image == sampled) {
      returning = true;
      targets.push_back(restore());
    } else {
      auto& target = targets.emplace_back(b);
      target.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
      target.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
      target.dstAccessMask |= VK_ACCESS_COLOR_ATTACHMENT_READ_BIT;
    }
    particleUploads.erase(it);
    if (particleUploads.empty()) hasParticleUploads = false;
    return true;
  }

  VkImageMemoryBarrier restore() const {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.image = sampled;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    b.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    b.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    b.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
    b.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    return b;
  }

  void finish(std::vector<VkImageMemoryBarrier>& targets) {
    // If injection was skipped, still restore the layout expected by the RHI.
    if (sampled && !returning) targets.push_back(restore());
    *this = {};
  }
};
static thread_local ParticlePass particlePass;
