// Slate switches from pong to ping for the last blur, then back to the UI
// target without making ping readable. Match both draws in the same recording.
struct BlurPass {
  VkCommandBuffer cmd{};
  VkImage input{}, target{};
  VkRenderPass producer{};
  VkExtent2D extent{};
  VkDescriptorSet written{};
  VkImageView view{};
  bool bound{};

  void barrier(VkCommandBuffer current, uint32_t count, const VkImageMemoryBarrier* images) {
    if (!count) return;
    constexpr auto reads = VK_ACCESS_INPUT_ATTACHMENT_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
    constexpr auto write = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    const auto& b = images[0];
    if (count == 1 && fullParticleBarrier(b)) {
      if (b.oldLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL &&
          b.newLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL &&
          b.srcAccessMask == write && b.dstAccessMask == reads) {
        *this = {current, b.image};
        return;
      }
      // First use discards ping. Subsequent frames can overwrite it in
      // COLOR because sampleColor restored that layout after compositing.
      const bool overwrite = !producer &&
          ((b.oldLayout == VK_IMAGE_LAYOUT_UNDEFINED && !b.srcAccessMask) ||
           (b.oldLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL && b.srcAccessMask == write));
      const bool reuse = b.oldLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL && b.srcAccessMask == reads;
      if (cmd == current && !target && b.image != input && (overwrite || reuse) &&
          b.newLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL && b.dstAccessMask == write) {
        target = b.image;
        return;
      }
    }
    *this = {};
  }

  void observe(uint32_t count, const VkWriteDescriptorSet* writes) {
    written = {};
    // Both draws have a vertex uniform, then fragment uniforms (blur only), t0 and s0.
    const uint32_t binding = producer ? 0 : 1;
    if (!target || count != 3 + binding) return;
    const auto& w = writes[1 + binding];
    if (w.dstBinding == binding && !w.dstArrayElement && w.descriptorCount == 1 &&
        w.descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER &&
        w.pImageInfo->imageLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
      written = w.dstSet;
      view = w.pImageInfo->imageView;
    }
  }

  void bind(VkCommandBuffer current, uint32_t first, uint32_t count, const VkDescriptorSet* sets) {
    bound = cmd == current && !first && count == 4 && written && sets[3] == written &&
        storageImage(view) == input;
    written = {};
  }

  VkImage consume(VkCommandBuffer current, const VkRenderPassBeginInfo& pass) {
    const auto& area = pass.renderArea;
    VkImage sampled{};
    if (cmd == current && bound && !area.offset.x && !area.offset.y) {
      std::lock_guard lock(depthMutex);
      const auto fb = singleAttachments.find(pass.framebuffer);
      if (fb != singleAttachments.end() && fb->second == target) {
        if (!producer) {
          *this = {current, target, {}, pass.renderPass, area.extent};
          return {};
        }
        const bool full = area.extent.width == extent.width && area.extent.height == extent.height;
        const bool half = area.extent.width == 2 * extent.width && area.extent.height == 2 * extent.height;
        if (pass.renderPass == producer && (full || half)) sampled = input;
      }
    }
    *this = {};
    return sampled;
  }

  // Both the final Slate blur and light-shaft downsample sample a color
  // attachment that UE expects to be writable again after this pass.
  static void sampleColor(VkCommandBuffer current, VkImage image,
                          std::vector<VkImageMemoryBarrier>& targets) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.image = image;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    b.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(current, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    std::swap(b.oldLayout, b.newLayout);
    std::swap(b.srcAccessMask, b.dstAccessMask);
    b.dstAccessMask |= VK_ACCESS_COLOR_ATTACHMENT_READ_BIT;
    targets.push_back(b);
  }
};
static thread_local BlurPass blurPass;
