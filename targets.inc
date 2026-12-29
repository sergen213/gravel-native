// UE clears these scratch cubes face by face, in ascending mip order.
static bool scratchCubeInfo(const VkImageCreateInfo& info) {
  constexpr auto usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                         VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  return info.flags == VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT && info.imageType == VK_IMAGE_TYPE_2D &&
         info.format == VK_FORMAT_R16G16B16A16_SFLOAT && info.arrayLayers == cubeFaces &&
         info.initialLayout == VK_IMAGE_LAYOUT_UNDEFINED && info.usage == usage &&
         info.extent.width == info.extent.height && info.extent.depth == 1 &&
         ((info.extent.width == 128 && info.mipLevels == 8) ||
          (info.extent.width == 32 && info.mipLevels == 6));
}

struct ScratchCube {
  uint32_t levels, nextMip;
  uint32_t filteredFaces{};
  VkImageLayout layout[8][cubeFaces]{};

  bool allColor() const {
    for (uint32_t mip = 0; mip < levels; ++mip)
      for (auto face : layout[mip])
        if (face != VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) return false;
    return true;
  }
};
static std::unordered_map<VkImage, ScratchCube> scratchCubes;
static std::atomic<bool> hasScratchCubes;

static void trackScratchCube(VkImage image, uint32_t levels) {
  std::lock_guard lock(cubeMutex);
  scratchCubes.emplace(image, ScratchCube{levels, 0});
  hasScratchCubes = true;
}

static void forgetScratchCube(VkImage image) {
  if (!hasScratchCubes) return;
  std::lock_guard lock(cubeMutex);
  if (scratchCubes.erase(image) && scratchCubes.empty()) hasScratchCubes = false;
}

static bool scratchCube(VkImage image, uint32_t levels) {
  if (!hasScratchCubes) return false;
  std::lock_guard lock(cubeMutex);
  auto it = scratchCubes.find(image);
  return it != scratchCubes.end() && it->second.levels == levels;
}

static bool nextScratchTarget(const VkImageMemoryBarrier& b) {
  const auto& r = b.subresourceRange;
  return r.layerCount == cubeFaces && !r.baseArrayLayer && !r.baseMipLevel &&
      r.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT && !b.pNext &&
      b.srcQueueFamilyIndex == VK_QUEUE_FAMILY_IGNORED && b.dstQueueFamilyIndex == VK_QUEUE_FAMILY_IGNORED &&
      b.newLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL && b.dstAccessMask == VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT &&
      ((b.oldLayout == VK_IMAGE_LAYOUT_UNDEFINED && !b.srcAccessMask) ||
       (b.oldLayout == b.newLayout && b.srcAccessMask == b.dstAccessMask)) && scratchCube(b.image, r.levelCount);
}

// Both the clear and the later filter make face zero readable immediately
// before rendering into it. Only suppress the expected next mip.
static bool scratchMipTransition(const VkImageMemoryBarrier& b) {
  constexpr auto color = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
  if (b.oldLayout != VK_IMAGE_LAYOUT_UNDEFINED && b.oldLayout != color) return false;
  const auto& r = b.subresourceRange;
  if (b.oldLayout == VK_IMAGE_LAYOUT_UNDEFINED ? r.layerCount != cubeFaces :
      !r.baseMipLevel || r.layerCount != 1 || r.levelCount != 1) return false;
  if (!hasScratchCubes) return false;
  std::lock_guard lock(cubeMutex);
  auto it = scratchCubes.find(b.image);
  if (it == scratchCubes.end()) return false;
  auto& cube = it->second;
  if (cube.nextMip == cube.levels) return false;
  const bool faceZero = !b.pNext && b.srcQueueFamilyIndex == VK_QUEUE_FAMILY_IGNORED &&
      b.dstQueueFamilyIndex == VK_QUEUE_FAMILY_IGNORED && r.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT &&
      !r.baseArrayLayer;
  if (!cube.nextMip) {
    if (faceZero && b.oldLayout == VK_IMAGE_LAYOUT_UNDEFINED && b.newLayout == color &&
        !b.srcAccessMask && b.dstAccessMask == VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT &&
        !r.baseMipLevel && r.levelCount == cube.levels && r.layerCount == cubeFaces)
      cube.nextMip = 1;
    return false;
  }
  if (faceZero && b.oldLayout == color && b.newLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL &&
      b.srcAccessMask == VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT && b.dstAccessMask == VK_ACCESS_SHADER_READ_BIT &&
      r.baseMipLevel == cube.nextMip && r.levelCount == 1 && r.layerCount == 1) {
    ++cube.nextMip;
    return true;
  }
  cube.nextMip = cube.levels;
  return false;
}

static void fixScratchBarrier(VkImageMemoryBarrier& b) {
  auto& r = b.subresourceRange;
  if (!hasScratchCubes || r.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT || b.pNext ||
      b.srcQueueFamilyIndex != VK_QUEUE_FAMILY_IGNORED || b.dstQueueFamilyIndex != VK_QUEUE_FAMILY_IGNORED) return;
  std::lock_guard lock(cubeMutex);
  auto it = scratchCubes.find(b.image);
  if (it == scratchCubes.end()) return;
  auto& cube = it->second;
  if (r.baseMipLevel >= cube.levels || r.levelCount > cube.levels - r.baseMipLevel ||
      r.baseArrayLayer >= cubeFaces || r.layerCount > cubeFaces - r.baseArrayLayer) return;

  constexpr auto color = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
  constexpr auto sampled = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  constexpr auto write = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
  constexpr auto reads = VK_ACCESS_INPUT_ATTACHMENT_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
  if (r.levelCount == cube.levels && !r.baseArrayLayer) {
    if (r.layerCount == 1 && b.oldLayout == color && b.newLayout == sampled &&
        b.srcAccessMask == write && b.dstAccessMask == reads && cube.allColor()) {
      // The descriptors use a CUBE view of every mip, not just the first face.
      r.layerCount = cubeFaces;
      ++cube.filteredFaces;
    } else if (r.layerCount == cubeFaces && b.newLayout == color && b.dstAccessMask == write) {
      if (b.oldLayout == VK_IMAGE_LAYOUT_UNDEFINED && !b.srcAccessMask && cube.allColor()) {
        // The upload command buffer has already cleared all six faces.
        b.oldLayout = color;
        b.srcAccessMask = write;
      }
      if (b.oldLayout == sampled && b.srcAccessMask == reads && cube.filteredFaces) {
        // A filter mip consists of six draws, each followed by a cube read.
        const auto mip = cube.filteredFaces / cubeFaces;
        cube.nextMip = cube.filteredFaces % cubeFaces || mip >= cube.levels ? cube.levels : mip;
      } else {
        cube.filteredFaces = 0;
      }
      if (b.oldLayout == color || b.oldLayout == sampled)
        b.dstAccessMask |= VK_ACCESS_COLOR_ATTACHMENT_READ_BIT; // LOAD
    } else if (r.layerCount == cubeFaces) {
      cube.filteredFaces = 0;
    }
  } else if (r.levelCount == 1 && r.layerCount == 1 && cube.layout[r.baseMipLevel][r.baseArrayLayer] == sampled) {
    // The blit chain starts each face at mip zero and overwrites the lower
    // levels. Neither the claimed COLOR source nor a discard describes it.
    if ((!r.baseMipLevel && b.oldLayout == color && b.newLayout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL &&
         b.srcAccessMask == write && b.dstAccessMask == VK_ACCESS_TRANSFER_READ_BIT) ||
        (r.baseMipLevel && b.oldLayout == VK_IMAGE_LAYOUT_UNDEFINED &&
         b.newLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL && !b.srcAccessMask &&
         b.dstAccessMask == VK_ACCESS_TRANSFER_WRITE_BIT)) {
      b.oldLayout = sampled;
      b.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
    }
  }
  for (uint32_t mip = r.baseMipLevel; mip < r.baseMipLevel + r.levelCount; ++mip)
    std::fill_n(cube.layout[mip] + r.baseArrayLayer, r.layerCount, b.newLayout);
}
