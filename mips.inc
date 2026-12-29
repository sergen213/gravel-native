#include <mutex>
#include <unordered_map>

struct BcImage {
  VkExtent3D extent;
  uint32_t mipLevels;
  bool streamed;
  VkFormat format{};
};

static constexpr bool needsBcMipFix(const VkImageCreateInfo& info) {
  return info.format >= VK_FORMAT_BC1_RGB_UNORM_BLOCK && info.format <= VK_FORMAT_BC7_SRGB_BLOCK
      && (info.usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT) && info.mipLevels && info.mipLevels <= 32
      && (std::min(info.extent.width, info.extent.height) >> (info.mipLevels - 1)) < 4;
}

static constexpr BcImage bcImage(const VkImageCreateInfo& info) {
  constexpr auto usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                         VK_IMAGE_USAGE_SAMPLED_BIT;
  const bool srgb = info.format == VK_FORMAT_BC1_RGB_SRGB_BLOCK || info.format == VK_FORMAT_BC1_RGBA_SRGB_BLOCK ||
                    info.format == VK_FORMAT_BC2_SRGB_BLOCK || info.format == VK_FORMAT_BC3_SRGB_BLOCK ||
                    info.format == VK_FORMAT_BC7_SRGB_BLOCK;
  const bool streamed = info.usage == usage && info.imageType == VK_IMAGE_TYPE_2D && info.arrayLayers == 1 &&
                        (!info.flags || (srgb && info.flags == VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT));
  return {info.extent, info.mipLevels, streamed, info.format};
}

// These textures share UE's streaming copy path, but have no BC block padding.
static constexpr bool uncompressedStreamFormat(VkFormat format) {
  return format == VK_FORMAT_B8G8R8A8_UNORM || format == VK_FORMAT_R8_UNORM;
}

static constexpr VkExtent3D bcCopyExtent(const BcImage& image, const VkBufferImageCopy& region) {
  auto extent = region.imageExtent;
  const uint32_t mip = region.imageSubresource.mipLevel;
  if (mip >= image.mipLevels || uncompressedStreamFormat(image.format)) return extent;
  // UE uploads one whole BC block even when the mip is smaller. Both extents
  // occupy one block, so tight and explicit buffer pitches stay identical.
  if (region.imageOffset.x == 0 && extent.width == 4)
    extent.width = std::clamp(image.extent.width >> mip, 1u, 4u);
  if (region.imageOffset.y == 0 && extent.height == 4)
    extent.height = std::clamp(image.extent.height >> mip, 1u, 4u);
  return extent;
}

// Gravel records uploads on one logical device. Never hold the lock across a driver call.
static std::mutex bcImagesMutex;
static std::unordered_map<VkImage, BcImage> bcImages;

static VkResult WIN win_vkCreateImage(VkDevice device, const VkImageCreateInfo* info,
    const VkAllocationCallbacks* allocator, VkImage* image) {
  requireDefaultAllocator(allocator);
  VkResult result = vkCreateImage(device, info, nullptr, image);
  if (result == VK_SUCCESS) {
    try {
      if (scratchCubeInfo(*info)) {
        trackScratchCube(*image, info->mipLevels);
      } else if (const auto mips = bcImage(*info); needsBcMipFix(*info) ||
                 (mips.streamed && mips.mipLevels > 1 && uncompressedStreamFormat(mips.format))) {
        std::lock_guard lock(bcImagesMutex);
        bcImages.emplace(*image, mips);
      } else if (particleAttribute(*info)) {
        std::lock_guard lock(particleMutex);
        particleUploads.emplace(*image, info->initialLayout);
        hasParticleUploads = true;
      } else if (reflectionArray(*info)) {
        trackCube(*image, info->mipLevels);
      } else if (dynamicCapture(*info)) {
        trackCapture(*image);
      } else if (computeTarget(*info)) {
        std::lock_guard lock(computeMutex);
        computeTargets.emplace(*image, ComputeTarget{info->initialLayout, info->extent});
      } else if (info->format == VK_FORMAT_D32_SFLOAT_S8_UINT && info->mipLevels == 1 && info->arrayLayers == 1) {
        std::lock_guard lock(depthMutex);
        depthLayouts.emplace(*image, info->initialLayout);
      } else if (dynamicTexture(*info)) {
        std::lock_guard lock(imageMutex);
        pendingUploads.emplace(*image, false);
        hasUploads = true;
      }
      raceImages.track(*image, *info);
      if (!sawFirstImage.load() && !sawFirstImage.exchange(true) && fallbackCandidate(*info))
        fallbackImage = *image;
    } catch (const std::bad_alloc&) {
      vkDestroyImage(device, *image, nullptr);
      *image = VK_NULL_HANDLE;
      return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
  }
  return result;
}

static void WIN win_vkDestroyImage(VkDevice device, VkImage image,
    const VkAllocationCallbacks* allocator) {
  requireDefaultAllocator(allocator);
  {
    std::lock_guard lock(bcImagesMutex);
    bcImages.erase(image);
  }
  {
    std::lock_guard lock(computeMutex);
    computeTargets.erase(image);
  }
  {
    std::lock_guard lock(depthMutex);
    depthLayouts.erase(image);
  }
  {
    std::lock_guard lock(particleMutex);
    if (particleUploads.erase(image) && particleUploads.empty()) hasParticleUploads = false;
  }
  if (fallbackImage == image) fallbackImage = VK_NULL_HANDLE;
  raceImages.forget(device, image);
  forgetScratchCube(image);
  forgetCube(image);
  forgetUpload(image);
  vkDestroyImage(device, image, nullptr);
}

static bool sharedMipTail(const BcImage& src, const BcImage& dst, uint32_t count, const VkImageCopy* regions) {
  if (!src.streamed || !dst.streamed || src.format != dst.format || src.mipLevels == dst.mipLevels ||
      count != std::min(src.mipLevels, dst.mipLevels)) return false;
  for (uint32_t i = 0; i < count; ++i) {
    const auto& r = regions[i];
    auto matches = [&](const BcImage& image, const VkImageSubresourceLayers& layers, VkOffset3D offset) {
      return layers.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT && !layers.baseArrayLayer && layers.layerCount == 1 &&
          layers.mipLevel == image.mipLevels - count + i && !offset.x && !offset.y && !offset.z &&
          r.extent.width == std::max(1u, image.extent.width >> layers.mipLevel) &&
          r.extent.height == std::max(1u, image.extent.height >> layers.mipLevel) && r.extent.depth == 1;
    };
    if (!matches(src, r.srcSubresource, r.srcOffset) || !matches(dst, r.dstSubresource, r.dstOffset)) return false;
  }
  return true;
}

// UE transitions only the new texture into TRANSFER_DST. The resident tail
// is still sampled, and both textures can be read after the streaming copy.
static bool copyStreamedMips(VkCommandBuffer cmd, VkImage src, VkImage dst, uint32_t count,
    const VkImageCopy* regions) {
  {
    std::lock_guard lock(bcImagesMutex);
    auto from = bcImages.find(src), to = bcImages.find(dst);
    if (from == bcImages.end() || to == bcImages.end() ||
        !sharedMipTail(from->second, to->second, count, regions)) return false;
  }
  constexpr auto shaders = VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
  constexpr auto transfer = VK_PIPELINE_STAGE_TRANSFER_BIT;
  VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.image = src;
  b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, regions->srcSubresource.mipLevel, count, 0, 1};
  b.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
  // A resident mip may have been uploaded or copied without an intervening draw.
  b.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
  b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
  vkCmdPipelineBarrier(cmd, shaders | transfer, transfer, 0, 0, nullptr, 0, nullptr, 1, &b);
  vkCmdCopyImage(cmd, src, b.newLayout, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, count, regions);
  std::swap(b.oldLayout, b.newLayout);
  b.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
  b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  VkImageMemoryBarrier restore[] = {b, b};
  restore[1].image = dst;
  restore[1].subresourceRange.baseMipLevel = regions->dstSubresource.mipLevel;
  restore[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
  restore[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, transfer, shaders, 0, 0, nullptr, 0, nullptr, 2, restore);
  return true;
}

static void WIN win_vkCmdCopyBufferToImage(VkCommandBuffer commandBuffer, VkBuffer srcBuffer,
    VkImage dstImage, VkImageLayout layout, uint32_t count, const VkBufferImageCopy* regions) {
  BcImage image{};
  VkBufferImageCopy single;
  std::vector<VkBufferImageCopy> batch;
  VkBufferImageCopy* fixed = nullptr;
  for (uint32_t i = 0; i < count; ++i) {
    const auto& region = regions[i];
    if (region.imageExtent.width != 4 && region.imageExtent.height != 4) continue;
    if (!image.mipLevels) {
      std::lock_guard lock(bcImagesMutex);
      auto it = bcImages.find(dstImage);
      if (it == bcImages.end()) break;
      image = it->second;
    }
    auto extent = bcCopyExtent(image, region);
    if (extent.width == region.imageExtent.width && extent.height == region.imageExtent.height) continue;
    if (!fixed) {
      if (count == 1) {
        single = region;
        fixed = &single;
      } else {
        batch.assign(regions, regions + count);
        fixed = batch.data();
      }
    }
    fixed[i].imageExtent = extent;
  }
  vkCmdCopyBufferToImage(commandBuffer, srcBuffer, dstImage, layout, count, fixed ? fixed : regions);
  if (count == 1 && regions->imageExtent.width == 1920 && regions->imageExtent.height == 1088 &&
      regions->imageExtent.depth == 1 && !regions->imageSubresource.mipLevel)
    movieUpload.store(true, std::memory_order_relaxed);
}
