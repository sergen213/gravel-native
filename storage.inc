#include <atomic>
#include <mutex>
#include <unordered_map>

// UE uses the same RGB0 mapping for sampled and storage views of packed HDR
// images. Only the storage descriptor needs a second, identity-mapped view.
static constexpr bool needsStorageAlias(const VkImageViewCreateInfo& info) {
  const auto& c = info.components;
  return !info.pNext && !info.flags && info.viewType == VK_IMAGE_VIEW_TYPE_2D
      && info.format == VK_FORMAT_B10G11R11_UFLOAT_PACK32
      && info.subresourceRange.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT
      && c.r == VK_COMPONENT_SWIZZLE_R && c.g == VK_COMPONENT_SWIZZLE_G
      && c.b == VK_COMPONENT_SWIZZLE_B && c.a == VK_COMPONENT_SWIZZLE_ZERO;
}

// UE's first image is its black fallback. It is cleared before it has a view;
// later 1x1 render targets are real attachments and must keep their layouts.
static std::atomic<VkImage> fallbackImage{};
static std::atomic<bool> sawFirstImage{};
static bool fallbackCandidate(const VkImageCreateInfo& info) {
  return !info.flags && !info.pNext && info.imageType == VK_IMAGE_TYPE_2D &&
      info.format == VK_FORMAT_B8G8R8A8_UNORM && info.extent.width == 1 &&
      info.extent.height == 1 && info.extent.depth == 1 && info.mipLevels == 1 &&
      info.arrayLayers == 1 && info.samples == VK_SAMPLE_COUNT_1_BIT &&
      info.tiling == VK_IMAGE_TILING_OPTIMAL && info.initialLayout == VK_IMAGE_LAYOUT_UNDEFINED &&
      info.usage == (VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                     VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
}

struct StorageView {
  VkImage image;
  VkImageView alias;
  VkImageSubresourceRange aliasRange;
};
static std::mutex storageViewsMutex;
static std::unordered_map<VkImageView, StorageView> storageViews;

static VkImage storageImage(VkImageView view) {
  std::lock_guard lock(storageViewsMutex);
  auto it = storageViews.find(view);
  return it == storageViews.end() ? VK_NULL_HANDLE : it->second.image;
}

static VkResult WIN win_vkCreateImageView(VkDevice device, const VkImageViewCreateInfo* info,
    const VkAllocationCallbacks* allocator, VkImageView* view) {
  requireDefaultAllocator(allocator);
  VkResult result = vkCreateImageView(device, info, nullptr, view);
  if (result != VK_SUCCESS) return result;
  if (fallbackImage == info->image) fallbackImage = VK_NULL_HANDLE;
  try {
    StorageView entry{info->image};
    if (needsStorageAlias(*info)) entry.aliasRange = info->subresourceRange;
    if (!info->flags && !info->pNext && info->viewType == VK_IMAGE_VIEW_TYPE_2D &&
        info->format == VK_FORMAT_D32_SFLOAT_S8_UINT && info->subresourceRange.aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT) {
      entry.aliasRange = info->subresourceRange;
      entry.aliasRange.aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT;
    }
    std::lock_guard lock(storageViewsMutex);
    storageViews.emplace(*view, entry);
  } catch (const std::bad_alloc&) {
    vkDestroyImageView(device, *view, nullptr);
    *view = VK_NULL_HANDLE;
    return VK_ERROR_OUT_OF_HOST_MEMORY;
  }
  return VK_SUCCESS;
}

static void WIN win_vkDestroyImageView(VkDevice device, VkImageView view,
    const VkAllocationCallbacks* allocator) {
  requireDefaultAllocator(allocator);
  VkImageView alias = VK_NULL_HANDLE;
  {
    std::lock_guard lock(storageViewsMutex);
    auto it = storageViews.find(view);
    if (it != storageViews.end()) {
      alias = it->second.alias;
      storageViews.erase(it);
    }
  }
  if (device == skyDevice) {
    if (alias) weather::forget(device, alias);
    weather::forget(device, view);
  }
  if (alias) vkDestroyImageView(device, alias, nullptr);
  vkDestroyImageView(device, view, nullptr);
}

static VkImageView descriptorAlias(VkDevice device, VkImageView view, bool stencil) {
  VkImageViewCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  {
    std::lock_guard lock(storageViewsMutex);
    auto it = storageViews.find(view);
    const auto aspect = stencil ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    if (it == storageViews.end() || it->second.aliasRange.aspectMask != aspect) return view;
    if (it->second.alias) return it->second.alias;
    info.image = it->second.image;
    info.subresourceRange = it->second.aliasRange;
  }
  info.viewType = VK_IMAGE_VIEW_TYPE_2D;
  info.format = stencil ? VK_FORMAT_D32_SFLOAT_S8_UINT : VK_FORMAT_B10G11R11_UFLOAT_PACK32;
  // FCopyStencilToLightingChannelsPS fetches the D3D stencil byte in component 1.
  if (stencil) info.components.g = VK_COMPONENT_SWIZZLE_R;
  VkImageView alias;
  VkResult result = vkCreateImageView(device, &info, nullptr, &alias);
  if (result != VK_SUCCESS) {
    // vkUpdateDescriptorSets cannot return an allocation failure to UE.
    fprintf(stderr, "[Gravel] Cannot create descriptor image view: %d\n", result);
    std::exit(1);
  }
  // Different descriptor sets may be updated concurrently with the same view.
  VkImageView existing;
  {
    std::lock_guard lock(storageViewsMutex);
    auto& cached = storageViews.at(view).alias;
    if (!cached) return cached = alias;
    existing = cached;
  }
  vkDestroyImageView(device, alias, nullptr);
  return existing;
}

struct StorageWrites {
  // The captured HDR dispatch has seven writes and two storage descriptors.
  VkWriteDescriptorSet localWrites[8];
  VkDescriptorImageInfo localImages[8];
  std::vector<VkWriteDescriptorSet> extraWrites;
  std::vector<VkDescriptorImageInfo> extraImages;

  const VkWriteDescriptorSet* rewrite(VkDevice device, uint32_t count, const VkWriteDescriptorSet* writes) {
    VkWriteDescriptorSet* fixed = nullptr;
    VkDescriptorImageInfo* next = localImages;
    for (uint32_t i = 0; i < count; ++i) {
      const auto& write = writes[i];
      const bool stencil = write.descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER &&
          write.dstBinding == 1 && write.descriptorCount == 1 &&
          write.pImageInfo->imageLayout == VK_IMAGE_LAYOUT_GENERAL;
      if (!stencil && write.descriptorType != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) continue;
      VkDescriptorImageInfo* images = nullptr;
      for (uint32_t j = 0; j < write.descriptorCount; ++j) {
        auto view = write.pImageInfo[j].imageView;
        auto alias = descriptorAlias(device, view, stencil);
        if (alias == view) continue;
        if (!fixed) {
          fixed = localWrites;
          if (count > std::size(localWrites)) {
            extraWrites.resize(count);
            fixed = extraWrites.data();
          }
          std::copy_n(writes, count, fixed);
          size_t slots = 0;
          for (uint32_t k = i; k < count; ++k)
            if (writes[k].descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
                writes[k].descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
              slots += writes[k].descriptorCount;
          if (slots > std::size(localImages)) {
            extraImages.resize(slots);
            next = extraImages.data();
          }
        }
        if (!images) {
          images = next;
          next += write.descriptorCount;
          std::copy_n(write.pImageInfo, write.descriptorCount, images);
          fixed[i].pImageInfo = images;
        }
        images[j].imageView = alias;
        if (stencil) images[j].imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
      }
    }
    return fixed ? fixed : writes;
  }
};

static void observeWrites(uint32_t count, const VkWriteDescriptorSet* writes);
static void raceWrites(VkDevice, uint32_t, const VkWriteDescriptorSet*, uint32_t);

static void WIN win_vkUpdateDescriptorSets(VkDevice device, uint32_t count,
    const VkWriteDescriptorSet* writes, uint32_t copyCount, const VkCopyDescriptorSet* copies) {
  observeWrites(count, writes);
  raceWrites(device, count, writes, copyCount);
  StorageWrites storage;
  writes = snapshotUniforms(device, count, writes);
  vkUpdateDescriptorSets(device, count, storage.rewrite(device, count, writes), copyCount, copies);
}
