#include <atomic>
#include <mutex>
#include <unordered_map>

static constexpr uint32_t cubeFaces = 6;
static bool sampledCube(const VkImageCreateInfo& info) {
  return info.flags == VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT && info.imageType == VK_IMAGE_TYPE_2D &&
      info.format == VK_FORMAT_R16G16B16A16_SFLOAT && info.initialLayout == VK_IMAGE_LAYOUT_UNDEFINED &&
      info.usage == (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
}

// UE reserves two reflection slots even with only one capture. Its upload
// transitions six faces per mip, but the compute sampler sees both cubes.
static bool reflectionArray(const VkImageCreateInfo& info) {
  return info.arrayLayers == 2 * cubeFaces && sampledCube(info);
}

static constexpr uint32_t captureLevels = 8;
static bool dynamicCapture(const VkImageCreateInfo& info) {
  return info.arrayLayers == cubeFaces && sampledCube(info) && info.mipLevels == captureLevels &&
      info.extent.width == 128 && info.extent.height == 128 && info.extent.depth == 1;
}

static std::mutex cubeMutex;
static std::unordered_map<VkImage, uint32_t> pendingCubes;
static std::atomic<bool> hasPendingCubes;
static std::unordered_map<VkImage, uint64_t> readableCaptureFaces;

static void trackCapture(VkImage image) {
  std::lock_guard lock(cubeMutex);
  readableCaptureFaces.emplace(image, 0);
}

// UE brackets each full face copy as if its sampled destination were another
// render target. Only the scratch source was actually rendered to.
static bool captureBarrier(VkImageMemoryBarrier& b, VkPipelineStageFlags& src, VkPipelineStageFlags& dst) {
  constexpr auto color = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
  constexpr auto transfer = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
  constexpr auto shaders = VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
  const bool upload = b.oldLayout == color && b.newLayout == transfer &&
      b.srcAccessMask == VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT && b.dstAccessMask == VK_ACCESS_TRANSFER_WRITE_BIT;
  const bool restore = b.oldLayout == transfer && b.newLayout == color &&
      b.srcAccessMask == VK_ACCESS_TRANSFER_WRITE_BIT && b.dstAccessMask == VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
  const auto& r = b.subresourceRange;
  if ((!upload && !restore) || b.pNext || b.srcQueueFamilyIndex != VK_QUEUE_FAMILY_IGNORED ||
      b.dstQueueFamilyIndex != VK_QUEUE_FAMILY_IGNORED || r.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
      r.layerCount != 1 || r.levelCount != 1 || r.baseArrayLayer >= cubeFaces || r.baseMipLevel >= captureLevels)
    return false;

  std::lock_guard lock(cubeMutex);
  auto it = readableCaptureFaces.find(b.image);
  if (it == readableCaptureFaces.end()) return false;
  const auto face = uint64_t{1} << (r.baseMipLevel * cubeFaces + r.baseArrayLayer);
  if (upload) {
    if (it->second & face) {
      b.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
      b.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
      src = shaders;
    } else {
      b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
      b.srcAccessMask = 0;
      src = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    }
    dst = VK_PIPELINE_STAGE_TRANSFER_BIT;
  } else {
    it->second |= face;
    b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    src = VK_PIPELINE_STAGE_TRANSFER_BIT;
    dst = shaders;
  }
  return true;
}

static void trackCube(VkImage image, uint32_t mipLevels) {
  std::lock_guard lock(cubeMutex);
  pendingCubes.emplace(image, mipLevels);
  hasPendingCubes = true;
}

static void forgetCube(VkImage image) {
  std::lock_guard lock(cubeMutex);
  readableCaptureFaces.erase(image);
  if (pendingCubes.erase(image)) hasPendingCubes = !pendingCubes.empty();
}

// Consume the first transition even on a mismatch: a later discard of face
// zero must never clear another capture already uploaded to the same image.
static VkImageSubresourceRange cubeTail(const VkImageMemoryBarrier& b) {
  std::lock_guard lock(cubeMutex);
  auto it = pendingCubes.find(b.image);
  if (it == pendingCubes.end()) return {};
  const auto levels = it->second;
  pendingCubes.erase(it);
  hasPendingCubes = !pendingCubes.empty();
  const auto& r = b.subresourceRange;
  if (!levels || b.pNext || b.oldLayout != VK_IMAGE_LAYOUT_UNDEFINED ||
      b.newLayout != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL || b.srcAccessMask ||
      b.dstAccessMask != VK_ACCESS_TRANSFER_WRITE_BIT || b.srcQueueFamilyIndex != VK_QUEUE_FAMILY_IGNORED ||
      b.dstQueueFamilyIndex != VK_QUEUE_FAMILY_IGNORED || r.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
      r.baseMipLevel || r.levelCount != 1 || r.baseArrayLayer || r.layerCount != 1) return {};
  return {VK_IMAGE_ASPECT_COLOR_BIT, 0, levels, cubeFaces, cubeFaces};
}

static void initializeCubeTail(VkCommandBuffer cmd, const VkImageMemoryBarrier& first, bool standalone) {
  if (!hasPendingCubes) return;
  const auto range = cubeTail(first);
  if (!standalone || !range.layerCount) return;
  auto b = first;
  b.subresourceRange = range;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       0, 0, nullptr, 0, nullptr, 1, &b);
  const VkClearColorValue zero{};
  vkCmdClearColorImage(cmd, b.image, b.newLayout, &zero, 1, &range);
  b.oldLayout = b.newLayout;
  b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  // A second real capture can still arrive via a later transfer.
  b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                       VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                       0, 0, nullptr, 0, nullptr, 1, &b);
}
