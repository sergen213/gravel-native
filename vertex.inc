#include "winding.inc"

// UE 4.17 declares 16 bytes per sprite corner as the instance stride. That is
// right by luck for 4 corners, but 8-corner cutouts get 128 for 64-byte particles.
// VulkanRHI ignores the correct stride passed with the stream, so the draw skips
// every other particle and reads past the last one.
static bool packedSprites(const VkPipelineVertexInputStateCreateInfo& v) {
  constexpr uint32_t particle = 64;
  bool instanced = false;
  for (uint32_t i = 0; i < v.vertexBindingDescriptionCount; ++i) {
    const auto& b = v.pVertexBindingDescriptions[i];
    if (b.binding == 1) instanced = b.stride == 2 * particle && b.inputRate == VK_VERTEX_INPUT_RATE_INSTANCE;
  }
  if (!instanced) return false;
  uint32_t fields = 0;
  for (uint32_t i = 0; i < v.vertexAttributeDescriptionCount; ++i) {
    const auto& a = v.pVertexAttributeDescriptions[i];
    if (a.binding != 1) continue;
    if (a.format != VK_FORMAT_R32G32B32A32_SFLOAT || a.offset >= particle || a.offset % 16) return false;
    fields |= 1u << (a.offset / 16);
  }
  return fields == 15;
}

static VkResult WIN win_vkCreateGraphicsPipelines(VkDevice device, VkPipelineCache cache, uint32_t count,
    const VkGraphicsPipelineCreateInfo* infos, const VkAllocationCallbacks* allocator, VkPipeline* pipelines) {
  requireDefaultAllocator(allocator);
  // UE creates one pipeline per call.
  if (count != 1) return vkCreateGraphicsPipelines(device, cache, count, infos, nullptr, pipelines);
  auto info = *infos;
  VkPipelineRasterizationStateCreateInfo raster;
  VkPipelineDepthStencilStateCreateInfo depth;
  if (info.pRasterizationState && info.pRasterizationState->frontFace == VK_FRONT_FACE_CLOCKWISE) {
    raster = d3dFaces(*info.pRasterizationState);
    info.pRasterizationState = &raster;
    if (info.pDepthStencilState) {
      depth = d3dFaces(*info.pDepthStencilState);
      info.pDepthStencilState = &depth;
    }
  }
  if (!info.pVertexInputState || !packedSprites(*info.pVertexInputState))
    return vkCreateGraphicsPipelines(device, cache, 1, &info, nullptr, pipelines);
  auto input = *info.pVertexInputState;
  std::vector<VkVertexInputBindingDescription> bindings(
      input.pVertexBindingDescriptions, input.pVertexBindingDescriptions + input.vertexBindingDescriptionCount);
  for (auto& b : bindings)
    if (b.binding == 1) b.stride /= 2;
  input.pVertexBindingDescriptions = bindings.data();
  info.pVertexInputState = &input;
  return vkCreateGraphicsPipelines(device, cache, 1, &info, nullptr, pipelines);
}
