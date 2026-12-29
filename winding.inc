// The shaders were compiled for D3D11, where UE makes counter-clockwise triangles the front ones.
// VulkanRHI 4.17 makes clockwise ones the front and exchanges the cull and stencil sides to match,
// so SV_IsFrontFace arrives inverted: two-sided materials flipped the normals of the side facing the
// sun, and leaves got an eighth of its light. Exchange all three again. Only SV_IsFrontFace changes.
static constexpr VkPipelineRasterizationStateCreateInfo d3dFaces(VkPipelineRasterizationStateCreateInfo raster) {
  raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
  if (raster.cullMode == VK_CULL_MODE_FRONT_BIT) raster.cullMode = VK_CULL_MODE_BACK_BIT;
  else if (raster.cullMode == VK_CULL_MODE_BACK_BIT) raster.cullMode = VK_CULL_MODE_FRONT_BIT;
  return raster;
}

static constexpr VkPipelineDepthStencilStateCreateInfo d3dFaces(VkPipelineDepthStencilStateCreateInfo depth) {
  const auto front = depth.front;
  depth.front = depth.back;
  depth.back = front;
  return depth;
}
