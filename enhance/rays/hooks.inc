// The bridge's side of the ray scene, included by frame.inc after its own state and before its entrypoints. frame.inc
// calls these from the enhanced_ functions of the same names. All buffers and memory are made for rays when the device can
// trace them, so the menu can switch rays on and off at any time.
// UE draws the base pass in several render passes on one framebuffer. The scene is built before the first pass elsewhere.
static constexpr uint32_t RayPass = 1u << 16;  // In FrameState::kind: a pipeline that the ray scene wants.

static struct {
  VkPipeline pipeline{};
  VkPipelineLayout layout{};
  VkDescriptorSet sets[8]{};
  uint32_t setCount{};
  VkBuffer indices{}, streams[16]{};
  VkDeviceSize indexOffset{}, offsets[16]{};
  uint32_t streamCount{};
  bool wide{};
  struct { VkDescriptorSet set; VkDescriptorBufferInfo info; } uniforms[16]{};  // Of the last update, by binding.
  uint32_t uniformCount{};
  // Draws that wait for their build.
  VkCommandBuffer cmd{};
  VkFramebuffer framebuffer{};
  VkRect2D rect{};
  uint64_t since{};  // The present that switched rays on.
  bool seen{}, saidNone{};
} rayState;
static VkFramebuffer rayFramebuffer;  // Of the pass being recorded.
static std::unordered_map<VkFramebuffer, FrameTarget> rayDepths;  // Guarded by frameMutex.

// Somebody wants the ray scene. Only changes between two frames, see switchRays(). While it is off, all that is left of the
// functions for commands is this test, and the others only take notes on the CPU.
static bool raysOn;

static const gravel::rays::Functions* rays() {
  auto* e = addressedBuffers ? enhance.load(std::memory_order_relaxed) : nullptr;
  return e ? e->rays : nullptr;
}

// Before the first command of a frame. Without this the card has no work for rays and holds no memory for them.
static void switchRays(bool on) {
  on = on && rays();
  if (on == raysOn) return;
  raysOn = on;
  rayState = {};
  rayState.since = frame.presents;
  if (!on)
    if (auto* r = rays()) r->rest();
}

static void rayBindPipeline(VkPipelineBindPoint point, VkPipeline pipeline) {
  if (point == VK_PIPELINE_BIND_POINT_GRAPHICS) rayState.pipeline = pipeline;
}
static void rayBindSets(VkPipelineBindPoint point, VkPipelineLayout layout, uint32_t first, uint32_t count,
    const VkDescriptorSet* sets, uint32_t dynamicOffsets) {
  if (!raysOn || point != VK_PIPELINE_BIND_POINT_GRAPHICS) return;
  // UE binds all sets of a draw at once.
  rayState.setCount = first || dynamicOffsets || count > std::size(rayState.sets) ? 0 : count;
  std::copy_n(sets, rayState.setCount, rayState.sets);
  rayState.layout = layout;
}
static void rayBindStreams(uint32_t first, uint32_t count, const VkBuffer* buffers, const VkDeviceSize* offsets) {
  if (!raysOn || first + count > std::size(rayState.streams)) return;
  std::copy_n(buffers, count, rayState.streams + first);
  std::copy_n(offsets, count, rayState.offsets + first);
  rayState.streamCount = first + count;
}
static void rayBindIndices(VkBuffer buffer, VkDeviceSize offset, VkIndexType type) {
  if (!raysOn) return;
  rayState.indices = buffer;
  rayState.indexOffset = offset;
  rayState.wide = type == VK_INDEX_TYPE_UINT32;
}

// After win_vkUpdateDescriptorSets. UE writes the sets of each draw in one call, in the order of their bindings.
static void rayUniforms(uint32_t count, const VkWriteDescriptorSet* writes) {
  if (!raysOn || !(frame.kind & RayPass)) return;
  rayState.uniformCount = 0;
  std::lock_guard lock(readbackMutex);
  for (uint32_t i = 0; i < count && rayState.uniformCount < std::size(rayState.uniforms); ++i) {
    const auto& w = writes[i];
    if (w.descriptorType != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || w.descriptorCount != 1) continue;
    const auto& block = *w.pBufferInfo;
    auto& next = rayState.uniforms[rayState.uniformCount];
    // As in enhanced_vkUpdateDescriptorSets: UE's guarded ring, or the copy that snapshotUniforms made.
    if (block.buffer == ringBuffer) {
      next = {w.dstSet, block};
      ++rayState.uniformCount;
      continue;
    }
    auto it = uniformSets.find(w.dstSet);
    if (it == uniformSets.end() || it->second.bindings.size() <= w.dstBinding) continue;
    const auto& slice = it->second.bindings[w.dstBinding];
    if (!slice.buffer || block.range > slice.capacity) continue;
    next = {w.dstSet, {slice.buffer, slice.offset, block.range}};
    ++rayState.uniformCount;
  }
}

// After UE's own draw.
static void rayDraw(VkCommandBuffer cmd, uint32_t count, uint32_t instances, uint32_t firstIndex, int32_t vertexOffset,
    uint32_t firstInstance) {
  auto& s = rayState;
  if (!raysOn || !(frame.kind & RayPass) || !s.setCount) return;
  auto* r = rays();
  if (!r) return;
  VkDescriptorBufferInfo uniforms[16];
  uint32_t uniformCount = 0;
  for (uint32_t i = 0; i < s.uniformCount; ++i)
    if (s.uniforms[i].set == s.sets[0]) uniforms[uniformCount++] = s.uniforms[i].info;
  const gravel::rays::Draw draw{s.pipeline, s.indices, s.indexOffset, s.wide, s.streams, s.offsets, s.streamCount, uniforms,
      uniformCount, s.sets, s.setCount, count, instances, firstIndex, firstInstance, vertexOffset};
  if (r->draw(cmd, draw)) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s.pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s.layout, 0, s.setCount, s.sets, 0, nullptr);
  }
  s.seen = true;
  s.cmd = cmd;
  s.framebuffer = rayFramebuffer;
  s.rect = frame.viewport;
}

// Before win_vkCmdBeginRenderPass, so outside any pass.
static void rayPass(VkCommandBuffer cmd, VkFramebuffer framebuffer) {
  if (!raysOn) return;
  auto* r = rays();
  auto& s = rayState;
  if (r && s.cmd && (s.cmd != cmd || s.framebuffer != framebuffer)) {
    if (s.cmd == cmd && r->build(cmd)) {
      FrameTarget depth{};
      {
        std::lock_guard lock(frameMutex);
        auto it = rayDepths.find(s.framebuffer);
        if (it != rayDepths.end()) depth = it->second;
      }
      if (depth.image) r->inspect(cmd, framePicture(depth.image, depth.view, currentDepthLayout(depth.image)), s.rect);
    }
    s.cmd = VK_NULL_HANDLE;
  }
  if (r && !s.seen && frame.presents > s.since + 3600 && !std::exchange(s.saidNone, true))
    fputs("[Gravel] Ray scene: no draw of UE's base pass was recognised in 3600 frames\n", stderr);
  rayFramebuffer = framebuffer;
}

// The sun's light. Its shader reads the finished shadow mask at binding 7 of the pixel stage, depth at 6, and at binding 1
// a block of seven rows with the direction to the light in the third.
static float rayToSun[3];
static void raySunLight(uint32_t count, const VkWriteDescriptorSet* writes) {
  if (!count || !(frame.kind & SunPass)) return;
  std::fill_n(rayToSun, 3, 0.f);
  const auto set = writes[count - 1].dstSet;
  std::lock_guard lock(readbackMutex);
  for (uint32_t i = 0; i < count; ++i) {
    const auto& w = writes[i];
    if (w.dstSet != set || w.dstBinding != 1 || w.descriptorType != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || w.descriptorCount != 1 ||
        w.pBufferInfo->range != 7 * 16) continue;
    const unsigned char* data = constantRing.data(*w.pBufferInfo);
    if (!data) {
      auto it = uniformSets.find(set);
      if (it == uniformSets.end() || it->second.bindings.size() < 2 || !it->second.bindings[1].buffer) continue;
      data = it->second.bindings[1].data;
    }
    memcpy(rayToSun, data + 2 * 16, sizeof rayToSun);
  }
}
// Before that light is drawn, while its pass has not begun yet.
static void raySun(VkCommandBuffer cmd) {
  auto* r = rays();
  auto depth = sampledPicture(frame.images[6]);
  const auto mask = sampledPicture(frame.images[7]);
  if (!r || !depth.image || !mask.image) return;  // Without shadows UE binds a small white picture that is no target.
  depth.layout = currentDepthLayout(depth.image);
  r->shadows(cmd, depth, mask, rayToSun, frame.viewport);
}

// After win_vkCreateFramebuffer, before win_vkDestroyFramebuffer.
static void rayTargets(VkFramebuffer framebuffer, const VkFramebufferCreateInfo& info) {
  if (!addressedBuffers || info.attachmentCount != 6) return;  // Five colours and depth.
  const auto view = info.pAttachments[5];
  const FrameTarget depth{storageImage(view), view, 1};
  std::lock_guard lock(frameMutex);
  rayDepths[framebuffer] = depth;
}
static void rayForgetTargets(VkFramebuffer framebuffer) {
  std::lock_guard lock(frameMutex);
  rayDepths.erase(framebuffer);
}

// Entrypoints that only the ray scene needs. All of them go into the table of enhancedExports().
static VkResult WIN enhanced_vkCreateBuffer(VkDevice device, const VkBufferCreateInfo* info,
    const VkAllocationCallbacks* allocator, VkBuffer* buffer) {
  const auto result = win_vkCreateBuffer(device, info, allocator, buffer);
  if (auto* r = rays(); r && result == VK_SUCCESS) {
    auto local = *info;
    local.usage = addressedUsage(info->usage);
    r->buffer(*buffer, local);
  }
  return result;
}
static void WIN enhanced_vkDestroyBuffer(VkDevice device, VkBuffer buffer, const VkAllocationCallbacks* allocator) {
  if (auto* r = rays(); r && buffer) r->forgetBuffer(buffer);
  win_vkDestroyBuffer(device, buffer, allocator);
}
static VkResult WIN enhanced_vkCreatePipelineLayout(VkDevice device, const VkPipelineLayoutCreateInfo* info,
    const VkAllocationCallbacks* allocator, VkPipelineLayout* layout) {
  const auto result = win_vkCreatePipelineLayout(device, info, allocator, layout);
  if (auto* r = rays(); r && result == VK_SUCCESS) r->layout(*layout, *info);
  return result;
}
static void WIN enhanced_vkDestroyPipelineLayout(VkDevice device, VkPipelineLayout layout, const VkAllocationCallbacks* allocator) {
  if (auto* r = rays(); r && layout) r->forgetLayout(layout);
  win_vkDestroyPipelineLayout(device, layout, allocator);
}
static void WIN enhanced_vkCmdBindVertexBuffers(VkCommandBuffer cmd, uint32_t first, uint32_t count, const VkBuffer* buffers,
    const VkDeviceSize* offsets) {
  rayBindStreams(first, count, buffers, offsets);
  win_vkCmdBindVertexBuffers(cmd, first, count, buffers, offsets);
}
static void WIN enhanced_vkCmdBindIndexBuffer(VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset, VkIndexType type) {
  rayBindIndices(buffer, offset, type);
  win_vkCmdBindIndexBuffer(cmd, buffer, offset, type);
}
static void WIN enhanced_vkCmdBindDescriptorSets(VkCommandBuffer cmd, VkPipelineBindPoint point, VkPipelineLayout layout,
    uint32_t first, uint32_t count, const VkDescriptorSet* sets, uint32_t dynamicCount, const uint32_t* dynamicOffsets) {
  rayBindSets(point, layout, first, count, sets, dynamicCount);
  win_vkCmdBindDescriptorSets(cmd, point, layout, first, count, sets, dynamicCount, dynamicOffsets);
}
static void WIN enhanced_vkCmdCopyBuffer(VkCommandBuffer cmd, VkBuffer from, VkBuffer to, uint32_t count, const VkBufferCopy* regions) {
  win_vkCmdCopyBuffer(cmd, from, to, count, regions);
  if (auto* r = rays())
    for (uint32_t i = 0; i < count; ++i) r->written(to, regions[i].dstOffset, regions[i].size);
}
