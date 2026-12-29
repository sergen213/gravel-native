#include "check_uniforms_spv.inc"

static void checkUniforms(VkPhysicalDevice gpu, VkDevice device, uint32_t family) {
  VkPhysicalDeviceProperties props;
  vkGetPhysicalDeviceProperties(gpu, &props);
  VkPhysicalDeviceMemoryProperties memory;
  vkGetPhysicalDeviceMemoryProperties(gpu, &memory);
  struct Pair { uint32_t x, y; };
  struct Buffer { VkBuffer buffer; VkDeviceMemory memory; Pair* data; };
  auto mappedBuffer = [&](VkDeviceSize size, VkBufferUsageFlags usage) {
    Buffer b{};
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = size;
    info.usage = usage;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    assert(win_vkCreateBuffer(device, &info, nullptr, &b.buffer) == VK_SUCCESS);
    VkMemoryRequirements req;
    win_vkGetBufferMemoryRequirements(device, b.buffer, &req);
    constexpr auto host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t type = memory.memoryTypeCount;
    for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
      auto flags = memory.memoryTypes[i].propertyFlags;
      if (!(req.memoryTypeBits & (1u << i)) || (flags & host) != host) continue;
      type = i;
      if (flags == host) break;
    }
    assert(type < memory.memoryTypeCount);
    VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, type};
    assert(win_vkAllocateMemory(device, &alloc, nullptr, &b.memory) == VK_SUCCESS);
    assert(win_vkBindBufferMemory(device, b.buffer, b.memory, 0) == VK_SUCCESS);
    void* data;
    assert(win_vkMapMemory(device, b.memory, 0, req.size, 0, &data) == VK_SUCCESS);
    b.data = static_cast<Pair*>(data);
    return b;
  };
  const auto alignment = props.limits.minUniformBufferOffsetAlignment;
  const auto grid = 0x1c2a90 - 0x1c2a90 % alignment;
  const auto transform = 0x1c2870 - 0x1c2870 % alignment;
  assert(transform < grid && grid + 64 <= transform + 944);
  const auto stride = std::max<VkDeviceSize>(sizeof(Pair), props.limits.minStorageBufferOffsetAlignment);
  auto ring = mappedBuffer(8 * 1024 * 1024, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
  auto output = mappedBuffer(2 * stride, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

  constexpr auto compute = VK_SHADER_STAGE_COMPUTE_BIT;
  constexpr auto uniform = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
  constexpr auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  VkDescriptorSetLayoutBinding bindings[] = {{0, uniform, 1, compute}, {1, storage, 1, compute}};
  VkDescriptorSetLayoutCreateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                          nullptr, 0, 2, bindings};
  VkDescriptorSetLayout layout;
  assert(vkCreateDescriptorSetLayout(device, &setInfo, nullptr, &layout) == VK_SUCCESS);
  VkDescriptorPoolSize sizes[] = {{uniform, 2}, {storage, 2}};
  VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 2, 2, sizes};
  VkDescriptorPool pool;
  assert(win_vkCreateDescriptorPool(device, &poolInfo, nullptr, &pool) == VK_SUCCESS);
  VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &layout};
  VkPipelineLayout pipelineLayout;
  assert(vkCreatePipelineLayout(device, &layoutInfo, nullptr, &pipelineLayout) == VK_SUCCESS);
  VkShaderModuleCreateInfo shaderInfo{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                                      sizeof(checkUniformShader), checkUniformShader};
  VkShaderModule shader;
  assert(vkCreateShaderModule(device, &shaderInfo, nullptr, &shader) == VK_SUCCESS);
  VkComputePipelineCreateInfo pipelineInfo{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  pipelineInfo.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, compute, shader, "main"};
  pipelineInfo.layout = pipelineLayout;
  VkPipeline pipeline;
  assert(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &pipeline) == VK_SUCCESS);
  vkDestroyShaderModule(device, shader, nullptr);

  VkQueue queue;
  vkGetDeviceQueue(device, family, 0, &queue);
  VkCommandPoolCreateInfo commandsInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, family};
  VkCommandPool commands;
  assert(vkCreateCommandPool(device, &commandsInfo, nullptr, &commands) == VK_SUCCESS);
  VkCommandBufferAllocateInfo cmdInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, commands,
                                      VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
  VkCommandBuffer cmd;
  assert(vkAllocateCommandBuffers(device, &cmdInfo, &cmd) == VK_SUCCESS);
  VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  VkFence fence;
  assert(vkCreateFence(device, &fenceInfo, nullptr, &fence) == VK_SUCCESS);
  for (uint32_t pass = 0; pass < 2; ++pass) {
    if (pass) {
      assert(vkResetFences(device, 1, &fence) == VK_SUCCESS);
      assert(vkResetCommandPool(device, commands, 0) == VK_SUCCESS);
      assert(win_vkResetDescriptorPool(device, pool, 0) == VK_SUCCESS);
    }
    VkDescriptorSetLayout layouts[] = {layout, layout};
    VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, pool, 2, layouts};
    VkDescriptorSet sets[2];
    assert(win_vkAllocateDescriptorSets(device, &alloc, sets) == VK_SUCCESS);
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    assert(vkBeginCommandBuffer(cmd, &begin) == VK_SUCCESS);
    win_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    auto record = [&](uint32_t slot, VkDeviceSize offset, VkDeviceSize size, Pair words) {
      std::fill_n(ring.data + offset / sizeof(Pair), size / sizeof(Pair), words);
      output.data[slot * stride / sizeof(Pair)] = {};
      VkDescriptorBufferInfo src{ring.buffer, offset, size}, dst{output.buffer, slot * stride, sizeof(Pair)};
      VkWriteDescriptorSet writes[] = {
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets[slot], 0, 0, 1, uniform, nullptr, &src},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets[slot], 1, 0, 1, storage, nullptr, &dst}};
      win_vkUpdateDescriptorSets(device, 2, writes, 0, nullptr);
      win_vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0, 1, &sets[slot], 0, nullptr);
      win_vkCmdDispatch(cmd, 1, 1, 1);
    };
    const Pair counts{4 + pass, 64 + pass}, matrix{0x3f800000u + pass, 0x40000000u + pass};
    record(0, grid, 64, counts);
    // UE reuses the grid's bytes for a larger transform before submitting either dispatch.
    record(1, transform, 944, matrix);
    VkMemoryBarrier read{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &read, 0, nullptr, 0, nullptr);
    assert(vkEndCommandBuffer(cmd) == VK_SUCCESS);
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd;
    assert(win_vkQueueSubmit(queue, 1, &submit, fence) == VK_SUCCESS);
    assert(vkWaitForFences(device, 1, &fence, VK_TRUE, 5'000'000'000ULL) == VK_SUCCESS);
    const Pair first = output.data[0], second = output.data[stride / sizeof(Pair)];
    assert(first.x == counts.x && first.y == counts.y);
    assert(second.x == matrix.x && second.y == matrix.y);
  }
  vkDestroyFence(device, fence, nullptr);
  vkDestroyCommandPool(device, commands, nullptr);
  win_vkDestroyDescriptorPool(device, pool, nullptr);
  vkDestroyPipeline(device, pipeline, nullptr);
  vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
  vkDestroyDescriptorSetLayout(device, layout, nullptr);
  for (auto* b : {&ring, &output}) {
    win_vkUnmapMemory(device, b->memory);
    win_vkDestroyBuffer(device, b->buffer, nullptr);
    win_vkFreeMemory(device, b->memory, nullptr);
  }
  puts("Overlapping uniform snapshots and descriptor pool reuse: PASS");
}
