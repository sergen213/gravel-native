// Gravel wraps its 8 MiB packed-constant uploader without waiting for older draws.
// UE does retire its descriptor sets. Keep the data alive for the same lifetime.
static constexpr VkDeviceSize uniformRingSize = 8 * 1024 * 1024;
static VkDeviceSize uniformAlignment;
static bool discreteUniforms;
static std::unordered_map<VkBuffer, VkDeviceMemory> uniformRings;

static VkResult WIN win_vkCreateBuffer(VkDevice device, const VkBufferCreateInfo* info,
    const VkAllocationCallbacks* allocator, VkBuffer* buffer) {
  requireDefaultAllocator(allocator);
  auto local = *info;
  local.usage = addressedUsage(info->usage);
  auto result = vkCreateBuffer(device, &local, nullptr, buffer);
  if (result == VK_SUCCESS) constantRing.create(*info, *buffer);
  if (result == VK_SUCCESS && info->size == uniformRingSize && info->usage == VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT) {
    std::lock_guard lock(readbackMutex);
    uniformRings.emplace(*buffer, VK_NULL_HANDLE);
  }
  return result;
}

static void WIN win_vkDestroyBuffer(VkDevice device, VkBuffer buffer, const VkAllocationCallbacks* allocator) {
  requireDefaultAllocator(allocator);
  {
    std::lock_guard lock(readbackMutex);
    uniformRings.erase(buffer);
  }
  constantRing.destroy(buffer);
  vkDestroyBuffer(device, buffer, nullptr);
}

static void WIN win_vkGetBufferMemoryRequirements(VkDevice device, VkBuffer buffer, VkMemoryRequirements* req) {
  vkGetBufferMemoryRequirements(device, buffer, req);
  if (constantRing.requirements(buffer, *req)) return;
  std::lock_guard lock(readbackMutex);
  if (!discreteUniforms || !uniformRings.count(buffer)) return;
  // CPU snapshots must not read back through write-combined VRAM. Keep the
  // separate device-only allocation available on discrete GPUs.
  uint32_t cached = 0, deviceOnly = 0;
  for (uint32_t i = 0; i < raceMemory.memoryTypeCount; ++i) {
    auto flags = raceMemory.memoryTypes[i].propertyFlags;
    if (flags == (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                  VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) cached |= 1u << i;
    if (flags == VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) deviceOnly |= 1u << i;
  }
  if ((req->memoryTypeBits & cached) && (req->memoryTypeBits & deviceOnly))
    req->memoryTypeBits &= cached | deviceOnly;
}

static VkResult WIN win_vkBindBufferMemory(VkDevice device, VkBuffer buffer, VkDeviceMemory memory, VkDeviceSize offset) {
  auto result = vkBindBufferMemory(device, buffer, memory, offset);
  if (result == VK_SUCCESS) constantRing.attach(buffer, memory);
  if (result == VK_SUCCESS && !offset) {
    std::lock_guard lock(readbackMutex);
    auto it = uniformRings.find(buffer);
    if (it != uniformRings.end()) it->second = memory;
  }
  return result;
}

struct UniformSlice {
  VkBuffer buffer;
  VkDeviceSize offset, capacity;
  unsigned char* data;
};
struct UniformPage {
  VkDeviceMemory memory;
  UniformSlice tail;
};
struct UniformSet {
  VkDescriptorPool pool;
  std::vector<UniformSlice> bindings;
};
static std::vector<UniformPage> uniformPages;
static std::unordered_map<VkDeviceSize, std::vector<UniformSlice>> spareUniforms;
static std::unordered_map<VkDescriptorSet, UniformSet> uniformSets;

static void requireUniform(VkResult result) {
  if (result == VK_SUCCESS) return;
  // vkUpdateDescriptorSets is void. Never fall back to an in-flight ring on OOM.
  fprintf(stderr, "[Gravel] Cannot preserve shader constants: %d\n", result);
  std::_Exit(1);
}

static UniformSlice allocateUniform(VkDevice device, VkDeviceSize range) {
  auto size = (range + uniformAlignment - 1) & ~(uniformAlignment - 1);
  auto& spare = spareUniforms[size];
  if (!spare.empty()) {
    auto slice = spare.back();
    spare.pop_back();
    return slice;
  }
  if (uniformPages.empty() || uniformPages.back().tail.capacity < size) {
    if (uniformPages.empty()) fputs("[Gravel] Preserving packed uniforms per descriptor set\n", stderr);
    auto& page = uniformPages.emplace_back();
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.usage = addressedUsage(VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    info.size = page.tail.capacity = std::max<VkDeviceSize>(1024 * 1024, size);
    requireUniform(vkCreateBuffer(device, &info, nullptr, &page.tail.buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device, page.tail.buffer, &req);
    constexpr auto host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    // The GPU reads about 8 MB of these per frame. Video memory saves 0.6 ms at 4K
    // on an RX 7900 XTX; system memory is the fallback without resizable BAR space.
    VkResult result = VK_ERROR_FEATURE_NOT_PRESENT;
    for (VkMemoryPropertyFlags need : {host | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, host}) {
      for (uint32_t type = 0; type < raceMemory.memoryTypeCount && result != VK_SUCCESS; ++type) {
        if (!(req.memoryTypeBits & (1u << type)) || (raceMemory.memoryTypes[type].propertyFlags & need) != need) continue;
        const auto addressed = addressedMemory(nullptr);
        VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, addressedBuffers ? &addressed : nullptr, req.size, type};
        result = vkAllocateMemory(device, &alloc, nullptr, &page.memory);
      }
    }
    requireUniform(result);
    requireUniform(vkBindBufferMemory(device, page.tail.buffer, page.memory, 0));
    void* mapped;
    requireUniform(vkMapMemory(device, page.memory, 0, VK_WHOLE_SIZE, 0, &mapped));
    page.tail.data = static_cast<unsigned char*>(mapped);
  }
  auto& tail = uniformPages.back().tail;
  UniformSlice result{tail.buffer, tail.offset, size, tail.data};
  tail.offset += size;
  tail.data += size;
  tail.capacity -= size;
  return result;
}

static void releaseUniforms(VkDevice device) {
  for (auto& page : uniformPages) {
    vkUnmapMemory(device, page.memory);
    vkDestroyBuffer(device, page.tail.buffer, nullptr);
    vkFreeMemory(device, page.memory, nullptr);
  }
  uniformPages.clear();
  uniformRings.clear();
  uniformSets.clear();
  spareUniforms.clear();
}

static VkResult WIN win_vkAllocateDescriptorSets(VkDevice device, const VkDescriptorSetAllocateInfo* info,
    VkDescriptorSet* sets) {
  auto result = vkAllocateDescriptorSets(device, info, sets);
  if (result == VK_SUCCESS) {
    std::lock_guard lock(readbackMutex);
    for (uint32_t i = 0; i < info->descriptorSetCount; ++i)
      uniformSets.emplace(sets[i], UniformSet{info->descriptorPool});
  }
  return result;
}

static void recycleUniforms(const UniformSet& set) {
  for (const auto& slice : set.bindings)
    if (slice.buffer) spareUniforms[slice.capacity].push_back(slice);
}

static void forgetUniformPool(VkDescriptorPool pool) {
  for (auto it = uniformSets.begin(); it != uniformSets.end();) {
    if (it->second.pool == pool) {
      recycleUniforms(it->second);
      it = uniformSets.erase(it);
    } else ++it;
  }
}

static VkResult WIN win_vkFreeDescriptorSets(VkDevice device, VkDescriptorPool pool,
    uint32_t count, const VkDescriptorSet* sets) {
  std::lock_guard lock(readbackMutex);
  auto result = vkFreeDescriptorSets(device, pool, count, sets);
  if (result == VK_SUCCESS) {
    for (uint32_t i = 0; i < count; ++i) {
      auto it = uniformSets.find(sets[i]);
      if (it == uniformSets.end()) continue;
      recycleUniforms(it->second);
      uniformSets.erase(it);
    }
  }
  return result;
}

static VkResult WIN win_vkResetDescriptorPool(VkDevice device, VkDescriptorPool pool, VkDescriptorPoolResetFlags flags) {
  std::lock_guard lock(readbackMutex);
  auto result = vkResetDescriptorPool(device, pool, flags);
  if (result == VK_SUCCESS) forgetUniformPool(pool);
  return result;
}

static void WIN win_vkDestroyDescriptorPool(VkDevice device, VkDescriptorPool pool, const VkAllocationCallbacks* allocator) {
  requireDefaultAllocator(allocator);
  {
    std::lock_guard lock(readbackMutex);
    forgetUniformPool(pool);
  }
  vkDestroyDescriptorPool(device, pool, nullptr);
}

static const VkWriteDescriptorSet* snapshotUniforms(VkDevice device, uint32_t count, const VkWriteDescriptorSet* writes) {
  if (constantRing.observe(count, writes)) return writes;
  // The RHI writes one packed block per binding, never arrays or dynamic offsets.
  static thread_local std::vector<VkWriteDescriptorSet> fixed;
  static thread_local std::vector<VkDescriptorBufferInfo> buffers;
  bool copied = false;
  std::lock_guard lock(readbackMutex);
  for (uint32_t i = 0; i < count; ++i) {
    const auto& w = writes[i];
    if (w.descriptorType != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || w.descriptorCount != 1 || w.dstArrayElement) continue;
    const auto& src = *w.pBufferInfo;
    auto ring = uniformRings.find(src.buffer);
    if (ring == uniformRings.end()) continue;
    auto span = readbackSpans.find(ring->second);
    if (span == readbackSpans.end() || span->second.mapBegin || span->second.mapEnd != uniformRingSize) continue;
    const auto range = src.range == VK_WHOLE_SIZE ? uniformRingSize - src.offset : src.range;
    if (src.offset >= uniformRingSize || range > uniformRingSize - src.offset) requireUniform(VK_ERROR_MEMORY_MAP_FAILED);
    auto& bindings = uniformSets.at(w.dstSet).bindings;
    if (bindings.size() <= w.dstBinding) bindings.resize(w.dstBinding + 1);
    auto& slice = bindings[w.dstBinding];
    if (slice.capacity < range) {
      if (slice.buffer) spareUniforms[slice.capacity].push_back(slice);
      slice = allocateUniform(device, range);
    }
    memcpy(slice.data, span->second.data + src.offset, range);
    if (!copied) {
      fixed.assign(writes, writes + count);
      buffers.resize(count);
      copied = true;
    }
    buffers[i] = {slice.buffer, slice.offset, range};
    fixed[i].pBufferInfo = &buffers[i];
  }
  return copied ? fixed.data() : writes;
}
