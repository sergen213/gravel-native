#include <mutex>
#include <unordered_map>

// The ray scene reads vertices, indices and constants by address. Set when the device is made, never changed after.
static bool addressedBuffers;
static VkBufferUsageFlags addressedUsage(VkBufferUsageFlags usage) {
  if (!addressedBuffers) return usage;
  constexpr auto geometry = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
  if (usage & geometry) usage |= VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
  if (usage & (geometry | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT)) usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  return usage;
}
static VkMemoryAllocateFlagsInfo addressedMemory(const void* next) {
  return {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, next, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
}

struct ReadbackSpan {
  VkDeviceSize allocationSize, mapBegin, mapEnd;
  const unsigned char* data;
};
static VkDeviceSize readbackAtom = 1;
static std::mutex readbackMutex;
static std::unordered_map<VkDeviceMemory, ReadbackSpan> readbackSpans;

static VkResult WIN win_vkAllocateMemory(VkDevice device, const VkMemoryAllocateInfo* info,
    const VkAllocationCallbacks* allocator, VkDeviceMemory* memory) {
  requireDefaultAllocator(allocator);
  auto local = *info;
  const auto addressed = addressedMemory(info->pNext);
  if (addressedBuffers) local.pNext = &addressed;
  VkResult result = vkAllocateMemory(device, &local, nullptr, memory);
  if (result == VK_SUCCESS) {
    try {
      std::lock_guard lock(readbackMutex);
      readbackSpans.emplace(*memory, ReadbackSpan{info->allocationSize, 0, 0});
    } catch (const std::bad_alloc&) {
      vkFreeMemory(device, *memory, nullptr);
      *memory = VK_NULL_HANDLE;
      return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
  }
  return result;
}

static void WIN win_vkFreeMemory(VkDevice device, VkDeviceMemory memory,
    const VkAllocationCallbacks* allocator) {
  requireDefaultAllocator(allocator);
  {
    std::lock_guard lock(readbackMutex);
    readbackSpans.erase(memory);
  }
  vkFreeMemory(device, memory, nullptr);
}

static VkResult WIN win_vkMapMemory(VkDevice device, VkDeviceMemory memory, VkDeviceSize offset,
    VkDeviceSize size, VkMemoryMapFlags flags, void** data) {
  VkResult result = vkMapMemory(device, memory, offset, size, flags, data);
  if (result == VK_SUCCESS) {
    std::lock_guard lock(readbackMutex);
    auto it = readbackSpans.find(memory);
    if (it != readbackSpans.end()) {
      auto& span = it->second;
      span.mapBegin = offset;
      span.data = static_cast<const unsigned char*>(*data);
      span.mapEnd = size == VK_WHOLE_SIZE ? span.allocationSize : offset + size;
    }
  }
  return result;
}

static void WIN win_vkUnmapMemory(VkDevice device, VkDeviceMemory memory) {
  {
    std::lock_guard lock(readbackMutex);
    auto it = readbackSpans.find(memory);
    if (it != readbackSpans.end()) it->second.mapEnd = 0;
  }
  vkUnmapMemory(device, memory);
}

// UE invalidates the payload (8 or 72 bytes), not the complete cache atoms it occupies.
struct ReadbackRange {
  VkDeviceSize offset, size;
};

static ReadbackRange readbackRange(VkDeviceSize offset, VkDeviceSize size,
    const ReadbackSpan& span, VkDeviceSize atom) {
  const auto begin = offset - offset % atom;
  if (!size || begin < span.mapBegin || offset >= span.mapEnd) return {offset, size};
  if (size == VK_WHOLE_SIZE) return {begin, size};
  if (size > span.mapEnd - offset) return {offset, size};
  const auto end = offset + size;
  const auto padding = end % atom ? std::min(atom - end % atom, span.allocationSize - end) : 0;
  if (padding > span.mapEnd - end) return {offset, size};
  return {begin, end + padding - begin};
}

static VkResult WIN win_vkInvalidateMappedMemoryRanges(VkDevice device, uint32_t count,
    const VkMappedMemoryRange* ranges) {
  VkMappedMemoryRange single;
  std::vector<VkMappedMemoryRange> batch;
  VkMappedMemoryRange* adjusted = nullptr;
  {
    std::lock_guard lock(readbackMutex);
    for (uint32_t i = 0; i < count; ++i) {
      const auto& range = ranges[i];
      auto it = readbackSpans.find(range.memory);
      if (it == readbackSpans.end()) continue;
      const auto aligned = readbackRange(range.offset, range.size, it->second, readbackAtom);
      if (aligned.offset == range.offset && aligned.size == range.size) continue;
      if (!adjusted) {
        if (count == 1) {
          single = range;
          adjusted = &single;
        } else {
          batch.assign(ranges, ranges + count);
          adjusted = batch.data();
        }
      }
      adjusted[i].offset = aligned.offset;
      adjusted[i].size = aligned.size;
    }
  }
  return vkInvalidateMappedMemoryRanges(device, count, adjusted ? adjusted : ranges);
}
