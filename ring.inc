// Gravel's constant uploader is an 8 MiB ring that wraps without waiting for the GPU. That froze a race,
// so uniforms.inc copies every block. Here the ring becomes 64 MiB in video memory and nothing is copied:
// before the game can reach a block again, the GPU has finished every submission that reads it.
#include <sys/mman.h>
#include <atomic>
#include <chrono>
#include <deque>

static VkResult submitStatus(VkResult);
static std::mutex ringMutex;
// Other threads create buffers while the RHI thread holds the mutex and waits. They only compare this.
static std::atomic<VkBuffer> ringBuffer{};

static struct ConstantRing {
  static constexpr uint32_t shipped = 8 << 20, size = 64 << 20;
  // The game writes the blocks of a draw before it updates their descriptors, which is where this is checked.
  // The most seen for one draw is 95 KB.
  static constexpr VkDeviceSize margin = 4 << 20;
  // Without presents (a minimized window) the submissions are fenced in pieces of this size.
  static constexpr VkDeviceSize piece = 16 << 20;
  static constexpr uint32_t framesInFlight = 2;
  static constexpr uint64_t none = UINT64_MAX;

  // Positions count bytes since the start and never wrap. The offset in the ring is position % size.
  struct Recording { VkCommandBuffer cmd; uint64_t low; };
  struct Batch { VkFence fence; uint64_t low; bool frame; };

  VkDevice device{};
  VkQueue queue{};
  VkDeviceMemory memory{};
  PFN_vkQueueSubmit submit{};
  PFN_vkWaitForFences wait{};
  bool lost{}, report{};
  uint64_t head = size;       // End of the newest block.
  uint64_t floor = size;      // Nothing below is in use. Can be behind, never ahead.
  uint64_t updated = none;    // Oldest block in descriptors that no command buffer has bound yet.
  uint64_t submitted = none;  // Oldest block in submissions without a fence behind them.
  std::vector<Recording> recordings;
  std::deque<Batch> batches;
  std::vector<VkFence> spare;
  uint64_t frameStart = size, largestFrame{}, largestHeld{};
  uint32_t presents{}, waits{};
  double waited{};

  // What the constructor passes as the size on unified and on discrete GPUs, and what it stores.
  static constexpr uintptr_t page = 0x140c93000;
  static constexpr uintptr_t immediates[] = {0x140c93f34, 0x140c93f43, 0x140c93fa8, 0x140c93fb0};

  // The game's code is only mapped in the game.
  static int protection(uintptr_t begin, size_t bytes) {
    FILE* maps = fopen("/proc/self/maps", "r");
    if (!maps) return PROT_NONE;
    int result = PROT_NONE;
    char line[512];
    while (fgets(line, sizeof(line), maps)) {
      unsigned long from, to;
      char mode[5];
      if (sscanf(line, "%lx-%lx %4s", &from, &to, mode) != 3 || begin < from || begin + bytes > to) continue;
      if (mode[0] == 'r' && mode[3] == 'p')
        result = PROT_READ | (mode[1] == 'w' ? PROT_WRITE : 0) | (mode[2] == 'x' ? PROT_EXEC : 0);
      break;
    }
    fclose(maps);
    return result;
  }

  static bool shippedCode() {
    static constexpr struct { uintptr_t address; size_t size; uint64_t hash; } sites[] = {
      {0x140c93f33, 20, 0x339cf25fc8d0682a},   // Size on unified GPUs
      {0x140c93fa4, 16, 0x30489c8a16c49761},   // on discrete GPUs
      {0x140c94010, 12, 0x442017cefdac8497},   // without host visible video memory
      // Align the cursor, start over at zero when the block does not fit, copy, store the new cursor.
      {0x140cb6613, 71, 0xcb92a1467f3f1a10}};
    for (const auto& site : sites)
      if (protection(site.address, site.size) == PROT_NONE || codeHash(site.address, site.size) != site.hash) return false;
    return true;
  }

  static bool resizeCode(uint32_t bytes) {
    const int before = protection(page, 4096);
    if (before == PROT_NONE || mprotect(reinterpret_cast<void*>(page), 4096, before | PROT_WRITE)) return false;
    for (auto address : immediates) memcpy(reinterpret_cast<void*>(address), &bytes, sizeof(bytes));
    return !mprotect(reinterpret_cast<void*>(page), 4096, before);
  }

  // After vkCreateDevice. UE builds its one uploader right after that.
  void open(VkDevice created) {
    std::lock_guard lock(ringMutex);
    if (device) return;
    if (!shippedCode() || !resizeCode(size)) {
      fputs("[Gravel] Unknown constant uploader, copying constants instead\n", stderr);
      return;
    }
    device = created;
    report = getenv("GRAVEL_PROFILE") != nullptr;
  }

  // The first buffer is the uploader's. Any later one keeps the shipped size and is copied from.
  void create(const VkBufferCreateInfo& info, VkBuffer created) {
    if (info.size != size || info.usage != VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT) return;
    std::lock_guard lock(ringMutex);
    if (!device || ringBuffer) return;
    ringBuffer = created;
    if (!resizeCode(shipped)) fail("cannot restore the uploader's size");
  }

  // The game only writes through this mapping. Take video memory if all of it is mappable,
  // otherwise leave UE its own choice.
  static bool requirements(VkBuffer queried, VkMemoryRequirements& need) {
    if (!queried || queried != ringBuffer) return false;
    constexpr VkMemoryPropertyFlags wanted = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t types = 0;
    for (uint32_t i = 0; i < raceMemory.memoryTypeCount; ++i) {
      const auto& type = raceMemory.memoryTypes[i];
      if (type.propertyFlags == wanted && raceMemory.memoryHeaps[type.heapIndex].size >= VkDeviceSize(1) << 30)
        types |= 1u << i;
    }
    types &= need.memoryTypeBits;
    if (types) need.memoryTypeBits = types;
    fprintf(stderr, "[Gravel] Constants: 64 MiB ring in %s memory, no copies\n", types ? "video" : "system");
    return true;
  }

  void attach(VkBuffer target, VkDeviceMemory backing) {
    if (!target || target != ringBuffer) return;
    std::lock_guard lock(ringMutex);
    memory = backing;
  }

  static void destroy(VkBuffer destroyed) {
    if (destroyed) ringBuffer.compare_exchange_strong(destroyed, VK_NULL_HANDLE);
  }

  // Where the CPU sees a block. Call with readbackMutex held.
  const unsigned char* data(const VkDescriptorBufferInfo& block) const {
    if (!block.buffer || block.buffer != ringBuffer) return nullptr;
    std::lock_guard lock(ringMutex);
    auto span = readbackSpans.find(memory);
    return span == readbackSpans.end() || !span->second.mapEnd ? nullptr :
        span->second.data - span->second.mapBegin + block.offset;
  }

  [[noreturn]] static void fail(const char* reason) {
    fprintf(stderr, "[Gravel] Constants: %s\n", reason);
    std::_Exit(1);
  }

  // Report it like a failed submit: the next acquire returns it and UE stops.
  void lose(VkResult result) {
    fprintf(stderr, "[Gravel] Constants: the GPU does not finish: %d\n", result);
    submitStatus(VK_ERROR_DEVICE_LOST);
    lost = true;
  }

  void track(VkDeviceSize offset, VkDeviceSize bytes) {
    // A new block starts at the cursor, behind some alignment or at zero. A draw that keeps
    // its constants names an older block.
    const auto ahead = (offset - head) % size;
    uint64_t begin;
    if (ahead < margin) {
      begin = head + ahead;
      head = begin + bytes;
    } else {
      begin = head + ahead - size;
    }
    updated = std::min(updated, begin);
    floor = std::min(floor, begin);
  }

  // Before vkUpdateDescriptorSets. True when no other uniform buffer is among the writes.
  bool observe(uint32_t count, const VkWriteDescriptorSet* writes) {
    std::lock_guard lock(ringMutex);
    const VkBuffer buffer = ringBuffer;
    if (!buffer) return false;
    bool only = true;
    for (uint32_t i = 0; i < count; ++i) {
      const auto& w = writes[i];
      if (w.descriptorType != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER) continue;
      for (uint32_t j = 0; j < w.descriptorCount; ++j) {
        const auto& block = w.pBufferInfo[j];
        if (block.buffer == buffer)
          track(block.offset, block.range == VK_WHOLE_SIZE ? size - block.offset : block.range);
        else
          only = false;
      }
    }
    if (head + margin > floor + size && !lost) makeRoom();
    return only;
  }

  // At vkCmdBindDescriptorSets. UE updates the sets of a draw right before it binds them.
  void record(VkCommandBuffer cmd) {
    std::lock_guard lock(ringMutex);
    if (updated == none) return;
    auto it = std::find_if(recordings.begin(), recordings.end(), [cmd](const auto& r) { return r.cmd == cmd; });
    if (it == recordings.end()) recordings.push_back({cmd, updated});
    else it->low = std::min(it->low, updated);
    updated = none;
  }

  // After a successful vkQueueSubmit.
  template<class Route> void submitting(VkQueue target, uint32_t count, const VkSubmitInfo* submits, const Route& route) {
    std::lock_guard lock(ringMutex);
    if (!ringBuffer || lost) return;
    use(target, route);
    for (uint32_t i = 0; i < count; ++i) {
      for (uint32_t j = 0; j < submits[i].commandBufferCount; ++j) {
        const auto cmd = submits[i].pCommandBuffers[j];
        auto it = std::find_if(recordings.begin(), recordings.end(), [cmd](const auto& r) { return r.cmd == cmd; });
        if (it == recordings.end()) continue;
        submitted = std::min(submitted, it->low);
        recordings.erase(it);
      }
    }
    if (submitted != none && head - submitted > piece) fence(false);
  }

  // After every vkQueuePresentKHR, whatever it returned.
  template<class Route> void present(VkQueue target, const Route& route) {
    std::lock_guard lock(ringMutex);
    if (!ringBuffer || lost) return;
    use(target, route);
    if (submitted != none) fence(true);
    largestFrame = std::max(largestFrame, head - frameStart);
    largestHeld = std::max(largestHeld, head - lowest());
    frameStart = head;
    while (!lost && std::count_if(batches.begin(), batches.end(), [](const auto& b) { return b.frame; }) > framesInFlight)
      retire();
    if (report && ++presents == 300) {
      fprintf(stderr, "[Gravel] Constants: largest frame %.1f MiB, most held %.1f of %u MiB, %u waits, %.1f ms\n",
              double(largestFrame) / (1 << 20), double(largestHeld) / (1 << 20), size >> 20, waits, waited);
      presents = waits = 0;
      largestFrame = largestHeld = 0;
      waited = 0;
    }
  }

  // Before vkDestroyDevice, which needs an idle device anyway.
  void close(VkDevice closing) {
    std::lock_guard lock(ringMutex);
    if (!device || closing != device) return;
    for (const auto& batch : batches) vkDestroyFence(device, batch.fence, nullptr);
    for (auto unused : spare) vkDestroyFence(device, unused, nullptr);
    // Already restored if the uploader was ever created.
    resizeCode(shipped);
    ringBuffer = VK_NULL_HANDLE;
    *this = {};
  }

private:
  template<class Route> void use(VkQueue target, const Route& route) {
    queue = target;
    submit = route.submit;
    wait = route.wait;
  }

  uint64_t lowest() const {
    auto low = std::min({head, updated, submitted});
    for (const auto& r : recordings) low = std::min(low, r.low);
    for (const auto& b : batches) low = std::min(low, b.low);
    return low;
  }

  void makeRoom() {
    for (;;) {
      floor = lowest();
      if (lost || head + margin <= floor + size) return;
      if (!batches.empty()) retire();
      else if (submitted != none) fence(false);
      else fail("one command buffer needs more than the ring holds");
    }
  }

  // Everything submitted so far is finished when this fence is.
  void fence(bool frame) {
    VkFence next;
    if (spare.empty()) {
      VkFenceCreateInfo info{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
      if (const auto result = vkCreateFence(device, &info, nullptr, &next); result != VK_SUCCESS) return lose(result);
    } else {
      next = spare.back();
      spare.pop_back();
    }
    // One empty submission, not none: the presenter of gravel-enhance.so can queue that without blocking.
    VkSubmitInfo empty{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    const auto result = submit(queue, 1, &empty, next);
    batches.push_back({next, submitted, frame});
    submitted = none;
    if (result != VK_SUCCESS) lose(result);
  }

  void retire() {
    const auto oldest = batches.front().fence;
    auto result = wait(device, 1, &oldest, VK_TRUE, 0);
    if (result == VK_TIMEOUT) {
      const auto start = std::chrono::steady_clock::now();
      // Several short waits, so that a stopped process does not use up the limit.
      for (int second = 0; result == VK_TIMEOUT && second < 10; ++second)
        result = wait(device, 1, &oldest, VK_TRUE, 1000000000);
      ++waits;
      waited += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    }
    if (result == VK_SUCCESS) result = vkResetFences(device, 1, &oldest);
    if (result != VK_SUCCESS) return lose(result);
    spare.push_back(oldest);
    batches.pop_front();
  }
} constantRing;
