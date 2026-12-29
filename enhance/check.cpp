#include "check.hpp"

// Opens the library twice on the card, ends frames with and without work, and leaves nothing behind.
int main() {
  for (const bool rays : {false, true}) {
    check::Gpu gpu(rays);
    const auto& can = gpu.abilities;
    check::require(can.fsr3 && can.fsr4 && can.generation && can.antiLag && can.cortao, "abilities of an RX 7900 XTX");
    check::require(can.rays == rays, "rays only when asked for");
    const VkFenceCreateInfo info{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence;
    check::require(vkCreateFence(gpu.device, &info, nullptr, &fence), "vkCreateFence");
    for (int frame = 0; frame < 200; ++frame) {
      const VkSubmitInfo empty{VK_STRUCTURE_TYPE_SUBMIT_INFO};
      if (frame % 2) {
        check::require(gravel::submit(gpu.queue, 1, &empty, fence), "submit");
        check::require(vkWaitForFences(gpu.device, 1, &fence, VK_TRUE, 1000000000), "UE's fence");
        vkResetFences(gpu.device, 1, &fence);
      }
      check::require(gravel::framePresented(gpu.queue), "framePresented");
    }
    check::require(gravel::waitIdle(gpu.device), "waitIdle");
    vkDestroyFence(gpu.device, fence, nullptr);
    if (const int bad = gpu.finish()) return bad;
  }
  std::puts("core: ok");
}
