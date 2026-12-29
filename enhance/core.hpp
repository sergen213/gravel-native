#pragma once
// What the module folders share inside gravel-enhance.so.
#include "sotr/render.hpp"
#include "enhance.hpp"
#include <mutex>

namespace gravel {
// Valid from open() to close().
const sotr::Device& device();
uint32_t queueFamily();
// Held for every call on a queue. The same thread may take it again.
std::recursive_mutex& queueAccess();

namespace occlusion {
void close(); // The device is idle.
}
namespace presenter {
// UE's submits. May hold one until a flip is out. Takes queueAccess() itself, after its own lock, so call it without.
VkResult submit(VkQueue, uint32_t count, const VkSubmitInfo*, VkFence);
VkResult drain(); // Sends what is held and waits for outstanding flips.
void close(); // The device is idle.
}
} // namespace gravel
