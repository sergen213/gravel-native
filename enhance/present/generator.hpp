#pragma once
#include "core.hpp"
#include <span>

// FSR frame interpolation of finished pictures. Only UE's RHI thread calls this.
namespace gravel::generator {
constexpr uint32_t most = 2; // Images between two rendered ones.

// While UE records: remember the picture without the interface. Makes everything that depends on the sizes.
bool keep(VkCommandBuffer, const Prepared&, const Picture& backBuffer, uint32_t images);

struct Turn {
    bool any;        // Something was kept for this picture: record() has to run, or the next frame has no history.
    uint32_t images; // That may be shown in front of it.
};
// Once per present, for a finished picture of this kind.
Turn take(VkExtent2D, VkFormat);

struct Screen {
    VkImage image;
    VkExtent2D size;
};
// The images for these screens, evenly in time, ready to be presented. `finished` has the interface, in the layout
// TRANSFER_SRC_OPTIMAL, with sampled usage. False: the commands are of no use, and nothing is generated any more.
bool record(VkCommandBuffer, VkImage finished, std::span<const Screen>);
void release(); // Not needed for now. The memory goes back with a collect() that follows, once per present.
void collect();
void close(); // The device is idle.
} // namespace gravel::generator
