#pragma once
// What the files of this folder share. The scene lives in UE's translated world: centimetres, camera near the origin.
#include "core.hpp"
#include "sotr/memory.hpp"
#include "sotr/sync.hpp"
#include <initializer_list>
#include <span>
#include <vector>

namespace gravel::rays {
enum Kind : uint32_t { Unmarked, Static, Captured, Skipped }; // Two bits in the marks of rays_inspect.comp.
constexpr uint32_t viewRows = 59; // UE's vertex shaders declare the View block up to PreViewTranslation.
constexpr uint32_t mostTriangles = 1u << 20; // Captured ones in one frame. The busiest traced one had 0.7 M.

// One module stops for good, with a line that says why.
bool working();
void stop(const char* why, int code = 0);

// world.cpp
struct Mesh {
    VkBuffer indices{}, positions{};
    VkDeviceSize indexAt{}, positionAt{};
    uint32_t count{}, base{};
    uint64_t wide{};
    bool operator==(const Mesh&) const = default;
};
// Draws belong to the next build() on the same command buffer.
bool place(VkCommandBuffer, const Mesh&, VkDeviceAddress rows); // False: its data did not come from an upload, capture it.
VkDeviceAddress reserve(VkCommandBuffer, uint32_t triangles);   // 36 bytes for each, or 0 when there is no room.
VkDeviceAddress addressOf(const VkDescriptorBufferInfo&);
VkPipeline compile(const uint32_t* code, size_t bytes, VkPipelineLayout);
VkPipelineLayout pushLayout(VkDescriptorSetLayout, uint32_t bytes, VkShaderStageFlags);
struct Tally {
    uint32_t placed{}, meshes{}, waiting{}, captures{}, triangles{}, refused{};
    VkDeviceSize used{};
};
struct Scene {
    VkAccelerationStructureKHR structure{};
    uint64_t build{}, frame{}; // Its number from 1 on, and sotr::frameValue() then.
    VkDescriptorBufferInfo view{}; // UE's, valid for the command buffer of the build only.
    Tally tally;
};
const Scene& scene(); // As of the last build().
constexpr uint32_t cameraSlots = 4;
constexpr VkDeviceSize cameraBytes = viewRows * 16;
VkDescriptorBufferInfo cameraOf(uint64_t build); // Its first `viewRows` rows of UE's View block, for the last few builds.
void setView(const VkDescriptorBufferInfo&);
void restWorld(); // As rest().
void closeWorld();

// inspect.cpp, only with GRAVEL_RAYS=check.
bool checking();
VkDeviceAddress marks(); // One word per pixel, `markWidth` of them in a row.
constexpr uint32_t markWidth = 3840, markHeight = 2160;
struct Verdict { // Of the last 300 frames. The counts are those of rays_inspect.comp.
    uint64_t counts[16]{};
    uint32_t number{};
};
const Verdict& verdict();
void closeInspection();

// occlusion.cpp, sun.cpp
void restOcclusion();
void restSun();
void closeOcclusion();
void closeSun();

// timing.cpp
enum class Stage : uint32_t { Meshes, Instances, Rays, Settle, Blur, Fill, Sun, Shade, Count };
void frameTiming(); // Before the stages of a build and what follows it.
void begin(VkCommandBuffer, Stage);
void end(VkCommandBuffer, Stage);
double milliseconds(Stage); // Per frame, over the last 300.
void closeTiming();

// screen.cpp: compute passes over UE's picture.
constexpr uint32_t mostSide = 8192;
struct Code { const uint32_t* words; size_t bytes; };
struct Kernel { // Passes that share their descriptors and constants.
    VkDescriptorSetLayout set{};
    VkPipelineLayout layout{};
    std::vector<VkDescriptorType> slots; // By binding.
    std::vector<VkPipeline> passes;
};
struct Slot { // The part that its type needs. The ray scene needs none.
    VkDescriptorImageInfo image{};
    VkDescriptorBufferInfo buffer{};
};
struct Turn { const Picture& picture; VkImageLayout ours; };
struct Wanted { const Picture& picture; VkFormat format; };
bool make(Kernel&, std::vector<VkDescriptorType> slots, uint32_t constants, std::initializer_list<Code>);
void destroy(Kernel&); // The GPU no longer uses it.
void bind(VkCommandBuffer, const Kernel&, std::span<const Slot>, const void* constants, uint32_t bytes);
void run(VkCommandBuffer, const Kernel&, uint32_t pass, Stage, VkExtent2D pixels);
void turn(VkCommandBuffer, std::span<const Turn>, sotr::Use from, sotr::Use to, bool back); // UE's layouts to ours, or back.
// Why the shaders must not read these, or null: they read every pixel of the rendered part and none outside of it.
const char* refusal(const VkRect2D&, std::initializer_list<Wanted>);
// A view for one frame, of level 0 and in the image's own format: for depth and stencil only the depth. What UE or a
// check hands over can be a view of both aspects, which RADV reads as 64 bits, past the end of the image.
VkImageView ownView(const Picture&);
constexpr sotr::Use anyUse{VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT};
} // namespace gravel::rays
