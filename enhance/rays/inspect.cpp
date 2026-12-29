#include "scene.hpp"
#include "rays_inspect.comp.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

// The proof that the ray scene is UE's scene: follows the camera's rays and compares with UE's depth. Not for playing.
namespace gravel::rays {
namespace {
constexpr uint32_t parts = 8, window = 300, slots = 16; // Slots as in rays_inspect.comp.
constexpr VkDeviceSize countBytes = slots * sizeof(uint32_t);
struct Push {
    VkDeviceAddress view, marks, results;
    VkOffset2D offset;
    VkExtent2D size;
    uint32_t width, draw;
};
struct Inspection {
    VkDescriptorSetLayout set{};
    VkPipelineLayout layout{};
    VkPipeline pipeline{};
    sotr::Block marks, results, counts, picture;
    uint64_t uses[parts]{}, pictureUse{};
    VkExtent2D pictureSize{};
    uint32_t part{}, frames{}, pictures{};
    uint64_t sum[slots]{};
    bool ready{}, cleared{}, refused{};
    Verdict verdict;
} state;

bool open() {
    if (state.ready) return true;
    const auto& gpu = device();
    constexpr VkBufferUsageFlags words = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                                         VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    constexpr VkMemoryPropertyFlags cached = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                             VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    constexpr VkDeviceSize pixels = VkDeviceSize(markWidth) * markHeight * 4;
    const VkDescriptorSetLayoutBinding bindings[]{
        {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT},
        {1, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT}};
    const VkDescriptorSetLayoutCreateInfo set{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr,
                                              VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                              uint32_t(std::size(bindings)), bindings};
    const bool made = createBlock(gpu, pixels, words, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, state.marks) &&
        createBlock(gpu, countBytes + pixels, words, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, state.results) &&
        createBlock(gpu, parts * countBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, cached, state.counts) &&
        vkCreateDescriptorSetLayout(gpu.device, &set, nullptr, &state.set) == VK_SUCCESS;
    if (made) state.layout = pushLayout(state.set, sizeof(Push), VK_SHADER_STAGE_COMPUTE_BIT);
    if (state.layout) state.pipeline = compile(rays_inspect, sizeof(rays_inspect), state.layout);
    if (!state.pipeline) {
        stop("no resources for the check");
        return false;
    }
    return state.ready = true;
}
const char* folder() {
    static const char* value = std::getenv("GRAVEL_RAYS_PICTURES");
    return value && *value ? value : nullptr;
}

// Left UE's depth, right the rays': grey agrees, red is too near, blue too far or nothing, green is not in the ray scene
// (foliage, cut-out materials), pink was drawn by something that the bridge did not see.
void savePicture() {
    const auto [width, height] = state.pictureSize;
    std::vector<uint8_t> out(size_t(width) * height * 6);
    const auto* in = reinterpret_cast<const uint32_t*>(state.picture.map);
    for (uint32_t y = 0; y < height; ++y)
        for (uint32_t x = 0; x < width; ++x) {
            const uint32_t word = in[size_t(y) * width + x], slot = word >> 16;
            const auto near = uint8_t(word), ray = uint8_t(word >> 8);
            auto* left = &out[(size_t(y) * width * 2 + x) * 3];
            auto* right = left + size_t(width) * 3;
            std::array<uint8_t, 3> color{ray, ray, ray};
            if (slot == 13) color = {255, 0, 255};
            else if (slot >= 6 && slot < 9) color = {0, uint8_t(64 + near / 2), 0};
            else if (slot < 6 && slot % 3 == 1) color = {255, uint8_t(ray / 2), 0};
            else if (slot < 6 && slot % 3 == 2) color = {0, uint8_t(ray / 2), 255};
            std::memset(left, near, 3);
            std::memcpy(right, color.data(), 3);
        }
    const auto path = std::string(folder()) + "/rays-" + std::to_string(state.pictures++) + ".ppm";
    std::FILE* file = std::fopen(path.c_str(), "wb");
    if (!file) return;
    std::fprintf(file, "P6 %u %u 255\n", 2 * width, height);
    std::fwrite(out.data(), 1, out.size(), file);
    std::fclose(file);
    std::fprintf(stderr, "[Gravel] Ray check picture: %s\n", path.c_str());
}
void report() {
    const auto* n = state.sum;
    const auto share = [](uint64_t part, uint64_t whole) { return whole ? 100.0 * double(part) / double(whole) : 0.0; };
    uint64_t kinds[3]{}, all = n[12] + n[13];
    for (uint32_t i = 0; i < 9; ++i) kinds[i / 3] += n[i], all += n[i];
    const uint64_t judged = kinds[0] + kinds[1], agreed = n[0] + n[3];
    const auto& t = scene().tally;
    const bool enough = judged * 20 > all; // A menu or a film shows too little of the world.
    std::fprintf(stderr, "[Gravel] Ray check: %s, %.2f%% of the judged pixels agree within 1%% (%u frames, %.1f%% of the picture judged)\n",
                 !enough ? "NOT ENOUGH TO JUDGE" : agreed >= judged * 0.98 ? "PASS" : "FAIL", share(agreed, judged),
                 state.frames, share(judged, all));
    std::fprintf(stderr, "[Gravel]   static %.2f%% (near %.2f, far %.2f) of %.1f%%; captured %.2f%% (near %.2f, far %.2f) of %.1f%%; "
                 "in front of the right surface %.2f%%; not judged: foliage and cut-outs %.1f%%, sky %.1f%%, unseen draws %.2f%%\n",
                 share(n[0], kinds[0]), share(n[1], kinds[0]), share(n[2], kinds[0]), share(kinds[0], all),
                 share(n[3], kinds[1]), share(n[4], kinds[1]), share(n[5], kinds[1]), share(kinds[1], all),
                 share(n[14], judged), share(kinds[2], all), share(n[12], all), share(n[13], all));
    std::fprintf(stderr, "[Gravel]   what the occlusion asks the scene is wrong for %.3f%% of the solid pixels and %.2f%% of the others\n",
                 share(n[9], judged), share(n[10], kinds[2]));
    std::fprintf(stderr, "[Gravel]   last frame: %u static draws, %u meshes kept (%.1f MiB), %u waiting; %u captured draws, "
                 "%u triangles, %u without room\n",
                 t.placed, t.meshes, double(t.used) / (1 << 20), t.waiting, t.captures, t.triangles, t.refused);
    std::memcpy(state.verdict.counts, state.sum, sizeof(state.sum));
    ++state.verdict.number;
    std::memset(state.sum, 0, sizeof(state.sum));
    state.frames = 0;
}
// What the GPU has finished since the last frame.
void collect() {
    for (uint32_t i = 0; i < parts; ++i) {
        if (!state.uses[i] || !sotr::completed(state.uses[i])) continue;
        state.uses[i] = 0;
        uint32_t counts[slots];
        std::memcpy(counts, state.counts.map + i * countBytes, sizeof(counts));
        for (uint32_t k = 0; k < slots; ++k) state.sum[k] += counts[k];
        if (++state.frames == window) report();
    }
    if (state.pictureUse && sotr::completed(state.pictureUse)) {
        state.pictureUse = 0;
        savePicture();
    }
}
} // namespace

bool checking() {
    static const bool value = [] { const char* v = std::getenv("GRAVEL_RAYS"); return v && !std::strcmp(v, "check"); }();
    return value;
}
const Verdict& verdict() { return state.verdict; }
VkDeviceAddress marks() { return state.cleared ? state.marks.address : 0; }

bool inspect(VkCommandBuffer cmd, const Picture& depth, const VkRect2D& rect) {
    if (!checking() || !working() || !open()) return false;
    collect();
    const auto& gpu = device();
    const auto part = state.part;
    const bool fits = rect.offset.x >= 0 && rect.offset.y >= 0 && rect.extent.width && rect.extent.height &&
                      rect.offset.x + rect.extent.width <= std::min(depth.size.width, markWidth) &&
                      rect.offset.y + rect.extent.height <= std::min(depth.size.height, markHeight);
    if (!depth.image || depth.format != VK_FORMAT_D32_SFLOAT_S8_UINT || !fits) {
        if (!std::exchange(state.refused, true))
            std::fprintf(stderr, "[Gravel] Ray check: no usable depth buffer for %ux%u\n", rect.extent.width, rect.extent.height);
        return false;
    }
    constexpr sotr::Use fragment{VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                                 VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT};
    const auto clear = [&] {
        vkCmdFillBuffer(cmd, state.marks.buffer, 0, VK_WHOLE_SIZE, 0);
        sotr::barrier(cmd, sotr::transferWrite, fragment);
        state.cleared = true;
    };
    if (!state.cleared || state.uses[part]) { // The first frame, or the GPU is far behind.
        sotr::barrier(cmd, fragment | sotr::computeRead, sotr::transferWrite);
        clear();
        return false;
    }

    const auto view = ownView(depth);
    if (!view) return false;

    const bool draw = folder() && !state.pictureUse && state.pictures < 20 && (state.frames == window / 2 || !state.pictures);
    if (draw && (state.pictureSize.width != rect.extent.width || state.pictureSize.height != rect.extent.height)) {
        retire(gpu, state.picture);
        state.pictureSize = rect.extent;
        createBlock(gpu, VkDeviceSize(rect.extent.width) * rect.extent.height * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                    state.picture);
    }
    constexpr auto shown = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    constexpr VkImageSubresourceRange both{VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1, 0, 1};
    constexpr sotr::Use any{VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT};
    const auto turn = [&](sotr::Use from, sotr::Use to, bool back) {
        const auto memory = sotr::memoryBarrier(from, to);
        const auto image = sotr::imageBarrier(depth.image, back ? shown : depth.layout, back ? depth.layout : shown, from, to, both);
        sotr::barrier(cmd, {&memory, 1}, {&image, depth.layout == shown ? 0u : 1u});
    };
    turn(sotr::anyWrite, any, false);
    vkCmdFillBuffer(cmd, state.results.buffer, 0, countBytes, 0);
    sotr::barrier(cmd, sotr::transferWrite, sotr::computeRead | sotr::computeWrite);
    const VkDescriptorImageInfo image{{}, view, shown};
    const VkWriteDescriptorSetAccelerationStructureKHR structure{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
                                                                 nullptr, 1, &scene().structure};
    const VkWriteDescriptorSet writes[]{
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, {}, 0, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &image},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, &structure, {}, 1, 0, 1, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR}};
    vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, state.layout, 0, uint32_t(std::size(writes)), writes);
    const Push push{addressOf(scene().view), state.marks.address, state.results.address, rect.offset, rect.extent, markWidth, draw};
    vkCmdPushConstants(cmd, state.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, state.pipeline);
    vkCmdDispatch(cmd, (rect.extent.width + 7) / 8, (rect.extent.height + 7) / 8, 1);
    sotr::barrier(cmd, sotr::computeWrite, sotr::transferRead | sotr::transferWrite);
    const VkBufferCopy counts{0, part * countBytes, countBytes};
    vkCmdCopyBuffer(cmd, state.results.buffer, state.counts.buffer, 1, &counts);
    const auto use = sotr::frameValue();
    if (draw && state.picture.buffer) {
        const VkBufferCopy pixels{countBytes, 0, state.picture.size};
        vkCmdCopyBuffer(cmd, state.results.buffer, state.picture.buffer, 1, &pixels);
        state.pictureUse = use;
    }
    clear();
    turn(sotr::transferWrite, any | sotr::hostRead, true);
    state.uses[part] = use;
    state.part = (part + 1) % parts;
    return true;
}

void closeInspection() {
    const auto handle = device().device;
    vkDestroyPipeline(handle, state.pipeline, nullptr);
    vkDestroyPipelineLayout(handle, state.layout, nullptr);
    vkDestroyDescriptorSetLayout(handle, state.set, nullptr);
    for (auto* block : {&state.marks, &state.results, &state.counts, &state.picture})
        if (block->buffer) destroyBlock(handle, *block);
    state = {};
}
} // namespace gravel::rays
