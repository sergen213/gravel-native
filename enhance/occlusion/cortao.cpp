#include "core.hpp"
#include "sotr/memory.hpp"
#include "sotr/sync.hpp"
#include "cortao_prepass.comp.h"
#include "cortao_main.comp.h"
#include "cortao_filter.comp.h"
#include "cortao_upsample.comp.h"
#include "cortao_table.h"

#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstring>
#include <iterator>

namespace gravel::occlusion {
namespace {
constexpr VkDescriptorType bindings[]{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
    VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE};
struct Frame {
    uint32_t packedResolution, mipCount, seed;
    uint32_t mipOffset[9]; // End offset of the final mip gives the word count of all levels.
    VkRect2D rect;
};
static_assert(sizeof(Frame) == 64 && sizeof(occluders) == 24 * 24 * 16 * 2);

// Keep the packed mip chain in one allocation. No image recreation
// or descriptor indexing is needed when dynamic resolution changes.
constexpr Frame frameFor(uint32_t width, uint32_t height) {
    Frame frame{width | (height << 16), std::clamp<uint32_t>(std::bit_width(std::min(width, height) / 64u), 1, 8)};
    for (uint32_t i = 0; i < frame.mipCount; ++i)
        frame.mipOffset[i + 1] = frame.mipOffset[i] + (width >> i) * (height >> i);
    return frame;
}
static_assert(frameFor(257, 259).mipOffset[3] == 257 * 259 + 128 * 129 + 64 * 64);
static_assert(frameFor(1, 1).mipOffset[1] == 1);

struct Renderer {
    VkDevice device{};
    VkDescriptorSetLayout set{};
    VkPipelineLayout layout{};
    VkPipeline passes[4]{}; // Depth levels, visibility, filter, full size.
    uint32_t seed{};
    sotr::Block table, scratch;
    bool failed{}, refused{};
} ao;

void check(VkResult status) {
    if (status != VK_SUCCESS) throw status;
}
bool refuse(const char* why) {
    if (!ao.refused) std::fprintf(stderr, "[Gravel] CORTAO: %s; keeping UE's ambient occlusion\n", why);
    ao.refused = true;
    return false;
}

void initialize() {
    const auto& gpu = device();
    ao.device = gpu.device;
    constexpr VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (!createBlock(gpu, sizeof(occluders), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, ao.table) &&
        !createBlock(gpu, sizeof(occluders), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host, ao.table)) throw VK_ERROR_OUT_OF_DEVICE_MEMORY;
    std::memcpy(ao.table.map, occluders, sizeof(occluders));

    VkDescriptorSetLayoutBinding slots[std::size(bindings)]{};
    for (uint32_t i = 0; i < std::size(slots); ++i) slots[i] = {i, bindings[i], 1, VK_SHADER_STAGE_COMPUTE_BIT};
    VkDescriptorSetLayoutCreateInfo set{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    set.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
    set.bindingCount = std::size(slots);
    set.pBindings = slots;
    check(vkCreateDescriptorSetLayout(ao.device, &set, nullptr, &ao.set));
    VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    const VkPushConstantRange constants{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Frame)};
    layout.setLayoutCount = 1;
    layout.pSetLayouts = &ao.set;
    layout.pushConstantRangeCount = 1;
    layout.pPushConstantRanges = &constants;
    check(vkCreatePipelineLayout(ao.device, &layout, nullptr, &ao.layout));
    auto compile = [&](const auto& code, VkPipeline& pipeline) {
        VkShaderModuleCreateInfo module{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        module.codeSize = sizeof(code);
        module.pCode = code;
        VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        info.layout = ao.layout;
        info.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        info.stage.pName = "main";
        check(vkCreateShaderModule(ao.device, &module, nullptr, &info.stage.module));
        auto status = vkCreateComputePipelines(ao.device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline);
        vkDestroyShaderModule(ao.device, info.stage.module, nullptr);
        check(status);
    };
    compile(cortao_prepass, ao.passes[0]);
    compile(cortao_main, ao.passes[1]);
    compile(cortao_filter, ao.passes[2]);
    compile(cortao_upsample, ao.passes[3]);
}

constexpr bool holds(const Picture& picture, const VkRect2D& rect) {
    return picture.image && picture.view && rect.offset.x >= 0 && rect.offset.y >= 0 &&
           uint64_t(rect.offset.x) + rect.extent.width <= picture.size.width &&
           uint64_t(rect.offset.y) + rect.extent.height <= picture.size.height;
}
constexpr bool readable(VkImageLayout layout) {
    return layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL || layout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL ||
           layout == VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL || layout == VK_IMAGE_LAYOUT_GENERAL;
}
} // namespace

bool cortao(VkCommandBuffer cmd, const Picture& depth, const Picture& normals, VkDescriptorBufferInfo view,
            const VkRect2D& rect, const Picture& target) {
    if (ao.failed) return false;
    const uint32_t width = (rect.extent.width + 1) / 2, height = (rect.extent.height + 1) / 2;
    if (!width || !height || !holds(depth, rect) || !holds(normals, rect) || !holds(target, rect))
        return refuse("an image is missing or smaller than the rendered part");
    if (target.format != VK_FORMAT_R8_UNORM) return refuse("the target is not R8");
    if (!view.buffer || view.range < 28 * 16) return refuse("the View block is too short");
    Frame frame = frameFor(width, height);
    const VkDeviceSize bytes = (VkDeviceSize(frame.mipOffset[frame.mipCount]) + 2 * VkDeviceSize(width) * height) * sizeof(uint32_t);
    try {
        if (!ao.device) {
            if (!vkCmdPushDescriptorSetKHR) throw VK_ERROR_EXTENSION_NOT_PRESENT;
            initialize();
        }
        if (ao.scratch.size < bytes) {
            retire(device(), ao.scratch);
            if (!createBlock(device(), bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, ao.scratch))
                throw VK_ERROR_OUT_OF_DEVICE_MEMORY;
            std::fprintf(stderr, "[Gravel] CORTAO: %ux%u visibility, %u depth levels\n", width, height, frame.mipCount);
        }
    } catch (VkResult status) {
        ao.failed = true;
        std::fprintf(stderr, "[Gravel] CORTAO off (%d); keeping UE's ambient occlusion\n", status);
        return false;
    }

    // Another sample pattern every frame, for the temporal filter behind it.
    ao.seed = ao.seed * 1664525u + 1013904223u;
    frame.seed = ao.seed;
    frame.rect = rect;

    // UE's layouts, and ours in between. Both aspects of a depth buffer change together.
    constexpr VkImageAspectFlags both = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
    const auto depthLayout = readable(depth.layout) ? depth.layout : VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    const auto normalLayout = readable(normals.layout) ? normals.layout : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    struct Change { const Picture& picture; VkImageLayout ours; VkImageAspectFlags aspect; };
    const Change changes[]{{target, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_ASPECT_COLOR_BIT},
        {depth, depthLayout, depth.format == VK_FORMAT_D32_SFLOAT ? VkImageAspectFlags(VK_IMAGE_ASPECT_DEPTH_BIT) : both},
        {normals, normalLayout, VK_IMAGE_ASPECT_COLOR_BIT}};
    const auto change = [&](sotr::Use from, sotr::Use to, bool back) {
        const auto memory = sotr::memoryBarrier(from, to);
        VkImageMemoryBarrier2 images[std::size(changes)];
        uint32_t count = 0;
        for (const auto& [picture, ours, aspect] : changes)
            if (picture.layout != ours)
                images[count++] = sotr::imageBarrier(picture.image, back ? ours : picture.layout, back ? picture.layout : ours,
                                                     from, to, {aspect, 0, 1, 0, 1});
        sotr::barrier(cmd, {&memory, 1}, {images, count});
    };
    constexpr auto ours = sotr::computeRead | sotr::computeWrite | sotr::uniformRead;
    constexpr sotr::Use anyUse{VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT};
    change(sotr::anyWrite, ours, false);

    const VkDescriptorImageInfo source{VK_NULL_HANDLE, depth.view, depthLayout};
    const VkDescriptorImageInfo surface{VK_NULL_HANDLE, normals.view, normalLayout};
    const VkDescriptorImageInfo result{VK_NULL_HANDLE, target.view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorBufferInfo scratch{ao.scratch.buffer, 0, bytes}, table{ao.table.buffer, 0, sizeof(occluders)};
    view.range = 28 * 16;
    VkWriteDescriptorSet writes[std::size(bindings)]{};
    for (uint32_t i = 0; i < std::size(writes); ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = bindings[i];
    }
    writes[0].pBufferInfo = &view;
    writes[1].pImageInfo = &source;
    writes[2].pBufferInfo = &scratch;
    writes[3].pBufferInfo = &table;
    writes[4].pImageInfo = &result;
    writes[5].pImageInfo = &surface;
    vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ao.layout, 0, std::size(writes), writes);
    vkCmdPushConstants(cmd, ao.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(frame), &frame);
    const VkExtent2D areas[]{{width, height}, {width, height}, {(width + 1) / 2, (height + 1) / 2}, rect.extent};
    for (uint32_t i = 0; i < std::size(areas); ++i) {
        if (i) sotr::barrier(cmd, sotr::computeWrite, sotr::computeRead | sotr::computeWrite);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ao.passes[i]);
        vkCmdDispatch(cmd, (areas[i].width + 7) / 8, (areas[i].height + 7) / 8, 1);
    }
    change(sotr::computeWrite, anyUse, true);
    return true;
}

void close() {
    if (ao.device) {
        for (auto pipeline : ao.passes) vkDestroyPipeline(ao.device, pipeline, nullptr);
        vkDestroyPipelineLayout(ao.device, ao.layout, nullptr);
        vkDestroyDescriptorSetLayout(ao.device, ao.set, nullptr);
        destroyBlock(ao.device, ao.scratch);
        destroyBlock(ao.device, ao.table);
    }
    ao = {};
}
} // namespace gravel::occlusion
