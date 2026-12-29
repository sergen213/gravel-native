#pragma once
// What inputs.cpp and upscaler.cpp share.
#include "core.hpp"
#include "sotr/memory.hpp"
#include <initializer_list>
#include <span>
#include <vector>

namespace gravel {
inline bool same(VkExtent2D a, VkExtent2D b) { return a.width == b.width && a.height == b.height; }

// As sotr::createPicture, with more usages.
inline bool createImage(VkExtent2D size, VkFormat format, VkImageUsageFlags transfer, sotr::Picture& out) {
    const auto& d = device();
    out = {};
    VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = format;
    info.extent = {size.width, size.height, 1};
    info.mipLevels = info.arrayLayers = 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | transfer;
    auto& image = out.image;
    image.size = size;
    image.format = format;
    if (vkCreateImage(d.device, &info, nullptr, &image.image) != VK_SUCCESS) return false;
    VkMemoryRequirements needs;
    vkGetImageMemoryRequirements(d.device, image.image, &needs);
    out.memory = sotr::allocateMemory(d, needs, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    view.image = image.image;
    view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view.format = format;
    view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (out.memory && vkBindImageMemory(d.device, image.image, out.memory, 0) == VK_SUCCESS &&
        vkCreateImageView(d.device, &view, nullptr, &image.view) == VK_SUCCESS) return true;
    sotr::destroyPicture(d.device, out);
    return false;
}

// A compute shader with groups of 8x8. Its descriptors are pushed, so none can still be in use.
class Pass {
public:
    struct Resource {
        VkDescriptorImageInfo image{};
        VkDescriptorBufferInfo buffer{};
        Resource(VkImageView view, VkImageLayout layout) : image{VK_NULL_HANDLE, view, layout} {}
        Resource(const VkDescriptorBufferInfo& b) : buffer(b) {}
    };

    explicit operator bool() const { return pipeline; }
    bool open(std::span<const uint32_t> code, std::initializer_list<VkDescriptorType> bindings, uint32_t constantBytes) {
        const auto vk = device().device;
        types = bindings;
        constants = constantBytes;
        std::vector<VkDescriptorSetLayoutBinding> list;
        for (const auto type : types) list.push_back({uint32_t(list.size()), type, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
        const VkDescriptorSetLayoutCreateInfo sets{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr,
                                                   VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                                   uint32_t(list.size()), list.data()};
        const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, constants};
        const VkPipelineLayoutCreateInfo layouts{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &set, constants ? 1u : 0u, &range};
        const VkShaderModuleCreateInfo module{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, code.size_bytes(), code.data()};
        VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        info.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, {}, "main"};
        if (vkCmdPushDescriptorSetKHR && vkCreateDescriptorSetLayout(vk, &sets, nullptr, &set) == VK_SUCCESS &&
            vkCreatePipelineLayout(vk, &layouts, nullptr, &layout) == VK_SUCCESS &&
            vkCreateShaderModule(vk, &module, nullptr, &info.stage.module) == VK_SUCCESS) {
            info.layout = layout;
            if (vkCreateComputePipelines(vk, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline) != VK_SUCCESS) pipeline = {};
            vkDestroyShaderModule(vk, info.stage.module, nullptr);
        }
        if (!pipeline) close();
        return pipeline;
    }
    void close() { // The device is idle.
        const auto vk = device().device;
        vkDestroyPipeline(vk, pipeline, nullptr);
        vkDestroyPipelineLayout(vk, layout, nullptr);
        vkDestroyDescriptorSetLayout(vk, set, nullptr);
        *this = {};
    }
    void run(VkCommandBuffer cb, std::initializer_list<Resource> resources, const void* values, VkExtent2D size) const {
        VkWriteDescriptorSet writes[8];
        uint32_t count = 0;
        for (const auto& r : resources) {
            writes[count] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, count, 0, 1, types[count], &r.image, &r.buffer};
            ++count;
        }
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdPushDescriptorSetKHR(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, count, writes);
        if (constants) vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, constants, values);
        vkCmdDispatch(cb, (size.width + 7) / 8, (size.height + 7) / 8, 1);
    }

private:
    std::vector<VkDescriptorType> types;
    uint32_t constants{};
    VkDescriptorSetLayout set{};
    VkPipelineLayout layout{};
    VkPipeline pipeline{};
};

void closeInputs(); // The device is idle.
} // namespace gravel
