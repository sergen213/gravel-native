#include "scene.hpp"
#include <iterator>

// What the compute passes over UE's picture have in common.
namespace gravel::rays {
bool make(Kernel& kernel, std::vector<VkDescriptorType> slots, uint32_t constants, std::initializer_list<Code> passes) {
    std::vector<VkDescriptorSetLayoutBinding> bindings;
    for (uint32_t i = 0; i < slots.size(); ++i) bindings.push_back({i, slots[i], 1, VK_SHADER_STAGE_COMPUTE_BIT});
    const VkDescriptorSetLayoutCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr,
                                               VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                               uint32_t(bindings.size()), bindings.data()};
    kernel.slots = std::move(slots);
    if (vkCreateDescriptorSetLayout(device().device, &info, nullptr, &kernel.set) != VK_SUCCESS) return false;
    kernel.layout = pushLayout(kernel.set, constants, VK_SHADER_STAGE_COMPUTE_BIT);
    if (!kernel.layout) return false;
    for (const auto& code : passes) {
        const auto pass = compile(code.words, code.bytes, kernel.layout);
        if (!pass) return false;
        kernel.passes.push_back(pass);
    }
    return true;
}
void destroy(Kernel& kernel) {
    const auto handle = device().device;
    for (const auto pass : kernel.passes) vkDestroyPipeline(handle, pass, nullptr);
    vkDestroyPipelineLayout(handle, kernel.layout, nullptr);
    vkDestroyDescriptorSetLayout(handle, kernel.set, nullptr);
    kernel = {};
}
void bind(VkCommandBuffer cmd, const Kernel& kernel, std::span<const Slot> slots, const void* constants, uint32_t bytes) {
    std::vector<VkWriteDescriptorSet> writes(slots.size());
    const auto structure = scene().structure;
    const VkWriteDescriptorSetAccelerationStructureKHR world{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
                                                             nullptr, 1, &structure};
    for (uint32_t i = 0; i < slots.size(); ++i)
        writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                     kernel.slots[i] == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR ? &world : nullptr, {}, i, 0, 1,
                     kernel.slots[i], &slots[i].image, &slots[i].buffer};
    vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, kernel.layout, 0, uint32_t(writes.size()), writes.data());
    vkCmdPushConstants(cmd, kernel.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, bytes, constants);
}
void run(VkCommandBuffer cmd, const Kernel& kernel, uint32_t pass, Stage stage, VkExtent2D pixels) {
    begin(cmd, stage);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, kernel.passes[pass]);
    vkCmdDispatch(cmd, (pixels.width + 7) / 8, (pixels.height + 7) / 8, 1);
    end(cmd, stage);
}
void turn(VkCommandBuffer cmd, std::span<const Turn> turns, sotr::Use from, sotr::Use to, bool back) {
    const auto memory = sotr::memoryBarrier(from, to);
    std::vector<VkImageMemoryBarrier2> images;
    for (const auto& [picture, ours] : turns) {
        if (picture.layout == ours) continue;
        // Both aspects of a depth buffer change together.
        const VkImageAspectFlags aspects = picture.format == VK_FORMAT_D32_SFLOAT_S8_UINT ?
            VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
        images.push_back(sotr::imageBarrier(picture.image, back ? ours : picture.layout, back ? picture.layout : ours, from, to,
                                            {aspects, 0, 1, 0, 1}));
    }
    sotr::barrier(cmd, {&memory, 1}, images);
}
const char* refusal(const VkRect2D& rect, std::initializer_list<Wanted> pictures) {
    if (!rect.extent.width || !rect.extent.height || rect.extent.width > mostSide || rect.extent.height > mostSide)
        return "the rendered part has no usable size";
    for (const auto& [picture, format] : pictures) {
        if (!picture.image || rect.offset.x < 0 || rect.offset.y < 0 ||
            uint64_t(rect.offset.x) + rect.extent.width > picture.size.width ||
            uint64_t(rect.offset.y) + rect.extent.height > picture.size.height)
            return "an image is missing or smaller than the rendered part";
        if (picture.format != format) return "an image has another format than in the game";
    }
    return nullptr;
}
VkImageView ownView(const Picture& picture) {
    const bool depth = picture.format == VK_FORMAT_D32_SFLOAT_S8_UINT || picture.format == VK_FORMAT_D32_SFLOAT;
    const VkImageViewCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, picture.image, VK_IMAGE_VIEW_TYPE_2D,
        picture.format, {}, {VkImageAspectFlags(depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT), 0, 1, 0, 1}};
    VkImageView view;
    if (vkCreateImageView(device().device, &info, nullptr, &view) != VK_SUCCESS) return {};
    // Not kept by the handle of the image: the driver can give the same one to the next image.
    retire(device(), VK_OBJECT_TYPE_IMAGE_VIEW, reinterpret_cast<uint64_t>(view));
    return view;
}
} // namespace gravel::rays
