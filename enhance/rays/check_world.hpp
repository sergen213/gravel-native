#pragma once
#include "check.hpp"
#include "scene.hpp"
#include "rays_check_static.vert.h"
#include "rays_check_bent.vert.h"
#include "rays_check_skinned.vert.h"
#include "rays_check_land.vert.h"
#include "rays_check_foliage.vert.h"
#include "rays_check_solid.frag.h"
#include "rays_check_cutout.frag.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <iterator>
#include <span>
#include <string>
#include <utility>

// A small world drawn the way UE draws its base pass: the same vertex streams, uniform blocks, targets and depth. The
// modules see only what the bridge would tell them.
namespace {
using check::require;
using gravel::rays::Draw;
constexpr float nearPlane = 10;
constexpr uint32_t inFlight = 3;
constexpr VkBufferUsageFlags traced = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                                      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
struct Vec { float x, y, z; };
struct Row { float v[4]; };

struct Memory { VkDeviceMemory handle{}; void* map{}; };
Memory allocate(const check::Gpu& gpu, VkMemoryRequirements needs, VkMemoryPropertyFlags wanted) {
    VkPhysicalDeviceMemoryProperties types;
    vkGetPhysicalDeviceMemoryProperties(gpu.physical, &types);
    uint32_t type = 0;
    while (type < types.memoryTypeCount && !(needs.memoryTypeBits >> type & 1 &&
           (types.memoryTypes[type].propertyFlags & wanted) == wanted)) ++type;
    require(type < types.memoryTypeCount, "memory type");
    const VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
    const VkMemoryAllocateInfo info{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags, needs.size, type};
    Memory memory;
    require(vkAllocateMemory(gpu.device, &info, nullptr, &memory.handle), "vkAllocateMemory");
    if (wanted & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
        require(vkMapMemory(gpu.device, memory.handle, 0, VK_WHOLE_SIZE, 0, &memory.map), "vkMapMemory");
    return memory;
}
struct Buffer {
    VkBuffer handle{};
    Memory memory;
    Buffer(const check::Gpu& gpu, VkDeviceSize size, VkBufferUsageFlags usage, bool host) {
        const VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, size, usage};
        require(vkCreateBuffer(gpu.device, &info, nullptr, &handle), "vkCreateBuffer");
        VkMemoryRequirements needs;
        vkGetBufferMemoryRequirements(gpu.device, handle, &needs);
        memory = allocate(gpu, needs, host ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT :
                                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        vkBindBufferMemory(gpu.device, handle, memory.handle, 0);
        gravel::rays::buffer(handle, info);
    }
    void destroy(VkDevice device) {
        gravel::rays::forget(handle);
        vkDestroyBuffer(device, handle, nullptr);
        vkFreeMemory(device, memory.handle, nullptr);
    }
};
struct Target {
    gravel::Picture picture{};
    VkImageView attachment{};
    Memory memory;
    Target(const check::Gpu& gpu, VkExtent2D size, VkFormat format, VkImageUsageFlags more = 0) {
        const bool depth = format == VK_FORMAT_D32_SFLOAT_S8_UINT;
        VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, format,
            {size.width, size.height, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
            more | VkImageUsageFlags(VK_IMAGE_USAGE_SAMPLED_BIT | (format == VK_FORMAT_R8_UNORM ? VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT : 0) |
                              (depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT))};
        picture = {{}, {}, format, size, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        require(vkCreateImage(gpu.device, &info, nullptr, &picture.image), "vkCreateImage");
        VkMemoryRequirements needs;
        vkGetImageMemoryRequirements(gpu.device, picture.image, &needs);
        memory = allocate(gpu, needs, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        vkBindImageMemory(gpu.device, picture.image, memory.handle, 0);
        const VkImageAspectFlags both = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
        const VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, picture.image,
            VK_IMAGE_VIEW_TYPE_2D, format, {}, {depth ? both : VkImageAspectFlags(VK_IMAGE_ASPECT_COLOR_BIT), 0, 1, 0, 1}};
        require(vkCreateImageView(gpu.device, &view, nullptr, &picture.view), "vkCreateImageView");
        attachment = picture.view;
        if (!depth) return;
        // Shaders get a view of the depth alone. RADV reads one of both aspects as 64 bits, past the end of the image.
        auto alone = view;
        alone.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        require(vkCreateImageView(gpu.device, &alone, nullptr, &picture.view), "vkCreateImageView");
    }
    void destroy(VkDevice device) {
        vkDestroyImageView(device, attachment, nullptr);
        if (picture.view != attachment) vkDestroyImageView(device, picture.view, nullptr);
        vkDestroyImage(device, picture.image, nullptr);
        vkFreeMemory(device, memory.handle, nullptr);
    }
};

struct Shape {
    std::vector<Vec> points;
    std::vector<uint32_t> indices;
};
Shape ball(uint32_t rings, uint32_t sides, float bump) {
    Shape s;
    for (uint32_t r = 0; r <= rings; ++r) for (uint32_t k = 0; k <= sides; ++k) {
        const float a = float(M_PI) * float(r) / float(rings), b = 2 * float(M_PI) * float(k) / float(sides);
        const float size = 1 + bump * std::sin(5 * a) * std::cos(3 * b);
        s.points.push_back({size * std::sin(a) * std::cos(b), size * std::sin(a) * std::sin(b), size * std::cos(a)});
    }
    for (uint32_t r = 0; r < rings; ++r) for (uint32_t k = 0; k < sides; ++k) {
        const uint32_t at = r * (sides + 1) + k, below = at + sides + 1;
        s.indices.insert(s.indices.end(), {at, below, at + 1, at + 1, below, below + 1});
    }
    return s;
}

// One of UE's pipelines, with the sets it needs.
struct Material {
    VkPipeline pipeline{};
    VkPipelineLayout layout{};
    VkDescriptorSetLayout sets[4]{};
    uint32_t uniforms{};
};
struct Uniform { const void* data; VkDeviceSize bytes; };
struct Geometry {
    VkBuffer indices{};
    VkDeviceSize indexOffset{};
    bool wide{};
    std::vector<VkBuffer> streams;
    std::vector<VkDeviceSize> offsets;
    uint32_t count{}, firstIndex{};
    int32_t vertexOffset{};
};

struct World {
    check::Gpu& gpu;
    VkRenderPass pass{};
    VkDescriptorSetLayout none{}, pixel{};
    Material still, fence, bent, skinned, land, foliage;
    std::vector<Target> targets;
    VkFramebuffer framebuffer{};
    VkRect2D rect{};
    struct Frame {
        VkCommandPool pool{};
        VkCommandBuffer cmd{};
        VkFence fence{};
        VkDescriptorPool sets{};
    } frames[inFlight];
    Buffer ring, staging;
    VkDeviceSize ringAt{}, stagingAt{}, alignment{};
    uint64_t number{};
    VkCommandBuffer cmd{};
    VkPipeline bound{};
    Row view[59]{};
    unsigned said = check::messages; // The layer's own remarks about its settings.

    static constexpr VkDeviceSize ringPart = 8 << 20, stagingPart = 16 << 20;

    explicit World(check::Gpu& gpu) : gpu(gpu),
        ring(gpu, inFlight * ringPart, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, true),
        staging(gpu, inFlight * stagingPart, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true) {
        VkPhysicalDeviceProperties properties;
        vkGetPhysicalDeviceProperties(gpu.physical, &properties);
        alignment = properties.limits.minUniformBufferOffsetAlignment;
        constexpr VkFormat formats[]{VK_FORMAT_B10G11R11_UFLOAT_PACK32, VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_B8G8R8A8_UNORM,
                                     VK_FORMAT_B8G8R8A8_SRGB, VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_D32_SFLOAT_S8_UINT};
        VkAttachmentDescription attachments[6];
        VkAttachmentReference references[6];
        for (uint32_t i = 0; i < 6; ++i) {
            const auto layout = i == 5 ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            attachments[i] = {0, formats[i], VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                              VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, VK_IMAGE_LAYOUT_UNDEFINED, layout};
            references[i] = {i, layout};
        }
        const VkSubpassDescription subpass{0, VK_PIPELINE_BIND_POINT_GRAPHICS, 0, nullptr, 5, references, nullptr, &references[5]};
        constexpr VkAccessFlags written = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        const VkSubpassDependency before{VK_SUBPASS_EXTERNAL, 0, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                         VK_ACCESS_MEMORY_WRITE_BIT, written | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT};
        const VkRenderPassCreateInfo info{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 6, attachments, 1, &subpass, 1, &before};
        require(vkCreateRenderPass(gpu.device, &info, nullptr, &pass), "vkCreateRenderPass");
        none = setLayout(0, 0);
        pixel = setLayout(1, VK_SHADER_STAGE_FRAGMENT_BIT);

        const VkVertexInputBindingDescription apart[]{{0, 12, VK_VERTEX_INPUT_RATE_VERTEX}};
        const VkVertexInputAttributeDescription position{0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0};
        still = material(rays_check_static, sizeof(rays_check_static), false, 2, apart, {{position}});
        fence = material(rays_check_static, sizeof(rays_check_static), true, 2, apart, {{position}});
        bent = material(rays_check_bent, sizeof(rays_check_bent), false, 3, apart, {{position}});
        const VkVertexInputBindingDescription bones[]{{0, 32, VK_VERTEX_INPUT_RATE_VERTEX}, {2, 8, VK_VERTEX_INPUT_RATE_VERTEX}};
        const VkVertexInputAttributeDescription weights[]{{0, 0, VK_FORMAT_R32G32B32_SFLOAT, 8}, {3, 2, VK_FORMAT_R8G8B8A8_UINT, 0},
                                                          {4, 2, VK_FORMAT_R8G8B8A8_UNORM, 4}};
        skinned = material(rays_check_skinned, sizeof(rays_check_skinned), false, 3, bones, weights);
        const VkVertexInputBindingDescription grid[]{{0, 16, VK_VERTEX_INPUT_RATE_VERTEX}};
        const VkVertexInputAttributeDescription packed[]{{0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0}};
        land = material(rays_check_land, sizeof(rays_check_land), false, 2, grid, packed);
        const VkVertexInputBindingDescription leaves[]{{0, 12, VK_VERTEX_INPUT_RATE_VERTEX}, {3, 48, VK_VERTEX_INPUT_RATE_INSTANCE}};
        const VkVertexInputAttributeDescription origins[]{position, {8, 3, VK_FORMAT_R32G32B32A32_SFLOAT, 0}};
        foliage = material(rays_check_foliage, sizeof(rays_check_foliage), true, 3, leaves, origins);

        for (auto& f : frames) {
            const VkCommandPoolCreateInfo pool{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, gpu.family};
            require(vkCreateCommandPool(gpu.device, &pool, nullptr, &f.pool), "vkCreateCommandPool");
            const VkCommandBufferAllocateInfo one{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, f.pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            require(vkAllocateCommandBuffers(gpu.device, &one, &f.cmd), "vkAllocateCommandBuffers");
            const VkFenceCreateInfo fence{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, VK_FENCE_CREATE_SIGNALED_BIT};
            require(vkCreateFence(gpu.device, &fence, nullptr, &f.fence), "vkCreateFence");
            const VkDescriptorPoolSize sizes{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 8192};
            const VkDescriptorPoolCreateInfo sets{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 8192, 1, &sizes};
            require(vkCreateDescriptorPool(gpu.device, &sets, nullptr, &f.sets), "vkCreateDescriptorPool");
        }
    }
    VkDescriptorSetLayout setLayout(uint32_t uniforms, VkShaderStageFlags stage) {
        VkDescriptorSetLayoutBinding slots[4];
        for (uint32_t i = 0; i < uniforms; ++i) slots[i] = {i, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, stage};
        const VkDescriptorSetLayoutCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, uniforms, slots};
        VkDescriptorSetLayout out;
        require(vkCreateDescriptorSetLayout(gpu.device, &info, nullptr, &out), "vkCreateDescriptorSetLayout");
        return out;
    }
    VkShaderModule module(const uint32_t* code, size_t bytes) {
        const VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, bytes, code};
        VkShaderModule out;
        require(vkCreateShaderModule(gpu.device, &info, nullptr, &out), "vkCreateShaderModule");
        gravel::rays::shader(out, info);
        return out;
    }
    // The shader of the check has no OpKill, but UE's masked materials do.
    VkShaderModule cutoutModule() {
        const auto out = module(rays_check_cutout, sizeof(rays_check_cutout));
        const uint32_t kills[]{0x07230203, 0x10000, 0, 1, 0, 1 << 16 | 252};
        gravel::rays::shader(out, {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, sizeof(kills), kills});
        return out;
    }
    Material material(const uint32_t* vertex, size_t bytes, bool cutout, uint32_t uniforms,
                      std::span<const VkVertexInputBindingDescription> streams, std::span<const VkVertexInputAttributeDescription> inputs) {
        Material m;
        m.uniforms = uniforms;
        m.sets[0] = setLayout(uniforms, VK_SHADER_STAGE_VERTEX_BIT);
        m.sets[1] = m.sets[2] = none;
        m.sets[3] = pixel;
        const VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 4, m.sets};
        require(vkCreatePipelineLayout(gpu.device, &layout, nullptr, &m.layout), "vkCreatePipelineLayout");
        gravel::rays::layout(m.layout, layout);
        VkPipelineShaderStageCreateInfo stages[2]{{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}, {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}};
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = module(vertex, bytes);
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = cutout ? cutoutModule() : module(rays_check_solid, sizeof(rays_check_solid));
        stages[0].pName = stages[1].pName = "main";
        const VkPipelineVertexInputStateCreateInfo input{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0,
            uint32_t(streams.size()), streams.data(), uint32_t(inputs.size()), inputs.data()};
        VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        const VkPipelineViewportStateCreateInfo port{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, nullptr, 1, nullptr};
        VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        raster.lineWidth = 1;
        VkPipelineMultisampleStateCreateInfo samples{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        samples.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        depth.depthTestEnable = depth.depthWriteEnable = depth.stencilTestEnable = VK_TRUE;
        depth.depthCompareOp = VK_COMPARE_OP_GREATER_OR_EQUAL;
        depth.front = depth.back = {VK_STENCIL_OP_KEEP, VK_STENCIL_OP_REPLACE, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS, 255, 255, 0};
        VkPipelineColorBlendAttachmentState blends[5]{};
        for (auto& b : blends) b.colorWriteMask = 15;
        const VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, {}, 5, blends};
        const VkDynamicState states[]{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_STENCIL_REFERENCE};
        const VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 3, states};
        const VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, stages, &input, &assembly,
            nullptr, &port, &raster, &samples, &depth, &blend, &dynamic, m.layout, pass, 0};
        require(vkCreateGraphicsPipelines(gpu.device, {}, 1, &info, nullptr, &m.pipeline), "vkCreateGraphicsPipelines");
        const bool taken = gravel::rays::pipeline(m.pipeline, info), solid = !cutout;
        require(taken == (solid || gravel::rays::checking()), "the module takes what it needs of the base pass");
        for (const auto& stage : stages) {
            if (!gravel::rays::forget(stage.module)) vkDestroyShaderModule(gpu.device, stage.module, nullptr);
        }
        return m;
    }
    void resize(VkExtent2D size, VkRect2D part) {
        dropTargets();
        for (const auto format : {VK_FORMAT_B10G11R11_UFLOAT_PACK32, VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_B8G8R8A8_UNORM,
                                  VK_FORMAT_B8G8R8A8_SRGB, VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_D32_SFLOAT_S8_UINT})
            targets.emplace_back(gpu, size, format);
        VkImageView views[6];
        for (uint32_t i = 0; i < 6; ++i) views[i] = targets[i].attachment;
        const VkFramebufferCreateInfo info{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, pass, 6, views, size.width, size.height, 1};
        require(vkCreateFramebuffer(gpu.device, &info, nullptr, &framebuffer), "vkCreateFramebuffer");
        rect = part;
    }
    void dropTargets() {
        require(gravel::waitIdle(gpu.device), "waitIdle");
        vkDestroyFramebuffer(gpu.device, framebuffer, nullptr);
        for (auto& t : targets) t.destroy(gpu.device);
        targets.clear();
    }

    void begin() {
        auto& f = frames[number % inFlight];
        require(vkWaitForFences(gpu.device, 1, &f.fence, VK_TRUE, 5'000'000'000), "a frame of the GPU");
        vkResetFences(gpu.device, 1, &f.fence);
        vkResetCommandPool(gpu.device, f.pool, 0);
        vkResetDescriptorPool(gpu.device, f.sets, 0);
        ringAt = number % inFlight * ringPart;
        stagingAt = number % inFlight * stagingPart;
        cmd = f.cmd;
        const VkCommandBufferBeginInfo info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        require(vkBeginCommandBuffer(cmd, &info), "vkBeginCommandBuffer");
    }
    // As UE fills its blocks. The game says so to the module, unless `quiet`.
    void upload(const Buffer& to, VkDeviceSize offset, const void* data, VkDeviceSize bytes, bool quiet = false) {
        require(stagingAt + bytes <= (number % inFlight + 1) * stagingPart, "staging space");
        std::memcpy(static_cast<char*>(staging.memory.map) + stagingAt, data, bytes);
        VkMemoryBarrier all{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &all, 0, nullptr, 0, nullptr);
        const VkBufferCopy copy{stagingAt, offset, bytes};
        vkCmdCopyBuffer(cmd, staging.handle, to.handle, 1, &copy);
        all = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_INDEX_READ_BIT | VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, 0, 1, &all, 0, nullptr, 0, nullptr);
        stagingAt += (bytes + 15) & ~15ull;
        if (!quiet) gravel::rays::written(to.handle, offset, bytes);
    }
    void open(Vec eye, float yaw, float pitch) {
        const Vec forward{std::cos(pitch) * std::cos(yaw), std::cos(pitch) * std::sin(yaw), std::sin(pitch)};
        const Vec right{-std::sin(yaw), std::cos(yaw), 0};
        const Vec up{-std::sin(pitch) * std::cos(yaw), -std::sin(pitch) * std::sin(yaw), std::cos(pitch)};
        const float axes[3][3]{{right.x, up.x, forward.x}, {right.y, up.y, forward.y}, {right.z, up.z, forward.z}};
        const auto w = float(rect.extent.width), h = float(rect.extent.height);
        const float zoomY = 2.2f, zoomX = zoomY * h / w;
        const float jitterX = (float(number * 7 % 16) / 16 - 0.5f) * 2 / w, jitterY = (float(number * 5 % 16) / 16 - 0.5f) * 2 / h;
        std::memset(view, 0, sizeof(view));
        view[24].v[0] = zoomX, view[25].v[1] = zoomY, view[26] = {{jitterX, jitterY, 0, 1}}, view[27].v[2] = nearPlane;
        view[11].v[3] = view[15].v[3] = 1;
        for (int i = 0; i < 3; ++i) for (int k = 0; k < 3; ++k) view[8 + i].v[k] = view[12 + k].v[i] = axes[i][k];
        for (int i = 0; i < 4; ++i) for (int k = 0; k < 4; ++k) for (int n = 0; n < 4; ++n) view[i].v[k] += view[8 + i].v[n] * view[24 + n].v[k];
        view[58] = {{-eye.x, -eye.y, -eye.z, 0}};

        const VkClearValue clear[6]{};
        const VkRenderPassBeginInfo info{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, pass, framebuffer,
                                         {{}, targets[0].picture.size}, 6, clear};
        vkCmdBeginRenderPass(cmd, &info, VK_SUBPASS_CONTENTS_INLINE);
        const VkViewport port{float(rect.offset.x), float(rect.offset.y) + h, w, -h, 0, 1};
        vkCmdSetViewport(cmd, 0, 1, &port);
        vkCmdSetScissor(cmd, 0, 1, &rect);
        vkCmdSetStencilReference(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, uint32_t(number & 255));
        bound = {};
    }
    VkDescriptorBufferInfo constants(Uniform u) {
        ringAt = (ringAt + alignment - 1) / alignment * alignment;
        require(ringAt + u.bytes <= (number % inFlight + 1) * ringPart, "ring space");
        std::memcpy(static_cast<char*>(ring.memory.map) + ringAt, u.data, u.bytes);
        const VkDescriptorBufferInfo out{ring.handle, ringAt, u.bytes};
        ringAt += u.bytes;
        return out;
    }
    void draw(const Material& m, const Geometry& g, std::initializer_list<Uniform> uniforms, uint32_t instances = 1) {
        require(uniforms.size() == m.uniforms, "uniforms of the material");
        VkDescriptorSet sets[4];
        const VkDescriptorSetAllocateInfo allocation{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, frames[number % inFlight].sets, 4, m.sets};
        require(vkAllocateDescriptorSets(gpu.device, &allocation, sets), "vkAllocateDescriptorSets");
        const float tint[4]{0.5f, 0.5f, 0.5f, 1};
        VkDescriptorBufferInfo buffers[5];
        VkWriteDescriptorSet writes[5];
        uint32_t count = 0;
        const auto write = [&](Uniform u, VkDescriptorSet set, uint32_t binding) {
            buffers[count] = constants(u);
            writes[count] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, binding, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &buffers[count]};
            ++count;
        };
        for (const auto& u : uniforms) write(u, sets[0], count);
        write({tint, sizeof(tint)}, sets[3], 0);
        vkUpdateDescriptorSets(gpu.device, count, writes, 0, nullptr);
        // As UE: a pipeline is only bound when it changes.
        if (bound != m.pipeline) vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m.pipeline);
        bound = m.pipeline;
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m.layout, 0, 4, sets, 0, nullptr);
        for (uint32_t i = 0; i < g.streams.size(); ++i)
            if (g.streams[i]) vkCmdBindVertexBuffers(cmd, i, 1, &g.streams[i], &g.offsets[i]);
        vkCmdBindIndexBuffer(cmd, g.indices, g.indexOffset, g.wide ? VK_INDEX_TYPE_UINT32 : VK_INDEX_TYPE_UINT16);
        vkCmdDrawIndexed(cmd, g.count, instances, g.firstIndex, g.vertexOffset, 0);
        const Draw seen{m.pipeline, g.indices, g.indexOffset, g.wide, g.streams.data(), g.offsets.data(), uint32_t(g.streams.size()),
                        buffers, count - 1, sets, 4, g.count, instances, g.firstIndex, 0, g.vertexOffset};
        if (gravel::rays::draw(cmd, seen)) bound = {};
    }
    // What follows the base pass, on the same command buffer.
    std::function<void()> after = [this] { gravel::rays::inspect(cmd, targets[5].picture, rect); };
    void end() {
        vkCmdEndRenderPass(cmd);
        require(gravel::rays::build(cmd), "build");
        after();
        require(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");
        // Never send the card anything that the validation has complained about: a fault stops the whole desktop.
        require(check::messages == said, "valid commands, before they are submitted");
        const VkSubmitInfo info{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd};
        require(gravel::submit(gpu.queue, 1, &info, frames[number % inFlight].fence), "submit");
        require(gravel::framePresented(gpu.queue), "framePresented");
        ++number;
    }
    void destroy() {
        dropTargets();
        for (auto& f : frames) {
            vkDestroyCommandPool(gpu.device, f.pool, nullptr);
            vkDestroyFence(gpu.device, f.fence, nullptr);
            vkDestroyDescriptorPool(gpu.device, f.sets, nullptr);
        }
        for (const auto& m : {still, fence, bent, skinned, land, foliage}) {
            gravel::rays::forget(m.pipeline);
            gravel::rays::forget(m.layout);
            vkDestroyPipeline(gpu.device, m.pipeline, nullptr);
            vkDestroyPipelineLayout(gpu.device, m.layout, nullptr);
            vkDestroyDescriptorSetLayout(gpu.device, m.sets[0], nullptr);
        }
        for (const auto set : {none, pixel}) vkDestroyDescriptorSetLayout(gpu.device, set, nullptr);
        vkDestroyRenderPass(gpu.device, pass, nullptr);
        ring.destroy(gpu.device);
        staging.destroy(gpu.device);
    }
};

// What stands in the world. All of it lies in two blocks, each part at an odd place.
struct Things {
    static constexpr VkDeviceSize blockBytes = 24 << 20;
    static constexpr VkDeviceSize ballAt = 3 * 4100, wideAt = 1 << 20, skinAt = 2 << 20, boneAt = 14 << 20, landAt = 18 << 20,
                                  leafAt = 20 << 20, originAt = 21 << 20;
    static constexpr VkDeviceSize ballIndices = 2 * 777, wideIndices = 1 << 20, skinIndices = 2 << 20, landIndices = 20 << 20,
                                  leafIndices = 22 << 20;
    Buffer vertices, indices;
    Geometry balls[2], wide, skin, ground, leaf;
    uint32_t leaves = 60;

    Things(World& world, uint32_t rings)
        : vertices(world.gpu, blockBytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | traced, false),
          indices(world.gpu, blockBytes, VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | traced, false) {
        const auto narrow = [&](VkDeviceSize at, const std::vector<uint32_t>& from) {
            const std::vector<uint16_t> small(from.begin(), from.end());
            world.upload(indices, at, small.data(), small.size() * 2);
        };
        // Two sections of one mesh, as UE splits it by material.
        const auto shape = ball(24, 32, 0);
        world.upload(vertices, ballAt, shape.points.data(), shape.points.size() * 12);
        narrow(ballIndices, shape.indices);
        const uint32_t half = uint32_t(shape.indices.size()) / 6 * 3;
        for (uint32_t i = 0; i < 2; ++i)
            balls[i] = {indices.handle, ballIndices, false, {vertices.handle}, {ballAt}, half, i * half, 0};
        auto other = ball(20, 20, 0.3f);
        const uint32_t count = uint32_t(other.indices.size());
        other.points.insert(other.points.begin(), 7, Vec{1e5f, 1e5f, 1e5f}); // Skipped by the draw's vertex offset.
        world.upload(vertices, wideAt, other.points.data(), other.points.size() * 12);
        world.upload(indices, wideIndices, other.indices.data(), count * 4);
        wide = {indices.handle, wideIndices, true, {vertices.handle}, {wideAt}, count, 0, 7};

        const auto body = ball(rings, rings, 0.1f);
        struct Vertex { float tangents[2]; Vec position; float uv[3]; };
        std::vector<Vertex> skinned;
        std::vector<uint8_t> bones;
        for (const auto& p : body.points) {
            skinned.push_back({{1e6f, 1e6f}, p, {1e6f, 1e6f, 1e6f}});
            const auto weight = uint8_t(std::clamp((p.z + 1) * 127.5f, 0.f, 255.f));
            for (const auto b : {uint8_t(0), uint8_t(1), uint8_t(0), uint8_t(0), uint8_t(255 - weight), weight, uint8_t(0), uint8_t(0)}) bones.push_back(b);
        }
        world.upload(vertices, skinAt, skinned.data(), skinned.size() * sizeof(Vertex));
        world.upload(vertices, boneAt, bones.data(), bones.size());
        world.upload(indices, skinIndices, body.indices.data(), body.indices.size() * 4);
        skin = {indices.handle, skinIndices, true, {vertices.handle, {}, vertices.handle}, {skinAt, 0, boneAt}, uint32_t(body.indices.size()), 0, 0};

        constexpr uint32_t cells = 128;
        std::vector<Row> grid;
        std::vector<uint32_t> cell;
        for (uint32_t y = 0; y <= cells; ++y) for (uint32_t x = 0; x <= cells; ++x) grid.push_back({{float(x), float(y), 0, 0}});
        for (uint32_t y = 0; y < cells; ++y) for (uint32_t x = 0; x < cells; ++x) {
            const uint32_t at = y * (cells + 1) + x;
            cell.insert(cell.end(), {at, at + 1, at + cells + 1, at + 1, at + cells + 2, at + cells + 1});
        }
        world.upload(vertices, landAt, grid.data(), grid.size() * 16);
        narrow(landIndices, cell);
        ground = {indices.handle, landIndices, false, {vertices.handle}, {landAt}, uint32_t(cell.size()), 0, 0};

        const Vec card[]{{0, 0, 0}, {40, 0, 0}, {0, 0, 80}, {40, 0, 80}};
        world.upload(vertices, leafAt, card, sizeof(card));
        narrow(leafIndices, {0, 1, 2, 2, 1, 3});
        std::vector<float> origins;
        for (uint32_t i = 0; i < leaves; ++i) {
            const float one[12]{base.x + 250 + 37.f * float(i % 11), base.y - 300 + 53.f * float(i % 13), 60};
            origins.insert(origins.end(), one, one + 12);
        }
        world.upload(vertices, originAt, origins.data(), origins.size() * 4);
        leaf = {indices.handle, leafIndices, false, {vertices.handle, {}, {}, vertices.handle}, {leafAt, 0, 0, originAt}, 6, 0, 0};
    }
    static constexpr Vec base{81000, -43000, 0}; // Far from the origin, where floats of the world get coarse.

    void draw(World& world, uint32_t stills, uint32_t bodies) const {
        const float time = float(world.number) * 0.03f;
        world.open({base.x - 500 + 60 * std::sin(time), base.y + 40 * std::cos(time), 260}, 0.2f * std::sin(time * 0.7f), -0.2f);
        const Uniform view{world.view, sizeof(world.view)};
        float globals[36]{100, 100, base.x - 3000, base.y - 6400};
        world.draw(world.land, ground, {{globals, 144}, view});
        const auto block = [](Vec at, float size, float turn, bool mirrored) {
            std::array<float, 60> out{}; // UE's Primitive block of 240 bytes. The rest of it is a trap.
            std::fill(out.begin() + 16, out.end(), 1e6f);
            const float c = std::cos(turn) * size, s = std::sin(turn) * size, flip = mirrored ? -1.f : 1.f;
            const float rows[16]{c, s, 0, 0, -s * flip, c * flip, 0, 0, 0, 0, size * 1.5f, 0, at.x, at.y, at.z, 1};
            std::copy_n(rows, 16, out.begin());
            return out;
        };
        const auto place = [](uint32_t i) { return Vec{base.x + 200 + 170.f * float(i % 20), base.y - 900 + 190.f * float(i / 20) + 90.f * float(i % 3), 110}; };
        for (uint32_t i = 0; i < stills; ++i) {
            const auto where = block(place(i), 30 + 7.f * float(i % 5), float(i), i % 4 == 1);
            const Uniform primitive{where.data(), 240};
            if (i % 3) for (const auto& section : balls) world.draw(world.still, section, {view, primitive});
            else world.draw(world.still, wide, {view, primitive});
        }
        const float wind[4]{25 * std::sin(time * 5), 10, 0, 3};
        const auto bent = block({base.x + 100, base.y + 180, 150}, 60, 1, false);
        for (const auto& section : balls) world.draw(world.bent, section, {view, {bent.data(), 240}, {wind, 16}});
        for (uint32_t i = 0; i < bodies; ++i) {
            const auto where = block({base.x + 60 + 160.f * float(i), base.y - 200 + 100.f * float(i % 4), 180 + 20 * std::sin(time * 4 + float(i))}, 50, time, false);
            const float bend = 0.6f * std::sin(time * 3 + float(i));
            const float bones[32]{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, bend, 0, 0, 1, 0, bend, -bend, 0, 1, 0};
            world.draw(world.skinned, skin, {{bones, 128}, view, {where.data(), 240}});
        }
        const auto masked = block({base.x - 100, base.y - 120, 170}, 40, 0, false);
        world.draw(world.fence, wide, {view, {masked.data(), 240}});
        const float zero[48]{};
        world.draw(world.foliage, leaf, {{zero, 192}, view, {zero, 160}}, leaves);
        world.end();
    }
    void destroy(VkDevice device) {
        vertices.destroy(device);
        indices.destroy(device);
    }
};
} // namespace
