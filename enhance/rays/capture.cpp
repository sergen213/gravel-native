#include "scene.hpp"
#include "functions.hpp"
#include "rays_capture.geom.h"
#include "rays_mark.frag.h"

#include <spirv/unified1/spirv.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace gravel::rays {
namespace {
struct Push {
    VkDeviceAddress address;
    uint32_t width, kind;
};
constexpr VkShaderStageFlags pushed = VK_SHADER_STAGE_GEOMETRY_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
constexpr uint32_t targets = 5; // Colours of UE's base pass. Decals draw to four of them.
// Everything that UE said when it created a pipeline, for the day a draw needs a variant of it. UE keeps render passes and
// set layouts for as long as the device lives: a traced session with menus, a film and a race destroyed none.
struct Recipe {
    VkGraphicsPipelineCreateInfo info;
    VkPipelineShaderStageCreateInfo vertex;
    std::string entry;
    VkPipelineVertexInputStateCreateInfo input;
    std::vector<VkVertexInputBindingDescription> streams;
    std::vector<VkVertexInputAttributeDescription> attributes;
    VkPipelineInputAssemblyStateCreateInfo assembly;
    VkPipelineViewportStateCreateInfo viewport;
    VkPipelineRasterizationStateCreateInfo raster;
    VkPipelineMultisampleStateCreateInfo samples;
    VkPipelineDepthStencilStateCreateInfo depth;
    VkPipelineColorBlendStateCreateInfo blend;
    VkPipelineDynamicStateCreateInfo dynamic;
    std::vector<VkDynamicState> states;

    explicit Recipe(const VkGraphicsPipelineCreateInfo& from)
        : info(from), vertex(from.pStages[0]), entry(from.pStages[0].pName), input(*from.pVertexInputState),
          streams(input.pVertexBindingDescriptions, input.pVertexBindingDescriptions + input.vertexBindingDescriptionCount),
          attributes(input.pVertexAttributeDescriptions, input.pVertexAttributeDescriptions + input.vertexAttributeDescriptionCount),
          assembly(*from.pInputAssemblyState), viewport(*from.pViewportState), raster(*from.pRasterizationState),
          samples(*from.pMultisampleState), depth(*from.pDepthStencilState), blend(*from.pColorBlendState), dynamic(*from.pDynamicState),
          states(dynamic.pDynamicStates, dynamic.pDynamicStates + dynamic.dynamicStateCount) {
        vertex.pName = entry.c_str();
        input.pVertexBindingDescriptions = streams.data();
        input.pVertexAttributeDescriptions = attributes.data();
        dynamic.pDynamicStates = states.data();
        info.flags = 0;
        info.basePipelineHandle = {};
        info.basePipelineIndex = -1;
        info.pVertexInputState = &input;
        info.pInputAssemblyState = &assembly;
        info.pViewportState = &viewport;
        info.pRasterizationState = &raster;
        info.pMultisampleState = &samples;
        info.pDepthStencilState = &depth;
        info.pColorBlendState = &blend;
        info.pDynamicState = &dynamic;
    }
    Recipe(const Recipe&) = delete;
    Recipe& operator=(const Recipe&) = delete;
};
struct Pipe {
    std::unique_ptr<const Recipe> recipe; // Until everything has been made from it.
    VkPipeline capture{}, mark{};
    VkPipelineLayout layout{}; // UE's sets and our constants.
    bool apart{};              // Positions alone in stream 0, as UE stores static meshes.
    bool solid{};              // Belongs into the ray scene.
};
struct Layout {
    std::vector<VkDescriptorSetLayout> sets;
    VkPipelineLayout ours{};
};
struct Known {
    std::unordered_set<VkShaderModule> cutting; // Fragment shaders that can leave out pixels.
    std::unordered_map<VkPipelineLayout, Layout> layouts;
    std::unordered_map<VkPipeline, Pipe> pipes;
    std::vector<VkShaderModule> kept; // UE's, which it no longer needs but a recipe does.
    VkShaderModule geometry{}, fragment{};
    uint64_t frame{};
    double spent{}; // Milliseconds in this frame.
} known;
std::mutex access;

bool cuts(const VkShaderModuleCreateInfo& info) {
    const auto* code = info.pCode;
    const size_t size = info.codeSize / 4;
    if (size <= 5 || code[0] != SpvMagicNumber) return true;
    for (size_t at = 5; at < size;) {
        const auto op = code[at] & SpvOpCodeMask, words = code[at] >> SpvWordCountShift;
        if (!words) return true;
        if (op == SpvOpKill || op == SpvOpTerminateInvocation || op == SpvOpDemoteToHelperInvocation) return true;
        at += words;
    }
    return false;
}
VkShaderModule module(const uint32_t* code, size_t bytes) {
    const VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, bytes, code};
    VkShaderModule out;
    return vkCreateShaderModule(device().device, &info, nullptr, &out) == VK_SUCCESS ? out : VkShaderModule{};
}
// UE sets both while drawing, so a recipe has no pointers to them.
bool scissorAndViewport(const VkGraphicsPipelineCreateInfo& info) {
    uint32_t found = 0;
    for (uint32_t i = 0; info.pViewportState && info.pDynamicState && i < info.pDynamicState->dynamicStateCount; ++i) {
        const auto state = info.pDynamicState->pDynamicStates[i];
        found += state == VK_DYNAMIC_STATE_VIEWPORT || state == VK_DYNAMIC_STATE_SCISSOR;
    }
    return found == 2;
}
// Solid objects of the base pass. Everything that UE sets while drawing stays that way.
bool eligible(const VkGraphicsPipelineCreateInfo& info) {
    return !info.pNext && info.stageCount == 2 && info.pStages[0].stage == VK_SHADER_STAGE_VERTEX_BIT &&
           info.pStages[1].stage == VK_SHADER_STAGE_FRAGMENT_BIT && info.pVertexInputState && info.pInputAssemblyState &&
           info.pInputAssemblyState->topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST &&
           !info.pInputAssemblyState->primitiveRestartEnable && info.pRasterizationState && info.pColorBlendState &&
           info.pColorBlendState->attachmentCount == targets && info.pDepthStencilState &&
           info.pDepthStencilState->depthTestEnable && info.pDepthStencilState->depthWriteEnable &&
           info.pMultisampleState && info.pMultisampleState->rasterizationSamples == VK_SAMPLE_COUNT_1_BIT &&
           !info.pMultisampleState->pSampleMask && !info.pStages[0].pSpecializationInfo && !info.pTessellationState &&
           scissorAndViewport(info);
}
VkPipeline variant(const Recipe& recipe, VkPipelineLayout layout, bool mark) {
    auto info = recipe.info;
    info.layout = layout;
    VkPipelineShaderStageCreateInfo stages[2]{recipe.vertex, {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}};
    stages[1].stage = mark ? VK_SHADER_STAGE_FRAGMENT_BIT : VK_SHADER_STAGE_GEOMETRY_BIT;
    stages[1].module = mark ? known.fragment : known.geometry;
    stages[1].pName = "main";
    info.pStages = stages;
    // Only where UE's draw has just left its own depth, and without a trace in UE's images.
    auto depth = *info.pDepthStencilState;
    depth.depthWriteEnable = depth.stencilTestEnable = VK_FALSE;
    depth.depthCompareOp = VK_COMPARE_OP_EQUAL;
    info.pDepthStencilState = &depth;
    const VkPipelineColorBlendAttachmentState nothing[targets]{};
    auto blend = *info.pColorBlendState;
    blend.pAttachments = nothing;
    info.pColorBlendState = &blend;
    VkPipeline out{};
    const auto result = vkCreateGraphicsPipelines(device().device, {}, 1, &info, nullptr, &out);
    return result == VK_SUCCESS ? out : VkPipeline{};
}
// With the mutex. Makes the variants that a draw with this pipeline needs. They take a few milliseconds each, and a hundred
// of them are due when rays are switched on during a race. So one frame only gets some of them, and what has none yet keeps
// UE's own occlusion.
void prepare(Pipe& pipe) {
    if (!pipe.recipe) return;
    if (const auto frame = sotr::frameValue(); known.frame != frame) known.frame = frame, known.spent = 0;
    if (!checking() && known.spent > 4) return;
    const auto start = std::chrono::steady_clock::now();
    const auto found = known.layouts.find(pipe.recipe->info.layout);
    if (found != known.layouts.end()) {
        auto& layout = found->second;
        if (!layout.ours) {
            const VkPushConstantRange range{pushed, 0, sizeof(Push)};
            const VkPipelineLayoutCreateInfo info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0,
                                                  uint32_t(layout.sets.size()), layout.sets.data(), 1, &range};
            if (vkCreatePipelineLayout(device().device, &info, nullptr, &layout.ours) != VK_SUCCESS) layout.ours = {};
        }
        if (!known.geometry) known.geometry = module(rays_capture, sizeof(rays_capture));
        if (!known.fragment) known.fragment = module(rays_mark, sizeof(rays_mark));
        pipe.layout = layout.ours;
        if (pipe.layout && known.geometry && known.fragment) {
            if (pipe.solid) pipe.capture = variant(*pipe.recipe, pipe.layout, false);
            if (checking()) pipe.mark = variant(*pipe.recipe, pipe.layout, true);
        }
    }
    pipe.recipe = nullptr; // Whatever came out: it would be the same next time.
    known.spent += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}
} // namespace

void shader(VkShaderModule handle, const VkShaderModuleCreateInfo& info) {
    if (!working() || !cuts(info)) return;
    std::lock_guard lock(access);
    known.cutting.insert(handle);
}
bool forget(VkShaderModule handle) {
    std::lock_guard lock(access);
    known.cutting.erase(handle);
    for (const auto& [ue, pipe] : known.pipes)
        if (pipe.recipe && pipe.recipe->vertex.module == handle) {
            known.kept.push_back(handle);
            return true;
        }
    return false;
}
void layout(VkPipelineLayout handle, const VkPipelineLayoutCreateInfo& info) {
    if (!working() || info.pushConstantRangeCount || !info.setLayoutCount) return;
    std::lock_guard lock(access);
    known.layouts.insert_or_assign(handle, Layout{{info.pSetLayouts, info.pSetLayouts + info.setLayoutCount}});
}
void forget(VkPipelineLayout handle) {
    std::lock_guard lock(access);
    const auto it = known.layouts.find(handle);
    if (it == known.layouts.end()) return;
    vkDestroyPipelineLayout(device().device, it->second.ours, nullptr);
    known.layouts.erase(it);
}
bool pipeline(VkPipeline handle, const VkGraphicsPipelineCreateInfo& info) {
    if (!working() || !eligible(info)) return false;
    std::lock_guard lock(access);
    if (!known.layouts.contains(info.layout)) return false;
    Pipe pipe;
    bool instanced = false;
    const auto& input = *info.pVertexInputState;
    for (uint32_t i = 0; i < input.vertexBindingDescriptionCount; ++i) {
        const auto& stream = input.pVertexBindingDescriptions[i];
        instanced |= stream.inputRate == VK_VERTEX_INPUT_RATE_INSTANCE;
        pipe.apart |= !stream.binding && stream.stride == 12;
    }
    bool position = false;
    for (uint32_t i = 0; i < input.vertexAttributeDescriptionCount; ++i) {
        const auto& a = input.pVertexAttributeDescriptions[i];
        position |= !a.location && !a.binding && !a.offset && a.format == VK_FORMAT_R32G32B32_SFLOAT;
    }
    pipe.apart &= position;
    // The rays have no materials, so what is cut out by one would be a solid sheet. Foliage is instanced.
    pipe.solid = !instanced && !known.cutting.contains(info.pStages[1].module);
    if (!pipe.solid && !checking()) return false;
    pipe.recipe = std::make_unique<const Recipe>(info);
    known.pipes.insert_or_assign(handle, std::move(pipe));
    return true;
}
// UE destroys a pipeline when the GPU no longer uses it, and ours was only ever used beside it.
void forget(VkPipeline handle) {
    std::lock_guard lock(access);
    const auto it = known.pipes.find(handle);
    if (it == known.pipes.end()) return;
    for (const auto ours : {it->second.capture, it->second.mark}) vkDestroyPipeline(device().device, ours, nullptr);
    known.pipes.erase(it);
}

bool draw(VkCommandBuffer cmd, const Draw& d) {
    if (!working() || d.count < 3 || d.vertexOffset < 0 || !d.setCount) return false;
    struct { VkPipeline capture, mark; VkPipelineLayout layout; bool apart, solid; } pipe;
    const auto look = [&](bool variants) {
        std::lock_guard lock(access);
        const auto it = known.pipes.find(d.pipeline);
        if (it == known.pipes.end()) return false;
        if (variants) prepare(it->second);
        pipe = {it->second.capture, it->second.mark, it->second.layout, it->second.apart, it->second.solid};
        return true;
    };
    if (!look(checking())) return false;
    const VkDescriptorBufferInfo* view = nullptr;
    for (uint32_t i = 0; i < d.uniformCount && !view; ++i)
        if (d.uniforms[i].range >= viewRows * 16) view = &d.uniforms[i];
    if (!view) return false;

    // A static mesh whose vertex shader sees nothing but the view and its own matrix stands where that matrix says.
    // Any other can bend in the wind or along a spline.
    static const bool all = [] { const char* v = std::getenv("GRAVEL_RAYS_CAPTURE_ALL"); return v && *v == '1'; }();
    const bool plain = pipe.apart && !all && d.uniformCount == 2 && d.streamCount && d.instances == 1 && view == d.uniforms &&
                       view->range == viewRows * 16 && d.uniforms[1].range == 240;
    bool changed = false;
    const auto use = [&](VkPipeline ours, const Push& push) {
        if (!changed) vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe.layout, 0, d.setCount, d.sets, 0, nullptr);
        changed = true;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ours);
        vkCmdPushConstants(cmd, pipe.layout, pushed, 0, sizeof(push), &push);
    };
    auto kind = Skipped;
    if (pipe.solid) {
        const uint32_t width = d.wide ? 4 : 2;
        const Mesh mesh{d.indices, d.streams[0], d.indexOffset + VkDeviceSize(d.firstIndex) * width, d.offsets[0],
                        d.count / 3 * 3, uint32_t(d.vertexOffset), d.wide};
        if (plain && place(cmd, mesh, addressOf(d.uniforms[1]))) kind = Static;
        else for (uint32_t i = 0; (pipe.capture || (!i && look(true) && pipe.capture)) && i < d.instances; ++i) {
            const auto address = reserve(cmd, d.count / 3);
            if (!address) break;
            use(pipe.capture, {address, 0, 0});
            vkCmdDrawIndexed(cmd, d.count, 1, d.firstIndex, d.vertexOffset, d.firstInstance + i);
            kind = Captured;
        }
        if (kind != Skipped) setView(*view);
    }
    if (const auto address = pipe.mark ? marks() : 0) {
        use(pipe.mark, {address, markWidth, kind});
        vkCmdDrawIndexed(cmd, d.count, d.instances, d.firstIndex, d.vertexOffset, d.firstInstance);
    }
    return changed;
}

void rest() {
    restWorld();
    restOcclusion();
    restSun();
}
void close() {
    closeWorld();
    closeInspection();
    closeOcclusion();
    closeSun();
    closeTiming();
    std::lock_guard lock(access);
    const auto handle = device().device;
    for (const auto& [ue, pipe] : known.pipes)
        for (const auto ours : {pipe.capture, pipe.mark}) vkDestroyPipeline(handle, ours, nullptr);
    for (const auto& [ue, layout] : known.layouts) vkDestroyPipelineLayout(handle, layout.ours, nullptr);
    for (const auto one : {known.geometry, known.fragment}) vkDestroyShaderModule(handle, one, nullptr);
    for (const auto one : known.kept) vkDestroyShaderModule(handle, one, nullptr);
    known = {};
}


const Functions functions{shader, forget, layout, forget, pipeline, forget, buffer, forget, written, draw, rest, build, inspect,
                          occlusion, shadows};
} // namespace gravel::rays
