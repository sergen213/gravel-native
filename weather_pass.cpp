#include "weather.hpp"
#include "build/weather_vert.inc"
#include "build/weather_frag.inc"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>
#include <new>
#include <vector>

namespace weather {
namespace {
constexpr auto colorLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
constexpr auto depthLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
constexpr auto sampledLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
using Outputs = std::array<const Target*, 5>;

// weather.frag's push constants. Half floats keep them inside Vulkan's guaranteed 128 bytes.
struct Half4 { uint32_t xy, zw; };
struct Constants {
  float right[4], up[4], forward[4]; // w = output or seconds, cloud space X, cloud space Y
  float sun[4];                      // direction, rain
  Half4 air, haze, light, glow, cloud, tint, shade, veil;
};
static_assert(sizeof(Constants) == 128);

uint32_t half(float value) {
  const float magnitude = std::min(std::abs(value), 65504.f);
  if (magnitude < 0x1p-14f) return 0;
  uint32_t bits;
  std::memcpy(&bits, &magnitude, sizeof(bits));
  return (value < 0 ? 0x8000u : 0u) | ((bits - (112u << 23) + (1u << 12)) >> 13);
}

Half4 pack(float x, float y, float z, float w) {
  return {half(x) | half(y) << 16, half(z) | half(w) << 16};
}

Constants pack(const WeatherPush& push) {
  const Light light = weather::light(push);
  Constants out;
  std::copy_n(push.right, 3, out.right);
  std::copy_n(push.up, 3, out.up);
  std::copy_n(push.forward, 3, out.forward);
  std::copy_n(push.sun, 3, out.sun);
  out.right[3] = 0;
  out.up[3] = push.up[3] - push.wind[0];
  out.forward[3] = push.forward[3] - push.wind[1];
  out.sun[3] = push.wind[2];
  out.air = pack(push.air[0], push.air[1], push.air[2], push.air[3]);
  out.haze = pack(push.haze[0], push.haze[1], push.haze[2], push.haze[3]);
  out.light = pack(light.air[0], light.air[1], light.air[2], 1000 * push.light[3]);
  out.glow = pack(light.glow[0], light.glow[1], light.glow[2], push.shade[2]);
  // Keep detail for domains that extend thousands of km.
  out.cloud = pack(push.cloud[0], push.cloud[1], push.cloud[2], 5.8f / push.cloud[3] + 0.024f);
  out.tint = pack(light.cloud[0], light.cloud[1], light.cloud[2], push.wind[3]);
  out.shade = pack(push.shade[0], push.shade[1], push.shade[3], push.sun[3]);
  // Mean opacity overhead per unit of coverage, matched to the original on Polynesia.
  out.veil = pack(light.veil[0], light.veil[1], light.veil[2], 0.055f * push.veil[0]);
  return out;
}

struct Pass {
  VkRenderPass renderPass{};
  VkPipeline pipeline{};
};

struct Framebuffer {
  VkImageView color, depth;
  VkExtent2D extent;
  VkFramebuffer handle;
};

struct Resources {
  VkPipelineLayout layout{};
  Pass scene, table;
  VkPipeline rain{};
  std::vector<Framebuffer> frames;

  void destroy(VkDevice device) {
    for (const auto& frame : frames) vkDestroyFramebuffer(device, frame.handle, nullptr);
    vkDestroyPipeline(device, rain, nullptr);
    for (const auto& pass : {scene, table}) {
      vkDestroyPipeline(device, pass.pipeline, nullptr);
      vkDestroyRenderPass(device, pass.renderPass, nullptr);
    }
    vkDestroyPipelineLayout(device, layout, nullptr);
  }
};

std::mutex cacheMutex;
std::map<VkDevice, Resources> devices;

VkResult createRenderPass(VkDevice device, bool scene, Pass& pass) {
  // Only the tables are fully overwritten. Keep both aspects of UE's D32S8 attachment.
  VkAttachmentDescription attachments[] = {
    {0, scene ? VK_FORMAT_B10G11R11_UFLOAT_PACK32 : VK_FORMAT_R16G16B16A16_SFLOAT,
     VK_SAMPLE_COUNT_1_BIT, scene ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_DONT_CARE,
     VK_ATTACHMENT_STORE_OP_STORE, VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
     colorLayout, colorLayout},
    {0, VK_FORMAT_D32_SFLOAT_S8_UINT, VK_SAMPLE_COUNT_1_BIT,
     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE, depthLayout, depthLayout}
  };
  VkAttachmentReference color{0, colorLayout}, depth{1, depthLayout};
  VkSubpassDescription subpass{};
  subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
  subpass.colorAttachmentCount = 1;
  subpass.pColorAttachments = &color;
  subpass.pDepthStencilAttachment = scene ? &depth : nullptr;
  VkRenderPassCreateInfo info{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
  info.attachmentCount = scene ? 2 : 1;
  info.pAttachments = attachments;
  info.subpassCount = 1;
  info.pSubpasses = &subpass;
  // Compatible passes need equal dependencies. UE's framebuffer reuses this one, so match
  // what win_vkCreateRenderPass adds to a color and depth pass.
  VkSubpassDependency dependency{VK_SUBPASS_EXTERNAL, 0};
  dependency.srcStageMask = dependency.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
      VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
  dependency.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
  dependency.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
  dependency.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
  if (scene) {
    info.dependencyCount = 1;
    info.pDependencies = &dependency;
  }
  VkRenderPass handle;
  auto result = vkCreateRenderPass(device, &info, nullptr, &handle);
  if (result == VK_SUCCESS) pass.renderPass = handle;
  return result;
}

VkResult createPipelines(VkDevice device, Resources& resources, VkShaderModule vert, VkShaderModule frag) {
  VkPipelineShaderStageCreateInfo stages[] = {
    {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vert, "main"},
    {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, frag, "main"}
  };
  VkPipelineVertexInputStateCreateInfo vertices{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
  VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
  assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
  VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
  viewport.viewportCount = viewport.scissorCount = 1;
  VkDynamicState states[]{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
  VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
  dynamic.dynamicStateCount = 2;
  dynamic.pDynamicStates = states;
  VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
  raster.polygonMode = VK_POLYGON_MODE_FILL;
  raster.cullMode = VK_CULL_MODE_NONE;
  raster.lineWidth = 1.f;
  VkPipelineMultisampleStateCreateInfo samples{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
  samples.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
  VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
  // The strip is at depth zero, so only untouched sky pixels pass.
  depth.depthTestEnable = VK_TRUE;
  depth.depthCompareOp = VK_COMPARE_OP_EQUAL;
  VkPipelineColorBlendAttachmentState attachment{};
  attachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                              VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
  VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
  blend.attachmentCount = 1;
  blend.pAttachments = &attachment;
  VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
  info.stageCount = 2;
  info.pStages = stages;
  info.pVertexInputState = &vertices;
  info.pInputAssemblyState = &assembly;
  info.pViewportState = &viewport;
  info.pRasterizationState = &raster;
  info.pMultisampleState = &samples;
  info.pDepthStencilState = &depth;
  info.pColorBlendState = &blend;
  info.pDynamicState = &dynamic;
  info.layout = resources.layout;
  info.renderPass = resources.scene.renderPass;
  auto result = vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &resources.scene.pipeline);
  if (result != VK_SUCCESS) return result;
  info.renderPass = resources.table.renderPass;
  info.pDepthStencilState = nullptr;
  result = vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &resources.table.pipeline);
  if (result != VK_SUCCESS) return result;
  // The installed rain reverse-depth pass blends RGB over translucency without
  // testing or writing depth. Keep the same LOAD/STORE attachments as the sky.
  info.renderPass = resources.scene.renderPass;
  info.pDepthStencilState = &depth;
  depth.depthTestEnable = VK_FALSE;
  attachment.blendEnable = VK_TRUE;
  attachment.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
  attachment.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
  attachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT;
  return vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &resources.rain);
}

VkResult initialize(VkDevice device, Resources& resources) {
  VkPushConstantRange range{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(Constants)};
  VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  layoutInfo.pushConstantRangeCount = 1;
  layoutInfo.pPushConstantRanges = &range;
  VkPipelineLayout layout;
  auto result = vkCreatePipelineLayout(device, &layoutInfo, nullptr, &layout);
  if (result != VK_SUCCESS) return result;
  resources.layout = layout;
  result = createRenderPass(device, true, resources.scene);
  if (result != VK_SUCCESS) return result;
  result = createRenderPass(device, false, resources.table);
  if (result != VK_SUCCESS) return result;

  VkShaderModule vert, frag;
  VkShaderModuleCreateInfo shader{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  shader.codeSize = sizeof(weatherVert);
  shader.pCode = weatherVert;
  result = vkCreateShaderModule(device, &shader, nullptr, &vert);
  if (result != VK_SUCCESS) return result;
  shader.codeSize = sizeof(weatherFrag);
  shader.pCode = weatherFrag;
  result = vkCreateShaderModule(device, &shader, nullptr, &frag);
  if (result == VK_SUCCESS) {
    result = createPipelines(device, resources, vert, frag);
    vkDestroyShaderModule(device, frag, nullptr);
  }
  vkDestroyShaderModule(device, vert, nullptr);
  return result;
}

VkResult framebuffer(VkDevice device, Resources& resources, const Target& color,
                     VkImageView depth, VkFramebuffer& out) {
  for (const auto& frame : resources.frames) {
    if (frame.color == color.view && frame.depth == depth &&
        frame.extent.width == color.width && frame.extent.height == color.height) {
      out = frame.handle;
      return VK_SUCCESS;
    }
  }
  VkImageView views[]{color.view, depth};
  VkFramebufferCreateInfo info{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
  info.renderPass = depth ? resources.scene.renderPass : resources.table.renderPass;
  info.attachmentCount = depth ? 2 : 1;
  info.pAttachments = views;
  info.width = color.width;
  info.height = color.height;
  info.layers = 1;
  resources.frames.push_back({color.view, depth, {color.width, color.height}, {}});
  auto result = vkCreateFramebuffer(device, &info, nullptr, &out);
  if (result == VK_SUCCESS) resources.frames.back().handle = out;
  else resources.frames.pop_back();
  return result;
}

// UE's incoming barriers only grant writes. Include attachment loads, depth tests and
// stores, and batch all table transitions so the four independent draws can overlap.
void synchronize(VkCommandBuffer command, const Outputs& outputs, VkImage depth, bool finish, bool rain) {
  constexpr VkPipelineStageFlags external = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
  constexpr VkPipelineStageFlags stages = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
      VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
  VkImageMemoryBarrier barriers[6]{};
  const uint32_t count = rain ? 2 : 6;
  for (uint32_t i = 0; i < count; ++i) {
    const bool isDepth = i == count - 1;
    const bool table = i != 0 && !isDepth;
    auto& b = barriers[i];
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = isDepth ? depth : outputs[i]->image;
    b.subresourceRange.levelCount = b.subresourceRange.layerCount = 1;
    b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    b.oldLayout = b.newLayout = colorLayout;
    b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    if (isDepth) {
      b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
      b.oldLayout = b.newLayout = depthLayout;
      b.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
      b.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    } else if (table) {
      b.oldLayout = finish ? colorLayout : sampledLayout;
      b.newLayout = finish ? sampledLayout : colorLayout;
      b.dstAccessMask = finish ? VK_ACCESS_SHADER_READ_BIT : VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    }
    if (!finish) b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
  }
  vkCmdPipelineBarrier(command, finish ? stages : external, finish ? external : stages,
                       0, 0, nullptr, 0, nullptr, count, barriers);
}

VkResult render(VkDevice device, VkCommandBuffer command, const Targets& targets, const Constants& data, bool rain) try {
  const Outputs outputs{&targets.color, &targets.loss, &targets.inscatter, &targets.visibility, &targets.shadow};
  if (!targets.depth.image || !targets.depth.view || targets.depth.width < targets.color.width ||
      targets.depth.height < targets.color.height) return VK_ERROR_INITIALIZATION_FAILED;
  const size_t count = rain ? 1 : outputs.size();
  for (size_t i = 0; i < count; ++i) {
    const auto* target = outputs[i];
    if (!target->image || !target->view || !target->width || !target->height) return VK_ERROR_INITIALIZATION_FAILED;
  }

  std::lock_guard lock(cacheMutex);
  auto [entry, inserted] = devices.try_emplace(device);
  auto& resources = entry->second;
  if (inserted) {
    auto result = initialize(device, resources);
    if (result != VK_SUCCESS) {
      resources.destroy(device);
      devices.erase(entry);
      return result;
    }
  }
  // Don't modify the caller's command buffer if any allocation fails.
  VkFramebuffer frames[5];
  for (size_t i = 0; i < count; ++i) {
    auto result = framebuffer(device, resources, *outputs[i], i == 0 ? targets.depth.view : VK_NULL_HANDLE, frames[i]);
    if (result != VK_SUCCESS) return result;
  }

  synchronize(command, outputs, targets.depth.image, false, rain);
  vkCmdPushConstants(command, resources.layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(data), &data);
  for (size_t i = 0; i < count; ++i) {
    const auto& pass = i == 0 ? resources.scene : resources.table;
    VkRenderPassBeginInfo begin{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    begin.renderPass = pass.renderPass;
    begin.framebuffer = frames[i];
    begin.renderArea.extent = {outputs[i]->width, outputs[i]->height};
    vkCmdBeginRenderPass(command, &begin, VK_SUBPASS_CONTENTS_INLINE);
    // The four table draws share one pipeline across inline render passes.
    if (i < 2) vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_GRAPHICS, rain ? resources.rain : pass.pipeline);
    // weather.vert maps V=0 to clip Y=+1.
    const float height = float(outputs[i]->height);
    VkViewport viewport{0, height, float(outputs[i]->width), -height, 0, 1};
    vkCmdSetViewport(command, 0, 1, &viewport);
    vkCmdSetScissor(command, 0, 1, &begin.renderArea);
    if (i != 0) {
      float mode = float(i);
      vkCmdPushConstants(command, resources.layout, VK_SHADER_STAGE_FRAGMENT_BIT,
                         offsetof(Constants, right) + 3 * sizeof(float), sizeof(mode), &mode);
    }
    vkCmdDraw(command, 4, 1, 0, 0);
    vkCmdEndRenderPass(command);
  }
  synchronize(command, outputs, targets.depth.image, true, rain);
  return VK_SUCCESS;
} catch (const std::bad_alloc&) {
  return VK_ERROR_OUT_OF_HOST_MEMORY;
}

} // namespace

VkResult record(VkDevice device, VkCommandBuffer command, const Targets& targets, const WeatherPush& push) {
  return render(device, command, targets, pack(push), false);
}

VkResult precipitation(VkDevice device, VkCommandBuffer command, const Targets& targets,
                       const WeatherPush& push, float seconds) {
  if (push.wind[2] <= 0.f) return VK_SUCCESS;
  Constants data = pack(push);
  data.right[3] = 5;
  data.up[3] = seconds;
  return render(device, command, targets, data, true);
}

VkRenderPass scenePass(VkDevice device) {
  std::lock_guard lock(cacheMutex);
  auto entry = devices.find(device);
  return entry == devices.end() ? VK_NULL_HANDLE : entry->second.scene.renderPass;
}

void forget(VkDevice device, VkImageView view) {
  if (!view) return;
  std::lock_guard lock(cacheMutex);
  auto entry = devices.find(device);
  if (entry == devices.end()) return;
  auto& frames = entry->second.frames;
  for (auto it = frames.begin(); it != frames.end();) {
    if (it->color == view || it->depth == view) {
      vkDestroyFramebuffer(device, it->handle, nullptr);
      it = frames.erase(it);
    } else ++it;
  }
}

void release(VkDevice device) {
  std::lock_guard lock(cacheMutex);
  auto entry = devices.find(device);
  if (entry == devices.end()) return;
  entry->second.destroy(device);
  devices.erase(entry);
}
} // namespace weather
