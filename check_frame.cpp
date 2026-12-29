// Records frames the way UE does, through the entrypoints that the game gets, on the graphics card with validation.
// usage: check_frame none|off|fsr3|fsr4|fsr4lite|late|ring|fg2|fg3|cortao|antilag|switch   (one mode per run)
// none: GRAVEL_ENHANCE=0. off: nothing chosen. ring: fsr3 on the constant ring of ring.inc instead of copies. switch: choices that change while frames run, as from the menu.
#include "vulkan.cpp"
#include "check_frame_shaders.inc"
#include <cmath>

static unsigned validationMessages;
static void require(bool good, const char* what) {
  if (good) return;
  fprintf(stderr, "FAILED: %s\n", what);
  std::_Exit(1);
}
static void require(VkResult result, const char* what) {
  if (result != VK_SUCCESS) fprintf(stderr, "%s: %d\n", what, result);
  require(result == VK_SUCCESS, what);
}
// The function UE would call.
#define GAME(name) reinterpret_cast<decltype(&win_##name)>(lookup(#name))

static constexpr VkExtent2D output{960, 540};
static VkPhysicalDevice gpu;
static VkDevice device;
static VkRect2D area{{}, output};

struct Target { VkImage image; VkImageView view; VkFormat format; };
static Target makeTarget(VkFormat format, VkImageUsageFlags usage) {
  Target t{VK_NULL_HANDLE, VK_NULL_HANDLE, format};
  VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  info.imageType = VK_IMAGE_TYPE_2D;
  info.format = format;
  info.extent = {output.width, output.height, 1};
  info.mipLevels = info.arrayLayers = 1;
  info.samples = VK_SAMPLE_COUNT_1_BIT;
  info.usage = usage;
  require(GAME(vkCreateImage)(device, &info, nullptr, &t.image), "vkCreateImage");
  VkMemoryRequirements needs;
  GAME(vkGetImageMemoryRequirements)(device, t.image, &needs);
  VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, needs.size, 0};
  while (!(needs.memoryTypeBits >> allocation.memoryTypeIndex & 1) ||
         !(raceMemory.memoryTypes[allocation.memoryTypeIndex].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
    ++allocation.memoryTypeIndex;
  VkDeviceMemory memory;
  require(GAME(vkAllocateMemory)(device, &allocation, nullptr, &memory), "vkAllocateMemory");
  require(GAME(vkBindImageMemory)(device, t.image, memory, 0), "vkBindImageMemory");
  VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  view.image = t.image;
  view.viewType = VK_IMAGE_VIEW_TYPE_2D;
  view.format = format;
  view.subresourceRange = {VkImageAspectFlags(format == VK_FORMAT_D32_SFLOAT_S8_UINT ? VK_IMAGE_ASPECT_DEPTH_BIT :
                                              VK_IMAGE_ASPECT_COLOR_BIT), 0, 1, 0, 1};
  require(GAME(vkCreateImageView)(device, &view, nullptr, &t.view), "vkCreateImageView");
  return t;
}

struct Buffer { VkBuffer buffer; unsigned char* data; VkDeviceMemory memory; };
static Buffer makeBuffer(VkDeviceSize size, VkBufferUsageFlags usage) {
  Buffer b;
  VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  info.size = size;
  info.usage = usage;
  require(GAME(vkCreateBuffer)(device, &info, nullptr, &b.buffer), "vkCreateBuffer");
  VkMemoryRequirements needs;
  GAME(vkGetBufferMemoryRequirements)(device, b.buffer, &needs);
  constexpr auto host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, needs.size, 0};
  while (!(needs.memoryTypeBits >> allocation.memoryTypeIndex & 1) ||
         (raceMemory.memoryTypes[allocation.memoryTypeIndex].propertyFlags & host) != host) ++allocation.memoryTypeIndex;
  VkDeviceMemory memory;
  require(GAME(vkAllocateMemory)(device, &allocation, nullptr, &memory), "vkAllocateMemory");
  require(GAME(vkBindBufferMemory)(device, b.buffer, memory, 0), "vkBindBufferMemory");
  b.memory = memory;
  require(GAME(vkMapMemory)(device, memory, 0, size, 0, reinterpret_cast<void**>(&b.data)), "vkMapMemory");
  return b;
}

static constexpr auto colorLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
static constexpr auto readLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

static VkRenderPass makePass(VkFormat format, bool depth) {
  VkAttachmentDescription a[2]{};
  a[0].format = format;
  a[0].samples = a[1].samples = VK_SAMPLE_COUNT_1_BIT;
  a[0].loadOp = depth ? VK_ATTACHMENT_LOAD_OP_DONT_CARE : VK_ATTACHMENT_LOAD_OP_LOAD;
  a[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
  a[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
  a[0].initialLayout = a[0].finalLayout = colorLayout;
  a[1].format = VK_FORMAT_D32_SFLOAT_S8_UINT;
  a[1].initialLayout = a[1].finalLayout = depthAttachment;  // Load and store are 0 for both aspects.
  const VkAttachmentReference color{0, colorLayout}, stencil{1, depthAttachment};
  VkSubpassDescription sub{};
  sub.colorAttachmentCount = 1;
  sub.pColorAttachments = &color;
  if (depth) sub.pDepthStencilAttachment = &stencil;
  VkRenderPassCreateInfo info{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
  info.attachmentCount = depth ? 2 : 1;
  info.pAttachments = a;
  info.subpassCount = 1;
  info.pSubpasses = &sub;
  VkRenderPass pass;
  require(GAME(vkCreateRenderPass)(device, &info, nullptr, &pass), "vkCreateRenderPass");
  return pass;
}

static VkFramebuffer makeFramebuffer(VkRenderPass pass, std::initializer_list<VkImageView> views) {
  VkFramebufferCreateInfo info{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
  info.renderPass = pass;
  info.attachmentCount = uint32_t(views.size());
  info.pAttachments = views.begin();
  info.width = output.width;
  info.height = output.height;
  info.layers = 1;
  VkFramebuffer framebuffer;
  require(GAME(vkCreateFramebuffer)(device, &info, nullptr, &framebuffer), "vkCreateFramebuffer");
  return framebuffer;
}

static VkPipelineLayout pipelineLayout;
template<size_t V, size_t F>
static VkPipeline makePipeline(const uint32_t (&vertex)[V], uint32_t vertexKind, const uint32_t (&fragment)[F],
                               uint32_t fragmentKind, VkRenderPass pass, bool depth) {
  VkPipelineShaderStageCreateInfo stages[2]{};
  const auto stage = [&](unsigned i, const uint32_t* code, size_t bytes, uint32_t kind) {
    if (kind) knownShaders.push_back({bytes, shaderHash(code, bytes), kind});
    VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, bytes, code};
    stages[i] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                 i ? VK_SHADER_STAGE_FRAGMENT_BIT : VK_SHADER_STAGE_VERTEX_BIT, {}, "main"};
    require(GAME(vkCreateShaderModule)(device, &info, nullptr, &stages[i].module), "vkCreateShaderModule");
  };
  stage(0, vertex, sizeof vertex, vertexKind);
  stage(1, fragment, sizeof fragment, fragmentKind);
  VkPipelineVertexInputStateCreateInfo input{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
  VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
  assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
  viewport.viewportCount = viewport.scissorCount = 1;
  VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
  raster.lineWidth = 1;
  VkPipelineMultisampleStateCreateInfo samples{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
  samples.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
  VkPipelineDepthStencilStateCreateInfo stencil{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
  VkPipelineColorBlendAttachmentState blend{};
  blend.colorWriteMask = 15;
  VkPipelineColorBlendStateCreateInfo blending{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
  blending.attachmentCount = 1;
  blending.pAttachments = &blend;
  const VkDynamicState states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
  VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
  dynamic.dynamicStateCount = 2;
  dynamic.pDynamicStates = states;
  VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
  info.stageCount = 2;
  info.pStages = stages;
  info.pVertexInputState = &input;
  info.pInputAssemblyState = &assembly;
  info.pViewportState = &viewport;
  info.pRasterizationState = &raster;
  info.pMultisampleState = &samples;
  if (depth) info.pDepthStencilState = &stencil;
  info.pColorBlendState = &blending;
  info.pDynamicState = &dynamic;
  info.layout = pipelineLayout;
  info.renderPass = pass;
  VkPipeline pipeline;
  require(GAME(vkCreateGraphicsPipelines)(device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline), "vkCreateGraphicsPipelines");
  return pipeline;
}

static void turn(VkCommandBuffer cmd, VkImage image, VkImageLayout from, VkImageLayout to, bool depth = false) {
  VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.image = image;
  b.subresourceRange = {VkImageAspectFlags(depth ? VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT :
                                           VK_IMAGE_ASPECT_COLOR_BIT), 0, 1, 0, 1};
  b.oldLayout = from;
  b.newLayout = to;
  // As UE's helper derives them from the layouts.
  const auto access = [](VkImageLayout layout) -> VkAccessFlags {
    switch (layout) {
    case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL: return VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL: return VK_ACCESS_INPUT_ATTACHMENT_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
    case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL: return VK_ACCESS_TRANSFER_READ_BIT;
    case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL: return VK_ACCESS_TRANSFER_WRITE_BIT;
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
      return VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    default: return 0;
    }
  };
  b.srcAccessMask = access(from);
  b.dstAccessMask = access(to);
  GAME(vkCmdPipelineBarrier)(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr,
                             0, nullptr, 1, &b);
}

struct Drawer {
  VkCommandBuffer cmd;
  VkDescriptorPool pool;
  VkDescriptorSetLayout layouts[4];
  Buffer ring;
  VkSampler sampler;
  uint32_t used{};

  // One draw in UE's order: pipeline, sets, viewport, bind, draw.
  void draw(VkPipeline pipeline, VkRect2D rect, std::initializer_list<std::pair<const Target*, VkImageLayout>> images,
            const float* view, VkDeviceSize viewBytes) {
    GAME(vkCmdBindPipeline)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    VkDescriptorSet sets[4];
    VkDescriptorSetAllocateInfo allocation{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, pool, 4, layouts};
    require(GAME(vkAllocateDescriptorSets)(device, &allocation, sets), "vkAllocateDescriptorSets");
    VkWriteDescriptorSet writes[8]{};
    VkDescriptorBufferInfo buffers[3];
    VkDescriptorImageInfo samples[5];
    uint32_t count = 0;
    const auto uniform = [&](VkDescriptorSet set, uint32_t binding, VkDeviceSize bytes, const void* data) {
      if (used + bytes > uniformRingSize) used = 0;
      if (data) memcpy(ring.data + used, data, bytes);
      buffers[count] = {ring.buffer, used, bytes};
      used += uint32_t(bytes + 255) & ~255u;
      writes[count] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, binding, 0, 1,
                       VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &buffers[count]};
      ++count;
    };
    uniform(sets[0], 0, 48, nullptr);
    uniform(sets[3], 0, 512, nullptr);
    uniform(sets[3], 1, viewBytes, view);
    uint32_t binding = 2;
    for (const auto& [target, layout] : images) {
      samples[count - 3] = {sampler, target->view, layout};
      writes[count] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets[3], binding++, 0, 1,
                       VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &samples[count - 3]};
      ++count;
    }
    GAME(vkUpdateDescriptorSets)(device, count, writes, 0, nullptr);
    const VkViewport viewport{0, 0, float(rect.extent.width), float(rect.extent.height), 0, 1};
    GAME(vkCmdSetViewport)(cmd, 0, 1, &viewport);
    GAME(vkCmdSetScissor)(cmd, 0, 1, &rect);
    GAME(vkCmdBindDescriptorSets)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout, 0, 4, sets, 0, nullptr);
    GAME(vkCmdDrawIndexed)(cmd, 3, 1, 0, 0, 0);
  }
  void begin(VkRenderPass pass, VkFramebuffer framebuffer) const {
    VkRenderPassBeginInfo info{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, pass, framebuffer, {{}, output}};
    GAME(vkCmdBeginRenderPass)(cmd, &info, VK_SUBPASS_CONTENTS_INLINE);
  }
  void end() const { GAME(vkCmdEndRenderPass)(cmd); }
};

static float half(uint16_t h) {
  const int exponent = h >> 10 & 31;
  return exponent ? std::ldexp(1.f + (h & 1023) / 1024.f, exponent - 15) : 0;
}

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "none";
  for (auto* name : {"GRAVEL_ENHANCE", "GRAVEL_SCALER", "GRAVEL_FG", "GRAVEL_ANTILAG", "GRAVEL_AO"}) unsetenv(name);
  setenv("VK_DRIVER_FILES", "/usr/share/vulkan/icd.d/radeon_icd.json", 1);
  if (mode == "none") setenv("GRAVEL_ENHANCE", "0", 1);
  else if (mode == "late" || mode == "ring") setenv("GRAVEL_SCALER", "fsr3", 1);
  else if (mode.rfind("fsr", 0) == 0) setenv("GRAVEL_SCALER", mode.c_str(), 1);
  else if (mode == "fg2" || mode == "fg3") setenv("GRAVEL_FG", mode.c_str() + 2, 1);
  else if (mode == "cortao") setenv("GRAVEL_AO", "cortao", 1);
  else if (mode == "antilag") setenv("GRAVEL_ANTILAG", "1", 1);
  else require(mode == "off" || mode == "switch", "a known mode");
  identifyIntro();
  require((enhancedExports() == exports) == (mode == "none"), "the original table exactly with GRAVEL_ENHANCE=0");
  if (mode == "late") area.extent = {640, 360};

  // UE asks for Vulkan 1.0.1 and nothing else.
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.apiVersion = VK_MAKE_VERSION(1, 0, 1);
  const char* layer = "VK_LAYER_KHRONOS_validation";
  const char* instanceExtensions[] = {VK_KHR_SURFACE_EXTENSION_NAME, VK_EXT_HEADLESS_SURFACE_EXTENSION_NAME,
                                      VK_EXT_DEBUG_UTILS_EXTENSION_NAME, VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME};
  const VkInstanceCreateInfo instanceInfo{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &app, 1, &layer, 4, instanceExtensions};
  VkInstance instance;
  require(GAME(vkCreateInstance)(&instanceInfo, nullptr, &instance), "vkCreateInstance");
  VkDebugUtilsMessengerCreateInfoEXT listen{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
  listen.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
  listen.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT;
  listen.pfnUserCallback = [](VkDebugUtilsMessageSeverityFlagBitsEXT, VkDebugUtilsMessageTypeFlagsEXT,
                              const VkDebugUtilsMessengerCallbackDataEXT* data, void*) -> VkBool32 {
    // AMD's own FSR 4 shaders write three of four channels. The fourth is never read.
    if (data->pMessageIdName && strstr(data->pMessageIdName, "OpImageWrite-08795")) return VK_FALSE;
    if (++validationMessages <= 10) fprintf(stderr, "%s\n", data->pMessage);
    return VK_FALSE;
  };
  VkDebugUtilsMessengerEXT messenger;
  require(reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT"))(
      instance, &listen, nullptr, &messenger), "vkCreateDebugUtilsMessengerEXT");
  VkSurfaceKHR surface;
  const VkHeadlessSurfaceCreateInfoEXT headless{VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT};
  require(reinterpret_cast<PFN_vkCreateHeadlessSurfaceEXT>(vkGetInstanceProcAddr(instance, "vkCreateHeadlessSurfaceEXT"))(
      instance, &headless, nullptr, &surface), "vkCreateHeadlessSurfaceEXT");

  uint32_t count = 1;
  GAME(vkEnumeratePhysicalDevices)(instance, &count, &gpu);
  VkPhysicalDeviceProperties properties;
  GAME(vkGetPhysicalDeviceProperties)(gpu, &properties);
  require(properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU, "a real graphics card");
  VkPhysicalDeviceFeatures features;
  GAME(vkGetPhysicalDeviceFeatures)(gpu, &features);
  const float priority = 1;
  const VkDeviceQueueCreateInfo queues{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, 0, 1, &priority};
  const char* swapchainName = VK_KHR_SWAPCHAIN_EXTENSION_NAME;
  const VkDeviceCreateInfo deviceInfo{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, nullptr, 0, 1, &queues, 0, nullptr, 1, &swapchainName, &features};
  require(GAME(vkCreateDevice)(gpu, &deviceInfo, nullptr, &device), "vkCreateDevice");
  require((enhance.load() != nullptr) == (mode != "none"), "the library");
  VkQueue queue;
  GAME(vkGetDeviceQueue)(device, 0, 0, &queue);

  VkSwapchainCreateInfoKHR chainInfo{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
  chainInfo.surface = surface;
  VkSurfaceCapabilitiesKHR limits;
  require(GAME(vkGetPhysicalDeviceSurfaceCapabilitiesKHR)(gpu, surface, &limits), "the surface");
  chainInfo.minImageCount = std::max(3u, limits.minImageCount);
  chainInfo.imageFormat = VK_FORMAT_B8G8R8A8_UNORM;
  chainInfo.imageExtent = output;
  chainInfo.imageArrayLayers = 1;
  chainInfo.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  chainInfo.preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
  chainInfo.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
  chainInfo.presentMode = VK_PRESENT_MODE_FIFO_KHR;
  VkSwapchainKHR chain;
  require(GAME(vkCreateSwapchainKHR)(device, &chainInfo, nullptr, &chain), "vkCreateSwapchainKHR");
  GAME(vkGetSwapchainImagesKHR)(device, chain, &count, nullptr);
  std::vector<VkImage> screens(count);
  require(GAME(vkGetSwapchainImagesKHR)(device, chain, &count, screens.data()), "vkGetSwapchainImagesKHR");

  constexpr VkImageUsageFlags color = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
  const auto depth = makeTarget(VK_FORMAT_D32_SFLOAT_S8_UINT, (color & ~VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) |
                                                              VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
  const auto velocity = makeTarget(VK_FORMAT_R16G16_UNORM, color), scene = makeTarget(VK_FORMAT_B10G11R11_UFLOAT_PACK32, color),
             normals = makeTarget(VK_FORMAT_A2B10G10R10_UNORM_PACK32, color), back = makeTarget(VK_FORMAT_B8G8R8A8_UNORM, color),
             graded = makeTarget(VK_FORMAT_B8G8R8A8_UNORM, color),
             ao = makeTarget(VK_FORMAT_R8_UNORM, color | VK_IMAGE_USAGE_STORAGE_BIT);
  const Target history[] = {makeTarget(VK_FORMAT_R16G16B16A16_SFLOAT, color), makeTarget(VK_FORMAT_R16G16B16A16_SFLOAT, color)};
  const auto readback = makeBuffer(uniformRingSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT);

  Drawer ue{};
  const uint32_t ringSize = mode == "ring" ? ConstantRing::size : uniformRingSize;
  ue.ring = makeBuffer(ringSize, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
  if (mode == "ring") {  // What its open() and create() do in the game, where they also patch the uploader.
    constantRing.device = device;
    ringBuffer = ue.ring.buffer;
    constantRing.memory = ue.ring.memory;
  }
  VkSamplerCreateInfo sampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
  sampler.maxLod = VK_LOD_CLAMP_NONE;
  require(GAME(vkCreateSampler)(device, &sampler, nullptr, &ue.sampler), "vkCreateSampler");
  std::vector<VkDescriptorSetLayoutBinding> bindings;
  for (uint32_t i = 0; i < 6; ++i)
    bindings.push_back({i, i < 2 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_ALL_GRAPHICS});
  for (uint32_t i = 0; i < 4; ++i) {
    const VkDescriptorSetLayoutCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, i == 3 ? 6u : !i, bindings.data()};
    require(GAME(vkCreateDescriptorSetLayout)(device, &info, nullptr, &ue.layouts[i]), "vkCreateDescriptorSetLayout");
  }
  const VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 4, ue.layouts};
  require(GAME(vkCreatePipelineLayout)(device, &layoutInfo, nullptr, &pipelineLayout), "vkCreatePipelineLayout");

  const auto taaPass = makePass(VK_FORMAT_R16G16B16A16_SFLOAT, true), ldrPass = makePass(VK_FORMAT_B8G8R8A8_UNORM, false),
             aoPass = makePass(VK_FORMAT_R8_UNORM, false);
  const VkFramebuffer taaBuffers[] = {makeFramebuffer(taaPass, {history[0].view, depth.view}),
                                      makeFramebuffer(taaPass, {history[1].view, depth.view})};
  const auto backBuffer = makeFramebuffer(ldrPass, {back.view}), gradedBuffer = makeFramebuffer(ldrPass, {graded.view}),
             aoBuffer = makeFramebuffer(aoPass, {ao.view});
  const auto taa = makePipeline(toneVertex, TonePass, taaFragment, TaaPass, taaPass, true);
  const auto tone = makePipeline(toneVertex, TonePass, sceneFragment, 0, ldrPass, false);
  const auto post = makePipeline(postVertex, PostPass, sceneFragment, 0, ldrPass, false);
  const auto stretch = makePipeline(slateVertex, 0, upscaleFragment, UpscalePass, ldrPass, false);
  const auto slate = makePipeline(slateVertex, 0, slateFragment, 0, ldrPass, false);
  const auto ssao = makePipeline(slateVertex, 0, aoFragment, AoPass, aoPass, false);

  constexpr uint32_t flight = 3;
  VkCommandPool commands;
  const VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, 0};
  require(GAME(vkCreateCommandPool)(device, &poolInfo, nullptr, &commands), "vkCreateCommandPool");
  VkCommandBuffer buffers[flight];
  const VkCommandBufferAllocateInfo buffersInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, commands, VK_COMMAND_BUFFER_LEVEL_PRIMARY, flight};
  require(GAME(vkAllocateCommandBuffers)(device, &buffersInfo, buffers), "vkAllocateCommandBuffers");
  VkFence fences[flight], acquireFences[flight], longFence;
  VkSemaphore acquired[flight];
  std::vector<VkSemaphore> done(screens.size());  // One per image: free again once that image has been acquired again.
  VkDescriptorPool pools[flight];
  const VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, VK_FENCE_CREATE_SIGNALED_BIT};
  const VkSemaphoreCreateInfo semaphoreInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
  const VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 64}, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 64}};
  const VkDescriptorPoolCreateInfo descriptorInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 64, 2, sizes};
  for (uint32_t i = 0; i < flight; ++i) {
    require(GAME(vkCreateFence)(device, &fenceInfo, nullptr, &fences[i]), "vkCreateFence");
    require(GAME(vkCreateFence)(device, &fenceInfo, nullptr, &acquireFences[i]), "vkCreateFence");
    require(GAME(vkCreateSemaphore)(device, &semaphoreInfo, nullptr, &acquired[i]), "vkCreateSemaphore");
    require(GAME(vkCreateDescriptorPool)(device, &descriptorInfo, nullptr, &pools[i]), "vkCreateDescriptorPool");
  }

  for (auto& semaphore : done)
    require(GAME(vkCreateSemaphore)(device, &semaphoreInfo, nullptr, &semaphore), "vkCreateSemaphore");

  // Row vectors. A still camera, 10 units to the near plane, reversed infinite depth.
  float view[114][4]{};
  for (unsigned base : {8u, 12u, 110u})
    for (unsigned i = 0; i < 4; ++i) view[base + i][i] = 1;
  view[24][0] = 1.9444f;
  view[25][1] = 3.4568f;
  view[26][3] = 1;
  view[27][2] = 10;
  view[28][0] = 1 / view[24][0];
  view[29][1] = 1 / view[25][1];
  view[30][3] = .1f;
  view[31][2] = 1;

  const auto indices = makeBuffer(uniformRingSize, VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
  for (uint16_t i = 0; i < 3; ++i) reinterpret_cast<uint16_t*>(indices.data)[i] = i;

  constexpr unsigned frames = 40;
  unsigned skippedTaa = 0;
  for (unsigned n = 0; n < frames; ++n) {
    const auto i = n % flight;
    if (mode == "switch" && n % 5 == 0) {
      // Upscaler, images, occlusion. Ends with everything off.
      static constexpr int steps[][3] = {{0, 0, 0}, {1, 0, 0}, {1, 2, 0}, {2, 3, 1}, {0, 3, 2}, {0, 0, 1}, {3, 0, 2}, {0, 0, 0}};
      const auto& step = steps[n / 5];
      forced.scaler = step[0];
      forced.images = step[1];
      forced.occlusion = step[2];
      forced.shadows = step[2] == 2;  // As the menu's Ray Traced. There is no base pass here, so nothing is traced.
      forced.antiLag = n / 5 % 2;
    }
    if (n == frames / 2) {  // The window changes.
      require(GAME(vkDeviceWaitIdle)(device), "vkDeviceWaitIdle");
      GAME(vkDestroySwapchainKHR)(device, chain, nullptr);
      require(GAME(vkCreateSwapchainKHR)(device, &chainInfo, nullptr, &chain), "vkCreateSwapchainKHR");
      count = uint32_t(screens.size());
      require(GAME(vkGetSwapchainImagesKHR)(device, chain, &count, screens.data()), "vkGetSwapchainImagesKHR");
      require(mode == "none" || !frame.known, "nothing known about the new chain");
    }
    require(GAME(vkWaitForFences)(device, 1, &fences[i], VK_TRUE, 5000000000), "vkWaitForFences");
    GAME(vkResetFences)(device, 1, &fences[i]);
    GAME(vkResetDescriptorPool)(device, pools[i], 0);
    ue.pool = pools[i];
    const auto cmd = ue.cmd = buffers[i];
    const VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    require(GAME(vkBeginCommandBuffer)(cmd, &begin), "vkBeginCommandBuffer");
    GAME(vkCmdBindIndexBuffer)(cmd, indices.buffer, 0, VK_INDEX_TYPE_UINT16);
    if (!n) {
      constexpr VkImageSubresourceRange whole{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
      const auto clear = [&](const Target& t, VkClearColorValue value, VkImageLayout after) {
        turn(cmd, t.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        GAME(vkCmdClearColorImage)(cmd, t.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &value, 1, &whole);
        turn(cmd, t.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, after);
      };
      clear(velocity, {}, readLayout);
      clear(scene, {{0, .5f, 0, 0}}, readLayout);
      clear(normals, {{.5f, .5f, 0, 0}}, readLayout);  // Towards the camera.
      clear(graded, {}, readLayout);
      clear(back, {}, readLayout);
      clear(ao, {}, readLayout);
      for (const auto& t : history) clear(t, {}, readLayout);
      turn(cmd, depth.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, true);
      const VkClearDepthStencilValue value{.01f, 0};
      const VkImageSubresourceRange both{VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1, 0, 1};
      GAME(vkCmdClearDepthStencilImage)(cmd, depth.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &value, 1, &both);
      turn(cmd, depth.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, depthAttachment, true);
    }
    const auto& target = history[n % 2];
    const auto& previous = history[(n + 1) % 2];

    turn(cmd, ao.image, readLayout, colorLayout);
    ue.begin(aoPass, aoBuffer);
    ue.draw(ssao, area, {{&normals, readLayout}, {&graded, readLayout}, {&depth, depthRead}}, view[0], 864);
    ue.end();
    turn(cmd, ao.image, colorLayout, readLayout);

    view[26][0] = n % 2 ? .3f / float(area.extent.width) : -.3f / float(area.extent.width);
    turn(cmd, target.image, readLayout, colorLayout);
    ue.begin(taaPass, taaBuffers[n % 2]);
    ue.draw(taa, area, {{&depth, depthRead}, {&scene, readLayout}, {&previous, readLayout}, {&velocity, readLayout}}, view[0], sizeof view);
    ue.draw(taa, area, {{&depth, depthRead}, {&scene, readLayout}, {&previous, readLayout}, {&velocity, readLayout}}, view[0], sizeof view);
    skippedTaa += frame.pass.replaced;
    ue.end();
    turn(cmd, target.image, colorLayout, readLayout);

    turn(cmd, graded.image, readLayout, colorLayout);
    ue.begin(ldrPass, gradedBuffer);
    ue.draw(tone, area, {{&target, readLayout}}, view[0], sizeof view);
    ue.end();
    turn(cmd, graded.image, colorLayout, readLayout);

    turn(cmd, back.image, readLayout, colorLayout);
    ue.begin(ldrPass, backBuffer);
    ue.draw(mode == "late" ? stretch : post, {{}, output}, {{&graded, readLayout}}, view[0], sizeof view);
    ue.end();
    turn(cmd, back.image, colorLayout, readLayout);
    // The interface, which starts with an empty pass in some frames.
    if (n % 3 == 0) {
      turn(cmd, back.image, readLayout, colorLayout);
      ue.begin(ldrPass, backBuffer);
      ue.end();
      turn(cmd, back.image, colorLayout, readLayout);
    }
    turn(cmd, back.image, readLayout, colorLayout);
    ue.begin(ldrPass, backBuffer);
    ue.draw(slate, {{}, {200, 100}}, {{&graded, readLayout}}, view[0], sizeof view);
    ue.end();
    require(mode == "none" || !frame.known || (frame.phase == FrameState::Done) == frame.havePrepared, "the start of the interface");
    turn(cmd, back.image, colorLayout, readLayout);

    const bool busy = n == 12;
    if (busy) {
      // Some 50 ms of work. UE waits for its acquire fence at once, and that must not become a wait for the queue.
      const VkFenceCreateInfo unsignalled{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
      require(GAME(vkCreateFence)(device, &unsignalled, nullptr, &longFence), "vkCreateFence");
      VkCommandBuffer work;
      auto one = buffersInfo;
      one.commandBufferCount = 1;
      require(GAME(vkAllocateCommandBuffers)(device, &one, &work), "vkAllocateCommandBuffers");
      require(GAME(vkBeginCommandBuffer)(work, &begin), "vkBeginCommandBuffer");
      for (int pass = 0; pass < 150; ++pass) {
        const VkMemoryBarrier order{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT};
        GAME(vkCmdFillBuffer)(work, readback.buffer, 0, VK_WHOLE_SIZE, uint32_t(pass));
        GAME(vkCmdPipelineBarrier)(work, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &order, 0, nullptr, 0, nullptr);
      }
      require(GAME(vkEndCommandBuffer)(work), "vkEndCommandBuffer");
      const VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &work};
      require(GAME(vkQueueSubmit)(queue, 1, &submit, longFence), "vkQueueSubmit");
    }
    uint32_t index;
    const auto before = std::chrono::steady_clock::now();
    require(GAME(vkResetFences)(device, 1, &acquireFences[i]), "vkResetFences");
    require(GAME(vkAcquireNextImageKHR)(device, chain, UINT64_MAX, acquired[i], acquireFences[i], &index), "vkAcquireNextImageKHR");
    require(GAME(vkWaitForFences)(device, 1, &acquireFences[i], VK_TRUE, UINT64_MAX), "vkWaitForFences");
    require(GAME(vkGetFenceStatus)(device, acquireFences[i]), "a signalled acquire fence");
    if (busy) {
      fprintf(stderr, "acquire took %.2f ms behind the long work\n",
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - before).count());
      require(GAME(vkGetFenceStatus)(device, longFence) == VK_NOT_READY, "an acquire that does not wait for the queue");
    }
    turn(cmd, back.image, colorLayout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    turn(cmd, screens[index], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    constexpr VkImageSubresourceLayers one{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    const VkImageCopy copy{one, {}, one, {}, {output.width, output.height, 1}};
    GAME(vkCmdCopyImage)(cmd, back.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, screens[index], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
    turn(cmd, back.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, colorLayout);
    turn(cmd, screens[index], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
    if (n == frames - 1) {
      // One pixel each: UE's TAA output, the ambient occlusion, the back buffer away from the interface.
      VkDeviceSize offset = 0;
      for (const auto* t : {&target, &ao, &back}) {
        turn(cmd, t->image, readLayout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        const VkBufferImageCopy pixel{offset, 0, 0, one, {300, 200, 0}, {1, 1, 1}};
        GAME(vkCmdCopyImageToBuffer)(cmd, t->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback.buffer, 1, &pixel);
        turn(cmd, t->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readLayout);
        offset += 16;
      }
    }
    require(GAME(vkEndCommandBuffer)(cmd), "vkEndCommandBuffer");
    const VkPipelineStageFlags wait = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
    const VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 1, &acquired[i], &wait, 1, &cmd, 1, &done[index]};
    require(GAME(vkQueueSubmit)(queue, 1, &submit, fences[i]), "vkQueueSubmit");
    const VkPresentInfoKHR present{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR, nullptr, 1, &done[index], 1, &chain, &index};
    require(GAME(vkQueuePresentKHR)(queue, &present), "vkQueuePresentKHR");
  }
  require(GAME(vkDeviceWaitIdle)(device), "vkDeviceWaitIdle");
  require(GAME(vkGetFenceStatus)(device, longFence), "the long work's fence");
  GAME(vkDestroyFence)(device, longFence, nullptr);
  for (auto fence : acquireFences) {
    require(GAME(vkResetFences)(device, 1, &fence), "vkResetFences");
    require(GAME(vkGetFenceStatus)(device, fence) == VK_NOT_READY, "a reset fence");
    GAME(vkDestroyFence)(device, fence, nullptr);
  }

  const auto* taaPixel = reinterpret_cast<const uint16_t*>(readback.data);
  const float red = half(taaPixel[0]), green = half(taaPixel[1]);
  const int visibility = readback.data[16], shownBlue = readback.data[32], shownGreen = readback.data[33];
  fprintf(stderr, "%s: TAA output %.3f %.3f, occlusion %d, back buffer green %d blue %d, %u of %u TAA passes replaced, %u validation errors\n",
          mode.c_str(), red, green, visibility, shownGreen, shownBlue, skippedTaa, frames, validationMessages);
  // UE's stand-in for TAA paints red, the scene is green.
  const bool upscaling = mode.rfind("fsr", 0) == 0 || mode == "late" || mode == "ring";
  if (mode == "switch") require(skippedTaa >= 12 && skippedTaa <= 20 && red == 1 && green == 0, "switching");
  else if (upscaling) require(skippedTaa >= frames - 5 && red < .02f && std::abs(green - .5f) < .05f, "the picture of FSR");
  else require(!skippedTaa && red == 1 && green == 0, "UE's own TAA");
  // Its stand-in for the upscale pass paints blue.
  require(std::abs(shownGreen - 64) <= 2 && shownBlue <= 2, "the back buffer");
  // UE's stand-in for ambient occlusion paints 0. A flat wall has none, which is white.
  require(mode == "cortao" ? visibility > 200 : visibility == 0, "the ambient occlusion");
  GAME(vkDestroySwapchainKHR)(device, chain, nullptr);
  if (mode == "late") {
    require(std::abs(frame.mipBias + .585f) < .001f, "the mip bias");
    require(biasedSampler(device, ue.sampler) != ue.sampler, "a sampler with the bias");
  } else {
    require(!frame.mipBias, "no mip bias at full size");
  }
  if (mode == "none") require(!enhance.load() && !enhanceLibrary, "no library with GRAVEL_ENHANCE=0");
  else enhance.load()->close(), enhance = nullptr;  // The stand-ins for UE's own objects are not worth destroying.
  if (validationMessages) return 1;
  fprintf(stderr, "bridge frames, %s: PASS\n", mode.c_str());
  std::_Exit(0);
}
