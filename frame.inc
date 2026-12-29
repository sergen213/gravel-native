// The enhancements of gravel-enhance.so, chosen in the game's graphics menu. GRAVEL_ENHANCE=0 turns all of this off:
// the game then keeps the original export table and the library is never loaded.
// These win over the menu, 0 included:
//   GRAVEL_SCALER=fsr3|fsr4|fsr4lite   GRAVEL_FG=2|3   GRAVEL_ANTILAG=1   GRAVEL_AO=cortao|rays
//   GRAVEL_RAY_SHADOWS=1 (contact shadows of the sun)
// GRAVEL_RAYS=1 builds the ray scene even if nothing uses it, GRAVEL_RAYS=check also compares it with UE's depth.
// GRAVEL_RAYS=0 makes a device without ray tracing, so that the menu cannot switch it on either.
#include "enhance/device.hpp"
#include "enhance/library.hpp"
#include <X11/extensions/Xrandr.h>
#include <cmath>
#include <dlfcn.h>
#include <string>

// What applies to the frame being recorded. Only changes between two frames.
static gravel::Options options;
static gravel::Abilities abilities;

// The environment, or -1 where it leaves the choice to the menu.
static struct { int scaler = -1, images = -1, antiLag = -1, occlusion = -1, rays = -1, shadows = -1; } forced;

static void readForcedOptions() {
  const auto choose = [](const char* name, std::initializer_list<const char*> values) {
    const char* value = getenv(name);
    if (!value || !*value) return -1;
    if (!strcmp(value, "0")) return 0;
    int n = 0;
    for (const char* known : values) {
      ++n;
      if (!strcmp(value, known)) return n;
    }
    fprintf(stderr, "[Gravel] Ignoring %s=%s\n", name, value);
    return -1;
  };
  forced = {choose("GRAVEL_SCALER", {"fsr3", "fsr4", "fsr4lite"}), choose("GRAVEL_FG", {"1", "2", "3"}),
            choose("GRAVEL_ANTILAG", {"1"}), choose("GRAVEL_AO", {"cortao", "rays"}), choose("GRAVEL_RAYS", {"1", "check"}),
            choose("GRAVEL_RAY_SHADOWS", {"1"})};
}

static gravel::Options chosenOptions() {
  gravel::Options o{};
  menuOptions(o);
  if (forced.scaler >= 0) o.scaler = gravel::Scaler(forced.scaler);
  if (forced.images >= 0) o.generated = uint32_t(std::max(forced.images - 1, 0));
  if (forced.antiLag >= 0) o.antiLag = forced.antiLag;
  if (forced.occlusion >= 0) o.occlusion = gravel::Occlusion(forced.occlusion);
  // What this device cannot do.
  if ((o.scaler == gravel::Scaler::Fsr4 || o.scaler == gravel::Scaler::Fsr4Lite) && !abilities.fsr4) o.scaler = gravel::Scaler::Fsr3;
  if (!abilities.fsr3) o.scaler = gravel::Scaler::Off;
  if (!abilities.generation) o.generated = 0;
  o.antiLag &= abilities.antiLag;
  if ((o.occlusion == gravel::Occlusion::Cortao && !abilities.cortao) ||
      (o.occlusion == gravel::Occlusion::Traced && !addressedBuffers))
    o.occlusion = gravel::Occlusion::Game;
  if (forced.shadows >= 0) o.tracedShadows = forced.shadows;
  o.tracedShadows &= addressedBuffers;
  return o;
}

// Null until the device exists and after it is gone. UE's game thread reads it for sampleInput().
static std::atomic<const gravel::Library*> enhance;
static const gravel::Library* enhanceLibrary;  // Loaded, but maybe without a usable device.
static VkInstance enhanceInstance;
static VkDevice enhanceDevice;
static VkQueue enhanceQueue;

static void sampleInput() {
  if (auto* e = enhance.load(std::memory_order_acquire)) e->sampleInput();
}

static const gravel::Library* loadEnhanceLibrary() {
  Dl_info self;
  if (!dladdr(reinterpret_cast<const void*>(sampleInput), &self)) return nullptr;
  std::string path(self.dli_fname);
  path = path.substr(0, path.rfind('/') + 1) + "gravel-enhance.so";
  void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  auto* table = handle ? static_cast<const gravel::Library*>(dlsym(handle, "gravelLibrary")) : nullptr;
  if (!table || table->size != gravel::librarySize) {
    const char* why = handle ? "it does not match this bridge" : dlerror();
    fprintf(stderr, "[Gravel] Enhancements off: %s\n", why ? why : "cannot load the library");
    return nullptr;
  }
  return table;
}

// The passes that matter, by the SPIR-V of the current shader cook. shaderHash() makes the hash.
enum PassKind : uint32_t { TaaPass = 1, TonePass = 2, PostPass = 4, UpscalePass = 8, AoPass = 16, SunPass = 32,
                           ScenePass = TonePass | PostPass | UpscalePass };
struct KnownShader { size_t bytes; uint64_t hash; uint32_t kind; };
static std::vector<KnownShader> knownShaders{
    {36852, 0x022eb3a5c690ccf2, TaaPass},   // FPostProcessTemporalAAPS 40, 10
    {36576, 0x0ce627c3b05e311c, TaaPass},   // The same with responsive AA: 41, 11
    {6140, 0xe43dbe17e313a2ce, TonePass},   // TPostProcessTonemapVS<true>. TAA uses it too
    {5888, 0x20971eb2cbb870f7, TonePass},   // TPostProcessTonemapVS<false>
    {1784, 0xfd3f04a338303daa, PostPass},   // Vertex shader of the post materials
    // FPostProcessUpscalePS by r.Upscale.Quality. Its vertex shader is shared, and 1 is also FPostProcessPassThroughPS.
    {764, 0x8b47045d9db276c2, UpscalePass},     // 0
    {6976, 0x9f310e5833590b7e, UpscalePass},    // 2
    {8952, 0x70192a62f9bb5c95, UpscalePass},    // 3
    {16716, 0x2e203abf7984d51a, UpscalePass},   // 4
    {56596, 0xbc9cd99ac260aa58, UpscalePass},   // 5
    {60744, 0x9b989debd8fd6290, AoPass},    // The last ambient occlusion pass
    {152468, 0xdc05484a304dc00e, SunPass},  // TDeferredLightPS of a directional light
    {153680, 0x103ae8b4f7d4d123, SunPass},  // The same with lighting channels
};
static uint64_t shaderHash(const uint32_t* code, size_t bytes) {
  uint64_t h = 1469598103934665603;
  for (size_t i = 0; i < bytes / 4; ++i) h = (h ^ code[i]) * 1099511628211;
  return h;
}

struct FrameTarget { VkImage image; VkImageView view; uint32_t attachments; };
struct FrameImage { VkFormat format; VkExtent2D size; };
static std::mutex frameMutex;  // Guards the maps. Everything else belongs to UE's one recording thread.
static std::unordered_map<VkShaderModule, uint32_t> shaderKinds;
static std::unordered_map<VkPipeline, uint32_t> pipelineKinds;
static std::unordered_map<VkFramebuffer, FrameTarget> frameTargets;  // First colour attachment.
static std::unordered_map<VkImage, FrameImage> frameImages;          // All attachments.

static gravel::Picture framePicture(VkImage image, VkImageView view, VkImageLayout layout) {
  std::lock_guard lock(frameMutex);
  auto it = frameImages.find(image);
  if (!view || it == frameImages.end()) return {};
  return {image, view, it->second.format, it->second.size, layout};
}

struct FrameState {
  enum Phase { Idle, Scene, Written, Done };  // Written: the back buffer holds the scene, the interface comes next.
  enum Mode { Native, Late, Keep };  // FSR in place of UE's TAA, in place of UE's upscale pass, or nowhere.

  // For good.
  VkImage backBuffer{};  // Source of the last copy into a swapchain image.
  VkExtent2D output{};
  bool known{}, sawTaa{}, saidTaa{};
  bool failed[2]{};
  Mode ready = Keep;     // UE's own draws are only left out once everything has worked in an earlier frame.
  uint64_t presents{}, lastPrepared{};
  VkImage lastTaa{};
  uint32_t withoutUpscale{};  // Scaled frames since the start or the last upscale pass.
  float mipBias{};       // While UE renders fewer pixels than FSR puts out.
  // The draw being set up.
  uint32_t kind{};
  VkRect2D viewport{};
  VkDescriptorImageInfo images[8]{};  // Of the pixel stage, by binding. Only kept for the passes above.
  VkDescriptorBufferInfo view{};
  float rows[28 * 4];  // The start of that block.
  // The render pass being recorded.
  struct {
    FrameTarget target{};
    uint32_t kinds{};
    Mode mode = Keep;
    bool back{}, replaced{};
  } pass;
  // The frame.
  Phase phase{};
  gravel::Prepared prepared{};
  bool havePrepared{}, bypassed{}, upscaled{};
};
static FrameState frame;

static gravel::Picture sampledPicture(const VkDescriptorImageInfo& info) {
  return framePicture(storageImage(info.imageView), info.imageView, info.imageLayout);
}

static VkImageLayout currentDepthLayout(VkImage image) {
  std::lock_guard lock(depthMutex);
  auto it = depthLayouts.find(image);
  return it == depthLayouts.end() ? VK_IMAGE_LAYOUT_UNDEFINED : it->second;
}

// Which replacement this TAA pass allows. Other views than the player's, and a resize in progress, allow none.
static FrameState::Mode taaMode() {
  const auto& size = frame.viewport.extent;
  const auto& out = frame.output;
  if (!frame.known || !frame.view.buffer || frame.view.range < 114 * 16 || !size.width || !size.height ||
      size.width > out.width || size.height > out.height) return FrameState::Keep;
  if (size.width == out.width && size.height == out.height) return FrameState::Native;
  // A smaller picture has the same shape, up to rounding to whole and even pixels.
  const auto skew = int64_t(size.width) * out.height - int64_t(size.height) * out.width;
  return std::abs(skew) <= 4 * int64_t(std::max(out.width, out.height)) ? FrameState::Late : FrameState::Keep;
}

// The picture without anti-aliasing, for a pass whose own draw was left out.
static void passThrough(VkCommandBuffer cmd, const gravel::Picture& from, const gravel::Picture& to, const VkRect2D& rect) {
  VkImageMemoryBarrier b[2]{};
  for (auto& one : b) {
    one.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    one.srcQueueFamilyIndex = one.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    one.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    one.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
  }
  b[0].image = from.image;
  b[0].oldLayout = from.layout;
  b[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
  b[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
  b[1].image = to.image;
  b[1].oldLayout = to.layout;
  b[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
  b[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  constexpr auto all = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, transfer = VK_PIPELINE_STAGE_TRANSFER_BIT;
  vkCmdPipelineBarrier(cmd, all, transfer, 0, 0, nullptr, 0, nullptr, 2, b);
  VkImageBlit blit{};
  blit.srcSubresource = blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  blit.srcOffsets[0] = {rect.offset.x, rect.offset.y, 0};
  blit.srcOffsets[1] = {rect.offset.x + int32_t(rect.extent.width), rect.offset.y + int32_t(rect.extent.height), 1};
  std::copy_n(blit.srcOffsets, 2, blit.dstOffsets);
  vkCmdBlitImage(cmd, from.image, b[0].newLayout, to.image, b[1].newLayout, 1, &blit, VK_FILTER_NEAREST);
  for (auto& one : b) {
    std::swap(one.oldLayout, one.newLayout);
    one.srcAccessMask = one.dstAccessMask & VK_ACCESS_TRANSFER_WRITE_BIT;
    one.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
  }
  vkCmdPipelineBarrier(cmd, transfer, all, 0, 0, nullptr, 0, nullptr, 2, b);
}

static void scalerFailed(FrameState::Mode mode) {
  frame.ready = FrameState::Keep;
  if (!std::exchange(frame.failed[mode], true))
    fprintf(stderr, "[Gravel] Upscaler off %s, UE's temporal AA is back\n",
            mode == FrameState::Native ? "at full resolution scale" : "below full resolution scale");
}

// After UE's TAA pass, outside any pass. Its images are still in the layouts of the pass.
static void finishTaa(const gravel::Library& e, VkCommandBuffer cmd) {
  const auto mode = frame.pass.mode;
  if (mode == FrameState::Keep) return;
  if (!std::exchange(frame.saidTaa, true))
    fprintf(stderr, "[Gravel] Found UE's temporal AA: %ux%u for %ux%u\n", frame.viewport.extent.width,
            frame.viewport.extent.height, frame.output.width, frame.output.height);
  if (options.scaler == gravel::Scaler::Off && !options.generated) return;
  if (mode == FrameState::Late && ++frame.withoutUpscale == 300)
    fputs("[Gravel] No upscale pass in 300 frames below full resolution scale: r.Upscale.Quality is 1 or the shader cook has "
          "changed. Upscaling and frame generation wait for it\n", stderr);
  const auto color = sampledPicture(frame.images[3]);
  const auto target = framePicture(frame.pass.target.image, frame.pass.target.view, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
  gravel::SceneInputs in{sampledPicture(frame.images[2]), sampledPicture(frame.images[5]), frame.view, frame.rows, frame.viewport};
  const bool complete = color.image && target.image && in.depth.image && in.velocity.image;
  if (complete) {
    // UE's rule: history that is not the last output belongs to another picture.
    in.cut = storageImage(frame.images[4].imageView) != frame.lastTaa || frame.lastPrepared + 1 != frame.presents;
    const auto layout = currentDepthLayout(in.depth.image);
    in.depth.layout = depthRead;
    if (layout != depthRead) depthBarrier(cmd, in.depth.image, layout, depthRead);
    frame.havePrepared = e.prepare(cmd, in, frame.prepared);
    if (layout != depthRead) depthBarrier(cmd, in.depth.image, depthRead, layout);
    frame.lastTaa = target.image;
    frame.lastPrepared = frame.presents;
    if (frame.havePrepared) frame.phase = FrameState::Scene;
  }
  if (options.scaler == gravel::Scaler::Off || frame.failed[mode]) return;
  bool good = complete && frame.havePrepared;
  if (good && mode == FrameState::Native)
    good = e.upscale(cmd, options.scaler, frame.prepared, color, frame.viewport, target, false);
  if (frame.pass.replaced && complete && (!good || mode == FrameState::Late))
    passThrough(cmd, color, target, frame.viewport);
  if (!good) return scalerFailed(mode);
  if (mode == FrameState::Native) frame.ready = mode;
  else frame.bypassed = frame.pass.replaced;
}

// After UE has stretched the finished picture into the back buffer.
static void finishUpscale(const gravel::Library& e, VkCommandBuffer cmd) {
  constexpr auto mode = FrameState::Late;
  frame.withoutUpscale = 0;
  if (options.scaler == gravel::Scaler::Off || frame.failed[mode] || !frame.havePrepared) return;
  if (!frame.bypassed) {
    // This picture went through UE's TAA. Now that the place is known, the next one will not.
    frame.ready = mode;
    return;
  }
  gravel::Picture color{};
  for (const auto& info : frame.images) {
    if (info.imageView) color = sampledPicture(info);
    if (color.image) break;
  }
  const auto target = framePicture(frame.pass.target.image, frame.pass.target.view, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
  const VkRect2D rect{{}, frame.prepared.depth.size};
  frame.upscaled = color.image && target.image &&
      e.upscale(cmd, options.scaler, frame.prepared, color, rect, target, true);
  if (!frame.upscaled) scalerFailed(mode);
}

static void finishAo(const gravel::Library& e, VkCommandBuffer cmd) {
  gravel::Picture depth{}, normals{};
  for (const auto& info : frame.images) {
    if (!info.imageView) continue;
    const auto picture = sampledPicture(info);
    if (picture.format == VK_FORMAT_D32_SFLOAT_S8_UINT) depth = picture;
    if (picture.format == VK_FORMAT_A2B10G10R10_UNORM_PACK32) normals = picture;
  }
  if (!depth.image || !normals.image) return;
  depth.layout = currentDepthLayout(depth.image);
  const auto target = framePicture(frame.pass.target.image, frame.pass.target.view, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
  if (options.occlusion == gravel::Occlusion::Traced) {
    if (e.rays) e.rays->occlusion(cmd, depth, normals, frame.viewport, target);
  } else {
    e.cortao(cmd, depth, normals, frame.view, frame.viewport, target);
  }
}

// Before the first pass of the interface, outside any pass.
static void beforeInterface(const gravel::Library& e, VkCommandBuffer cmd) {
  frame.phase = FrameState::Done;
  if (!options.generated || filmPlaying) return;  // Films have a pace of their own.
  e.withoutInterface(cmd, frame.prepared,
      framePicture(frame.pass.target.image, frame.pass.target.view, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
      options.generated);
}

#include "enhance/rays/hooks.inc"

// UE has begun the pass, but nothing of it is recorded yet.
static bool passStillPending(VkCommandBuffer cmd) { return cmd == renderPass && pendingPass.renderPass; }

// True: leave this draw out.
static bool frameDraw(VkCommandBuffer cmd) {
  auto* e = enhance.load(std::memory_order_relaxed);
  if (!e) return false;
  auto& pass = frame.pass;
  if (pass.back && frame.kind & ScenePass) {
    if (frame.phase == FrameState::Scene) frame.phase = FrameState::Written;
  } else if (pass.back && frame.phase == FrameState::Written) {
    if (passStillPending(cmd)) beforeInterface(*e, cmd);
    else frame.phase = FrameState::Done;  // Too late for a picture without it. Nothing is generated from this frame.
  }
  if (frame.kind & TaaPass && !(pass.kinds & TaaPass)) {
    pass.mode = taaMode();
    pass.replaced = options.scaler != gravel::Scaler::Off && pass.mode != FrameState::Keep && pass.mode == frame.ready && !frame.failed[pass.mode] &&
        passStillPending(cmd);
  }
  if (frame.kind & SunPass && options.tracedShadows && passStillPending(cmd)) raySun(cmd);
  pass.kinds |= frame.kind;
  return frame.kind & TaaPass && pass.replaced;
}

static void WIN enhanced_vkCmdDrawIndexed(VkCommandBuffer cmd, uint32_t indices, uint32_t instances, uint32_t firstIndex,
    int32_t vertexOffset, uint32_t firstInstance) {
  if (frameDraw(cmd)) return;
  win_vkCmdDrawIndexed(cmd, indices, instances, firstIndex, vertexOffset, firstInstance);
  rayDraw(cmd, indices, instances, firstIndex, vertexOffset, firstInstance);
}

static void WIN enhanced_vkCmdDraw(VkCommandBuffer cmd, uint32_t vertices, uint32_t instances, uint32_t firstVertex,
    uint32_t firstInstance) {
  if (!frameDraw(cmd)) win_vkCmdDraw(cmd, vertices, instances, firstVertex, firstInstance);
}

static void WIN enhanced_vkCmdBeginRenderPass(VkCommandBuffer cmd, const VkRenderPassBeginInfo* info, VkSubpassContents contents) {
  if (auto* e = enhance.load(std::memory_order_relaxed)) {
    frame.pass = {};
    {
      std::lock_guard lock(frameMutex);
      auto it = frameTargets.find(info->framebuffer);
      if (it != frameTargets.end()) frame.pass.target = it->second;
    }
    frame.pass.back = frame.known && frame.pass.target.image == frame.backBuffer;
    // A pass that clears begins at once. Nothing of the scene survives it, so it is the interface's.
    if (frame.pass.back && frame.phase == FrameState::Written && info->clearValueCount) beforeInterface(*e, cmd);
  }
  rayPass(cmd, info->framebuffer);
  win_vkCmdBeginRenderPass(cmd, info, contents);
}

static void WIN enhanced_vkCmdEndRenderPass(VkCommandBuffer cmd) {
  auto* e = enhance.load(std::memory_order_relaxed);
  // The interface can start with a pass that stays empty.
  if (e && frame.pass.back && frame.phase == FrameState::Written && passStillPending(cmd)) beforeInterface(*e, cmd);
  win_vkCmdEndRenderPass(cmd);
  if (!e) return;
  const auto kinds = frame.pass.kinds;
  if (kinds & TaaPass) finishTaa(*e, cmd);
  else if (kinds & UpscalePass && frame.pass.back) finishUpscale(*e, cmd);
  else if (kinds & AoPass && options.occlusion != gravel::Occlusion::Game) finishAo(*e, cmd);
  frame.pass = {};
}

static void WIN enhanced_vkCmdBindPipeline(VkCommandBuffer cmd, VkPipelineBindPoint point, VkPipeline pipeline) {
  if (point == VK_PIPELINE_BIND_POINT_GRAPHICS) {
    std::lock_guard lock(frameMutex);
    auto it = pipelineKinds.find(pipeline);
    frame.kind = it == pipelineKinds.end() ? 0 : it->second;
  }
  rayBindPipeline(point, pipeline);
  win_vkCmdBindPipeline(cmd, point, pipeline);
}

static void WIN enhanced_vkCmdSetViewport(VkCommandBuffer cmd, uint32_t first, uint32_t count, const VkViewport* viewports) {
  if (!first && count)
    frame.viewport = {{int32_t(viewports->x), int32_t(viewports->y)},
                      {uint32_t(viewports->width), uint32_t(std::max(viewports->height, 0.f))}};
  win_vkCmdSetViewport(cmd, first, count, viewports);
}

// UE picks mips for the pixels it renders, FSR shows more of them. Copies of the samplers that blend between mips, with
// the difference as a bias, for the passes that fill the G-buffer: the base pass and decals. Everything else, the
// interface above all, keeps UE's.
struct SceneSampler { VkSamplerCreateInfo info; VkSampler copy; float bias; };
static std::unordered_map<VkSampler, SceneSampler> sceneSamplers;  // With frameMutex.
static std::vector<std::pair<uint64_t, VkSampler>> oldSamplers;    // With the frame that replaced them.
static constexpr uint32_t gbufferAttachments = 5;

static VkSampler biasedSampler(VkDevice device, VkSampler sampler) {
  std::lock_guard lock(frameMutex);
  auto it = sceneSamplers.find(sampler);
  if (it == sceneSamplers.end()) return sampler;
  auto& s = it->second;
  if (s.bias != frame.mipBias) {
    if (s.copy) oldSamplers.emplace_back(frame.presents, s.copy);
    auto info = s.info;
    info.mipLodBias += frame.mipBias;
    if (vkCreateSampler(device, &info, nullptr, &s.copy) != VK_SUCCESS) s.copy = VK_NULL_HANDLE;
    s.bias = frame.mipBias;
  }
  return s.copy ? s.copy : sampler;
}

static void freeOldSamplers(VkDevice device, bool all) {
  constexpr uint64_t flight = 16;  // Many more frames than UE and the presenter ever have under way.
  while (!oldSamplers.empty() && (all || oldSamplers.front().first + flight < frame.presents)) {
    vkDestroySampler(device, oldSamplers.front().second, nullptr);
    oldSamplers.erase(oldSamplers.begin());
  }
}

static VkResult WIN enhanced_vkCreateSampler(VkDevice device, const VkSamplerCreateInfo* info,
    const VkAllocationCallbacks* allocator, VkSampler* sampler) {
  const auto result = win_vkCreateSampler(device, info, allocator, sampler);
  if (result == VK_SUCCESS && !info->pNext && !info->compareEnable && !info->unnormalizedCoordinates && info->maxLod > 0 &&
      (info->anisotropyEnable || info->mipmapMode == VK_SAMPLER_MIPMAP_MODE_LINEAR)) {
    std::lock_guard lock(frameMutex);
    sceneSamplers[*sampler] = {*info, VK_NULL_HANDLE, 0};
  }
  return result;
}

static void WIN enhanced_vkDestroySampler(VkDevice device, VkSampler sampler, const VkAllocationCallbacks* allocator) {
  VkSampler copy = VK_NULL_HANDLE;
  {
    std::lock_guard lock(frameMutex);
    auto it = sceneSamplers.find(sampler);
    if (it != sceneSamplers.end()) {
      copy = it->second.copy;
      sceneSamplers.erase(it);
    }
  }
  vkDestroySampler(device, copy, nullptr);  // Only ever used where UE's own was.
  win_vkDestroySampler(device, sampler, allocator);
}

static const VkWriteDescriptorSet* biasSamplers(VkDevice device, uint32_t count, const VkWriteDescriptorSet* writes) {
  static thread_local std::vector<VkWriteDescriptorSet> fixed;
  static thread_local std::vector<VkDescriptorImageInfo> images;
  fixed.assign(writes, writes + count);
  images.resize(count);
  for (uint32_t i = 0; i < count; ++i) {
    auto& w = fixed[i];
    if (w.descriptorCount != 1 || (w.descriptorType != VK_DESCRIPTOR_TYPE_SAMPLER &&
                                   w.descriptorType != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)) continue;
    images[i] = *w.pImageInfo;
    images[i].sampler = biasedSampler(device, images[i].sampler);
    w.pImageInfo = &images[i];
  }
  return fixed.data();
}

// UE binds a pipeline first and then writes the sets of its draw in one call, those of the pixel stage last.
static void WIN enhanced_vkUpdateDescriptorSets(VkDevice device, uint32_t count, const VkWriteDescriptorSet* writes,
    uint32_t copyCount, const VkCopyDescriptorSet* copies) {
  if (frame.mipBias != 0 && frame.pass.target.attachments >= gbufferAttachments) writes = biasSamplers(device, count, writes);
  win_vkUpdateDescriptorSets(device, count, writes, copyCount, copies);
  rayUniforms(count, writes);
  raySunLight(count, writes);
  if (!count || !(frame.kind & (TaaPass | UpscalePass | AoPass | SunPass))) return;
  std::fill_n(frame.images, std::size(frame.images), VkDescriptorImageInfo{});
  frame.view = {};
  const auto set = writes[count - 1].dstSet;
  for (uint32_t i = 0; i < count; ++i) {
    const auto& w = writes[i];
    if (w.dstSet != set || w.descriptorCount != 1 || w.dstArrayElement) continue;
    if (w.descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER && w.dstBinding < std::size(frame.images))
      frame.images[w.dstBinding] = *w.pImageInfo;
    if (w.descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER && w.dstBinding == 1) {
      // UE's ring where ring.inc guards it, otherwise the copy that snapshotUniforms made.
      const auto& block = *w.pBufferInfo;
      if (block.range < sizeof frame.rows) continue;
      std::lock_guard lock(readbackMutex);
      const unsigned char* data = constantRing.data(block);
      if (data) {
        frame.view = block;
      } else {
        auto it = uniformSets.find(set);
        if (it == uniformSets.end() || it->second.bindings.size() < 2) continue;
        const auto& slice = it->second.bindings[1];
        if (!slice.buffer || block.range > slice.capacity) continue;
        data = slice.data;
        frame.view = {slice.buffer, slice.offset, block.range};
      }
      // All at once: this memory is slow to read, one value at a time above all.
      memcpy(frame.rows, data, sizeof frame.rows);
    }
  }
}

static VkResult WIN enhanced_vkCreateShaderModule(VkDevice device, const VkShaderModuleCreateInfo* info,
    const VkAllocationCallbacks* allocator, VkShaderModule* module) {
  const auto result = win_vkCreateShaderModule(device, info, allocator, module);
  if (result != VK_SUCCESS) return result;
  if (auto* r = rays()) r->shader(*module, *info);
  uint64_t hash = 0;
  for (const auto& known : knownShaders) {
    if (known.bytes != info->codeSize) continue;
    if (!hash) hash = shaderHash(info->pCode, info->codeSize);
    if (known.hash != hash) continue;
    std::lock_guard lock(frameMutex);
    shaderKinds[*module] = known.kind;
    if (known.kind & TaaPass) frame.sawTaa = true;
  }
  return result;
}

static void WIN enhanced_vkDestroyShaderModule(VkDevice device, VkShaderModule module, const VkAllocationCallbacks* allocator) {
  {
    std::lock_guard lock(frameMutex);
    shaderKinds.erase(module);
  }
  if (auto* r = rays(); r && module && r->forgetShader(module)) return;
  win_vkDestroyShaderModule(device, module, allocator);
}

static VkResult WIN enhanced_vkCreateGraphicsPipelines(VkDevice device, VkPipelineCache cache, uint32_t count,
    const VkGraphicsPipelineCreateInfo* infos, const VkAllocationCallbacks* allocator, VkPipeline* pipelines) {
  const auto result = win_vkCreateGraphicsPipelines(device, cache, count, infos, allocator, pipelines);
  std::lock_guard lock(frameMutex);
  for (uint32_t i = 0; i < count; ++i) {
    uint32_t kind = 0;
    for (uint32_t s = 0; s < infos[i].stageCount; ++s) {
      auto it = shaderKinds.find(infos[i].pStages[s].module);
      if (it != shaderKinds.end()) kind |= it->second;
    }
    if (auto* r = rays(); r && pipelines[i] && r->pipeline(pipelines[i], infos[i])) kind |= RayPass;
    if (kind && pipelines[i]) pipelineKinds[pipelines[i]] = kind;
  }
  return result;
}

static void WIN enhanced_vkDestroyPipeline(VkDevice device, VkPipeline pipeline, const VkAllocationCallbacks* allocator) {
  {
    std::lock_guard lock(frameMutex);
    pipelineKinds.erase(pipeline);
  }
  if (auto* r = rays(); r && pipeline) r->forgetPipeline(pipeline);
  win_vkDestroyPipeline(device, pipeline, allocator);
}

static VkResult WIN enhanced_vkCreateImage(VkDevice device, const VkImageCreateInfo* info,
    const VkAllocationCallbacks* allocator, VkImage* image) {
  const auto result = win_vkCreateImage(device, info, allocator, image);
  constexpr auto attachment = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
  if (result == VK_SUCCESS && info->usage & attachment && info->imageType == VK_IMAGE_TYPE_2D && info->arrayLayers == 1) {
    std::lock_guard lock(frameMutex);
    frameImages[*image] = {info->format, {info->extent.width, info->extent.height}};
  }
  return result;
}

static void WIN enhanced_vkDestroyImage(VkDevice device, VkImage image, const VkAllocationCallbacks* allocator) {
  {
    std::lock_guard lock(frameMutex);
    frameImages.erase(image);
  }
  // The driver can give the same handle to the next image.
  if (image && image == frame.backBuffer) frame.known = false;
  if (image && image == frame.lastTaa) frame.lastTaa = VK_NULL_HANDLE;
  win_vkDestroyImage(device, image, allocator);
}

static VkResult WIN enhanced_vkCreateFramebuffer(VkDevice device, const VkFramebufferCreateInfo* info,
    const VkAllocationCallbacks* allocator, VkFramebuffer* framebuffer) {
  const auto result = win_vkCreateFramebuffer(device, info, allocator, framebuffer);
  if (result == VK_SUCCESS && info->attachmentCount) {
    const FrameTarget target{storageImage(info->pAttachments[0]), info->pAttachments[0], info->attachmentCount};
    std::lock_guard lock(frameMutex);
    frameTargets[*framebuffer] = target;
  }
  if (result == VK_SUCCESS) rayTargets(*framebuffer, *info);
  return result;
}

static void WIN enhanced_vkDestroyFramebuffer(VkDevice device, VkFramebuffer framebuffer, const VkAllocationCallbacks* allocator) {
  {
    std::lock_guard lock(frameMutex);
    frameTargets.erase(framebuffer);
  }
  rayForgetTargets(framebuffer);
  win_vkDestroyFramebuffer(device, framebuffer, allocator);
}

static void WIN enhanced_vkCmdCopyImage(VkCommandBuffer cmd, VkImage src, VkImageLayout srcLayout, VkImage dst,
    VkImageLayout dstLayout, uint32_t count, const VkImageCopy* regions) {
  bool screen = false;
  {
    std::lock_guard lock(imageMutex);
    for (const auto& [chain, info] : swapchains)
      screen |= std::find(info.images.begin(), info.images.end(), dst) != info.images.end();
  }
  if (screen) {
    std::lock_guard lock(frameMutex);
    auto it = frameImages.find(src);
    frame.known = it != frameImages.end();
    frame.backBuffer = src;
    if (frame.known) frame.output = it->second.size;
  }
  win_vkCmdCopyImage(cmd, src, srcLayout, dst, dstLayout, count, regions);
}

// UE's images are no real swapchain images with our presenter, so they cannot have the layout for presentation.
static void WIN enhanced_vkCmdPipelineBarrier(VkCommandBuffer cmd, VkPipelineStageFlags src, VkPipelineStageFlags dst,
    VkDependencyFlags flags, uint32_t memoryCount, const VkMemoryBarrier* memory, uint32_t bufferCount,
    const VkBufferMemoryBarrier* buffers, uint32_t count, const VkImageMemoryBarrier* images) {
  VkImageMemoryBarrier local;
  auto* e = enhance.load(std::memory_order_relaxed);
  // UE changes them one at a time.
  if (e && count == 1 &&
      (images->oldLayout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR || images->newLayout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) &&
      e->owns(images->image)) {
    local = *images;
    for (auto* layout : {&local.oldLayout, &local.newLayout})
      if (*layout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) *layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    images = &local;
  }
  win_vkCmdPipelineBarrier(cmd, src, dst, flags, memoryCount, memory, bufferCount, buffers, count, images);
}

// In Hz, 0 when unknown. On a connection of its own: SDL uses the game's on another thread.
static float displayRate() {
  if (!surfaceWindow.display) return 0;
  void* x11 = dlopen("libX11.so.6", RTLD_NOW | RTLD_LOCAL);
  void* randr = dlopen("libXrandr.so.2", RTLD_NOW | RTLD_LOCAL);
  if (!x11 || !randr) return 0;
#define X(library, name) auto* name##_ = reinterpret_cast<decltype(&name)>(dlsym(library, #name))
  X(x11, XOpenDisplay);
  X(x11, XCloseDisplay);
  X(randr, XRRGetScreenInfo);
  X(randr, XRRConfigCurrentRate);
  X(randr, XRRFreeScreenConfigInfo);
#undef X
  if (!XOpenDisplay_ || !XCloseDisplay_ || !XRRGetScreenInfo_ || !XRRConfigCurrentRate_ || !XRRFreeScreenConfigInfo_) return 0;
  Display* display = XOpenDisplay_(DisplayString(surfaceWindow.display));
  if (!display) return 0;
  float rate = 0;
  if (auto* info = XRRGetScreenInfo_(display, surfaceWindow.window)) {
    rate = XRRConfigCurrentRate_(info);
    XRRFreeScreenConfigInfo_(info);
  }
  XCloseDisplay_(display);
  return rate;
}

// The presenter in the place of the driver's swapchain. A chain that it could not make is a real one.
static std::vector<VkSwapchainKHR> ownChains;
static bool presenting;
static bool ownChain(VkSwapchainKHR chain) {
  return std::find(ownChains.begin(), ownChains.end(), chain) != ownChains.end();
}
static VkResult createChain(VkDevice device, const VkSwapchainCreateInfoKHR* info, const VkAllocationCallbacks*, VkSwapchainKHR* chain) {
  if (presenting) {
    if (enhance.load()->createChain(info, chain, displayRate()) == VK_SUCCESS) {
      ownChains.push_back(*chain);
      return VK_SUCCESS;
    }
    presenting = false;
    abilities.generation = false;
    fputs("[Gravel] Frame generation off: UE gets the real swapchain\n", stderr);
  }
  auto local = *info;
  if (ownChain(local.oldSwapchain)) local.oldSwapchain = VK_NULL_HANDLE;
  return vkCreateSwapchainKHR(device, &local, nullptr, chain);
}
static VkResult chainImages(VkDevice device, VkSwapchainKHR chain, uint32_t* count, VkImage* images) {
  return ownChain(chain) ? enhance.load()->chainImages(chain, count, images) : vkGetSwapchainImagesKHR(device, chain, count, images);
}
static void destroyChain(VkDevice device, VkSwapchainKHR chain, const VkAllocationCallbacks*) {
  if (!ownChain(chain)) return vkDestroySwapchainKHR(device, chain, nullptr);
  enhance.load()->destroyChain(chain);
  ownChains.erase(std::find(ownChains.begin(), ownChains.end(), chain));
}
static VkResult acquireImage(VkDevice device, VkSwapchainKHR chain, uint64_t timeout, VkSemaphore semaphore, VkFence fence,
    uint32_t* index) {
  return ownChain(chain) ? enhance.load()->acquire(enhanceQueue, chain, semaphore, fence, index) :
                           vkAcquireNextImageKHR(device, chain, timeout, semaphore, fence, index);
}
static VkResult presentImage(VkQueue queue, const VkPresentInfoKHR* info) {
  return ownChain(info->pSwapchains[0]) ? enhance.load()->present(queue, info) : vkQueuePresentKHR(queue, info);
}

static VkResult WIN enhanced_vkCreateSwapchainKHR(VkDevice device, const VkSwapchainCreateInfoKHR* info,
    const VkAllocationCallbacks* allocator, VkSwapchainKHR* chain) {
  frame.known = false;
  return win_vkCreateSwapchainKHR(device, info, allocator, chain);
}

static void applyOptions(const gravel::Library& e) {
  const auto next = chosenOptions();
  if (next.scaler != options.scaler) {
    // Another choice is another attempt.
    frame.failed[0] = frame.failed[1] = false;
    frame.ready = FrameState::Keep;
    if (next.scaler == gravel::Scaler::Off) e.upscale(VK_NULL_HANDLE, next.scaler, {}, {}, {}, {}, false);  // Frees its memory.
  }
  if (next.scaler != options.scaler || next.generated != options.generated || next.antiLag != options.antiLag ||
      next.occlusion != options.occlusion || next.tracedShadows != options.tracedShadows) {
    static constexpr const char* scalers[] = {"UE's temporal AA", "FSR 3.1.4", "FSR 4.1.2", "FSR 4.1.2 Lite"};
    fprintf(stderr, "[Gravel] Options: %s, %u generated images, Anti-Lag 2 %s, %s%s\n", scalers[uint32_t(next.scaler)],
            next.generated, next.antiLag ? "on" : "off", next.occlusion == gravel::Occlusion::Cortao ? "CORTAO" :
            next.occlusion == gravel::Occlusion::Traced ? "ray traced ambient occlusion" : "UE's ambient occlusion",
            next.tracedShadows ? ", ray traced contact shadows" : "");
  }
  options = next;
  switchRays(forced.rays > 0 || next.occlusion == gravel::Occlusion::Traced || next.tracedShadows);
  e.expect(options.generated);
  e.antiLag(options.antiLag);
}

static VkResult WIN enhanced_vkQueuePresentKHR(VkQueue queue, const VkPresentInfoKHR* info) {
  auto* e = enhance.load(std::memory_order_relaxed);
  if (!e) return win_vkQueuePresentKHR(queue, info);
  e->beforePresent();
  const auto result = win_vkQueuePresentKHR(queue, info);
  e->framePresented(queue);
  // UE's TAA was left out for an upscale pass that never came.
  if (frame.bypassed && !frame.upscaled) scalerFailed(FrameState::Late);
  frame.mipBias = frame.upscaled ? std::log2(float(frame.prepared.depth.size.width) / float(frame.output.width)) : 0;
  freeOldSamplers(enhanceDevice, false);
  applyOptions(*e);
  frame.phase = FrameState::Idle;
  frame.havePrepared = frame.bypassed = frame.upscaled = false;
  // Long after the loading screens. Shaders arrive when they are first drawn.
  if (++frame.presents == 3600 && !frame.sawTaa)
    fputs("[Gravel] No temporal AA shader in 3600 frames: it is off in the game's options or the shader cook has changed. "
          "Upscaling and frame generation wait for it\n", stderr);
  return result;
}

static VkResult WIN enhanced_vkGetFenceStatus(VkDevice device, VkFence fence) {
  auto* e = enhance.load(std::memory_order_relaxed);
  return e ? e->fenceStatus(device, fence) : win_vkGetFenceStatus(device, fence);
}
static VkResult WIN enhanced_vkWaitForFences(VkDevice device, uint32_t count, const VkFence* fences, VkBool32 all, uint64_t timeout) {
  auto* e = enhance.load(std::memory_order_relaxed);
  return e ? e->waitFences(device, count, fences, all, timeout) : win_vkWaitForFences(device, count, fences, all, timeout);
}
static VkResult WIN enhanced_vkResetFences(VkDevice device, uint32_t count, const VkFence* fences) {
  if (auto* e = enhance.load(std::memory_order_relaxed)) e->forgetFences(count, fences);
  return win_vkResetFences(device, count, fences);
}
static void WIN enhanced_vkDestroyFence(VkDevice device, VkFence fence, const VkAllocationCallbacks* allocator) {
  if (auto* e = enhance.load(std::memory_order_relaxed)) e->forgetFences(1, &fence);
  win_vkDestroyFence(device, fence, allocator);
}
static VkResult WIN enhanced_vkQueueWaitIdle(VkQueue queue) {
  auto* e = enhance.load(std::memory_order_relaxed);
  return e ? e->waitIdle(enhanceDevice) : win_vkQueueWaitIdle(queue);
}
static VkResult WIN enhanced_vkDeviceWaitIdle(VkDevice device) {
  auto* e = enhance.load(std::memory_order_relaxed);
  return e ? e->waitIdle(device) : win_vkDeviceWaitIdle(device);
}

static VkResult WIN enhanced_vkCreateInstance(const VkInstanceCreateInfo* info, const VkAllocationCallbacks* allocator,
    VkInstance* instance) {
  enhanceLibrary = loadEnhanceLibrary();
  if (enhanceLibrary) registerMenu();
  uint32_t version = 0;
  if (enhanceLibrary && (vkEnumerateInstanceVersion(&version) != VK_SUCCESS || version < VK_API_VERSION_1_3)) {
    fputs("[Gravel] Enhancements off: no Vulkan 1.3 loader\n", stderr);
    enhanceLibrary = nullptr;
  }
  if (enhanceLibrary) {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    if (info->pApplicationInfo) app = *info->pApplicationInfo;
    app.apiVersion = VK_API_VERSION_1_3;
    auto raised = *info;
    raised.pApplicationInfo = &app;
    const auto result = win_vkCreateInstance(&raised, allocator, instance);
    if (result == VK_SUCCESS) {
      enhanceInstance = *instance;
      return result;
    }
    fputs("[Gravel] Enhancements off: no Vulkan 1.3 instance\n", stderr);
    enhanceLibrary = nullptr;
  }
  return win_vkCreateInstance(info, allocator, instance);
}

static VkResult WIN enhanced_vkCreateDevice(VkPhysicalDevice gpu, const VkDeviceCreateInfo* info,
    const VkAllocationCallbacks* allocator, VkDevice* device) {
  if (enhanceLibrary && !enhance.load()) {
    // Ray tracing from the start, so that the menu can switch it on. A device that does not want to gets a second chance.
    const gravel::DeviceRequest full(gpu, *info, forced.rays != 0), plain(gpu, *info, false);
    const auto make = [&](const gravel::DeviceRequest& request) {
      return request.usable && win_vkCreateDevice(gpu, &request.info, allocator, device) == VK_SUCCESS;
    };
    if (make(full) || make(plain)) {
      const auto family = info->pQueueCreateInfos->queueFamilyIndex;
      abilities = enhanceLibrary->open(enhanceInstance, gpu, *device, family);
      addressedBuffers = abilities.rays;
      if (!abilities.rays) fputs("[Gravel] No ray tracing on this device\n", stderr);
      enhanceDevice = *device;
      vkGetDeviceQueue(*device, family, 0, &enhanceQueue);
      // From the start, so that generation can be switched on without a new swapchain for UE.
      presenting = true;
      wsi = {createChain, chainImages, destroyChain, acquireImage, presentImage, enhanceLibrary->submit,
             enhanceLibrary->waitFences};
      enhance.store(enhanceLibrary, std::memory_order_release);
      applyOptions(*enhanceLibrary);
      return VK_SUCCESS;
    }
    fputs("[Gravel] Enhancements off: the device does not take their features\n", stderr);
  }
  return win_vkCreateDevice(gpu, info, allocator, device);
}

static void WIN enhanced_vkDestroyDevice(VkDevice device, const VkAllocationCallbacks* allocator) {
  if (device && device == enhanceDevice) {
    if (auto* e = enhance.exchange(nullptr)) e->close();
    addressedBuffers = raysOn = false;
    rayState = {};
    for (auto& [sampler, s] : sceneSamplers) vkDestroySampler(device, std::exchange(s.copy, VK_NULL_HANDLE), nullptr);
    freeOldSamplers(device, true);
    wsi = {};
    enhanceDevice = VK_NULL_HANDLE;
    frame = {};
    options = {};
  }
  win_vkDestroyDevice(device, allocator);
}

// The table for UE's imports. The original one with GRAVEL_ENHANCE=0.
[[maybe_unused]] static const Export* enhancedExports() {
  const char* on = getenv("GRAVEL_ENHANCE");
  if (on && !strcmp(on, "0")) return exports;
  readForcedOptions();
  static std::vector<Export> table(std::begin(exports), std::end(exports));
#define ENHANCE(name) {#name, reinterpret_cast<Proc>(enhanced_##name)}
  const struct { const char* name; Proc target; } entries[] = {
      ENHANCE(vkCreateInstance), ENHANCE(vkCreateDevice), ENHANCE(vkDestroyDevice),
      ENHANCE(vkCreateShaderModule), ENHANCE(vkDestroyShaderModule),
      ENHANCE(vkCreateGraphicsPipelines), ENHANCE(vkDestroyPipeline),
      ENHANCE(vkCreateImage), ENHANCE(vkDestroyImage), ENHANCE(vkCreateFramebuffer), ENHANCE(vkDestroyFramebuffer),
      ENHANCE(vkCreateSampler), ENHANCE(vkDestroySampler), ENHANCE(vkUpdateDescriptorSets), ENHANCE(vkCmdBindPipeline), ENHANCE(vkCmdSetViewport),
      ENHANCE(vkCmdDraw), ENHANCE(vkCmdDrawIndexed), ENHANCE(vkCmdBeginRenderPass), ENHANCE(vkCmdEndRenderPass),
      ENHANCE(vkCmdPipelineBarrier), ENHANCE(vkCmdCopyImage), ENHANCE(vkCreateSwapchainKHR),
      ENHANCE(vkQueuePresentKHR), ENHANCE(vkQueueWaitIdle),
      ENHANCE(vkGetFenceStatus), ENHANCE(vkWaitForFences), ENHANCE(vkResetFences), ENHANCE(vkDestroyFence), ENHANCE(vkDeviceWaitIdle),
  };
  // Only for the ray scene.
  const struct { const char* name; Proc target; } rayEntries[] = {
      ENHANCE(vkCreateBuffer), ENHANCE(vkDestroyBuffer), ENHANCE(vkCreatePipelineLayout), ENHANCE(vkDestroyPipelineLayout),
      ENHANCE(vkCmdBindVertexBuffers), ENHANCE(vkCmdBindIndexBuffer), ENHANCE(vkCmdBindDescriptorSets), ENHANCE(vkCmdCopyBuffer),
  };
#undef ENHANCE
  if (forced.rays)
    for (const auto& entry : rayEntries)
      for (auto& symbol : table)
        if (symbol.name && !strcmp(symbol.name, entry.name)) symbol.target = entry.target;
  for (const auto& entry : entries)
    for (auto& symbol : table)
      if (symbol.name && !strcmp(symbol.name, entry.name)) symbol.target = entry.target;
  return activeExports = table.data();
}
