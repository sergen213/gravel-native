#include "vulkan.cpp"
#include <cassert>

// UE's pipeline states: the same triangles and stencil results as before, with the front side of D3D11.
static constexpr bool keepsFaces(VkCullModeFlags cull, VkCullModeFlags expected) {
  VkPipelineRasterizationStateCreateInfo raster{};
  raster.frontFace = VK_FRONT_FACE_CLOCKWISE;
  raster.cullMode = cull;
  raster = d3dFaces(raster);
  return raster.frontFace == VK_FRONT_FACE_COUNTER_CLOCKWISE && raster.cullMode == expected;
}
static_assert(keepsFaces(VK_CULL_MODE_FRONT_BIT, VK_CULL_MODE_BACK_BIT));
static_assert(keepsFaces(VK_CULL_MODE_BACK_BIT, VK_CULL_MODE_FRONT_BIT));
static_assert(keepsFaces(VK_CULL_MODE_NONE, VK_CULL_MODE_NONE));
static_assert(keepsFaces(VK_CULL_MODE_FRONT_AND_BACK, VK_CULL_MODE_FRONT_AND_BACK));
static_assert([] {
  VkPipelineDepthStencilStateCreateInfo volume{};  // Shadow volumes count their two sides differently.
  volume.front.depthFailOp = VK_STENCIL_OP_DECREMENT_AND_WRAP;
  volume.back.depthFailOp = VK_STENCIL_OP_INCREMENT_AND_WRAP;
  volume = d3dFaces(volume);
  return volume.front.depthFailOp == VK_STENCIL_OP_INCREMENT_AND_WRAP && volume.back.depthFailOp == VK_STENCIL_OP_DECREMENT_AND_WRAP;
}());

static void checkParticlePass() {
  VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  info.imageType = VK_IMAGE_TYPE_2D;
  info.format = VK_FORMAT_B8G8R8A8_UNORM;
  info.extent = {1024, 1024, 1};
  info.mipLevels = info.arrayLayers = 1;
  info.samples = VK_SAMPLE_COUNT_1_BIT;
  info.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
               VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
  assert(particleAttribute(info));
  info.usage &= ~VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
  assert(!particleAttribute(info));

  ParticlePass pass;
  pass.sampled = reinterpret_cast<VkImage>(&info);
  VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  b.image = reinterpret_cast<VkImage>(&pass);
  b.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
  b.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  particleUploads.emplace(b.image, b.newLayout);
  particleUploads.emplace(pass.sampled, b.newLayout);
  std::vector<VkImageMemoryBarrier> targets;
  b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 1, 1, 0, 1};
  assert(!pass.defer(b, targets));
  b.subresourceRange.baseMipLevel = 0;
  b.dstQueueFamilyIndex = 0;
  assert(!pass.defer(b, targets));
  b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  assert(pass.defer(b, targets));
  b.image = pass.sampled;
  assert(pass.defer(b, targets));
  pass.finish(targets);
  assert(targets.size() == 2 && particleUploads.empty());
  assert(targets[0].oldLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
  assert(targets[1].oldLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
  for (const auto& target : targets) {
    assert(target.newLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    assert(target.dstAccessMask == (VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT));
  }
}

static void checkBlurPass() {
  BlurPass blur;
  VkRenderPassBeginInfo pass{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
  VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  auto cmd = reinterpret_cast<VkCommandBuffer>(&blur);
  auto pong = reinterpret_cast<VkImage>(&b);
  auto ping = reinterpret_cast<VkImage>(&pass);
  auto bind = [&](VkImage image, uint32_t binding) {
    auto view = reinterpret_cast<VkImageView>(image);
    storageViews.emplace(view, StorageView{image});
    VkDescriptorImageInfo sampled{nullptr, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet writes[4]{};
    VkDescriptorSet sets[4]{};
    auto& w = writes[1 + binding];
    w.dstSet = sets[3] = reinterpret_cast<VkDescriptorSet>(&sampled);
    w.dstBinding = binding;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w.pImageInfo = &sampled;
    blur.observe(3 + binding, writes);
    blur.bind(cmd, 0, 4, sets);
    storageViews.erase(view);
  };

  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  b.image = pong;
  b.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
  b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
  b.dstAccessMask = VK_ACCESS_INPUT_ATTACHMENT_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
  blur.barrier(cmd, 1, &b);
  const auto start = blur;
  b.image = ping;
  std::swap(b.oldLayout, b.newLayout);
  std::swap(b.srcAccessMask, b.dstAccessMask);
  blur.barrier(cmd, 1, &b);
  bind(pong, 1);
  pass.renderPass = reinterpret_cast<VkRenderPass>(&pass);
  const auto producer = reinterpret_cast<VkFramebuffer>(&b);
  pass.framebuffer = producer;
  singleAttachments[producer] = ping;
  pass.renderArea.extent = {480, 270};
  assert(!blur.consume(cmd, pass));

  const auto downsampled = blur;
  const auto composite = reinterpret_cast<VkFramebuffer>(&pass);
  auto writePing = b;
  b.image = reinterpret_cast<VkImage>(&blur);
  for (auto old : {VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL}) {
    blur = start;
    writePing.oldLayout = old;
    writePing.srcAccessMask = old == VK_IMAGE_LAYOUT_UNDEFINED ? 0 : VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    blur.barrier(cmd, 1, &writePing);
    bind(pong, 1);
    pass.framebuffer = producer;
    assert(!blur.consume(cmd, pass));

    pass.framebuffer = composite;
    singleAttachments[composite] = b.image;
    blur.barrier(cmd, 1, &b);
    bind(ping, 0);
    assert(BlurPass(blur).consume(cmd, pass) == ping);
    singleAttachments[composite] = ping;
    assert(!blur.consume(cmd, pass));
  }
  singleAttachments[composite] = b.image;

  blur = downsampled;
  blur.barrier(cmd, 1, &b);
  bind(ping, 0);
  pass.renderArea.extent = {960, 539};
  assert(!BlurPass(blur).consume(cmd, pass));
  pass.renderArea.extent.height = 540;
  assert(!BlurPass(blur).consume(reinterpret_cast<VkCommandBuffer>(&b), pass));
  assert(blur.consume(cmd, pass) == ping);
  singleAttachments.erase(producer);
  singleAttachments.erase(pass.framebuffer);
}

static void checkRaceTargets() {
  VkImageCreateInfo cube{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  cube.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
  cube.imageType = VK_IMAGE_TYPE_2D;
  cube.format = VK_FORMAT_R16G16B16A16_SFLOAT;
  cube.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  cube.arrayLayers = 12;
  assert(reflectionArray(cube));
  cube.arrayLayers = 6;
  assert(!reflectionArray(cube));
  VkImageMemoryBarrier face{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  face.image = reinterpret_cast<VkImage>(&cube);
  face.srcQueueFamilyIndex = face.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  face.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  face.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
  face.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  trackCube(face.image, 8);
  auto tail = cubeTail(face);
  assert(tail.baseArrayLayer == 6 && tail.layerCount == 6 && !tail.baseMipLevel && tail.levelCount == 8);
  assert(!cubeTail(face).layerCount);
  trackCube(face.image, 8);
  face.subresourceRange.baseArrayLayer = 6;
  assert(!cubeTail(face).layerCount);
  face.subresourceRange.baseArrayLayer = 0;
  assert(!cubeTail(face).layerCount);
  cube.extent = {128, 128, 1};
  cube.mipLevels = 8;
  assert(dynamicCapture(cube));
  trackCapture(face.image);
  auto copy = face;
  copy.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
  copy.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
  auto upload = copy;
  VkPipelineStageFlags src{}, dst{};
  assert(captureBarrier(upload, src, dst) && upload.oldLayout == VK_IMAGE_LAYOUT_UNDEFINED);
  auto restore = copy;
  std::swap(restore.oldLayout, restore.newLayout);
  std::swap(restore.srcAccessMask, restore.dstAccessMask);
  assert(captureBarrier(restore, src, dst) && restore.newLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
  assert((dst & VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) && (dst & VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT));
  upload = copy;
  assert(captureBarrier(upload, src, dst) && upload.oldLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
  upload = copy;
  upload.subresourceRange.baseArrayLayer = 5;
  assert(captureBarrier(upload, src, dst) && upload.oldLayout == VK_IMAGE_LAYOUT_UNDEFINED);
  forgetCube(face.image);
  assert(!captureBarrier(copy, src, dst));
  cube.usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
  assert(!dynamicCapture(cube));
  assert(scratchCubeInfo(cube));
  trackScratchCube(face.image, cube.mipLevels);
  face.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
  face.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
  face.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 8, 0, 6};
  assert(!scratchMipTransition(face) && nextScratchTarget(face));
  fixScratchBarrier(face);
  face.oldLayout = face.newLayout;
  face.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
  face.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  face.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  for (uint32_t i = 1; i < cube.mipLevels; ++i) {
    face.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, i, 1, 0, 1};
    assert(!nextScratchTarget(face) && scratchMipTransition(face));
  }
  assert(!scratchMipTransition(face));
  auto sampleCube = face;
  sampleCube.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 8, 0, 1};
  sampleCube.dstAccessMask |= VK_ACCESS_INPUT_ATTACHMENT_READ_BIT;
  for (unsigned i = 0; i < 6; ++i) {
    auto transition = sampleCube;
    fixScratchBarrier(transition);
    assert(transition.subresourceRange.layerCount == 6);
    std::swap(transition.oldLayout, transition.newLayout);
    std::swap(transition.srcAccessMask, transition.dstAccessMask);
    fixScratchBarrier(transition);
    assert(transition.dstAccessMask & VK_ACCESS_COLOR_ATTACHMENT_READ_BIT);
  }
  face.subresourceRange.baseMipLevel = 1;
  assert(scratchMipTransition(face));
  fixScratchBarrier(sampleCube);
  auto blit = face;
  blit.subresourceRange.baseMipLevel = 0;
  blit.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
  blit.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
  fixScratchBarrier(blit);
  assert(blit.oldLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
  blit.subresourceRange.baseMipLevel = 1;
  blit.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  blit.srcAccessMask = 0;
  blit.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
  blit.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  fixScratchBarrier(blit);
  assert(blit.oldLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
  forgetScratchCube(face.image);
  assert(!scratchCube(face.image, 8));
  auto trail = cube;
  trail.flags = 0;
  trail.extent = {960, 960, 1};
  trail.samples = VK_SAMPLE_COUNT_1_BIT;
  trail.mipLevels = trail.arrayLayers = 1;
  assert(raceTarget(trail) && !raceTarget(cube));
  trail.usage &= ~VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
  assert(!raceTarget(trail));
  VkWriteDescriptorSet writes[11]{};
  VkDescriptorImageInfo samples[3]{};
  for (unsigned i = 0; i < 11; ++i) {
    auto& w = writes[i];
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = reinterpret_cast<VkDescriptorSet>(i < 2 ? &writes[0] : &writes[2]);
    w.dstBinding = i < 2 ? i : i - 2;
    w.descriptorCount = 1;
    w.descriptorType = i < 5 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_SAMPLER;
    if (i >= 5 && i < 8) {
      auto& sample = samples[i - 5];
      sample.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
      sample.imageView = reinterpret_cast<VkImageView>(&sample);
      w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
      w.pImageInfo = &sample;
    }
  }
  assert(raceDescriptors(11, writes));
  writes[6].dstSet = writes[0].dstSet;
  assert(!raceDescriptors(11, writes));

  // UE can reuse either framebuffer; match its current attachment, not creation order.
  auto cmd = reinterpret_cast<VkCommandBuffer>(&trail);
  auto image = reinterpret_cast<VkImage>(&trail);
  VkRenderPassBeginInfo pass{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
  pass.renderArea.extent = {960, 960};
  pass.framebuffer = reinterpret_cast<VkFramebuffer>(&pass);
  singleAttachments.emplace(pass.framebuffer, image);
  RaceSample water{RaceSample::Initial, cmd, image};
  pass.clearValueCount = 1;
  water.pass(cmd, pass, false);
  water.end(cmd);
  VkImageMemoryBarrier layout{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  layout.image = image;
  layout.subresourceRange = trailRange;
  layout.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
  layout.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  water.barrier(cmd, 1, &layout);
  std::swap(layout.oldLayout, layout.newLayout);
  water.barrier(cmd, 1, &layout);
  pass.clearValueCount = 0;
  auto unrelated = water;
  water.pass(cmd, pass, true);
  assert(water.phase == RaceSample::DrawFB && water.side == 960);
  singleAttachments.erase(pass.framebuffer);
  unrelated.pass(cmd, pass, true);
  assert(unrelated.phase == RaceSample::Idle);
}

static void checkFallback() {
  VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  b.image = reinterpret_cast<VkImage>(&b);
  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
  b.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
  b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  b.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
  auto cmd = reinterpret_cast<VkCommandBuffer>(&b);
  VkPipelineStageFlags dst = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
  fallbackImage = b.image;
  finishFallbackClear(cmd, b, dst);
  assert(b.newLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
  fallbackClear = cmd;
  finishFallbackClear(cmd, b, dst);
  assert(b.newLayout == VK_IMAGE_LAYOUT_GENERAL && b.dstAccessMask == VK_ACCESS_SHADER_READ_BIT);
  assert((dst & VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT) && !fallbackImage && !fallbackClear);
}

static void checkReadback() {
  constexpr ReadbackSpan mapped{67108864, 0, 67108864};
  auto check = [](VkDeviceSize offset, VkDeviceSize size, ReadbackSpan span,
                  VkDeviceSize expectedOffset, VkDeviceSize expectedSize) {
    auto aligned = readbackRange(offset, size, span, 64);
    assert(aligned.offset == expectedOffset && aligned.size == expectedSize);
  };
  check(5852928, 8, mapped, 5852928, 64);
  check(5852992, 72, mapped, 5852992, 128);
  check(16, 72, mapped, 0, 128);
  check(80, 64, mapped, 64, 128);
  check(64, 8, {100, 0, 100}, 64, 36);
  check(64, 8, {128, 0, 80}, 64, 8);
  check(16, 72, {128, 16, 128}, 16, 72);
  check(0, 64, mapped, 0, 64);
  check(64, VK_WHOLE_SIZE, mapped, 64, VK_WHOLE_SIZE);
  check(80, VK_WHOLE_SIZE, mapped, 64, VK_WHOLE_SIZE);
}

static void checkEmptyPass() {
  VkAttachmentDescription a{};
  a.samples = VK_SAMPLE_COUNT_1_BIT;
  a.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
  a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
  a.format = VK_FORMAT_D16_UNORM;
  a.initialLayout = a.finalLayout = depthAttachment;
  VkAttachmentReference ref{0, depthAttachment};
  VkSubpassDescription sub{};
  sub.pDepthStencilAttachment = &ref;
  VkRenderPassCreateInfo pass{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
  pass.attachmentCount = pass.subpassCount = 1;
  pass.pAttachments = &a;
  pass.pSubpasses = &sub;
  assert(emptyLoadStore(pass));
  a.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
  assert(!emptyLoadStore(pass));
  a.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
  a.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
  a.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
  assert(!emptyLoadStore(pass));
  a.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
  assert(emptyLoadStore(pass));
  a.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
  assert(!emptyLoadStore(pass));
  sub.pDepthStencilAttachment = nullptr;
  sub.colorAttachmentCount = 1;
  sub.pColorAttachments = &ref;
  a.format = VK_FORMAT_B8G8R8A8_UNORM;
  a.initialLayout = a.finalLayout = ref.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
  assert(emptyLoadStore(pass));
  a.finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  assert(!emptyLoadStore(pass));
  a.finalLayout = a.initialLayout;
  sub.pResolveAttachments = &ref;
  assert(!emptyLoadStore(pass));
}

static void checkRecording() {
  static_assert(presentStatus(VK_SUBOPTIMAL_KHR) == VK_SUCCESS);
  static_assert(presentStatus(VK_ERROR_OUT_OF_DATE_KHR) == VK_ERROR_OUT_OF_DATE_KHR);
  static_assert(presentStatus(VK_ERROR_DEVICE_LOST) == VK_ERROR_DEVICE_LOST);
  checkEmptyPass();
  checkParticlePass();
  checkBlurPass();
  checkRaceTargets();
  checkReadback();
  checkFallback();
  VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  view.viewType = VK_IMAGE_VIEW_TYPE_2D;
  view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  view.format = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
  assert(!needsStorageAlias(view));
  view.components = {VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_G, VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_ZERO};
  assert(needsStorageAlias(view));
  auto original = reinterpret_cast<VkImageView>(&view);
  auto alias = reinterpret_cast<VkImageView>(&view.components);
  storageViews.emplace(original, StorageView{nullptr, alias, view.subresourceRange});
  VkDescriptorImageInfo imageInfo{nullptr, original, VK_IMAGE_LAYOUT_GENERAL};
  VkWriteDescriptorSet writes[2]{};
  for (auto& w : writes) {
    w.descriptorCount = 1;
    w.pImageInfo = &imageInfo;
  }
  writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
  StorageWrites scratch;
  auto fixed = scratch.rewrite(nullptr, 2, writes);
  assert(fixed[0].pImageInfo->imageView == original && fixed[1].pImageInfo->imageView == alias);
  assert(writes[1].pImageInfo->imageView == original);
  storageViews.at(original).aliasRange.aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT;
  writes[0].dstBinding = 1;
  fixed = scratch.rewrite(nullptr, 1, writes);
  assert(fixed[0].pImageInfo->imageView == alias && fixed[0].pImageInfo->imageLayout == depthRead);
  assert(imageInfo.imageView == original && imageInfo.imageLayout == VK_IMAGE_LAYOUT_GENERAL);
  imageInfo.imageLayout = depthRead;
  assert(scratch.rewrite(nullptr, 1, writes) == writes);
  storageViews.erase(original);

  ComputeTarget target{VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
  VkImageMemoryBarrier storage{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  storage.oldLayout = storage.newLayout = VK_IMAGE_LAYOUT_GENERAL;
  storage.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  VkPipelineStageFlags src = VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT, dst = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
  target.transition(storage, src, dst);
  assert(storage.oldLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL && target.layout == VK_IMAGE_LAYOUT_GENERAL);
  storage.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  dst = VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT;
  target.transition(storage, src, dst);
  assert(storage.oldLayout == VK_IMAGE_LAYOUT_GENERAL && storage.newLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
  const auto viewport = clipViewport({12, 22, 960, 540, 1, 0});
  assert(viewport.y == 562 && viewport.height == -540 && viewport.y + viewport.height == 22);
  assert(viewport.x == 12 && viewport.width == 960 && viewport.minDepth == 1 && viewport.maxDepth == 0);
  assert(clipViewport(viewport).height == -540);
  VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  info.extent = {64, 32, 1};
  info.format = VK_FORMAT_BC3_SRGB_BLOCK;
  info.mipLevels = 7;
  info.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  assert(needsBcMipFix(info));
  auto stream = info;
  stream.imageType = VK_IMAGE_TYPE_2D;
  stream.arrayLayers = 1;
  stream.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
  stream.usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
  stream.extent = {2, 2, 1};
  stream.mipLevels = 2;
  const auto small = bcImage(stream);
  stream.extent = {8, 8, 1};
  stream.mipLevels = 4;
  const auto large = bcImage(stream);
  assert(small.streamed && large.streamed);
  VkImageCopy shared[2]{};
  for (uint32_t i = 0; i < 2; ++i) {
    shared[i].srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, i, 0, 1};
    shared[i].dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, i + 2, 0, 1};
    shared[i].extent = {2 - i, 2 - i, 1};
  }
  assert(sharedMipTail(small, large, 2, shared));
  stream.format = VK_FORMAT_BC1_RGB_SRGB_BLOCK;
  assert(bcImage(stream).streamed);
  stream.format = VK_FORMAT_BC1_RGBA_SRGB_BLOCK;
  assert(bcImage(stream).streamed);
  assert(!sharedMipTail(small, bcImage(stream), 2, shared));
  stream.format = VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
  assert(!bcImage(stream).streamed);
  stream.format = VK_FORMAT_BC3_SRGB_BLOCK;
  stream.flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
  assert(!bcImage(stream).streamed);
  stream.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
  stream.arrayLayers = 2;
  assert(!bcImage(stream).streamed);
  stream.arrayLayers = 1;
  stream.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
  assert(!bcImage(stream).streamed);
  assert(!sharedMipTail(small, large, 1, shared));
  shared[1].dstSubresource.mipLevel = 2;
  assert(!sharedMipTail(small, large, 2, shared));
  BcImage bc{info.extent, info.mipLevels, false};
  VkBufferImageCopy region{};
  region.imageExtent = {4, 4, 1};
  region.imageSubresource.mipLevel = 5;
  auto extent = bcCopyExtent(bc, region);
  assert(extent.width == 2 && extent.height == 1);
  region.imageSubresource.mipLevel = 6;
  assert(bcCopyExtent(bc, region).width == 1);
  region.imageSubresource.mipLevel = 3;
  assert(bcCopyExtent(bc, region).width == 4);
  info.format = VK_FORMAT_B8G8R8A8_UNORM;
  assert(!needsBcMipFix(info));
  assert(barrierStages(0x80, 0x100, true) == 0x480);
  assert(barrierStages(0x400, 0x1000, true) == 0x1400);
  assert(barrierStages(0x2000, 0x8000, false) == 0x2000);
  assert(barrierStages(1, 4096, false) & VK_PIPELINE_STAGE_TRANSFER_BIT);
  const auto depth = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
  assert(barrierStages(0x80, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, true) == (0x80 | depth));
  assert(barrierStages(0x180c, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT, false) == (0x180c | depth));
  assert(barrierStages(0x100, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT, false) == 0x100);

  PresentCopy pending;
  VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  b.image = reinterpret_cast<VkImage>(&info);
  auto cmd = reinterpret_cast<VkCommandBuffer>(&pending);
  b.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
  b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  pending.transition(cmd, b);
  pending.acquired = true;
  b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
  pending.transition(cmd, b);
  assert(b.oldLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
  pending.extent = {960, 540};
  pending.destination = reinterpret_cast<VkImage>(&b);
  VkImageCopy copy{};
  copy.extent = {960, 562, 1};
  assert(pending.needsBlit(cmd, b.image, pending.destination, copy));
  assert(!pending.needsBlit(cmd, b.image, b.image, copy));
  copy.extent.height = 540;
  assert(!pending.needsBlit(cmd, b.image, pending.destination, copy));
  b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
  b.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
  pending.transition(cmd, b);
  assert(b.newLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL && !pending.source);
}

static void checkIntroPacing() {
  IntroPacing intro;
  auto now = IntroPacing::Clock::now();
  auto* movie = std::fopen("gravel/Content/Movies/TV_SHOW_INTRO.mp4", "rb");
  if (!movie) return; // The standalone bridge check can run without game assets.
  assert(identifyIntro());
  assert(intro.deadline(now, true) == now);
  assert(intro.deadline(now + IntroPacing::period / 2, false) == now + IntroPacing::period);
  assert(intro.deadline(now + 3 * IntroPacing::period, false) == IntroPacing::Clock::time_point{});
  now += std::chrono::seconds(2);
  assert(intro.deadline(now, true) == now);
  std::fclose(movie);
  assert(intro.deadline(now, false) == IntroPacing::Clock::time_point{});
  auto* other = std::fopen("/dev/null", "rb");
  assert(other && !intro.playing(now + std::chrono::seconds(2)));
  std::fclose(other);
}

#include "check_uniforms.inc"

// Exercise both directions of the ABI boundary against the installed Vulkan driver.
int main() {
  checkRecording();
  checkIntroPacing();
  Display* display = XOpenDisplay(nullptr);
  assert(display);
  Window window = XCreateSimpleWindow(display, DefaultRootWindow(display), 0, 0, 320, 180, 0, 0, 0);
  XMapWindow(display, window);
  XSync(display, False);

  uint32_t count = 0;
  assert(win_vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr) == VK_SUCCESS);
  std::vector<VkExtensionProperties> available(count);
  assert(win_vkEnumerateInstanceExtensionProperties(nullptr, &count, available.data()) == VK_SUCCESS);
  assert(std::any_of(available.begin(), available.end(), [](const auto& ext) {
    return !strcmp(ext.extensionName, winSurface);
  }));
  const char* extensions[] = {VK_KHR_SURFACE_EXTENSION_NAME, winSurface};
  VkInstanceCreateInfo info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  info.enabledExtensionCount = 2;
  info.ppEnabledExtensionNames = extensions;
  VkInstance instance;
  auto create = reinterpret_cast<decltype(&win_vkCreateInstance)>(win_vkGetInstanceProcAddr(nullptr, "vkCreateInstance"));
  assert(create && create(&info, nullptr, &instance) == VK_SUCCESS);
  assert(win_vkGetInstanceProcAddr(instance, "vkCreateWin32SurfaceKHR"));
  assert(!win_vkGetInstanceProcAddr(instance, "vkUnknownGravelCommand"));
  VkSurfaceKHR surface;
  assert(createSurface(instance, display, window, &surface) == VK_SUCCESS);
  assert(win_vkEnumeratePhysicalDevices(instance, &count, nullptr) == VK_SUCCESS && count);
  std::vector<VkPhysicalDevice> devices(count);
  assert(win_vkEnumeratePhysicalDevices(instance, &count, devices.data()) == VK_SUCCESS);
  auto hardware = std::find_if(devices.begin(), devices.end(), [](VkPhysicalDevice gpu) {
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(gpu, &props);
    return props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
           props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
  });
  assert(hardware != devices.end() && "no physical Vulkan GPU");
  VkPhysicalDevice gpu = *hardware;
  win_vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, nullptr);
  std::vector<VkQueueFamilyProperties> queues(count);
  win_vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, queues.data());
  uint32_t family = 0;
  for (; family < count; ++family) {
    VkBool32 present;
    assert(win_vkGetPhysicalDeviceSurfaceSupportKHR(gpu, family, surface, &present) == VK_SUCCESS);
    constexpr auto required = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
    if (present && (queues[family].queueFlags & required) == required) break;
  }
  assert(family < count);
  float priority = 1;
  VkDeviceQueueCreateInfo queue{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  queue.queueFamilyIndex = family;
  queue.queueCount = 1;
  queue.pQueuePriorities = &priority;
  VkDeviceCreateInfo config{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  config.queueCreateInfoCount = 1;
  config.pQueueCreateInfos = &queue;
  const char* swapchain = VK_KHR_SWAPCHAIN_EXTENSION_NAME;
  config.enabledExtensionCount = 1;
  config.ppEnabledExtensionNames = &swapchain;
  assert(submitStatus(VK_ERROR_OUT_OF_HOST_MEMORY) == VK_ERROR_OUT_OF_HOST_MEMORY);
  assert(submitFailure.load() == VK_SUCCESS);
  assert(submitStatus(VK_ERROR_DEVICE_LOST) == VK_ERROR_DEVICE_LOST);
  assert(submitStatus(VK_SUCCESS) == VK_SUCCESS);
  uint32_t index = UINT32_MAX;
  for (int attempt = 0; attempt < 2; ++attempt) {
    assert(win_vkAcquireNextImageKHR(nullptr, nullptr, UINT64_MAX, nullptr, nullptr, &index) == VK_ERROR_DEVICE_LOST);
    assert(index == UINT32_MAX && !presentCopy.acquired);
  }
  VkDevice device;
  assert(win_vkCreateDevice(gpu, &config, nullptr, &device) == VK_SUCCESS);
  assert(submitFailure.load() == VK_SUCCESS);
  checkUniforms(gpu, device, family);
  auto idle = reinterpret_cast<decltype(&win_vkDeviceWaitIdle)>(win_vkGetDeviceProcAddr(device, "vkDeviceWaitIdle"));
  assert(idle && idle(device) == VK_SUCCESS);
  win_vkDestroyDevice(device, nullptr);
  win_vkDestroySurfaceKHR(instance, surface, nullptr);
  win_vkDestroyInstance(instance, nullptr);
  XDestroyWindow(display, window);
  XCloseDisplay(display);
  puts("Win64 Vulkan dispatch, X11 surface and presentation-capable device: PASS");
}
