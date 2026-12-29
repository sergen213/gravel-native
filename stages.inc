static VkPipelineStageFlags barrierStages(VkPipelineStageFlags stages, VkAccessFlags access,
    bool source) {
  constexpr VkPipelineStageFlags top = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
  constexpr VkPipelineStageFlags bottom = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
  if (!access || !stages || (stages & VK_PIPELINE_STAGE_ALL_COMMANDS_BIT)) return stages;

  VkPipelineStageFlags required = 0;
  if (access & (VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT))
    required |= VK_PIPELINE_STAGE_TRANSFER_BIT;
  if (!(stages & VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT)) {
    if (access & (VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT))
      required |= VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    if (access & VK_ACCESS_INPUT_ATTACHMENT_READ_BIT)
      required |= VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    constexpr auto tests = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    if (!(stages & tests) &&
        (access & (VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT)))
      required |= tests;
  }
  if (!(stages & ~(top | bottom))) {
    if (access & (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT))
      required |= VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
  }
  if (!(required & ~stages)) return stages;

  // Source BOTTOM and destination TOP still order execution, but neither covers memory accesses.
  return required | (stages & ~(source ? top : bottom));
}
