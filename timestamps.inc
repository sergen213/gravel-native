static void WIN win_vkCmdWriteTimestamp(VkCommandBuffer commandBuffer,
    VkPipelineStageFlagBits pipelineStage, VkQueryPool queryPool, uint32_t query) {
  // Gravel records its frame timer at TOP and BOTTOM outside render passes.
  // UE resets only pairs it read back. Reset just the slot being overwritten.
  if (commandBuffer != renderPass && (pipelineStage == VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT ||
      pipelineStage == VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT))
    vkCmdResetQueryPool(commandBuffer, queryPool, query, 1);
  vkCmdWriteTimestamp(commandBuffer, pipelineStage, queryPool, query);
}
