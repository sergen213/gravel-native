#pragma once
// gravel::rays for the bridge, which does not link the library. Part of gravel::Library. Needs enhance.hpp before it.

namespace gravel::rays {
struct Functions {
  decltype(&rays::shader) shader;
  bool (*forgetShader)(VkShaderModule);
  decltype(&rays::layout) layout;
  void (*forgetLayout)(VkPipelineLayout);
  decltype(&rays::pipeline) pipeline;
  void (*forgetPipeline)(VkPipeline);
  decltype(&rays::buffer) buffer;
  void (*forgetBuffer)(VkBuffer);
  decltype(&rays::written) written;
  decltype(&rays::draw) draw;
  decltype(&rays::rest) rest;
  decltype(&rays::build) build;
  decltype(&rays::inspect) inspect;
  decltype(&rays::occlusion) occlusion;
  decltype(&rays::shadows) shadows;
};
extern const Functions functions;
}  // namespace gravel::rays
