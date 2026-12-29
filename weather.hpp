#pragma once
#include <cstddef>
#include <cstdint>
#include <vulkan/vulkan.h>

// One frame's camera and authored weather. weather_pass packs it into push constants.
struct WeatherPush {
  float right[4], up[4], forward[4]; // xyz ray basis; up.w/forward.w = camera x/y in km
  float sun[4];   // direction, solar disk limit
  float air[4];   // Rayleigh per km, haze asymmetry
  float cloud[4]; // coverage, base km, thickness km, width km
  float wind[4];  // cloud offset km, rain, persistence
  float light[4]; // solar irradiance, cloud extinction per metre
  float haze[4];  // Mie per km at ground level, effective depth km
  float shade[4]; // cloud response to direct, indirect and ambient light, asymmetry
  float moon[3], brightness; // direction, brightness power
  float veil[2];  // high 2D clouds: coverage, response to indirect light
};

namespace weather {
struct Target {
  VkImage image;
  VkImageView view;
  uint32_t width, height;
};
struct Targets {
  Target color, depth, loss, inscatter, visibility, shadow;
};

bool sequence(const char* text, size_t bytes);
bool sample(float time, double seconds, WeatherPush& push);
// Original keyframe units: azimuth and elevation in radians.
struct Bodies {
  float sun[2], moon[2];
};
bool bodies(float time, Bodies& out);
struct Location {
  float latitude, longitude, timezone;
};
Location location();
struct Light {
  float air[3], cloud[3], ground[3]; // sunlight within the air, on the cloud tops and at sea level
  float glow[3];                     // isotropic light after further scattering
  float veil[3];                     // high 2D clouds as lit by the sun
};
Light light(const WeatherPush& push);
VkResult record(VkDevice device, VkCommandBuffer command, const Targets& targets, const WeatherPush& push);
VkResult precipitation(VkDevice device, VkCommandBuffer command, const Targets& targets,
                       const WeatherPush& push, float seconds);
// Render pass that keeps both scene attachments, or null before the first record().
VkRenderPass scenePass(VkDevice device);
void release(VkDevice device);
void forget(VkDevice device, VkImageView view);
} // namespace weather
