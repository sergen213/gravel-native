#include "weather.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr uint32_t width = 640, height = 360, strip = 16;
constexpr uint32_t pixels = width * height, sky = width * (height - strip);
constexpr VkImageAspectFlags ds = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
constexpr auto color = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
constexpr auto depth = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
constexpr auto sampled = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
constexpr auto dst = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, src = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
constexpr auto undefined = VK_IMAGE_LAYOUT_UNDEFINED;
constexpr struct { float time; double seconds; const char* name; } frames[] = {
    {0.5f, 0, "day"}, {0.5f, 40, "wind"}, {0, 0, "night"}};
 constexpr struct { float intensity, seconds; } rainFrames[] = {{1, 0}, {1, 0.125f}, {0, 0.125f}};
 constexpr auto upload = (std::size(frames) + std::size(rainFrames)) * pixels;
 constexpr uint32_t magenta = (15u << 6) | (15u << 27);

void check(VkResult result, const char* op) {
  if (result != VK_SUCCESS) throw std::runtime_error(std::string(op) + ": " + std::to_string(result));
}
#define CHECK(op) check((op), #op)

struct Probe {
  VkInstance instance{};
  VkDevice device{};
  VkQueue queue{};
  VkCommandPool pool{};
  VkCommandBuffer cmd{};
  VkPhysicalDeviceMemoryProperties memory{};
  VkBuffer buffer{};
  VkDeviceMemory staging{}, allocations[6]{};
  void* mapped{};
  weather::Targets targets{};
  weather::Target* images[6] = {&targets.color, &targets.depth, &targets.loss, &targets.inscatter,
                               &targets.visibility, &targets.shadow};

  ~Probe() {
    if (device) {
      vkDestroyCommandPool(device, pool, nullptr);
      for (auto* t : images) if (t->view) weather::forget(device, t->view);
      weather::release(device);
      for (unsigned i = 0; i < 6; ++i) {
        vkDestroyImageView(device, images[i]->view, nullptr);
        vkDestroyImage(device, images[i]->image, nullptr);
        vkFreeMemory(device, allocations[i], nullptr);
      }
      if (mapped) vkUnmapMemory(device, staging);
      vkDestroyBuffer(device, buffer, nullptr);
      vkFreeMemory(device, staging, nullptr);
      vkDestroyDevice(device, nullptr);
    }
    vkDestroyInstance(instance, nullptr);
  }

  void init() {
    VkInstanceCreateInfo info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; // Vulkan 1.0
    CHECK(vkCreateInstance(&info, nullptr, &instance));
    uint32_t count = 0;
    CHECK(vkEnumeratePhysicalDevices(instance, &count, nullptr));
    std::vector<VkPhysicalDevice> devices(count);
    CHECK(vkEnumeratePhysicalDevices(instance, &count, devices.data()));
    for (auto gpu : devices) {
      VkPhysicalDeviceProperties props;
      vkGetPhysicalDeviceProperties(gpu, &props);
      if (props.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU &&
          props.deviceType != VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) continue;
      vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, nullptr);
      std::vector<VkQueueFamilyProperties> families(count);
      vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, families.data());
      for (uint32_t i = 0; i < count; ++i) {
        if (!(families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) continue;
        std::printf("Hardware Vulkan: %s\n", props.deviceName);
        vkGetPhysicalDeviceMemoryProperties(gpu, &memory);
        float priority = 1;
        VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, i, 1, &priority};
        VkDeviceCreateInfo d{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, nullptr, 0, 1, &q};
        const char* extensions[] = {VK_KHR_MAINTENANCE_1_EXTENSION_NAME};
        d.enabledExtensionCount = std::size(extensions);
        d.ppEnabledExtensionNames = extensions;
        CHECK(vkCreateDevice(gpu, &d, nullptr, &device));
        vkGetDeviceQueue(device, i, 0, &queue);
        VkCommandPoolCreateInfo p{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, i};
        CHECK(vkCreateCommandPool(device, &p, nullptr, &pool));
        VkCommandBufferAllocateInfo a{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool,
                                      VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        CHECK(vkAllocateCommandBuffers(device, &a, &cmd));
        return;
      }
    }
    throw std::runtime_error("no physical Vulkan GPU with a graphics queue");
  }

  void allocate(VkMemoryRequirements r, VkDeviceMemory& out, VkMemoryPropertyFlags flags = 0) {
    for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
      if (!(r.memoryTypeBits & (1u << i)) || (memory.memoryTypes[i].propertyFlags & flags) != flags) continue;
      VkMemoryAllocateInfo a{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, r.size, i};
      CHECK(vkAllocateMemory(device, &a, nullptr, &out));
      return;
    }
    throw std::runtime_error("no suitable Vulkan memory type");
  }

  void createTargets() {
    VkMemoryRequirements req;
    VkDeviceSize size = (upload + width * strip) * sizeof(uint32_t);
    for (unsigned i = 0; i < 6; ++i) {
      auto& t = *images[i];
      t.width = i < 2 ? width : i == 4 ? 376 : 256;
      t.height = i < 2 ? height : 256;
      if (i >= 2) size += t.width * t.height * 8;
      VkImageCreateInfo image{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
      image.imageType = VK_IMAGE_TYPE_2D;
      image.format = i == 0 ? VK_FORMAT_B10G11R11_UFLOAT_PACK32 :
                     i == 1 ? VK_FORMAT_D32_SFLOAT_S8_UINT : VK_FORMAT_R16G16B16A16_SFLOAT;
      image.extent = {t.width, t.height, 1};
      image.mipLevels = image.arrayLayers = 1;
      image.samples = VK_SAMPLE_COUNT_1_BIT;
      image.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                    (i == 1 ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
      CHECK(vkCreateImage(device, &image, nullptr, &t.image));
      vkGetImageMemoryRequirements(device, t.image, &req);
      allocate(req, allocations[i]);
      CHECK(vkBindImageMemory(device, t.image, allocations[i], 0));
      VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
      view.image = t.image;
      view.viewType = VK_IMAGE_VIEW_TYPE_2D;
      view.format = image.format;
      view.subresourceRange = range(t);
      CHECK(vkCreateImageView(device, &view, nullptr, &t.view));
    }
    VkBufferCreateInfo b{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    b.size = size;
    b.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    CHECK(vkCreateBuffer(device, &b, nullptr, &buffer));
    vkGetBufferMemoryRequirements(device, buffer, &req);
    allocate(req, staging, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    CHECK(vkBindBufferMemory(device, buffer, staging, 0));
    CHECK(vkMapMemory(device, staging, 0, size, 0, &mapped));
  }

  VkImageSubresourceRange range(const weather::Target& t) const {
    return {&t == &targets.depth ? ds : VkImageAspectFlags(VK_IMAGE_ASPECT_COLOR_BIT), 0, 1, 0, 1};
  }

  void transition(const weather::Target& t, VkImageLayout from, VkImageLayout to) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.oldLayout = from;
    b.newLayout = to;
    b.srcAccessMask = from == undefined ? 0 : VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = t.image;
    b.subresourceRange = range(t);
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &b);
  }

  void clear(const weather::Target& t, VkImageLayout from, VkImageLayout to, VkClearColorValue value) {
    transition(t, from, dst);
    auto r = range(t);
    vkCmdClearColorImage(cmd, t.image, dst, &value, 1, &r);
    transition(t, dst, to);
  }

  void copy(const weather::Target& t, VkImageLayout layout, VkDeviceSize offset) {
    transition(t, layout, src);
    VkBufferImageCopy region{offset, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {}, {t.width, t.height, 1}};
    vkCmdCopyImageToBuffer(cmd, t.image, src, buffer, 1, &region);
    transition(t, src, layout);
  }

  void render() {
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    CHECK(vkBeginCommandBuffer(cmd, &begin));
    auto& z = targets.depth;
    transition(z, undefined, dst);
    auto r = range(z);
    VkClearDepthStencilValue far{0, 0};
    vkCmdClearDepthStencilImage(cmd, z.image, dst, &far, 1, &r);
    transition(z, dst, dst);
    // A real reversed-Z occluder, independent of the color clear.
    std::fill_n(static_cast<float*>(mapped) + upload, width * strip, 0.5f);
    VkBufferImageCopy region{upload * sizeof(float), 0, 0, {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1},
                             {0, height - strip, 0}, {width, strip, 1}};
    vkCmdCopyBufferToImage(cmd, buffer, z.image, dst, 1, &region);
    transition(z, dst, depth);
    for (unsigned i = 2; i < 6; ++i) clear(*images[i], undefined, sampled, {{-1, -1, -1, -1}});
    WeatherPush rain{};
    for (unsigned i = 0; i < std::size(frames); ++i) {
      WeatherPush push{};
      if (!weather::sample(frames[i].time, frames[i].seconds, push))
        throw std::runtime_error(std::string("sample rejected: ") + frames[i].name);
      push.sun[3] = 20.f;
      push.right[1] = 1;
      push.up[0] = -0.28f * height / width;
      push.up[2] = 0.96f * height / width;
      push.forward[0] = 0.96f;
      push.forward[2] = 0.28f;
      if (!i) rain = push;
      clear(targets.color, i ? color : undefined, color, {{1, 0, 1, 1}});
      CHECK(weather::record(device, cmd, targets, push));
      copy(targets.color, color, i * pixels * sizeof(uint32_t));
    }
    VkDeviceSize offset = (upload + width * strip) * sizeof(uint32_t);
    for (unsigned i = 2; i < 6; ++i) {
      copy(*images[i], sampled, offset);
      offset += images[i]->width * images[i]->height * 8;
    }
    // Hold the sampled daylight and camera fixed so only rain can move.
    for (unsigned i = 0; i < std::size(rainFrames); ++i) {
      rain.wind[2] = rainFrames[i].intensity;
      clear(targets.color, color, color, {{1, 0, 1, 1}});
      CHECK(weather::precipitation(device, cmd, targets, rain, rainFrames[i].seconds));
      copy(targets.color, color, (std::size(frames) + i) * pixels * sizeof(uint32_t));
    }
    VkMemoryBarrier host{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &host, 0, nullptr, 0, nullptr);
    CHECK(vkEndCommandBuffer(cmd));
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd;
    CHECK(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE));
    CHECK(vkQueueWaitIdle(queue));
    auto* half = reinterpret_cast<const uint16_t*>(static_cast<const uint32_t*>(mapped) + upload + width * strip);
    for (unsigned i = 2; i < 6; ++i) {
      auto count = images[i]->width * images[i]->height * 4;
      for (unsigned j = 0; j < count; ++j) {
        if ((half[j] & 0x7c00) == 0x7c00) throw std::runtime_error("nonfinite RGBA16F target " + std::to_string(i));
        if (half[j] == 0xbc00) throw std::runtime_error("untouched RGBA16F pixel in target " + std::to_string(i));
      }
      half += count;
    }
  }
};

// R11/G11/B10 all use a five-bit exponent, biased by 15.
float channel(uint32_t bits, int n) {
  int exponent = (bits >> n) & 31;
  if (exponent == 31) throw std::runtime_error("nonfinite weather pixel");
  int fraction = bits & ((1u << n) - 1);
  float linear = std::ldexp(float(fraction + (exponent ? 1 << n : 0)), std::max(exponent, 1) - 15 - n);
  return linear / (1 + linear);
}

void verifyRain(const uint32_t* first) {
  const auto* second = first + pixels;
  const auto* dry = second + pixels;
  unsigned departed = 0, arrived = 0, preserved = 0;
  for (unsigned j = 0; j < pixels; ++j) {
    if (dry[j] != magenta) throw std::runtime_error("dry pass changed pixel " + std::to_string(j));
    if (first[j] == magenta && second[j] == magenta) {
      ++preserved;
      continue;
    }
    // The clear has no green. Count streaks arriving at and leaving untouched pixels,
    // not a static overlay changing brightness.
    for (auto pixel : {first[j], second[j]}) {
      channel(pixel, 6);
      channel(pixel >> 22, 5);
    }
    departed += channel(first[j] >> 11, 6) > 0.003f && second[j] == magenta;
    arrived += channel(second[j] >> 11, 6) > 0.003f && first[j] == magenta;
  }
  std::printf("rain: departed=%u arrived=%u preserved=%u/%u dry=unchanged\n", departed, arrived, preserved, pixels);
  if (departed < pixels / 1000 || arrived < pixels / 1000) throw std::runtime_error("no appreciable rain motion");
  if (preserved < pixels / 10) throw std::runtime_error("rain replaced background");
}

void verify(const uint32_t* data, const char* prefix) {
  std::vector<float> day(sky * 3);
  for (unsigned i = 0; i < std::size(frames); ++i) {
    const auto* name = frames[i].name;
    std::ofstream ppm;
    if (prefix) {
      ppm.exceptions(std::ios::failbit | std::ios::badbit);
      ppm.open(std::string(prefix) + "-" + name + ".ppm", std::ios::binary);
      ppm << "P6\n" << width << ' ' << height << "\n255\n";
    }
    double sum = 0, delta = 0;
    unsigned changed = 0;
    for (unsigned j = 0; j < pixels; ++j) {
      auto pixel = data[i * pixels + j];
      if ((pixel == magenta) != (j >= sky))
        throw std::runtime_error(std::string(name) + (j >= sky ? ": foreground overwritten at " : ": sky missing at ") +
                                 std::to_string(j % width) + "," + std::to_string(j / width));
      float rgb[] = {channel(pixel, 6), channel(pixel >> 11, 6), channel(pixel >> 22, 5)};
      if (prefix) for (float v : rgb) ppm.put(char(std::lround(255 * std::sqrt(v))));
      if (j >= sky) continue;
      float difference = 0;
      for (unsigned k = 0; k < 3; ++k) {
        auto& baseline = day[3 * j + k];
        if (!i) baseline = rgb[k];
        difference += std::abs(rgb[k] - baseline);
        sum += rgb[k];
      }
      changed += difference > 0.003f;
      delta += difference;
    }
    if (prefix) ppm.close();
    sum /= 3 * sky;
    delta /= 3 * sky;
    std::printf("%s: mean=%.6f delta=%.6f changed=%u/%u masked=%u\n", name, sum, delta, changed, sky, pixels - sky);
    if (!i && sum < 0.01) throw std::runtime_error("day sky is dark");
    if (i == 1 && (changed < sky / 1000 || delta < 0.00001)) throw std::runtime_error("no appreciable wind motion");
    if (i == 2) {
      // Midnight isn't necessarily dark: some shipped presets keep the sun up.
      WeatherPush noon{}, midnight{};
      if (!weather::sample(frames[0].time, 0, noon) || !weather::sample(frames[2].time, 0, midnight))
        throw std::runtime_error("invalid time samples");
      if (noon.sun[2] > 0.1f && midnight.sun[2] < -0.1f) {
        if (changed < sky / 4 || delta < 0.01 || sum > 0.005)
          throw std::runtime_error("no appreciable day/night change");
      } else if (std::abs(noon.sun[2] - midnight.sun[2]) > 0.1f && changed < sky / 4) {
        throw std::runtime_error("sun elevation change missing");
      }
    }
  }
}
} // namespace

// UE aims and tints its directional light from these. They must agree with the drawn sky.
void verifyLight() {
  for (int i = 0; i < 100; ++i) {
    const float time = i / 100.f;
    WeatherPush push{};
    weather::Bodies at;
    if (!weather::sample(time, 0, push) || !weather::bodies(time, at)) throw std::runtime_error("no light");
    const float* angles[] = {at.sun, at.moon};
    const float* drawn[] = {push.sun, push.moon};
    for (int j = 0; j < 2; ++j) {
      const float a = angles[j][0], e = angles[j][1];
      const float expected[] = {std::cos(e) * std::sin(a), std::cos(e) * std::cos(a), std::sin(e)};
      for (int k = 0; k < 3; ++k)
        if (!(std::abs(expected[k] - drawn[j][k]) < 1e-4f))
          throw std::runtime_error("light and sky disagree at " + std::to_string(time));
    }
    const auto light = weather::light(push);
    for (float value : light.ground)
      if (!std::isfinite(value) || (push.sun[2] <= 0 ? value != 0 : push.sun[2] > 0.1f ? value <= 0 : value < 0))
        throw std::runtime_error("wrong sunlight at " + std::to_string(time));
  }
}

int main(int argc, char** argv) try {
  if (argc > 2) throw std::runtime_error("usage: check_weather [ppm-prefix] < sequence");
  std::string text(std::istreambuf_iterator<char>(std::cin), {});
  if (std::cin.bad() || text.empty() || !weather::sequence(text.data(), text.size()))
    throw std::runtime_error("invalid weather sequence on stdin");
  verifyLight();
  Probe probe;
  probe.init();
  probe.createTargets();
  probe.render();
  auto* data = static_cast<const uint32_t*>(probe.mapped);
  verify(data, argv[1]);
  verifyRain(data + std::size(frames) * pixels);
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "check_weather: %s\n", e.what());
  return 1;
}
