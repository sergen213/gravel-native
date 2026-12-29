#pragma once
// For the check programs: the real card with Khronos validation, and a device made the way the bridge makes it.
#include <volk.h>
#include "device.hpp"
#include "enhance.hpp"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <vector>

namespace check {
inline std::atomic<unsigned> messages{};  // Validation errors and warnings so far. Must be 0 at the end.

[[noreturn]] inline void fail(const char* what, int code = 0) {
  std::fprintf(stderr, "FAILED: %s (%d)\n", what, code);
  std::_Exit(1);
}
inline void require(bool good, const char* what) {
  if (!good) fail(what);
}
inline void require(VkResult result, const char* what) {
  if (result != VK_SUCCESS) fail(what, result);
}

struct Gpu {
  VkInstance instance{};
  VkPhysicalDevice physical{};
  VkDevice device{};
  VkQueue queue{};
  uint32_t family{};
  gravel::Abilities abilities{};

  explicit Gpu(bool rays = false, std::initializer_list<const char*> instanceExtensions = {},
               std::initializer_list<const char*> deviceExtensions = {}) {
    setenv("VK_DRIVER_FILES", "/usr/share/vulkan/icd.d/radeon_icd.json", 1);
    require(volkInitialize(), "volkInitialize");
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_3;
    std::vector<const char*> extensions(instanceExtensions);
    extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    const char* layer = "VK_LAYER_KHRONOS_validation";
    const VkDebugUtilsMessengerCreateInfoEXT report{
        VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT, nullptr, 0,
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT,
        VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT,
        [](VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagsEXT types,
           const VkDebugUtilsMessengerCallbackDataEXT* data, void*) -> VkBool32 {
          if (types & VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT) ++messages;
          std::fprintf(stderr, "%s\n", data->pMessage);
          // Skip a call with an error: vkQueueSubmit then fails instead of handing the card bad work.
          return (types & VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT) &&
                 (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT);
        }};
    VkInstanceCreateInfo info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, &report, 0, &app, 1, &layer,
                              uint32_t(extensions.size()), extensions.data()};
    require(vkCreateInstance(&info, nullptr, &instance), "vkCreateInstance with validation");
    volkLoadInstanceOnly(instance);
    require(vkCreateDebugUtilsMessengerEXT(instance, &report, nullptr, &messenger), "vkCreateDebugUtilsMessengerEXT");

    uint32_t count = 8;
    VkPhysicalDevice devices[8];
    vkEnumeratePhysicalDevices(instance, &count, devices);
    VkPhysicalDeviceProperties properties{};
    for (uint32_t i = 0; i < count && !physical; ++i) {
      vkGetPhysicalDeviceProperties(devices[i], &properties);
      if (properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) physical = devices[i];
    }
    require(physical, "find a real graphics card");
    std::fprintf(stderr, "Device: %s\n", properties.deviceName);
    VkQueueFamilyProperties families[8];
    count = 8;
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, families);
    while (family < count && !(families[family].queueFlags & VK_QUEUE_GRAPHICS_BIT)) ++family;
    require(family < count, "find a graphics queue");

    const float priority = 1;
    const VkDeviceQueueCreateInfo queues{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, family, 1, &priority};
    VkPhysicalDeviceFeatures features;  // UE enables all of them too, except robust access.
    vkGetPhysicalDeviceFeatures(physical, &features);
    features.robustBufferAccess = VK_FALSE;
    VkDeviceCreateInfo asked{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, nullptr, 0, 1, &queues};
    asked.enabledExtensionCount = uint32_t(deviceExtensions.size());
    asked.ppEnabledExtensionNames = deviceExtensions.begin();
    asked.pEnabledFeatures = &features;
    const gravel::DeviceRequest request(physical, asked, rays);
    require(request.usable, "Vulkan 1.3");
    require(vkCreateDevice(physical, &request.info, nullptr, &device), "vkCreateDevice");
    volkLoadDevice(device);
    vkGetDeviceQueue(device, family, 0, &queue);
    abilities = gravel::open(instance, physical, device, family);
  }
  // Ends the program's use of the card. The result for main().
  int finish() {
    gravel::close();
    vkDestroyDevice(device, nullptr);
    vkDestroyDebugUtilsMessengerEXT(instance, messenger, nullptr);
    vkDestroyInstance(instance, nullptr);
    std::fprintf(stderr, "%u validation messages\n", messages.load());
    return messages ? 1 : 0;
  }

 private:
  VkDebugUtilsMessengerEXT messenger{};
};
}  // namespace check
