#pragma once
// What the enhancements need from the device on top of what UE asks for. C++17, for the bridge and the checks.
#include <vulkan/vulkan.h>
#include <cstring>
#include <vector>

namespace gravel {
struct DeviceRequest {
  VkDeviceCreateInfo info;  // Points into this object and into the request it was made from.
  bool usable;              // False: too old, use the original request and no enhancements.

  DeviceRequest(VkPhysicalDevice physical, const VkDeviceCreateInfo& asked, bool rays)
      : info(asked), usable(false), names(asked.ppEnabledExtensionNames,
                                          asked.ppEnabledExtensionNames + asked.enabledExtensionCount) {
    VkPhysicalDeviceProperties properties;
    vkGetPhysicalDeviceProperties(physical, &properties);
    if (properties.apiVersion < VK_API_VERSION_1_3) return;
    usable = true;
    uint32_t count = 0;
    vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> available(count);
    vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, available.data());
    const auto has = [&](const char* name) {
      for (const auto& extension : available)
        if (!std::strcmp(extension.extensionName, name)) return true;
      return false;
    };
    const auto add = [&](const char* name) {
      for (const char* present : names)
        if (!std::strcmp(present, name)) return;
      names.push_back(name);
    };
    for (const char* name : {VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME})
      if (has(name)) add(name);

    // Ask for everything first, then keep only what is needed: every other feature could cost speed.
    VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &v12};
    v12.pNext = &v13;
    void** tail = &v13.pNext;
    const auto ask = [&](auto& feature) {
      *tail = &feature;
      tail = &feature.pNext;
    };
    if (has(VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME)) ask(derivatives);
    if (has(VK_AMD_ANTI_LAG_EXTENSION_NAME)) ask(lag);
    if (rays && has(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) && has(VK_KHR_RAY_QUERY_EXTENSION_NAME) &&
        has(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME)) {
      ask(structures);
      ask(queries);
    }
    vkGetPhysicalDeviceFeatures2(physical, &query);

    const auto all12 = v12;
    v12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &v13};
    v12.shaderFloat16 = all12.shaderFloat16;
    v12.shaderInt8 = all12.shaderInt8;
    v12.timelineSemaphore = all12.timelineSemaphore;
    v12.bufferDeviceAddress = all12.bufferDeviceAddress;
    const auto all13 = v13;
    v13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    v13.synchronization2 = all13.synchronization2;
    v13.subgroupSizeControl = all13.subgroupSizeControl;
    v13.shaderIntegerDotProduct = all13.shaderIntegerDotProduct;
    tail = &v13.pNext;
    if (derivatives.computeDerivativeGroupLinear) {
      derivatives = {derivatives.sType, nullptr, VK_FALSE, VK_TRUE};
      ask(derivatives);
      add(VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME);
    }
    if (lag.antiLag) {
      lag.pNext = nullptr;
      ask(lag);
      add(VK_AMD_ANTI_LAG_EXTENSION_NAME);
    }
    if (structures.accelerationStructure && queries.rayQuery && v12.bufferDeviceAddress) {
      structures = {structures.sType, nullptr, VK_TRUE};
      queries.pNext = nullptr;
      ask(structures);
      ask(queries);
      add(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
      add(VK_KHR_RAY_QUERY_EXTENSION_NAME);
      add(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
    }
    *tail = const_cast<void*>(asked.pNext);
    info.pNext = &v12;
    info.enabledExtensionCount = uint32_t(names.size());
    info.ppEnabledExtensionNames = names.data();
  }
  DeviceRequest(const DeviceRequest&) = delete;
  DeviceRequest& operator=(const DeviceRequest&) = delete;

 private:
  std::vector<const char*> names;
  VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
  VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR derivatives{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR};
  VkPhysicalDeviceAntiLagFeaturesAMD lag{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ANTI_LAG_FEATURES_AMD};
  VkPhysicalDeviceAccelerationStructureFeaturesKHR structures{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
  VkPhysicalDeviceRayQueryFeaturesKHR queries{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
};
}  // namespace gravel
