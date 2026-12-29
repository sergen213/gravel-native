#include "core.hpp"
#include "library.hpp"
#include "sotr/completion.hpp"
#include "sotr/memory.hpp"
#include "sotr/sync.hpp"

#include <cstdio>

namespace gravel {
namespace {
sotr::Device current{};
uint32_t family{};
std::recursive_mutex access;

// The bridge enabled whatever the device has of this, see device.hpp. Functions of extensions tell by themselves.
Abilities find(VkPhysicalDevice physical) {
    VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR derivatives{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR};
    VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &derivatives};
    VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &v13};
    VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &v12};
    vkGetPhysicalDeviceFeatures2(physical, &features);
    VkPhysicalDeviceVulkan13Properties sizes{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
    VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &sizes};
    vkGetPhysicalDeviceProperties2(physical, &properties);

    const auto& core = features.features;
    const bool push = vkCmdPushDescriptorSetKHR;
    const bool wave32 = v13.subgroupSizeControl && sizes.minSubgroupSize <= 32 && sizes.maxSubgroupSize >= 32 &&
                        sizes.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT;
    Abilities can{};
    can.fsr3 = core.shaderStorageImageReadWithoutFormat && core.shaderStorageImageWriteWithoutFormat &&
               core.shaderStorageImageExtendedFormats;
    can.fsr4 = can.fsr3 && wave32 && v12.shaderFloat16 && v12.shaderInt8 && v13.shaderIntegerDotProduct &&
               derivatives.computeDerivativeGroupLinear;
    can.generation = can.fsr3;
    can.antiLag = vkAntiLagUpdateAMD;
    can.cortao = push && core.shaderStorageImageWriteWithoutFormat;
    can.rays = push && vkCreateAccelerationStructureKHR && v12.bufferDeviceAddress && core.geometryShader &&
               core.vertexPipelineStoresAndAtomics && core.shaderStorageImageExtendedFormats;
    return can;
}
} // namespace

const sotr::Device& device() { return current; }
uint32_t queueFamily() { return family; }
std::recursive_mutex& queueAccess() { return access; }

Abilities open(VkInstance instance, VkPhysicalDevice physical, VkDevice handle, uint32_t queueFamily) {
    // Finds the libvulkan that the bridge has already loaded.
    if (const auto result = volkInitialize(); result != VK_SUCCESS) {
        std::fprintf(stderr, "[Gravel] Enhancements off: no Vulkan loader (%d)\n", result);
        return {};
    }
    volkLoadInstanceOnly(instance);
    volkLoadDevice(handle);
    current = {instance, physical, handle, vkGetInstanceProcAddr, vkGetDeviceProcAddr,
               [](VkDevice, void*) { return VK_SUCCESS; }}; // The loader's own commands need nothing.
    family = queueFamily;
    const auto can = find(physical);
    current.geometry = can.rays;
    sotr::pipelineBarrier2 = vkCmdPipelineBarrier2; // Vulkan 1.3 always has it, and so does its timeline.
    sotr::openCompletion(handle, true);
    std::fprintf(stderr, "[Gravel] Enhancements: FSR3=%d FSR4=%d generation=%d Anti-Lag=%d CORTAO=%d rays=%d\n",
                 can.fsr3, can.fsr4, can.generation, can.antiLag, can.cortao, can.rays);
    return can;
}

void close() {
    if (!current.device) return;
    waitIdle(current.device);
    latency::enable(false);
    presenter::close();
    upscaler::close();
    occlusion::close();
    rays::close();
    sotr::finishMemory(true);
    sotr::closeCompletion();
    sotr::pipelineBarrier2 = nullptr;
    current = {};
}

bool framePresented(VkQueue queue) {
    auto result = VK_SUCCESS;
    if (!sotr::frameCovered()) {
        std::lock_guard lock(access);
        result = sotr::submitFramePoint(queue);
    }
    sotr::endFrame();
    sotr::collectRetired();
    return result == VK_SUCCESS;
}

VkResult submit(VkQueue queue, uint32_t count, const VkSubmitInfo* submits, VkFence fence) {
    return presenter::submit(queue, count, submits, fence);
}
VkResult waitIdle(VkDevice handle) {
    if (const auto result = presenter::drain(); result != VK_SUCCESS) return result;
    std::lock_guard lock(access);
    return vkDeviceWaitIdle(handle);
}
} // namespace gravel

const gravel::Library gravelLibrary{
    gravel::librarySize, gravel::open, gravel::close, gravel::framePresented, gravel::submit, gravel::waitIdle,
    gravel::prepare, gravel::upscaler::record, gravel::presenter::create, gravel::presenter::images,
    gravel::presenter::acquire, gravel::presenter::present, gravel::presenter::destroy, gravel::presenter::expect, gravel::presenter::fenceStatus,
    gravel::presenter::waitFences, gravel::presenter::forgetFences, gravel::presenter::owns,
    gravel::presenter::withoutInterface, gravel::latency::enable, gravel::latency::sampleInput,
    gravel::latency::beforePresent, gravel::occlusion::cortao, &gravel::rays::functions};
