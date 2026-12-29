#define VK_USE_PLATFORM_XLIB_KHR
#include <vulkan/vulkan.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <utility>
#include "weather.hpp"

#define WIN __attribute__((ms_abi))
using Proc = PFN_vkVoidFunction;
struct Export { uint32_t ordinal; const char* name; Proc target; };
static_assert(sizeof(Export) == 24);
static constexpr char winSurface[] = "VK_KHR_win32_surface";

// The shipping RHI uses null allocators. Never hand a Win64 callback to a SysV driver.
static void requireDefaultAllocator(const VkAllocationCallbacks* allocator) {
  if (allocator) {
    fputs("[Gravel] Unsupported custom Vulkan allocator\n", stderr);
    std::exit(1);
  }
}

static VkResult WIN win_vkEnumerateInstanceExtensionProperties(const char* layer,
    uint32_t* count, VkExtensionProperties* properties) {
  VkResult result = vkEnumerateInstanceExtensionProperties(layer, count, properties);
  if (properties && (result == VK_SUCCESS || result == VK_INCOMPLETE)) {
    for (uint32_t i = 0; i < *count; ++i) {
      if (!strcmp(properties[i].extensionName, VK_KHR_XLIB_SURFACE_EXTENSION_NAME))
        strcpy(properties[i].extensionName, winSurface);
    }
  }
  return result;
}

// FNV-1a. Tells whether the game's code is the one that options.inc and ring.inc were written for.
static uint64_t codeHash(uintptr_t address, size_t size) {
  uint64_t hash = 0xcbf29ce484222325;
  for (size_t i = 0; i < size; ++i) hash = (hash ^ reinterpret_cast<const unsigned char*>(address)[i]) * 0x100000001b3;
  return hash;
}

#include "options.inc"

static VkResult WIN win_vkCreateInstance(const VkInstanceCreateInfo* info,
    const VkAllocationCallbacks* allocator, VkInstance* instance) {
  requireDefaultAllocator(allocator);
  VkInstanceCreateInfo local = *info;
  std::vector<const char*> names(local.enabledExtensionCount);
  for (size_t i = 0; i < names.size(); ++i) {
    const char* name = info->ppEnabledExtensionNames[i];
    names[i] = !strcmp(name, winSurface) ? VK_KHR_XLIB_SURFACE_EXTENSION_NAME : name;
  }
  local.ppEnabledExtensionNames = names.data();
  // This UE version installs its debug report callback after creating the instance.
  if (local.pNext) return VK_ERROR_EXTENSION_NOT_PRESENT;
  VkResult result = vkCreateInstance(&local, nullptr, instance);
  fprintf(stderr, "[Gravel] vkCreateInstance: %d\n", result);
  return result;
}

#include "readback.inc"
static VkPhysicalDeviceMemoryProperties raceMemory;
#include "ring.inc"
#include "uniforms.inc"
static void resetSubmitStatus();
static VkDevice skyDevice;
static thread_local struct {
  VkCommandBuffer cmd;
  VkImage color, depth;
} skyCommands;

static void WIN win_vkDestroyDevice(VkDevice device, const VkAllocationCallbacks* allocator) {
  requireDefaultAllocator(allocator);
  if (device && device == skyDevice) {
    weather::release(device);
    skyDevice = VK_NULL_HANDLE;
  }
  constantRing.close(device);
  releaseUniforms(device);
  vkDestroyDevice(device, nullptr);
}

static VkResult WIN win_vkCreateDevice(VkPhysicalDevice gpu, const VkDeviceCreateInfo* info,
    const VkAllocationCallbacks* allocator, VkDevice* device) {
  requireDefaultAllocator(allocator);
  VkPhysicalDeviceProperties props;
  vkGetPhysicalDeviceProperties(gpu, &props);
  // Gravel requests Vulkan 1.0. Enable viewport, draw parameters and mixed depth/stencil use explicitly.
  VkDeviceCreateInfo local = *info;
  std::vector<const char*> extensions;
  extensions.reserve(info->enabledExtensionCount + 4);
  for (uint32_t i = 0; i < info->enabledExtensionCount; ++i)
    extensions.push_back(info->ppEnabledExtensionNames[i]);
  for (auto name : {VK_KHR_MAINTENANCE_1_EXTENSION_NAME, VK_KHR_SHADER_DRAW_PARAMETERS_EXTENSION_NAME,
                    VK_KHR_MAINTENANCE_2_EXTENSION_NAME, VK_EXT_LOAD_STORE_OP_NONE_EXTENSION_NAME}) {
    if (std::none_of(extensions.begin(), extensions.end(), [name](auto ext) { return !strcmp(ext, name); }))
      extensions.push_back(name);
  }
  local.ppEnabledExtensionNames = extensions.data();
  local.enabledExtensionCount = uint32_t(extensions.size());
  VkResult result = vkCreateDevice(gpu, &local, nullptr, device);
  if (result == VK_SUCCESS) {
    vkGetPhysicalDeviceMemoryProperties(gpu, &raceMemory);
    uniformAlignment = props.limits.minUniformBufferOffsetAlignment;
    discreteUniforms = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
    resetSubmitStatus();
    readbackAtom = props.limits.nonCoherentAtomSize;
    if (getenv("GRAVEL_WEATHER")) skyDevice = *device;
    constantRing.open(*device);
  }
  fprintf(stderr, "[Gravel] vkCreateDevice %s: %d\n", props.deviceName, result);
  return result;
}

struct WinSurfaceInfo {
  VkStructureType type;
  const void* next;
  VkFlags flags;
  void* module;
  uintptr_t hwnd;
};
static_assert(offsetof(WinSurfaceInfo, hwnd) == 32);

static struct { Display* display; Window window; } surfaceWindow;

static VkResult createSurface(VkInstance instance, Display* display, Window window, VkSurfaceKHR* out) {
  surfaceWindow = {display, window};
  VkXlibSurfaceCreateInfoKHR info{VK_STRUCTURE_TYPE_XLIB_SURFACE_CREATE_INFO_KHR};
  info.dpy = display;
  info.window = window;
  VkResult result = vkCreateXlibSurfaceKHR(instance, &info, nullptr, out);
  fprintf(stderr, "[Gravel] vkCreateXlibSurfaceKHR window=%lx: %d\n", window, result);
  return result;
}

static VkResult WIN win_vkCreateWin32SurfaceKHR(VkInstance instance, const WinSurfaceInfo* info,
    const VkAllocationCallbacks* allocator, VkSurfaceKHR* out) {
  requireDefaultAllocator(allocator);
  // eON HWNDs index the window table. SDL may recreate the XID between surface creations.
  if (info->hwnd < 3 || info->hwnd >= 10000) return VK_ERROR_SURFACE_LOST_KHR;
  auto window = reinterpret_cast<const char* const*>(0xe527c0)[info->hwnd];
  if (!window || *reinterpret_cast<const uint32_t*>(window + 0x28) != info->hwnd)
    return VK_ERROR_SURFACE_LOST_KHR;
  void* sdl = *reinterpret_cast<void* const*>(window + 0x100);
  struct WMInfo {
    unsigned char version[4];
    int subsystem;
    Display* display;
    Window xid;
    unsigned char remaining[128];
  } wm{{2, 0, 0}};
  auto getInfo = reinterpret_cast<int(*)(void*, WMInfo*)>(0x79fb80);
  if (!sdl || !getInfo(sdl, &wm) || wm.subsystem != 2) return VK_ERROR_SURFACE_LOST_KHR;
  return createSurface(instance, wm.display, wm.xid, out);
}

using Report = VkBool32 (WIN *)(VkDebugReportFlagsEXT, VkDebugReportObjectTypeEXT,
    uint64_t, size_t, int32_t, const char*, const char*, void*);
struct DebugReport { Report callback; void* user; VkDebugReportCallbackEXT handle; };
static VkBool32 report(VkDebugReportFlagsEXT flags, VkDebugReportObjectTypeEXT type,
    uint64_t object, size_t location, int32_t code, const char* prefix, const char* text, void* data) {
  auto* debug = static_cast<DebugReport*>(data);
  return debug->callback(flags, type, object, location, code, prefix, text, debug->user);
}

static VkResult WIN win_vkCreateDebugReportCallbackEXT(VkInstance instance,
    const VkDebugReportCallbackCreateInfoEXT* info, const VkAllocationCallbacks* allocator,
    VkDebugReportCallbackEXT* out) {
  requireDefaultAllocator(allocator);
  auto create = reinterpret_cast<PFN_vkCreateDebugReportCallbackEXT>(
      vkGetInstanceProcAddr(instance, "vkCreateDebugReportCallbackEXT"));
  if (!create) return VK_ERROR_EXTENSION_NOT_PRESENT;
  auto* debug = new DebugReport{reinterpret_cast<Report>(info->pfnCallback), info->pUserData, {}};
  auto local = *info;
  local.pfnCallback = report;
  local.pUserData = debug;
  VkResult result = create(instance, &local, nullptr, &debug->handle);
  if (result == VK_SUCCESS) *out = reinterpret_cast<VkDebugReportCallbackEXT>(debug);
  else delete debug;
  return result;
}

static void WIN win_vkDestroyDebugReportCallbackEXT(VkInstance instance,
    VkDebugReportCallbackEXT handle, const VkAllocationCallbacks* allocator) {
  requireDefaultAllocator(allocator);
  if (!handle) return;
  auto destroy = reinterpret_cast<PFN_vkDestroyDebugReportCallbackEXT>(
      vkGetInstanceProcAddr(instance, "vkDestroyDebugReportCallbackEXT"));
  auto* debug = reinterpret_cast<DebugReport*>(handle);
  destroy(instance, debug->handle, nullptr);
  delete debug;
}

static Proc WIN win_vkGetDeviceProcAddr(VkDevice, const char*);
static Proc WIN win_vkGetInstanceProcAddr(VkInstance, const char*);
#include "stages.inc"
#include "vertex.inc"
#include "storage.inc"
#include "depth.inc"
#include "race_sample.inc"
#include "particles.inc"
#include "blur.inc"
#include "compute.inc"
#include "cubes.inc"
#include "targets.inc"
#include "presentation.inc"
#include "timestamps.inc"
#include "mips.inc"
#include "exports.inc"

static const Export* activeExports = exports;
#include "frame.inc"

static Proc lookup(const char* name) {
  for (auto* entry = activeExports; entry->name; ++entry)
    if (!strcmp(name, entry->name)) return entry->target;
  return nullptr;
}

static Proc WIN win_vkGetDeviceProcAddr(VkDevice device, const char* name) {
  return vkGetDeviceProcAddr(device, name) ? lookup(name) : nullptr;
}

static Proc WIN win_vkGetInstanceProcAddr(VkInstance instance, const char* name) {
  const char* native = !strcmp(name, "vkCreateWin32SurfaceKHR") ? "vkCreateXlibSurfaceKHR" : name;
  return vkGetInstanceProcAddr(instance, native) ? lookup(name) : nullptr;
}
