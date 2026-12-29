// This adapter is for Gravel's shipped UE4.17 PE only. It consumes the public
// sequence and camera calls, not the middleware's private platform objects.
#include <algorithm>
#include <chrono>
#include <string>

namespace {
using WeatherClock = std::chrono::steady_clock;
std::mutex timelineMutex;
WeatherClock::time_point sequenceStart;
float weatherTime, sunLimit;

[[noreturn]] void weatherError(const char* reason) {
  fprintf(stderr, "[Gravel] Weather: %s\n", reason);
  std::_Exit(1);
}

template<typename T> T field(uintptr_t address) {
  T result;
  memcpy(&result, reinterpret_cast<const void*>(address), sizeof(result));
  return result;
}

// The plugin never creates its simulation without a render backend, so its own
// exports would ignore every setter and answer every query with nothing.

// SequenceText crosses the Win64 interface by reference as an MSVC string.
// Returns zero once stored; UE resends the text every frame until then.
int WIN loadSequence(const void* string) {
  const auto addr = reinterpret_cast<uintptr_t>(string);
  const auto size = field<size_t>(addr + 16);
  const auto capacity = field<size_t>(addr + 24);
  if (!size) return 0x32; // the original also keeps the active sequence
  if (size > capacity || capacity < 16) weatherError("invalid sequence string");
  std::lock_guard lock(timelineMutex);
  // The string is transient, so compare contents, not pointers or byte counts.
  static std::string active;
  const char* text = field<const char*>(addr);
  if (active.size() != size || memcmp(text, active.data(), size)) {
    if (!weather::sequence(text, size)) weatherError("invalid sequence data");
    active.assign(text, size);
    sequenceStart = WeatherClock::now();
    fprintf(stderr, "[Gravel] Weather sequence: %zu bytes\n", size);
  }
  return 0;
}

void WIN setWeatherFloat(const char* name, float value) {
  if (!strcmp(name, "time") || !strcmp(name, "sky:MaxSunRadiance")) {
    std::lock_guard lock(timelineMutex);
    if (*name == 't') weatherTime = value;
    else sunLimit = value;
  }
}

// UE turns its directional light with these four angles and feeds the location to
// the game's sunrise calculator.
float WIN getWeatherFloat(const char* name) {
  constexpr float degrees = 57.29578f;
  std::lock_guard lock(timelineMutex);
  weather::Bodies at;
  if (!weather::bodies(weatherTime, at)) return 0;
  if (!strcmp(name, "sky:SunAzimuthDegrees")) return at.sun[0] * degrees;
  if (!strcmp(name, "sky:SunElevationDegrees")) return at.sun[1] * degrees;
  if (!strcmp(name, "sky:MoonAzimuthDegrees")) return at.moon[0] * degrees;
  if (!strcmp(name, "sky:MoonElevationDegrees")) return at.moon[1] * degrees;
  if (!strcmp(name, "sky:LatitudeRadians")) return weather::location().latitude;
  if (!strcmp(name, "sky:LongitudeRadians")) return weather::location().longitude;
  if (!strcmp(name, "sky:TimezoneHours")) return weather::location().timezone;
  return 0;
}

struct LightingResult {
  float position[3];
  int valid;
  float sun[4], moon[4], ambient[4]; // w = light left by cloud shadows
};
static_assert(sizeof(LightingResult) == 64);

// Until this answers, UE leaves the directional light at the angle saved in the level.
void WIN queryLighting(int, const float* position, LightingResult* out) {
  if (!out) return;
  *out = {};
  std::copy_n(position, 3, out->position);
  WeatherPush push{};
  std::lock_guard lock(timelineMutex);
  if (!weather::sample(weatherTime, 0, push)) return;
  const auto light = weather::light(push);
  for (int i = 0; i < 3; ++i) {
    out->sun[i] = light.ground[i];
    // UE aims at the moon once sunlight is gone. The game's own curves set its brightness.
    out->moon[i] = push.moon[2] > 0 ? 0.01f : 0.f;
    out->ambient[i] = light.glow[i];
  }
  out->sun[3] = out->moon[3] = out->ambient[3] = 1;
  out->valid = 1;
}

weather::Target skyTarget(uintptr_t ref) {
  const auto object = field<uintptr_t>(ref);
  if (!object || field<uintptr_t>(object) != 0x1433abe90) weatherError("unexpected UE texture class");
  auto image = field<VkImage>(object + 0x80);
  auto view = field<VkImageView>(object + 0xf0);
  if (!image || storageImage(view) != image) weatherError("stale UE image view");
  return {image, view, field<uint32_t>(object + 0x90), field<uint32_t>(object + 0x94)};
}

// UE uses row vectors, a right-handed sky view and reversed Z. Invert the
// rigid view by transposing its rotation. The third row carries UE's temporal
// jitter, so each ray stays inside the same jittered pixel as the scene.
void skyCamera(const float* view, const float* projection, WeatherPush& data) {
  if (!projection[0] || !projection[5] || !projection[11]) weatherError("unsupported sky projection");
  for (unsigned i = 0; i < 3; ++i) {
    const float* row = view + 4*i;
    data.right[i] = row[0] / projection[0];
    data.up[i] = row[1] / projection[5];
    data.forward[i] = (row[2] - projection[8]*data.right[i] - projection[9]*data.up[i]) / projection[11];
    if (i < 2) {
      float position = -(row[0]*view[12] + row[1]*view[13] + row[2]*view[14]);
      (i ? data.forward : data.up)[3] = position * 0.001f;
    }
  }
}

extern "C" void WIN drawWeather(VkDevice device, uintptr_t scene, int, const float* view,
                                 const float* projection, void*, void*, const int* viewport, void*, unsigned flags) {
  const auto caller = reinterpret_cast<uintptr_t>(__builtin_return_address(0));
  const bool late = caller == 0x142594ca7 && flags == 0x81;
  // UE may have announced its next LOAD pass. Until the bridge emits
  // vkCmdBeginRenderPass its attachment transitions are still the last commands.
  // A deferred scratch transition can be emitted directly by EndRenderPass.
  // It doesn't go through UE's barrier entrypoint. The pending LOAD identifies
  // the live recorder even if no external barriers intervened since the sky.
  const auto command = renderPass ? renderPass : skyCommands.cmd;
  if ((!late && caller != 0x142594554) || !scene || !command || device != skyDevice ||
      (!late && renderPass && (!pendingPass.renderPass || pendingPass.clearValueCount))) {
    fprintf(stderr, "[Gravel] Sky caller %lx flags %x scene %lx command %p pass %p pending %p clears %u\n",
            caller, flags, scene, static_cast<void*>(command), static_cast<void*>(renderPass),
            reinterpret_cast<void*>(pendingPass.renderPass),
            pendingPass.clearValueCount);
    weatherError("unexpected UE render boundary");
  }
  weather::Targets targets{skyTarget(scene + 0x90), skyTarget(scene + 0x98)};
  // The transparency pass can transition a scratch color image without binding it.
  // Use the same scene pair that was verified before the opaque sky draw.
  static thread_local struct { VkCommandBuffer cmd; VkImage color, depth; } primary;
  if (late) {
    if (primary.cmd != command || primary.color != targets.color.image || primary.depth != targets.depth.image)
      weatherError("unmatched post-transparent scene");
  } else {
    if (command != skyCommands.cmd || targets.color.image != skyCommands.color || targets.depth.image != skyCommands.depth)
      weatherError("missing scene attachment transitions");
    primary = {command, targets.color.image, targets.depth.image};
    targets.loss = skyTarget(0x1442f4358);
    targets.inscatter = skyTarget(0x1442f4350);
    targets.visibility = skyTarget(0x1442f4360);
    targets.shadow = skyTarget(0x1442f4368);
  }
  if (viewport[0] || viewport[1] || uint32_t(viewport[2]) != targets.color.width ||
      uint32_t(viewport[3]) != targets.color.height) weatherError("unsupported sky viewport");
  targets.color.view = descriptorAlias(device, targets.color.view, false);
  WeatherPush push{};
  skyCamera(view, projection, push);
  float time;
  double seconds;
  {
    std::lock_guard lock(timelineMutex);
    time = weatherTime;
    push.sun[3] = sunLimit;
    seconds = std::chrono::duration<double>(WeatherClock::now() - sequenceStart).count();
    if (!weather::sample(time, seconds, push)) weatherError("missing sky keyframes");
  }
  skyCommands = {};
  if (late) {
    primary = {};
    if (push.wind[2] <= 0.f) return;
    if (renderPass) {
      if (pendingRain.cmd) weatherError("duplicate post-transparent weather event");
      pendingRain = {command, targets, push, float(seconds)};
      return;
    }
  }
  VkResult result = late ? weather::precipitation(device, command, targets, push, float(seconds)) :
                           weather::record(device, command, targets, push);
  if (result != VK_SUCCESS) {
    fprintf(stderr, "[Gravel] Weather VkResult %d\n", result);
    weatherError("recording failed");
  }
  if (late) return;
  // UE announced this pass without loading color. Its scene and the sky already precede it.
  if (renderPass) pendingPass.renderPass = weather::scenePass(device);
  static unsigned frames;
  if (++frames < 4 || frames % 60 == 0)
    fprintf(stderr, "[Gravel] Weather frame %u: %ux%u time %.6f sun %.3f cloud %.3f\n",
            frames, targets.color.width, targets.color.height, time, push.sun[2], push.cloud[0]);
}

// The main call keeps UE's scene in R15; the late call (flag 0x80) uses RDI.
// Replace the null legacy context only. drawWeather verifies both caller PCs.
__attribute__((naked)) void WIN weatherFrame() {
  asm volatile("mov %r15, %rdx\n\ttestb $0x80, 0x50(%rsp)\n\tcmovnz %rdi, %rdx\n\tjmp drawWeather");
}

using Resolve = Proc (WIN *)(void*, const char*);
Proc WIN resolveWeather(void* module, const char* name) {
  auto lookup = reinterpret_cast<Resolve>(0x69a0a0);
  auto resolved = lookup(module, name);
  if (!resolved || reinterpret_cast<uintptr_t>(name) < 65536) return resolved;
  // UE resolves exports via its generic DLL helper, not the render callsite.
  const struct { const char* name; uintptr_t offset; Proc replacement; } hooks[] = {
    {"StaticSetSequence", 0x68ef0, reinterpret_cast<Proc>(loadSequence)},
    {"StaticSetRenderFloat", 0x68df0, reinterpret_cast<Proc>(setWeatherFloat)},
    {"StaticGetRenderFloat", 0x671c0, reinterpret_cast<Proc>(getWeatherFloat)},
    {"StaticLightingQuery", 0x674a0, reinterpret_cast<Proc>(queryLighting)},
    {"StaticRenderFrame", 0x67a30, reinterpret_cast<Proc>(weatherFrame)},
  };
  for (const auto& hook : hooks) {
    if (strcmp(name, hook.name)) continue;
    const uintptr_t base = reinterpret_cast<uintptr_t>(resolved) - hook.offset;
    if (base % 4096 || reinterpret_cast<uintptr_t>(lookup(module, "StaticInitInterface")) != base + 0x67380 ||
        reinterpret_cast<uintptr_t>(lookup(module, "StaticTick")) != base + 0x69360)
      return resolved;
    if (hook.offset == 0x67a30) fprintf(stderr, "[Gravel] Independent Vulkan weather renderer selected\n");
    return hook.replacement;
  }
  return resolved;
}
} // namespace
