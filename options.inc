// The console variables behind the choices in the game's own graphics menu. Needs WIN of vulkan.cpp.
#include "enhance/enhance.hpp"
#include <atomic>
#include <sys/mman.h>

// UE 4.17.2 as in this gravel.vpfs. FConsoleManager and its integer variables.
static constexpr uintptr_t consoleManager = 0x14404c6b8, consoleManagerTable = 0x1431deda0,
                           registerInt = 0x140442220, intVariableTable = 0x1431df0a0, intVariableGet = 0x140436570;

enum MenuVariable { MenuUpscaler, MenuFrameGeneration, MenuAntiLag, MenuOcclusion, MenuTracedShadows, MenuVariables };
using MenuObjects = uintptr_t[MenuVariables];
static std::atomic<const MenuObjects*> menuObjects;  // Null until all of them are registered. UE never frees them.

static bool gameMaps(uintptr_t address, size_t size) {
  // The check program creates instances without the game, then nothing is mapped here.
  const uintptr_t page = address & ~uintptr_t(4095);
  unsigned char resident[2];
  return !mincore(reinterpret_cast<void*>(page), address + size - page, resident);
}

// From the game's vkCreateInstance: on its game thread, with the console up and before the saved video options
// are applied. Without this menuOptions() has nothing to say.
static void registerMenu() {
  if (menuObjects.load(std::memory_order_relaxed)) return;
  // Register(manager, name, value, help, flags), up to where gravel.vpfs is no longer readable as a file.
  static constexpr size_t registerSize = 96;
  static constexpr uint64_t registerHash = 0xfc6bec7c4084007a;
  // GetInt(): which thread is the game's, its value at 0x68 and the render thread's at 0x6c.
  static constexpr size_t getSize = 50;
  static constexpr uint64_t getHash = 0x2fd8f5ce850f4625;
  const auto word = [](uintptr_t address) { return *reinterpret_cast<const uintptr_t*>(address); };
  const auto refuse = [] { fputs("[Gravel] No enhancements in the graphics menu: unexpected UE console\n", stderr); };
  if (!gameMaps(registerInt, registerSize) || codeHash(registerInt, registerSize) != registerHash ||
      !gameMaps(intVariableGet, getSize) || codeHash(intVariableGet, getSize) != getHash ||
      !gameMaps(consoleManagerTable + 0x10, 8) || word(consoleManagerTable + 0x10) != registerInt ||
      !gameMaps(intVariableTable + 0x68, 8) || word(intVariableTable + 0x68) != intVariableGet)
    return refuse();
  const uintptr_t manager = word(consoleManager);
  // The thread test of GetInt().
  const bool gameThread = !*reinterpret_cast<const unsigned char*>(0x14407ab1b) ||
      reinterpret_cast<uint32_t (WIN *)()>(word(0x14309c430))() == *reinterpret_cast<const uint32_t*>(0x14407ab1c);
  if (!manager || word(manager) != consoleManagerTable || !gameThread) return refuse();

  static const struct { const char16_t *name, *help; } variables[] = {
      {u"gravel.Upscaler", u"0: off, 1: FSR 3.1.4, 2: FSR 4.1.2 INT8, 3: FSR 4.1.2 Lite"},
      {u"gravel.FrameGeneration", u"0: off, 2 or 3: images per rendered frame"},
      {u"gravel.AntiLag", u"0: off, 1: AMD Anti-Lag 2"},
      {u"gravel.AmbientOcclusion", u"0: the game's own, 1: CORTAO, 2: ray traced"},
      {u"gravel.RayTracedShadows", u"0: off, 1: on"},
  };
  static_assert(sizeof(variables) / sizeof(*variables) == MenuVariables);
  using Register = uintptr_t (WIN *)(uintptr_t, const char16_t*, int32_t, const char16_t*, uint32_t);
  const auto add = reinterpret_cast<Register>(registerInt);
  static MenuObjects objects;
  for (int i = 0; i < MenuVariables; ++i) {
    // ECVF_RenderThreadSafe: a change reaches the render thread in order with the frames.
    objects[i] = add(manager, variables[i].name, 0, variables[i].help, 0x20);
    if (!objects[i] || word(objects[i]) != intVariableTable) return refuse();
  }
  menuObjects.store(&objects, std::memory_order_release);
}

// For any thread: what the menu, an ini file or the console last chose, as UE's render thread knows it. Unknown values
// count as 0. Once per frame, or one frame could see two choices. False: no menu, and `out` is untouched.
static bool menuOptions(gravel::Options& out) {
  const auto* objects = menuObjects.load(std::memory_order_acquire);
  if (!objects) return false;
  const auto read = [&](MenuVariable variable, uint32_t choices) {
    const auto* shown = reinterpret_cast<const uint32_t*>((*objects)[variable] + 0x6c);
    const auto value = __atomic_load_n(shown, __ATOMIC_RELAXED);
    return value < choices ? value : 0;
  };
  const uint32_t images = read(MenuFrameGeneration, 4);
  out.scaler = gravel::Scaler(read(MenuUpscaler, 4));
  out.generated = images ? images - 1 : 0;
  out.occlusion = gravel::Occlusion(read(MenuOcclusion, 3));
  out.antiLag = read(MenuAntiLag, 2);
  out.tracedShadows = read(MenuTracedShadows, 2);
  return true;
}
