#include <link.h>
#include <shared_mutex>
#include <sys/auxv.h>
#include "vulkan.cpp"

struct Module {
  const char* name;
  void* attach;
  const Export* symbols;
};

#include "weather_bridge.inc"
#include "enhance/latency/peek.inc"

// eON can park both the RHI writer and the render reader on the same free
// pipeline cache lock. This exact PE uses only these four operations on it.
static std::shared_mutex pipelineCache;
template<auto operation, uintptr_t original>
static void WIN pipelineLock(void* lock) {
  if (lock == reinterpret_cast<void*>(0x144234d88))
    (pipelineCache.*operation)();
  else
    reinterpret_cast<void (WIN *)(void*)>(original)(lock);
}

static void registerKernel(const Module** modules) {
  const auto* original = modules[61];
  if (original != reinterpret_cast<const Module*>(0xa3c060) || strcmp(original->name, "kernel32.dll") ||
      original->symbols != reinterpret_cast<const Export*>(0xa3c080) ||
      original->symbols[508].target != reinterpret_cast<Proc>(0x69a0a0) ||
      strcmp(original->symbols[508].name, "GetProcAddress")) {
    fputs("[Gravel] Unexpected eON kernel32 registry, refusing to start\n", stderr);
    std::_Exit(1);
  }
  const Export* end = original->symbols + 508;
  while (end->name) ++end;
  static std::vector<Export> symbols(original->symbols, end + 1);
  static const Module kernel{original->name, original->attach, symbols.data()};
  symbols[18].target = reinterpret_cast<Proc>(pipelineLock<&std::shared_mutex::lock, 0x68e590>);
  symbols[19].target = reinterpret_cast<Proc>(pipelineLock<&std::shared_mutex::lock_shared, 0x68db50>);
  symbols[20].target = reinterpret_cast<Proc>(pipelineLock<&std::shared_mutex::unlock, 0x68e8e0>);
  symbols[21].target = reinterpret_cast<Proc>(pipelineLock<&std::shared_mutex::unlock_shared, 0x68e170>);
  if (getenv("GRAVEL_WEATHER")) symbols[508].target = reinterpret_cast<Proc>(resolveWeather);
  modules[61] = &kernel;
}

// This fixed-address registry belongs to exactly one non-PIE Linux executable.
static bool supportedBuild() {
  if (getauxval(AT_ENTRY) != 0x4141fc) return false;
  auto headers = reinterpret_cast<const Elf64_Phdr*>(getauxval(AT_PHDR));
  const unsigned char id[] = {0x05,0xbb,0x81,0xf7,0x31,0xc1,0xa2,0x74,0x3f,0xbb,
                               0x5f,0xbf,0x8d,0x91,0xbe,0x2d,0xe5,0xe2,0x2d,0x60};
  for (size_t i = 0; i < getauxval(AT_PHNUM); ++i) {
    if (headers[i].p_type != PT_NOTE) continue;
    auto data = reinterpret_cast<const unsigned char*>(headers[i].p_vaddr);
    const auto end = data + headers[i].p_filesz;
    while (end - data >= static_cast<ptrdiff_t>(sizeof(Elf64_Nhdr))) {
      auto note = reinterpret_cast<const Elf64_Nhdr*>(data);
      data += sizeof(*note);
      size_t name = (size_t(note->n_namesz) + 3) & ~size_t(3);
      size_t desc = (size_t(note->n_descsz) + 3) & ~size_t(3);
      if (name + desc > size_t(end - data)) return false;
      if (note->n_type == NT_GNU_BUILD_ID && note->n_namesz == 4 && !memcmp(data, "GNU", 4))
        return note->n_descsz == sizeof(id) && !memcmp(data + name, id, sizeof(id));
      data += name + desc;
    }
  }
  return false;
}

__attribute__((constructor)) static void registerVulkan() {
  if (!supportedBuild()) return;
  auto modules = reinterpret_cast<const Module**>(0xdcdd00);
  // Slot 88 duplicates winhttp.dll; the first registration and NULL terminator stay intact.
  if (modules[81] != reinterpret_cast<const Module*>(0xa6b020) || modules[88] != modules[81]
      || strcmp(modules[81]->name, "winhttp.dll") || modules[91]) {
    fputs("[Gravel] Unexpected eON registry, refusing to start\n", stderr);
    std::_Exit(1);
  }
  static const Module vulkan{"vulkan-1.dll", nullptr, enhancedExports()};
  modules[88] = &vulkan;
  registerKernel(modules);
  if (activeExports != exports) registerInput(modules);
  identifyIntro();
  fputs("[Gravel] Native Vulkan registered\n", stderr);
}
