// For eon.cpp, after `Module` and sampleInput() of frame.inc: where UE's main loop reads its input.
#include <mutex>
#include <unistd.h>

// FWindowsPlatformMisc::PumpMessages(true) at 0x14052e3a0 empties the message queue once per engine tick, right before
// the tick reads the controllers. eON writes our address into the game's import table itself, so the return address
// tells the first of its calls from the ones that drain the queue, only let sent messages in, or belong to other threads.
static constexpr uintptr_t mainLoopPeek = 0x14052e3fb;

// Each thread, call site and flag once.
static void logPeek(uintptr_t caller, unsigned remove) {
  struct Seen { pid_t thread; uintptr_t caller; unsigned remove; };
  static std::mutex lock;
  static std::vector<Seen> seen;
  const pid_t thread = gettid();
  std::lock_guard guard(lock);
  for (const auto& s : seen)
    if (s.thread == thread && s.caller == caller && s.remove == remove) return;
  seen.push_back({thread, caller, remove});
  fprintf(stderr, "[Gravel] PeekMessageW tid=%d return=%#lx remove=%#x%s\n", thread, caller, remove,
          caller == mainLoopPeek ? " main loop" : "");
}

static int WIN peekMessage(void* message, void* window, unsigned first, unsigned last, unsigned remove) {
  static const bool logging = getenv("GRAVEL_LATENCY_LOG");
  const auto caller = reinterpret_cast<uintptr_t>(__builtin_return_address(0));
  if (logging) logPeek(caller, remove);
  if (caller == mainLoopPeek) sampleInput();
  return reinterpret_cast<decltype(&peekMessage)>(0x708550)(message, window, first, last, remove);
}

// From registerVulkan(), after registerKernel(), for Anti-Lag, frame generation or the log.
static void registerInput(const Module** modules) {
  const auto* original = modules[77];
  if (original != reinterpret_cast<const Module*>(0xa636e0) || strcmp(original->name, "user32.dll") ||
      original->symbols != reinterpret_cast<const Export*>(0xa63700) ||
      strcmp(original->symbols[1].name, "PeekMessageW") ||
      original->symbols[1].target != reinterpret_cast<Proc>(0x708550)) {
    fputs("[Gravel] Anti-Lag 2 off: unexpected eON user32 registry\n", stderr);
    return;
  }
  const Export* end = original->symbols;
  while (end->name) ++end;
  static std::vector<Export> symbols(original->symbols, end + 1);
  static const Module user{original->name, original->attach, symbols.data()};
  symbols[1].target = reinterpret_cast<Proc>(peekMessage);
  modules[77] = &user;
}
