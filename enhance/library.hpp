#pragma once
// How the bridge reaches gravel-enhance.so without linking it: dlopen, then dlsym("gravelLibrary").
#include "enhance.hpp"
#include "rays/functions.hpp"

namespace gravel {
struct Library {
  uint32_t size;  // librarySize, so that two different builds do not meet.
  decltype(&gravel::open) open;
  decltype(&gravel::close) close;
  decltype(&gravel::framePresented) framePresented;
  decltype(&gravel::submit) submit;
  decltype(&gravel::waitIdle) waitIdle;
  decltype(&gravel::prepare) prepare;
  decltype(&gravel::upscaler::record) upscale;
  decltype(&gravel::presenter::create) createChain;
  decltype(&gravel::presenter::images) chainImages;
  decltype(&gravel::presenter::acquire) acquire;
  decltype(&gravel::presenter::present) present;
  decltype(&gravel::presenter::destroy) destroyChain;
  decltype(&gravel::presenter::expect) expect;
  decltype(&gravel::presenter::fenceStatus) fenceStatus;
  decltype(&gravel::presenter::waitFences) waitFences;
  decltype(&gravel::presenter::forgetFences) forgetFences;
  decltype(&gravel::presenter::owns) owns;
  decltype(&gravel::presenter::withoutInterface) withoutInterface;
  decltype(&gravel::latency::enable) antiLag;
  decltype(&gravel::latency::sampleInput) sampleInput;
  decltype(&gravel::latency::beforePresent) beforePresent;
  decltype(&gravel::occlusion::cortao) cortao;
  const gravel::rays::Functions* rays;
};
inline constexpr uint32_t librarySize = sizeof(Library) + sizeof(rays::Functions);
}  // namespace gravel
extern "C" GRAVEL_API const gravel::Library gravelLibrary;
