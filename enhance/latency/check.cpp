#include "check.hpp"
#include "sotr/render.hpp"
#include "latency/hold.hpp"

#include <chrono>
#include <deque>
#include <mutex>
#include <semaphore>
#include <thread>
#include <utility>

// UE's game and RHI thread around the real driver, with this program between the module and the driver.
namespace {
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;
PFN_vkAntiLagUpdateAMD real;
std::mutex lock;
std::deque<uint64_t> sampled;  // Inputs whose present is still due.
unsigned inputs, presents, offs;
uint64_t lastInput;
bool on;

VKAPI_ATTR void VKAPI_CALL update(VkDevice device, const VkAntiLagDataAMD* data) {
  if (std::lock_guard guard(lock); data->mode == VK_ANTI_LAG_MODE_OFF_AMD) {
    check::require(on, "off only after on");
    on = false;
    ++offs;
    sampled.clear();
  } else if (const auto frame = data->pPresentationInfo->frameIndex;
             data->pPresentationInfo->stage == VK_ANTI_LAG_STAGE_INPUT_AMD) {
    check::require(frame > lastInput, "each input has a new number");
    lastInput = frame;
    on = true;
    ++inputs;
    sampled.push_back(frame);
  } else {
    check::require(on && !sampled.empty() && sampled.front() == frame, "a present carries the number of its own input");
    sampled.pop_front();
    ++presents;
  }
  real(device, data);
}

void present(VkQueue queue) {
  const VkSubmitInfo empty{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  check::require(gravel::submit(queue, 1, &empty, VK_NULL_HANDLE), "submit");
  gravel::latency::beforePresent();
  check::require(gravel::framePresented(queue), "framePresented");
}
}  // namespace

int main() {
  check::Gpu gpu;
  check::require(gpu.abilities.antiLag, "VK_AMD_anti_lag");
  real = std::exchange(vkAntiLagUpdateAMD, update);
  namespace latency = gravel::latency;

  latency::sampleInput();
  present(gpu.queue);
  check::require(!inputs && !presents && !offs, "no call while off");

  // Two finished frames on their way, as with UE's render and RHI threads, and the option changing all the time.
  latency::enable(true);
  constexpr int frames = 600;
  std::counting_semaphore<8> room(2), ready(0);
  std::thread game([&] {
    for (int i = 0; i < frames; ++i) {
      room.acquire();
      latency::sampleInput();
      std::this_thread::sleep_for(200us);
      ready.release();
    }
  });
  for (int i = 0; i < frames; ++i) {
    ready.acquire();
    if (i > 300 && i % 50 == 0) latency::enable(i / 50 % 2);
    present(gpu.queue);
    room.release();
    if (i == 299) check::require(inputs >= 300 && presents == 300 && !offs, "one input and one present each frame");
  }
  game.join();
  latency::enable(true);

  // A loading screen presents without input. The driver goes off once and comes back with the next input.
  latency::sampleInput();
  while (!sampled.empty()) present(gpu.queue);
  const auto before = offs;
  for (int i = 0; i < 20; ++i) present(gpu.queue);
  check::require(offs == before + 1 && !on, "pacing ends without inputs");
  latency::sampleInput();
  present(gpu.queue);
  check::require(on, "and starts again");

  // A game thread that never presents fills the queue and is not stopped by it.
  const auto filled = inputs;
  for (int i = 0; i < 20; ++i) latency::sampleInput();
  check::require(inputs == filled + 3, "three frames at most wait for their present");
  latency::enable(false);
  check::require(!on, "off at the end");

  // Frame generation at 100 frames a second: a free game is held to that rate, a slower one is not held at all.
  const auto run = [](std::chrono::nanoseconds work) {
    const auto start = Clock::now();
    for (int i = 0; i < 60; ++i) latency::sampleInput(), std::this_thread::sleep_for(work);
    return (Clock::now() - start) / 60;
  };
  sotr::holdFrames(10ms);
  latency::blocked(2500us);
  check::require(run(1ms) > 9500us, "held at the pace of the display");
  latency::blocked(8ms);
  check::require(run(1ms) > 10200us, "held longer while frames wait for their flip");
  run(20ms);
  const auto slow = run(15ms);
  check::require(slow > 15ms && slow < 15500us, "a slow game is not held");
  sotr::holdFrames({});
  check::require(run(1ms) < 2ms, "no hold without generation");
  present(gpu.queue);  // More than a second later: GRAVEL_LATENCY_LOG=1 prints its line.

  std::printf("latency: ok, %u inputs, %u presents, %u offs\n", inputs, presents, offs);
  return gpu.finish();
}
