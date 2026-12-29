#include "weather.hpp"
#include <cstring>

extern "C" bool loadWeather(const char* data, size_t size) {
  return weather::sequence(data, size);
}

extern "C" bool readWeather(float time, double seconds, float* values) {
  constexpr size_t checked = 32 * sizeof(float); // camera to light
  WeatherPush push;
  std::memcpy(&push, values, checked);
  if (!weather::sample(time, seconds, push)) return false;
  std::memcpy(values, &push, checked);
  return true;
}
