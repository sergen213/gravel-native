#include "weather.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <string_view>
#include <vector>

// Steam's older x86-64 runtimes lack the new glibc 2.43 default version.
#if defined(__GLIBC__) && defined(__x86_64__)
__asm__(".symver remainder,remainder@GLIBC_2.2.5");
#endif

namespace weather {
namespace {
using Text = std::string_view;

struct Sky {
  float time, azimuth, elevation, moonAzimuth, moonElevation;
  float mie[3], hazeBase, hazeScale, asymmetry;
};
struct Cloud {
  float time, cover, base, height, width, extinction, precipitation, persistence;
  float x, y, vx, vy; // metres, metres per second
  float shade[4];     // direct, indirect, ambient, asymmetry
};
struct Timeline {
  float rayleigh[3], irradiance[3], brightness;
  Location location;
  std::vector<Sky> sky;
  std::vector<Cloud> clouds, veils; // 3D layer, high 2D layer
};
Timeline active;

struct InvalidSequence {};
void require(bool valid) {
  if (!valid) throw InvalidSequence{};
}

// SequenceText is newline-delimited, without commas between members or outer braces.
// Only the current object's fields refer to the caller's bytes.
struct Field {
  Text name;
  float values[4];

  void parse(Text value) {
    require(value.size() >= 2 && value.front() == '"' && value.back() == '"');
    value = value.substr(1, value.size() - 2);
    if (name == "SunTexture" || name == "MoonTexture" || name == "BackgroundTexture") {
      require(value.find_first_of("\"\\") == Text::npos);
      return;
    }
    if (name == "DayLoop" || name == "ExplicitOffsets" || name == "OverrideWind" ||
        name == "Visible" || name == "Wrap" || name == "LinkKeyframeTimeAndDaytime" ||
        name == "AutoMie" || name == "StoreAsColours" || name == "automaticSunPosition" ||
        name == "automaticMoonPosition" || name == "precipitationRegion.lockToClouds" ||
        name == "precipitationRegion.regional") {
      require(value == "true" || value == "false");
      return;
    }
    int count = 1;
    if (name == "Rayleigh" || name == "SunIrradiance" || name == "MoonColour" ||
        name == "Zenith" || name == "Horizon") count = 3;
    if (name == "Mie" || name == "BaseOzone" || name == "ColourWavelengthsNm") count = 4;
    const char* p = value.data();
    const char* end = p + value.size();
    for (int i = 0; i < count; ++i) {
      if (i) require(p != end && *p++ == ',');
      while (p != end && *p == ' ') ++p;
      auto result = std::from_chars(p, end, values[i]);
      require(result.ec == std::errc{} && std::isfinite(values[i]));
      p = result.ptr;
    }
    require(p == end);
  }
};

struct Fields {
  // The largest installed object is a 43-member cloud key, including masks.
  Field fields[64];
  size_t count = 0;

  Field& add(Text name) {
    require(!name.empty() && count < 64);
    for (size_t i = 0; i < count; ++i) require(fields[i].name != name);
    fields[count].name = name;
    return fields[count++];
  }
  const float* get(Text name) const {
    for (size_t i = 0; i < count; ++i)
      if (fields[i].name == name) return fields[i].values;
    throw InvalidSequence{};
  }
  float operator[](Text name) const { return *get(name); }
};

struct Reader {
  Text input;
  Timeline& out;

  Text line() {
    size_t end = input.find('\n');
    Text row = input.substr(0, end);
    input.remove_prefix(row.size() + (end != Text::npos));
    while (!row.empty() && (row.front() == '\t' || row.front() == ' ')) row.remove_prefix(1);
    require(!row.empty());
    for (char c : row) require(c >= ' ' && c <= '~');
    return row;
  }

  static Text name(Text& row) {
    size_t end = row.find("\":", 1);
    require(row.front() == '"' && end != Text::npos);
    Text key = row.substr(1, end - 1);
    require(key.find_first_of("\"\\") == Text::npos);
    row.remove_prefix(end + 2);
    return key;
  }

  void object(Text group, Text list = {}) {
    Fields fields;
    bool cloud = group == "cloudKeyframer" || group == "cloud2DKeyframer";
    for (Text row = line(); row != "}"; row = line()) {
      Text key = name(row);
      Field& field = fields.add(key);
      if (key == "keyframes" || key == "storms" || key == "masks") {
        require(row.empty() && line() == "[");
        require((list.empty() && ((key == "keyframes" && group != "seaKeyframer") ||
                                  (key == "storms" && cloud))) ||
                (list == "keyframes" && group == "cloudKeyframer" && key == "masks"));
        for (Text item = line(); item != "]"; item = line()) {
          require(item == "{");
          object(group, key);
        }
      } else {
        require(!row.empty() && row.front() == ' ');
        field.parse(row.substr(1));
      }
    }
    require(fields.count != 0);
    if (list.empty()) {
      if (group != "seaKeyframer") fields.get("keyframes");
      if (group == "skyKeyframer") {
        std::copy_n(fields.get("Rayleigh"), 3, out.rayleigh);
        std::copy_n(fields.get("SunIrradiance"), 3, out.irradiance);
        for (int i = 0; i < 3; ++i) require(out.rayleigh[i] >= 0 && out.irradiance[i] >= 0);
        out.brightness = fields["BrightnessPower"];
        require(out.brightness > 0 && out.brightness <= 1);
        out.location = {fields["LatitudeRadians"], fields["LongitudeRadians"], fields["TimezoneHours"]};
      }
    } else if (list == "keyframes" && cloud) {
      float direction = fields["wind_direction"], speed = fields["wind_speed"];
      Cloud key{fields["time"], fields["cloudiness"], fields["cloud_base_km"],
                fields["cloud_height_km"], fields["cloud_width_km"], fields["extinction"],
                fields["precipitation"], fields["persistence"], fields["offsetx"], fields["offsety"],
                speed * std::sin(direction), speed * std::cos(direction),
                {fields["direct_light"], fields["indirect_light"], fields["ambient_light"], fields["light_asymmetry"]}};
      require(key.cover >= 0 && key.cover <= 1 && key.height > 0 && key.width > 0 &&
              key.extinction >= 0 && key.precipitation >= 0 && key.precipitation <= 1 &&
              key.persistence >= 0 && key.persistence <= 1 && speed >= 0);
      (group == "cloudKeyframer" ? out.clouds : out.veils).push_back(key);
    } else if (list == "keyframes") {
      Sky key{fields["time"], fields["SunAzimuth"], fields["SunElevation"], fields["MoonAzimuth"],
              fields["MoonElevation"], {}, fields["HazeBaseKm"], fields["HazeScaleKm"], fields["HazeEccentricity"]};
      std::copy_n(fields.get("Mie"), 3, key.mie);
      require(key.mie[0] >= 0 && key.mie[1] >= 0 && key.mie[2] >= 0 && key.hazeScale > 0 &&
              key.asymmetry >= 0 && key.asymmetry <= 1);
      out.sky.push_back(key);
    }
  }

  void read() {
    Fields groups;
    while (!input.empty()) {
      Text row = line();
      Text group = name(row);
      require(group == "skyKeyframer" || group == "cloudKeyframer" ||
              group == "cloud2DKeyframer" || group == "seaKeyframer");
      groups.add(group);
      require(row.empty() && line() == "{");
      object(group);
    }
    require(groups.count == 4 && !out.sky.empty() && !out.clouds.empty());
  }
};

double phase(double time) { return time - std::floor(time); }

template<class Key> struct Interval {
  const Key& a;
  const Key& b;
  double t;
};

template<class Key> Interval<Key> interval(const std::vector<Key>& keys, double time) {
  // Stable phase order + upper_bound makes the last key at a cut win at the cut.
  auto next = std::upper_bound(keys.begin(), keys.end(), time,
      [](double t, const Key& k) { return t < phase(k.time); });
  const Key& a = next == keys.begin() ? keys.back() : next[-1];
  const Key& b = next == keys.end() ? keys.front() : *next;
  double start = phase(a.time), end = phase(b.time);
  if (next == keys.begin()) start -= 1;
  if (next == keys.end()) end += 1;
  return {a, b, (time - start) / (end - start)};
}

double mix(double a, double b, double t) { return a + (b - a) * t; }

double turn(double a, double b, double t) {
  return a + t * std::remainder(b - a, 6.283185307179586);
}

// Optical depth of an exponential layer from sea level, in km. Matches weather.frag.
double column(double elevation, double scale) {
  double z = std::max(elevation, 0.0);
  double path = scale / std::sqrt(z*z + 0.63662 / 6371 * scale);
  return path * (1 - std::exp(-256 / path));
}
} // namespace

bool sequence(const char* text, size_t bytes) {
  active.sky.clear();
  active.clouds.clear();
  active.veils.clear();
  if (!text || !bytes) return false;
  try {
    Reader{{text, bytes}, active}.read();
  } catch (InvalidSequence&) {
    active.sky.clear();
    active.clouds.clear();
    active.veils.clear();
    return false;
  }
  // Keep the authored times, including keys beyond day one, on a repeating day.
  auto earlier = [](const auto& a, const auto& b) { return phase(a.time) < phase(b.time); };
  std::stable_sort(active.sky.begin(), active.sky.end(), earlier);
  std::stable_sort(active.clouds.begin(), active.clouds.end(), earlier);
  std::stable_sort(active.veils.begin(), active.veils.end(), earlier);
  return true;
}

bool sample(float time, double seconds, WeatherPush& push) {
  if (active.sky.empty() || !std::isfinite(time) || !std::isfinite(seconds)) return false;
  double day = phase(time);
  auto [a, b, t] = interval(active.clouds, day);
  double x = (mix(a.x, b.x, t) + seconds * mix(a.vx, b.vx, t)) / 1000;
  double y = (mix(a.y, b.y, t) + seconds * mix(a.vy, b.vy, t)) / 1000;
  if (std::abs(x) > std::numeric_limits<float>::max() || std::abs(y) > std::numeric_limits<float>::max())
    return false;

  auto [s, e, u] = interval(active.sky, day);
  auto direction = [](double azimuth, double elevation, float* out) {
    out[0] = std::cos(elevation) * std::sin(azimuth);
    out[1] = std::cos(elevation) * std::cos(azimuth);
    out[2] = std::sin(elevation);
  };
  direction(turn(s.azimuth, e.azimuth, u), mix(s.elevation, e.elevation, u), push.sun);
  direction(turn(s.moonAzimuth, e.moonAzimuth, u), mix(s.moonElevation, e.moonElevation, u), push.moon);
  std::copy_n(active.rayleigh, 3, push.air);
  std::copy_n(active.irradiance, 3, push.light);
  push.air[3] = mix(s.asymmetry, e.asymmetry, u);
  // The layer is uniform below its base. A base under sea level thins the whole column.
  double base = mix(s.hazeBase, e.hazeBase, u), scale = mix(s.hazeScale, e.hazeScale, u);
  for (int i = 0; i < 3; ++i) push.haze[i] = mix(s.mie[i], e.mie[i], u) * std::exp(std::min(base, 0.0) / scale);
  push.haze[3] = std::max(base, 0.0) + scale;
  push.brightness = active.brightness;
  push.light[3] = mix(a.extinction, b.extinction, t);
  push.cloud[0] = mix(a.cover, b.cover, t);
  push.cloud[1] = mix(a.base, b.base, t);
  push.cloud[2] = mix(a.height, b.height, t);
  push.cloud[3] = mix(a.width, b.width, t);
  push.wind[0] = x;
  push.wind[1] = y;
  push.wind[2] = mix(a.precipitation, b.precipitation, t);
  push.wind[3] = mix(a.persistence, b.persistence, t);
  for (int i = 0; i < 4; ++i) push.shade[i] = mix(a.shade[i], b.shade[i], t);
  push.veil[0] = push.veil[1] = 0;
  if (!active.veils.empty()) {
    auto [c, d, v] = interval(active.veils, day);
    push.veil[0] = mix(c.cover, d.cover, v);
    push.veil[1] = mix(c.shade[1], d.shade[1], v);
  }
  // Rain has its own low haze.
  const double wet = 0.055 * push.wind[2], dry = (push.haze[0] + push.haze[1] + push.haze[2]) / 3;
  if (wet > 0) push.haze[3] = (dry * push.haze[3] + wet * 1.2) / (dry + wet);
  for (int i = 0; i < 3; ++i) push.haze[i] += wet;
  return true;
}

bool bodies(float time, Bodies& out) {
  if (active.sky.empty() || !std::isfinite(time)) return false;
  auto [a, b, t] = interval(active.sky, phase(time));
  out = {{float(turn(a.azimuth, b.azimuth, t)), float(mix(a.elevation, b.elevation, t))},
         {float(turn(a.moonAzimuth, b.moonAzimuth, t)), float(mix(a.moonElevation, b.moonElevation, t))}};
  return true;
}

Location location() { return active.location; }

Light light(const WeatherPush& push) {
  constexpr double isotropic = 3 / (16 * 3.141592653589793);
  const double air = column(push.sun[2], 8), haze = column(push.sun[2], push.haze[3]);
  const double flatAir = column(0, 8), flatHaze = column(0, push.haze[3]);
  const double top = std::max(push.cloud[1] + push.cloud[2], 0.f);
  const double airAbove = air * std::exp(-top / 8), hazeAbove = haze * std::exp(-top / push.haze[3]);
  double mean = 0;
  Light out;
  for (int i = 0; i < 3; ++i) {
    const double rayleigh = push.air[i], mie = push.haze[i], sun = push.light[i];
    out.air[i] = sun * (1 - 0.75 * push.wind[2]) * std::exp(-0.3 * (air * rayleigh + haze * mie));
    out.cloud[i] = sun * std::exp(-airAbove * rayleigh - hazeAbove * mie);
    out.ground[i] = sun * std::exp(-air * rayleigh - haze * mie);
    out.glow[i] = out.air[i] * isotropic * (1 - std::exp(-flatAir * rayleigh - flatHaze * mie));
    out.veil[i] = sun * push.veil[1] * 0.6 / (4 * 3.141592653589793);
    mean += out.glow[i] / 3;
  }
  // trueSKY rescales radiance by brightness^(power - 1). Its brightness estimate isn't fully
  // recovered; twice the mean horizon glow matches the original renderer on Polynesia by day.
  const double scale = mean > 0 ? std::pow(2 * mean, push.brightness - 1) : 0;
  // The scale follows a sun on the horizon, so twilight still fades to night.
  const double t = std::clamp((push.sun[2] + 0.16) / 0.2, 0.0, 1.0), day = t*t * (3 - 2*t) * scale;
  constexpr float night[] = {0.0006f, 0.0011f, 0.0022f};
  for (int i = 0; i < 3; ++i) {
    out.air[i] *= day;
    out.cloud[i] *= day;
    out.veil[i] *= day;
    out.ground[i] = push.sun[2] > 0 ? out.ground[i] * day : 0;
    out.glow[i] = out.glow[i] * day + night[i];
  }
  return out;
}
} // namespace weather
