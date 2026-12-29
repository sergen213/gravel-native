 #version 450
 // Desktop Vulkan, linear HDR. Distances are km, +Z is up.
// Reject terrain before marching the sky. Tables and rain have no depth test.
layout(early_fragment_tests) in;
layout(location = 1) in vec2 uv;
layout(location = 0) out vec4 color;
layout(push_constant, std430) uniform Constants {
    vec4 right, up, forward; // w: output mode, cloud space X (seconds in mode 5), cloud space Y
    vec4 sun;                // direction, rain
    uvec2 air;               // Rayleigh per km, haze asymmetry
    uvec2 haze;              // Mie per km, effective depth km
    uvec2 light;             // sunlight in the air, cloud extinction per km
    uvec2 glow;              // isotropic light, cloud response to it
    uvec2 cloud;             // coverage, base km, thickness km, cells per km
    uvec2 tint;              // sunlight on clouds, noise persistence
    uvec2 shade;             // cloud response to direct and indirect light, asymmetry, solar disk limit
    uvec2 veil;              // light and overhead opacity of the high 2D clouds
} w;

const float earth = 6371.0;
const float farKm = 256.0;
const float inv4Pi = 0.07957747;
const vec3 night = vec3(0.0006, 0.0011, 0.0022);

vec4 half4(uvec2 bits) {
    return vec4(unpackHalf2x16(bits.x), unpackHalf2x16(bits.y));
}

vec4 air = half4(w.air);
vec4 haze = half4(w.haze);
vec4 light = half4(w.light);
vec4 glow = half4(w.glow);
vec4 cloud = half4(w.cloud);
vec4 tint = half4(w.tint);
vec4 shade = half4(w.shade);
vec4 veil = half4(w.veil);
float pixel; // angle covered by one pixel

float phaseHG(float mu, float g) {
    // Authored asymmetry can reach 1. Bound the peak so it doesn't swamp bloom.
    g = min(g, 0.95);
    float d = 1.0 + g*g - 2.0*g*mu;
    return min(inv4Pi * (1.0 - g*g) * inversesqrt(d) / d, 1.0);
}

// Exponential molecular and aerosol columns. Match the finite tangent column
// sqrt(pi * R * H / 2) at the horizon instead of dividing by zero elevation.
vec2 columns(float elevation, float km) {
    vec2 scale = vec2(8.0, haze.w);
    float z = max(elevation, 0.0);
    vec2 path = scale * inversesqrt(z*z + (0.63662 / earth) * scale);
    return path * (1.0 - exp(-km / path));
}

struct Atmosphere {
    vec3 loss;
    vec3 inscatter;
};

Atmosphere atmosphere(vec3 ray, float km) {
    vec2 path = columns(ray.z, km);
    vec3 molecular = path.x * air.rgb;
    vec3 aerosol = path.y * haze.rgb;
    vec3 tau = molecular + aerosol;
    float mu = dot(ray, w.sun.xyz);
    float rayleigh = 0.75 * inv4Pi * (1.0 + mu*mu);
    vec3 phase = (molecular * rayleigh + aerosol * phaseHG(mu, air.w)) / max(tau, vec3(1e-7));
    vec3 loss = exp(-tau);
    return Atmosphere(loss, (1.0 - loss) * (light.rgb * phase + glow.rgb));
}

// Hash the four XY corners together. Integer lattice coordinates keep the
// field stationary in world space, including across negative coordinates.
uvec4 hash4(uvec4 x) {
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    return x ^ (x >> 16);
}

float valueNoise(vec3 p) {
    const uvec3 stride = uvec3(0x9e3779b9u, 0x85ebca6bu, 0xc2b2ae35u);
    uvec3 cell = uvec3(ivec3(floor(p))) * stride;
    uvec4 corners = (cell.x + cell.y + cell.z) + uvec4(0u, stride.x, stride.y, stride.x + stride.y);
    vec3 f = fract(p);
    f = f*f * (3.0 - 2.0*f);
    vec4 v = mix(vec4(hash4(corners)), vec4(hash4(corners + stride.z)), f.z);
    vec2 row = mix(v.xz, v.yw, f.x);
    return mix(row.x, row.y, f.y) * (1.0 / 4294967296.0);
}

// Footprint: noise cells crossed by one pixel.
float density(vec3 p, float footprint) {
    float h = p.z; // fractional layer height
    float profile = smoothstep(0.0, 0.18, h) * (1.0 - smoothstep(0.45, 1.0, h));
    if (profile <= 0.0) return 0.0;
    float a = 0.35 * tint.w;
    vec3 q = p + vec3(7.23, 3.17, 2.41);
    // Rotate successive octaves to break up the lattice along the horizon.
    q.xy = mat2(0.8, 0.6, -0.6, 0.8) * q.xy;
    // Clouds near the horizon squeeze many cells into a pixel. Fade those octaves to
    // their mean and soften the edge by the variation they lose, or they shimmer.
    vec3 seen = 1.0 - smoothstep(0.4, 1.2, footprint * vec3(1.0, 2.43, 6.64));
    vec3 weight = vec3(1.0, a, a*a) / (1.0 + a + a*a);
    float lost = 0.32 * length(weight * (1.0 - seen));
    // Clouds narrow toward the top.
    float bias = 0.76 * cloud.x - 0.86 - 0.25 * (1.0 - profile) - 0.4 * (h - 0.3);
    float field = weight.x * mix(0.5, valueNoise(q), seen.x);
    // Clear even if the finer octaves peak.
    if (field + weight.y + weight.z + bias <= -lost) return 0.0;
    q = vec3(q.x + q.y, q.y - q.x, q.z * 1.4) * 1.72;
    field += weight.y * mix(0.5, valueNoise(q), seen.y);
    field += weight.z * (seen.z > 0.0 ? mix(0.5, valueNoise(q.yzx * 2.73), seen.z) : 0.5);
    return profile * smoothstep(-lost, 0.32 + lost, field + bias);
}

float footprint(float km, float elevation) {
    return cloud.w * km * pixel / max(elevation + km / earth, 1e-3);
}

// Positive intersection with a concentric shell, rationalized for zenith rays.
float shell(float z, float altitude) {
    float b = earth * z;
    float c = altitude * (2.0 * earth + altitude);
    return c / max(sqrt(b*b + c) + b, 1e-7);
}

// Five fixed strata, no per-frame jitter. Return the optically weighted
// position of the visible cloud for one additional light-side density tap.
float clouds(vec3 ray, vec2 origin, out vec3 center, out float distanceKm) {
    float base = cloud.y;
    float top = base + cloud.z;
    if (ray.z <= 0.0 || top <= 0.0 || cloud.x <= 0.0 || light.w <= 0.0)
        return 1.0;
    float start = shell(ray.z, max(0.0, base));
    float stepKm = (min(shell(ray.z, top), farKm) - start) / 5.0;
    if (stepKm <= 0.0) return 1.0;

    float transmission = 1.0;
    vec4 moment = vec4(0.0);
    float extinction = light.w * stepKm;
    for (int i = 0; i < 5; ++i) {
        float t = start + (float(i) + 0.5) * stepKm;
        float height = t * (ray.z + t * (1.0 - ray.z*ray.z) / (2.0 * earth));
        vec3 p = vec3((origin + ray.xy*t) * cloud.w, (height - base) / cloud.z);
        float next = transmission * exp(-extinction * density(p, footprint(t, ray.z)));
        moment += (transmission - next) * vec4(p, t);
        transmission = next;
        // Even 1e-5 transmission is visible against the HDR solar disk.
        if (transmission < 1e-8) break;
    }
    if (transmission == 1.0) return 1.0;
    moment /= 1.0 - transmission;
    center = moment.xyz;
    distanceKm = moment.w;
    return mix(1.0, transmission, smoothstep(0.0, 0.005, ray.z));
}

float stars(vec3 ray) {
    // Upper hemisphere octahedral projection. Filter subpixel stars in angle space.
    vec2 p = 118.0 * ray.xy / dot(abs(ray), vec3(1.0));
    uvec2 cell = uvec2(ivec2(floor(p)));
    uint bits = hash4(uvec4(cell.x * 0x9e3779b9u + cell.y)).x;
    vec2 offset = vec2(bits & 255u, (bits >> 8) & 255u) / 510.0 + 0.25;
    vec2 d = fract(p) - offset;
    float area = max(0.0025, 0.25 * dot(fwidth(p), fwidth(p)));
    float flux = smoothstep(0.974, 1.0, float(bits >> 16) / 65535.0);
    return flux * (0.00012 / area) * exp(-dot(d,d) / area) * smoothstep(0.0, 0.1, ray.z);
}

// Fixed angular cells around the fall axis, not one emitter per screen tile.
// Move the lattice before hashing so a drop keeps its shape throughout its fall.
float rainLayer(vec3 ray, vec2 drift, vec2 cells, float speed) {
    vec2 across = ray.xy + drift * ray.z;
    float azimuth = across.y / max(abs(across.x) + abs(across.y), 1e-5);
    if (across.x < 0.0) azimuth = 2.0 - azimuth;
    float down = dot(ray, normalize(vec3(drift, -1.0)));
    vec2 p = vec2(azimuth, down - w.up.w * speed) * cells;
    uvec2 cell = uvec2(ivec2(floor(p)));
    uint bits = hash4(uvec4(cell.x * 0x9e3779b9u + cell.y)).x;
    vec4 jitter = vec4((uvec4(bits) >> uvec4(0, 8, 16, 24)) & 255u) / 255.0;
    vec2 d = abs(fract(p) - (0.22 + 0.56 * jitter.xy));

    // Widen subpixel streaks without increasing their integrated brightness.
    float width = clamp(1.25 * fwidth(p.x), 0.065, 0.21);
    float streak = (1.0 - smoothstep(0.0, width, d.x)) * (0.065 / width);
    streak *= 1.0 - smoothstep(0.04, 0.14 + 0.07 * jitter.z, d.y);
    float amount = 0.55 * w.sun.w;
    return streak * smoothstep(jitter.w, jitter.w + 0.12, amount + 0.12)
         * (1.0 - smoothstep(0.90, 0.99, abs(down)));
}

vec4 precipitation(vec3 ray) {
    float fine = rainLayer(ray, vec2(0.12, 0.06), vec2(64.0, 9.0), 0.84);
    float closeDrops = rainLayer(ray, vec2(0.16, 0.09), vec2(33.0, 5.0), 1.65);
    float coverage = w.sun.w * (0.14 * fine + 0.21 * closeDrops);
    // Both layers need derivatives. Only skip exact zero-alpha blends after them.
    if (coverage == 0.0) discard;
    float glint = smoothstep(0.4, 1.0, dot(ray, w.sun.xyz));
    return vec4(glow.rgb + min(light.rgb, vec3(6.0)) * (0.08 + 0.05 * glint), coverage);
}

void main() {
    int mode = int(w.right.w);
    vec3 sun = w.sun.xyz;
    float rain = w.sun.w;
    vec3 ray = normalize(w.forward.xyz + w.right.xyz * (2.0*uv.x - 1.0) + w.up.xyz * (1.0 - 2.0*uv.y));
    pixel = length(dFdy(ray));
    if (mode == 5) {
        color = precipitation(ray);
        return;
    }
    vec2 origin = vec2(w.up.w, w.forward.w);
    vec3 center;
    float distanceKm;
    if (mode == 3 || mode == 4) {
        // Visibility follows the camera; shadow is a 64 km ground square, +U/+V = +X/+Y.
        if (mode == 4) {
            origin += (uv - 0.5) * 64.0;
            ray = sun;
            pixel = 0.0;
        }
        color = vec4(clouds(ray, origin, center, distanceKm));
        return;
    }

    if (mode == 1 || mode == 2) {
        // U is the square root of distance and V the sine of elevation, from -1 up,
        // as in sky.fxo's fade_3d_to_2d. They don't depend on camera yaw.
        float z = 2.0 * uv.y - 1.0;
        Atmosphere sky = atmosphere(vec3(sqrt(max(0.0, 1.0 - z*z)), 0.0, z), farKm * uv.x*uv.x);
        color = vec4(mode == 1 ? sky.loss : sky.inscatter, 1.0);
        return;
    }

    Atmosphere sky = atmosphere(ray, farKm);
    float daylight = smoothstep(-0.16, 0.04, sun.z);
    const float radius = 0.00465; // solar angular radius in radians
    float disk = 1.0 - smoothstep(radius - 0.5*pixel, radius + 0.5*pixel, length(ray - sun));
    // Rescaled solar radiance always exceeds the limit.
    vec3 space = vec3(min(shade.w, 64000.0) * disk * smoothstep(-0.5*pixel, 0.5*pixel, ray.z) * (1.0 - rain));
    if (daylight < 1.0) space += stars(ray) * (1.0 - daylight);
    vec3 radiance = sky.inscatter + sky.loss * space;
    // The 2D layer spans over 1000 km, so it reads as an even veil that thickens toward
    // the horizon. 0.005 = 2 * 15 km / earth keeps its slant path finite.
    float veiled = 1.0 - exp(-veil.w * inversesqrt(ray.z*ray.z + 0.005));
    radiance = mix(radiance, veil.rgb, veiled * smoothstep(-0.02, 0.02, ray.z));

    float visibility = clouds(ray, origin, center, distanceKm);
    if (visibility < 1.0) {
        // Mirrors clouds.fxo: sunlight * (direct * phase + indirect) + skylight * ambient.
        float lightStep = cloud.z * 0.22;
        vec3 offset = sun * vec3(vec2(lightStep * cloud.w), 0.22);
        float depth = light.w * lightStep * density(center + offset, footprint(distanceKm, ray.z));
        float indirect = shade.y * inv4Pi * (0.4 + 0.5 * exp(-0.25 * depth)) * (0.7 + 0.6 * center.z);
        float direct = shade.x * phaseHG(dot(ray, sun), shade.z) * exp(-depth);
        float overhead = exp(-0.1 * light.w * cloud.z * clamp(1.0 - center.z, 0.0, 1.0));
        vec3 lit = tint.rgb * (direct + indirect) + glow.rgb * glow.w * overhead + night;
        Atmosphere front = atmosphere(ray, distanceKm);
        radiance = mix(front.inscatter + front.loss * lit, radiance, visibility);
    }
    color = vec4(radiance, 1.0);
}
