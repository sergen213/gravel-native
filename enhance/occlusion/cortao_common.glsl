// CORTAO v1.0.3, Daniel Isheden (MIT). CMake embeds the upstream notice with the lookup table.
#extension GL_EXT_control_flow_attributes : enable
#extension GL_EXT_samplerless_texture_functions : require
#define CORTAO_GLSL 1
#define CORTAO_PERSPECTIVE_PROJECTION 1
#define CORTAO_PACKED_NORMAL_BITS 12
#define CORTAO_16_BIT 0

// Half resolution, except the last pass. Half pixel p is full pixel 2 * p.
layout(push_constant) uniform Frame {
    uint packedResolution, mipCount, seed;
    uint mipOffset[9];
    ivec2 origin, size; // The rendered part of UE's images.
};
layout(binding = 0, std140) uniform View { vec4 rows[28]; }; // Row vectors, v * M.
layout(binding = 1) uniform texture2D cameraDepth;
layout(binding = 2, std430) buffer Scratch { uint data[]; }; // Depth levels, raw visibility, filtered visibility.
layout(binding = 4) writeonly uniform image2D mask;
layout(binding = 5) uniform texture2D materialNormals;

ivec2 resolution() { return ivec2(packedResolution & 65535u, packedResolution >> 16u); }
uint rawAt(ivec2 p) { return mipOffset[mipCount] + uint(p.y * resolution().x + p.x); }
uint filteredAt(ivec2 p) { return rawAt(p) + uint(resolution().x * resolution().y); }

// From half-size UV to view space xy / distance, y up.
vec4 unproject() {
    vec2 scale = vec2(2, -2) / vec2(rows[24].x, rows[25].y);
    vec2 offset = (vec2(-1, 1) - rows[26].xy) / vec2(rows[24].x, rows[25].y);
    return vec4(scale * vec2(2 * resolution()) / vec2(size), offset - scale * 0.5 / vec2(size));
}
vec3 viewNormal(ivec2 p) {
    vec3 world = texelFetch(materialNormals, origin + 2 * p, 0).xyz * 2.0 - 1.0;
    vec3 n = mat3(rows[8].xyz, rows[9].xyz, rows[10].xyz) * world;
    n.z = -n.z; // UE looks down +Z, CORTAO down -Z.
    // Keep bump-mapped silhouettes on the visible side of the hemisphere.
    vec4 u = unproject();
    vec3 v = normalize(vec3((vec2(p) + 0.5) / vec2(resolution()) * u.xy + u.zw, -1.0));
    return normalize(n - v * max(0.0, dot(n, v) + 0.02));
}
