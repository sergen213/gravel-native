#extension GL_EXT_samplerless_texture_functions : require
#extension GL_EXT_control_flow_attributes : require

// Ambient occlusion from rays: one short ray for every second pixel in both directions, collected over time and over the
// surface around it. Half pixel p is full pixel 2 * p. Everything is in centimetres.
const float reach = 200.0;  // UE's own default radius. An occluder counts less the further away it is.
const float mostFrames = 24.0;
const float farthest = 40000.0; // Behind that the reach is smaller than a few pixels, and UE's own occlusion stays.

// What these shaders read, and why nothing can lie outside:
// - The cameras have a fixed size and are only read at fixed rows, up to the last of 59.
// - The other buffers have one entry for each half pixel. Every index comes from indexOf(), which moves a wrong pixel to
//   the border first, also one that came from a number that is not finite. The descriptors have the same length.
// - UE's images are read at origin + a pixel from full(), which stays below `size`. occlusion() refuses a rendered part
//   that is not inside all three images, and reads them through views of its own: level 0 of the format that the image
//   was created with, and of depth and stencil only the depth.
// - The one read without a length that the shader could check is the way of a ray through the structures, in rays_trace.comp
//   and rays_fill.comp. See rays_trace.comp.
layout(push_constant) uniform Push {
    ivec2 origin, size; // The rendered part of UE's images.
    uint frame, known;  // Known: the frame before belongs to this one.
};
layout(set = 0, binding = 0) uniform texture2D depths;
layout(set = 0, binding = 1) uniform texture2D normals;
layout(set = 0, binding = 3, r8) uniform image2D target; // Holds what UE has finished.
layout(set = 0, binding = 4, std430) readonly buffer Now { vec4 now[59]; };       // UE's View block of this frame,
layout(set = 0, binding = 5, std430) readonly buffer Before { vec4 before[59]; }; // and of the frame before.
layout(set = 0, binding = 6, std430) buffer Guides { uvec2 guides[]; };           // Distance, normal. Or 0 and the
// distance of something that the ray scene does not have, 0 for the sky.
layout(set = 0, binding = 7, std430) readonly buffer OldGuides { uvec2 oldGuides[]; };
layout(set = 0, binding = 8, std430) buffer Rays { uint rays[]; };
layout(set = 0, binding = 9, std430) buffer Settled { uint settled[]; };
layout(set = 0, binding = 10, std430) readonly buffer OldSettled { uint oldSettled[]; };

#include "rays_screen.glsl"
Lens lensBefore() { return lensOf(before[12].xyz, before[13].xyz, before[14].xyz, vec2(before[24].x, before[25].y), before[26].xy); }

uint packNormal(vec3 n) {
    n /= abs(n.x) + abs(n.y) + abs(n.z);
    if (n.z < 0.0) n.xy = (1.0 - abs(n.yx)) * mix(vec2(-1.0), vec2(1.0), greaterThanEqual(n.xy, vec2(0.0)));
    return packSnorm2x16(n.xy);
}
vec3 unpackNormal(uint bits) {
    const vec2 o = unpackSnorm2x16(bits);
    vec3 n = vec3(o, 1.0 - abs(o.x) - abs(o.y));
    if (n.z < 0.0) n.xy = (1.0 - abs(n.yx)) * mix(vec2(-1.0), vec2(1.0), greaterThanEqual(n.xy, vec2(0.0)));
    return normalize(n);
}
// Visibility, and the number of frames in it.
uint packValue(float visibility, float frames) { return packUnorm2x16(vec2(visibility, frames / 255.0)); }
vec2 unpackValue(uint bits) { return unpackUnorm2x16(bits) * vec2(1.0, 255.0); }
