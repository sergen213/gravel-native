#extension GL_EXT_ray_query : require
#extension GL_EXT_samplerless_texture_functions : require
#extension GL_EXT_control_flow_attributes : require

// Contact shadows of the sun: a short ray from the surface towards it. Only solid objects are in the ray scene.
// The reads stay inside for the same reasons as in rays_occlusion.glsl. `halves` has an entry for each half pixel,
// `pixels` one for each full pixel of the rendered part, and both are only used through indexOf() and full().
const float reach = 200.0;                         // UE's shadow map has what is further away from the caster.
const float fades = 10000.0, farthest = 15000.0;   // From the camera. Behind that the shadow is a few pixels long.
layout(push_constant) uniform Push {
    ivec2 origin, size;
    vec4 toSun; // In the world, length 1.
};
layout(set = 0, binding = 0) uniform texture2D depths;
layout(set = 0, binding = 1) uniform texture2D mask;
layout(set = 0, binding = 2) uniform accelerationStructureEXT scene;
layout(set = 0, binding = 3, std430) readonly buffer Now { vec4 now[59]; };
layout(set = 0, binding = 4, std430) buffer Halves { uvec2 halves[]; }; // Distance, how much of the sun arrives.
layout(set = 0, binding = 5, std430) writeonly buffer Pixels { uint pixels[]; };
#include "rays_screen.glsl"

// How much of the sun arrives at a full pixel, at distance z.
float sunAt(Lens lens, ivec2 q, float z) {
    if (!(z < farthest)) return 1.0;
    const vec3 position = placeAt(lens, vec2(q)) * z, side = sideAt(lens, q, position, z);
    // A face that looks away from the sun is dark already, or it is lit as part of something round. Rays from it would
    // show the edges of the triangles.
    if (!(dot(side, toSun.xyz) > 0.03)) return 1.0;
    const bool sound = dot(position, position) < 1e12 && dot(side, side) < 4.0;
    // As in rays_trace.comp, the hardware's way through the structures is the one read that no shader can check.
    rayQueryEXT ray;
    rayQueryInitializeEXT(ray, scene, gl_RayFlagsOpaqueEXT, 0xffu, sound ? position + side * (0.3 + 0.001 * z) : vec3(0.0), 0.0,
                          toSun.xyz, sound ? reach : 0.0);
    while (rayQueryProceedEXT(ray)) {}
    if (rayQueryGetIntersectionTypeEXT(ray, true) == gl_RayQueryCommittedIntersectionNoneEXT) return 1.0;
    // No line where the ray ends.
    const float shadow = 1.0 - smoothstep(0.5, 1.0, rayQueryGetIntersectionTEXT(ray, true) / reach);
    return 1.0 - shadow * (1.0 - smoothstep(fades, farthest, z));
}
