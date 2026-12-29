#version 460
#extension GL_GOOGLE_include_directive : require
#include "rays_check.glsl"
out gl_PerVertex { vec4 gl_Position; };
layout(location = 0) out vec3 place;
layout(location = 0) in vec4 grid; // One packed stream. The height is not in it.
layout(set = 0, binding = 0) uniform Globals { vec4 globals[9]; };
layout(set = 0, binding = 1) uniform View { vec4 view[59]; };
void main() {
    const vec2 at = grid.xy * globals[0].xy + globals[0].zw;
    const float height = 60.0 * sin(at.x * 0.002) * cos(at.y * 0.003);
    place = vec3(at, height) + view[58].xyz;
    gl_Position = project(place, view);
}
