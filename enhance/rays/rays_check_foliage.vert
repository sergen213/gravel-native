#version 460
#extension GL_GOOGLE_include_directive : require
#include "rays_check.glsl"
out gl_PerVertex { vec4 gl_Position; };
layout(location = 0) out vec3 place;
layout(location = 0) in vec3 position;
layout(location = 8) in vec4 origin; // For each instance.
layout(set = 0, binding = 0) uniform Globals { vec4 globals[12]; };
layout(set = 0, binding = 1) uniform View { vec4 view[59]; };
layout(set = 0, binding = 2) uniform Primitive { vec4 primitive[10]; };
void main() {
    place = position + origin.xyz + view[58].xyz;
    gl_Position = project(place, view);
}
