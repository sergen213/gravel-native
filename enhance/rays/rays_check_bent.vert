#version 460
#extension GL_GOOGLE_include_directive : require
#include "rays_check.glsl"
out gl_PerVertex { vec4 gl_Position; };
layout(location = 0) out vec3 place;
// A static mesh whose material moves its vertices: one more uniform buffer.
layout(location = 0) in vec3 position;
layout(set = 0, binding = 0) uniform View { vec4 view[59]; };
layout(set = 0, binding = 1) uniform Primitive { vec4 primitive[15]; };
layout(set = 0, binding = 2) uniform Material { vec4 wind; };
void main() {
    const vec3 turned = position.x * primitive[0].xyz + position.y * primitive[1].xyz + position.z * primitive[2].xyz;
    place = turned + (primitive[3].xyz + view[58].xyz) + wind.xyz * sin(position.z * wind.w);
    gl_Position = project(place, view);
}
