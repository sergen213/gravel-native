#version 460
#extension GL_GOOGLE_include_directive : require
#include "rays_check.glsl"
out gl_PerVertex { vec4 gl_Position; };
layout(location = 0) out vec3 place;
layout(location = 0) in vec3 position; // At offset 8 of a wider stream.
layout(location = 3) in uvec4 bones;
layout(location = 4) in vec4 weights;
layout(set = 0, binding = 0) uniform Globals { vec4 matrices[8]; }; // Two bones of three rows.
layout(set = 0, binding = 1) uniform View { vec4 view[59]; };
layout(set = 0, binding = 2) uniform Primitive { vec4 primitive[15]; };
void main() {
    vec3 skinned = vec3(0.0);
    for (int i = 0; i < 2; ++i) {
        const uint at = 3u * bones[i];
        skinned += weights[i] * vec3(dot(matrices[at], vec4(position, 1.0)), dot(matrices[at + 1u], vec4(position, 1.0)),
                                     dot(matrices[at + 2u], vec4(position, 1.0)));
    }
    const vec3 turned = skinned.x * primitive[0].xyz + skinned.y * primitive[1].xyz + skinned.z * primitive[2].xyz;
    place = turned + (primitive[3].xyz + view[58].xyz);
    gl_Position = project(place, view);
}
