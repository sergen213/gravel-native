#version 460
layout(location = 0) in vec3 place;
layout(location = 0) out vec4 color[5];
layout(set = 3, binding = 0) uniform Material { vec4 tint; };
void main() {
    for (int i = 0; i < 5; ++i) color[i] = tint;
    const vec3 normal = normalize(cross(dFdx(place), dFdy(place))); // UE's second target holds it, in the world.
    color[1] = vec4((dot(normal, place) > 0.0 ? -normal : normal) * 0.5 + 0.5, 1.0);
}
