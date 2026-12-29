#version 460
#extension GL_EXT_buffer_reference : require

// Stores each triangle as UE's own vertex shader made it and draws nothing. The pipeline does not discard at the
// rasteriser, because binding one that does would lose the stencil reference that UE has set.
layout(triangles) in;
layout(points, max_vertices = 1) out;
in gl_PerVertex { vec4 gl_Position; } gl_in[];
layout(buffer_reference, std430, buffer_reference_align = 4) writeonly buffer Floats { float at[]; };
layout(push_constant) uniform Push { Floats triangles; };

void main() {
    bool good = true;
    for (int i = 0; i < 3; ++i)
        // As integers, because a compiler may assume that floats are numbers. The limit is 100 km.
        good = good && all(lessThan(floatBitsToUint(gl_in[i].gl_Position) & 0x7fffffffu, uvec4(floatBitsToUint(1e7))));
    for (int i = 0; i < 3; ++i) {
        const uint at = 9u * gl_PrimitiveIDIn + 3u * i;
        const vec3 corner = good ? gl_in[i].gl_Position.xyw : uintBitsToFloat(uvec3(0x7fc00000u)); // The builder drops it.
        triangles.at[at] = corner.x;
        triangles.at[at + 1u] = corner.y;
        triangles.at[at + 2u] = corner.z;
    }
}
