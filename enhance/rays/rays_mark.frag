#version 460
#extension GL_EXT_buffer_reference : require

// Which kind of draw the picture shows here: the nearest one that left exactly this depth behind.
layout(early_fragment_tests) in;
layout(buffer_reference, std430, buffer_reference_align = 4) buffer Marks { uint at[]; };
layout(push_constant) uniform Push { Marks marks; uint width, kind; };

void main() {
    const uvec2 pixel = uvec2(gl_FragCoord.xy);
    if (pixel.x >= width || pixel.y >= 2160u) return;
    atomicMax(marks.at[pixel.y * width + pixel.x], floatBitsToUint(gl_FragCoord.z) & ~3u | kind);
}
