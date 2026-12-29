#version 460
// Holes as in a masked material. A sample mask, since `discard` needs a feature here that the device does not get.
layout(location = 0) out vec4 color[5];
layout(set = 3, binding = 0) uniform Material { vec4 tint; };
void main() {
    gl_SampleMask[0] = fract(gl_FragCoord.x * 0.1) < 0.4 ? 0 : 1;
    for (int i = 0; i < 5; ++i) color[i] = tint;
}
