#version 450
// Small stand-ins for UE's shaders. KIND only makes their SPIR-V, and with it their hash, different.
#ifdef VERTEX
void main() { gl_Position = vec4(vec2(gl_VertexIndex & 1, gl_VertexIndex >> 1) * 4 - 1, KIND * 0.01, 1); }
#else
layout(location = 0) out vec4 color;
void main() { color = COLOR; }
#endif
