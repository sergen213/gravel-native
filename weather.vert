#version 450
// A strip over the whole target at depth zero, the far plane of UE's reversed depth. V = 0 is clip Y = +1.
layout(location = 1) out vec2 uv;

void main() {
    uv = vec2(gl_VertexIndex < 2, gl_VertexIndex % 2 == 0);
    gl_Position = vec4(2.0*uv.x - 1.0, 1.0 - 2.0*uv.y, 0.0, 1.0);
}
