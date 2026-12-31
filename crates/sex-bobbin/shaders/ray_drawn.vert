#version 460
// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
// `across` x `across` squares, two triangles each, over the whole picture.
layout(push_constant) uniform Push { vec4 camera[4]; uint across; };
void main() {
    uint n = gl_VertexIndex / 6, k = gl_VertexIndex % 6;
    vec2 corner = vec2(k == 2 || k == 3 || k == 5, k == 1 || k >= 4);
    uvec2 at = uvec2(n % across, n / across);
    gl_Position = vec4((vec2(at) + corner) * 2.0 / float(across) - 1.0, 0.5, 1.0);
}
