#version 460
// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
// Test only: a triangle over the lower left half, made of nothing but the vertex index.
void main() {
    gl_Position = vec4(gl_VertexIndex == 1 ? 1.0 : -1.0, gl_VertexIndex == 2 ? -1.0 : 1.0, 0.5, 1.0);
}
