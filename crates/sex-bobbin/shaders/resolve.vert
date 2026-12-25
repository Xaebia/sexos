#version 460
// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
// One triangle over the whole target, from nothing but its number.
void main() {
    gl_Position = vec4(gl_VertexIndex == 1 ? 3.0 : -1.0, gl_VertexIndex == 2 ? 3.0 : -1.0, 0.0, 1.0);
}
