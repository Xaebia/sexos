#version 460
// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
// Test only: tiny.vert with a smooth and a flat output.
layout(location = 0) out vec4 color;
layout(location = 1) flat out uint number;
void main() {
    gl_Position = vec4(gl_VertexIndex == 1 ? 1.0 : -1.0, gl_VertexIndex == 2 ? -1.0 : 1.0, 0.5, 1.0);
    color = gl_Position;
    number = gl_InstanceIndex + 1;
}
