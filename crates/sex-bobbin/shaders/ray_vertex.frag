#version 460
// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
// A color from the vertex shader, as it is.
layout(location = 0) flat in vec4 seen;
layout(location = 0) out vec4 color;
void main() { color = seen; }
