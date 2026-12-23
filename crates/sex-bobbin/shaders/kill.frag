#version 460
// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
// Test only: discard.
layout(location = 0) in vec4 color;
layout(location = 0) out vec4 result;
void main() { if (color.x * color.x > 0.5) discard; result = vec4(1.0); }
