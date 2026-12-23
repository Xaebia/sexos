#version 460
// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
// Test only: a smooth input.
layout(location = 0) in vec4 color;
layout(location = 0) out vec4 result;
void main() { result = color * color + 0.25; }
