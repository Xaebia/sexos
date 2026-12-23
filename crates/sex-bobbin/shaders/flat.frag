#version 460
// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
// Test only: a flat input.
layout(location = 1) flat in uint number;
layout(location = 0) out vec4 result;
void main() { result = vec4(float(number) * 0.5, 1.0, 0.0, 1.0); }
