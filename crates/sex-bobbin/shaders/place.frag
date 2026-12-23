#version 460
// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
// Test only: the pixel's place.
layout(location = 0) out vec4 result;
void main() { result = vec4(fract(gl_FragCoord.xy * 0.125), gl_FragCoord.z, 1.0); }
