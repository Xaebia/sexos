#version 460
// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
// The middle of every two by two texels: with a linear sampler, a pixel's four samples in
// equal parts.
layout(binding = 0) uniform sampler2D samples;
layout(location = 0) out vec4 result;
void main() {
    result = textureLod(samples, gl_FragCoord.xy * 2.0 / vec2(textureSize(samples, 0)), 0.0);
}
