#version 460
// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
// An image at the level the pixel asks for; the second instance darkens it by blending.
layout(binding = 1) uniform sampler2D picture;
layout(location = 1) in vec2 place;
layout(location = 2) flat in uint number;
layout(location = 0) out vec4 result;
void main() {
    vec3 c = texture(picture, place).rgb;
    result = number < 16u ? vec4(c, 1.0) : vec4(0.0, 0.0, 0.0, 0.5);
}
