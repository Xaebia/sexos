#version 460
// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
// Everything a fragment shader gets: smooth and flat inputs, its own place, discard and
// an early return.
layout(location = 0) in vec3 color;
layout(location = 1) in vec2 place;
layout(location = 2) flat in uint number;
layout(location = 0) out vec4 result;
void main() {
    if (place.x * place.x + place.y * place.y > 1.0) {
        discard;
    }
    if (number == 1u) {
        result = vec4(fract(gl_FragCoord.xy * 0.125), gl_FragCoord.z, 1.0);
        return;
    }
    result = vec4(color, 1.0);
}
