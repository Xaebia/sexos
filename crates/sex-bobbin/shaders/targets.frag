#version 460
// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
// Several colors of different kinds at locations with a gap between them, a depth after
// them, and two places where the shader ends.
layout(location = 0) in vec3 color;
layout(location = 0) out vec4 shade;
layout(location = 2) out uvec2 numbers;
layout(location = 3) out float height;
void main() {
    uvec2 at = uvec2(gl_FragCoord.xy);
    shade = vec4(vec2(at) / 255.0, color.z / 4.0, 0.25);
    if (((at.x ^ at.y) & 1u) == 1u) {
        numbers = uvec2(at.x * at.y, ~at.x);
        height = -float(at.y);
        gl_FragDepth = 0.25;
        return;
    }
    numbers = at.yx;
    height = float(at.x) * 0.5;
    gl_FragDepth = 0.75;
}
