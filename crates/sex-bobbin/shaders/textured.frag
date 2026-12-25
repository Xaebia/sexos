#version 460
// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
// Textures at the level the pixel asks for, with and without a bias, and derivatives.
layout(binding = 0) uniform sampler2D plane;
layout(binding = 1) uniform samplerCube sky;
layout(location = 0) in vec2 place;
layout(location = 1) noperspective in vec3 way;
layout(location = 0) out vec4 result;
void main() {
    vec4 c = texture(plane, place) + texture(plane, place, -1.5) + textureOffset(plane, place, ivec2(1, -2));
    c.xy += dFdx(place) + dFdyFine(place) * 2.0;
    c.z += fwidth(way.x);
    result = c * texture(sky, normalize(way));
    if (!gl_FrontFacing) gl_FragDepth = 0.25; else gl_FragDepth = gl_FragCoord.z;
}
