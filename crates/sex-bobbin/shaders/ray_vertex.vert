#version 460
// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
// The picture made of rays, each pixel's by the vertex shader of the square over it.
#extension GL_EXT_ray_query : require
#extension GL_GOOGLE_include_directive : require
layout(set = 0, binding = 0) uniform accelerationStructureEXT scene;
#include "ray_picture.glsl"
layout(location = 0) flat out vec4 seen;
void main() {
    uint n = gl_VertexIndex / 6, k = gl_VertexIndex % 6;
    vec2 corner = vec2(k == 2 || k == 3 || k == 5, k == 1 || k >= 4);
    uvec2 at = uvec2(n % across, n / across);
    gl_Position = vec4((vec2(at) + corner) * 2.0 / float(across) - 1.0, 0.5, 1.0);
    seen = look(at, uvec2(across));
}
