#version 460
// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
// The picture made of rays, each pixel's by the fragment shader that draws it. Small
// triangles bring lanes that only help their neighbors: those must not disturb the rays.
#extension GL_EXT_ray_query : require
#extension GL_GOOGLE_include_directive : require
layout(set = 0, binding = 0) uniform accelerationStructureEXT scene;
#include "ray_picture.glsl"
layout(location = 0) out vec4 color;
void main() {
    color = look(uvec2(gl_FragCoord.xy), uvec2(right.w, up.w));
}
