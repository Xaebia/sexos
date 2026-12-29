#version 460
// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
// Vertices pulled from a buffer: position, color, texture place.
layout(std430, binding = 0) readonly buffer Vertices { float v[]; };
layout(push_constant) uniform Push { mat4 view; uint base; };
layout(location = 0) out vec3 color;
layout(location = 1) out vec2 place;
layout(location = 2) flat out uint number;
void main() {
    uint at = (base + gl_VertexIndex) * 9u;
    gl_Position = view * vec4(v[at], v[at + 1], v[at + 2], v[at + 3]);
    color = vec3(v[at + 4], v[at + 5], v[at + 6]);
    place = vec2(v[at + 7], v[at + 8]);
    number = gl_VertexIndex / 3 + gl_InstanceIndex * 16;
}
