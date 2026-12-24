// SPDX-License-Identifier: MIT
#version 460
#extension GL_EXT_ray_tracing : require
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"

layout(location = 0) rayPayloadInEXT Payload payload;

void main()
{
    payload.t = -1.0;
    payload.instance = -1;
    payload.primitive = 0xffffffffu;
    payload.u = 0.0;
}
