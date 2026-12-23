// SPDX-License-Identifier: MIT
#version 460
#extension GL_EXT_ray_tracing : require

layout(location = 1) rayPayloadInEXT uint blocked;

void main()
{
    blocked = 0u;
}
