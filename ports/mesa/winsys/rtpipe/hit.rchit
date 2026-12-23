// SPDX-License-Identifier: MIT
// Closest hit for triangles and the procedural spheres: records the hit and
// traces a second ray straight up (recursion depth 2) to see if it is blocked.
#version 460
#extension GL_EXT_ray_tracing : require
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"

layout(set = 0, binding = 0) uniform accelerationStructureEXT tlas;
layout(location = 0) rayPayloadInEXT Payload payload;
layout(location = 1) rayPayloadEXT uint blocked;
hitAttributeEXT vec2 attribs;

void main()
{
    payload.t = gl_HitTEXT;
    payload.instance = gl_InstanceCustomIndexEXT;
    payload.primitive = uint(gl_PrimitiveID);
    payload.u = gl_HitKindEXT == gl_HitKindFrontFacingTriangleEXT ||
                gl_HitKindEXT == gl_HitKindBackFacingTriangleEXT ? attribs.x : -2.0;

    vec3 p = gl_WorldRayOriginEXT + gl_WorldRayDirectionEXT * gl_HitTEXT;
    blocked = 1u;
    traceRayEXT(tlas, gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsSkipClosestHitShaderEXT,
                0xFF, 0, 1, 1, p, 0.01, vec3(0.0, 1.0, 0.0), 100.0, 1);
    payload.shadow = blocked;
}
