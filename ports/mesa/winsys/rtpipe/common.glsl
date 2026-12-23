// SPDX-License-Identifier: MIT
// Shared declarations of the ray tracing pipeline check shaders
// (sexos_nvk_rtpipe_check.c).
struct Payload {
    float t;
    int instance;
    uint primitive;
    float u;
    uint shadow;   // 1 when the closest hit's shadow ray (straight up) is blocked
    uint depth;
};
