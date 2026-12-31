// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
// What one pixel of a picture made only of rays shows: what the camera sees, the sun's
// shadow, and how much sky the point sees. `scene` is the includer's.
layout(push_constant) uniform Push {
    vec4 eye; // w: the picture's height over the distance
    vec4 right, up, forward; // w: width, height, how many rays look for the sky
    uint across; // for the vertex shaders: squares in a row
};

bool hit(vec3 o, vec3 d, float far) {
    rayQueryEXT q;
    rayQueryInitializeEXT(q, scene, gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT, 0xff, o, 0.001, d, far);
    rayQueryProceedEXT(q);
    return rayQueryGetIntersectionTypeEXT(q, true) != 0u;
}

// O'Neill's PCG, one step.
uint random(inout uint seed) {
    seed = seed * 747796405u + 2891336453u;
    uint w = (seed >> ((seed >> 28) + 4u) ^ seed) * 277803737u;
    return w >> 22 ^ w;
}

// The color, and in w whether anything was struck.
vec4 look(uvec2 at, uvec2 size) {
    vec2 s = (vec2(at) + 0.5 - 0.5 * vec2(size)) * eye.w / float(size.y);
    vec3 dir = normalize(forward.xyz + s.x * right.xyz - s.y * up.xyz);
    rayQueryEXT q;
    rayQueryInitializeEXT(q, scene, gl_RayFlagsOpaqueEXT, 0xff, eye.xyz, 0.001, dir, 1e6);
    rayQueryProceedEXT(q);
    vec3 color = mix(vec3(0.75, 0.85, 1.0), vec3(0.25, 0.45, 0.9), clamp(dir.y * 1.5, 0.0, 1.0));
    bool struck = rayQueryGetIntersectionTypeEXT(q, true) != 0u;
    if (struck) {
        int which = rayQueryGetIntersectionInstanceCustomIndexEXT(q, true);
        vec2 uv = rayQueryGetIntersectionBarycentricsEXT(q, true);
        vec3 p = eye.xyz + dir * rayQueryGetIntersectionTEXT(q, true);
        mat4x3 m = rayQueryGetIntersectionObjectToWorldEXT(q, true);
        // Balls: the normal is the point's direction from the middle. The ground is flat.
        vec3 n = which == 0 ? vec3(0.0, 1.0, 0.0) : normalize(p - m[3]);
        vec3 base = 0.5 + 0.4 * cos(vec3(0.0, 2.1, 4.2) + float(which) * 1.7);
        if (which == 0) base = vec3((int(floor(p.x)) + int(floor(p.z)) & 1) == 0 ? 0.75 : 0.45);
        // Off the flat triangles that stand for a round ball.
        p += n * 0.012;
        vec3 sun = normalize(vec3(0.5, 0.8, 0.3));
        float light = max(dot(n, sun), 0.0);
        if (light > 0.0 && hit(p, sun, 1e6)) light = 0.0;
        uint rays = uint(forward.w), open = 0u, seed = at.y * size.x + at.x;
        for (uint k = 0u; k < rays; k++) {
            float z = 2.0 * float(random(seed) >> 8) / 16777216.0 - 1.0;
            float a = 6.2831853 * float(random(seed) >> 8) / 16777216.0, r = sqrt(max(0.0, 1.0 - z * z));
            vec3 d = n * 1.001 + vec3(r * cos(a), r * sin(a), z);
            open += hit(p, d, 4.0) ? 0u : 1u;
        }
        float sky = rays == 0u ? 1.0 : float(open) / float(rays);
        color = base * (light * vec3(1.0, 0.95, 0.85) + sky * vec3(0.35, 0.4, 0.5));
    }
    return vec4(sqrt(color), struck ? 1.0 : 0.0);
}
