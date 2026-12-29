#version 450
/* Instance 0 fills the screen (its fragments are the frame's work), instance 1 is a
 * bar straight ahead in the world, the rest is a grid of cubes behind it. The camera
 * turns with the frame's mouse sample. */
struct Frame {
    int dx;
    uint seq, tsc_lo, tsc_hi;
};
layout(std430, set = 0, binding = 1) readonly buffer Frames { Frame frames[]; };
layout(push_constant) uniform Push { uint slot; float aspect; uint work; } pc;
layout(location = 0) flat out vec4 out_tint;

const int order[6] = int[](0, 1, 2, 0, 2, 3);
const vec2 corner[4] = vec2[](vec2(-0.5), vec2(0.5, -0.5), vec2(0.5), vec2(-0.5, 0.5));

void main()
{
    if (gl_InstanceIndex == 0) {
        vec2 p = gl_VertexIndex < 3 ? vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2) : vec2(0.0);
        gl_Position = vec4(p * 2.0 - 1.0, 1.0, 1.0);
        out_tint = vec4(0.0);
        return;
    }
    int face = gl_VertexIndex / 6;
    vec2 c = corner[order[gl_VertexIndex % 6]];
    float side = (face & 1) != 0 ? 0.5 : -0.5;
    vec3 q = face / 2 == 0 ? vec3(side, c) : face / 2 == 1 ? vec3(c.y, side, c.x) : vec3(c, side);
    if (gl_InstanceIndex == 1) {
        q = q * vec3(0.08, 0.6, 0.0) + vec3(0.0, 0.0, 3.0);
        out_tint = vec4(1.0, 0.0, 1.0, 1.0);
    } else {
        uint i = uint(gl_InstanceIndex - 2);
        q = q * 0.1 + vec3((float(i % 64u) - 31.5) * 0.2, (float(i / 64u) - 23.5) * 0.2, 6.0);
        out_tint = vec4(0.2, 0.3 + 0.5 * fract(float(i) * 0.37), 0.3 + 0.5 * fract(float(i) * 0.61), 1.0);
    }
    /* The same rule is in sexos_nvk_late_check.c, bar_column(). */
    float yaw = 0.35 * sin(float(frames[pc.slot].dx) / 400.0);
    vec3 p = vec3(q.x * cos(yaw) + q.z * sin(yaw), q.y, q.z * cos(yaw) - q.x * sin(yaw));
    const float f = 1.5, near = 0.5, far = 20.0;
    gl_Position = vec4(p.x * f / pc.aspect, p.y * f, (p.z - near) * far / (far - near), p.z);
}
