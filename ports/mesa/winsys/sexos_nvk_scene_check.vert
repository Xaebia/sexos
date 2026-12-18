#version 450
layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec2 in_uv;
layout(location = 0) out vec2 out_uv;
layout(location = 1) out vec3 out_tint;
layout(push_constant) uniform Push {
    float angle;
    float aspect;
    uint cols;
    uint rows;
} pc;

void main()
{
    vec3 p;
    vec3 tint;
    if (gl_InstanceIndex == 0) {
        /* The near plate: it does not turn, and it is drawn first. */
        p = in_pos * vec3(0.7, 0.7, 0.1) + vec3(0.0, 0.0, 2.0);
        tint = vec3(1.0);
    } else {
        uint i = uint(gl_InstanceIndex - 1);
        uint gx = i % pc.cols;
        uint gy = i / pc.cols;
        float a = pc.angle + float(i) * 0.37;
        float ca = cos(a), sa = sin(a);
        float cb = cos(a * 0.7), sb = sin(a * 0.7);
        vec3 q = in_pos * 0.1;
        q = vec3(q.x * ca + q.z * sa, q.y, -q.x * sa + q.z * ca);
        q = vec3(q.x, q.y * cb - q.z * sb, q.y * sb + q.z * cb);
        vec3 centre = vec3(
            ((float(gx) + 0.5) / float(pc.cols) * 2.0 - 1.0) * 3.6 * pc.aspect,
            ((float(gy) + 0.5) / float(pc.rows) * 2.0 - 1.0) * 3.6,
            6.0);
        p = q + centre;
        tint = vec3(0.35) + 0.65 * fract(vec3(0.13, 0.29, 0.47) * float(i + 1u));
    }
    const float f = 1.5, near = 0.5, far = 20.0;
    gl_Position = vec4(p.x * f / pc.aspect, p.y * f, (p.z - near) * far / (far - near), p.z);
    out_uv = in_uv;
    out_tint = tint;
}
