#version 450
layout(push_constant) uniform Push { uint slot; float aspect; uint work; } pc;
layout(location = 0) flat in vec4 in_tint;
layout(location = 0) out vec4 out_color;

void main()
{
    if (in_tint.a > 0.5) {
        out_color = in_tint;
        return;
    }
    float v = gl_FragCoord.x * 0.001 + gl_FragCoord.y * 0.002;
    for (uint i = 0u; i < pc.work; i++)
        v = fract(v * 1.37 + 0.113 * v * v + 0.071);
    out_color = vec4(vec3(0.05 + 0.05 * v), 1.0);
}
