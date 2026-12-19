#version 460
// The scanout of scanout_fsh.glsl shown through a circle inscribed in the
// viewport, with a soft edge (pica_params.y: edge width as a fraction of the
// radius). Drawn with alpha blending over what is already presented.
layout(binding = 0) uniform sampler2D pica_scanout;
layout(std140, binding = 0) uniform ScanoutParams {
    vec4 pica_params; // x: flip (0/1), y: edge width, zw: uv scale
    vec4 pica_offset; // xy: uv offset, zw: min uv clamp
    vec4 pica_clamp;  // xy: max uv clamp
};
layout(location = 0) in vec2 pica_uv;
layout(location = 0) out vec4 pica_color;
void main() {
    vec2 uv = vec2(pica_uv.y, pica_uv.x);
    if (pica_params.x != 0.0) uv.y = 1.0 - uv.y;
    vec3 rgb = texture(pica_scanout, clamp(uv * pica_params.zw + pica_offset.xy, pica_offset.zw, pica_clamp.xy)).rgb;
    float distance = length(pica_uv - vec2(0.5)) * 2.0;
    float edge = max(pica_params.y, 0.002);
    pica_color = vec4(rgb, 1.0 - smoothstep(1.0 - edge, 1.0, distance));
}
