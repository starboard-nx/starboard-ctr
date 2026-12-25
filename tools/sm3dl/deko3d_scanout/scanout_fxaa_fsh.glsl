#version 460
// Lightweight FXAA 3.11 edge-smoothing scanout pass for deko3d.
// Preserves exact 3DS display rotation, dynamic-resolution sub-rectangle UV
// bounds, and sharp flat/UI regions (early-out after 5 cardinal taps when local
// contrast is below threshold). Clamps all neighbour taps to [minUv, maxUv] so
// padded or dynamic-resolution targets never bleed outside valid pixels.
layout(binding = 0) uniform sampler2D pica_scanout;
layout(std140, binding = 0) uniform ScanoutParams {
    vec4 pica_params; // x: flip (0/1), y: 0=transpose scanout, 1=in-target identity UV, zw: uv scale
    vec4 pica_offset; // xy: uv offset, zw: min uv clamp
    vec4 pica_clamp;  // xy: max uv clamp, zw: (1/allocW, 1/allocH)
};
layout(location = 0) in vec2 pica_uv;
layout(location = 0) out vec4 pica_color;

float Luma(vec3 rgb) {
    return dot(rgb, vec3(0.299, 0.587, 0.114));
}

vec4 SampleClamped(vec2 uv) {
    return texture(pica_scanout, clamp(uv, pica_offset.zw, pica_clamp.xy));
}

void main() {
    vec2 uv = (pica_params.y != 0.0) ? pica_uv : vec2(pica_uv.y, pica_uv.x);
    if (pica_params.x != 0.0) uv.y = 1.0 - uv.y;
    vec2 baseUv = clamp(uv * pica_params.zw + pica_offset.xy, pica_offset.zw, pica_clamp.xy);
    vec2 rcp = pica_clamp.zw;

    // baseUv is already clamped to [minUv, maxUv].
    vec4 rgbaM = texture(pica_scanout, baseUv);
    if (rcp.x <= 0.0 || rcp.y <= 0.0) {
        pica_color = rgbaM;
        return;
    }

    // Directional 1-axis clamps replace 16 MIN/MAX ops with 4 while keeping GPRs minimal.
    float lumaM = Luma(rgbaM.rgb);
    float lumaN = Luma(texture(pica_scanout, vec2(baseUv.x, max(baseUv.y - rcp.y, pica_offset.w))).rgb);
    float lumaS = Luma(texture(pica_scanout, vec2(baseUv.x, min(baseUv.y + rcp.y, pica_clamp.y))).rgb);
    float lumaW = Luma(texture(pica_scanout, vec2(max(baseUv.x - rcp.x, pica_offset.z), baseUv.y)).rgb);
    float lumaE = Luma(texture(pica_scanout, vec2(min(baseUv.x + rcp.x, pica_clamp.x), baseUv.y)).rgb);

    float lumaMin = min(lumaM, min(min(lumaN, lumaS), min(lumaW, lumaE)));
    float lumaMax = max(lumaM, max(max(lumaN, lumaS), max(lumaW, lumaE)));
    float lumaRange = lumaMax - lumaMin;

    // Skip low-contrast regions (flat colours, skies, subtle gradients).
    if (lumaRange < max(0.0625, lumaMax * 0.125)) {
        pica_color = rgbaM;
        return;
    }

    vec2 uvNW = max(baseUv - rcp, pica_offset.zw);
    vec2 uvSE = min(baseUv + rcp, pica_clamp.xy);
    float lumaNW = Luma(texture(pica_scanout, uvNW).rgb);
    float lumaNE = Luma(texture(pica_scanout, vec2(uvSE.x, uvNW.y)).rgb);
    float lumaSW = Luma(texture(pica_scanout, vec2(uvNW.x, uvSE.y)).rgb);
    float lumaSE = Luma(texture(pica_scanout, uvSE).rgb);

    vec2 dir;
    dir.x = -((lumaNW + lumaNE) - (lumaSW + lumaSE));
    dir.y =  ((lumaNW + lumaSW) - (lumaNE + lumaSE));

    float dirReduce = max((lumaNW + lumaNE + lumaSW + lumaSE) * (0.25 * 0.125), 1.0 / 128.0);
    float rcpDirMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + dirReduce);
    dir = clamp(dir * rcpDirMin, vec2(-6.0), vec2(6.0)) * rcp;

    vec3 rgbA = 0.5 * (
        SampleClamped(baseUv + dir * (1.0 / 3.0 - 0.5)).rgb +
        SampleClamped(baseUv + dir * (2.0 / 3.0 - 0.5)).rgb
    );
    vec3 rgbB = rgbA * 0.5 + 0.25 * (
        SampleClamped(baseUv + dir * -0.5).rgb +
        SampleClamped(baseUv + dir *  0.5).rgb
    );

    float lumaB = Luma(rgbB);
    float rangeMin = min(lumaMin, min(min(lumaNW, lumaNE), min(lumaSW, lumaSE)));
    float rangeMax = max(lumaMax, max(max(lumaNW, lumaNE), max(lumaSW, lumaSE)));
    vec3 finalRgb = (lumaB < rangeMin || lumaB > rangeMax) ? rgbA : rgbB;
    pica_color = vec4(finalRgb, rgbaM.a);
}
