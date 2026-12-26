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
    vec3 finalRgb = rgbaM.rgb;

    if (rcp.x > 0.0 && rcp.y > 0.0) {
        // Directional 1-axis clamps replace 16 MIN/MAX ops with 4 while keeping GPRs minimal.
        vec3 cN = texture(pica_scanout, vec2(baseUv.x, max(baseUv.y - rcp.y, pica_offset.w))).rgb;
        vec3 cS = texture(pica_scanout, vec2(baseUv.x, min(baseUv.y + rcp.y, pica_clamp.y))).rgb;
        vec3 cW = texture(pica_scanout, vec2(max(baseUv.x - rcp.x, pica_offset.z), baseUv.y)).rgb;
        vec3 cE = texture(pica_scanout, vec2(min(baseUv.x + rcp.x, pica_clamp.x), baseUv.y)).rgb;

        float lumaM = Luma(finalRgb);
        float lumaN = Luma(cN);
        float lumaS = Luma(cS);
        float lumaW = Luma(cW);
        float lumaE = Luma(cE);

        float lumaMin = min(lumaM, min(min(lumaN, lumaS), min(lumaW, lumaE)));
        float lumaMax = max(lumaM, max(max(lumaN, lumaS), max(lumaW, lumaE)));
        float lumaRange = lumaMax - lumaMin;

        vec3 rgbMin = min(finalRgb, min(min(cN, cS), min(cW, cE)));
        vec3 rgbMax = max(finalRgb, max(max(cN, cS), max(cW, cE)));
        vec3 rgbSpan = rgbMax - rgbMin;
        float chromaRange = max(rgbSpan.r, max(rgbSpan.g, rgbSpan.b));
        float edgeRange = max(lumaRange, chromaRange * 0.65);

        // Skip low-contrast regions (flat colours, skies, subtle gradients).
        if (edgeRange >= max(0.0625, lumaMax * 0.125)) {
            vec3 edgeWeights = vec3(0.299, 0.587, 0.114);
            float kMin = lumaMin;
            float kMax = lumaMax;
            if (chromaRange > lumaRange * 1.5) {
                edgeWeights = (rgbSpan.r >= rgbSpan.g && rgbSpan.r >= rgbSpan.b)
                                  ? vec3(1.0, 0.0, 0.0)
                                  : ((rgbSpan.g >= rgbSpan.b) ? vec3(0.0, 1.0, 0.0) : vec3(0.0, 0.0, 1.0));
                kMin = dot(rgbMin, edgeWeights);
                kMax = dot(rgbMax, edgeWeights);
            }

            vec2 uvNW = max(baseUv - rcp, pica_offset.zw);
            vec2 uvSE = min(baseUv + rcp, pica_clamp.xy);
            float kNW = dot(texture(pica_scanout, uvNW).rgb, edgeWeights);
            float kNE = dot(texture(pica_scanout, vec2(uvSE.x, uvNW.y)).rgb, edgeWeights);
            float kSW = dot(texture(pica_scanout, vec2(uvNW.x, uvSE.y)).rgb, edgeWeights);
            float kSE = dot(texture(pica_scanout, uvSE).rgb, edgeWeights);

            vec2 dir;
            dir.x = -((kNW + kNE) - (kSW + kSE));
            dir.y =  ((kNW + kSW) - (kNE + kSE));

            float dirReduce = max((kNW + kNE + kSW + kSE) * (0.25 * 0.125), 1.0 / 128.0);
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

            float kB = dot(rgbB, edgeWeights);
            float rangeMin = min(kMin, min(min(kNW, kNE), min(kSW, kSE)));
            float rangeMax = max(kMax, max(max(kNW, kNE), max(kSW, kSE)));
            finalRgb = (kB < rangeMin || kB > rangeMax) ? rgbA : rgbB;
        }
    }
    pica_color = vec4(finalRgb, rgbaM.a);
}
