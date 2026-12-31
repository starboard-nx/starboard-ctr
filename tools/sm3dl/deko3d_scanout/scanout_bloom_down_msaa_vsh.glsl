#version 460
// Bloom Pass-0 vertex shader (direct 2x MSAA source): emits the fullscreen
// triangle + UV and hoists the PD80_02_Bloom.fx 3x3 scene-adaptive threshold
// luma pass from per-fragment execution into 3 vertex invocations (1 warp),
// passing (effThreshold, effGainScale) as a flat varying with zero extra
// barriers, zero extra render targets, and zero frame lag.
layout(binding = 0) uniform sampler2DMS pica_source_ms;
layout(std140, binding = 0) uniform BloomParams {
    vec4 pica_params;       // x: flip (0/1), y: 1 (identity UV), zw: uv scale of the source content
    vec4 pica_offset;       // xy: uv offset, zw: min uv clamp
    vec4 pica_clamp;        // xy: max uv clamp, zw: source texel size (uv)
    vec4 pica_bloom0;       // x: threshold, y: gain, z: blur sigma (texels), w: grade (0/1)
    vec4 pica_bloom1;       // x: exposure multiplier, y: gamma, z: saturation, w: vibrance
    vec4 pica_bloom2;       // x: mid-tone lift k, yz: blur step (uv), w: blur centre weight (unused here)
    vec4 pica_blur_off[3];  // blur offsets (unused here)
    vec4 pica_blur_w[3];    // blur weights (unused here)
    vec4 pica_bloom3;       // x: pair count (8.0), y: lift - 1.0, z: gain / 16.0, w: scene-adaptive threshold weight [0..1]
};
layout(location = 0) out vec2 pica_uv;
layout(location = 1) flat out vec2 pica_bloom_adapt;

void main() {
    const vec2 positions[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    vec2 position = positions[gl_VertexID];
    gl_Position = vec4(position, 0.0, 1.0);
    pica_uv = vec2(position.x * 0.5 + 0.5, 0.5 - position.y * 0.5);

    float effThreshold = pica_bloom0.x;
    float effGainScale = pica_bloom3.z;
    if (pica_bloom3.w > 0.0) {
        float adapt = clamp(pica_bloom3.w, 0.0, 1.0);
        vec2 srcSize = vec2(1.0) / pica_clamp.zw;
        ivec2 minCoord = ivec2(max(floor(pica_offset.zw * srcSize), vec2(0.0)));
        ivec2 maxCoord = ivec2(max(floor(pica_clamp.xy * srcSize), vec2(0.0)));
        vec2 contentPx = pica_params.zw * srcSize;
        vec2 offsetPx = pica_offset.xy * srcSize;
        int cx0 = clamp(int(floor((1.0 / 6.0) * contentPx.x + offsetPx.x)), minCoord.x, maxCoord.x);
        int cx1 = clamp(int(floor(0.5 * contentPx.x + offsetPx.x)), minCoord.x, maxCoord.x);
        int cx2 = clamp(int(floor((5.0 / 6.0) * contentPx.x + offsetPx.x)), minCoord.x, maxCoord.x);
        int coarseRows = int(step(0.0, pica_bloom3.w)) * 3;
        vec3 coarseSum = vec3(0.0);
        for (int gy = 0; gy < coarseRows; ++gy) {
            float sv = (float(gy) + 0.5) * (1.0 / 3.0);
            int cy = clamp(int(floor(sv * contentPx.y + offsetPx.y)), minCoord.y, maxCoord.y);
            vec3 s0 = texelFetch(pica_source_ms, ivec2(cx0, cy), 0).rgb;
            vec3 s1 = texelFetch(pica_source_ms, ivec2(cx1, cy), 0).rgb;
            vec3 s2 = texelFetch(pica_source_ms, ivec2(cx2, cy), 0).rgb;
            if (pica_bloom0.w != 0.0) {
                s0 = clamp(s0 * pica_bloom1.x, 0.0, 1.0);
                s1 = clamp(s1 * pica_bloom1.x, 0.0, 1.0);
                s2 = clamp(s2 * pica_bloom1.x, 0.0, 1.0);
            }
            coarseSum += s0 + s1 + s2;
        }
        float sceneMeanLuma = dot(coarseSum, vec3(0.299 / 9.0, 0.587 / 9.0, 0.114 / 9.0));
        if (pica_bloom0.w != 0.0) {
            if (pica_bloom1.y != 1.0) {
                sceneMeanLuma = pow(max(sceneMeanLuma, 0.0), pica_bloom1.y);
            }
            if (pica_bloom2.x != 1.0) {
                sceneMeanLuma = (sceneMeanLuma * pica_bloom2.x) / (1.0 + pica_bloom3.y * sceneMeanLuma);
            }
        }
        float adaptedTh = clamp(max(pica_bloom0.x, sceneMeanLuma * 0.92), 0.10, 0.92);
        effThreshold = mix(pica_bloom0.x, adaptedTh, adapt);
        float adaptedGainScale = (0.333 / 16.0) / max(effThreshold * (1.0 - effThreshold), 0.04);
        effGainScale = mix(pica_bloom3.z, adaptedGainScale, adapt);
    }
    pica_bloom_adapt = vec2(effThreshold, effGainScale);
}
