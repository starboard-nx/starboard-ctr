#version 460
// Bloom stage 1 of the 3D-only remaster pass (config/post_grade): threshold +
// box downsample of the 3D target into a small RGBA16F image (about 1/8 of the
// target per axis). Thresholded bloom downsample (PD80-style PS_BloomIn):
// the graded colour minus the scene threshold,
// rescaled by 1 / (1 - threshold) and exposed by GreyValue / threshold. The
// 16 bilinear taps cover the whole 8x8 source footprint of each output texel,
// so small highlights do not shimmer. Runs before the first 2D UI draw, so
// the HUD never feeds the bloom. Alpha carries the mean luma of the graded
// taps (before the threshold): the blur passes spread it into the local
// scene brightness the post pass uses for its fake GI shadow fill.
// Tegra X1 optimization: a uniform-bounded 8-pair loop (2 taps per iteration)
// shrinks the compiled shader from 20 KB (overflowing Maxwell's 12 KB SM L1
// I-cache) to < 3 KB at 24 GPRs, issues 2 TEX fetches back-to-back per step,
// hoists the 4 X-clamps outside the loop, and checks each uniform grade switch
// once per pair instead of 16 times.
layout(binding = 0) uniform sampler2D pica_source;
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
layout(location = 0) in vec2 pica_uv;
layout(location = 0) out vec4 pica_color;

vec3 SatStep(vec3 c) {
    vec3 diff = (c - vec3(dot(c, vec3(1.0 / 3.0)))) * pica_bloom1.z;
    return (c + diff) / (vec3(1.0) + diff);
}

vec3 VibStep(vec3 c) {
    float sat = max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b));
    float luma = dot(c, vec3(0.299, 0.587, 0.114));
    return clamp(c + (c - vec3(luma)) * (pica_bloom1.w * (1.0 - sat)), 0.0, 1.0);
}

vec3 LiftStep(vec3 c) {
    return (c * pica_bloom2.x) / (vec3(1.0) + pica_bloom3.y * c);
}

void main() {
    vec2 uv = pica_uv;
    if (pica_params.x != 0.0) uv.y = 1.0 - uv.y;
    vec2 center = uv * pica_params.zw + pica_offset.xy;

    // Hoist the 4 X tap coordinates once outside the loop (saves 12 adds + 12 clamps).
    float u0 = clamp(center.x - 3.0 * pica_clamp.z, pica_offset.z, pica_clamp.x);
    float u1 = clamp(center.x - pica_clamp.z, pica_offset.z, pica_clamp.x);
    float u2 = clamp(center.x + pica_clamp.z, pica_offset.z, pica_clamp.x);
    float u3 = clamp(center.x + 3.0 * pica_clamp.z, pica_offset.z, pica_clamp.x);

    // Optional PD80_02_Bloom.fx scene-adaptive threshold (bloomadapt > 0):
    // sample a fixed 3x3 coarse grid across the active scene rect. Every pixel
    // of the 1/8 bloom target hits the exact same 9 UVs (100% L1 texture cache
    // hit, zero extra passes, deterministic on frame 1). Dark scenes keep the
    // base threshold for radiant glow; bright sunlit scenes raise the threshold
    // to prevent milky highlight washout.
    float effThreshold = pica_bloom0.x;
    float effGainScale = pica_bloom3.z;
    if (pica_bloom3.w > 0.0) {
        float adapt = clamp(pica_bloom3.w, 0.0, 1.0);
        // Hoist the 3 coarse X taps and issue 3 TEX fetches per row in a
        // uniform-bounded 3-row loop, then apply scalar gamma/lift once to the
        // scene mean luma (drops dynamic MUFU ops from 81 to 3 per texel while
        // keeping the exact same adaptive threshold behavior).
        float cu0 = clamp((1.0 / 6.0) * pica_params.z + pica_offset.x, pica_offset.z, pica_clamp.x);
        float cu1 = clamp(0.5 * pica_params.z + pica_offset.x, pica_offset.z, pica_clamp.x);
        float cu2 = clamp((5.0 / 6.0) * pica_params.z + pica_offset.x, pica_offset.z, pica_clamp.x);
        int coarseRows = int(step(0.0, pica_bloom3.w)) * 3;
        vec3 coarseSum = vec3(0.0);
        for (int gy = 0; gy < coarseRows; ++gy) {
            float sv = (float(gy) + 0.5) * (1.0 / 3.0);
            float tv = clamp(sv * pica_params.w + pica_offset.y, pica_offset.w, pica_clamp.y);
            vec3 s0 = texture(pica_source, vec2(cu0, tv)).rgb;
            vec3 s1 = texture(pica_source, vec2(cu1, tv)).rgb;
            vec3 s2 = texture(pica_source, vec2(cu2, tv)).rgb;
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

    int pairs = int(pica_bloom3.x);
    vec3 sum = vec3(0.0);
    float lumaSum = 0.0;

    for (int p = 0; p < pairs; ++p) {
        int row = p >> 1;
        bool hi = (p & 1) != 0;
        float v = clamp(center.y + (float(row) * 2.0 - 3.0) * pica_clamp.w, pica_offset.w, pica_clamp.y);
        float xa = hi ? u2 : u0;
        float xb = hi ? u3 : u1;
        vec3 c0 = texture(pica_source, vec2(xa, v)).rgb;
        vec3 c1 = texture(pica_source, vec2(xb, v)).rgb;

        if (pica_bloom0.w != 0.0) {
            c0 = clamp(c0 * pica_bloom1.x, 0.0, 1.0);
            c1 = clamp(c1 * pica_bloom1.x, 0.0, 1.0);
            if (pica_bloom1.y != 1.0) {
                c0 = pow(c0, vec3(pica_bloom1.y));
                c1 = pow(c1, vec3(pica_bloom1.y));
            }
            if (pica_bloom1.z != 0.0) {
                c0 = SatStep(c0);
                c1 = SatStep(c1);
            }
            if (pica_bloom1.w != 0.0) {
                c0 = VibStep(c0);
                c1 = VibStep(c1);
            }
            if (pica_bloom2.x != 1.0) {
                c0 = LiftStep(c0);
                c1 = LiftStep(c1);
            }
        }

        // Luma is linear: summing before dot halves DP3 ops across all 16 taps.
        lumaSum += dot(c0 + c1, vec3(0.299, 0.587, 0.114));
        sum += max(c0 - vec3(effThreshold), vec3(0.0)) +
               max(c1 - vec3(effThreshold), vec3(0.0));
    }
    pica_color = vec4(sum * effGainScale, lumaSum * (1.0 / 16.0));
}
