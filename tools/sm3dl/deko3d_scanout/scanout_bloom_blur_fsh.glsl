#version 460
// Bloom stage 2/3 of the 3D-only remaster pass: one axis of a separable
// Gaussian (PD80_02_Bloom.fx PS_GaussianH/V, BlurSigma 30 px at 1080p) on the
// small bloom image. Up to 25 taps: the centre plus up to 12 bilinear pairs
// per side (offsets up to 24 texels = 3 sigma at the planned 8-texel cap).
// All four channels are blurred: alpha holds the local luma for the fake GI fill.
// Tegra X1 optimization: all normalized bilinear offsets and weights are
// precomputed on the CPU in BuildPicaBloomPassParams (zero exp() / RCP on GPU),
// with directional 1-axis clamping and nested uniform cutoff branches.
layout(binding = 0) uniform sampler2D pica_source;
layout(std140, binding = 0) uniform BloomParams {
    vec4 pica_params;       // x: flip (0/1), y: 1 (identity UV), zw: uv scale (1)
    vec4 pica_offset;       // xy: uv offset (0), zw: min uv clamp
    vec4 pica_clamp;        // xy: max uv clamp, zw: texel size (uv)
    vec4 pica_bloom0;       // x: threshold, y: gain, z: blur sigma (texels), w: grade (0/1)
    vec4 pica_bloom1;       // grade (unused here)
    vec4 pica_bloom2;       // x: lift (unused), yz: blur step (uv per texel), w: centre weight (1/wsum)
    vec4 pica_blur_off[3];  // 12 precomputed bilinear tap offsets (texels)
    vec4 pica_blur_w[3];    // 12 precomputed normalized pair weights (w_i / wsum)
    vec4 pica_bloom3;       // x: active pair count [0..12], yzw: down-pass constants
};
layout(location = 0) in vec2 pica_uv;
layout(location = 0) out vec4 pica_color;

// Directional clamp: base is already inside [minUv, maxUv] and stepUv * o >= 0,
// so +off only needs min(..., maxUv) and -off only needs max(..., minUv).
// Both opposite TEX fetches issue back-to-back before the multiply-add.
vec4 TapPair(vec2 base, float off, float w) {
    vec2 d = pica_bloom2.yz * off;
    vec4 a = texture(pica_source, min(base + d, pica_clamp.xy));
    vec4 b = texture(pica_source, max(base - d, pica_offset.zw));
    return (a + b) * w;
}

void main() {
    vec2 uv = pica_uv;
    if (pica_params.x != 0.0) uv.y = 1.0 - uv.y;
    vec2 base = clamp(uv * pica_params.zw + pica_offset.xy, pica_offset.zw, pica_clamp.xy);
    float pairs = pica_bloom3.x;

    vec4 sum;
    // Nested uniform branches stop immediately at the active bilinear pair
    // count without testing higher pairs, and static component reads avoid
    // uam's dynamic uniform-array indexing quirk. When BuildPicaBloomPassParams
    // folds the center texel into pair 0 (pica_bloom2.w == 0), skip the
    // separate center fetch completely.
    if (pairs >= 1.0) {
        sum = TapPair(base, pica_blur_off[0].x, pica_blur_w[0].x);
        if (pica_bloom2.w > 0.0) {
            sum += texture(pica_source, base) * pica_bloom2.w;
        }
        if (pairs >= 2.0) {
            sum += TapPair(base, pica_blur_off[0].y, pica_blur_w[0].y);
            if (pairs >= 3.0) {
                sum += TapPair(base, pica_blur_off[0].z, pica_blur_w[0].z);
                if (pairs >= 4.0) {
                    sum += TapPair(base, pica_blur_off[0].w, pica_blur_w[0].w);
                    if (pairs >= 5.0) {
                        sum += TapPair(base, pica_blur_off[1].x, pica_blur_w[1].x);
                        if (pairs >= 6.0) {
                            sum += TapPair(base, pica_blur_off[1].y, pica_blur_w[1].y);
                            if (pairs >= 7.0) {
                                sum += TapPair(base, pica_blur_off[1].z, pica_blur_w[1].z);
                                if (pairs >= 8.0) {
                                    sum += TapPair(base, pica_blur_off[1].w, pica_blur_w[1].w);
                                    if (pairs >= 9.0) {
                                        sum += TapPair(base, pica_blur_off[2].x, pica_blur_w[2].x);
                                        if (pairs >= 10.0) {
                                            sum += TapPair(base, pica_blur_off[2].y, pica_blur_w[2].y);
                                            if (pairs >= 11.0) {
                                                sum += TapPair(base, pica_blur_off[2].z, pica_blur_w[2].z);
                                                if (pairs >= 12.0) {
                                                    sum += TapPair(base, pica_blur_off[2].w, pica_blur_w[2].w);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    } else {
        sum = texture(pica_source, base) * pica_bloom2.w;
    }
    pica_color = sum;
}
