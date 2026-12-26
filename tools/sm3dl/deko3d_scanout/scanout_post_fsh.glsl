#version 460
// 3D-only "remaster" post pass for deko3d (config/post_grade). One full-screen
// pass that runs where the FXAA pass runs (before the first 2D UI draw, or at
// scanout when the frame has no UI), so the HUD and text are never touched:
//   1. optional FXAA 3.11 edge smoothing (same as scanout_fxaa_fsh.glsl),
//   2. contrast-adaptive sharpening (AMD CAS cross pattern) on non-edge
//      pixels, with the per-channel change limited like Glamarye's
//      max_sharp_diff so 4K pack textures gain detail without halos,
//   3. a filmic tone-map grade (exposure, gamma, saturation) plus a
//      vibrance term and a mid-tone lift that keeps 0 and 1 fixed (stands in
//      for the brightening of bloom / Fake GI stages without clipping
//      highlights),
//   4. a depth-free fake GI shadow fill (stands in for Glamarye's Fake GI of
//      the same preset): the bloom image's alpha is the blurred local luma
//      of the graded scene, and dark pixels next to lit areas get
//      strength * local * (1 - luma)^2 of fill in a mix of neutral grey and
//      their own hue; the fill fades out under the black-fade luma so blacks
//      stay black (no extra texture fetch: the bloom tap is shared),
//   5. the PD80_02_Bloom.fx composite: screen blend of the small blurred
//      bloom image (scanout_bloom_{down,blur}_fsh.glsl) mixed by BloomMix,
//   6. the qUINT_lightroom.fx palette of the same preset (per-hue-band hue
//      targets and saturation scales, evaluated on the two bands a hue sits
//      between, which is exactly what its 7-band weighted sum reduces to).
//   7. (in the 3D target only, pica_post4.x > 0) a depth-aware bilateral
//      upsample of the half-resolution crease AO rendered by scanout_ao_fsh.glsl
//      into binding 3 (RGBA16_Float: .r = half-res occlusion [0, 1], .g = signed
//      distance to the far pivot). The full-res scene depth at binding 2 guides
//      the 4-tap bilateral weights so silhouettes stay crisp with zero halo
//      bleed while cutting wide-stride depth fetches and crease ALU by 4x at
//      1080p. Uses 4 standard TEX fetches (no TLD4S textureGather) for Tegra X1
//      Maxwell safety. Must match PicaAoBilateralUpsample in
//      gfx_deko3d_pica_pipeline.h.
// Neighbour taps clamp to [minUv, maxUv] so padded or dynamic-resolution
// targets never bleed outside valid pixels.
layout(binding = 0) uniform sampler2D pica_scanout;
layout(binding = 1) uniform sampler2D pica_bloom;
layout(binding = 2) uniform sampler2D pica_depth;
layout(binding = 3) uniform sampler2D pica_ao;
layout(std140, binding = 0) uniform ScanoutParams {
    vec4 pica_params; // x: flip (0/1), y: 0=transpose scanout, 1=in-target identity UV, zw: uv scale
    vec4 pica_offset; // xy: uv offset, zw: min uv clamp
    vec4 pica_clamp;  // xy: max uv clamp, zw: (1/allocW, 1/allocH)
    vec4 pica_post0;  // x: fxaa (0/1), y: sharpen strength [0,1], z: sharpen max change, w: grade (0/1)
    vec4 pica_post1;  // x: exposure multiplier, y: gamma, z: saturation, w: vibrance
    vec4 pica_post2;  // x: mid-tone lift k (c * k / (1 + (k - 1) * c)), 1 = off, y: bloom mix (0 = off), z: lightroom (0/1), w: AO distance fade (0 = off)
    vec4 pica_lr_hue[2]; // target hue of bands 0..6 plus band 7 wrapped to band 0
    vec4 pica_lr_sat[2]; // saturation scale (1 + LIGHTROOM_*_SATURATION) of bands 0..6 plus band 7 wrapped to band 0
    vec4 pica_post3;  // x: fake GI strength (0 = off), y: GI saturation [0,1], z: GI black-fade luma, w: debug view (0 off, 1 AO, 2 depth)
    vec4 pica_post4;  // x: AO strength (0 = off), y: bilateral 1/tolRel, z: max relative depth gap, w: AO reduction at luma 1
    vec4 pica_post5;  // xy: half-res AO content scale (0.5*contentW, 0.5*contentH), z: far depth pivot, w: depth sign (+1: larger is farther)
    vec4 pica_post6;  // xy: AO pairs / asym (unused here), zw: (1/aoAllocW, 1/aoAllocH)
    vec4 pica_post7;  // xy: active bloom sub-rect UV scale, zw: active bloom max UV (min = xy - zw)
    vec4 pica_post8;  // x: precomputed CAS peak (-1/mix(8,5,cas)), y: 1/max(GiBlackFade,1/256), z: AO far invSpan, w: AO farLo
    vec4 pica_post9;  // x: Glamayre GI contrast/multiplicative mode (0 = legacy), y: AO convex shine (0 = off), z: CAS far depth attenuation [0,1], w: CAS far depth ref
    vec4 pica_post10; // x: pure edge-only silhouette post-AA strength [0,1] on MSAA targets (subpix=0, zero interior blur)
};
layout(location = 0) in vec2 pica_uv;
layout(location = 0) out vec4 pica_color;

vec3 CasRgb(vec3 c, vec3 n, vec3 s, vec3 w0, vec3 e) {
    vec3 mn = min(c, min(min(n, s), min(w0, e)));
    vec3 mx = max(c, max(max(n, s), max(w0, e)));
    vec3 span = mx - mn;
    // Single warp-wide flat-region early-out (sky, water, solid walls) skips
    // all 9 SFU ops without divergent per-channel branches.
    if (max(span.r, max(span.g, span.b)) <= 0.0) {
        return vec3(0.0);
    }
    vec3 amp = sqrt(clamp(min(mn, vec3(1.0) - mx) / max(mx, vec3(1.0 / 256.0)), vec3(0.0), vec3(1.0)));
    vec3 wt = amp * pica_post8.x;
    vec3 delta = ((n + s + w0 + e - 4.0 * c) * wt) / (vec3(1.0) + 4.0 * wt);
    return clamp(delta, vec3(-pica_post0.z), vec3(pica_post0.z));
}

float Luma(vec3 rgb) {
    return dot(rgb, vec3(0.299, 0.587, 0.114));
}

vec4 SampleClamped(vec2 uv) {
    return texture(pica_scanout, clamp(uv, pica_offset.zw, pica_clamp.xy));
}

// The stages whose uniform makes them the identity (gamma 1, saturation 0,
// lift 1: config/post_tune look=neutral) are skipped on a uniform branch:
// no warp divergence, and the three pow() (6 MUFU) and the divides go away.
vec3 Grade(vec3 c) {
    c = clamp(c * pica_post1.x, 0.0, 1.0);
    if (pica_post1.y != 1.0) {
        c = pow(c, vec3(pica_post1.y));
    }
    if (pica_post1.z != 0.0) {
        // Tonemap.fx saturation: (c + d * s) / (1 + d * s), d = c - mean(c).
        vec3 diff = (c - vec3(dot(c, vec3(1.0 / 3.0)))) * pica_post1.z;
        c = (c + diff) / (vec3(1.0) + diff);
    }
    // Vibrance: lift the saturation of muted colours more than vivid ones.
    // Algebraic identity: mix(luma, c, 1 + v*(1-sat)) == c + (c - luma)*(v*(1-sat)).
    if (pica_post1.w != 0.0) {
        float sat = max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b));
        float luma = Luma(c);
        c = clamp(c + (c - vec3(luma)) * (pica_post1.w * (1.0 - sat)), 0.0, 1.0);
    }
    float k = pica_post2.x;
    if (k != 1.0) {
        c = (c * k) / (vec3(1.0) + (k - 1.0) * c);
    }
    return c;
}

// Evaluate one band's unit hue vector (centred around 0 in [-0.5, 0.5]).
vec3 HueUnitOffset(float h) {
    float h6 = h * 6.0;
    return clamp(vec3(abs(h6 - 3.0) - 1.0, 2.0 - abs(h6 - 2.0), 2.0 - abs(h6 - 4.0)), 0.0, 1.0) - 0.5;
}

vec3 Lightroom(vec3 c) {
    // RGB -> HSL (branch-free HCV form used by the PD80/qUINT shaders).
    vec4 p = (c.g < c.b) ? vec4(c.bg, -1.0, 2.0 / 3.0) : vec4(c.gb, 0.0, -1.0 / 3.0);
    vec4 q = (c.r < p.x) ? vec4(p.xyw, c.r) : vec4(c.r, p.yzx);
    float chroma = q.x - min(q.w, q.y);
    // Neutral / black / white pixels have zero saturation so hue shifts are identity.
    if (chroma <= 1.0e-4) {
        return c;
    }
    float h = abs((q.w - q.y) / (6.0 * chroma + 1e-6) + q.z);
    float l = q.x - chroma * 0.5;
    float cRange = 1.0 - abs(l * 2.0 - 1.0);
    // Band centres 0, 1/12, 2/12, 4/12, 6/12, 8/12, 10/12 (then band 7 = red).
    // Branchless remap: [0, 2/12) -> h*12 in [0, 2); [2/12, 1] -> h*6+1 in [2, 7].
    float x = (h < 2.0 / 12.0) ? (h * 12.0) : (h * 6.0 + 1.0);
    float seg = min(floor(x), 6.0);
    float t = clamp(x - seg, 0.0, 1.0);
    int a = int(seg);

    // No dynamic vec4 component indexing (uam quirk): compute laneA once and
    // rotate cyclicly (laneA.wxyz) for b = a + 1 (saves 13 ops per pixel).
    // Exact cancellation of s = chroma / cRange:
    // cRange * clamp((chroma / cRange) * sat, 0, 1) == min(chroma * sat, cRange)
    // eliminates 1 MUFU.RCP and 2 MULs per pixel, and hoisting "+ l" saves 3 ADDs.
    vec4 laneA = vec4(equal(ivec4(a & 3), ivec4(0, 1, 2, 3)));
    bool hiA = a >= 4;
    float ha = dot(hiA ? pica_lr_hue[1] : pica_lr_hue[0], laneA);
    float sa = dot(hiA ? pica_lr_sat[1] : pica_lr_sat[0], laneA);
    vec3 ca = HueUnitOffset(ha) * min(chroma * sa, cRange);

    vec4 laneB = laneA.wxyz;
    bool hiB = a >= 3;
    float hb = dot(hiB ? pica_lr_hue[1] : pica_lr_hue[0], laneB);
    float sb = dot(hiB ? pica_lr_sat[1] : pica_lr_sat[0], laneB);
    vec3 cb = HueUnitOffset(hb) * min(chroma * sb, cRange);

    return mix(ca, cb, t) + l;
}

// 4-tap depth-aware bilateral upsample of half-res crease AO (pica_ao, RGBA16F:
// .r = half-res occlusion [0, 1], .g = signed distance to far pivot,
// .b = half-res convex ridge exposure [0, 1] for AO Shine).
// Samples the exact 2x2 half-res texel centers with standard TEX fetches
// (matching fract weights f with zero edge bleed outside active DRS content
// and avoiding Maxwell uam TLD4S gather hazards). Must match
// PicaAoBilateralUpsample.
vec2 BilateralAo(float d0, vec2 bUv) {
    float signedE0 = (d0 - pica_post5.z) * pica_post5.w;
    float e0 = abs(signedE0);
    // Far-plane early-out before issuing any AO texture fetches.
    if (pica_post8.z > 0.0 && e0 <= pica_post8.w) {
        return vec2(0.0);
    }
    vec2 halfContent = pica_post5.xy;
    vec2 maxIdx = max(vec2(0.0), floor(halfContent + 0.5) - 2.0);
    vec2 tc = bUv * halfContent - 0.25;
    vec2 i0 = clamp(floor(tc), vec2(0.0), maxIdx);
    vec2 f = clamp(tc - i0, vec2(0.0), vec2(1.0));

    // Tap order matches GLSL gather convention:
    // x=(i0,j0+1), y=(i0+1,j0+1), z=(i0+1,j0), w=(i0,j0).
    vec2 uv00 = (i0 + vec2(0.5, 0.5)) * pica_post6.zw;
    vec2 uv10 = uv00 + vec2(pica_post6.z, 0.0);
    vec2 uv01 = uv00 + vec2(0.0, pica_post6.w);
    vec2 uv11 = uv00 + pica_post6.zw;
    vec3 t01 = texture(pica_ao, uv01).rgb;
    vec3 t11 = texture(pica_ao, uv11).rgb;
    vec3 t10 = texture(pica_ao, uv10).rgb;
    vec3 t00 = texture(pica_ao, uv00).rgb;
    vec4 occs = vec4(t01.r, t11.r, t10.r, t00.r);
    vec4 es = vec4(t01.g, t11.g, t10.g, t00.g);
    vec4 cvxs = vec4(t01.b, t11.b, t10.b, t00.b);

    vec4 spatialW = vec4(
        (1.0 - f.x) * f.y,
        f.x * f.y,
        f.x * (1.0 - f.y),
        (1.0 - f.x) * (1.0 - f.y)
    );
    float invTol = pica_post4.y / max(e0, 1.0e-6);
    vec4 diff = abs(es - vec4(signedE0));
    vec4 u = clamp(vec4(1.0) - diff * invTol, vec4(0.0), vec4(1.0));
    vec4 w = spatialW * (u * u);
    float wSum = dot(w, vec4(1.0));
    if (wSum > 1.0e-4) {
        return vec2(dot(occs, w), dot(cvxs, w)) / wSum;
    }
    // Steep-slope fallback: accept closest-depth neighbour within 2x tolerance;
    // reject >2x discontinuities so thin silhouettes over distant walls get 0 halo.
    float minDiff = min(min(diff.x, diff.y), min(diff.z, diff.w));
    if (minDiff * invTol >= 2.0) {
        return vec2(0.0);
    }
    vec4 best = vec4(equal(diff, vec4(minDiff)));
    float bestCount = max(dot(best, vec4(1.0)), 1.0);
    return vec2(dot(occs, best), dot(cvxs, best)) / bestCount;
}

void main() {
    vec2 uv = (pica_params.y != 0.0) ? pica_uv : vec2(pica_uv.y, pica_uv.x);
    if (pica_params.x != 0.0) uv.y = 1.0 - uv.y;
    vec2 baseUv = clamp(uv * pica_params.zw + pica_offset.xy, pica_offset.zw, pica_clamp.xy);

    // baseUv is already inside [minUv, maxUv]: no second clamp.
    vec4 rgbaM = texture(pica_scanout, baseUv);
    vec3 color = rgbaM.rgb;
    float centerDepth = -1.0;
    // Skip all 4 cardinal fetches when FXAA, MSAA edge-only AA, and CAS sharpening are all off.
    // Directional 1-axis clamps replace 16 MIN/MAX ops with 4, and all 4 cardinal
    // TEXes issue back-to-back for latency hiding.
    bool wantEdgeAa = (pica_post0.x == 0.0) && (pica_post10.x > 0.0);
    if (pica_clamp.z > 0.0 && pica_clamp.w > 0.0 && (pica_post0.x != 0.0 || wantEdgeAa || pica_post0.y > 0.0)) {
        vec3 cN = texture(pica_scanout, vec2(baseUv.x, max(baseUv.y - pica_clamp.w, pica_offset.w))).rgb;
        vec3 cS = texture(pica_scanout, vec2(baseUv.x, min(baseUv.y + pica_clamp.w, pica_clamp.y))).rgb;
        vec3 cW = texture(pica_scanout, vec2(max(baseUv.x - pica_clamp.z, pica_offset.z), baseUv.y)).rgb;
        vec3 cE = texture(pica_scanout, vec2(min(baseUv.x + pica_clamp.z, pica_clamp.x), baseUv.y)).rgb;
        bool edge = false;
        float kMin = 0.0;
        float kMax = 0.0;
        vec3 edgeWeights = vec3(0.299, 0.587, 0.114);
        if (pica_post0.x != 0.0 || wantEdgeAa) {
            float lumaM = Luma(color);
            float lumaN = Luma(cN);
            float lumaS = Luma(cS);
            float lumaW = Luma(cW);
            float lumaE = Luma(cE);
            float lumaMin = min(lumaM, min(min(lumaN, lumaS), min(lumaW, lumaE)));
            float lumaMax = max(lumaM, max(max(lumaN, lumaS), max(lumaW, lumaE)));
            float lumaRange = lumaMax - lumaMin;
            vec3 rgbMin = min(color, min(min(cN, cS), min(cW, cE)));
            vec3 rgbMax = max(color, max(max(cN, cS), max(cW, cE)));
            vec3 rgbSpan = rgbMax - rgbMin;
            float chromaRange = max(rgbSpan.r, max(rgbSpan.g, rgbSpan.b));
            float edgeRange = max(lumaRange, chromaRange * 0.65);
            edge = edgeRange >= max(0.0625, lumaMax * 0.125);
            if (chromaRange > lumaRange * 1.5) {
                edgeWeights = (rgbSpan.r >= rgbSpan.g && rgbSpan.r >= rgbSpan.b)
                                  ? vec3(1.0, 0.0, 0.0)
                                  : ((rgbSpan.g >= rgbSpan.b) ? vec3(0.0, 1.0, 0.0) : vec3(0.0, 0.0, 1.0));
                kMin = dot(rgbMin, edgeWeights);
                kMax = dot(rgbMax, edgeWeights);
            } else {
                kMin = lumaMin;
                kMax = lumaMax;
            }
        }
        bool doFxaa = edge && pica_post0.x != 0.0;
        bool doEdgeAa = edge && wantEdgeAa;
        // Compute CAS delta first and then extract scalar projections for edgeaa
        // before the diagonal fetches so the 4 cardinal RGB vectors (12 GPRs) die
        // early without overlapping CasRgb temporaries, lowering peak GPRs on
        // Tegra X1 from 44 (62.5% occ) to 39 (75.0% occ) and fitting the binary
        // strictly inside Maxwell's 12 KB L1 I-cache.
        vec3 casDelta = vec3(0.0);
        if (!doFxaa && pica_post0.y > 0.0) {
            casDelta = CasRgb(color, cN, cS, cW, cE);
        }
        float kM = 0.0;
        float kN = 0.0;
        float kS = 0.0;
        float kW = 0.0;
        float kE = 0.0;
        if (doEdgeAa) {
            kM = dot(color, edgeWeights);
            kN = dot(cN, edgeWeights);
            kS = dot(cS, edgeWeights);
            kW = dot(cW, edgeWeights);
            kE = dot(cE, edgeWeights);
        }
        if (doFxaa || doEdgeAa) {
            vec2 uvNW = max(baseUv - pica_clamp.zw, pica_offset.zw);
            vec2 uvSE = min(baseUv + pica_clamp.zw, pica_clamp.xy);
            float kNW = dot(texture(pica_scanout, uvNW).rgb, edgeWeights);
            float kNE = dot(texture(pica_scanout, vec2(uvSE.x, uvNW.y)).rgb, edgeWeights);
            float kSW = dot(texture(pica_scanout, vec2(uvNW.x, uvSE.y)).rgb, edgeWeights);
            float kSE = dot(texture(pica_scanout, uvSE).rgb, edgeWeights);
            if (doFxaa) {
                float kTop = kNW + kNE;
                float kBot = kSW + kSE;
                vec2 dir = vec2(kBot - kTop, (kNW + kSW) - (kNE + kSE));
                float dirReduce = max((kTop + kBot) * (0.25 * 0.125), 1.0 / 128.0);
                float rcpDirMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + dirReduce);
                dir = clamp(dir * rcpDirMin, vec2(-6.0), vec2(6.0)) * pica_clamp.zw;
                vec2 dir6 = dir * (1.0 / 6.0);
                vec2 dir2 = dir * 0.5;
                vec3 rgbA = 0.5 * (
                    SampleClamped(baseUv - dir6).rgb +
                    SampleClamped(baseUv + dir6).rgb
                );
                vec3 rgbB = rgbA * 0.5 + 0.25 * (
                    SampleClamped(baseUv - dir2).rgb +
                    SampleClamped(baseUv + dir2).rgb
                );
                float kB = dot(rgbB, edgeWeights);
                float rangeMin = min(kMin, min(min(kNW, kNE), min(kSW, kSE)));
                float rangeMax = max(kMax, max(max(kNW, kNE), max(kSW, kSE)));
                color = (kB < rangeMin || kB > rangeMax) ? rgbA : rgbB;
            } else {
                // Pure Edge-Only Silhouette Post-AA (subpix = 0.0):
                // Walks the coherent tangent span along 4x/8x MSAA silhouette edges
                // without applying any 3x3 lowpass subpixel blur, leaving isolated
                // 1-pixel interior texture details 100% untouched.
                float edgeVert = abs(kNW - 2.0 * kN + kNE) +
                                 abs(2.0 * kW - 4.0 * kM + 2.0 * kE) +
                                 abs(kSW - 2.0 * kS + kSE);
                float edgeHorz = abs(kNW - 2.0 * kW + kSW) +
                                 abs(2.0 * kN - 4.0 * kM + 2.0 * kS) +
                                 abs(kNE - 2.0 * kE + kSE);
                bool isHorz = edgeHorz >= edgeVert;
                float kNeg = isHorz ? kN : kW;
                float kPos = isHorz ? kS : kE;
                float gradNeg = abs(kNeg - kM);
                float gradPos = abs(kPos - kM);
                bool steepNeg = gradNeg >= gradPos;
                float gradScaled = 0.25 * max(gradNeg, gradPos);
                float kLocalAvg = 0.5 * ((steepNeg ? kNeg : kPos) + kM);
                vec2 normalStep = isHorz ? vec2(0.0, steepNeg ? -pica_clamp.w : pica_clamp.w)
                                         : vec2(steepNeg ? -pica_clamp.z : pica_clamp.z, 0.0);
                vec2 tangentStep = isHorz ? vec2(pica_clamp.z, 0.0) : vec2(0.0, pica_clamp.w);
                vec2 edgeMidUv = baseUv + normalStep * 0.5;
                float dstN = 0.0;
                float dstP = 0.0;
                float endN = 0.0;
                float endP = 0.0;
                bool doneN = false;
                bool doneP = false;
                // Uniform-bounded 5-step span walk folds the initial +/-1 step
                // into the loop (avoiding uam unrolling 10 TEX blocks) and breaks
                // early as soon as both span ends are found.
                int maxEdgeSteps = int(step(0.0, pica_post10.x)) * 5;
                for (int stepIdx = 0; stepIdx < maxEdgeSteps; ++stepIdx) {
                    float inc = (stepIdx < 3) ? 1.0 : ((stepIdx == 3) ? 1.5 : 2.0);
                    if (!doneN) {
                        dstN += inc;
                        endN = dot(SampleClamped(edgeMidUv - tangentStep * dstN).rgb, edgeWeights) - kLocalAvg;
                        doneN = abs(endN) >= gradScaled;
                    }
                    if (!doneP) {
                        dstP += inc;
                        endP = dot(SampleClamped(edgeMidUv + tangentStep * dstP).rgb, edgeWeights) - kLocalAvg;
                        doneP = abs(endP) >= gradScaled;
                    }
                    if (doneN && doneP) {
                        break;
                    }
                }
                float spanLen = dstN + dstP;
                bool isDirN = dstN < dstP;
                float nearEnd = isDirN ? endN : endP;
                bool goodSpan = ((kM - kLocalAvg) < 0.0) != (nearEnd < 0.0);
                float pixelOffset = (goodSpan && spanLen >= 3.0) ? (0.5 - min(dstN, dstP) / spanLen) : 0.0;
                if (pixelOffset > 0.0) {
                    color = SampleClamped(baseUv + normalStep * (pixelOffset * pica_post10.x)).rgb;
                }
                if (spanLen >= 3.0 && (goodSpan || pixelOffset > 0.0)) {
                    casDelta *= (1.0 - pica_post10.x);
                }
            }
        }
        if (!doFxaa && pica_post0.y > 0.0) {
            if (pica_post9.z > 0.0) {
                centerDepth = texture(pica_depth, baseUv).r;
                float centerE0 = abs((centerDepth - pica_post5.z) * pica_post5.w);
                float nt = clamp(centerE0 / max(pica_post9.w, 1.0e-6) - 0.2, 0.0, 1.0);
                float nearW = nt * nt * (3.0 - 2.0 * nt);
                casDelta *= (1.0 - pica_post9.z * (1.0 - nearW));
            }
            color += casDelta;
        }
    }
    if (pica_post0.w != 0.0) {
        color = Grade(color);
    }
    bool debugOverride = false;
    vec3 debugRgb = vec3(0.0);
    bool wantGi = pica_post3.x > 0.0 || pica_post9.x > 0.0;
    bool wantAoPass = pica_post4.x > 0.0 || pica_post9.y > 0.0;
    if (pica_post2.y > 0.0 || wantGi || wantAoPass) {
        // Recompute oriented viewport uv once here for both bloom and half-res AO
        // so uv does not occupy 2 GPRs across the FXAA/CAS/Grade peak.
        vec2 bUv = (pica_params.y != 0.0) ? pica_uv : vec2(pica_uv.y, pica_uv.x);
        if (pica_params.x != 0.0) bUv.y = 1.0 - bUv.y;
        vec4 bloom = vec4(0.0);
        if (pica_post2.y > 0.0 || wantGi) {
            vec2 bloomMin = pica_post7.xy - pica_post7.zw;
            vec2 bloomUv = clamp(bUv * pica_post7.xy, bloomMin, pica_post7.zw);
            bloom = texture(pica_bloom, bloomUv);
        }
        if (wantGi) {
            color = clamp(color, 0.0, 1.0);
            float luma = Luma(color);
            float localLuma = clamp(bloom.a, 0.0, 1.0);
            float ft = clamp(luma * pica_post8.y, 0.0, 1.0);
            float fade = ft * ft * (3.0 - 2.0 * ft);
            if (pica_post9.x > 0.0) {
                // Glamayre multiplicative colored bounce + adaptive local contrast:
                // purely multiplicative so black (0,0,0) stays true black, shadow
                // crevices deepen relative to the local neighborhood, and lit surfaces
                // pick up warm/colored bounce from the blurred bloom image.
                float bloomMax = max(bloom.r, max(bloom.g, bloom.b));
                vec3 bounceHue = (bloomMax > 1.0 / 256.0)
                                     ? mix(vec3(1.0), bloom.rgb / bloomMax, pica_post3.y)
                                     : vec3(1.0);
                float bounceAmt = pica_post3.x * localLuma * (1.0 - luma) * fade;
                float contrastGain = clamp(1.0 + pica_post9.x * (luma - localLuma) * 2.0, 0.5, 1.5);
                color = clamp(color * (vec3(contrastGain) + bounceHue * bounceAmt), 0.0, 1.0);
            } else {
                float invLuma = 1.0 - luma;
                float fill = pica_post3.x * localLuma * (invLuma * invLuma) * fade;
                float peak = max(color.r, max(color.g, color.b));
                float giSat = pica_post3.y;
                // Exact fold: color + fill * mix(1, color/peak, giSat)
                // == color * (1 + fill*giSat/peak) + fill*(1 - giSat).
                float fillHue = (fill * giSat) / max(peak, 1.0 / 256.0);
                color = color * (1.0 + fillHue) + vec3(fill * (1.0 - giSat));
            }
        }
        if (wantAoPass) {
            float d0 = (centerDepth >= 0.0) ? centerDepth : texture(pica_depth, baseUv).r;
            if (pica_post3.w == 2.0) {
                debugOverride = true;
                debugRgb = vec3(d0, fract(d0 * 32.0), clamp(abs(d0 - pica_post5.z) * 16.0, 0.0, 1.0));
            } else {
                vec2 aoVal = BilateralAo(d0, bUv);
                if (pica_post3.w == 1.0) {
                    debugOverride = true;
                    debugRgb = vec3(1.0 - aoVal.x);
                } else {
                    color = clamp(color, 0.0, 1.0);
                    float aoLuma = Luma(color);
                    if (pica_post4.x > 0.0 && aoVal.x > 0.0) {
                        float ao = pica_post4.x * aoVal.x * (1.0 - pica_post4.w * aoLuma);
                        color *= 1.0 - clamp(ao, 0.0, 1.0);
                    }
                    if (pica_post9.y > 0.0 && aoVal.y > 0.0) {
                        float lumaGuard = clamp(aoLuma * 4.0, 0.0, 1.0) * (1.0 - 0.5 * aoLuma);
                        color = clamp(color * (1.0 + pica_post9.y * aoVal.y * lumaGuard), 0.0, 1.0);
                    }
                }
            }
        }
        if (!debugOverride && pica_post2.y > 0.0) {
            // Exact identity: mix(c, 1 - (1 - c)*(1 - b), m) == c + (b * m) * (1 - c).
            color += (bloom.rgb * pica_post2.y) * (vec3(1.0) - color);
        }
    }
    if (!debugOverride && pica_post2.z != 0.0) {
        color = Lightroom(clamp(color, 0.0, 1.0));
    }
    pica_color = vec4(debugOverride ? debugRgb : color, rgbaM.a);
}
