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
//   7. (in the 3D target only, pica_post4.x > 0) a depth crease AO standing
//      in for Glamarye's depth AO: the scene depth (still intact before the
//      first HUD draw) at binding 2, four opposite tap pairs; a pair darkens
//      the centre by how far the centre lies behind the pair's mean, in the
//      buffer's own z/w (affine across a plane: flat surfaces give 0) over
//      the distance to the far pivot; pairs that straddle a large depth gap
//      are dropped so silhouettes get no halo. Applied after the GI fill and
//      before the bloom, like the preset's order (Glamarye, then PD80).
//      Must match PicaAoPairOcclusion in gfx_deko3d_pica_pipeline.h.
//      Tegra X1 variants (pica_post6): x = 1 takes the two diagonal pairs at
//      the full axis step (5 depth fetches instead of 9, -44.4% depth fetches,
//      PicaAoDiagonalCreaseOcclusion); y > 0 drops a pair by its one-sided step
//      (eliminates the silhouette halo round foreground blocks).
// Neighbour taps clamp to [minUv, maxUv] so padded or dynamic-resolution
// targets never bleed outside valid pixels.
layout(binding = 0) uniform sampler2D pica_scanout;
layout(binding = 1) uniform sampler2D pica_bloom;
layout(binding = 2) uniform sampler2D pica_depth;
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
    vec4 pica_post4;  // x: AO strength (0 = off), y: crease gain, z: max relative depth gap, w: AO reduction at luma 1
    vec4 pica_post5;  // xy: AO tap radius in uv, z: far depth pivot, w: depth sign (+1: larger is farther)
    vec4 pica_post6;  // x: AO pairs (0: four, 1: two diagonal), y: AO one-sided step limit (0 = off), z: 1/halfGap, w: 1/halfAsym
    vec4 pica_post7;  // xy: active bloom sub-rect UV scale, zw: active bloom max UV (min = xy - zw)
    vec4 pica_post8;  // x: precomputed CAS peak (-1/mix(8,5,cas)), y: 1/max(GiBlackFade,1/256), z: AO far invSpan, w: AO farLo
};
layout(location = 0) in vec2 pica_uv;
layout(location = 0) out vec4 pica_color;

float CasChannel(float c, float n, float s, float w0, float e) {
    float mn = min(c, min(min(n, s), min(w0, e)));
    float mx = max(c, max(max(n, s), max(w0, e)));
    // Flat-channel early-out (sky, water, solid walls): sharp - c == 0 identically,
    // skipping 2 RCP + 1 SQRT (3-4 MUFU ops) per flat channel.
    if (mx <= mn) {
        return 0.0;
    }
    float amp = sqrt(clamp(min(mn, 1.0 - mx) / max(mx, 1.0 / 256.0), 0.0, 1.0));
    float wt = amp * pica_post8.x;
    float delta = ((n + s + w0 + e - 4.0 * c) * wt) / (1.0 + 4.0 * wt);
    return clamp(delta, -pica_post0.z, pica_post0.z);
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
    int b = a + 1; // slot 7 mirrors slot 0 (red wrap)

    // No dynamic vec4 component indexing (uam quirk): compute each lane mask once
    // and reuse it for both hue and saturation (halves Pick() ALU).
    // Exact cancellation of s = chroma / cRange:
    // cRange * clamp((chroma / cRange) * sat, 0, 1) == min(chroma * sat, cRange)
    // eliminates 1 MUFU.RCP and 2 MULs per pixel, and hoisting "+ l" saves 3 ADDs.
    vec4 laneA = vec4(equal(ivec4(a & 3), ivec4(0, 1, 2, 3)));
    bool hiA = a >= 4;
    float ha = dot(hiA ? pica_lr_hue[1] : pica_lr_hue[0], laneA);
    float sa = dot(hiA ? pica_lr_sat[1] : pica_lr_sat[0], laneA);
    vec3 ca = HueUnitOffset(ha) * min(chroma * sa, cRange);

    vec4 laneB = vec4(equal(ivec4(b & 3), ivec4(0, 1, 2, 3)));
    bool hiB = b >= 4;
    float hb = dot(hiB ? pica_lr_hue[1] : pica_lr_hue[0], laneB);
    float sb = dot(hiB ? pica_lr_sat[1] : pica_lr_sat[0], laneB);
    vec3 cb = HueUnitOffset(hb) * min(chroma * sb, cRange);

    return mix(ca, cb, t) + l;
}

float AoPairEval(float ra, float rb) {
    float crease = -(ra + rb) * (0.5 * pica_post4.y);
    float gap = max(abs(ra), abs(rb));
    float gt = clamp((gap - pica_post4.z * 0.5) * pica_post6.z, 0.0, 1.0);
    float range = 1.0 - gt * gt * (3.0 - 2.0 * gt);
    // Uniform branch: no divergence, nothing when aoasym is off.
    if (pica_post6.y > 0.0) {
        float hi = max(-ra, -rb);
        float lo = min(-ra, -rb);
        float stepRel = hi - max(lo, 0.0);
        float ut = clamp((stepRel - pica_post6.y * 0.5) * pica_post6.w, 0.0, 1.0);
        range *= 1.0 - ut * ut * (3.0 - 2.0 * ut);
    }
    return clamp(crease, 0.0, 1.0) * range;
}

// Occlusion [0, 1] before the strength.
float CreaseAo(vec2 uv) {
    float d0 = texture(pica_depth, uv).r;
    float e0 = abs(d0 - pica_post5.z);
    // Distance fade (PicaAoFarWeight): the sky dome and the far town get none.
    // Precomputed invSpan/farLo avoid smoothstep's per-pixel RCP and early-out
    // before issuing any neighbour depth fetches.
    float farW = 1.0;
    if (pica_post8.z > 0.0) {
        if (e0 <= pica_post8.w) {
            return 0.0;
        }
        float ft = clamp((e0 - pica_post8.w) * pica_post8.z, 0.0, 1.0);
        farW = ft * ft * (3.0 - 2.0 * ft);
    }
    float depthScale = pica_post5.w / max(e0, 1.0e-6);
    vec2 r = pica_post5.xy;

    if (pica_post6.x != 0.0) {
        // Two diagonal pairs at the full axis step (kPicaAoTwoPairWeight):
        // issue all 4 depth TEX fetches back-to-back before any ALU/branch
        // with directional 1-axis clamps (8 ops instead of 16).
        float d0a = texture(pica_depth, min(uv + r, pica_clamp.xy)).r;
        float d0b = texture(pica_depth, max(uv - r, pica_offset.zw)).r;
        float d1a = texture(pica_depth, vec2(min(uv.x + r.x, pica_clamp.x), max(uv.y - r.y, pica_offset.w))).r;
        float d1b = texture(pica_depth, vec2(max(uv.x - r.x, pica_offset.z), min(uv.y + r.y, pica_clamp.y))).r;
        float ra0 = (d0a - d0) * depthScale;
        float rb0 = (d0b - d0) * depthScale;
        float ra1 = (d1a - d0) * depthScale;
        float rb1 = (d1b - d0) * depthScale;
        // Flat floor / flat wall / convex warp early-out (0 occlusion identically).
        if (max(-(ra0 + rb0), -(ra1 + rb1)) <= 0.0) {
            return 0.0;
        }
        float sum2 = AoPairEval(ra0, rb0) + AoPairEval(ra1, rb1);
        return clamp(sum2 * 0.40236893, 0.0, 1.0) * farW;
    }

    // Four-pair path: batch 4 cardinal depth fetches, then 4 diagonal fetches.
    float dxP = texture(pica_depth, vec2(min(uv.x + r.x, pica_clamp.x), uv.y)).r;
    float dxM = texture(pica_depth, vec2(max(uv.x - r.x, pica_offset.z), uv.y)).r;
    float dyP = texture(pica_depth, vec2(uv.x, min(uv.y + r.y, pica_clamp.y))).r;
    float dyM = texture(pica_depth, vec2(uv.x, max(uv.y - r.y, pica_offset.w))).r;
    float sum = AoPairEval((dxP - d0) * depthScale, (dxM - d0) * depthScale) +
                AoPairEval((dyP - d0) * depthScale, (dyM - d0) * depthScale);

    vec2 d = r * 0.70710678;
    float d2a = texture(pica_depth, min(uv + d, pica_clamp.xy)).r;
    float d2b = texture(pica_depth, max(uv - d, pica_offset.zw)).r;
    float d3a = texture(pica_depth, vec2(min(uv.x + d.x, pica_clamp.x), max(uv.y - d.y, pica_offset.w))).r;
    float d3b = texture(pica_depth, vec2(max(uv.x - d.x, pica_offset.z), min(uv.y + d.y, pica_clamp.y))).r;
    sum += AoPairEval((d2a - d0) * depthScale, (d2b - d0) * depthScale) +
           AoPairEval((d3a - d0) * depthScale, (d3b - d0) * depthScale);
    return clamp(sum * (1.0 / 3.0), 0.0, 1.0) * farW;
}

void main() {
    vec2 uv = (pica_params.y != 0.0) ? pica_uv : vec2(pica_uv.y, pica_uv.x);
    if (pica_params.x != 0.0) uv.y = 1.0 - uv.y;
    vec2 baseUv = clamp(uv * pica_params.zw + pica_offset.xy, pica_offset.zw, pica_clamp.xy);

    // baseUv is already inside [minUv, maxUv]: no second clamp.
    vec4 rgbaM = texture(pica_scanout, baseUv);
    vec3 color = rgbaM.rgb;
    // Skip all 4 cardinal fetches when both FXAA and CAS sharpening are off.
    // Directional 1-axis clamps replace 16 MIN/MAX ops with 4, and all 4 cardinal
    // TEXes issue back-to-back for latency hiding.
    if (pica_clamp.z > 0.0 && pica_clamp.w > 0.0 && (pica_post0.x != 0.0 || pica_post0.y > 0.0)) {
        vec3 cN = texture(pica_scanout, vec2(baseUv.x, max(baseUv.y - pica_clamp.w, pica_offset.w))).rgb;
        vec3 cS = texture(pica_scanout, vec2(baseUv.x, min(baseUv.y + pica_clamp.w, pica_clamp.y))).rgb;
        vec3 cW = texture(pica_scanout, vec2(max(baseUv.x - pica_clamp.z, pica_offset.z), baseUv.y)).rgb;
        vec3 cE = texture(pica_scanout, vec2(min(baseUv.x + pica_clamp.z, pica_clamp.x), baseUv.y)).rgb;
        bool edge = false;
        float lumaMin = 0.0;
        float lumaMax = 0.0;
        if (pica_post0.x != 0.0) {
            float lumaM = Luma(color);
            float lumaN = Luma(cN);
            float lumaS = Luma(cS);
            float lumaW = Luma(cW);
            float lumaE = Luma(cE);
            lumaMin = min(lumaM, min(min(lumaN, lumaS), min(lumaW, lumaE)));
            lumaMax = max(lumaM, max(max(lumaN, lumaS), max(lumaW, lumaE)));
            edge = (lumaMax - lumaMin) >= max(0.0625, lumaMax * 0.125);
        }
        if (edge) {
            vec2 uvNW = max(baseUv - pica_clamp.zw, pica_offset.zw);
            vec2 uvSE = min(baseUv + pica_clamp.zw, pica_clamp.xy);
            float lumaNW = Luma(texture(pica_scanout, uvNW).rgb);
            float lumaNE = Luma(texture(pica_scanout, vec2(uvSE.x, uvNW.y)).rgb);
            float lumaSW = Luma(texture(pica_scanout, vec2(uvNW.x, uvSE.y)).rgb);
            float lumaSE = Luma(texture(pica_scanout, uvSE).rgb);
            vec2 dir;
            dir.x = -((lumaNW + lumaNE) - (lumaSW + lumaSE));
            dir.y =  ((lumaNW + lumaSW) - (lumaNE + lumaSE));
            float dirReduce = max((lumaNW + lumaNE + lumaSW + lumaSE) * (0.25 * 0.125), 1.0 / 128.0);
            float rcpDirMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + dirReduce);
            dir = clamp(dir * rcpDirMin, vec2(-6.0), vec2(6.0)) * pica_clamp.zw;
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
            color = (lumaB < rangeMin || lumaB > rangeMax) ? rgbA : rgbB;
        } else if (pica_post0.y > 0.0) {
            color.r += CasChannel(color.r, cN.r, cS.r, cW.r, cE.r);
            color.g += CasChannel(color.g, cN.g, cS.g, cW.g, cE.g);
            color.b += CasChannel(color.b, cN.b, cS.b, cW.b, cE.b);
        }
    }
    if (pica_post0.w != 0.0) {
        color = Grade(color);
    }
    if (pica_post2.y > 0.0 || pica_post3.x > 0.0 || pica_post4.x > 0.0) {
        vec4 bloom = vec4(0.0);
        if (pica_post2.y > 0.0 || pica_post3.x > 0.0) {
            // Recompute oriented viewport uv from pica_uv here so uv does not occupy
            // 2 GPRs across the FXAA/CAS/Grade peak, and avoid the 2 RCPs of unmapping baseUv.
            vec2 bUv = (pica_params.y != 0.0) ? pica_uv : vec2(pica_uv.y, pica_uv.x);
            if (pica_params.x != 0.0) bUv.y = 1.0 - bUv.y;
            vec2 bloomMin = pica_post7.xy - pica_post7.zw;
            vec2 bloomUv = clamp(bUv * pica_post7.xy, bloomMin, pica_post7.zw);
            bloom = texture(pica_bloom, bloomUv);
        }
        if (pica_post3.x > 0.0) {
            color = clamp(color, 0.0, 1.0);
            float luma = Luma(color);
            float invLuma = 1.0 - luma;
            float ft = clamp(luma * pica_post8.y, 0.0, 1.0);
            float fade = ft * ft * (3.0 - 2.0 * ft);
            float fill = pica_post3.x * clamp(bloom.a, 0.0, 1.0) * (invLuma * invLuma) * fade;
            float peak = max(color.r, max(color.g, color.b));
            float giSat = pica_post3.y;
            // Exact fold: color + fill * mix(1, color/peak, giSat)
            // == color * (1 + fill*giSat/peak) + fill*(1 - giSat).
            float fillHue = (fill * giSat) / max(peak, 1.0 / 256.0);
            color = color * (1.0 + fillHue) + vec3(fill * (1.0 - giSat));
        }
        if (pica_post4.x > 0.0) {
            float occ = CreaseAo(baseUv);
            if (pica_post3.w != 0.0) {
                if (pica_post3.w == 1.0) {
                    pica_color = vec4(vec3(1.0 - occ), rgbaM.a);
                    return;
                }
                if (pica_post3.w == 2.0) {
                    float dv = texture(pica_depth, baseUv).r;
                    pica_color = vec4(dv, fract(dv * 32.0), clamp(abs(dv - pica_post5.z) * 16.0, 0.0, 1.0), rgbaM.a);
                    return;
                }
            }
            color = clamp(color, 0.0, 1.0);
            if (occ > 0.0) {
                float ao = pica_post4.x * occ * (1.0 - pica_post4.w * Luma(color));
                color *= 1.0 - clamp(ao, 0.0, 1.0);
            }
        }
        if (pica_post2.y > 0.0) {
            // Exact identity: mix(c, 1 - (1 - c)*(1 - b), m) == c + (b * m) * (1 - c).
            color += (bloom.rgb * pica_post2.y) * (vec3(1.0) - color);
        }
    }
    if (pica_post2.z != 0.0) {
        color = Lightroom(clamp(color, 0.0, 1.0));
    }
    pica_color = vec4(color, rgbaM.a);
}
