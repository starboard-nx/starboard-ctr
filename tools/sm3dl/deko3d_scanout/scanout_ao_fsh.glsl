#version 460
// Half-resolution depth crease AO pass for the 3D-only remaster pipeline
// (config/post_grade + config/post_ao). Runs on (contentW+1)/2 x (contentH+1)/2
// pixels into an uncompressed RGBA16_Float target so wide-stride Z24S8 depth
// fetches and AoPairEval ALU run at 1/4 pixel count (-75% AO cost at 1080p),
// then scanout_post_fsh.glsl upsamples with a 4-tap depth-aware bilateral
// filter (BilateralAo).
// Output:
//   .r = crease occlusion in [0, 1] (already faded by farW)
//   .g = signed distance to the far pivot: (d0 - pivot) * sign
//        (preserves full 10-bit FP16 relative precision down to e = 6e-5 near
//         the far plane where raw d0 ~ 0.999 would quantize heavily).
layout(binding = 0) uniform sampler2D pica_depth;
layout(std140, binding = 0) uniform AoParams {
    vec4 pica_params; // x: flip (0/1), y: 1 (identity UV), zw: uv scale ((2*aoW)/allocW, (2*aoH)/allocH)
    vec4 pica_offset; // xy: uv offset (-0.5/allocW, -0.5/allocH), zw: min uv clamp (0.5/allocW, 0.5/allocH)
    vec4 pica_clamp;  // xy: max uv clamp ((contentW-0.5)/allocW, (contentH-0.5)/allocH), zw: unused
    vec4 pica_ao0;    // x: unused, y: crease gain, z: max relative depth gap, w: unused
    vec4 pica_ao1;    // xy: AO tap radius in uv, z: far depth pivot, w: depth sign (+1: larger is farther)
    vec4 pica_ao2;    // x: AO pairs (0: four, 1: two diagonal), y: AO one-sided step limit (0 = off), z: 1/halfGap, w: 1/halfAsym
    vec4 pica_ao3;    // xy: unused, z: AO far invSpan, w: AO farLo
};
layout(location = 0) in vec2 pica_uv;
layout(location = 0) out vec4 pica_color;

float AoPairEval(float ra, float rb) {
    float crease = -(ra + rb) * (0.5 * pica_ao0.y);
    float gap = max(abs(ra), abs(rb));
    float gt = clamp((gap - pica_ao0.z * 0.5) * pica_ao2.z, 0.0, 1.0);
    float range = 1.0 - gt * gt * (3.0 - 2.0 * gt);
    // Uniform branch: no divergence, nothing when aoasym is off.
    if (pica_ao2.y > 0.0) {
        float hi = max(-ra, -rb);
        float lo = min(-ra, -rb);
        float stepRel = hi - max(lo, 0.0);
        float ut = clamp((stepRel - pica_ao2.y * 0.5) * pica_ao2.w, 0.0, 1.0);
        range *= 1.0 - ut * ut * (3.0 - 2.0 * ut);
    }
    return clamp(crease, 0.0, 1.0) * range;
}

void main() {
    vec2 uv = pica_uv;
    if (pica_params.x != 0.0) uv.y = 1.0 - uv.y;
    vec2 baseUv = clamp(uv * pica_params.zw + pica_offset.xy, pica_offset.zw, pica_clamp.xy);

    float d0 = texture(pica_depth, baseUv).r;
    float signedE = (d0 - pica_ao1.z) * pica_ao1.w;
    float e0 = abs(signedE);
    // Distance fade (PicaAoFarWeight): sky dome and far background get 0 occlusion
    // before issuing any neighbour depth fetches, while storing signedE for the
    // full-res bilateral upsample's depth-edge test.
    float farW = 1.0;
    if (pica_ao3.z > 0.0) {
        if (e0 <= pica_ao3.w) {
            pica_color = vec4(0.0, signedE, 0.0, 1.0);
            return;
        }
        float ft = clamp((e0 - pica_ao3.w) * pica_ao3.z, 0.0, 1.0);
        farW = ft * ft * (3.0 - 2.0 * ft);
    }
    float depthScale = pica_ao1.w / max(e0, 1.0e-6);
    vec2 r = pica_ao1.xy;
    float occ = 0.0;

    if (pica_ao2.x != 0.0) {
        // Two diagonal pairs at the full axis step (kPicaAoTwoPairWeight):
        // issue all 4 depth TEX fetches back-to-back with directional 1-axis clamps.
        float d0a = texture(pica_depth, min(baseUv + r, pica_clamp.xy)).r;
        float d0b = texture(pica_depth, max(baseUv - r, pica_offset.zw)).r;
        float d1a = texture(pica_depth, vec2(min(baseUv.x + r.x, pica_clamp.x), max(baseUv.y - r.y, pica_offset.w))).r;
        float d1b = texture(pica_depth, vec2(max(baseUv.x - r.x, pica_offset.z), min(baseUv.y + r.y, pica_clamp.y))).r;
        float ra0 = (d0a - d0) * depthScale;
        float rb0 = (d0b - d0) * depthScale;
        float ra1 = (d1a - d0) * depthScale;
        float rb1 = (d1b - d0) * depthScale;
        if (max(-(ra0 + rb0), -(ra1 + rb1)) > 0.0) {
            float sum2 = AoPairEval(ra0, rb0) + AoPairEval(ra1, rb1);
            occ = clamp(sum2 * 0.40236893, 0.0, 1.0) * farW;
        }
    } else {
        // Four-pair path: batch 4 cardinal depth fetches, then 4 diagonal fetches.
        float dxP = texture(pica_depth, vec2(min(baseUv.x + r.x, pica_clamp.x), baseUv.y)).r;
        float dxM = texture(pica_depth, vec2(max(baseUv.x - r.x, pica_offset.z), baseUv.y)).r;
        float dyP = texture(pica_depth, vec2(baseUv.x, min(baseUv.y + r.y, pica_clamp.y))).r;
        float dyM = texture(pica_depth, vec2(baseUv.x, max(baseUv.y - r.y, pica_offset.w))).r;
        float sum = AoPairEval((dxP - d0) * depthScale, (dxM - d0) * depthScale) +
                    AoPairEval((dyP - d0) * depthScale, (dyM - d0) * depthScale);

        vec2 d = r * 0.70710678;
        float d2a = texture(pica_depth, min(baseUv + d, pica_clamp.xy)).r;
        float d2b = texture(pica_depth, max(baseUv - d, pica_offset.zw)).r;
        float d3a = texture(pica_depth, vec2(min(baseUv.x + d.x, pica_clamp.x), max(baseUv.y - d.y, pica_offset.w))).r;
        float d3b = texture(pica_depth, vec2(max(baseUv.x - d.x, pica_offset.z), min(baseUv.y + d.y, pica_clamp.y))).r;
        sum += AoPairEval((d2a - d0) * depthScale, (d2b - d0) * depthScale) +
               AoPairEval((d3a - d0) * depthScale, (d3b - d0) * depthScale);
        occ = clamp(sum * (1.0 / 3.0), 0.0, 1.0) * farW;
    }

    pica_color = vec4(occ, signedE, 0.0, 1.0);
}
