#version 460
// Real-time Maxwell GPU 2-Pass Isotropic ScaleForce - Pass 1 (Force Field).
// Runs at native 1x (W x H) into a reusable RGBA8_Unorm target. Computes a
// 360-degree Scharr-weighted repulsive vector field from perceptual Redmean
// premultiplied RGBA distances across the 8-connected neighborhood so Pass 2
// warps bilinear weights smoothly across curved and diagonal edges at 2x/4x.
layout(binding = 0) uniform sampler2D pica_source;
layout(std140, binding = 0) uniform ScaleForceParams {
    vec4 sf_size;  // xy: source width/height, zw: 1.0 / source width/height
    vec4 sf_flags; // x: flip Y (0/1 matching ClipYSwizzleNegates), yzw: reserved
};
layout(location = 0) in vec2 pica_uv;
layout(location = 0) out vec4 pica_color;

float RedmeanDistPm(vec4 aPm, vec4 b) {
    vec3 bRgb = b.rgb * b.a;
    vec3 d = aPm.rgb - bRgb;
    float rMean = 0.5 * (aPm.r + bRgb.r);
    vec3 w = vec3(2.0 + rMean, 4.0, 3.0 - rMean);
    float da = aPm.a - b.a;
    return sqrt(dot(w * d, d) * (1.0 / 9.0) + da * da);
}

float RedmeanDistRgb(vec3 a, vec3 b) {
    vec3 d = a - b;
    float rMean = 0.5 * (a.r + b.r);
    vec3 w = vec3(2.0 + rMean, 4.0, 3.0 - rMean);
    return sqrt(dot(w * d, d) * (1.0 / 9.0));
}

void main() {
    vec2 uv = pica_uv;
    if (sf_flags.x != 0.0) {
        uv.y = 1.0 - uv.y;
    }

    vec2 cUv = (floor(uv * sf_size.xy) + vec2(0.5)) * sf_size.zw;
    vec2 dx = vec2(sf_size.z, 0.0);
    vec2 dy = vec2(0.0, sf_size.w);

    vec4 cRaw = textureLod(pica_source, cUv, 0.0);
    vec2 F = vec2(0.0);
    float sum = 0.0;
    float cMax = 0.0;

    if (cRaw.a >= 0.002) {
        vec4 cPm = vec4(cRaw.rgb * cRaw.a, cRaw.a);
        float d;

        d = RedmeanDistPm(cPm, textureLod(pica_source, cUv - dx - dy, 0.0));
        F += vec2(0.35, 0.35) * d;
        sum += 0.35 * d;
        cMax = max(cMax, d);

        d = RedmeanDistPm(cPm, textureLod(pica_source, cUv - dy, 0.0));
        F.y += d;
        sum += 0.50 * d;
        cMax = max(cMax, d);

        d = RedmeanDistPm(cPm, textureLod(pica_source, cUv + dx - dy, 0.0));
        F += vec2(-0.35, 0.35) * d;
        sum += 0.35 * d;
        cMax = max(cMax, d);

        d = RedmeanDistPm(cPm, textureLod(pica_source, cUv - dx, 0.0));
        F.x += d;
        sum += 0.50 * d;
        cMax = max(cMax, d);

        d = RedmeanDistPm(cPm, textureLod(pica_source, cUv + dx, 0.0));
        F.x -= d;
        sum += 0.50 * d;
        cMax = max(cMax, d);

        d = RedmeanDistPm(cPm, textureLod(pica_source, cUv - dx + dy, 0.0));
        F += vec2(0.35, -0.35) * d;
        sum += 0.35 * d;
        cMax = max(cMax, d);

        d = RedmeanDistPm(cPm, textureLod(pica_source, cUv + dy, 0.0));
        F.y -= d;
        sum += 0.50 * d;
        cMax = max(cMax, d);

        d = RedmeanDistPm(cPm, textureLod(pica_source, cUv + dx + dy, 0.0));
        F += vec2(-0.35, -0.35) * d;
        sum += 0.35 * d;
        cMax = max(cMax, d);
    } else {
        // Center texel has alpha == 0: distinguish transparent cutout exteriors
        // (where any neighbor has alpha > 0, so garbage transparent RGB must
        // not emit forces) from opaque RGB textures whose unused alpha is 0.
        vec4 cPm = vec4(0.0);
        vec2 fRgb = vec2(0.0);
        float sumRgb = 0.0;
        float cMaxRgb = 0.0;
        float maxA = 0.0;
        vec4 n;
        float dPm;
        float dRgb;

        n = textureLod(pica_source, cUv - dx - dy, 0.0);
        maxA = max(maxA, n.a);
        dPm = RedmeanDistPm(cPm, n);
        dRgb = RedmeanDistRgb(cRaw.rgb, n.rgb);
        F += vec2(0.35, 0.35) * dPm;
        sum += 0.35 * dPm;
        cMax = max(cMax, dPm);
        fRgb += vec2(0.35, 0.35) * dRgb;
        sumRgb += 0.35 * dRgb;
        cMaxRgb = max(cMaxRgb, dRgb);

        n = textureLod(pica_source, cUv - dy, 0.0);
        maxA = max(maxA, n.a);
        dPm = RedmeanDistPm(cPm, n);
        dRgb = RedmeanDistRgb(cRaw.rgb, n.rgb);
        F.y += dPm;
        sum += 0.50 * dPm;
        cMax = max(cMax, dPm);
        fRgb.y += dRgb;
        sumRgb += 0.50 * dRgb;
        cMaxRgb = max(cMaxRgb, dRgb);

        n = textureLod(pica_source, cUv + dx - dy, 0.0);
        maxA = max(maxA, n.a);
        dPm = RedmeanDistPm(cPm, n);
        dRgb = RedmeanDistRgb(cRaw.rgb, n.rgb);
        F += vec2(-0.35, 0.35) * dPm;
        sum += 0.35 * dPm;
        cMax = max(cMax, dPm);
        fRgb += vec2(-0.35, 0.35) * dRgb;
        sumRgb += 0.35 * dRgb;
        cMaxRgb = max(cMaxRgb, dRgb);

        n = textureLod(pica_source, cUv - dx, 0.0);
        maxA = max(maxA, n.a);
        dPm = RedmeanDistPm(cPm, n);
        dRgb = RedmeanDistRgb(cRaw.rgb, n.rgb);
        F.x += dPm;
        sum += 0.50 * dPm;
        cMax = max(cMax, dPm);
        fRgb.x += dRgb;
        sumRgb += 0.50 * dRgb;
        cMaxRgb = max(cMaxRgb, dRgb);

        n = textureLod(pica_source, cUv + dx, 0.0);
        maxA = max(maxA, n.a);
        dPm = RedmeanDistPm(cPm, n);
        dRgb = RedmeanDistRgb(cRaw.rgb, n.rgb);
        F.x -= dPm;
        sum += 0.50 * dPm;
        cMax = max(cMax, dPm);
        fRgb.x -= dRgb;
        sumRgb += 0.50 * dRgb;
        cMaxRgb = max(cMaxRgb, dRgb);

        n = textureLod(pica_source, cUv - dx + dy, 0.0);
        maxA = max(maxA, n.a);
        dPm = RedmeanDistPm(cPm, n);
        dRgb = RedmeanDistRgb(cRaw.rgb, n.rgb);
        F += vec2(0.35, -0.35) * dPm;
        sum += 0.35 * dPm;
        cMax = max(cMax, dPm);
        fRgb += vec2(0.35, -0.35) * dRgb;
        sumRgb += 0.35 * dRgb;
        cMaxRgb = max(cMaxRgb, dRgb);

        n = textureLod(pica_source, cUv + dy, 0.0);
        maxA = max(maxA, n.a);
        dPm = RedmeanDistPm(cPm, n);
        dRgb = RedmeanDistRgb(cRaw.rgb, n.rgb);
        F.y -= dPm;
        sum += 0.50 * dPm;
        cMax = max(cMax, dPm);
        fRgb.y -= dRgb;
        sumRgb += 0.50 * dRgb;
        cMaxRgb = max(cMaxRgb, dRgb);

        n = textureLod(pica_source, cUv + dx + dy, 0.0);
        maxA = max(maxA, n.a);
        dPm = RedmeanDistPm(cPm, n);
        dRgb = RedmeanDistRgb(cRaw.rgb, n.rgb);
        F += vec2(-0.35, -0.35) * dPm;
        sum += 0.35 * dPm;
        cMax = max(cMax, dPm);
        fRgb += vec2(-0.35, -0.35) * dRgb;
        sumRgb += 0.35 * dRgb;
        cMaxRgb = max(cMaxRgb, dRgb);

        if (maxA < 0.002) {
            F = fRgb;
            sum = sumRgb;
            cMax = cMaxRgb;
        }
    }

    float fMag = length(F);
    float denom = sum + 0.06;
    float ratio = clamp(fMag / denom, 0.0, 1.0);
    float gate = clamp((cMax - 0.03) * 10.0, 0.0, 1.0);
    vec2 outForce = (fMag > 1e-5) ? (F * (ratio * gate / fMag)) : vec2(0.0);
    // Pack [-1, 1] into RGBA8_Unorm with exact zero at 128/255 so flat regions
    // have zero quantization drift.
    pica_color = vec4(outForce * (127.0 / 255.0) + vec2(128.0 / 255.0), 0.0, 1.0);
}
