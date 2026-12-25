#version 460
// Real-time Maxwell GPU 2x edge-directed texture upscaler (ScaleForce-style).
// Single-pass 2x upscaling into an uncompressed RGBA8 render target using
// quadrant-symmetric 3x3 neighborhood analysis in alpha-aware premultiplied
// space so sprite/tile alpha cutouts never develop dark or white fringes.
//
// Alignment: output pixels (2*x, 2*y)..(2*x+1, 2*y+1) evaluate exact centered
// sub-pixel offsets (-0.25, -0.25)..(+0.25, +0.25) of source texel (x, y) so
// tileset atlas cell boundaries never shift.
layout(binding = 0) uniform sampler2D pica_source;
layout(std140, binding = 0) uniform ScaleForceParams {
    vec4 sf_size;  // xy: source width/height, zw: 1.0 / source width/height
    vec4 sf_flags; // x: flip Y (0/1 matching ClipYSwizzleNegates), yzw: reserved
};
layout(location = 0) in vec2 pica_uv;
layout(location = 0) out vec4 pica_color;

float ColorDist(vec4 a, vec4 b) {
    // Perceptual luma-weighted L1 distance in premultiplied RGBA space:
    // homogeneous degree-1 metric with zero MUFU.SQRT stalls and free Maxwell
    // |src| modifiers on FFMA.
    return dot(abs(a - b), vec4(0.45, 0.70, 0.30, 1.10));
}

vec4 ToWorkSpace(vec4 c, float hasAlpha) {
    return vec4(c.rgb * mix(1.0, c.a, hasAlpha), c.a);
}

float EdgeAxisWeight(float dist) {
    // Smooth gradients keep exact 0.25 quarter-texel bilinear; crisp edges
    // tighten toward center texel E while retaining subtle anti-aliasing.
    float t = clamp((dist - 0.05) * 4.5, 0.0, 1.0);
    return 0.25 * (1.0 - 0.85 * t);
}

void main() {
    vec2 uv = pica_uv;
    if (sf_flags.x != 0.0) {
        uv.y = 1.0 - uv.y;
    }

    vec2 srcPos = uv * sf_size.xy;
    vec2 baseIdx = floor(srcPos);
    vec2 stepUv = mix(-sf_size.zw, sf_size.zw, step(vec2(0.5), srcPos - baseIdx));
    vec2 centerUv = (baseIdx + vec2(0.5)) * sf_size.zw;

    // Fetch the 3 cardinal corner texels E, H, V first so H retires before D.
    vec4 E = textureLod(pica_source, centerUv, 0.0);
    vec4 H = textureLod(pica_source, centerUv + vec2(stepUv.x, 0.0), 0.0);
    vec4 V = textureLod(pica_source, centerUv + vec2(0.0, stepUv.y), 0.0);

    // Premultiply whenever any cardinal corner texel carries alpha; preserve
    // full RGB on opaque textures whose unused alpha channel is 0 everywhere.
    float hasAlpha = step(0.002, max(E.a, max(H.a, V.a)));
    E = ToWorkSpace(E, hasAlpha);
    H = ToWorkSpace(H, hasAlpha);
    V = ToWorkSpace(V, hasAlpha);

    float dEH = ColorDist(E, H);
    float dEV = ColorDist(E, V);
    float dHV = ColorDist(H, V);

    float edgeContrast = min(dEH, dEV);
    float invDenom = 1.0 / (edgeContrast + 0.06);
    float diagGate = clamp((edgeContrast - dHV) * invDenom, 0.0, 1.0) *
                     clamp((edgeContrast - 0.05) * 6.0, 0.0, 1.0);
    vec4 outPm = mix(E, H, EdgeAxisWeight(dEH));

    vec4 rawD = textureLod(pica_source, centerUv + stepUv, 0.0);
    // Outer diagonal corner where E/H/V are all transparent (alpha == 0) but
    // D is opaque: keep clean transparent alpha and bleed D.rgb to avoid dark
    // hardware-bilinear halos around sprite cutouts.
    if (hasAlpha < 0.5 && rawD.a >= 0.002) {
        pica_color = vec4(rawD.rgb, 0.0);
        return;
    }
    vec4 D = ToWorkSpace(rawD, hasAlpha);
    float bridgeAllow = clamp(ColorDist(E, D) * invDenom, 0.0, 1.0);
    V = mix(V, D, EdgeAxisWeight(ColorDist(V, D)));
    outPm = mix(outPm, V, EdgeAxisWeight(dEV));

    if (diagGate > 0.005) {
        // Diagonal edge path: evaluate side neighbors to separate true
        // 45-deg/2:1 slopes and 1px diagonal flanks from square corners/dots.
        vec4 s = ToWorkSpace(textureLod(pica_source, centerUv + vec2(stepUv.x, -stepUv.y), 0.0), hasAlpha);
        float matchSH = clamp(1.0 - ColorDist(E, s) * invDenom, 0.0, 1.0);
        s = ToWorkSpace(textureLod(pica_source, centerUv + vec2(-stepUv.x, stepUv.y), 0.0), hasAlpha);
        float matchSV = clamp(1.0 - ColorDist(E, s) * invDenom, 0.0, 1.0);
        float diagSupport = clamp(0.75 * (matchSH + matchSV), 0.0, 1.0);

        if (diagSupport > 0.005) {
            if (bridgeAllow < 0.99) {
                s = ToWorkSpace(textureLod(pica_source, centerUv - vec2(stepUv.x, 0.0), 0.0), hasAlpha);
                float dEoH = ColorDist(E, s);
                s = ToWorkSpace(textureLod(pica_source, centerUv - vec2(0.0, stepUv.y), 0.0), hasAlpha);
                float dEoV = ColorDist(E, s);
                bridgeAllow = max(bridgeAllow, clamp(1.0 - 0.5 * (dEoH + dEoV) * invDenom, 0.0, 1.0));
            }
            float diagStrength = diagGate * diagSupport * bridgeAllow;
            if (diagStrength > 0.005) {
                // Re-read H and V from L1 texture cache only on active diagonal
                // edge pixels so diagTarget never occupies 4 GPRs across flat pixels.
                vec4 diagTarget = 0.5 * E +
                    0.25 * ToWorkSpace(textureLod(pica_source, centerUv + vec2(stepUv.x, 0.0), 0.0), hasAlpha);
                diagTarget +=
                    0.25 * ToWorkSpace(textureLod(pica_source, centerUv + vec2(0.0, stepUv.y), 0.0), hasAlpha);
                outPm = mix(outPm, diagTarget, diagStrength);
            }
        }
    }

    vec3 outRgb = (hasAlpha > 0.5) ? (outPm.rgb / max(outPm.a, 1e-6)) : outPm.rgb;
    pica_color = vec4(clamp(outRgb, 0.0, 1.0), clamp(outPm.a, 0.0, 1.0));
}
