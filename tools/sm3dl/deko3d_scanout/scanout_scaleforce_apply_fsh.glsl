#version 460
// Real-time Maxwell GPU 2-Pass Isotropic ScaleForce - Pass 2 (Apply / Warp).
// Runs at 2x or 4x target resolution into an uncompressed RGBA8 render target.
// Samples the linearly interpolated Pass-1 force field (binding 1, matching
// source wrap mode) to warp 2x2 bilinear weights smoothly along 360-degree
// edges using 5 branchless texture fetches, zero TLD4S instructions, and zero
// early returns (uam lowers early returns in main() to RET instead of EXIT).
layout(binding = 0) uniform sampler2D pica_source;
layout(binding = 1) uniform sampler2D pica_force;
layout(std140, binding = 0) uniform ScaleForceParams {
    vec4 sf_size;  // xy: source width/height, zw: 1.0 / source width/height
    vec4 sf_flags; // x: flip Y (0/1 matching ClipYSwizzleNegates), yzw: reserved
};
layout(location = 0) in vec2 pica_uv;
layout(location = 0) out vec4 pica_color;

void main() {
    vec2 uv = pica_uv;
    if (sf_flags.x != 0.0) {
        uv.y = 1.0 - uv.y;
    }

    vec2 srcPos = uv * sf_size.xy;
    vec2 cellBase = floor(srcPos - vec2(0.5));
    vec2 f = (srcPos - vec2(0.5)) - cellBase;

    // Unpack [-1, 1] force vector encoded with exact zero at 128/255.
    // Pass 1 renders forceView with the exact same sf_flags.x flip so forceView
    // memory orientation matches pica_source 1:1 (row 0 = uv.y 0).
    vec2 force = clamp(textureLod(pica_force, uv, 0.0).xy * (255.0 / 127.0) - vec2(128.0 / 127.0),
                       vec2(-1.0), vec2(1.0));
    vec2 w = clamp(f + force * 1.25, vec2(0.0), vec2(1.0));

    vec2 uv00 = (cellBase + vec2(0.5)) * sf_size.zw;
    vec2 uv11 = uv00 + sf_size.zw;
    vec4 tl = textureLod(pica_source, uv00, 0.0);
    vec4 tr = textureLod(pica_source, vec2(uv11.x, uv00.y), 0.0);
    vec4 bl = textureLod(pica_source, vec2(uv00.x, uv11.y), 0.0);
    vec4 br = textureLod(pica_source, uv11, 0.0);

    vec4 result;
    float maxA = max(max(tl.a, tr.a), max(bl.a, br.a));
    if (maxA < 0.002) {
        // Exact opaque alpha==0 passthrough (and fully transparent exterior).
        vec4 top = mix(tl, tr, w.x);
        vec4 bot = mix(bl, br, w.x);
        result = clamp(mix(top, bot, w.y), vec4(0.0), vec4(1.0));
    } else {
        vec4 tlPm = vec4(tl.rgb * tl.a, tl.a);
        vec4 trPm = vec4(tr.rgb * tr.a, tr.a);
        vec4 blPm = vec4(bl.rgb * bl.a, bl.a);
        vec4 brPm = vec4(br.rgb * br.a, br.a);
        vec4 outPm = mix(mix(tlPm, trPm, w.x), mix(blPm, brPm, w.x), w.y);
        float outA = outPm.a;
        vec3 outRgb;
        if (outA >= 0.002) {
            outRgb = outPm.rgb / outA;
        } else {
            vec3 bleedSum = tlPm.rgb + trPm.rgb + blPm.rgb + brPm.rgb;
            float bleedW = tl.a + tr.a + bl.a + br.a;
            outRgb = bleedSum / max(bleedW, 1e-6);
        }
        result = vec4(clamp(outRgb, vec3(0.0), vec3(1.0)), clamp(outA, 0.0, 1.0));
    }
    pica_color = result;
}
