#version 460
// Direct 2DMS sample-0 box downsample for tiled-to-tiled DirectTargetCopy
// DisplayTransfers (e.g. 512x400 -> 256x200 bloom/glare pyramid seed).
// Samples sample 0 directly from the live MSAA colour target via texelFetch
// (4 taps per output pixel) with integrated FlipY and bottom-edge PoT padding
// clamp, eliminating the full-resolution MSAA resolve + 2D blit round-trip.
//
// uam safety invariants:
// - Zero early return statements inside main() (single pica_color write + EXIT).
// - Pure texelFetch on sampler2DMS (no TLD4S / textureGather, 0 B scratch).
layout(binding = 0) uniform sampler2DMS pica_color_ms;
layout(std140, binding = 0) uniform DirectCopyMsaaParams {
    vec4 p0; // xy: srcOrigin (px), zw: srcScale (srcW/contentW, srcH/contentH)
    vec4 p1; // xy: clampMin (px), zw: clampMax (px)
    vec4 p2; // xy: tapHalf (px), z: contentH (px), w: flipY (1.0 when !FlipVertically)
    vec4 p3; // x: opaqueAlpha (1.0 to force a=1.0), yzw: unused
};
layout(location = 0) out vec4 pica_color;

void main() {
    float clampedY = min(gl_FragCoord.y, p2.z - 0.5);
    float syNorm = (p2.w > 0.5) ? (p2.z - clampedY) : clampedY;
    float cx = p0.x + gl_FragCoord.x * p0.z;
    float cy = p0.y + syNorm * p0.w;
    ivec2 minC = ivec2(p1.xy);
    ivec2 maxC = ivec2(p1.zw);
    int x0 = clamp(int(floor(cx - p2.x)), minC.x, maxC.x);
    int x1 = clamp(int(floor(cx + p2.x)), minC.x, maxC.x);
    int y0 = clamp(int(floor(cy - p2.y)), minC.y, maxC.y);
    int y1 = clamp(int(floor(cy + p2.y)), minC.y, maxC.y);
    vec4 c = (texelFetch(pica_color_ms, ivec2(x0, y0), 0) +
              texelFetch(pica_color_ms, ivec2(x1, y0), 0) +
              texelFetch(pica_color_ms, ivec2(x0, y1), 0) +
              texelFetch(pica_color_ms, ivec2(x1, y1), 0)) * 0.25;
    if (p3.x > 0.5) {
        c.a = 1.0;
    }
    pica_color = c;
}
