#version 460
// Real-time single-pass Maxwell GPU xBRZ Freescale texture upscaler.
// Ported from Azahar Emulator's xBRZ Freescale fragment shader (GPLv2+ /
// Deko3D GLSL 460) for razor-sharp vector-reconstructed diagonal and curved
// edges at 4x (docked) and 2x (handheld) without a Pass-1 force scratch
// target. Supports scissored sub-rectangle draws over a full-target triangle
// so dirty dynamic-atlas regions align to exact source texels.
//
// uam safety invariants:
// - Zero early return statements inside main() (structured if/else with a
//   single pica_color assignment and EXIT at the bottom of main()).
// - Zero TLD4S / textureGather instructions; uses Nearest mip-0 textureLod
//   preserving Repeat / MirroredRepeat / ClampToEdge wrap modes.
// - Premultiplied alpha blending plus transparent-border RGB bleed eliminates
//   dark/magenta fringes on cutout sprites while keeping opaque alpha==0
//   textures intact.
layout(binding = 0) uniform sampler2D pica_source;
layout(std140, binding = 0) uniform ScaleForceParams {
    vec4 sf_size; // xy: source width/height, zw: 1.0 / source width/height
    vec4 sf_out;  // xy: dst width/height, z: scale (dst/src), w: flip Y (0/1)
};
layout(location = 0) in vec2 pica_uv;
layout(location = 0) out vec4 pica_color;

const int BLEND_NONE = 0;
const int BLEND_NORMAL = 1;
const int BLEND_DOMINANT = 2;
const float EQUAL_COLOR_TOLERANCE = 30.0 / 255.0;
const float STEEP_DIRECTION_THRESHOLD = 2.2;
const float DOMINANT_DIRECTION_THRESHOLD = 3.6;
const float INV_SQRT2 = 0.7071067811865475;

float ColorDist(vec4 a, vec4 b, float alphaFloor) {
    // ITU-R BT.2020 YCbCr perceptual color distance.
    const vec3 K = vec3(0.2627, 0.6780, 0.0593);
    const mat3 MATRIX = mat3(K, -0.5 * K.r / (1.0 - K.b), -0.5 * K.g / (1.0 - K.b), 0.5, 0.5,
                             -0.5 * K.g / (1.0 - K.r), -0.5 * K.b / (1.0 - K.r));
    vec4 diff = a - b;
    vec3 ycbcr = diff.rgb * MATRIX;
    float d2 = dot(ycbcr, ycbcr);
    float aa = max(a.a, alphaFloor);
    float ba = max(b.a, alphaFloor);
    return sqrt(aa * ba * d2 + diff.a * diff.a);
}

bool IsPixEqual(vec4 pixA, vec4 pixB, float alphaFloor) {
    return ColorDist(pixA, pixB, alphaFloor) < EQUAL_COLOR_TOLERANCE;
}

float GetLeftRatio(vec2 center, vec2 origin, vec2 direction, float scale) {
    vec2 P0 = center - origin;
    vec2 proj = direction * (dot(P0, direction) / dot(direction, direction));
    vec2 distv = P0 - proj;
    vec2 orth = vec2(-direction.y, direction.x);
    float side = sign(dot(P0, orth));
    float v = side * length(distv * scale);
    return smoothstep(-INV_SQRT2, INV_SQRT2, v);
}

vec4 ToPremul(vec4 c, float alphaFloor) {
    return vec4(c.rgb * max(c.a, alphaFloor), c.a);
}

vec4 SampleTap(vec2 baseCoord, vec2 offset, float alphaFloor) {
    vec4 c = textureLod(pica_source, baseCoord + offset * sf_size.zw, 0.0);
    return c * step(0.002, max(c.a, alphaFloor));
}

#define P(x, y) SampleTap(coord, vec2(float(x), float(y)), alphaFloor)

void main() {
    vec2 uv = pica_uv;
    if (sf_out.w != 0.0) {
        uv.y = 1.0 - uv.y;
    }

    // Snap output pixel center before dividing by integer scale (2 or 4) so
    // sub-texel coordinates are bit-exact across both full-atlas and scissored
    // dirty-tile draws at up to 4096x4096.
    float scale = sf_out.z;
    vec2 dstPx = floor(uv * sf_out.xy) + vec2(0.5);
    vec2 texelPos = dstPx / scale;
    vec2 texelFloor = floor(texelPos);
    vec2 pos = (texelPos - texelFloor) - vec2(0.5);
    vec2 coord = (texelFloor + vec2(0.5)) * sf_size.zw;

    //---------------------------------------
    // Input Pixel Mapping:  -|x|x|x|-
    //                       x|A|B|C|x
    //                       x|D|E|F|x
    //                       x|G|H|I|x
    //                       -|x|x|x|-
    vec4 A = textureLod(pica_source, coord + vec2(-1.0, -1.0) * sf_size.zw, 0.0);
    vec4 B = textureLod(pica_source, coord + vec2( 0.0, -1.0) * sf_size.zw, 0.0);
    vec4 C = textureLod(pica_source, coord + vec2( 1.0, -1.0) * sf_size.zw, 0.0);
    vec4 D = textureLod(pica_source, coord + vec2(-1.0,  0.0) * sf_size.zw, 0.0);
    vec4 E = textureLod(pica_source, coord, 0.0);
    vec4 F = textureLod(pica_source, coord + vec2( 1.0,  0.0) * sf_size.zw, 0.0);
    vec4 G = textureLod(pica_source, coord + vec2(-1.0,  1.0) * sf_size.zw, 0.0);
    vec4 H = textureLod(pica_source, coord + vec2( 0.0,  1.0) * sf_size.zw, 0.0);
    vec4 I = textureLod(pica_source, coord + vec2( 1.0,  1.0) * sf_size.zw, 0.0);

    float maxA = max(max(max(A.a, B.a), max(C.a, D.a)),
                     max(max(E.a, F.a), max(G.a, max(H.a, I.a))));
    float alphaFloor = (maxA < 0.002) ? 1.0 : 0.0;

    A *= step(0.002, max(A.a, alphaFloor));
    B *= step(0.002, max(B.a, alphaFloor));
    C *= step(0.002, max(C.a, alphaFloor));
    D *= step(0.002, max(D.a, alphaFloor));
    E *= step(0.002, max(E.a, alphaFloor));
    F *= step(0.002, max(F.a, alphaFloor));
    G *= step(0.002, max(G.a, alphaFloor));
    H *= step(0.002, max(H.a, alphaFloor));
    I *= step(0.002, max(I.a, alphaFloor));

    // blendResult Mapping: x|y|
    //                      w|z|
    ivec4 blendResult = ivec4(BLEND_NONE, BLEND_NONE, BLEND_NONE, BLEND_NONE);

    // Preprocess bottom-right corner (z)
    if (!((E == F && H == I) || (E == H && F == I))) {
        float dist_H_F = ColorDist(G, E, alphaFloor) + ColorDist(E, C, alphaFloor) +
                         ColorDist(P(0, 2), I, alphaFloor) + ColorDist(I, P(2, 0), alphaFloor) +
                         (4.0 * ColorDist(H, F, alphaFloor));
        float dist_E_I = ColorDist(D, H, alphaFloor) + ColorDist(H, P(1, 2), alphaFloor) +
                         ColorDist(B, F, alphaFloor) + ColorDist(F, P(2, 1), alphaFloor) +
                         (4.0 * ColorDist(E, I, alphaFloor));
        bool dominantGradient = (DOMINANT_DIRECTION_THRESHOLD * dist_H_F) < dist_E_I;
        blendResult.z = ((dist_H_F < dist_E_I) && E != F && E != H)
                            ? ((dominantGradient) ? BLEND_DOMINANT : BLEND_NORMAL)
                            : BLEND_NONE;
    }

    // Preprocess bottom-left corner (w)
    if (!((D == E && G == H) || (D == G && E == H))) {
        float dist_G_E = ColorDist(P(-2, 1), D, alphaFloor) + ColorDist(D, B, alphaFloor) +
                         ColorDist(P(-1, 2), H, alphaFloor) + ColorDist(H, F, alphaFloor) +
                         (4.0 * ColorDist(G, E, alphaFloor));
        float dist_D_H = ColorDist(P(-2, 0), G, alphaFloor) + ColorDist(G, P(0, 2), alphaFloor) +
                         ColorDist(A, E, alphaFloor) + ColorDist(E, I, alphaFloor) +
                         (4.0 * ColorDist(D, H, alphaFloor));
        bool dominantGradient = (DOMINANT_DIRECTION_THRESHOLD * dist_D_H) < dist_G_E;
        blendResult.w = ((dist_G_E > dist_D_H) && E != D && E != H)
                            ? ((dominantGradient) ? BLEND_DOMINANT : BLEND_NORMAL)
                            : BLEND_NONE;
    }

    // Preprocess top-right corner (y)
    if (!((B == C && E == F) || (B == E && C == F))) {
        float dist_E_C = ColorDist(D, B, alphaFloor) + ColorDist(B, P(1, -2), alphaFloor) +
                         ColorDist(H, F, alphaFloor) + ColorDist(F, P(2, -1), alphaFloor) +
                         (4.0 * ColorDist(E, C, alphaFloor));
        float dist_B_F = ColorDist(A, E, alphaFloor) + ColorDist(E, I, alphaFloor) +
                         ColorDist(P(0, -2), C, alphaFloor) + ColorDist(C, P(2, 0), alphaFloor) +
                         (4.0 * ColorDist(B, F, alphaFloor));
        bool dominantGradient = (DOMINANT_DIRECTION_THRESHOLD * dist_B_F) < dist_E_C;
        blendResult.y = ((dist_E_C > dist_B_F) && E != B && E != F)
                            ? ((dominantGradient) ? BLEND_DOMINANT : BLEND_NORMAL)
                            : BLEND_NONE;
    }

    // Preprocess top-left corner (x)
    if (!((A == B && D == E) || (A == D && B == E))) {
        float dist_D_B = ColorDist(P(-2, 0), A, alphaFloor) + ColorDist(A, P(0, -2), alphaFloor) +
                         ColorDist(G, E, alphaFloor) + ColorDist(E, C, alphaFloor) +
                         (4.0 * ColorDist(D, B, alphaFloor));
        float dist_A_E = ColorDist(P(-2, -1), D, alphaFloor) + ColorDist(D, H, alphaFloor) +
                         ColorDist(P(-1, -2), B, alphaFloor) + ColorDist(B, F, alphaFloor) +
                         (4.0 * ColorDist(A, E, alphaFloor));
        bool dominantGradient = (DOMINANT_DIRECTION_THRESHOLD * dist_D_B) < dist_A_E;
        blendResult.x = ((dist_D_B < dist_A_E) && E != D && E != B)
                            ? ((dominantGradient) ? BLEND_DOMINANT : BLEND_NORMAL)
                            : BLEND_NONE;
    }

    vec4 resPm = ToPremul(E, alphaFloor);
    float dEB = ColorDist(E, B, alphaFloor);
    float dED = ColorDist(E, D, alphaFloor);
    float dEF = ColorDist(E, F, alphaFloor);
    float dEH = ColorDist(E, H, alphaFloor);
    float maxBlendRatio = 0.0;

    // Blend bottom-right corner (z)
    if (blendResult.z != BLEND_NONE) {
        float dist_F_G = ColorDist(F, G, alphaFloor);
        float dist_H_C = ColorDist(H, C, alphaFloor);
        bool doLineBlend = (blendResult.z == BLEND_DOMINANT ||
                            !((blendResult.y != BLEND_NONE && !IsPixEqual(E, G, alphaFloor)) ||
                              (blendResult.w != BLEND_NONE && !IsPixEqual(E, C, alphaFloor)) ||
                              (IsPixEqual(G, H, alphaFloor) && IsPixEqual(H, I, alphaFloor) &&
                               IsPixEqual(I, F, alphaFloor) && IsPixEqual(F, C, alphaFloor) &&
                               !IsPixEqual(E, I, alphaFloor))));
        vec2 origin = vec2(0.0, INV_SQRT2);
        vec2 direction = vec2(1.0, -1.0);
        if (doLineBlend) {
            bool haveShallowLine =
                (STEEP_DIRECTION_THRESHOLD * dist_F_G <= dist_H_C) && E != G && D != G;
            bool haveSteepLine =
                (STEEP_DIRECTION_THRESHOLD * dist_H_C <= dist_F_G) && E != C && B != C;
            origin = haveShallowLine ? vec2(0.0, 0.25) : vec2(0.0, 0.5);
            direction.x += haveShallowLine ? 1.0 : 0.0;
            direction.y -= haveSteepLine ? 1.0 : 0.0;
        }
        vec4 blendPix = mix(H, F, step(dEF, dEH));
        float ratio = GetLeftRatio(pos, origin, direction, scale);
        resPm = mix(resPm, ToPremul(blendPix, alphaFloor), ratio);
        maxBlendRatio = max(maxBlendRatio, ratio);
    }

    // Blend bottom-left corner (w)
    if (blendResult.w != BLEND_NONE) {
        float dist_H_A = ColorDist(H, A, alphaFloor);
        float dist_D_I = ColorDist(D, I, alphaFloor);
        bool doLineBlend = (blendResult.w == BLEND_DOMINANT ||
                            !((blendResult.z != BLEND_NONE && !IsPixEqual(E, A, alphaFloor)) ||
                              (blendResult.x != BLEND_NONE && !IsPixEqual(E, I, alphaFloor)) ||
                              (IsPixEqual(A, D, alphaFloor) && IsPixEqual(D, G, alphaFloor) &&
                               IsPixEqual(G, H, alphaFloor) && IsPixEqual(H, I, alphaFloor) &&
                               !IsPixEqual(E, G, alphaFloor))));
        vec2 origin = vec2(-INV_SQRT2, 0.0);
        vec2 direction = vec2(1.0, 1.0);
        if (doLineBlend) {
            bool haveShallowLine =
                (STEEP_DIRECTION_THRESHOLD * dist_H_A <= dist_D_I) && E != A && B != A;
            bool haveSteepLine =
                (STEEP_DIRECTION_THRESHOLD * dist_D_I <= dist_H_A) && E != I && F != I;
            origin = haveShallowLine ? vec2(-0.25, 0.0) : vec2(-0.5, 0.0);
            direction.y += haveShallowLine ? 1.0 : 0.0;
            direction.x += haveSteepLine ? 1.0 : 0.0;
        }
        vec4 blendPix = mix(H, D, step(dED, dEH));
        float ratio = GetLeftRatio(pos, origin, direction, scale);
        resPm = mix(resPm, ToPremul(blendPix, alphaFloor), ratio);
        maxBlendRatio = max(maxBlendRatio, ratio);
    }

    // Blend top-right corner (y)
    if (blendResult.y != BLEND_NONE) {
        float dist_B_I = ColorDist(B, I, alphaFloor);
        float dist_F_A = ColorDist(F, A, alphaFloor);
        bool doLineBlend = (blendResult.y == BLEND_DOMINANT ||
                            !((blendResult.x != BLEND_NONE && !IsPixEqual(E, I, alphaFloor)) ||
                              (blendResult.z != BLEND_NONE && !IsPixEqual(E, A, alphaFloor)) ||
                              (IsPixEqual(I, F, alphaFloor) && IsPixEqual(F, C, alphaFloor) &&
                               IsPixEqual(C, B, alphaFloor) && IsPixEqual(B, A, alphaFloor) &&
                               !IsPixEqual(E, C, alphaFloor))));
        vec2 origin = vec2(INV_SQRT2, 0.0);
        vec2 direction = vec2(-1.0, -1.0);
        if (doLineBlend) {
            bool haveShallowLine =
                (STEEP_DIRECTION_THRESHOLD * dist_B_I <= dist_F_A) && E != I && H != I;
            bool haveSteepLine =
                (STEEP_DIRECTION_THRESHOLD * dist_F_A <= dist_B_I) && E != A && D != A;
            origin = haveShallowLine ? vec2(0.25, 0.0) : vec2(0.5, 0.0);
            direction.y -= haveShallowLine ? 1.0 : 0.0;
            direction.x -= haveSteepLine ? 1.0 : 0.0;
        }
        vec4 blendPix = mix(F, B, step(dEB, dEF));
        float ratio = GetLeftRatio(pos, origin, direction, scale);
        resPm = mix(resPm, ToPremul(blendPix, alphaFloor), ratio);
        maxBlendRatio = max(maxBlendRatio, ratio);
    }

    // Blend top-left corner (x)
    if (blendResult.x != BLEND_NONE) {
        float dist_D_C = ColorDist(D, C, alphaFloor);
        float dist_B_G = ColorDist(B, G, alphaFloor);
        bool doLineBlend = (blendResult.x == BLEND_DOMINANT ||
                            !((blendResult.w != BLEND_NONE && !IsPixEqual(E, C, alphaFloor)) ||
                              (blendResult.y != BLEND_NONE && !IsPixEqual(E, G, alphaFloor)) ||
                              (IsPixEqual(C, B, alphaFloor) && IsPixEqual(B, A, alphaFloor) &&
                               IsPixEqual(A, D, alphaFloor) && IsPixEqual(D, G, alphaFloor) &&
                               !IsPixEqual(E, A, alphaFloor))));
        vec2 origin = vec2(0.0, -INV_SQRT2);
        vec2 direction = vec2(-1.0, 1.0);
        if (doLineBlend) {
            bool haveShallowLine =
                (STEEP_DIRECTION_THRESHOLD * dist_D_C <= dist_B_G) && E != C && F != C;
            bool haveSteepLine =
                (STEEP_DIRECTION_THRESHOLD * dist_B_G <= dist_D_C) && E != G && H != G;
            origin = haveShallowLine ? vec2(0.0, -0.25) : vec2(0.0, -0.5);
            direction.x -= haveShallowLine ? 1.0 : 0.0;
            direction.y += haveSteepLine ? 1.0 : 0.0;
        }
        vec4 blendPix = mix(D, B, step(dEB, dED));
        float ratio = GetLeftRatio(pos, origin, direction, scale);
        resPm = mix(resPm, ToPremul(blendPix, alphaFloor), ratio);
        maxBlendRatio = max(maxBlendRatio, ratio);
    }

    // Hybrid adaptive xBRZ + smooth premultiplied bilinear (0 extra fetches):
    // reuse the already-fetched A..I taps to compute exact continuous bilinear
    // interpolation for low-contrast painted gradients while keeping full xBRZ
    // sharpness on high-contrast outlines, blocks, bricks, pipes, and cutouts.
    bool negX = pos.x < 0.0;
    bool negY = pos.y < 0.0;
    vec2 wBilin = abs(pos);
    vec4 horizTap = negX ? D : F;
    vec4 vertTap = negY ? B : H;
    vec4 diagTap = negX ? (negY ? A : G) : (negY ? C : I);
    vec4 bilinRow0 = mix(ToPremul(E, alphaFloor), ToPremul(horizTap, alphaFloor), wBilin.x);
    vec4 bilinRow1 = mix(ToPremul(vertTap, alphaFloor), ToPremul(diagTap, alphaFloor), wBilin.x);
    vec4 bilinPm = mix(bilinRow0, bilinRow1, wBilin.y);

    float maxD = max(max(dEB, dED), max(dEF, dEH));
    float maxAlphaD = (alphaFloor < 0.5)
                          ? max(max(max(abs(E.a - B.a), abs(E.a - D.a)),
                                    max(abs(E.a - F.a), abs(E.a - H.a))),
                                abs(E.a - diagTap.a))
                          : 0.0;
    float contrast = max(maxD, maxAlphaD * 1.5);
    float edgeWeight = max(smoothstep(0.08, 0.25, contrast),
                           maxBlendRatio * smoothstep(0.04, 0.14, contrast));
    resPm = mix(bilinPm, resPm, edgeWeight);

    vec4 res;
    if (alphaFloor > 0.5) {
        res = resPm;
    } else if (resPm.a >= 0.002) {
        res = vec4(resPm.rgb / resPm.a, resPm.a);
    } else {
        vec3 bleedSum = A.rgb * A.a + B.rgb * B.a + C.rgb * C.a +
                        D.rgb * D.a + E.rgb * E.a + F.rgb * F.a +
                        G.rgb * G.a + H.rgb * H.a + I.rgb * I.a;
        float bleedW = A.a + B.a + C.a + D.a + E.a + F.a + G.a + H.a + I.a;
        res = vec4(bleedSum / max(bleedW, 1e-6), 0.0);
    }

    pica_color = clamp(res, vec4(0.0), vec4(1.0));
}
