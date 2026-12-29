#include "sm3dl_native_pica_fragment_shader_gen.h"
#include "sm3dl_native_pica_source_builder.h"
#include "sm3dl_native_pica_tev_expressions.h"
#include "sm3dl_native_pica_proctex.h"
#include "fast/backends/pica_ab_cycle.h"
#include "fast/sm3dl/pica_fragment_lighting.h"
#include "fast/renderer3ds/pica_texture_program.h"

#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <sstream>
#include <type_traits>
#include <utility>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace Sm3dlNativeGame {
namespace {

constexpr std::array<uint16_t, 6> kTevStageRegisters{
    0x0C0U, 0x0C8U, 0x0D0U, 0x0D8U, 0x0F0U, 0x0F8U};

void SetError(std::string* error, const std::string& message) {
    if (error != nullptr) {
        *error = message;
    }
}

std::string DescribeUnsupportedTev(
    const Sm3dlPicaDrawPacket& packet,
    const Sm3dlPicaDecodedDrawState& state) {
    for (size_t stage = 0; stage < kTevStageRegisters.size(); ++stage) {
        const uint16_t base = kTevStageRegisters[stage];
        const uint32_t sources = packet.Registers[base];
        const uint32_t modifiers = packet.Registers[base + 1U];
        const uint32_t operations = packet.Registers[base + 2U];
        for (size_t input = 0; input < 3U; ++input) {
            const std::array<std::pair<const char*, uint8_t>, 2> inputs{{
                {"color", static_cast<uint8_t>(
                              (sources >> (input * 4U)) & 0xFU)},
                {"alpha", static_cast<uint8_t>(
                              (sources >> (16U + input * 4U)) & 0xFU)},
            }};
            for (const auto& [channel, source] : inputs) {
                const bool knownSource = source <= 0x6U || source == 0xDU ||
                                         source == 0xEU || source == 0xFU;
                if (!knownSource ||
                    (source == 0x3U && state.Textures[0].Enabled &&
                     state.Textures[0].Type != 0U &&
                     state.Textures[0].Type != 2U &&
                     state.Textures[0].Type != 3U &&
                     state.Textures[0].Type < 5U)) {
                    std::ostringstream detail;
                    detail << "PICA TEV stage " << stage << ' ' << channel
                           << " input " << input << " source 0x" << std::hex
                           << static_cast<uint32_t>(source) << std::dec;
                    if (source == 0x3U) {
                        detail << " uses unsupported texture0 type "
                               << static_cast<uint32_t>(state.Textures[0].Type);
                    }
                    return detail.str();
                }
            }
            const uint8_t colorModifier = static_cast<uint8_t>(
                (modifiers >> (input * 4U)) & 0xFU);
            switch (colorModifier) {
            case 0x0U:
            case 0x1U:
            case 0x2U:
            case 0x3U:
            case 0x4U:
            case 0x5U:
            case 0x8U:
            case 0x9U:
            case 0xCU:
            case 0xDU:
                break;
            default: {
                std::ostringstream detail;
                detail << "PICA TEV stage " << stage << " color input "
                       << input << " modifier 0x" << std::hex
                       << static_cast<uint32_t>(colorModifier);
                return detail.str();
            }
            }
        }
        const uint8_t colorOperation =
            static_cast<uint8_t>(operations & 0xFU);
        const uint8_t alphaOperation =
            static_cast<uint8_t>((operations >> 16U) & 0xFU);
        if (colorOperation > 9U) {
            std::ostringstream detail;
            detail << "PICA TEV stage " << stage << " color operation 0x"
                   << std::hex << static_cast<uint32_t>(colorOperation);
            return detail.str();
        }
        if (colorOperation != 7U && alphaOperation > 5U &&
            alphaOperation != 8U && alphaOperation != 9U) {
            std::ostringstream detail;
            detail << "PICA TEV stage " << stage << " alpha operation 0x"
                   << std::hex << static_cast<uint32_t>(alphaOperation);
            return detail.str();
        }
    }
    return "PICA TEV stage uses an unsupported source or operation";
}

uint64_t HashWord(uint64_t hash, uint32_t word) {
    constexpr uint64_t kFnvPrime = 1099511628211ULL;
    for (size_t byte = 0; byte < sizeof(word); ++byte) {
        hash ^= static_cast<uint8_t>(word >> (byte * 8U));
        hash *= kFnvPrime;
    }
    return hash;
}

inline std::array<float, 4> DecodeColor(uint32_t value) noexcept {
    // Bit-exact with static_cast<float>(byte) / 255.0F for all bytes [0, 255]:
    // b / 255 = b / 256 (exact in float32) + b / 65280 (error < 2^-8 ulp).
#if defined(__aarch64__) && defined(__ARM_NEON)
    const uint8x8_t bytes = vreinterpret_u8_u32(vdup_n_u32(value));
    const uint16x4_t u16 = vget_low_u16(vmovl_u8(bytes));
    const float32x4_t f = vcvtq_f32_u32(vmovl_u16(u16));
    const float32x4_t r = vfmaq_f32(
        vmulq_f32(f, vdupq_n_f32(1.0F / 256.0F)),
        f, vdupq_n_f32(1.0F / 65280.0F));
    std::array<float, 4> out;
    vst1q_f32(out.data(), r);
    return out;
#elif defined(__SSE2__)
    const __m128i zero = _mm_setzero_si128();
    __m128i v = _mm_cvtsi32_si128(static_cast<int>(value));
    v = _mm_unpacklo_epi8(v, zero);
    v = _mm_unpacklo_epi16(v, zero);
    const __m128 f = _mm_cvtepi32_ps(v);
    const __m128 r = _mm_add_ps(
        _mm_mul_ps(f, _mm_set1_ps(1.0F / 256.0F)),
        _mm_mul_ps(f, _mm_set1_ps(1.0F / 65280.0F)));
    std::array<float, 4> out;
    _mm_storeu_ps(out.data(), r);
    return out;
#else
    const auto conv = [](uint32_t b) noexcept {
        const float f = static_cast<float>(b);
        return f * (1.0F / 256.0F) + f * (1.0F / 65280.0F);
    };
    return {
        conv(value & 0xFFU),
        conv((value >> 8U) & 0xFFU),
        conv((value >> 16U) & 0xFFU),
        conv((value >> 24U) & 0xFFU),
    };
#endif
}

inline float DecodeFloat16(uint32_t raw) noexcept {
    constexpr uint32_t kExponentMask = 0x1FU;
    constexpr uint32_t kMantissaMask = 0x3FFU;
    const uint32_t sign = (raw & 0x8000U) << 16U;
    const uint32_t exponent = (raw >> 10U) & kExponentMask;
    const uint32_t mantissa = raw & kMantissaMask;
    if (exponent != 0U && exponent != kExponentMask) {
        return std::bit_cast<float>(sign | ((exponent + 112U) << 23U) |
                                     (mantissa << 13U));
    }
    if (exponent == 0U) {
        if (mantissa == 0U) {
            return std::bit_cast<float>(sign);
        }
        constexpr float kSubnormalScale = std::bit_cast<float>((127U - 24U) << 23U);
        const float value = static_cast<float>(mantissa) * kSubnormalScale;
        return std::bit_cast<float>(std::bit_cast<uint32_t>(value) | sign);
    }
    const float value = mantissa == 0U
                            ? std::numeric_limits<float>::infinity()
                            : std::numeric_limits<float>::quiet_NaN();
    return sign != 0U ? -value : value;
}

std::string Shadow2dHelpers(const Sm3dlPicaDecodedDrawState& state) {
    if (!state.Textures[0].Enabled || state.Textures[0].Type != 2U) {
        return {};
    }
    return R"glsl(
uvec2 pica_decode_shadow2d(uint pixel) {
    return uvec2(pixel >> 8u, pixel & 0xffu);
}
float pica_compare_shadow2d(uint pixel, uint z) {
    uvec2 value = pica_decode_shadow2d(pixel);
    return value.x > z ? float(value.y) * (1.0 / 255.0) : 0.0;
}
float pica_sample_shadow2d_texel(ivec2 coordinate, uint z) {
    ivec2 size = textureSize(pica_texture0, 0);
    if (any(lessThan(coordinate, ivec2(0))) ||
        any(greaterThanEqual(coordinate, size))) {
        return 1.0;
    }
    return pica_compare_shadow2d(
        texelFetch(pica_texture0, coordinate, 0).x, z);
}
vec4 pica_sample_shadow2d(vec2 uv, float w) {
    if (fragment_uniforms.shadow_orthographic == 0) {
        uv /= w;
    }
    uint z = uint(max(
        0, int(min(abs(w), 1.0) * 16777215.0) -
               fragment_uniforms.shadow_texture_bias));
    vec2 coordinate = vec2(textureSize(pica_texture0, 0)) * uv - vec2(0.5);
    ivec2 base = ivec2(floor(coordinate));
    vec2 factor = fract(coordinate);
    vec4 samples = vec4(
        pica_sample_shadow2d_texel(base, z),
        pica_sample_shadow2d_texel(base + ivec2(1, 0), z),
        pica_sample_shadow2d_texel(base + ivec2(0, 1), z),
        pica_sample_shadow2d_texel(base + ivec2(1, 1), z));
    vec2 vertical = mix(samples.xy, samples.zw, factor.yy);
    return vec4(mix(vertical.x, vertical.y, factor.x));
}
)glsl";
}

std::string ShadowWriteHelpers(const Sm3dlPicaDecodedDrawState& state) {
    if (state.OutputMerger.FragmentOperationMode != 3U) {
        return {};
    }
    return R"glsl(
uint pica_encode_shadow2d(uvec2 pixel) {
    return (pixel.x << 8u) | pixel.y;
}
uint pica_update_shadow2d(uint pixel, uint depth24, uint penumbra8) {
    uvec2 reference = uvec2(pixel >> 8u, pixel & 0xffu);
    if (depth24 < reference.x) {
        if (penumbra8 == 0u) {
            reference.x = depth24;
        } else {
            float divisor = fragment_uniforms.shadow_bias_constant +
                fragment_uniforms.shadow_bias_linear *
                    float(depth24) / float(reference.x);
            penumbra8 = uint(float(penumbra8) / divisor);
            reference.y = min(penumbra8, reference.y);
        }
    }
    return pica_encode_shadow2d(reference);
}
)glsl";
}

std::string TextureSampleExpression(
    size_t texture, const Sm3dlPicaDecodedDrawState& state,
    bool& supported) {
    if (texture >= state.Textures.size()) {
        supported = false;
        return "vec4(0.0)";
    }
    if (!state.Textures[texture].Enabled) {
        return "vec4(0.0)";
    }
    const size_t coordinate =
        texture == 2U && state.Texture2UsesCoordinate1 ? 1U : texture;
    if (texture == 0U && state.Textures[texture].Type == 3U) {
        return "textureProj(pica_texture0, vec3(pica_texcoord0.x, "
               "pica_texcoord0_w - pica_texcoord0.y, "
               "pica_texcoord0_w))";
    }
    if (texture == 0U && state.Textures[texture].Type == 2U) {
        return "pica_sample_shadow2d(pica_texcoord0, pica_texcoord0_w)";
    }
    if (texture == 0U && state.Textures[texture].Type >= 5U) {
        return "vec4(0.0)";
    }
    if (texture == 0U && state.Textures[texture].Type != 0U) {
        supported = false;
        return "vec4(0.0)";
    }
    const std::string texcoord =
        "pica_texcoord" + std::to_string(coordinate);
    return "pica_sample_texture" + std::to_string(texture) +
           "(vec2(" + texcoord + ".x, 1.0 - " + texcoord + ".y))";
}

std::string_view HoistedSourceExpressionView(
    uint8_t source, size_t stage, const Sm3dlPicaDecodedDrawState& state,
    bool procTexEnabled) noexcept {
    static constexpr std::array<std::string_view, 3> kHoistedTexNames{
        "pica_tex_sample0", "pica_tex_sample1", "pica_tex_sample2"};
    static constexpr std::array<std::string_view, 6> kTevConstNames{
        "fragment_uniforms.tev_constants[0]",
        "fragment_uniforms.tev_constants[1]",
        "fragment_uniforms.tev_constants[2]",
        "fragment_uniforms.tev_constants[3]",
        "fragment_uniforms.tev_constants[4]",
        "fragment_uniforms.tev_constants[5]"};
    switch (source) {
    case 0x0:
        return "rounded_primary_color";
    case 0x1:
        return "primary_fragment_color";
    case 0x2:
        return "secondary_fragment_color";
    case 0x3:
    case 0x4:
    case 0x5: {
        const size_t texture = source - 0x3U;
        if (texture >= state.Textures.size() ||
            !state.Textures[texture].Enabled ||
            (texture == 0U && state.Textures[0].Type >= 5U)) {
            return "vec4(0.0)";
        }
        return kHoistedTexNames[texture];
    }
    case 0x6:
        return procTexEnabled ? "pica_proctex_sample" : "vec4(0.0)";
    case 0xD:
        return "combiner_buffer";
    case 0xE:
        return stage < kTevConstNames.size() ? kTevConstNames[stage] : "vec4(0.0)";
    case 0xF:
        return "combiner_output";
    default:
        return "vec4(0.0)";
    }
}

using TevExpressions::ColorModifier;
using TevExpressions::AlphaModifier;
using TevExpressions::ColorOperation;
using TevExpressions::AlphaOperation;

std::string AlphaDiscardCondition(uint8_t function) {
    switch (function) {
    case 0:
        return "true";
    case 1:
        return "false";
    case 2:
        return "alpha_byte != fragment_uniforms.alpha_reference";
    case 3:
        return "alpha_byte == fragment_uniforms.alpha_reference";
    case 4:
        return "alpha_byte >= fragment_uniforms.alpha_reference";
    case 5:
        return "alpha_byte > fragment_uniforms.alpha_reference";
    case 6:
        return "alpha_byte <= fragment_uniforms.alpha_reference";
    case 7:
        return "alpha_byte < fragment_uniforms.alpha_reference";
    default:
        return "false";
    }
}

uint8_t TevOperationInputMask(uint8_t operation) {
    switch (operation) {
    case 0U:
        return 0x1U;
    case 1U:
    case 2U:
    case 3U:
    case 5U:
    case 6U:
    case 7U:
        return 0x3U;
    case 4U:
    case 8U:
    case 9U:
        return 0x7U;
    default:
        return 0U;
    }
}

uint8_t SampledTextureMask(
    const std::array<uint8_t, 3>& sources, uint8_t inputMask,
    const Sm3dlPicaDecodedDrawState& state) {
    uint8_t result = 0U;
    for (size_t input = 0U; input < sources.size(); ++input) {
        if ((inputMask & (1U << input)) == 0U || sources[input] < 0x3U ||
            sources[input] > 0x5U) {
            continue;
        }
        const size_t texture = sources[input] - 0x3U;
        if (!state.Textures[texture].Enabled ||
            (texture == 0U && state.Textures[texture].Type >= 5U)) {
            continue;
        }
        result |= static_cast<uint8_t>(1U << texture);
    }
    return result;
}

bool InputMaskReferencesSource(
    const std::array<uint8_t, 3>& sources, uint8_t inputMask,
    uint8_t source) {
    for (size_t input = 0U; input < sources.size(); ++input) {
        if ((inputMask & (1U << input)) != 0U &&
            sources[input] == source) {
            return true;
        }
    }
    return false;
}

size_t StreamOffset(const PicaShaderSourceBuilder& stream) noexcept {
    return stream.Offset();
}

bool IsSourceSupported(uint8_t source, const Sm3dlPicaDecodedDrawState& state) noexcept {
    switch (source) {
    case 0x0:
    case 0x1:
    case 0x2:
    case 0x6:
    case 0xD:
    case 0xE:
    case 0xF:
        return true;
    case 0x3:
    case 0x4:
    case 0x5: {
        const size_t texture = source - 0x3U;
        if (texture >= state.Textures.size()) {
            return false;
        }
        if (!state.Textures[texture].Enabled) {
            return true;
        }
        if (texture == 0U && state.Textures[0].Type != 0U &&
            state.Textures[0].Type != 2U && state.Textures[0].Type != 3U &&
            state.Textures[0].Type < 5U) {
            return false;
        }
        return true;
    }
    default:
        return false;
    }
}

bool IsColorModifierSupported(uint8_t modifier) noexcept {
    return modifier < 16U && ((0x333FU >> modifier) & 1U) != 0U;
}

bool IsAlphaModifierSupported(uint8_t modifier) noexcept {
    return modifier <= 7U;
}

bool IsColorOperationSupported(uint8_t operation) noexcept {
    return operation <= 9U;
}

bool IsAlphaOperationSupported(uint8_t operation) noexcept {
    return operation <= 9U && operation != 6U && operation != 7U;
}

bool IsTextureUnitSupported(size_t texture, const Sm3dlPicaDecodedDrawState& state) noexcept {
    if (texture >= state.Textures.size()) {
        return false;
    }
    if (!state.Textures[texture].Enabled) {
        return true;
    }
    if (texture == 0U && state.Textures[0].Type != 0U &&
        state.Textures[0].Type != 2U && state.Textures[0].Type != 3U &&
        state.Textures[0].Type < 5U) {
        return false;
    }
    return true;
}

struct ResolvedFragmentDialect {
    bool FastMath = false;
    bool FastMathV8 = false;
    bool FastMathV9 = false;
    bool FastMathV10 = false;
    bool Deko3dHw = false;
};

ResolvedFragmentDialect ResolveFragmentDialect(Sm3dlPicaFastMathDialect dialect) noexcept {
    switch (dialect) {
    case Sm3dlPicaFastMathDialect::ForceFastV7:
        return {true, false, false, false, false};
    case Sm3dlPicaFastMathDialect::ForceFastV8:
        return {true, true, false, false, false};
    case Sm3dlPicaFastMathDialect::ForceFastV9:
        return {true, true, true, false, true};
    case Sm3dlPicaFastMathDialect::ForceFastV10:
        return {true, true, true, true, true};
    case Sm3dlPicaFastMathDialect::ForceExact:
        return {false, false, false, false, false};
    case Sm3dlPicaFastMathDialect::GlobalDefault:
    default:
        return {
            TevExpressions::FragmentFastMath(),
            TevExpressions::FragmentFastMathV8(),
            TevExpressions::FragmentFastMathV9(),
            TevExpressions::FragmentFastMathV10(),
            TevExpressions::FragmentDeko3dHwFeaturesEnabled(),
        };
    }
}

struct SpecializedStagePlan {
    std::array<uint8_t, 3> ColorSources{};
    std::array<uint8_t, 3> AlphaSources{};
    std::array<uint8_t, 3> ColorModifiers{};
    std::array<uint8_t, 3> AlphaModifiers{};
    uint8_t ColorOperation = 0U;
    uint8_t AlphaOperation = 0U;
    uint8_t ColorInputMask = 0U;
    uint8_t AlphaInputMask = 0U;
    uint32_t ColorScale = 1U;
    uint32_t AlphaScale = 1U;
    bool RawWriteBufRgb = false;
    bool RawWriteBufAlpha = false;
    bool PassThroughRgb = false;
    bool PassThroughAlpha = false;
    bool ComputeRgb = false;
    bool ComputeAlpha = false;
    bool WriteBufRgb = false;
    bool WriteBufAlpha = false;
    bool AdvanceBufRgb = false;
    bool AdvanceBufAlpha = false;
};

// Strictly proven pre-lighting early alpha-kill eligibility for depth-writing
// lit cutouts on v10 Deko3D: hoisted alpha evaluation and discard run before
// fragment lighting and RGB TEV stages whenever alpha depends exclusively on
// non-lighting, non-proctex, non-RGB-combiner inputs and RGB stages observe
// the exact same combiner_output.a / combiner_buffer.a values.
bool CanHoistPicaEarlyAlphaKill(
    bool parametric,
    bool useV10Deko3d,
    bool effectiveAlphaTest,
    bool materialLighting,
    uint8_t fragmentOperationMode,
    bool procTexEnabled,
    bool liveProcTex,
    bool shadowProcTexReferenced,
    const std::array<SpecializedStagePlan, 6>& stages) noexcept {
    if (parametric || !useV10Deko3d || !effectiveAlphaTest || !materialLighting ||
        fragmentOperationMode == 3U) {
        return false;
    }
    // Procedural texture sampling uses dFdx/dFdy; never execute it after discard.
    if (procTexEnabled && (liveProcTex || shadowProcTexReferenced)) {
        return false;
    }
    const auto colorModReadsAlpha = [](uint8_t mod) noexcept {
        return (mod & 0xEU) == 2U;
    };
    for (size_t stage = 0U; stage < stages.size(); ++stage) {
        const auto& sp = stages[stage];
        if (sp.ComputeAlpha) {
            // DOT3_RGBA derives alpha from RGB dot product.
            if (sp.ColorOperation == 7U) {
                return false;
            }
            for (size_t inp = 0U; inp < 3U; ++inp) {
                if ((sp.AlphaInputMask & (1U << inp)) == 0U) {
                    continue;
                }
                const uint8_t src = sp.AlphaSources[inp];
                const uint8_t mod = sp.AlphaModifiers[inp];
                if (src == 0x1U || src == 0x2U || src == 0x6U) {
                    return false;
                }
                if ((src == 0xFU || src == 0xDU) && mod >= 2U) {
                    return false;
                }
                if (src != 0x0U && src != 0x3U && src != 0x4U && src != 0x5U &&
                    src != 0xDU && src != 0xEU && src != 0xFU) {
                    return false;
                }
            }
        }
        if (sp.ComputeRgb) {
            for (size_t inp = 0U; inp < 3U; ++inp) {
                if ((sp.ColorInputMask & (1U << inp)) == 0U) {
                    continue;
                }
                const uint8_t src = sp.ColorSources[inp];
                const uint8_t mod = sp.ColorModifiers[inp];
                if (!colorModReadsAlpha(mod)) {
                    continue;
                }
                if (src == 0xFU) {
                    for (size_t later = stage; later < stages.size(); ++later) {
                        if (stages[later].ComputeAlpha) {
                            return false;
                        }
                    }
                } else if (src == 0xDU) {
                    for (size_t later = stage; later < stages.size(); ++later) {
                        if (stages[later].AdvanceBufAlpha) {
                            return false;
                        }
                    }
                }
            }
        }
    }
    return true;
}

} // namespace

bool Sm3dlPicaFragmentDepthIsRasterDepth(const Sm3dlPicaDecodedDrawState& state, Sm3dlPicaTevMode mode) {
    // Z-buffering with scale -1 and offset 0 makes the PICA depth
    // (-z/w * -1 + 0) bit-identical to the rasterized depth, so a specialized
    // program leaves depth to fixed function and keeps early depth testing.
    // The parametric (always-available) programs keep their single explicit
    // form: it writes the same depth, and their built-in artifacts stay valid.
    return mode == Sm3dlPicaTevMode::Specialized && state.OutputMerger.FragmentOperationMode != 3U &&
           state.Viewport.ZBuffering && state.Viewport.DepthRange == -1.0F && state.Viewport.NearPlane == 0.0F;
}

bool Sm3dlPicaFragmentDepthCanFoldToViewport(
    const Sm3dlPicaDrawPacket& packet,
    const Sm3dlPicaDecodedDrawState& state,
    Sm3dlPicaTevMode mode,
    bool usesBeforeDepthHook,
    bool z24DepthFormat) {
    if (mode != Sm3dlPicaTevMode::Specialized ||
        state.OutputMerger.FragmentOperationMode == 3U ||
        !state.Viewport.ZBuffering) {
        return false;
    }
    if (state.Viewport.DepthRange == -1.0F && state.Viewport.NearPlane == 0.0F) {
        return true;
    }
    if (usesBeforeDepthHook) {
        return false;
    }
    const float nearZ = state.Viewport.NearPlane;
    const float farZ = state.Viewport.NearPlane - state.Viewport.DepthRange;
    if (!std::isfinite(state.Viewport.DepthRange) || !std::isfinite(nearZ) || !std::isfinite(farZ)) {
        return false;
    }
    if (nearZ >= 0.0F && nearZ <= 1.0F && farZ >= 0.0F && farZ <= 1.0F) {
        return true;
    }
    if (!z24DepthFormat || state.Viewport.DepthRange != -1.0F || nearZ == 0.0F) {
        return false;
    }
    // Symmetric in the sign of NearPlane; the backend scales the offset into
    // depth-bias units and never alters this decision.
    const uint32_t fogMode = packet.Registers[0x0E0U] & 7U;
    if (fogMode == 0U) {
        return std::fabs(nearZ) <= kSm3dlPicaMaxFoldedDepthBiasNearPlane;
    }
    if (fogMode == 5U) {
        return std::fabs(nearZ) <= kSm3dlPicaMaxFoldedFogDepthBiasNearPlane;
    }
    return false;
}

bool Sm3dlPicaFragmentOutputAlphaDead(
    const Sm3dlPicaDrawPacket& packet,
    const Sm3dlPicaDecodedDrawState& state,
    Sm3dlPicaTevMode mode) {
    if (mode != Sm3dlPicaTevMode::Specialized ||
        state.OutputMerger.FragmentOperationMode != 0U ||
        state.Viewport.GlyphOutline > 0.0F) {
        return false;
    }
    const uint32_t alphaTest = packet.Registers[0x104U];
    const bool alphaTestEnabled = (alphaTest & 1U) != 0U;
    const uint8_t alphaFunction = static_cast<uint8_t>((alphaTest >> 4U) & 7U);
    if (alphaTestEnabled && alphaFunction != 1U) {
        return false;
    }
    const bool writesRgb = (state.OutputMerger.ColorWriteMask & 0x7U) != 0U;
    const bool writesAlpha = (state.OutputMerger.ColorWriteMask & 0x8U) != 0U;
    // PICA GPUREG_COLORBUFFER_FORMAT: 0=RGBA8, 1=RGB8, 2=RGBA5551, 3=RGB565, 4=RGBA4.
    const bool fbHasAlpha =
        state.Framebuffer.ColorFormat != 1U && state.Framebuffer.ColorFormat != 3U;
    if (!writesRgb || (writesAlpha && fbHasAlpha)) {
        return false;
    }
    if (state.OutputMerger.Blend.Enabled) {
        const auto readsSrcAlpha = [](Sm3dlPicaBlendFactor factor) noexcept {
            return factor == Sm3dlPicaBlendFactor::SourceAlpha ||
                   factor == Sm3dlPicaBlendFactor::OneMinusSourceAlpha ||
                   factor == Sm3dlPicaBlendFactor::SourceAlphaSaturate;
        };
        if (readsSrcAlpha(state.OutputMerger.Blend.SourceColor) ||
            readsSrcAlpha(state.OutputMerger.Blend.DestinationColor)) {
            return false;
        }
    }
    return true;
}

bool Sm3dlPicaCanUseRopAlphaTest(
    const Sm3dlPicaDrawPacket& packet,
    const Sm3dlPicaDecodedDrawState& state,
    Sm3dlPicaTevMode mode,
    bool postModifiesAlpha) {
    if (mode != Sm3dlPicaTevMode::Specialized ||
        state.OutputMerger.FragmentOperationMode != 0U ||
        postModifiesAlpha ||
        state.Viewport.GlyphOutline > 0.0F) {
        return false;
    }
    const auto& om = state.OutputMerger;
    if (om.Depth.WriteEnabled) {
        return false;
    }
    const bool stencilWrites =
        om.Stencil.Enabled && om.Stencil.WriteMask != 0U &&
        (om.Stencil.Fail != Sm3dlPicaStencilAction::Keep ||
         om.Stencil.DepthFail != Sm3dlPicaStencilAction::Keep ||
         om.Stencil.Pass != Sm3dlPicaStencilAction::Keep);
    if (stencilWrites) {
        return false;
    }
    const uint32_t alphaTest = packet.Registers[0x104U];
    const bool alphaTestEnabled = (alphaTest & 1U) != 0U;
    if (!alphaTestEnabled) {
        return false;
    }
    const uint8_t alphaFunction = static_cast<uint8_t>((alphaTest >> 4U) & 7U);
    const bool isLessOrLequal = alphaFunction == 4U || alphaFunction == 5U;
    const bool isGreaterOrGequal = alphaFunction == 6U || alphaFunction == 7U;
    if (!isLessOrLequal && !isGreaterOrGequal) {
        return false;
    }
    if (isLessOrLequal && om.Blend.Enabled && !om.Stencil.Enabled) {
        using E = Sm3dlPicaBlendEquation;
        using F = Sm3dlPicaBlendFactor;
        const auto& b = om.Blend;
        const bool identity =
            b.ColorEquation == E::Add && b.AlphaEquation == E::Add &&
            b.SourceColor == F::One && b.DestinationColor == F::Zero &&
            b.SourceAlpha == F::One && b.DestinationAlpha == F::Zero;
        const bool alphaZeroCandidate =
            !identity && b.ColorEquation == E::Add && b.AlphaEquation == E::Add &&
            b.SourceColor == F::SourceAlpha &&
            (b.DestinationColor == F::One ||
             b.DestinationColor == F::OneMinusSourceAlpha) &&
            ((om.ColorWriteMask & 0x8U) == 0U ||
             b.DestinationAlpha == F::One ||
             b.DestinationAlpha == F::OneMinusSourceAlpha);
        if (alphaZeroCandidate) {
            return false;
        }
    }
    return true;
}

uint64_t ComputeSm3dlPicaFragmentShaderStateKey(
    const Sm3dlPicaDrawPacket& packet,
    const Sm3dlPicaDecodedDrawState& state, Sm3dlPicaTevMode mode,
    Sm3dlPicaFastMathDialect dialect) {
    const ResolvedFragmentDialect resolved = ResolveFragmentDialect(dialect);
    const bool useFoldedDepth = resolved.FastMathV9 && resolved.Deko3dHw;
    const bool rasterDepth =
        useFoldedDepth ? Sm3dlPicaFragmentDepthCanFoldToViewport(packet, state, mode)
                       : Sm3dlPicaFragmentDepthIsRasterDepth(state, mode);
    const bool ropAlphaTestHandled =
        useFoldedDepth && Sm3dlPicaCanUseRopAlphaTest(packet, state, mode);
    const bool deadOpaqueAlpha =
        resolved.FastMathV9 && Sm3dlPicaFragmentOutputAlphaDead(packet, state, mode);

    constexpr uint64_t kFnvOffset = 1469598103934665603ULL;
    // Version the compiler semantics, not just the input register values.
    uint64_t key = HashWord(kFnvOffset, 0x54455605U);
    key = HashWord(key, packet.Registers[0x080U]);
    key = HashWord(key, static_cast<uint32_t>(mode));
    if (rasterDepth)
        key = HashWord(key, 0x5A524153U);
    key = HashWord(key, packet.Registers[0x08FU] & 1U);
    const bool lightingEnabled = Sm3dlPicaFragmentLightingEnabled(packet);
    if (lightingEnabled) {
        const uint64_t lightingKey =
            ComputeSm3dlPicaFragmentLightingStructuralKey(packet);
        key = HashWord(key, static_cast<uint32_t>(lightingKey));
        key = HashWord(key, static_cast<uint32_t>(lightingKey >> 32U));
    }
    key = HashWord(key, packet.Registers[0x0E0U] & 0x0001FF07U);
    key = HashWord(key, (packet.Registers[0x104U] & 0x71U) |
                            (ropAlphaTestHandled ? (1U << 8U) : 0U));
    key = HashWord(key, packet.Registers[0x100U] & 3U);
    for (uint16_t base : kTevStageRegisters) {
        key = HashWord(key, packet.Registers[base]);
        key = HashWord(key, packet.Registers[base + 1U]);
        key = HashWord(key, packet.Registers[base + 2U]);
        key = HashWord(key, packet.Registers[base + 4U]);
    }
    key = HashWord(key, state.Textures[0].Type);
    if (deadOpaqueAlpha) {
        key = HashWord(key, 0x44454141U);
    }
    if ((packet.Registers[0x080U] & (1U << 10U)) != 0U) {
        bool shadowProcTexReferenced = false;
        if (lightingEnabled) {
            const auto& lighting =
                Fast::Sm3dl::DecodePicaFragmentLighting(packet.Registers);
            shadowProcTexReferenced =
                lighting.ShadowFactorEnabled && lighting.ShadowTextureUnit == 3U;
        }
        if (Sm3dlPicaReferencesProceduralTexture(packet) ||
            shadowProcTexReferenced) {
            for (uint16_t reg = 0x0A8U; reg <= 0x0ADU; ++reg) {
                key = HashWord(key, packet.Registers[reg]);
            }
            const auto hashTable = [&key](const auto& table) {
                for (const uint32_t word : table) {
                    key = HashWord(key, word);
                }
            };
            hashTable(packet.ProcTexLuts.Noise);
            hashTable(packet.ProcTexLuts.ColorMap);
            hashTable(packet.ProcTexLuts.AlphaMap);
            hashTable(packet.ProcTexLuts.Color);
            hashTable(packet.ProcTexLuts.ColorDifference);
        }
    }
    return key;
}

void PopulateSm3dlPicaFragmentUniformState(
    const Sm3dlPicaDrawPacket& packet,
    Sm3dlPicaFragmentUniformState& uniforms) {
    PopulateSm3dlPicaFragmentUniformState(packet, uniforms, nullptr, nullptr, 0U);
}

void PopulateSm3dlPicaFragmentUniformState(
    const Sm3dlPicaDrawPacket& packet,
    Sm3dlPicaFragmentUniformState& uniforms,
    const Fast::Renderer3ds::PicaTevProgram* cachedTevProgram,
    const Fast::Renderer3ds::PicaLightingProgram* cachedLightingProgram,
    uint64_t cachedProgramRevision,
    bool skipDisabledLighting,
    bool skipProgramUniforms) {
    const uint32_t* page4 = packet.Registers.PageData(0x080U >> 5U);
    const uint32_t* page5 = packet.Registers.PageData(0x0A0U >> 5U);
    const uint32_t* page6 = packet.Registers.PageData(0x0C0U >> 5U);
    const uint32_t* page7 = packet.Registers.PageData(0x0E0U >> 5U);
    const uint32_t* page8 = packet.Registers.PageData(0x100U >> 5U);
    const uint32_t* page9 = packet.Registers.PageData(0x120U >> 5U);
    uniforms.TevConstants[0] = DecodeColor(page6[(0x0C0U + 3U) & 31U]);
    uniforms.TevConstants[1] = DecodeColor(page6[(0x0C8U + 3U) & 31U]);
    uniforms.TevConstants[2] = DecodeColor(page6[(0x0D0U + 3U) & 31U]);
    uniforms.TevConstants[3] = DecodeColor(page6[(0x0D8U + 3U) & 31U]);
    uniforms.TevConstants[4] = DecodeColor(page7[(0x0F0U + 3U) & 31U]);
    uniforms.TevConstants[5] = DecodeColor(page7[(0x0F8U + 3U) & 31U]);
    uniforms.CombinerBufferColor = DecodeColor(page7[0x0FDU & 31U]);
    const uint32_t reg104 = page8[0x104U & 31U];
    uniforms.AlphaReference =
        static_cast<int32_t>((reg104 >> 8U) & 0xFFU);
    const uint32_t reg08B = page4[0x08BU & 31U];
    uniforms.ShadowTextureBias = static_cast<int32_t>(reg08B & 0x00FFFFFEU);
    uniforms.ShadowOrthographic = static_cast<int32_t>(reg08B & 1U);
    const uint32_t reg130 = page9[0x130U & 31U];
    if (reg130 == 0U) {
        uniforms.ShadowBiasConstant = 0.0F;
        uniforms.ShadowBiasLinear = 0.0F;
    } else {
        uniforms.ShadowBiasConstant = DecodeFloat16(reg130);
        uniforms.ShadowBiasLinear = DecodeFloat16(reg130 >> 16U);
    }
    uniforms.FogColor = DecodeColor(page7[0x0E1U & 31U]);
    const uint32_t lod0 = page4[0x084U & 31U] & 0x1FFFU;
    const uint32_t lod1 = page4[0x094U & 31U] & 0x1FFFU;
    const uint32_t lod2 = page4[0x09CU & 31U] & 0x1FFFU;
    if ((lod0 | lod1 | lod2) == 0U) {
        uniforms.TextureLodBias = {0.0F, 0.0F, 0.0F, 0.0F};
    } else {
        const auto decodeLod = [](uint32_t raw) noexcept {
            const int32_t signedRaw = (raw & 0x1000U) != 0U
                                          ? static_cast<int32_t>(raw) - 0x2000
                                          : static_cast<int32_t>(raw);
            return static_cast<float>(signedRaw) * (1.0F / 256.0F);
        };
        uniforms.TextureLodBias = {
            decodeLod(lod0), decodeLod(lod1), decodeLod(lod2), 0.0F};
    }
    if (packet.FogLut.IsZero()) {
        uniforms.FogLut.ResetToZero();
    } else {
        struct FogLutDecodeMemo {
            uint64_t RawIdentity = 0U;
            Sm3dlPicaFragmentUniformState::FogLutType Decoded;
        };
        thread_local FogLutDecodeMemo fogMemo;
        const uint64_t rawIdentity = packet.FogLut.MutationIdentity();
        if (rawIdentity != 0U && fogMemo.RawIdentity == rawIdentity) {
            uniforms.FogLut = fogMemo.Decoded;
        } else {
            Sm3dlPicaFragmentUniformState::FogLutType decoded;
            const auto& rawLut = packet.FogLut.Values();
            auto& dstLut = decoded.Mutable();
            for (size_t index = 0; index < rawLut.size(); ++index) {
                const uint32_t raw = rawLut[index];
                const uint32_t value = (raw >> 13U) & 0x7FFU;
                const uint32_t differenceBits = raw & 0x1FFFU;
                const int32_t difference =
                    (differenceBits & 0x1000U) != 0U
                        ? static_cast<int32_t>(differenceBits | 0xFFFFE000U)
                        : static_cast<int32_t>(differenceBits);
                dstLut[index] = {
                    static_cast<float>(value) / 2047.0F,
                    static_cast<float>(difference) / 2047.0F};
            }
            if (std::memcmp(
                    &dstLut,
                    &Sm3dlPicaFragmentUniformState::FogLutType::ZeroArray(),
                    sizeof(dstLut)) == 0) {
                decoded.ResetToZero();
            } else {
                decoded.MarkCleanFinite();
            }
            fogMemo.RawIdentity = rawIdentity;
            fogMemo.Decoded = decoded;
            uniforms.FogLut = std::move(decoded);
        }
    }
    const bool lightingDisabled =
        skipDisabledLighting &&
        !Fast::Sm3dl::IsPicaFragmentLightingEnabled(packet.Registers);
    const Fast::Sm3dl::PicaFragmentLightingState* decodedLighting = nullptr;
    if (lightingDisabled) {
        uniforms.LightingRevision = kSm3dlPicaLightingDisabledRevision;
    } else {
        uint64_t lightingRevision = 0U;
        bool lightingFloatsClean = false;
        const auto& lighting = Fast::Sm3dl::DecodePicaFragmentLighting(
            packet.Registers, lightingRevision, &lightingFloatsClean);
        decodedLighting = &lighting;
        if (lightingRevision != 0U) {
            if ((uniforms.LightingRevision & ~kSm3dlPicaLightingRevisionCleanBit) !=
                lightingRevision) {
                struct PackedLightingSlot {
                    uint64_t Revision = 0U;
                    Sm3dlPicaFragmentLightingUniformState Packed{};
                };
                thread_local std::unique_ptr<std::array<PackedLightingSlot, 32U>>
                    lightingMemo;
                if (lightingMemo == nullptr) [[unlikely]] {
                    lightingMemo =
                        std::make_unique<std::array<PackedLightingSlot, 32U>>();
                }
                auto& slot = (*lightingMemo)[lightingRevision & 31U];
                if (slot.Revision != lightingRevision) {
                    PopulateSm3dlPicaFragmentLightingUniformState(lighting, slot.Packed);
                    slot.Revision = lightingRevision;
                }
                static_assert(std::is_trivially_copyable_v<
                              Sm3dlPicaFragmentLightingUniformState>);
                std::memcpy(&uniforms.Lighting, &slot.Packed,
                            sizeof(uniforms.Lighting));
                uniforms.LightingRevision =
                    lightingRevision |
                    (lightingFloatsClean ? kSm3dlPicaLightingRevisionCleanBit : 0U);
            }
        } else {
            uniforms.LightingRevision = 0U;
            PopulateSm3dlPicaFragmentLightingUniformState(lighting, uniforms.Lighting);
        }
    }
    const uint32_t reg080 = page4[0x080U & 31U];
    uniforms.FragmentControl = {page7[0x0E0U & 31U], reg104,
                               reg080, page4[0x083U & 31U]};
    if (skipProgramUniforms) {
        uniforms.ProgramRevision = kSm3dlPicaProgramUnusedRevision;
        return;
    }
    const uint64_t newProgramRevision =
        (cachedTevProgram != nullptr && cachedLightingProgram != nullptr)
            ? cachedProgramRevision
            : 0U;
    const bool sameProgramRevision =
        newProgramRevision != 0U && uniforms.ProgramRevision == newProgramRevision;
    if (!sameProgramRevision) {
        uniforms.ProgramRevision = newProgramRevision;
        if (cachedLightingProgram != nullptr) {
            uniforms.LightingProgram = *cachedLightingProgram;
        } else if (decodedLighting != nullptr) {
            Fast::Sm3dl::PopulatePicaLightingProgram(*decodedLighting, uniforms.LightingProgram);
        } else {
            uniforms.LightingProgram = {};
        }
    }
    if ((reg080 & 1024U) == 0U || packet.ProcTexLuts.IsAllZero()) {
        uniforms.ProcTexProgram.Registers[0] = {
            reg080, page5[0xA8U & 31U], page5[0xA9U & 31U], page5[0xAAU & 31U]};
        uniforms.ProcTexProgram.Registers[1] = {
            page5[0xABU & 31U], page5[0xACU & 31U], page5[0xADU & 31U], 0U};
        uniforms.ProcTexProgram.Lut.ResetToZero();
    } else {
        PopulateSm3dlPicaProcTexUniformState(packet, uniforms.ProcTexProgram);
    }
    if (!sameProgramRevision) {
        if (cachedTevProgram != nullptr) {
            uniforms.TevProgram = *cachedTevProgram;
        } else {
            Fast::Renderer3ds::DecodePicaTevProgram(packet.Registers, uniforms.TevProgram);
        }
    }
}

Sm3dlPicaFragmentUniformState BuildSm3dlPicaFragmentUniformState(
    const Sm3dlPicaDrawPacket& packet) {
    Sm3dlPicaFragmentUniformState uniforms(Sm3dlPicaUninitializedTag{});
    PopulateSm3dlPicaFragmentUniformState(packet, uniforms);
    return uniforms;
}

bool GenerateSm3dlPicaFragmentShader(
    const Sm3dlPicaDrawPacket& packet,
    const Sm3dlPicaDecodedDrawState& state,
    Sm3dlPicaGeneratedFragmentShader& shader, std::string* error,
    Sm3dlPicaShaderBuildPurpose purpose, Sm3dlPicaTevMode mode,
    Sm3dlPicaFastMathDialect dialect) {
    shader.StateKey = 0U;
    shader.Source.clear();
    shader.SourceIdentity = {};
    shader.Hooks = {};
    struct UniformGuard {
        Sm3dlPicaFragmentUniformState& Uniforms;
        bool Populated = false;
        ~UniformGuard() {
            if (!Populated) {
                Uniforms = {};
            }
        }
    } uniformGuard{shader.Uniforms};
    const bool parametric = mode == Sm3dlPicaTevMode::Parametric;
    // Disabled texture slots receive the backend's normalized-color fallback.
    // Only an enabled Shadow2D slot can require an integer image interface.
    const bool integerTexture0 = state.Textures[0].Type == 2U &&
                                 (!parametric || state.Textures[0].Enabled);
    Fast::Renderer3ds::PicaTevProgram program(
        Fast::Renderer3ds::PicaUninitializedTag{});
    if (parametric && Fast::Renderer3ds::DecodePicaTevProgram(packet.Registers, program) !=
            Fast::Renderer3ds::PicaTevDecodeError::None) {
        SetError(error, DescribeUnsupportedTev(packet, state));
        return false;
    }
    const auto& lighting =
        Fast::Sm3dl::DecodePicaFragmentLighting(packet.Registers);
    const bool procTexEnabled =
        (packet.Registers[0x080U] & (1U << 10U)) != 0U;
    const bool shadowProcTexReferenced =
        lighting.Enabled && lighting.ShadowFactorEnabled &&
        lighting.ShadowTextureUnit == 3U;
    const bool procTexReferenced =
        Sm3dlPicaReferencesProceduralTexture(packet) ||
        shadowProcTexReferenced;
    // Only the legacy emitter embeds procedural LUT values in source. The
    // parametric program receives them with the draw and can be built without them.
    if (!parametric && purpose == Sm3dlPicaShaderBuildPurpose::OfflineSource &&
        procTexReferenced && procTexEnabled) {
        SetError(error, "offline register-only shader input lacks procedural LUT payload");
        return false;
    }
    std::string procTexSource;
    if (parametric && procTexReferenced && procTexEnabled &&
        !Sm3dlPicaProceduralTextureConfigurationSupported(packet)) {
        SetError(error, "invalid native procedural texture configuration");
        return false;
    }
    if (!parametric && procTexReferenced && procTexEnabled &&
        !GenerateSm3dlPicaProceduralTextureSampler(
            packet, procTexSource, error)) {
        return false;
    }
    bool bumpTextureSupported = true;
    std::string bumpTextureSample =
        lighting.Enabled &&
                lighting.BumpMode != Fast::Sm3dl::PicaLightingBumpMode::None
            ? TextureSampleExpression(lighting.BumpTextureUnit, state,
                                      bumpTextureSupported)
            : std::string{};
    if (!bumpTextureSupported) {
        SetError(error,
                 "PICA fragment-lighting bump texture type is not supported");
        return false;
    }
    bool shadowTextureSupported = true;
    std::string shadowTextureSample;
    if (lighting.Enabled && lighting.ShadowFactorEnabled) {
        shadowTextureSample = lighting.ShadowTextureUnit < 3U
            ? TextureSampleExpression(lighting.ShadowTextureUnit, state,
                                      shadowTextureSupported)
            : (procTexEnabled ? "pica_sample_proctex()" : "vec4(0.0)");
    }
    if (!shadowTextureSupported) {
        SetError(error,
                 "PICA fragment-lighting shadow texture type is not supported");
        return false;
    }
    const bool fragmentLighting = Sm3dlPicaFragmentLightingEnabled(packet);
    if (fragmentLighting &&
        !Sm3dlPicaFragmentLightingConfigurationSupported(packet, error, purpose)) {
        return false;
    }
    std::string lightingDeclarations;
    std::string lightingMainBody;
    if (parametric) {
        bumpTextureSample = "(((fragment_uniforms.lighting_program.control.w >> 4u) & 3u) != 0u ? "
            "pica_native_texture((fragment_uniforms.lighting_program.control.w >> 9u) & 3u, "
            "pica_texcoord0, pica_texcoord1, pica_texcoord2) : vec4(0.0))";
        shadowTextureSample = "((fragment_uniforms.lighting_program.control.w & 128u) != 0u ? "
            "pica_native_texture((fragment_uniforms.lighting_program.control.w >> 11u) & 3u, "
            "pica_texcoord0, pica_texcoord1, pica_texcoord2) : vec4(1.0))";
    }
    if (fragmentLighting &&
        lighting.BumpMode != Fast::Sm3dl::PicaLightingBumpMode::None &&
        bumpTextureSample.empty()) {
        SetError(error, "PICA fragment-lighting bump texture sample is unavailable");
        return false;
    }
    if (fragmentLighting && lighting.ShadowFactorEnabled &&
        shadowTextureSample.empty()) {
        SetError(error,
                 "PICA fragment-lighting shadow texture sample is unavailable");
        return false;
    }
    const uint32_t fogMode = packet.Registers[0x0E0U] & 7U;
    if (fogMode != 0U && fogMode != 5U) {
        SetError(error, fogMode == 7U
                            ? "PICA gas fragment shader path is not connected"
                            : "PICA fog mode is invalid");
        return false;
    }
    const ResolvedFragmentDialect resolvedDialect = ResolveFragmentDialect(dialect);
    const bool fastMath = resolvedDialect.FastMath;
    const bool fastMathV8 = resolvedDialect.FastMathV8;
    const bool fastMathV9 = resolvedDialect.FastMathV9;
    const bool fastMathV10 = resolvedDialect.FastMathV10;
    const bool deko3dHw = resolvedDialect.Deko3dHw;
    const bool useV10Deko3d = fastMathV10 && deko3dHw && !parametric;
    const uint32_t alphaTest = packet.Registers[0x104U];
    const bool alphaTestEnabled = (alphaTest & 1U) != 0U;
    const uint8_t alphaFunction = static_cast<uint8_t>((alphaTest >> 4U) & 7U);
    const bool ropAlphaTestHandled =
        fastMathV9 && deko3dHw && !parametric &&
        Sm3dlPicaCanUseRopAlphaTest(packet, state, mode);
    // PICA alpha function 1 is ALWAYS (never discards); fold it out in v8+ fast-math
    // specialized shaders so it does not disable hardware Early-Z. In v9 on Deko3D,
    // eligible read-only-Z/S alpha tests run in fixed-function ROP via an exact
    // 256-entry threshold table, omitting `discard;` while keeping Early-Z active.
    const bool effectiveAlphaTest =
        alphaTestEnabled && !(fastMathV8 && !parametric && alphaFunction == 1U) &&
        !ropAlphaTestHandled;
    const bool rasterDepth =
        (fastMathV9 && deko3dHw)
            ? Sm3dlPicaFragmentDepthCanFoldToViewport(packet, state, mode)
            : Sm3dlPicaFragmentDepthIsRasterDepth(state, mode);
    const bool earlyFragmentTests =
        fastMathV8 && !parametric && rasterDepth &&
        state.OutputMerger.FragmentOperationMode != 3U && !effectiveAlphaTest;

    PicaShaderSourceBuilder source(parametric ? 28672U : 12288U);
    auto& hooks = shader.Hooks;
    hooks.SchemaVersion =
        Sm3dl::Renderer::kPicaShaderHookSchemaVersion;
    hooks.Outputs = {
        Sm3dl::Renderer::kPicaFragmentOutputContractSchemaVersion,
        1U,
        0U,
        state.OutputMerger.FragmentOperationMode == 3U || rasterDepth
            ? Sm3dl::Renderer::PicaFragmentDepthOutput::FixedFunction
            : Sm3dl::Renderer::PicaFragmentDepthOutput::ExplicitNative,
        false,
        false,
    };
    hooks.Semantics =
        Sm3dl::Renderer::PicaShaderSemantic::NormalQuaternion |
        Sm3dl::Renderer::PicaShaderSemantic::NativeColorOutput |
        Sm3dl::Renderer::PicaShaderSemantic::SecondaryFragmentColor |
        Sm3dl::Renderer::PicaShaderSemantic::PrimaryColorInput |
        Sm3dl::Renderer::PicaShaderSemantic::ViewVector |
        Sm3dl::Renderer::PicaShaderSemantic::CombinerOutput;

    source << "#version 450\n";
    if (earlyFragmentTests) {
        source << "layout(early_fragment_tests) in;\n";
    }
    source << "layout(location=0) in vec4 pica_primary_color;\n"
              "layout(location=1) in vec2 pica_texcoord0;\n"
              "layout(location=2) in vec2 pica_texcoord1;\n"
              "layout(location=3) in vec2 pica_texcoord2;\n"
              "layout(location=4) in float pica_texcoord0_w;\n"
              "layout(location=5) in vec4 pica_normquat;\n"
              "layout(location=6) in vec3 pica_view;\n";
    if (parametric) source << Fast::Renderer3ds::PicaTevProgramDeclaration;
    if (parametric) source << Fast::Renderer3ds::PicaLightingProgramDeclaration;
    if (parametric) source << Fast::Renderer3ds::PicaProcTexDeclaration;
    source << (integerTexture0
                   ? "layout(set=0,binding=1) uniform usampler2D pica_texture0;\n"
                   : "layout(set=0,binding=1) uniform sampler2D pica_texture0;\n")
           << "layout(set=0,binding=2) uniform sampler2D pica_texture1;\n"
              "layout(set=0,binding=3) uniform sampler2D pica_texture2;\n"
              "layout(set=0,binding=4,std140) uniform PicaFragmentUniforms {\n"
              "    vec4 tev_constants[6];\n"
              "    vec4 combiner_buffer_color;\n"
              "    int alpha_reference;\n"
              "    float depth_scale;\n"
              "    float depth_offset;\n"
              "    int w_buffering;\n"
              "    vec4 fog_color;\n";
    if (!useV10Deko3d) {
        source << "    vec4 fog_lut[64];\n";
    }
    source << "    vec4 texture_lod_bias;\n"
              "    vec4 lighting_specular0[8];\n"
                  "    vec4 lighting_specular1[8];\n"
                  "    vec4 lighting_diffuse[8];\n"
                  "    vec4 lighting_ambient[8];\n"
                  "    vec4 lighting_position[8];\n"
                  "    vec4 lighting_spot_direction[8];\n"
                  "    vec4 lighting_attenuation[8];\n"
                  "    vec4 lighting_global_ambient;\n"
                  "    int shadow_texture_bias;\n"
                  "    int shadow_orthographic;\n"
                  "    float shadow_bias_constant;\n"
                  "    float shadow_bias_linear;\n";
    if (parametric) source << "    PicaTevProgram tev_program;\n";
    if (parametric) source << "    PicaLightingProgram lighting_program;\n";
    if (parametric) source << "    uvec4 fragment_control;\n";
    if (parametric) source << "    PicaProcTexProgram proctex_program;\n";
    source << "} fragment_uniforms;\n";
    if (state.OutputMerger.FragmentOperationMode == 3U) {
        source << "layout(set=0,binding=5,r32ui) uniform uimage2D pica_shadow_buffer;\n";
    }
    source << "layout(location=0) out vec4 pica_color;\n"
           << (fastMath ? ((fastMathV8 && !parametric) ? TevExpressions::ByteRoundHelpersFast
                                                       : TevExpressions::ByteRoundHelpersFastLegacy)
                        : TevExpressions::ByteRoundHelpers) <<
              "float pica_texture_lod(vec2 coord, vec2 size) {\n"
              "    vec2 scaled = coord * size;\n"
              "    vec2 delta = max(abs(dFdx(scaled)), abs(dFdy(scaled)));\n"
              "    return log2(max(delta.x, delta.y));\n"
              "}\n";
    if (integerTexture0) {
        auto samplerState = state;
        if (parametric) samplerState.Textures[0].Enabled = true;
        source << Shadow2dHelpers(samplerState);
    } else {
        source << (fastMath
                       ? "vec4 pica_sample_texture0(vec2 coord) {\n"
                         "    return texture(pica_texture0, coord, fragment_uniforms.texture_lod_bias[0]);\n"
                         "}\n"
                       : "vec4 pica_sample_texture0(vec2 coord) {\n"
                         "    float lod = pica_texture_lod(coord, vec2(textureSize(pica_texture0, 0)));\n"
                         "    return textureLod(pica_texture0, coord, lod + fragment_uniforms.texture_lod_bias[0]);\n"
                         "}\n");
    }
    source << (fastMath
                   ? "vec4 pica_sample_texture1(vec2 coord) {\n"
                     "    return texture(pica_texture1, coord, fragment_uniforms.texture_lod_bias[1]);\n"
                     "}\n"
                     "vec4 pica_sample_texture2(vec2 coord) {\n"
                     "    return texture(pica_texture2, coord, fragment_uniforms.texture_lod_bias[2]);\n"
                     "}\n"
                   : "vec4 pica_sample_texture1(vec2 coord) {\n"
                     "    float lod = pica_texture_lod(coord, vec2(textureSize(pica_texture1, 0)));\n"
                     "    return textureLod(pica_texture1, coord, lod + fragment_uniforms.texture_lod_bias[1]);\n"
                     "}\n"
                     "vec4 pica_sample_texture2(vec2 coord) {\n"
                     "    float lod = pica_texture_lod(coord, vec2(textureSize(pica_texture2, 0)));\n"
                     "    return textureLod(pica_texture2, coord, lod + fragment_uniforms.texture_lod_bias[2]);\n"
                     "}\n");
    source << ShadowWriteHelpers(state);
    source << procTexSource;
    if (parametric) {
        source << Fast::Renderer3ds::PicaTevFragmentUniformGlsl();
        // Without the procedural unit enabled texture 3 reads zero, as in the
        // specialized emitter; its evaluator was ~25% of the parametric code.
        if (procTexEnabled)
            source << Fast::Renderer3ds::PicaProcTexCode << Fast::Renderer3ds::PicaProcTexFragmentSampler;
        source << (integerTexture0
                       ? Fast::Renderer3ds::PicaIntegerTexture0Program
                       : Fast::Renderer3ds::PicaFloatTexture0Program);
        source << (procTexEnabled ? "vec4 pica_native_texture3() { return pica_sample_proctex(); }\n"
                                  : "vec4 pica_native_texture3() { return vec4(0.0); }\n");
        source << Fast::Renderer3ds::PicaTextureSelectionProgram;
    }
    bool supported = true;
    std::array<SpecializedStagePlan, 6> stages{};
    if (parametric) {
        for (size_t stage = 0; stage < kTevStageRegisters.size(); ++stage) {
            const uint16_t base = kTevStageRegisters[stage];
            const uint32_t sources = packet.Registers[base];
            const uint32_t modifiers = packet.Registers[base + 1U];
            const uint32_t operations = packet.Registers[base + 2U];
            std::array<uint8_t, 3> colorSources = {
                static_cast<uint8_t>(sources & 0xFU),
                static_cast<uint8_t>((sources >> 4U) & 0xFU),
                static_cast<uint8_t>((sources >> 8U) & 0xFU)};
            std::array<uint8_t, 3> alphaSources = {
                static_cast<uint8_t>((sources >> 16U) & 0xFU),
                static_cast<uint8_t>((sources >> 20U) & 0xFU),
                static_cast<uint8_t>((sources >> 24U) & 0xFU)};
            if (stage == 0U) {
                for (size_t input = 0; input < 2U; ++input) {
                    if (colorSources[input] == 0xFU) colorSources[input] = colorSources[2];
                    if (alphaSources[input] == 0xFU) alphaSources[input] = alphaSources[2];
                }
            }
            for (size_t input = 0; input < 3U; ++input) {
                const uint8_t colorMod = static_cast<uint8_t>((modifiers >> (input * 4U)) & 0xFU);
                const uint8_t alphaMod = static_cast<uint8_t>((modifiers >> (12U + input * 4U)) & 7U);
                if (!IsSourceSupported(colorSources[input], state) ||
                    !IsSourceSupported(alphaSources[input], state) ||
                    !IsColorModifierSupported(colorMod) ||
                    !IsAlphaModifierSupported(alphaMod)) {
                    supported = false;
                }
            }
            const uint8_t colorOp = static_cast<uint8_t>(operations & 0xFU);
            const uint8_t colorMask = TevOperationInputMask(colorOp);
            hooks.SampledTextureMask |= SampledTextureMask(colorSources, colorMask, state);
            const uint8_t alphaOp = static_cast<uint8_t>((operations >> 16U) & 0xFU);
            const uint8_t alphaMask = colorOp == 7U ? 0U : TevOperationInputMask(alphaOp);
            if (colorOp != 7U) {
                hooks.SampledTextureMask |= SampledTextureMask(alphaSources, alphaMask, state);
            }
            if (InputMaskReferencesSource(colorSources, colorMask, 0U) ||
                InputMaskReferencesSource(alphaSources, alphaMask, 0U)) {
                hooks.Semantics |= Sm3dl::Renderer::PicaShaderSemantic::PrimaryColorConsumed;
            }
            if (InputMaskReferencesSource(colorSources, colorMask, 2U) ||
                InputMaskReferencesSource(alphaSources, alphaMask, 2U)) {
                hooks.Semantics |= Sm3dl::Renderer::PicaShaderSemantic::SecondaryFragmentColorConsumed;
            }
            if (!IsColorOperationSupported(colorOp) ||
                (colorOp != 7U && !IsAlphaOperationSupported(alphaOp))) {
                supported = false;
            }
        }
    } else {
        for (size_t stage = 0; stage < kTevStageRegisters.size(); ++stage) {
            auto& sp = stages[stage];
            const uint16_t base = kTevStageRegisters[stage];
            const uint32_t sources = packet.Registers[base];
            const uint32_t modifiers = packet.Registers[base + 1U];
            const uint32_t operations = packet.Registers[base + 2U];
            const uint32_t scales = packet.Registers[base + 4U];
            sp.ColorSources = {
                static_cast<uint8_t>(sources & 0xFU),
                static_cast<uint8_t>((sources >> 4U) & 0xFU),
                static_cast<uint8_t>((sources >> 8U) & 0xFU)};
            sp.AlphaSources = {
                static_cast<uint8_t>((sources >> 16U) & 0xFU),
                static_cast<uint8_t>((sources >> 20U) & 0xFU),
                static_cast<uint8_t>((sources >> 24U) & 0xFU)};
            if (stage == 0U) {
                for (size_t input = 0; input < 2U; ++input) {
                    if (sp.ColorSources[input] == 0xFU) {
                        sp.ColorSources[input] = sp.ColorSources[2];
                    }
                    if (sp.AlphaSources[input] == 0xFU) {
                        sp.AlphaSources[input] = sp.AlphaSources[2];
                    }
                }
            }
            for (size_t input = 0; input < 3U; ++input) {
                sp.ColorModifiers[input] =
                    static_cast<uint8_t>((modifiers >> (input * 4U)) & 0xFU);
                sp.AlphaModifiers[input] =
                    static_cast<uint8_t>((modifiers >> (12U + input * 4U)) & 7U);
                if (!IsSourceSupported(sp.ColorSources[input], state) ||
                    !IsSourceSupported(sp.AlphaSources[input], state) ||
                    !IsColorModifierSupported(sp.ColorModifiers[input]) ||
                    !IsAlphaModifierSupported(sp.AlphaModifiers[input])) {
                    supported = false;
                }
            }
            sp.ColorOperation = static_cast<uint8_t>(operations & 0xFU);
            sp.ColorInputMask = TevOperationInputMask(sp.ColorOperation);
            hooks.SampledTextureMask |= SampledTextureMask(
                sp.ColorSources, sp.ColorInputMask, state);
            sp.AlphaOperation =
                static_cast<uint8_t>((operations >> 16U) & 0xFU);
            sp.AlphaInputMask = sp.ColorOperation == 7U
                ? 0U
                : TevOperationInputMask(sp.AlphaOperation);
            if (sp.ColorOperation != 7U) {
                hooks.SampledTextureMask |= SampledTextureMask(
                    sp.AlphaSources, sp.AlphaInputMask, state);
            }
            if (InputMaskReferencesSource(sp.ColorSources, sp.ColorInputMask, 0U) ||
                InputMaskReferencesSource(sp.AlphaSources, sp.AlphaInputMask, 0U)) {
                hooks.Semantics |=
                    Sm3dl::Renderer::PicaShaderSemantic::PrimaryColorConsumed;
            }
            if (InputMaskReferencesSource(sp.ColorSources, sp.ColorInputMask, 2U) ||
                InputMaskReferencesSource(sp.AlphaSources, sp.AlphaInputMask, 2U)) {
                hooks.Semantics |=
                    Sm3dl::Renderer::PicaShaderSemantic::SecondaryFragmentColorConsumed;
            }
            if (!IsColorOperationSupported(sp.ColorOperation) ||
                (sp.ColorOperation != 7U && !IsAlphaOperationSupported(sp.AlphaOperation))) {
                supported = false;
            }
            const uint32_t colorScaleBits = scales & 3U;
            const uint32_t alphaScaleBits = (scales >> 16U) & 3U;
            sp.ColorScale = colorScaleBits < 3U ? 1U << colorScaleBits : 1U;
            sp.AlphaScale = alphaScaleBits < 3U ? 1U << alphaScaleBits : 1U;
            sp.RawWriteBufRgb =
                stage < 4U && (packet.Registers[0x0E0U] & (1U << (8U + stage))) != 0U;
            sp.RawWriteBufAlpha =
                stage < 4U && (packet.Registers[0x0E0U] & (1U << (12U + stage))) != 0U;
            sp.PassThroughRgb =
                stage >= 1U && sp.ColorOperation == 0U &&
                sp.ColorSources[0] == 0xFU && sp.ColorModifiers[0] == 0U &&
                sp.ColorScale == 1U;
            sp.PassThroughAlpha =
                stage >= 1U && sp.ColorOperation != 7U && sp.AlphaOperation == 0U &&
                sp.AlphaSources[0] == 0xFU && sp.AlphaModifiers[0] == 0U &&
                sp.AlphaScale == 1U;
        }
    }
    if (!supported) {
        SetError(error, DescribeUnsupportedTev(packet, state));
        return false;
    }

    bool livePrimaryRgb = parametric;
    bool livePrimaryAlpha = parametric;
    uint8_t liveTevTexMask = 0U;
    bool liveProcTex = false;
    // Fragment lighting only reaches the output through TEV sources 1 (primary)
    // and 2 (secondary), tracked per RGB/Alpha channel so v9 skips unused
    // specular/Fresnel/diffuse lighting work.
    Sm3dlPicaFragmentLightingLiveness lightingLiveness{
        parametric, parametric, parametric, parametric};
    bool liveInitNextBufRgb = parametric;
    bool liveInitNextBufAlpha = parametric;
    const bool deadOpaqueAlpha =
        fastMathV9 && !parametric &&
        Sm3dlPicaFragmentOutputAlphaDead(packet, state, mode);
    if (!parametric) {
        bool livePrevRgb = true;
        bool livePrevAlpha =
            !deadOpaqueAlpha &&
            (state.OutputMerger.FragmentOperationMode != 3U || alphaTestEnabled);
        bool liveBufRgb = false;
        bool liveBufAlpha = false;
        bool liveNextBufRgb = false;
        bool liveNextBufAlpha = false;

        const auto colorModReadsRgb = [](uint8_t mod) {
            return (mod & 0xEU) != 2U;
        };
        const auto colorModReadsAlpha = [](uint8_t mod) {
            return (mod & 0xEU) == 2U;
        };
        const auto alphaModReadsAlpha = [](uint8_t mod) {
            return mod < 2U;
        };
        const auto alphaModReadsRgb = [](uint8_t mod) {
            return mod >= 2U;
        };

        for (int s = 5; s >= 0; --s) {
            auto& sp = stages[static_cast<size_t>(s)];
            sp.WriteBufRgb = sp.RawWriteBufRgb && liveNextBufRgb;
            sp.WriteBufAlpha = sp.RawWriteBufAlpha && liveNextBufAlpha;
            sp.AdvanceBufRgb = liveBufRgb;
            sp.AdvanceBufAlpha = liveBufAlpha;

            const bool needOutRgb = livePrevRgb || sp.WriteBufRgb;
            const bool needOutAlpha = livePrevAlpha || sp.WriteBufAlpha;

            bool inPrevRgb = false;
            bool inPrevAlpha = false;
            bool inBufRgb = false;
            bool inBufAlpha = false;
            const bool inNextBufRgb =
                liveBufRgb || (!sp.RawWriteBufRgb && liveNextBufRgb);
            const bool inNextBufAlpha =
                liveBufAlpha || (!sp.RawWriteBufAlpha && liveNextBufAlpha);

            if (needOutRgb && sp.PassThroughRgb) {
                inPrevRgb = true;
            } else if (needOutRgb || (sp.ColorOperation == 7U && needOutAlpha)) {
                sp.ComputeRgb = true;
                for (size_t inp = 0; inp < 3U; ++inp) {
                    if ((sp.ColorInputMask & (1U << inp)) == 0U) continue;
                    const uint8_t src = sp.ColorSources[inp];
                    const uint8_t mod = sp.ColorModifiers[inp];
                    if (src == 0xFU) {
                        if (colorModReadsRgb(mod)) inPrevRgb = true;
                        if (colorModReadsAlpha(mod)) inPrevAlpha = true;
                    } else if (src == 0xDU) {
                        if (colorModReadsRgb(mod)) inBufRgb = true;
                        if (colorModReadsAlpha(mod)) inBufAlpha = true;
                    } else if (src == 0x0U) {
                        if (colorModReadsRgb(mod)) livePrimaryRgb = true;
                        if (colorModReadsAlpha(mod)) livePrimaryAlpha = true;
                    } else if (src == 0x1U) {
                        if (colorModReadsRgb(mod)) lightingLiveness.PrimaryRgb = true;
                        if (colorModReadsAlpha(mod)) lightingLiveness.PrimaryAlpha = true;
                    } else if (src == 0x2U) {
                        if (colorModReadsRgb(mod)) lightingLiveness.SecondaryRgb = true;
                        if (colorModReadsAlpha(mod)) lightingLiveness.SecondaryAlpha = true;
                    } else if (src >= 0x3U && src <= 0x5U) {
                        liveTevTexMask |= static_cast<uint8_t>(1U << (src - 0x3U));
                    } else if (src == 0x6U) {
                        liveProcTex = true;
                    }
                }
            }

            if (needOutAlpha) {
                if (sp.PassThroughAlpha) {
                    inPrevAlpha = true;
                } else {
                    sp.ComputeAlpha = true;
                    if (sp.ColorOperation != 7U) {
                        for (size_t inp = 0; inp < 3U; ++inp) {
                            if ((sp.AlphaInputMask & (1U << inp)) == 0U) continue;
                            const uint8_t src = sp.AlphaSources[inp];
                            const uint8_t mod = sp.AlphaModifiers[inp];
                            if (src == 0xFU) {
                                if (alphaModReadsAlpha(mod)) inPrevAlpha = true;
                                if (alphaModReadsRgb(mod)) inPrevRgb = true;
                            } else if (src == 0xDU) {
                                if (alphaModReadsAlpha(mod)) inBufAlpha = true;
                                if (alphaModReadsRgb(mod)) inBufRgb = true;
                            } else if (src == 0x0U) {
                                if (alphaModReadsAlpha(mod)) livePrimaryAlpha = true;
                                if (alphaModReadsRgb(mod)) livePrimaryRgb = true;
                            } else if (src == 0x1U) {
                                if (alphaModReadsAlpha(mod)) lightingLiveness.PrimaryAlpha = true;
                                if (alphaModReadsRgb(mod)) lightingLiveness.PrimaryRgb = true;
                            } else if (src == 0x2U) {
                                if (alphaModReadsAlpha(mod)) lightingLiveness.SecondaryAlpha = true;
                                if (alphaModReadsRgb(mod)) lightingLiveness.SecondaryRgb = true;
                            } else if (src >= 0x3U && src <= 0x5U) {
                                liveTevTexMask |= static_cast<uint8_t>(1U << (src - 0x3U));
                            } else if (src == 0x6U) {
                                liveProcTex = true;
                            }
                        }
                    }
                }
            }

            livePrevRgb = inPrevRgb;
            livePrevAlpha = inPrevAlpha;
            liveBufRgb = inBufRgb;
            liveBufAlpha = inBufAlpha;
            liveNextBufRgb = inNextBufRgb;
            liveNextBufAlpha = inNextBufAlpha;
        }
        liveInitNextBufRgb = liveNextBufRgb;
        liveInitNextBufAlpha = liveNextBufAlpha;
        // Preserve AnalyzePicaFragmentShaderHooks occurrence check if an un-live
        // TEV stage still marked PrimaryColorConsumed in Hooks.Semantics.
        if (hooks.Has(Sm3dl::Renderer::PicaShaderSemantic::PrimaryColorConsumed) &&
            !livePrimaryRgb && !livePrimaryAlpha) {
            livePrimaryAlpha = true;
        }
    }

    // Lighting whose results no live TEV stage reads is left out of the
    // specialized program: the lighting enable is draw state the game leaves on
    // for materials that never read it, and each light setup it carries gave
    // the same compiled program another text (another shader to compile).
    const bool liveFragmentLighting = lightingLiveness.Any();
    const bool materialLighting = fragmentLighting && liveFragmentLighting;
    const bool hoistEarlyAlphaKill = CanHoistPicaEarlyAlphaKill(
        parametric, useV10Deko3d, effectiveAlphaTest, materialLighting,
        state.OutputMerger.FragmentOperationMode, procTexEnabled, liveProcTex,
        shadowProcTexReferenced, stages);
    const auto isSampleableUnit = [&](size_t unit) noexcept {
        return unit < 3U && state.Textures[unit].Enabled &&
               !(unit == 0U && state.Textures[0].Type >= 5U);
    };
    std::string effectiveBumpTextureSample = bumpTextureSample;
    std::string effectiveShadowTextureSample = shadowTextureSample;
    if (hoistEarlyAlphaKill) {
        if (lighting.BumpMode != Fast::Sm3dl::PicaLightingBumpMode::None &&
            isSampleableUnit(lighting.BumpTextureUnit)) {
            effectiveBumpTextureSample =
                "pica_tex_sample" + std::to_string(lighting.BumpTextureUnit);
        }
        if (lighting.ShadowFactorEnabled &&
            isSampleableUnit(lighting.ShadowTextureUnit)) {
            effectiveShadowTextureSample =
                "pica_tex_sample" + std::to_string(lighting.ShadowTextureUnit);
        }
    }
    if (materialLighting) {
        const Sm3dlPicaFragmentLightingLiveness effectiveLiveness =
            (fastMathV9 && !parametric) ? lightingLiveness
                                        : Sm3dlPicaFragmentLightingLiveness{};
        if (!GenerateSm3dlPicaFragmentLightingSource(
                packet, effectiveBumpTextureSample, effectiveShadowTextureSample,
                lightingDeclarations,
                lightingMainBody, error, purpose, parametric, fastMathV8,
                effectiveLiveness, useV10Deko3d)) {
            return false;
        }
        if (!fastMathV9 || parametric ||
            lightingMainBody.find("vec3 normal = pica_lighting_normal;") !=
                std::string::npos) {
            hooks.Semantics |=
                Sm3dl::Renderer::PicaShaderSemantic::MaterialNormal;
        }
        if (lighting.BumpMode !=
                Fast::Sm3dl::PicaLightingBumpMode::None &&
            lighting.BumpTextureUnit < hooks.TextureSamples.size() &&
            state.Textures[lighting.BumpTextureUnit].Enabled &&
            (!fastMathV9 || parametric ||
             lightingMainBody.find("pica_bump_sample") != std::string::npos)) {
            hooks.SampledTextureMask |= static_cast<uint8_t>(
                1U << lighting.BumpTextureUnit);
        }
        if (lighting.ShadowFactorEnabled &&
            lighting.ShadowTextureUnit < hooks.TextureSamples.size() &&
            state.Textures[lighting.ShadowTextureUnit].Enabled &&
            !(lighting.ShadowTextureUnit == 0U &&
              state.Textures[0].Type >= 5U) &&
            (!fastMathV9 || parametric ||
             lightingMainBody.find("pica_shadow_factor") != std::string::npos)) {
            hooks.SampledTextureMask |= static_cast<uint8_t>(
                1U << lighting.ShadowTextureUnit);
        }
    }
    uint8_t hoistedTexMask = liveTevTexMask;
    if (hoistEarlyAlphaKill) {
        if (lighting.BumpMode != Fast::Sm3dl::PicaLightingBumpMode::None &&
            isSampleableUnit(lighting.BumpTextureUnit) &&
            lightingMainBody.find(effectiveBumpTextureSample) != std::string::npos) {
            hoistedTexMask |= static_cast<uint8_t>(1U << lighting.BumpTextureUnit);
        }
        if (lighting.ShadowFactorEnabled &&
            isSampleableUnit(lighting.ShadowTextureUnit) &&
            lightingMainBody.find(effectiveShadowTextureSample) != std::string::npos) {
            hoistedTexMask |= static_cast<uint8_t>(1U << lighting.ShadowTextureUnit);
        }
    }
    source << lightingDeclarations;
    if (useV10Deko3d && fogMode == 5U &&
        lightingDeclarations.find("pica_lighting_lut") == std::string::npos) {
        source << "layout(set=0,binding=13) uniform sampler2D pica_lighting_lut;\n";
    }
    hooks.Offsets[static_cast<size_t>(
        Sm3dl::Renderer::PicaShaderHook::GlobalDeclarations)] =
        StreamOffset(source);
    source << "void main() {\n";
    hooks.Offsets[static_cast<size_t>(
        Sm3dl::Renderer::PicaShaderHook::MainPrologue)] =
        StreamOffset(source);
    const char* tevPrec = (fastMathV8 && !parametric) ? "" : "precise ";
    if (parametric || (livePrimaryRgb && livePrimaryAlpha)) {
        source << "    " << tevPrec << "vec4 rounded_primary_color = vec4(byteround3(pica_primary_color.rgb), byteround1(pica_primary_color.a));\n";
    } else if (livePrimaryRgb) {
        source << "    vec4 rounded_primary_color = vec4(byteround3(pica_primary_color.rgb), pica_primary_color.a);\n";
    } else if (livePrimaryAlpha) {
        source << "    vec4 rounded_primary_color = vec4(pica_primary_color.rgb, byteround1(pica_primary_color.a));\n";
    } else {
        source << "    vec4 rounded_primary_color = pica_primary_color;\n";
    }
    source << "    vec4 primary_fragment_color = vec4(0.0);\n"
              "    vec4 secondary_fragment_color = vec4(0.0);\n"
              "    vec4 combiner_buffer = vec4(0.0);\n";
    if (parametric || liveInitNextBufRgb || liveInitNextBufAlpha) {
        source << "    vec4 next_combiner_buffer = fragment_uniforms.combiner_buffer_color;\n";
    } else {
        source << "    vec4 next_combiner_buffer = vec4(0.0);\n";
    }
    source << "    vec4 combiner_output = vec4(0.0);\n";
    const auto appendScaledRgb = [&](size_t stageIdx, uint32_t scale) {
        if (scale == 1U) {
            source << "color_output_" << stageIdx;
        } else {
            source << "clamp(color_output_" << stageIdx << " * " << scale
                   << ".0, vec3(0.0), vec3(1.0))";
        }
    };
    const auto appendScaledAlpha = [&](size_t stageIdx, uint32_t scale, bool fromDotRgba) {
        if (fromDotRgba) {
            if (scale == 1U) {
                source << "color_output_" << stageIdx << ".r";
            } else {
                source << "clamp(color_output_" << stageIdx << ".r * " << scale
                       << ".0, 0.0, 1.0)";
            }
        } else {
            if (scale == 1U) {
                source << "alpha_output_" << stageIdx;
            } else {
                source << "clamp(alpha_output_" << stageIdx << " * " << scale
                       << ".0, 0.0, 1.0)";
            }
        }
    };
    if (hoistEarlyAlphaKill) {
        // Sample all live textures in uniform control flow before discard so
        // 2x2 quad mip gradients and texture_lod_bias stay bit-exact.
        for (size_t unit = 0; unit < 3U; ++unit) {
            if ((hoistedTexMask & (1U << unit)) == 0U ||
                !isSampleableUnit(unit)) {
                continue;
            }
            bool sampleOk = true;
            source << "    vec4 pica_tex_sample" << unit << " = "
                   << TextureSampleExpression(unit, state, sampleOk) << ";\n";
        }
        for (size_t stage = 0; stage < kTevStageRegisters.size(); ++stage) {
            const auto& sp = stages[stage];
            if (sp.ComputeAlpha) {
                std::array<std::string, 3> alphaValues;
                for (size_t input = 0; input < 3U; ++input) {
                    if ((sp.AlphaInputMask & (1U << input)) == 0U) continue;
                    bool modOk = true;
                    const std::string_view srcExpr = HoistedSourceExpressionView(
                        sp.AlphaSources[input], stage, state, procTexEnabled);
                    alphaValues[input] = AlphaModifier(srcExpr, sp.AlphaModifiers[input], modOk);
                }
                bool opOk = true;
                const std::string alphaResult = AlphaOperation(
                    sp.AlphaOperation, alphaValues[0], alphaValues[1], alphaValues[2], opOk);
                source << "    " << tevPrec << "float alpha_output_" << stage
                       << " = byteround1(clamp(" << alphaResult
                       << ", 0.0, 1.0));\n";
                source << "    combiner_output.a = ";
                appendScaledAlpha(stage, sp.AlphaScale, false);
                source << ";\n";
            }
            if (sp.AdvanceBufAlpha) {
                source << "    combiner_buffer.a = next_combiner_buffer.a;\n";
            }
            if (sp.WriteBufAlpha) {
                source << "    next_combiner_buffer.a = combiner_output.a;\n";
            }
        }
        source << "    float pica_early_alpha = combiner_output.a;\n"
                  "    int alpha_byte = int(pica_early_alpha * 255.0);\n"
                  "    if (" << AlphaDiscardCondition(alphaFunction)
               << ") discard;\n";
    }
    source << lightingMainBody;
    source << "    // SM3DL_PICA_LIGHTING_EXTENSION_POINT";
    hooks.Offsets[static_cast<size_t>(
        Sm3dl::Renderer::PicaShaderHook::PicaLighting)] =
        StreamOffset(source);
    hooks.Semantics |=
        materialLighting
            ? Sm3dl::Renderer::PicaShaderSemantic::MaterialLightingPoint
            : Sm3dl::Renderer::PicaShaderSemantic::VertexLightingPoint;
    source << "\n";

    if (!parametric) {
        if (hooks.Has(Sm3dl::Renderer::PicaShaderSemantic::PrimaryColorConsumed) &&
            !livePrimaryRgb && !livePrimaryAlpha &&
            lightingMainBody.find("rounded_primary_color") == std::string::npos) {
            // Keep rounded_primary_color referenced when an un-live TEV stage set PrimaryColorConsumed,
            // without clobbering hoisted combiner_output.a.
            source << (hoistEarlyAlphaKill
                           ? "    combiner_output.rgb = vec3(rounded_primary_color.a * 0.0);\n"
                           : "    combiner_output = vec4(rounded_primary_color.a * 0.0);\n");
        }
        if (!hoistEarlyAlphaKill) {
            for (size_t unit = 0; unit < 3U; ++unit) {
                if ((liveTevTexMask & (1U << unit)) == 0U ||
                    !isSampleableUnit(unit)) {
                    continue;
                }
                bool sampleOk = true;
                source << "    vec4 pica_tex_sample" << unit << " = "
                       << TextureSampleExpression(unit, state, sampleOk) << ";\n";
            }
            if (liveProcTex && procTexEnabled) {
                source << "    vec4 pica_proctex_sample = pica_sample_proctex();\n";
            }
        }
        for (size_t stage = 0; stage < kTevStageRegisters.size(); ++stage) {
            const auto& sp = stages[stage];
            const bool emitAlphaHere = sp.ComputeAlpha && !hoistEarlyAlphaKill;
            const bool advanceBufAlphaHere = sp.AdvanceBufAlpha && !hoistEarlyAlphaKill;
            const bool writeBufAlphaHere = sp.WriteBufAlpha && !hoistEarlyAlphaKill;
            if (sp.ComputeRgb) {
                std::array<std::string, 3> colorValues;
                for (size_t input = 0; input < 3U; ++input) {
                    if ((sp.ColorInputMask & (1U << input)) == 0U) continue;
                    bool modOk = true;
                    const std::string_view srcExpr = HoistedSourceExpressionView(
                        sp.ColorSources[input], stage, state, procTexEnabled);
                    colorValues[input] = ColorModifier(srcExpr, sp.ColorModifiers[input], modOk);
                }
                bool opOk = true;
                const std::string colorResult = ColorOperation(
                    sp.ColorOperation, colorValues[0], colorValues[1], colorValues[2], opOk);
                source << "    " << tevPrec << "vec3 color_output_" << stage
                       << " = byteround3(clamp(" << colorResult
                       << ", vec3(0.0), vec3(1.0)));\n";
            }
            if (emitAlphaHere && sp.ColorOperation != 7U) {
                std::array<std::string, 3> alphaValues;
                for (size_t input = 0; input < 3U; ++input) {
                    if ((sp.AlphaInputMask & (1U << input)) == 0U) continue;
                    bool modOk = true;
                    const std::string_view srcExpr = HoistedSourceExpressionView(
                        sp.AlphaSources[input], stage, state, procTexEnabled);
                    alphaValues[input] = AlphaModifier(srcExpr, sp.AlphaModifiers[input], modOk);
                }
                bool opOk = true;
                const std::string alphaResult = AlphaOperation(
                    sp.AlphaOperation, alphaValues[0], alphaValues[1], alphaValues[2], opOk);
                source << "    " << tevPrec << "float alpha_output_" << stage
                       << " = byteround1(clamp(" << alphaResult
                       << ", 0.0, 1.0));\n";
            }
            if (sp.ComputeRgb && emitAlphaHere) {
                source << "    combiner_output = vec4(";
                appendScaledRgb(stage, sp.ColorScale);
                source << ", ";
                appendScaledAlpha(stage, sp.AlphaScale, sp.ColorOperation == 7U);
                source << ");\n";
            } else if (sp.ComputeRgb) {
                source << "    combiner_output.rgb = ";
                appendScaledRgb(stage, sp.ColorScale);
                source << ";\n";
            } else if (emitAlphaHere) {
                source << "    combiner_output.a = ";
                appendScaledAlpha(stage, sp.AlphaScale, sp.ColorOperation == 7U);
                source << ";\n";
            }
            if (sp.AdvanceBufRgb && advanceBufAlphaHere) {
                source << "    combiner_buffer = next_combiner_buffer;\n";
            } else if (sp.AdvanceBufRgb) {
                source << "    combiner_buffer.rgb = next_combiner_buffer.rgb;\n";
            } else if (advanceBufAlphaHere) {
                source << "    combiner_buffer.a = next_combiner_buffer.a;\n";
            }
            if (sp.WriteBufRgb) {
                source << "    next_combiner_buffer.rgb = combiner_output.rgb;\n";
            }
            if (writeBufAlphaHere) {
                source << "    next_combiner_buffer.a = combiner_output.a;\n";
            }
        }
        if (hoistEarlyAlphaKill) {
            source << "    combiner_output.a = pica_early_alpha;\n";
        }
    }

    if (parametric) {
        source << "    PicaTevUniformInputs tev_inputs;\n"
                  "    tev_inputs.primary = rounded_primary_color;\n"
                  "    tev_inputs.primary_fragment = primary_fragment_color;\n"
                  "    tev_inputs.secondary_fragment = secondary_fragment_color;\n";
        // Fixed unit dispatch lets the GPU compiler eliminate irrelevant sampler paths.
        for (unsigned unit = 0; unit < 4; ++unit) {
            source << "    tev_inputs.texture" << unit << " = (fragment_uniforms.tev_program.control.y & "
                   << (1U << unit) << "u) != 0u ? pica_native_texture(" << unit
                   << "u, pica_texcoord0, pica_texcoord1, pica_texcoord2) : vec4(0.0);\n";
        }
        source << "    combiner_output = pica_evaluate_tev_resolved(tev_inputs);\n";
        if (!supported) { SetError(error, "parametric TEV texture interface unsupported"); return false; }
    }
    hooks.Offsets[static_cast<size_t>(
        Sm3dl::Renderer::PicaShaderHook::AfterNativeTev)] =
        StreamOffset(source);

    for (uint8_t texture = 0U;
         texture < hooks.TextureSamples.size(); ++texture) {
        if (!hooks.SamplesTexture(texture)) {
            continue;
        }
        auto& sample = hooks.TextureSamples[texture];
        sample.Coordinate =
            texture == 2U && state.Texture2UsesCoordinate1 ? 1U : texture;
        sample.Operation =
            texture == 0U && state.Textures[texture].Type == 2U
                ? Sm3dl::Renderer::
                      PicaTextureCoordinateOperation::Shadow2DNative
            : texture == 0U && state.Textures[texture].Type == 3U
                ? Sm3dl::Renderer::
                      PicaTextureCoordinateOperation::ProjectedNativeVFlip
                : Sm3dl::Renderer::
                      PicaTextureCoordinateOperation::NativeVFlip;
    }

    if (parametric) {
        // Structured branchless alpha test (no GLSL switch): uam lowers switch
        // statements to fake loop PBK/PCNT/BRK blocks that mis-structure loops
        // on Maxwell SM53 and trigger GPU hangs on cold uber fallback draws.
        source << "    if ((fragment_uniforms.fragment_control.y & 1u) != 0u) {\n"
                  "        int alpha_byte = int(combiner_output.a * 255.0);\n"
                  "        uint alpha_fn = (fragment_uniforms.fragment_control.y >> 4u) & 7u;\n"
                  "        bool alpha_discard = (alpha_fn == 0u) ||\n"
                  "            (alpha_fn == 2u && (" << AlphaDiscardCondition(2U) << ")) ||\n"
                  "            (alpha_fn == 3u && (" << AlphaDiscardCondition(3U) << ")) ||\n"
                  "            (alpha_fn == 4u && (" << AlphaDiscardCondition(4U) << ")) ||\n"
                  "            (alpha_fn == 5u && (" << AlphaDiscardCondition(5U) << ")) ||\n"
                  "            (alpha_fn == 6u && (" << AlphaDiscardCondition(6U) << ")) ||\n"
                  "            (alpha_fn == 7u && (" << AlphaDiscardCondition(7U) << "));\n"
                  "        if (alpha_discard) discard;\n"
                  "    }\n";
    } else if (effectiveAlphaTest && !hoistEarlyAlphaKill) {
        source << "    int alpha_byte = int(combiner_output.a * 255.0);\n"
               << "    if (" << AlphaDiscardCondition(alphaFunction)
               << ") discard;\n";
    }
    hooks.Offsets[static_cast<size_t>(
        Sm3dl::Renderer::PicaShaderHook::BeforeDepth)] =
        StreamOffset(source);
    if (rasterDepth) {
        source << "    float pica_z_over_w = -gl_FragCoord.z;\n"
                  "    float pica_depth = gl_FragCoord.z;\n";
    } else if (fastMath) {
        source << "    precise float pica_z_over_w = -gl_FragCoord.z;\n"
                  "    precise float pica_depth = pica_z_over_w * fragment_uniforms.depth_scale + fragment_uniforms.depth_offset;\n"
                  "    if (fragment_uniforms.w_buffering != 0) pica_depth /= gl_FragCoord.w;\n";
    } else {
        source << "    float pica_z_over_w = -gl_FragCoord.z;\n"
                  "    float pica_depth = pica_z_over_w * fragment_uniforms.depth_scale + fragment_uniforms.depth_offset;\n"
                  "    if (fragment_uniforms.w_buffering != 0) pica_depth /= gl_FragCoord.w;\n";
    }
    // The parametric program always provides fog_factor (1 when disabled).
    // Hooks describe its interface, not the first material cached with it.
    if (parametric || fogMode == 5U)
        hooks.Semantics |= Sm3dl::Renderer::PicaShaderSemantic::NativeFogFactor;
    if (parametric) {
        source << "    float fog_factor = 1.0;\n"
                  "    if ((fragment_uniforms.fragment_control.x & 7u) == 5u) {\n"
                  "    float fog_index = ((fragment_uniforms.fragment_control.x & 65536u) != 0u ? (1.0 - pica_depth) : pica_depth) * 128.0;\n"
                  "    float fog_i = clamp(floor(fog_index), 0.0, 127.0);\n"
                  "    int fog_entry_index = int(fog_i);\n"
                  "    vec4 fog_pair = fragment_uniforms.fog_lut[fog_entry_index >> 1];\n"
                  "    vec2 fog_entry = (fog_entry_index & 1) == 0 ? fog_pair.xy : fog_pair.zw;\n"
                  "    fog_factor = clamp(fog_entry.x + fog_entry.y * (fog_index - fog_i), 0.0, 1.0);\n"
                  "    combiner_output.rgb = mix(fragment_uniforms.fog_color.rgb, combiner_output.rgb, fog_factor);\n"
                  "    }\n";
    } else if (fogMode == 5U) {
        const bool fogFlip = (packet.Registers[0x0E0U] & (1U << 16U)) != 0U;
        if (useV10Deko3d) {
            source << "    float fog_index = "
                   << (fogFlip ? "(1.0 - pica_depth)" : "pica_depth")
                   << " * 128.0;\n"
                      "    float fog_i = clamp(floor(fog_index), 0.0, 127.0);\n"
                      "    int fog_entry_index = int(fog_i);\n"
                      "    vec2 fog_entry = texelFetch(pica_lighting_lut, ivec2(fog_entry_index, 24), 0).rg;\n"
                      "    float fog_factor = clamp(fma(fog_entry.y, fog_index - fog_i, fog_entry.x), 0.0, 1.0);\n"
                      "    combiner_output.rgb = mix(fragment_uniforms.fog_color.rgb, combiner_output.rgb, fog_factor);\n";
        } else {
            source << "    float fog_index = "
                   << (fogFlip ? "(1.0 - pica_depth)" : "pica_depth")
                   << " * 128.0;\n"
                      "    float fog_i = clamp(floor(fog_index), 0.0, 127.0);\n"
                      "    int fog_entry_index = int(fog_i);\n"
                      "    vec4 fog_pair = fragment_uniforms.fog_lut[fog_entry_index >> 1];\n"
                      "    vec2 fog_entry = (fog_entry_index & 1) == 0 ? fog_pair.xy : fog_pair.zw;\n"
                      "    float fog_factor = clamp(fog_entry.x + fog_entry.y * (fog_index - fog_i), 0.0, 1.0);\n"
                      "    combiner_output.rgb = mix(fragment_uniforms.fog_color.rgb, combiner_output.rgb, fog_factor);\n";
        }
    }
    hooks.Offsets[static_cast<size_t>(
        Sm3dl::Renderer::PicaShaderHook::BeforeNativeColor)] =
        StreamOffset(source);
    if (state.OutputMerger.FragmentOperationMode == 3U) {
        source <<
            "    uint pica_shadow_depth = uint(clamp(pica_depth, 0.0, 1.0) * 16777215.0);\n"
            "    uint pica_shadow_penumbra = uint(combiner_output.g * 255.0);\n"
            "    ivec2 pica_shadow_coordinate = ivec2(gl_FragCoord.xy);\n"
            "    uint pica_shadow_old = imageLoad(pica_shadow_buffer, pica_shadow_coordinate).x;\n"
            "    uint pica_shadow_new;\n"
            "    uint pica_shadow_observed;\n"
            "    do {\n"
            "        pica_shadow_new = pica_update_shadow2d(pica_shadow_old, pica_shadow_depth, pica_shadow_penumbra);\n"
            "        pica_shadow_observed = imageAtomicCompSwap(pica_shadow_buffer, pica_shadow_coordinate, pica_shadow_old, pica_shadow_new);\n"
            "        if (pica_shadow_observed == pica_shadow_old) break;\n"
            "        pica_shadow_old = pica_shadow_observed;\n"
            "    } while (true);\n"
            "    pica_color = vec4(0.0);\n";
    } else {
        if (!rasterDepth)
            source << (fastMath ? "    gl_FragDepth = clamp(pica_depth, 0.0, 1.0);\n"
                                : "    gl_FragDepth = pica_depth;\n");
        if (!parametric && fogMode != 5U) {
            source << (deadOpaqueAlpha
                           ? "    pica_color = vec4(combiner_output.rgb, 1.0);\n"
                           : "    pica_color = vec4(combiner_output.rgb, combiner_output.a);\n");
        } else if (!parametric) {
            source << (deadOpaqueAlpha
                           ? "    pica_color = vec4(byteround3(combiner_output.rgb), 1.0);\n"
                           : "    pica_color = vec4(byteround3(combiner_output.rgb), combiner_output.a);\n");
        } else {
            source << "    pica_color = vec4(byteround3(combiner_output.rgb), byteround1(combiner_output.a));\n";
        }
    }
    hooks.Offsets[static_cast<size_t>(
        Sm3dl::Renderer::PicaShaderHook::MainEpilogue)] =
        StreamOffset(source);
    source << "}\n";

    if (purpose == Sm3dlPicaShaderBuildPurpose::RuntimeDraw) {
        PopulateSm3dlPicaFragmentUniformState(packet, shader.Uniforms);
        uniformGuard.Populated = true;
    }
    shader.StateKey =
        ComputeSm3dlPicaFragmentShaderStateKey(packet, state, mode, dialect);
    shader.Source = source.Take();
    shader.SourceIdentity =
        Sm3dl::Renderer::IdentifyPicaShaderSource(shader.Source);
    hooks.SourceSize = shader.Source.size();
    return true;
}

bool GenerateSm3dlPicaParametricBaseFragmentShader(
    bool fragmentLighting, bool integerTexture0,
    Sm3dlPicaGeneratedFragmentShader& shader, std::string* error,
    bool procTex, bool lightingUsesLuts,
    Sm3dlPicaFastMathDialect dialect) {
    auto packet = std::make_unique<Sm3dlPicaDrawPacket>();
    Sm3dlPicaDecodedDrawState state{};
    packet->Registers[0x8FU] = fragmentLighting ? 1U : 0U;
    if (fragmentLighting && !lightingUsesLuts) {
        packet->Registers[0x1C4U] = 0xFFFFFFFFU;
    }
    packet->Registers[0x80U] = procTex ? 1U | 1U << 10U : 1U;
    packet->Registers[0x83U] = integerTexture0 ? 2U << 28U : 0U;
    state.Textures[0].Enabled = true;
    state.Textures[0].Type = integerTexture0 ? 2U : 0U;
    return GenerateSm3dlPicaFragmentShader(*packet, state, shader, error,
                                           Sm3dlPicaShaderBuildPurpose::OfflineSource,
                                           Sm3dlPicaTevMode::Parametric,
                                           dialect);
}

bool BuildSm3dlPicaParametricFragmentShaderCached(
    const Sm3dlPicaDrawPacket& packet,
    const Sm3dlPicaDecodedDrawState& state,
    std::array<Sm3dlPicaParametricFragmentTemplate, 128>& templateCache,
    uint64_t& outStateKey,
    std::shared_ptr<const std::string>& outSource,
    Sm3dl::Renderer::PicaShaderSourceIdentity& outIdentity,
    Sm3dl::Renderer::PicaShaderHookLayout& outHooks,
    std::string* error,
    Sm3dlPicaShaderBuildPurpose purpose) {
    outStateKey = 0U;
    outSource.reset();
    outIdentity = {};
    outHooks = {};

    Fast::Renderer3ds::PicaTevProgram program(
        Fast::Renderer3ds::PicaUninitializedTag{});
    if (Fast::Renderer3ds::DecodePicaTevProgram(packet.Registers, program) !=
        Fast::Renderer3ds::PicaTevDecodeError::None) {
        SetError(error, DescribeUnsupportedTev(packet, state));
        return false;
    }
    const auto& lighting =
        Fast::Sm3dl::DecodePicaFragmentLighting(packet.Registers);
    const bool procTexEnabled =
        (packet.Registers[0x080U] & (1U << 10U)) != 0U;
    const bool shadowProcTexReferenced =
        lighting.Enabled && lighting.ShadowFactorEnabled &&
        lighting.ShadowTextureUnit == 3U;
    const bool procTexReferenced =
        Sm3dlPicaReferencesProceduralTexture(packet) ||
        shadowProcTexReferenced;
    if (procTexReferenced && procTexEnabled &&
        !Sm3dlPicaProceduralTextureConfigurationSupported(packet)) {
        SetError(error, "invalid native procedural texture configuration");
        return false;
    }
    if (lighting.Enabled &&
        lighting.BumpMode != Fast::Sm3dl::PicaLightingBumpMode::None &&
        !IsTextureUnitSupported(lighting.BumpTextureUnit, state)) {
        SetError(error, "PICA fragment-lighting bump texture type is not supported");
        return false;
    }
    if (lighting.Enabled && lighting.ShadowFactorEnabled &&
        lighting.ShadowTextureUnit < 3U &&
        !IsTextureUnitSupported(lighting.ShadowTextureUnit, state)) {
        SetError(error, "PICA fragment-lighting shadow texture type is not supported");
        return false;
    }
    if (!Sm3dlPicaFragmentLightingConfigurationSupported(packet, error, purpose)) {
        return false;
    }
    const uint32_t fogMode = packet.Registers[0x0E0U] & 7U;
    if (fogMode != 0U && fogMode != 5U) {
        SetError(error, fogMode == 7U
                            ? "PICA gas fragment shader path is not connected"
                            : "PICA fog mode is invalid");
        return false;
    }

    const bool fragmentLighting = Sm3dlPicaFragmentLightingEnabled(packet);
    const bool lightingUsesLuts =
        fragmentLighting && Sm3dlPicaFragmentLightingUsesLuts(packet);
    const bool integerTexture0 =
        state.Textures[0].Type == 2U && state.Textures[0].Enabled;
    const bool shadowOutput = state.OutputMerger.FragmentOperationMode == 3U;
    const bool rasterDepth =
        Sm3dlPicaFragmentDepthIsRasterDepth(state, Sm3dlPicaTevMode::Parametric);
    const bool fastMath = TevExpressions::FragmentFastMath();

    uint8_t sampledTextureMask = 0U;
    Sm3dl::Renderer::PicaShaderSemantic drawSemantics =
        Sm3dl::Renderer::PicaShaderSemantic::None;
    bool supported = true;
    for (size_t stage = 0; stage < kTevStageRegisters.size(); ++stage) {
        const uint16_t base = kTevStageRegisters[stage];
        const uint32_t sources = packet.Registers[base];
        const uint32_t modifiers = packet.Registers[base + 1U];
        const uint32_t operations = packet.Registers[base + 2U];
        std::array<uint8_t, 3> colorSources = {
            static_cast<uint8_t>(sources & 0xFU),
            static_cast<uint8_t>((sources >> 4U) & 0xFU),
            static_cast<uint8_t>((sources >> 8U) & 0xFU)};
        std::array<uint8_t, 3> alphaSources = {
            static_cast<uint8_t>((sources >> 16U) & 0xFU),
            static_cast<uint8_t>((sources >> 20U) & 0xFU),
            static_cast<uint8_t>((sources >> 24U) & 0xFU)};
        if (stage == 0U) {
            for (size_t input = 0; input < 2U; ++input) {
                if (colorSources[input] == 0xFU) colorSources[input] = colorSources[2];
                if (alphaSources[input] == 0xFU) alphaSources[input] = alphaSources[2];
            }
        }
        for (size_t input = 0; input < 3U; ++input) {
            const uint8_t colorMod = static_cast<uint8_t>((modifiers >> (input * 4U)) & 0xFU);
            const uint8_t alphaMod = static_cast<uint8_t>((modifiers >> (12U + input * 4U)) & 7U);
            if (!IsSourceSupported(colorSources[input], state) ||
                !IsSourceSupported(alphaSources[input], state) ||
                !IsColorModifierSupported(colorMod) ||
                !IsAlphaModifierSupported(alphaMod)) {
                supported = false;
            }
        }
        const uint8_t colorOp = static_cast<uint8_t>(operations & 0xFU);
        const uint8_t colorMask = TevOperationInputMask(colorOp);
        sampledTextureMask |= SampledTextureMask(colorSources, colorMask, state);
        const uint8_t alphaOp = static_cast<uint8_t>((operations >> 16U) & 0xFU);
        const uint8_t alphaMask = colorOp == 7U ? 0U : TevOperationInputMask(alphaOp);
        if (colorOp != 7U) {
            sampledTextureMask |= SampledTextureMask(alphaSources, alphaMask, state);
        }
        if (InputMaskReferencesSource(colorSources, colorMask, 0U) ||
            InputMaskReferencesSource(alphaSources, alphaMask, 0U)) {
            drawSemantics |= Sm3dl::Renderer::PicaShaderSemantic::PrimaryColorConsumed;
        }
        if (InputMaskReferencesSource(colorSources, colorMask, 2U) ||
            InputMaskReferencesSource(alphaSources, alphaMask, 2U)) {
            drawSemantics |= Sm3dl::Renderer::PicaShaderSemantic::SecondaryFragmentColorConsumed;
        }
        if (!IsColorOperationSupported(colorOp) ||
            (colorOp != 7U && !IsAlphaOperationSupported(alphaOp))) {
            supported = false;
        }
    }
    if (!supported) {
        SetError(error, DescribeUnsupportedTev(packet, state));
        return false;
    }

    if (fragmentLighting) {
        if (lighting.BumpMode != Fast::Sm3dl::PicaLightingBumpMode::None &&
            lighting.BumpTextureUnit < outHooks.TextureSamples.size() &&
            state.Textures[lighting.BumpTextureUnit].Enabled) {
            sampledTextureMask |= static_cast<uint8_t>(1U << lighting.BumpTextureUnit);
        }
        if (lighting.ShadowFactorEnabled &&
            lighting.ShadowTextureUnit < outHooks.TextureSamples.size() &&
            state.Textures[lighting.ShadowTextureUnit].Enabled &&
            !(lighting.ShadowTextureUnit == 0U && state.Textures[0].Type >= 5U)) {
            sampledTextureMask |= static_cast<uint8_t>(1U << lighting.ShadowTextureUnit);
        }
    }

    const uint32_t variantKey =
        (fragmentLighting ? 1U : 0U) |
        (lightingUsesLuts ? 2U : 0U) |
        (integerTexture0 ? 4U : 0U) |
        (procTexEnabled ? 8U : 0U) |
        (shadowOutput ? 16U : 0U) |
        (rasterDepth ? 32U : 0U) |
        (fastMath ? 64U : 0U);

    auto& tmpl = templateCache[variantKey];
    if (!tmpl.Valid) {
        Sm3dlPicaGeneratedFragmentShader generated(Sm3dlPicaUninitializedTag{});
        if (!GenerateSm3dlPicaFragmentShader(
                packet, state, generated, error,
                Sm3dlPicaShaderBuildPurpose::OfflineSource,
                Sm3dlPicaTevMode::Parametric)) {
            return false;
        }
        tmpl.Source = std::make_shared<const std::string>(std::move(generated.Source));
        tmpl.Identity = generated.SourceIdentity;
        tmpl.BaseHooks = generated.Hooks;
        tmpl.BaseHooks.SampledTextureMask = 0U;
        tmpl.BaseHooks.TextureSamples = {};
        const uint32_t clearBits =
            static_cast<uint32_t>(Sm3dl::Renderer::PicaShaderSemantic::PrimaryColorConsumed) |
            static_cast<uint32_t>(Sm3dl::Renderer::PicaShaderSemantic::SecondaryFragmentColorConsumed);
        tmpl.BaseHooks.Semantics = static_cast<Sm3dl::Renderer::PicaShaderSemantic>(
            static_cast<uint32_t>(tmpl.BaseHooks.Semantics) & ~clearBits);
        tmpl.Valid = true;
    }

    outStateKey = ComputeSm3dlPicaFragmentShaderStateKey(
        packet, state, Sm3dlPicaTevMode::Parametric);
    outSource = tmpl.Source;
    outIdentity = tmpl.Identity;
    outHooks = tmpl.BaseHooks;
    outHooks.Semantics |= drawSemantics;
    outHooks.SampledTextureMask = sampledTextureMask;
    for (uint8_t texture = 0U; texture < outHooks.TextureSamples.size(); ++texture) {
        if (!outHooks.SamplesTexture(texture)) {
            continue;
        }
        auto& sample = outHooks.TextureSamples[texture];
        sample.Coordinate =
            texture == 2U && state.Texture2UsesCoordinate1 ? 1U : texture;
        sample.Operation =
            texture == 0U && state.Textures[texture].Type == 2U
                ? Sm3dl::Renderer::PicaTextureCoordinateOperation::Shadow2DNative
            : texture == 0U && state.Textures[texture].Type == 3U
                ? Sm3dl::Renderer::PicaTextureCoordinateOperation::ProjectedNativeVFlip
                : Sm3dl::Renderer::PicaTextureCoordinateOperation::NativeVFlip;
    }
    return true;
}

} // namespace Sm3dlNativeGame
