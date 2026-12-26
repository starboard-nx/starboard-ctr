// Differential equivalence tests for B04 (fewer bytes copied and cleared per
// draw). Every changed structure and function is checked against frozen
// reference ("old way") builders across plan fields, packed vertex and
// fragment uniform bytes, deferred placeholders, interpolated samples and
// frontend/submission capture.
#include "sm3dl_native_a32_memory.h"
#include "sm3dl_native_pica_deferred_plan.h"
#include "sm3dl_native_pica_presentation_scheduler.h"
#include "sm3dl_native_pica_visual_savestate.h"
#include "sm3dl_native_pica_vulkan_bridge.h"

#include "fast/backends/pica_ab_cycle.h"
#include "fast/sm3dl/pica_fragment_lighting.h"
#include "fast/sm3dl/pica_uniform_layout.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <source_location>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace Sm3dlNativeGame;

[[noreturn]] void Fail(std::string_view message,
                       std::source_location loc = std::source_location::current()) {
    std::fprintf(stderr, "sm3dl_pica_draw_copy_equivalence_tests:%u: %.*s\n",
                 loc.line(), static_cast<int>(message.size()), message.data());
    std::exit(1);
}

void Require(bool condition, std::string_view message,
             std::source_location loc = std::source_location::current()) {
    if (!condition) Fail(message, loc);
}

void Require(bool condition, const std::string& message,
             std::source_location loc = std::source_location::current()) {
    if (!condition) Fail(std::string_view(message), loc);
}

void Require(bool condition, const char* message,
             std::source_location loc = std::source_location::current()) {
    if (!condition) Fail(std::string_view(message), loc);
}

// --- Frozen reference ("old way") decoders and uniform packers ---

float RefDecodePicaFloat(uint32_t raw, uint32_t exponentBits, uint32_t mantissaBits) {
    const uint32_t exponentMask = (1U << exponentBits) - 1U;
    const uint32_t mantissaMask = (1U << mantissaBits) - 1U;
    const uint32_t exponent = (raw >> mantissaBits) & exponentMask;
    const uint32_t mantissa = raw & mantissaMask;
    const bool negative = ((raw >> (exponentBits + mantissaBits)) & 1U) != 0U;
    const int bias = (1 << (exponentBits - 1U)) - 1;
    float value = 0.0F;
    if (exponent == exponentMask) {
        value = mantissa == 0U ? INFINITY : NAN;
    } else if (exponent == 0U) {
        value = std::ldexp(static_cast<float>(mantissa),
                           1 - bias - static_cast<int>(mantissaBits));
    } else {
        value = std::ldexp(1.0F + static_cast<float>(mantissa) /
                                      static_cast<float>(1U << mantissaBits),
                           static_cast<int>(exponent) - bias);
    }
    return negative ? -value : value;
}

float RefDecodeFloat16(uint32_t raw) {
    return RefDecodePicaFloat(raw & 0xFFFFU, 5U, 10U);
}

float RefDecodeFloat20(uint32_t raw) {
    return RefDecodePicaFloat(raw & 0xFFFFFU, 7U, 12U);
}

float RefDecodeSignedFixed13(uint32_t raw) {
    int32_t value = static_cast<int32_t>(raw & 0x1FFFU);
    if ((value & 0x1000) != 0) value -= 0x2000;
    return static_cast<float>(value) / 2047.0F;
}

std::array<float, 4> RefDecodeRgba8Color(uint32_t raw) {
    return {
        static_cast<float>(raw & 0xFFU) / 255.0F,
        static_cast<float>((raw >> 8U) & 0xFFU) / 255.0F,
        static_cast<float>((raw >> 16U) & 0xFFU) / 255.0F,
        static_cast<float>((raw >> 24U) & 0xFFU) / 255.0F,
    };
}

Fast::Sm3dl::PicaLightingColor RefDecodeLightingColor(uint32_t raw) {
    return {{
        static_cast<float>((raw >> 20U) & 0xFFU) / 255.0F,
        static_cast<float>((raw >> 10U) & 0xFFU) / 255.0F,
        static_cast<float>(raw & 0xFFU) / 255.0F,
    }};
}

float RefDecodeLutScale(uint8_t value) {
    switch (value & 7U) {
    case 0: return 1.0F;
    case 1: return 2.0F;
    case 2: return 4.0F;
    case 3: return 8.0F;
    case 6: return 0.25F;
    case 7: return 0.5F;
    default: return 1.0F;
    }
}

Fast::Sm3dl::PicaFragmentLightingState RefDecodeFragmentLighting(
    std::span<const uint32_t> registers) {
    Fast::Sm3dl::PicaFragmentLightingState state{};
    if (registers.size() < 0x300U) return state;
    state.Enabled = (registers[0x08FU] & 1U) != 0U &&
                    (registers[0x1C6U] & 1U) == 0U;
    state.ActiveLightCount = state.Enabled
                                 ? static_cast<uint8_t>((registers[0x1C2U] & 7U) + 1U)
                                 : 0U;
    state.Config0 = registers[0x1C3U];
    state.Config1 = registers[0x1C4U];
    state.GlobalAmbient = RefDecodeLightingColor(registers[0x1C0U]);
    state.ShadowFactorEnabled = (state.Config0 & 1U) != 0U;
    state.FresnelSelector = static_cast<uint8_t>((state.Config0 >> 2U) & 3U);
    state.EnvironmentConfiguration = static_cast<uint8_t>((state.Config0 >> 4U) & 0xFU);
    state.ShadowPrimary = ((state.Config0 >> 16U) & 1U) != 0U;
    state.ShadowSecondary = ((state.Config0 >> 17U) & 1U) != 0U;
    state.InvertShadow = ((state.Config0 >> 18U) & 1U) != 0U;
    state.ShadowAlpha = ((state.Config0 >> 19U) & 1U) != 0U;
    state.BumpTextureUnit = static_cast<uint8_t>((state.Config0 >> 22U) & 3U);
    state.ShadowTextureUnit = static_cast<uint8_t>((state.Config0 >> 24U) & 3U);
    state.ClampHighlights = ((state.Config0 >> 27U) & 1U) != 0U;
    state.BumpMode = static_cast<Fast::Sm3dl::PicaLightingBumpMode>(
        (state.Config0 >> 28U) & 3U);
    state.RecalculateBumpVectors = ((state.Config0 >> 30U) & 1U) == 0U;

    const uint32_t permutation = registers[0x1D9U];
    for (size_t slot = 0; slot < state.LightPermutation.size(); ++slot) {
        state.LightPermutation[slot] =
            static_cast<uint8_t>((permutation >> (slot * 4U)) & 7U);
    }
    for (size_t i = 0; i < state.Lights.size(); ++i) {
        const size_t base = 0x140U + i * 0x10U;
        auto& light = state.Lights[i];
        light.Specular0 = RefDecodeLightingColor(registers[base]);
        light.Specular1 = RefDecodeLightingColor(registers[base + 1U]);
        light.Diffuse = RefDecodeLightingColor(registers[base + 2U]);
        light.Ambient = RefDecodeLightingColor(registers[base + 3U]);
        const uint32_t xy = registers[base + 4U];
        light.Position = {RefDecodeFloat16(xy), RefDecodeFloat16(xy >> 16U),
                          RefDecodeFloat16(registers[base + 5U])};
        const uint32_t spotXy = registers[base + 6U];
        light.SpotDirection = {RefDecodeSignedFixed13(spotXy),
                               RefDecodeSignedFixed13(spotXy >> 16U),
                               RefDecodeSignedFixed13(registers[base + 7U])};
        const uint32_t cfg = registers[base + 9U];
        light.Directional = (cfg & 1U) != 0U;
        light.TwoSidedDiffuse = (cfg & 2U) != 0U;
        light.GeometricFactor0 = (cfg & 4U) != 0U;
        light.GeometricFactor1 = (cfg & 8U) != 0U;
        light.DistanceAttenuationBias = RefDecodeFloat20(registers[base + 10U]);
        light.DistanceAttenuationScale = RefDecodeFloat20(registers[base + 11U]);
        light.ShadowEnabled = ((state.Config1 >> i) & 1U) == 0U;
        light.SpotAttenuationEnabled = ((state.Config1 >> (8U + i)) & 1U) == 0U;
        light.DistanceAttenuationEnabled = ((state.Config1 >> (24U + i)) & 1U) == 0U;
    }
    constexpr std::array<uint8_t, 7> shifts{0, 4, 8, 12, 16, 20, 24};
    const uint32_t absolute = registers[0x1D0U];
    const uint32_t input = registers[0x1D1U];
    const uint32_t scale = registers[0x1D2U];
    for (size_t i = 0; i < state.LutSamplers.size(); ++i) {
        const uint8_t shift = shifts[i];
        state.LutSamplers[i].AbsoluteInput = ((absolute >> (shift + 1U)) & 1U) == 0U;
        state.LutSamplers[i].Input =
            static_cast<Fast::Sm3dl::PicaLightingLutInput>((input >> shift) & 7U);
        state.LutSamplers[i].Scale =
            RefDecodeLutScale(static_cast<uint8_t>((scale >> shift) & 7U));
    }
    return state;
}

Sm3dlPicaVertexUniformState RefBuildVertexUniforms(const Sm3dlPicaDrawPacket& packet) {
    Sm3dlPicaVertexUniformState u{};
    for (size_t i = 0; i < packet.VertexShader.BooleanUniforms.size(); ++i) {
        if (packet.VertexShader.BooleanUniforms[i]) u.BooleanMask |= (1U << i);
    }
    for (size_t r = 0; r < u.Integers.size(); ++r) {
        for (size_t c = 0; c < u.Integers[r].size(); ++c) {
            u.Integers[r][c] = packet.VertexShader.IntegerUniforms[r][c];
        }
    }
    packet.VertexShader.FloatUniforms.CopyTo(u.Floats);
    return u;
}

Fast::Renderer3ds::PicaProcTexProgram RefBuildProcTexProgram(
    const Sm3dlPicaDrawPacket& packet) {
    Fast::Renderer3ds::PicaProcTexProgram result{};
    result.Registers[0] = {packet.Registers[0x80U], packet.Registers[0xA8U],
                           packet.Registers[0xA9U], packet.Registers[0xAAU]};
    result.Registers[1] = {packet.Registers[0xABU], packet.Registers[0xACU],
                           packet.Registers[0xADU], 0U};
    if ((packet.Registers[0x80U] & 1024U) == 0U) return result;
    size_t idx = 0;
    const auto append = [&](const auto& table) {
        for (size_t j = 0; j < table.size(); ++j) {
            result.Lut[idx / 4U][idx % 4U] = table[j];
            ++idx;
        }
    };
    append(packet.ProcTexLuts.Noise);
    append(packet.ProcTexLuts.ColorMap);
    append(packet.ProcTexLuts.AlphaMap);
    append(packet.ProcTexLuts.Color);
    append(packet.ProcTexLuts.ColorDifference);
    return result;
}

std::array<uint8_t, Fast::Sm3dl::kPicaPackedVertexUniformSize>
RefPackVertexUniforms(const Sm3dlPicaVertexUniformState& uniforms, bool flipViewport) {
    std::array<uint8_t, Fast::Sm3dl::kPicaPackedVertexUniformSize> bytes{};
    std::memcpy(bytes.data() + Fast::Sm3dl::kPicaPackedVertexBooleanMaskOffset,
                &uniforms.BooleanMask, sizeof(uniforms.BooleanMask));
    const int32_t flip = flipViewport ? 1 : 0;
    std::memcpy(bytes.data() + Fast::Sm3dl::kPicaPackedVertexFlipViewportOffset,
                &flip, sizeof(flip));
    std::memcpy(bytes.data() + Fast::Sm3dl::kPicaPackedVertexIntegerOffset,
                uniforms.Integers.data(), sizeof(uniforms.Integers));
    std::memcpy(bytes.data() + Fast::Sm3dl::kPicaPackedVertexFloatOffset,
                uniforms.Floats.data(), sizeof(uniforms.Floats));
    return bytes;
}

std::array<uint8_t, Fast::Sm3dl::kPicaPackedFragmentUniformSize>
RefPackFragmentUniformsFromPacket(const Sm3dlPicaDrawPacket& packet,
                                  const Sm3dlPicaViewportState& viewport) {
    std::array<uint8_t, Fast::Sm3dl::kPicaPackedFragmentUniformSize> bytes{};
    static constexpr std::array<uint16_t, 6> kTevStages{
        0x0C0U, 0x0C8U, 0x0D0U, 0x0D8U, 0x0F0U, 0x0F8U};
    std::array<std::array<float, 4>, 6> tevConsts{};
    for (size_t s = 0; s < kTevStages.size(); ++s) {
        tevConsts[s] = RefDecodeRgba8Color(packet.Registers[kTevStages[s] + 3U]);
    }
    const auto combColor = RefDecodeRgba8Color(packet.Registers[0x0FDU]);
    const int32_t alphaRef = static_cast<int32_t>((packet.Registers[0x104U] >> 8U) & 0xFFU);
    const int32_t shadowTexBias = static_cast<int32_t>(packet.Registers[0x08BU] & 0x00FFFFFEU);
    const int32_t shadowOrtho = static_cast<int32_t>(packet.Registers[0x08BU] & 1U);
    const float shadowConst = RefDecodeFloat16(packet.Registers[0x130U]);
    const float shadowLin = RefDecodeFloat16(packet.Registers[0x130U] >> 16U);
    const auto fogColor = RefDecodeRgba8Color(packet.Registers[0x0E1U]);
    std::array<float, 4> lodBias{0.0F, 0.0F, 0.0F, 0.0F};
    static constexpr std::array<uint16_t, 3> kLodRegs{0x084U, 0x094U, 0x09CU};
    for (size_t t = 0; t < kLodRegs.size(); ++t) {
        const uint32_t raw = packet.Registers[kLodRegs[t]] & 0x1FFFU;
        const int32_t signedRaw =
            (raw & 0x1000U) != 0U ? static_cast<int32_t>(raw) - 0x2000 : static_cast<int32_t>(raw);
        lodBias[t] = static_cast<float>(signedRaw) / 256.0F;
    }
    const auto lightingState = RefDecodeFragmentLighting(packet.Registers.ToArray());
    Sm3dlPicaFragmentLightingUniformState lightUni{};
    lightUni.GlobalAmbient = {lightingState.GlobalAmbient.Rgb[0],
                              lightingState.GlobalAmbient.Rgb[1],
                              lightingState.GlobalAmbient.Rgb[2], 0.0F};
    for (size_t i = 0; i < lightingState.Lights.size(); ++i) {
        const auto& l = lightingState.Lights[i];
        lightUni.Specular0[i] = {l.Specular0.Rgb[0], l.Specular0.Rgb[1], l.Specular0.Rgb[2], 0.0F};
        lightUni.Specular1[i] = {l.Specular1.Rgb[0], l.Specular1.Rgb[1], l.Specular1.Rgb[2], 0.0F};
        lightUni.Diffuse[i] = {l.Diffuse.Rgb[0], l.Diffuse.Rgb[1], l.Diffuse.Rgb[2], 0.0F};
        lightUni.Ambient[i] = {l.Ambient.Rgb[0], l.Ambient.Rgb[1], l.Ambient.Rgb[2], 0.0F};
        lightUni.Position[i] = {l.Position[0], l.Position[1], l.Position[2], 0.0F};
        lightUni.SpotDirection[i] = {l.SpotDirection[0], l.SpotDirection[1], l.SpotDirection[2], 0.0F};
        lightUni.Attenuation[i] = {l.DistanceAttenuationBias, l.DistanceAttenuationScale, 0.0F, 0.0F};
    }
    Fast::Renderer3ds::PicaTevProgram tevProg{};
    Fast::Renderer3ds::DecodePicaTevProgram(packet.Registers, tevProg);
    const auto lightProg = Fast::Sm3dl::BuildPicaLightingProgram(lightingState);
    const std::array<uint32_t, 4> fragCtrl{
        packet.Registers[0x0E0U], packet.Registers[0x104U],
        packet.Registers[0x080U], packet.Registers[0x083U]};
    const auto procTex = RefBuildProcTexProgram(packet);

    std::memcpy(bytes.data() + Fast::Sm3dl::kPicaPackedFragmentTevConstantsOffset,
                tevConsts.data(), sizeof(tevConsts));
    std::memcpy(bytes.data() + Fast::Sm3dl::kPicaPackedFragmentCombinerBufferOffset,
                combColor.data(), sizeof(combColor));
    std::memcpy(bytes.data() + Fast::Sm3dl::kPicaPackedFragmentAlphaReferenceOffset,
                &alphaRef, sizeof(alphaRef));
    std::memcpy(bytes.data() + Fast::Sm3dl::kPicaPackedFragmentDepthScaleOffset,
                &viewport.DepthRange, sizeof(viewport.DepthRange));
    std::memcpy(bytes.data() + Fast::Sm3dl::kPicaPackedFragmentDepthOffsetOffset,
                &viewport.NearPlane, sizeof(viewport.NearPlane));
    const int32_t wBuffering = viewport.ZBuffering ? 0 : 1;
    std::memcpy(bytes.data() + Fast::Sm3dl::kPicaPackedFragmentWBufferingOffset,
                &wBuffering, sizeof(wBuffering));
    std::memcpy(bytes.data() + Fast::Sm3dl::kPicaPackedFragmentFogColorOffset,
                fogColor.data(), sizeof(fogColor));
    for (size_t pair = 0; pair < 64U; ++pair) {
        const auto decodeEntry = [&](size_t idx) -> std::array<float, 2> {
            const uint32_t raw = packet.FogLut[idx];
            const uint32_t val = (raw >> 13U) & 0x7FFU;
            const uint32_t diffBits = raw & 0x1FFFU;
            const int32_t diff = (diffBits & 0x1000U) != 0U
                                     ? static_cast<int32_t>(diffBits | 0xFFFFE000U)
                                     : static_cast<int32_t>(diffBits);
            return {static_cast<float>(val) / 2047.0F,
                    static_cast<float>(diff) / 2047.0F};
        };
        const auto e0 = decodeEntry(pair * 2U);
        const auto e1 = decodeEntry(pair * 2U + 1U);
        const std::array<float, 4> packed{e0[0], e0[1], e1[0], e1[1]};
        std::memcpy(bytes.data() + Fast::Sm3dl::kPicaPackedFragmentFogLutOffset +
                        pair * sizeof(packed),
                    packed.data(), sizeof(packed));
    }
    std::memcpy(bytes.data() + Fast::Sm3dl::kPicaPackedFragmentTextureLodBiasOffset,
                lodBias.data(), sizeof(lodBias));
    std::memcpy(bytes.data() + Fast::Sm3dl::kPicaPackedFragmentLightingSpecular0Offset,
                lightUni.Specular0.data(), sizeof(lightUni.Specular0));
    std::memcpy(bytes.data() + Fast::Sm3dl::kPicaPackedFragmentLightingSpecular1Offset,
                lightUni.Specular1.data(), sizeof(lightUni.Specular1));
    std::memcpy(bytes.data() + Fast::Sm3dl::kPicaPackedFragmentLightingDiffuseOffset,
                lightUni.Diffuse.data(), sizeof(lightUni.Diffuse));
    std::memcpy(bytes.data() + Fast::Sm3dl::kPicaPackedFragmentLightingAmbientOffset,
                lightUni.Ambient.data(), sizeof(lightUni.Ambient));
    std::memcpy(bytes.data() + Fast::Sm3dl::kPicaPackedFragmentLightingPositionOffset,
                lightUni.Position.data(), sizeof(lightUni.Position));
    std::memcpy(bytes.data() + Fast::Sm3dl::kPicaPackedFragmentLightingSpotDirectionOffset,
                lightUni.SpotDirection.data(), sizeof(lightUni.SpotDirection));
    std::memcpy(bytes.data() + Fast::Sm3dl::kPicaPackedFragmentLightingAttenuationOffset,
                lightUni.Attenuation.data(), sizeof(lightUni.Attenuation));
    std::memcpy(bytes.data() + Fast::Sm3dl::kPicaPackedFragmentLightingGlobalAmbientOffset,
                lightUni.GlobalAmbient.data(), sizeof(lightUni.GlobalAmbient));
    std::memcpy(bytes.data() + Fast::Sm3dl::kPicaPackedFragmentShadowTextureBiasOffset,
                &shadowTexBias, sizeof(shadowTexBias));
    std::memcpy(bytes.data() + Fast::Sm3dl::kPicaPackedFragmentShadowOrthographicOffset,
                &shadowOrtho, sizeof(shadowOrtho));
    std::memcpy(bytes.data() + Fast::Sm3dl::kPicaPackedFragmentShadowBiasConstantOffset,
                &shadowConst, sizeof(shadowConst));
    std::memcpy(bytes.data() + Fast::Sm3dl::kPicaPackedFragmentShadowBiasLinearOffset,
                &shadowLin, sizeof(shadowLin));
    std::memcpy(bytes.data() + Fast::Sm3dl::kPicaPackedFragmentTevProgramOffset,
                &tevProg, sizeof(tevProg));
    std::memcpy(bytes.data() + Fast::Sm3dl::kPicaPackedFragmentLightingProgramOffset,
                &lightProg, sizeof(lightProg));
    std::memcpy(bytes.data() + Fast::Sm3dl::kPicaPackedFragmentControlOffset,
                fragCtrl.data(), sizeof(fragCtrl));
    std::memcpy(bytes.data() + Fast::Sm3dl::kPicaPackedFragmentProcTexOffset,
                &procTex, sizeof(procTex));
    return bytes;
}

class CapturingBackend final : public Sm3dl::Renderer::PicaRenderBackend {
  public:
    std::vector<uint8_t> VertexUniforms;
    std::vector<uint8_t> FragmentUniforms;
    std::vector<uint8_t> PreparedVertexUniforms;
    std::vector<uint8_t> PreparedFragmentUniforms;
    bool PrepNeedsFragment = false;
    const Sm3dlPicaVulkanDrawPlan* NestedPlan = nullptr;
    std::vector<uint8_t> NestedFragmentUniforms;

    bool PicaSequenceDrawPreparationNeedsFragmentState() const override {
        return PrepNeedsFragment;
    }

    bool SupportsPicaDepthOnlyDraws() const override {
        return true;
    }

    bool SubmitPicaDraw(const Sm3dl::Renderer::PicaDrawView& draw,
                        std::string* error) override {
        VertexUniforms.assign(draw.VertexUniformBytes.begin(),
                              draw.VertexUniformBytes.end());
        FragmentUniforms.assign(draw.FragmentUniformBytes.begin(),
                                draw.FragmentUniformBytes.end());
        if (NestedPlan != nullptr) {
            const Sm3dlPicaVulkanDrawPlan* nested = NestedPlan;
            NestedPlan = nullptr;
            CapturingBackend inner;
            if (!SubmitSm3dlPicaVulkanDrawPlan(inner, *nested, error)) {
                return false;
            }
            NestedFragmentUniforms = std::move(inner.FragmentUniforms);
            // Verify outer span was not clobbered by nested re-entrant call.
            Require(std::equal(FragmentUniforms.begin(), FragmentUniforms.end(),
                               draw.FragmentUniformBytes.begin()),
                    "nested SubmitSm3dlPicaVulkanDrawPlan clobbered outer FragmentUniformBytes");
            Require(std::equal(VertexUniforms.begin(), VertexUniforms.end(),
                               draw.VertexUniformBytes.begin()),
                    "nested SubmitSm3dlPicaVulkanDrawPlan clobbered outer VertexUniformBytes");
        }
        return true;
    }

    bool PreparePicaSequenceDraw(const Sm3dl::Renderer::PicaDrawView& draw,
                                 std::string*) override {
        PreparedVertexUniforms.assign(draw.VertexUniformBytes.begin(),
                                      draw.VertexUniformBytes.end());
        PreparedFragmentUniforms.assign(draw.FragmentUniformBytes.begin(),
                                        draw.FragmentUniformBytes.end());
        return true;
    }

    bool SubmitPicaDisplayTransfer(
        const Sm3dl::Renderer::PicaDisplayTransferView&, std::string*) override {
        return true;
    }

    bool ClearPicaRenderTarget(uint64_t, uint32_t, std::string*) override {
        return true;
    }

    bool SubmitPicaMemoryFill(
        const Sm3dl::Renderer::PicaMemoryFillView&, std::string*) override {
        return true;
    }
};

template <typename T>
bool SameBits(const T& a, const T& b) {
    return std::memcmp(&a, &b, sizeof(T)) == 0;
}

bool SameFloatBits(float a, float b) {
    return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b);
}

bool SameTextureState(const Sm3dlPicaTextureState& a,
                      const Sm3dlPicaTextureState& b) {
    return a.Enabled == b.Enabled && a.Width == b.Width &&
           a.Height == b.Height && a.PhysicalAddress == b.PhysicalAddress &&
           a.Format == b.Format && a.Type == b.Type &&
           a.WrapS == b.WrapS && a.WrapT == b.WrapT &&
           a.MinLinear == b.MinLinear && a.MagLinear == b.MagLinear &&
           a.MipLinear == b.MipLinear && a.LodBiasRaw == b.LodBiasRaw &&
           a.MinMipLevel == b.MinMipLevel && a.MaxMipLevel == b.MaxMipLevel &&
           a.BorderColor == b.BorderColor;
}

bool SameDrawState(const Sm3dlPicaDecodedDrawState& a,
                   const Sm3dlPicaDecodedDrawState& b) {
    const auto& va = a.VertexInput;
    const auto& vb = b.VertexInput;
    if (va.PhysicalBaseAddress != vb.PhysicalBaseAddress ||
        va.AttributeCount != vb.AttributeCount || va.Indexed != vb.Indexed ||
        va.IndicesAre16Bit != vb.IndicesAre16Bit ||
        va.IndexPhysicalAddress != vb.IndexPhysicalAddress ||
        va.VertexCount != vb.VertexCount || va.VertexOffset != vb.VertexOffset)
        return false;
    for (size_t i = 0; i < va.Attributes.size(); ++i) {
        if (va.Attributes[i].Format != vb.Attributes[i].Format ||
            va.Attributes[i].ComponentCount != vb.Attributes[i].ComponentCount ||
            va.Attributes[i].Default != vb.Attributes[i].Default)
            return false;
    }
    for (size_t i = 0; i < va.Loaders.size(); ++i) {
        if (va.Loaders[i].DataOffset != vb.Loaders[i].DataOffset ||
            va.Loaders[i].PhysicalAddress != vb.Loaders[i].PhysicalAddress ||
            va.Loaders[i].ByteStride != vb.Loaders[i].ByteStride ||
            va.Loaders[i].ComponentCount != vb.Loaders[i].ComponentCount ||
            va.Loaders[i].Components != vb.Loaders[i].Components)
            return false;
    }
    for (size_t i = 0; i < a.Textures.size(); ++i) {
        if (!SameTextureState(a.Textures[i], b.Textures[i])) return false;
    }
    if (a.Texture2UsesCoordinate1 != b.Texture2UsesCoordinate1) return false;
    if (a.Framebuffer.ColorPhysicalAddress != b.Framebuffer.ColorPhysicalAddress ||
        a.Framebuffer.DepthPhysicalAddress != b.Framebuffer.DepthPhysicalAddress ||
        a.Framebuffer.Width != b.Framebuffer.Width ||
        a.Framebuffer.Height != b.Framebuffer.Height ||
        a.Framebuffer.ColorFormat != b.Framebuffer.ColorFormat ||
        a.Framebuffer.DepthFormat != b.Framebuffer.DepthFormat ||
        a.Framebuffer.Flipped != b.Framebuffer.Flipped ||
        a.Framebuffer.ColorWriteEnabled != b.Framebuffer.ColorWriteEnabled ||
        a.Framebuffer.DepthStencilWriteEnabled != b.Framebuffer.DepthStencilWriteEnabled)
        return false;
    if (!SameFloatBits(a.Viewport.HalfWidth, b.Viewport.HalfWidth) ||
        !SameFloatBits(a.Viewport.HalfHeight, b.Viewport.HalfHeight) ||
        !SameFloatBits(a.Viewport.DepthRange, b.Viewport.DepthRange) ||
        !SameFloatBits(a.Viewport.NearPlane, b.Viewport.NearPlane) ||
        a.Viewport.CornerX != b.Viewport.CornerX ||
        a.Viewport.CornerY != b.Viewport.CornerY ||
        a.Viewport.ZBuffering != b.Viewport.ZBuffering ||
        a.Viewport.WidePlacement != b.Viewport.WidePlacement ||
        a.Viewport.NoPlacementGlide != b.Viewport.NoPlacementGlide ||
        !SameFloatBits(a.Viewport.WideCanvasShift, b.Viewport.WideCanvasShift) ||
        !SameFloatBits(a.Viewport.BottomScrimAlpha, b.Viewport.BottomScrimAlpha) ||
        !SameFloatBits(a.Viewport.GlyphOutline, b.Viewport.GlyphOutline) ||
        !SameFloatBits(a.Viewport.SubpixelShiftX, b.Viewport.SubpixelShiftX) ||
        !SameFloatBits(a.Viewport.SubpixelShiftY, b.Viewport.SubpixelShiftY) ||
        !SameFloatBits(a.Viewport.BottomScrimHeightFrac, b.Viewport.BottomScrimHeightFrac))
        return false;
    if (a.Scissor.Mode != b.Scissor.Mode || a.Scissor.X1 != b.Scissor.X1 ||
        a.Scissor.Y1 != b.Scissor.Y1 || a.Scissor.X2 != b.Scissor.X2 ||
        a.Scissor.Y2 != b.Scissor.Y2)
        return false;
    if (a.CullMode != b.CullMode || a.Topology != b.Topology) return false;
    const auto& oa = a.OutputMerger;
    const auto& ob = b.OutputMerger;
    if (oa.FragmentOperationMode != ob.FragmentOperationMode ||
        oa.ColorWriteMask != ob.ColorWriteMask ||
        oa.LogicOperation != ob.LogicOperation ||
        oa.Depth.TestEnabled != ob.Depth.TestEnabled ||
        oa.Depth.WriteEnabled != ob.Depth.WriteEnabled ||
        oa.Depth.Compare != ob.Depth.Compare ||
        oa.Stencil.Enabled != ob.Stencil.Enabled ||
        oa.Stencil.Compare != ob.Stencil.Compare ||
        oa.Stencil.Reference != ob.Stencil.Reference ||
        oa.Stencil.CompareMask != ob.Stencil.CompareMask ||
        oa.Stencil.WriteMask != ob.Stencil.WriteMask ||
        oa.Stencil.Fail != ob.Stencil.Fail ||
        oa.Stencil.DepthFail != ob.Stencil.DepthFail ||
        oa.Stencil.Pass != ob.Stencil.Pass ||
        oa.Blend.Enabled != ob.Blend.Enabled ||
        oa.Blend.ColorEquation != ob.Blend.ColorEquation ||
        oa.Blend.AlphaEquation != ob.Blend.AlphaEquation ||
        oa.Blend.SourceColor != ob.Blend.SourceColor ||
        oa.Blend.DestinationColor != ob.Blend.DestinationColor ||
        oa.Blend.SourceAlpha != ob.Blend.SourceAlpha ||
        oa.Blend.DestinationAlpha != ob.Blend.DestinationAlpha ||
        !SameBits(oa.Blend.ConstantColor, ob.Blend.ConstantColor))
        return false;
    const auto& sa = a.ShaderInterface;
    const auto& sb = b.ShaderInterface;
    if (sa.GeometryShaderEnabled != sb.GeometryShaderEnabled ||
        sa.VertexMainOffset != sb.VertexMainOffset ||
        sa.MaximumInputAttribute != sb.MaximumInputAttribute ||
        sa.InputRegisterByAttribute != sb.InputRegisterByAttribute ||
        sa.OutputMask != sb.OutputMask)
        return false;
    if (a.FlatRows.PositionOnly != b.FlatRows.PositionOnly ||
        a.FlatRows.ColorOnly != b.FlatRows.ColorOnly ||
        a.FlatRows.Read != b.FlatRows.Read ||
        a.FlatRows.Discrete != b.FlatRows.Discrete ||
        a.FlatRows.IndexedRead != b.FlatRows.IndexedRead ||
        a.FlatRows.ComponentMasksKnown != b.FlatRows.ComponentMasksKnown ||
        (a.FlatRows.ComponentMasksKnown &&
         a.FlatRows.DiscreteComponentMasks != b.FlatRows.DiscreteComponentMasks) ||
        a.FlatRows.Known != b.FlatRows.Known)
        return false;
    return true;
}

bool SameVertexUniforms(const Sm3dlPicaVertexUniformState& a,
                        const Sm3dlPicaVertexUniformState& b) {
    return a.BooleanMask == b.BooleanMask &&
           SameBits(a.Integers, b.Integers) &&
           SameBits(a.Floats, b.Floats);
}

void RequireSameFragmentUniforms(const Sm3dlPicaFragmentUniformState& a,
                                 const Sm3dlPicaFragmentUniformState& b,
                                 std::string_view ctx) {
    const auto fail = [&](std::string_view field) {
        Fail(std::string(ctx) + ": fragment uniform " + std::string(field) + " differs");
    };
    if (!SameBits(a.TevConstants, b.TevConstants)) fail("TevConstants");
    if (!SameBits(a.CombinerBufferColor, b.CombinerBufferColor)) fail("CombinerBufferColor");
    if (a.AlphaReference != b.AlphaReference) fail("AlphaReference");
    if (!SameBits(a.FogColor, b.FogColor)) fail("FogColor");
    if (!SameBits(a.FogLut.Values(), b.FogLut.Values())) fail("FogLut");
    if (!SameBits(a.TextureLodBias, b.TextureLodBias)) fail("TextureLodBias");
    if (!SameBits(a.Lighting, b.Lighting)) fail("Lighting");
    if (a.ShadowTextureBias != b.ShadowTextureBias ||
        a.ShadowOrthographic != b.ShadowOrthographic ||
        !SameFloatBits(a.ShadowBiasConstant, b.ShadowBiasConstant) ||
        !SameFloatBits(a.ShadowBiasLinear, b.ShadowBiasLinear))
        fail("Shadow");
    if (!SameBits(a.TevProgram, b.TevProgram)) fail("TevProgram");
    if (!SameBits(a.LightingProgram, b.LightingProgram)) fail("LightingProgram");
    if (!SameBits(a.FragmentControl, b.FragmentControl)) fail("FragmentControl");
    if (a.ProcTexProgram.Registers != b.ProcTexProgram.Registers) fail("ProcTexProgram.Registers");
    for (size_t i = 0; i < 224U; ++i) {
        if (a.ProcTexProgram.Lut[i] != b.ProcTexProgram.Lut[i]) {
            fail("ProcTexProgram.Lut");
        }
    }
}

void RequireSamePlanComplete(const Sm3dlPicaVulkanDrawPlan& expected,
                             const Sm3dlPicaVulkanDrawPlan& actual,
                             std::string_view ctx) {
    const auto fail = [&](std::string_view field) {
        Fail(std::string(ctx) + ": plan field " + std::string(field) + " differs");
    };
    if ((expected.Deferred == nullptr) != (actual.Deferred == nullptr)) fail("Deferred");
    if (expected.SubmissionId != actual.SubmissionId) fail("SubmissionId");
    if (expected.CommandListAddress != actual.CommandListAddress ||
        expected.CommandListOffsetWords != actual.CommandListOffsetWords)
        fail("CommandList");
    if (expected.CompositionDomain != actual.CompositionDomain ||
        expected.Composition != actual.Composition)
        fail("Composition");
    if (!(expected.LightBinding == actual.LightBinding)) fail("LightBinding");
    if (!(expected.CanonicalIdentity == actual.CanonicalIdentity)) fail("CanonicalIdentity");
    if (!(expected.FragmentFeatures == actual.FragmentFeatures)) fail("FragmentFeatures");
    if (expected.VertexShader.StateKey != actual.VertexShader.StateKey ||
        expected.ResolvedVertexShaderSource() != actual.ResolvedVertexShaderSource() ||
        !(expected.VertexShader.SourceIdentity == actual.VertexShader.SourceIdentity))
        fail("VertexShader");
    if (!SameVertexUniforms(expected.VertexShader.Uniforms, actual.VertexShader.Uniforms))
        fail("VertexShader.Uniforms");
    if (expected.FragmentShader.StateKey != actual.FragmentShader.StateKey ||
        expected.ResolvedFragmentShaderSource() != actual.ResolvedFragmentShaderSource() ||
        !(expected.FragmentShader.SourceIdentity == actual.FragmentShader.SourceIdentity) ||
        !(expected.FragmentShader.Hooks == actual.FragmentShader.Hooks))
        fail("FragmentShader");
    RequireSameFragmentUniforms(expected.FragmentShader.Uniforms,
                                actual.FragmentShader.Uniforms, ctx);
    const std::string_view expUber = expected.SharedUberFragmentShaderSource
                                         ? std::string_view(*expected.SharedUberFragmentShaderSource)
                                         : std::string_view{};
    const std::string_view actUber = actual.SharedUberFragmentShaderSource
                                         ? std::string_view(*actual.SharedUberFragmentShaderSource)
                                         : std::string_view{};
    if (expUber != actUber ||
        expected.UberFragmentShader.StateKey != actual.UberFragmentShader.StateKey ||
        !(expected.UberFragmentShader.SourceIdentity == actual.UberFragmentShader.SourceIdentity) ||
        !(expected.UberFragmentShader.Hooks == actual.UberFragmentShader.Hooks))
        fail("UberFragmentShader");
    if (!SameDrawState(expected.State, actual.State)) fail("State");
    if (expected.Indexed != actual.Indexed ||
        expected.IndicesAre16Bit != actual.IndicesAre16Bit ||
        expected.BaseVertex != actual.BaseVertex ||
        expected.VertexCount != actual.VertexCount ||
        expected.IndexPhysicalAddress != actual.IndexPhysicalAddress ||
        expected.IndexContentVersion != actual.IndexContentVersion ||
        expected.IndexContentVersionAvailable != actual.IndexContentVersionAvailable)
        fail("IndexMeta");
    if (!std::ranges::equal(expected.ResolvedIndexBytes(), actual.ResolvedIndexBytes()))
        fail("IndexBytes");
    if (expected.VertexBindings.size() != actual.VertexBindings.size()) fail("VertexBindings.size");
    for (size_t i = 0; i < expected.VertexBindings.size(); ++i) {
        const auto& eb = expected.VertexBindings[i];
        const auto& ab = actual.VertexBindings[i];
        if (eb.Binding != ab.Binding || eb.ByteStride != ab.ByteStride ||
            eb.InputRate != ab.InputRate ||
            eb.SourcePhysicalAddress != ab.SourcePhysicalAddress ||
            eb.ContentVersion != ab.ContentVersion ||
            eb.ContentVersionAvailable != ab.ContentVersionAvailable ||
            !std::ranges::equal(eb.ResolvedBytes(), ab.ResolvedBytes()))
            fail("VertexBindings");
    }
    if (expected.VertexAttributes.size() != actual.VertexAttributes.size())
        fail("VertexAttributes.size");
    for (size_t i = 0; i < expected.VertexAttributes.size(); ++i) {
        const auto& ea = expected.VertexAttributes[i];
        const auto& aa = actual.VertexAttributes[i];
        if (ea.Location != aa.Location || ea.Binding != aa.Binding ||
            ea.Format != aa.Format || ea.ComponentCount != aa.ComponentCount ||
            ea.ByteOffset != aa.ByteOffset)
            fail("VertexAttributes");
    }
    if (expected.Textures.size() != actual.Textures.size()) fail("Textures.size");
    for (size_t i = 0; i < expected.Textures.size(); ++i) {
        const auto& et = expected.Textures[i];
        const auto& at = actual.Textures[i];
        if (et.Slot != at.Slot || !SameTextureState(et.State, at.State) ||
            et.NativeContentHash != at.NativeContentHash ||
            et.NativeContentHashAvailable != at.NativeContentHashAvailable ||
            et.NativeBaseLevelContentHash != at.NativeBaseLevelContentHash ||
            et.NativeBaseLevelContentHashAvailable != at.NativeBaseLevelContentHashAvailable ||
            !std::ranges::equal(et.ResolvedNativeBytes(), at.ResolvedNativeBytes()) ||
            et.CopyReferences.size() != at.CopyReferences.size())
            fail("Textures");
    }
    if (expected.GeometryIdentity != actual.GeometryIdentity ||
        expected.GeometryContentVersion != actual.GeometryContentVersion ||
        expected.GeometryIdentityAvailable != actual.GeometryIdentityAvailable)
        fail("GeometryContract");
    if ((expected.LightingLuts == nullptr) != (actual.LightingLuts == nullptr))
        fail("LightingLuts");
}

struct VariantSpec {
    bool Textured = false;
    bool Lit = false;
    int ProcTexMode = 0; // 0 = off, 1 = enabled zero LUTs, 2 = enabled custom LUTs
    bool Indexed = true;
    uint32_t Seed = 1U;
};

Sm3dlPicaDrawSubmission BuildVariantSubmission(
    const VariantSpec& spec,
    const std::shared_ptr<const Sm3dlPicaLightingLutState>& lightingLuts) {
    Sm3dlPicaDrawSubmission sub;
    sub.Id = 100U + spec.Seed;
    sub.MinimumVertexIndex = spec.Indexed ? 1U : 0U;
    sub.MaximumVertexIndex = spec.Indexed ? 4U : 3U;
    auto& pkt = sub.Packet;
    pkt.Indexed = spec.Indexed;
    pkt.CommandListAddress = 0x14004000U + spec.Seed * 0x20U;
    pkt.CommandListOffsetWords = 0x10U + spec.Seed * 2U;
    pkt.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
    pkt.Composition.Layer = Sm3dlPicaCompositionLayer::OpaqueWorld;
    pkt.Composition.Provenance = Sm3dlPicaCompositionProvenance::NativeCmbDrawPass;
    pkt.Composition.TemporalIdentity = {7U, spec.Seed & 3U, 0U, 1U};

    pkt.VertexShader.Program[0] = 0x88000000U;
    pkt.VertexShader.ProgramWordCount = 1U;
    pkt.VertexShader.SwizzleWordCount = 1U;
    pkt.VertexShader.BooleanUniforms[spec.Seed % 16U] = true;
    pkt.VertexShader.IntegerUniforms[0] = {1U, 2U, 3U, static_cast<uint8_t>(spec.Seed)};
    for (size_t r = 0; r < pkt.VertexShader.FloatUniforms.size(); ++r) {
        pkt.VertexShader.FloatUniforms[r] = {
            static_cast<float>(r) * 0.25F + static_cast<float>(spec.Seed) * 0.5F,
            -0.5F, 1.25F, 1.0F};
    }
    pkt.SetGeometryShader(pkt.VertexShader);
    for (size_t i = 0; i < pkt.FogLut.size(); ++i) {
        pkt.FogLut[i] = static_cast<uint32_t>(((i * 7U + spec.Seed) & 0x7FFU) << 13U) |
                        static_cast<uint32_t>((i * 3U) & 0xFFFU);
    }
    for (size_t a = 0; a < pkt.DefaultAttributes.size(); ++a) {
        pkt.DefaultAttributes[a] = {0.1F * static_cast<float>(a), 0.2F, 0.3F, 1.0F};
    }

    pkt.Registers[0x04FU] = 2U;
    pkt.Registers[0x050U] = 0x03020100U;
    pkt.Registers[0x051U] = 0x0D0C0908U;
    pkt.Registers[0x2BDU] = 3U;
    pkt.Registers[0x080U] = (spec.Textured ? 1U : 0U) |
                            (spec.ProcTexMode > 0 ? (1U << 10U) : 0U);
    pkt.Registers[0x083U] = 0x00000012U + spec.Seed;
    pkt.Registers[0x084U] = 0x0120U + spec.Seed;
    pkt.Registers[0x094U] = 0x1FB0U;
    pkt.Registers[0x09CU] = 0x0040U;
    pkt.Registers[0x08BU] = 0x00001235U;
    pkt.Registers[0x130U] = 0x38003C00U;
    pkt.Registers[0x0A8U] = 0x00020203U; // valid proctex config (clamp, RGB, u/v)
    pkt.Registers[0x0A9U] = 0x3C003C00U;
    pkt.Registers[0x0AAU] = 0x00000000U;
    pkt.Registers[0x0ABU] = 0x00000000U;
    pkt.Registers[0x0ACU] = 32U << 11U; // width=32
    pkt.Registers[0x0ADU] = 0x00000000U;

    if (spec.ProcTexMode == 2) {
        for (size_t i = 0; i < 128U; ++i) {
            pkt.ProcTexLuts.Noise[i] = static_cast<uint32_t>(i * 17U + spec.Seed);
            pkt.ProcTexLuts.ColorMap[i] = static_cast<uint32_t>((i * 32U) & 0xFFFU);
            pkt.ProcTexLuts.AlphaMap[i] = static_cast<uint32_t>((i * 16U) & 0xFFFU);
        }
        for (size_t i = 0; i < 256U; ++i) {
            pkt.ProcTexLuts.Color[i] = 0xFF000000U | static_cast<uint32_t>(i * 0x010101U);
            pkt.ProcTexLuts.ColorDifference[i] = 0x01020304U * static_cast<uint32_t>((i & 7U) + 1U);
        }
    }

    // Stage 0 uses texture0 if textured, proctex (source 6) if ProcTexMode > 0, else constant (0xE).
    const uint32_t stage0Src = spec.ProcTexMode > 0 ? 0x00060006U
                               : (spec.Textured ? 0x00030003U : 0x000E000EU);
    pkt.Registers[0x0C0U] = stage0Src;
    pkt.Registers[0x0C3U] = 0xFF204080U + spec.Seed * 0x010203U;
    pkt.Registers[0x0FDU] = 0x80102030U;
    pkt.Registers[0x0E0U] = 0x00000005U;
    pkt.Registers[0x0E1U] = 0x00336699U;
    pkt.Registers[0x104U] = 0x00002061U;
    pkt.LightingLuts = lightingLuts;

    // Populate non-zero light registers even when unlit so we verify disabled
    // lighting still populates uniform light vectors identically to before!
    pkt.Registers[0x1C0U] = (0x30U << 20U) | (0x20U << 10U) | 0x10U;
    pkt.Registers[0x1C2U] = 1U;
    pkt.Registers[0x1C3U] = 0x00000020U;
    pkt.Registers[0x1C4U] = 0U;
    pkt.Registers[0x1C6U] = spec.Lit ? 0U : 1U;
    pkt.Registers[0x08FU] = spec.Lit ? 1U : 0U;
    pkt.Registers[0x1D1U] = 0x00210410U;
    pkt.Registers[0x1D9U] = 0x76543210U;
    for (size_t l = 0; l < 3U; ++l) {
        const size_t base = 0x140U + l * 0x10U;
        pkt.Registers[base + 0U] = (0xF0U << 20U) | (0x80U << 10U) | (0x40U + static_cast<uint32_t>(l));
        pkt.Registers[base + 2U] = (0xD0U << 20U) | (0xC0U << 10U) | (0xB0U + spec.Seed);
        pkt.Registers[base + 4U] = 0x3C003800U;
        pkt.Registers[base + 5U] = 0x3400U;
        pkt.Registers[base + 9U] = 1U;
        pkt.Registers[base + 10U] = 0x3F000U;
        pkt.Registers[base + 11U] = 0x3F000U;
    }

    auto& state = sub.State;
    state.Framebuffer.ColorPhysicalAddress = 0x1F000000U;
    state.Framebuffer.DepthPhysicalAddress = 0x1F100000U;
    state.Framebuffer.Width = 400U;
    state.Framebuffer.Height = 240U;
    state.Framebuffer.Flipped = (spec.Seed & 1U) != 0U;
    state.Framebuffer.ColorWriteEnabled = true;
    state.Framebuffer.DepthStencilWriteEnabled = true;
    state.Viewport.HalfWidth = 200.0F;
    state.Viewport.HalfHeight = 120.0F;
    state.Viewport.DepthRange = -1.0F;
    state.Viewport.NearPlane = -0.25F;
    state.Viewport.ZBuffering = (spec.Seed & 2U) == 0U;
    state.VertexInput.Indexed = spec.Indexed;
    state.VertexInput.IndicesAre16Bit = false;
    state.VertexInput.VertexCount = 3U;
    state.VertexInput.AttributeCount = 2U;
    state.VertexInput.Attributes[0] = {Sm3dlPicaVertexFormat::Float, 3U, false};
    state.VertexInput.Attributes[1] = {Sm3dlPicaVertexFormat::Float, 4U, true};
    state.VertexInput.Loaders[0].ByteStride = 12U;
    state.VertexInput.Loaders[0].ComponentCount = 1U;
    state.VertexInput.Loaders[0].Components[0] = 0U;
    state.ShaderInterface.OutputMask = 3U;
    state.ShaderInterface.InputRegisterByAttribute[0] = 0U;
    state.ShaderInterface.InputRegisterByAttribute[1] = 1U;
    state.OutputMerger.ColorWriteMask = 0xFU;
    state.OutputMerger.Blend.ConstantColor = {0.2F, 0.4F, 0.6F, 0.8F};

    if (spec.Indexed) {
        Sm3dlPicaResourceSnapshot indices;
        indices.Kind = Sm3dlPicaResourceKind::IndexBuffer;
        indices.PhysicalAddress = 0x14100000U + spec.Seed * 16U;
        indices.Bytes = {1U, 2U, 4U};
        indices.ContentVersion = 10U + spec.Seed;
        indices.ContentVersionAvailable = true;
        sub.Resources.push_back(std::move(indices));
    }
    Sm3dlPicaResourceSnapshot vertices;
    vertices.Kind = Sm3dlPicaResourceKind::VertexLoader;
    vertices.Slot = 0U;
    vertices.PhysicalAddress = 0x14200000U + spec.Seed * 64U;
    vertices.Bytes.assign(48U, static_cast<uint8_t>(0x30U + spec.Seed));
    vertices.ContentVersion = 20U + spec.Seed;
    vertices.ContentVersionAvailable = true;
    sub.Resources.push_back(std::move(vertices));

    if (spec.Textured) {
        state.Textures[0].Enabled = true;
        state.Textures[0].Width = 8U;
        state.Textures[0].Height = 8U;
        state.Textures[0].Format = 0U;
        state.Textures[0].PhysicalAddress = 0x18000000U + spec.Seed * 0x200U;
        Sm3dlPicaResourceSnapshot tex;
        tex.Kind = Sm3dlPicaResourceKind::Texture;
        tex.Slot = 0U;
        tex.PhysicalAddress = state.Textures[0].PhysicalAddress;
        tex.Bytes.assign(256U, static_cast<uint8_t>(0x50U + spec.Seed));
        sub.Resources.push_back(std::move(tex));
    }
    return sub;
}

void PoisonPlan(Sm3dlPicaVulkanDrawPlan& plan) {
    plan.SubmissionId = 0xDEADBEEFULL;
    plan.CommandListAddress = 0xBAD00000U;
    plan.CommandListOffsetWords = 999U;
    plan.FragmentShader.Uniforms.TextureLodBias = {9.0F, 9.0F, 9.0F, 99.0F};
    plan.FragmentShader.Uniforms.AlphaReference = 777;
    plan.FragmentShader.Uniforms.ProcTexProgram.Registers[1] = {9U, 9U, 9U, 9U};
    plan.FragmentShader.Uniforms.ProcTexProgram.Lut[0] = {0xAAAAAAAAU, 1U, 2U, 3U};
    plan.FragmentShader.Uniforms.ProcTexProgram.Lut[223] = {4U, 5U, 6U, 0xBBBBBBBBU};
    plan.VertexShader.Uniforms.BooleanMask = 0xFFFFU;
    plan.VertexShader.Uniforms.Floats[0] = {999.0F, -999.0F, 42.0F, 0.0F};
    plan.UberFragmentShader.StateKey = 0xCAFEBABEULL;
    plan.SharedUberFragmentShaderSource = std::make_shared<const std::string>("stale");
    plan.Indexed = true;
    plan.IndicesAre16Bit = true;
    plan.IndexBytes = {9U, 8U, 7U, 6U};
    plan.SharedIndexBytes = std::make_shared<const std::vector<uint8_t>>(std::vector<uint8_t>{1U, 2U});
}

void TestLightingDecoderEquivalence() {
    std::array<uint32_t, 0x300> regs{};
    uint32_t rng = 0x9E3779B9U;
    auto next = [&] {
        rng ^= rng << 13U;
        rng ^= rng >> 17U;
        rng ^= rng << 5U;
        return rng;
    };
    for (int step = 0; step < 500; ++step) {
        switch (step % 4) {
        case 0: regs[0x08FU] = next() & 3U; break;
        case 1: regs[0x1C6U] = next() & 3U; break;
        case 2: regs[0x140U + (next() % (0x1DAU - 0x140U))] = next(); break;
        default: regs[next() % 0x140U] = next(); break;
        }
        const auto expected = RefDecodeFragmentLighting(regs);
        const auto& actual = Fast::Sm3dl::DecodePicaFragmentLighting(regs);
        bool lightsMatch = true;
        for (size_t i = 0; i < expected.Lights.size(); ++i) {
            const auto& el = expected.Lights[i];
            const auto& al = actual.Lights[i];
            lightsMatch &= SameBits(el.Specular0, al.Specular0) &&
                           SameBits(el.Specular1, al.Specular1) &&
                           SameBits(el.Diffuse, al.Diffuse) &&
                           SameBits(el.Ambient, al.Ambient) &&
                           SameBits(el.Position, al.Position) &&
                           SameBits(el.SpotDirection, al.SpotDirection) &&
                           SameFloatBits(el.DistanceAttenuationBias, al.DistanceAttenuationBias) &&
                           SameFloatBits(el.DistanceAttenuationScale, al.DistanceAttenuationScale) &&
                           el.Directional == al.Directional &&
                           el.TwoSidedDiffuse == al.TwoSidedDiffuse &&
                           el.GeometricFactor0 == al.GeometricFactor0 &&
                           el.GeometricFactor1 == al.GeometricFactor1 &&
                           el.ShadowEnabled == al.ShadowEnabled &&
                           el.SpotAttenuationEnabled == al.SpotAttenuationEnabled &&
                           el.DistanceAttenuationEnabled == al.DistanceAttenuationEnabled;
        }
        for (size_t i = 0; i < expected.LutSamplers.size(); ++i) {
            lightsMatch &= expected.LutSamplers[i].AbsoluteInput == actual.LutSamplers[i].AbsoluteInput &&
                           expected.LutSamplers[i].Input == actual.LutSamplers[i].Input &&
                           SameFloatBits(expected.LutSamplers[i].Scale, actual.LutSamplers[i].Scale);
        }
        Require(expected.Enabled == actual.Enabled &&
                    expected.ActiveLightCount == actual.ActiveLightCount &&
                    expected.Config0 == actual.Config0 &&
                    expected.Config1 == actual.Config1 &&
                    expected.LightPermutation == actual.LightPermutation &&
                    SameBits(expected.GlobalAmbient, actual.GlobalAmbient) &&
                    lightsMatch,
                "DecodePicaFragmentLighting differed from frozen reference");
        Sm3dlPicaDrawPacket pkt;
        pkt.Registers = regs;
        Require(Sm3dlPicaFragmentLightingEnabled(pkt) == expected.Enabled,
                "Sm3dlPicaFragmentLightingEnabled differed from frozen reference");
    }
}

void TestPlansUniformsDeferredAndInterpolation() {
    auto luts = std::make_shared<Sm3dlPicaLightingLutState>();
    for (size_t t = 0; t < Sm3dlPicaLightingLutState::TableCount; ++t) {
        for (size_t i = 0; i < Sm3dlPicaLightingLutState::EntryCount; ++i) {
            luts->Entry(t, i) = static_cast<uint32_t>((i * 12U + t) & 0xFFFU);
        }
    }
    luts->ContentHash = ComputeSm3dlPicaLightingLutContentHash(*luts);
    luts->ContentHashAvailable = true;

    std::vector<VariantSpec> specs;
    uint32_t seed = 1U;
    for (bool textured : {false, true}) {
        for (bool lit : {false, true}) {
            for (int procTex : {0, 1, 2}) {
                for (bool indexed : {false, true}) {
                    specs.push_back({textured, lit, procTex, indexed, seed++});
                }
            }
        }
    }

    for (bool uber : {false, true}) {
        {
            const auto tevMode = Sm3dlPicaTevMode::Specialized;
            Sm3dlPicaVulkanShaderSourceCache coldCache;
            coldCache.TevMode = tevMode;
            coldCache.UberFragments = uber;
            Sm3dlPicaVulkanShaderSourceCache warmCache;
            warmCache.TevMode = tevMode;
            warmCache.UberFragments = uber;

            Sm3dlPicaVulkanDrawPlan reusedPlan;
            CapturingBackend backend;

            for (size_t round = 0; round < 2U; ++round) {
                for (const auto& spec : specs) {
                    const auto baseSub = BuildVariantSubmission(spec, luts);

                    // Reference plan: built into a brand-new default-constructed plan.
                    Sm3dlPicaVulkanDrawPlan refPlan;
                    std::string error;
                    Sm3dlPicaVulkanShaderSourceCache singleCache;
                    singleCache.TevMode = tevMode;
                    singleCache.UberFragments = uber;
                    Require(BuildSm3dlPicaVulkanDrawPlan(baseSub, refPlan, &error, &singleCache),
                            "BuildSm3dlPicaVulkanDrawPlan: " + error);

                    // Also check direct Parametric fragment shader generation.
                    Sm3dlPicaGeneratedFragmentShader paramFrag;
                    Require(GenerateSm3dlPicaFragmentShader(
                                baseSub.Packet, baseSub.State, paramFrag, &error,
                                Sm3dlPicaShaderBuildPurpose::RuntimeDraw,
                                Sm3dlPicaTevMode::Parametric),
                            "GenerateSm3dlPicaFragmentShader(Parametric): " + error);
                    RequireSameFragmentUniforms(refPlan.FragmentShader.Uniforms,
                                                paramFrag.Uniforms,
                                                "parametric fragment shader uniforms");

                    // Check reference uniform states directly against frozen formulas.
                    const auto refVertUni = RefBuildVertexUniforms(baseSub.Packet);
                    Require(SameVertexUniforms(refVertUni, refPlan.VertexShader.Uniforms),
                            "vertex uniform state differed from frozen reference");

                    // Poison `reusedPlan` before building into it with consume-resources.
                    PoisonPlan(reusedPlan);
                    auto consumeSub = baseSub;
                    Require(BuildSm3dlPicaVulkanDrawPlanAndConsumeResources(
                                consumeSub, reusedPlan, &error, &warmCache),
                            error);
                    RequireSamePlanComplete(refPlan, reusedPlan,
                                            round == 0 ? "cold reused plan" : "warm reused plan");

                    // Verify packed uniform bytes via SubmitSm3dlPicaVulkanDrawPlan,
                    // including nested re-entrant submission with opposite ProcTex mode!
                    Sm3dlPicaVulkanDrawPlan nestedRef;
                    const VariantSpec oppositeSpec{!spec.Textured, !spec.Lit,
                                                   spec.ProcTexMode == 2 ? 0 : 2,
                                                   true, spec.Seed + 50U};
                    const auto oppositeSub = BuildVariantSubmission(oppositeSpec, luts);
                    Require(BuildSm3dlPicaVulkanDrawPlan(oppositeSub, nestedRef, &error, &coldCache),
                            error);
                    backend.NestedPlan = &nestedRef;
                    Require(SubmitSm3dlPicaVulkanDrawPlan(backend, reusedPlan, &error), error);

                    const auto expectedVertBytes = RefPackVertexUniforms(
                        refVertUni, baseSub.State.Framebuffer.Flipped);
                    const auto expectedFragBytes = RefPackFragmentUniformsFromPacket(
                        baseSub.Packet, baseSub.State.Viewport);
                    const auto expectedNestedFragBytes = RefPackFragmentUniformsFromPacket(
                        oppositeSub.Packet, oppositeSub.State.Viewport);

                    Require(backend.VertexUniforms.size() == expectedVertBytes.size() &&
                                std::memcmp(backend.VertexUniforms.data(),
                                            expectedVertBytes.data(),
                                            expectedVertBytes.size()) == 0,
                            "packed vertex uniform bytes differed from frozen reference");
                    Require(backend.FragmentUniforms.size() == expectedFragBytes.size() &&
                                std::memcmp(backend.FragmentUniforms.data(),
                                            expectedFragBytes.data(),
                                            expectedFragBytes.size()) == 0,
                            "packed fragment uniform bytes differed from frozen reference");
                    Require(backend.NestedFragmentUniforms.size() == expectedNestedFragBytes.size() &&
                                std::memcmp(backend.NestedFragmentUniforms.data(),
                                            expectedNestedFragBytes.data(),
                                            expectedNestedFragBytes.size()) == 0,
                            "nested packed fragment uniform bytes differed from frozen reference");

                    // Plain depth-only draws omit fragment uniforms (empty span) while keeping
                    // exact vertex uniforms; sequence preparation carries exact packed uniforms.
                    Sm3dlPicaVulkanDrawOverrides depthOnlyOverrides;
                    depthOnlyOverrides.DepthOnly = true;
                    Require(SubmitSm3dlPicaVulkanDrawPlan(
                                backend, reusedPlan, &error, 0U, &depthOnlyOverrides),
                            error);
                    Require(backend.VertexUniforms.size() == expectedVertBytes.size() &&
                                std::memcmp(backend.VertexUniforms.data(),
                                            expectedVertBytes.data(),
                                            expectedVertBytes.size()) == 0,
                            "depth-only draw packed vertex uniforms differed");
                    Require(backend.FragmentUniforms.empty(),
                            "plain depth-only draw should omit packed fragment uniforms");
                    backend.PrepNeedsFragment = false;
                    Require(PrepareSm3dlPicaVulkanSequenceDraw(backend, reusedPlan, &error),
                            error);
                    Require(backend.PreparedFragmentUniforms.size() == expectedFragBytes.size() &&
                                std::memcmp(backend.PreparedFragmentUniforms.data(),
                                            expectedFragBytes.data(),
                                            expectedFragBytes.size()) == 0,
                            "sequence preparation packed fragment uniforms differed");
                }
            }
        }
    }

    // Deferred placeholder + FinishFrames move + Resolve equivalence (worker off and on).
    for (bool worker : {false, true}) {
        Sm3dlPicaVulkanShaderSourceCache refCache;
        refCache.UberFragments = true;
        Sm3dlPicaVulkanShaderSourceCache defCache;
        defCache.UberFragments = true;
        Sm3dlPicaDeferredPlanBuilder builder(defCache);
        builder.Configure(true, worker);

        std::vector<Sm3dlPicaVulkanDrawPlan> expectedPlans;
        std::vector<Sm3dlPicaDrawSubmission> drained;
        for (size_t i = 0; i < specs.size(); ++i) {
            auto s = specs[i];
            s.Seed = static_cast<uint32_t>(i + 1U);
            auto subA = BuildVariantSubmission(s, luts);
            auto subB = subA;
            Sm3dlPicaVulkanDrawPlan exp;
            std::string error;
            Require(BuildSm3dlPicaVulkanDrawPlanAndConsumeResources(
                        subA, exp, &error, &refCache),
                    error);
            expectedPlans.push_back(std::move(exp));
            drained.push_back(std::move(subB));
        }

        Sm3dlPicaVisualFrameAccumulator accumulator;
        auto batch = builder.BeginBatch(drained);
        for (size_t i = 0; i < batch->Submissions.size(); ++i) {
            if ((i & 1U) == 0U) {
                builder.FillDeferredPlan(batch, i, accumulator.EmplaceDraw());
            } else {
                accumulator.Append(builder.MakeDeferredPlan(batch, i));
            }
        }
        builder.Publish(std::move(batch));

        Sm3dlPicaDisplayTransferSubmission top{};
        top.CompletionId = 1U;
        top.AfterDrawSubmissionId = 10000U;
        top.InputPhysicalAddress = 0x1F000000U;
        top.OutputPhysicalAddress = 0x1E000000U;
        auto frames = accumulator.FinishFrames(top, {});
        Require(frames.size() == 1U && frames[0].Draws.size() == expectedPlans.size(),
                "deferred frame close count mismatch");
        std::string error;
        Require(ResolveSm3dlPicaDeferredVisualFrame(frames[0], &error), error);
        for (size_t i = 0; i < expectedPlans.size(); ++i) {
            RequireSamePlanComplete(expectedPlans[i], frames[0].Draws[i],
                                    worker ? "deferred worker plan" : "deferred consumer plan");
        }
    }

    // Visual frame & single-draw interpolation equivalence across alphas,
    // including draws with custom ProcTex LUTs!
    {
        Sm3dlPicaVulkanShaderSourceCache cache;
        std::string error;
        Sm3dlPicaVisualFrame frameA;
        Sm3dlPicaVisualFrame frameB;
        for (int procTexMode : {0, 2}) {
            VariantSpec sA{true, true, procTexMode, true, static_cast<uint32_t>(10 + procTexMode)};
            VariantSpec sB = sA;
            auto subA = BuildVariantSubmission(sA, luts);
            auto subB = BuildVariantSubmission(sB, luts);
            subB.Id = subA.Id + 50U;
            // Change interpolated float uniforms, TEV constant, fog color and viewport smoothly.
            subB.Packet.VertexShader.FloatUniforms[0][3] += 4.0F;
            subB.Packet.Registers[0x0C3U] = 0xFF80A0C0U;
            subB.Packet.Registers[0x0E1U] = 0x008090A0U;

            Sm3dlPicaVulkanDrawPlan planA;
            Sm3dlPicaVulkanDrawPlan planB;
            Require(BuildSm3dlPicaVulkanDrawPlan(subA, planA, &error, &cache), error);
            Require(BuildSm3dlPicaVulkanDrawPlan(subB, planB, &error, &cache), error);
            frameA.Draws.push_back(planA);
            frameB.Draws.push_back(planB);
            frameA.StrictDrawIdentities.push_back(ComputeSm3dlPicaVisualDrawIdentity(planA));
            frameB.StrictDrawIdentities.push_back(ComputeSm3dlPicaVisualDrawIdentity(planB));
        }

        for (float alpha : {0.0F, 0.25F, 0.5F, 0.75F, 1.0F}) {
            Sm3dlPicaVisualFrameSample fullSample;
            Sm3dlPicaVisualTransitionStats stats;
            Sm3dlPicaVisualFrameViewSample viewSample;
            Require(SampleSm3dlPicaVisualFrame(frameA, frameB, alpha, fullSample),
                    "SampleSm3dlPicaVisualFrame failed");
            Require(AnalyzeAndSampleSm3dlPicaVisualFrameView(
                        frameA, frameB, alpha, stats, viewSample),
                    "AnalyzeAndSampleSm3dlPicaVisualFrameView failed");
            Require(fullSample.Draws.size() == 2U && viewSample.Draws.size() == 2U,
                    "interpolated draw count mismatch");

            for (size_t d = 0; d < 2U; ++d) {
                Sm3dlPicaVulkanDrawPlan singleSample;
                Require(InterpolateSm3dlPicaVisualDraw(
                            frameA.Draws[d], frameB.Draws[d], alpha, singleSample),
                        "InterpolateSm3dlPicaVisualDraw failed");

                CapturingBackend fullOut;
                CapturingBackend viewOut;
                CapturingBackend singleOut;
                Require(SubmitSm3dlPicaVulkanDrawPlan(fullOut, fullSample.Draws[d], &error), error);
                Require(SubmitSm3dlPicaVulkanDrawPlan(singleOut, singleSample, &error), error);

                const auto& vd = viewSample.Draws[d];
                Sm3dlPicaVulkanDrawOverrides ov;
                if (vd.VertexUniforms) ov.VertexUniforms = &*vd.VertexUniforms;
                if (vd.FragmentUniforms) ov.FragmentUniforms = &*vd.FragmentUniforms;
                if (vd.LightBinding) ov.LightBinding = &*vd.LightBinding;
                if (vd.Viewport) ov.Viewport = &*vd.Viewport;
                if (vd.BlendConstantColor) ov.BlendConstantColor = &*vd.BlendConstantColor;
                if (!vd.VertexBindings.empty()) ov.VertexBindings = &vd.VertexBindings;
                Require(SubmitSm3dlPicaVulkanDrawPlan(viewOut, *vd.BasePlan, &error, 0U, &ov),
                        error);

                Require(fullOut.FragmentUniforms == viewOut.FragmentUniforms &&
                            fullOut.FragmentUniforms == singleOut.FragmentUniforms,
                        "interpolated packed fragment uniform bytes differed");
                Require(fullOut.VertexUniforms == viewOut.VertexUniforms &&
                            fullOut.VertexUniforms == singleOut.VertexUniforms,
                        "interpolated packed vertex uniform bytes differed");
            }
        }
    }
}

void TestFrontendJumpLutProcTexAndDrawState() {
    // 1. DecodeSm3dlPicaDrawState on pre-dirtied state and on invalid registers (must preserve old state on error).
    {
        std::array<uint32_t, 0x300> regs{};
        regs[0x11EU] = (240U << 12U) | 399U;
        regs[0x041U] = 0x3F6400U;
        regs[0x043U] = 0x3F3C00U;
        regs[0x200U] = 0x10000000U;
        regs[0x228U] = 3U;

        Sm3dlPicaDecodedDrawState clean{};
        Sm3dlPicaDecodedDrawState dirty{};
        std::memset(&dirty, 0x5A, sizeof(dirty));
        std::string error;
        Require(DecodeSm3dlPicaDrawState(regs, true, clean, &error), error);
        Require(DecodeSm3dlPicaDrawState(regs, true, dirty, &error), error);
        Require(SameDrawState(clean, dirty),
                "DecodeSm3dlPicaDrawState left stale bytes in reused Sm3dlPicaDecodedDrawState");

        // Trigger error (invalid blend equation = 7) and verify `clean` stays untouched.
        const Sm3dlPicaDecodedDrawState snapshot = clean;
        regs[0x100U] = 1U << 8U;
        regs[0x101U] = 7U;
        Require(!DecodeSm3dlPicaDrawState(regs, true, clean, &error),
                "expected invalid blend state error");
        Require(SameDrawState(clean, snapshot),
                "DecodeSm3dlPicaDrawState mutated output on error");
    }

    // 2. MakeSm3dlPicaCommandBufferReader across growing/shrinking jump buffers,
    //    ProcTex LUT copy-on-write isolation between packets, and lighting LUT transitions.
    {
        constexpr uint32_t kGuestBase = 0x14000000U;
        constexpr uint32_t kPhysBase = 0x20000000U;
        std::vector<uint8_t> ram(128U * 1024U, 0xCC);
        Sm3dlPicaPhysicalMemoryView memView(
            {Sm3dlPicaPhysicalMemoryRegion{kPhysBase, kGuestBase, ram.size()}},
            [&](uint32_t addr, size_t size) -> std::span<const uint8_t> {
                if (addr < kGuestBase || addr - kGuestBase + size > ram.size()) return {};
                return {ram.data() + (addr - kGuestBase), size};
            });
        auto reader = MakeSm3dlPicaCommandBufferReader(memView);
        std::vector<uint32_t> words;
        uint32_t guestAddr = 0;
        for (size_t byteLen : {64U, 4096U, 128U, 8192U, 32U}) {
            for (size_t i = 0; i < byteLen / 4U; ++i) {
                const uint32_t expectedWord = static_cast<uint32_t>(0xA5000000U + byteLen * 17U + i);
                std::memcpy(ram.data() + 0x1000U + i * 4U, &expectedWord, 4U);
            }
            Require(reader(kPhysBase + 0x1000U, static_cast<uint32_t>(byteLen), words, guestAddr),
                    "command buffer reader failed");
            Require(guestAddr == kGuestBase + 0x1000U && words.size() == byteLen / 4U,
                    "command buffer reader size/address mismatch");
            for (size_t i = 0; i < words.size(); ++i) {
                const uint32_t expectedWord = static_cast<uint32_t>(0xA5000000U + byteLen * 17U + i);
                Require(words[i] == expectedWord, "command buffer reader word mismatch");
            }
            std::span<const uint32_t> unstableSpan;
            Require(!MakeSm3dlPicaCommandBufferViewReader(memView)(
                        kPhysBase + 0x1000U, static_cast<uint32_t>(byteLen), unstableSpan, guestAddr),
                    "unstable view reader must decline zero-copy");
        }
        Sm3dlPicaPhysicalMemoryView stableView(
            {Sm3dlPicaPhysicalMemoryRegion{kPhysBase, kGuestBase, ram.size()}},
            [&](uint32_t addr, size_t size) -> std::span<const uint8_t> {
                if (addr < kGuestBase || addr - kGuestBase + size > ram.size()) return {};
                return {ram.data() + (addr - kGuestBase), size};
            },
            {}, {}, true);
        auto viewReader = MakeSm3dlPicaCommandBufferViewReader(stableView);
        std::span<const uint32_t> viewWords;
        Require(viewReader(kPhysBase + 0x1000U, 32U, viewWords, guestAddr) &&
                    guestAddr == kGuestBase + 0x1000U && viewWords.size() == 8U &&
                    reinterpret_cast<const uint8_t*>(viewWords.data()) == ram.data() + 0x1000U,
                "stable view reader did not return direct guest span");
        for (size_t i = 0; i < 8U; ++i) {
            Require(viewWords[i] == words[i], "stable view reader word mismatch");
        }

        // ProcTex LUT CoW isolation: packet 1 captured before a LUT mutation must keep its LUT values!
        struct PacketCollector final : Sm3dlPicaPacketSink {
            std::vector<Sm3dlPicaDrawPacket> Packets;
            bool SubmitHardwareRegisterWrite(const Sm3dlPicaHardwareRegisterWrite&, std::string*) override { return true; }
            bool SubmitDrawPacket(const Sm3dlPicaDrawPacket& p, std::string*) override {
                Packets.push_back(p);
                return true;
            }
        } collector;

        Sm3dlNativePicaFrontend fe(&collector);
        fe.SetInPlaceDrawPackets(true);
        std::string error;
        auto submitWords = [&](std::span<const uint32_t> w) {
            Sm3dlGspCommandPacket cmd{};
            cmd.Control = static_cast<uint32_t>(Sm3dlGspCommandId::SubmitCommandList);
            cmd.Parameters[0] = kGuestBase;
            cmd.Parameters[1] = static_cast<uint32_t>(w.size() * 4U);
            Require(fe.SubmitGspCommand(cmd, w, &error), error);
        };

        // Packet 0: default zero ProcTex LUTs + lighting LUT run A
        const std::array<uint32_t, 8> cmd0{
            0U, 0x000F01C5U,
            0x111U, 0x000F01C8U,
            0x222U, 0x000F01C8U,
            1U, 0x000F022EU,
        };
        submitWords(cmd0);

        // Packet 1: write ProcTex ColorMap[0] = 0x123456 and Color[3] = 0xAABBCCDD + lighting LUT run B
        const std::array<uint32_t, 12> cmd1{
            (2U << 8U) | 0U, 0x000F00AFU,
            0x00123456U, 0x000F00B0U,
            (4U << 8U) | 3U, 0x000F00AFU,
            0xAABBCCDDU, 0x000F00B0U,
            0x333U, 0x000F01C8U,
            1U, 0x000F022EU,
        };
        submitWords(cmd1);

        // Packet 2: mutate ProcTex ColorMap[0] = 0x654321 and repeat lighting LUT run A
        const std::array<uint32_t, 10> cmd2{
            (2U << 8U) | 0U, 0x000F00AFU,
            0x00654321U, 0x000F00B0U,
            0U, 0x000F01C5U,
            0x111U, 0x000F01C8U,
            1U, 0x000F022EU,
        };
        submitWords(cmd2);

        Require(collector.Packets.size() == 3U, "expected 3 captured packets");
        Require(collector.Packets[0].ProcTexLuts.ColorMap[0] == 0U &&
                    collector.Packets[0].ProcTexLuts.Color[3] == 0U,
                "packet 0 ProcTex LUT was mutated retroactively");
        Require(collector.Packets[1].ProcTexLuts.ColorMap[0] == 0x00123456U &&
                    collector.Packets[1].ProcTexLuts.Color[3] == 0xAABBCCDDU,
                "packet 1 ProcTex LUT was mutated retroactively by packet 2");
        Require(collector.Packets[2].ProcTexLuts.ColorMap[0] == 0x00654321U &&
                    collector.Packets[2].ProcTexLuts.Color[3] == 0xAABBCCDDU,
                "packet 2 ProcTex LUT did not retain earlier Color[3]");
        Require(collector.Packets[0].LightingLuts != nullptr &&
                    collector.Packets[1].LightingLuts != nullptr &&
                    collector.Packets[2].LightingLuts != nullptr &&
                    collector.Packets[0].LightingLuts->Entry(0, 0) == 0x111U &&
                    collector.Packets[0].LightingLuts->Entry(0, 1) == 0x222U &&
                    collector.Packets[1].LightingLuts->Entry(0, 2) == 0x333U &&
                    collector.Packets[2].LightingLuts->Entry(0, 0) == 0x111U &&
                    collector.Packets[2].LightingLuts->Entry(0, 2) == 0x333U,
                "lighting LUT snapshot mutation leaked across packets");
    }
    // Fog LUT CoW zero-default storage, decode memoization, -0.0f bit
    // preservation, and bridge scratch LastFogLutIdentity transitions.
    {
        Sm3dlPicaFragmentUniformState::FogLutType negZeroLut;
        Sm3dlPicaFragmentUniformState::FogLutArray negZeroArr{};
        negZeroArr[5][1] = -0.0F;
        negZeroLut = negZeroArr;
        Require(!negZeroLut.IsZero(),
                "-0.0f FogLut entry must not collapse to zero-default storage");
        Require(SameBits(negZeroLut.Values(), negZeroArr),
                "-0.0f FogLut entry lost sign bit on assignment");

        Sm3dlPicaVulkanShaderSourceCache cache;
        cache.UberFragments = true;
        auto luts = std::make_shared<Sm3dlPicaLightingLutState>();
        auto sub0 = BuildVariantSubmission({false, false, 0, false, 1U}, luts);
        sub0.Packet.FogLut.ResetToZero();
        Require(sub0.Packet.FogLut.IsZero() &&
                    sub0.Packet.FogLut.MutationIdentity() == 0U,
                "untouched FogLut should have zero identity");

        std::string error;
        Sm3dlPicaVulkanDrawPlan planZero;
        Require(BuildSm3dlPicaVulkanDrawPlan(sub0, planZero, &error, &cache),
                error);
        Require(planZero.FragmentShader.Uniforms.FogLut.IsZero(),
                "zero FogLut packet should produce zero-default decoded FogLut");

        auto subA1 = sub0;
        subA1.Packet.FogLut[3] = (1024U << 13U) | 0x010U;
        auto subA2 = subA1;
        Require(subA1.Packet.FogLut.SameStorage(subA2.Packet.FogLut),
                "copied FogLut packets should share CoW storage");

        Sm3dlPicaVulkanDrawPlan planA1;
        Sm3dlPicaVulkanDrawPlan planA2;
        Require(BuildSm3dlPicaVulkanDrawPlan(subA1, planA1, &error, &cache),
                error);
        Require(BuildSm3dlPicaVulkanDrawPlan(subA2, planA2, &error, &cache),
                error);
        Require(!planA1.FragmentShader.Uniforms.FogLut.IsZero() &&
                    planA1.FragmentShader.Uniforms.FogLut.SameStorage(
                        planA2.FragmentShader.Uniforms.FogLut),
                "unchanged FogLut packets should share memoized decoded FogLut");

        auto subB = subA2;
        subB.Packet.FogLut[3] = (512U << 13U) | 0x1FF0U;
        Require(!subB.Packet.FogLut.SameStorage(subA2.Packet.FogLut) &&
                    subB.Packet.FogLut.MutationIdentity() >
                        subA2.Packet.FogLut.MutationIdentity(),
                "mutating FogLut should detach CoW storage with new identity");
        Sm3dlPicaVulkanDrawPlan planB;
        Require(BuildSm3dlPicaVulkanDrawPlan(subB, planB, &error, &cache),
                error);

        // Submit zero -> A1 -> A2 -> B -> zero on the same thread to exercise
        // tlsScratch.LastFogLutIdentity across hits, misses, and zero resets.
        CapturingBackend backend;
        const std::array<std::pair<const Sm3dlPicaDrawSubmission*,
                                   const Sm3dlPicaVulkanDrawPlan*>,
                         5>
            sequence{{{&sub0, &planZero},
                      {&subA1, &planA1},
                      {&subA2, &planA2},
                      {&subB, &planB},
                      {&sub0, &planZero}}};
        for (const auto& [sub, plan] : sequence) {
            Require(SubmitSm3dlPicaVulkanDrawPlan(backend, *plan, &error),
                    error);
            const auto expected =
                RefPackFragmentUniformsFromPacket(sub->Packet, sub->State.Viewport);
            Require(backend.FragmentUniforms.size() == expected.size() &&
                        std::memcmp(backend.FragmentUniforms.data(),
                                    expected.data(), expected.size()) == 0,
                    "bridge packed FogLut bytes differed across scratch transitions");
        }
    }
}

void TestPagedStateAndSubmissionEquivalence() {
    // 1. Paged registers, paged float uniforms, lazy GS mirroring, slab
    //    rollover (> 1024 pages), slab pool recycling, and CaptureState /
    //    RestoreState round-trips against a flat reference model.
    struct RefPacket {
        std::array<uint32_t, 0x300> Regs{};
        std::array<std::array<float, 4>, 96> VtxFloats{};
        std::array<std::array<float, 4>, 96> GeomFloats{};
    };
    struct Collector final : Sm3dlPicaPacketSink {
        std::vector<Sm3dlPicaDrawPacket> Packets;
        bool SubmitHardwareRegisterWrite(const Sm3dlPicaHardwareRegisterWrite&,
                                         std::string*) override { return true; }
        bool SubmitDrawPacket(const Sm3dlPicaDrawPacket& p,
                              std::string*) override {
            Packets.push_back(p);
            return true;
        }
        bool SubmitDrawPacketSource(const Sm3dlPicaDrawPacketSource& source,
                                    std::string*) override {
            Packets.emplace_back(source);
            return true;
        }
    } collector;

    Sm3dlNativePicaFrontend fe(&collector);
    fe.SetDiagnosticHistoryEnabled(false);
    fe.SetInPlaceDrawPackets(true);
    std::string error;

    std::array<uint32_t, 0x300> refRegs{};
    for (uint16_t r = 0; r < 0x300U; ++r) {
        refRegs[r] = fe.ReadPicaRegister(r).value_or(0U);
    }
    std::array<std::array<float, 4>, 96> refVtx{};
    std::array<std::array<float, 4>, 96> refGeom{};
    bool refMirrored = true;
    std::vector<RefPacket> expected;

    auto submitCmd = [&](const std::vector<uint32_t>& words) {
        Sm3dlGspCommandPacket cmd{};
        cmd.Control = static_cast<uint32_t>(Sm3dlGspCommandId::SubmitCommandList);
        cmd.Parameters[0] = 0x14000000U;
        cmd.Parameters[1] = static_cast<uint32_t>(words.size() * 4U);
        Require(fe.SubmitGspCommand(cmd, words, &error), error);
    };
    auto appendReg = [](std::vector<uint32_t>& w, uint16_t reg, uint32_t val,
                        uint8_t mask = 0xFU) {
        w.push_back(val);
        w.push_back((uint32_t{mask} << 16U) | reg);
    };
    auto applyRefMask = [](uint32_t oldVal, uint32_t newVal, uint8_t mask) {
        uint32_t expanded = 0U;
        if (mask & 1U) expanded |= 0x000000FFU;
        if (mask & 2U) expanded |= 0x0000FF00U;
        if (mask & 4U) expanded |= 0x00FF0000U;
        if (mask & 8U) expanded |= 0xFF000000U;
        return (oldVal & ~expanded) | (newVal & expanded);
    };

    // Run 2 rounds of 800 draws (clearing packets between rounds to exercise
    // SlabPool recycling, and > 1024 dirty pages per round to force rollover).
    for (int round = 0; round < 2; ++round) {
        collector.Packets.clear();
        expected.clear();
        for (uint32_t d = 0; d < 800U; ++d) {
            std::vector<uint32_t> w;
            // Write across 4 register pages per draw (masked, full, and zeroing),
            // staying clear of IRQ control registers (0x010-0x02F).
            const uint16_t r0 = static_cast<uint16_t>(
                ((d & 1U) == 0U) ? (0x040U + (d & 0x3FU)) : (0x080U + (d & 0x0EU)));
            const uint16_t r1 = static_cast<uint16_t>(0x0C0U + (d & 7U));
            const uint16_t r2 = static_cast<uint16_t>(0x140U + ((d * 5U) & 0x5FU));
            const uint32_t v0 = (d % 9U == 0U) ? 0U : (0x10203040U ^ (d * 0x01010101U));
            const uint32_t v1 = 0xFF000000U | (d * 17U);
            const uint32_t v2 = (round == 0 && (d & 1U) == 0U) ? 0U : (0x00102030U + d);
            const uint8_t mask0 = static_cast<uint8_t>((d & 1U) ? 0xFU : 0x5U);
            appendReg(w, r0, v0, mask0);
            refRegs[r0] = applyRefMask(refRegs[r0], v0, mask0);
            appendReg(w, r1, v1);
            refRegs[r1] = v1;
            appendReg(w, r2, v2);
            refRegs[r2] = v2;
            if (d == 0U) {
                appendReg(w, 0x08FU, 1U);
                refRegs[0x08FU] = 1U;
            }
            // Float32 vertex uniform upload (2 rows = 8 words), including -0.0f.
            const uint32_t row = (d * 3U) % 92U;
            appendReg(w, 0x2C0U, 0x80000000U | row);
            refRegs[0x2C0U] = 0x80000000U | row;
            const std::array<float, 4> fA{
                (d & 7U) == 0U ? -0.0F : static_cast<float>(d) * 0.25F,
                static_cast<float>(round) - 1.5F,
                static_cast<float>(row),
                1.0F,
            };
            const std::array<float, 4> fB{
                -static_cast<float>(d), 0.5F, -0.0F, static_cast<float>(d & 15U),
            };
            // Push 8 words via single burst to 0x2C1 (non-grouped).
            w.push_back(std::bit_cast<uint32_t>(fA[3]));
            w.push_back((7U << 20U) | 0x000F02C1U);
            w.push_back(std::bit_cast<uint32_t>(fA[2]));
            w.push_back(std::bit_cast<uint32_t>(fA[1]));
            w.push_back(std::bit_cast<uint32_t>(fA[0]));
            w.push_back(std::bit_cast<uint32_t>(fB[3]));
            w.push_back(std::bit_cast<uint32_t>(fB[2]));
            w.push_back(std::bit_cast<uint32_t>(fB[1]));
            w.push_back(std::bit_cast<uint32_t>(fB[0]));
            w.push_back(0U); // PICA commands start on even word boundaries.
            refRegs[0x2C1U] = std::bit_cast<uint32_t>(fB[0]);
            refRegs[0x2C0U] = 0x80000000U | ((row + 2U) & 0x7FU);
            refVtx[row] = fA;
            refVtx[row + 1U] = fB;
            if (refMirrored) {
                refGeom[row] = fA;
                refGeom[row + 1U] = fB;
            }
            // Halfway through round 1: first write a GS uniform while still in
            // mirrored mode (0x28F==0: materializes GS while later VS writes
            // still mirror), then enable exclusive GS mode (0x28F=1) at d==250.
            if (round == 1 && d == 200U) {
                const std::array<float, 4> gRow{9.0F, -8.0F, 7.0F, -6.0F};
                appendReg(w, 0x290U, 0x80000000U | 5U);
                refRegs[0x290U] = 0x80000000U | 5U;
                appendReg(w, 0x291U, std::bit_cast<uint32_t>(gRow[3]));
                appendReg(w, 0x291U, std::bit_cast<uint32_t>(gRow[2]));
                appendReg(w, 0x291U, std::bit_cast<uint32_t>(gRow[1]));
                appendReg(w, 0x291U, std::bit_cast<uint32_t>(gRow[0]));
                refRegs[0x291U] = std::bit_cast<uint32_t>(gRow[0]);
                refRegs[0x290U] = 0x80000000U | 6U;
                refGeom[5] = gRow;
            }
            if (round == 1 && d == 250U) {
                refMirrored = false;
                appendReg(w, 0x244U, 1U);
                refRegs[0x244U] = 1U;
            }
            // Trigger draw.
            appendReg(w, 0x22EU, 1U);
            refRegs[0x22EU] = 1U;
            if ((w.size() & 1U) != 0U) w.push_back(0U);
            submitCmd(w);
            expected.push_back({refRegs, refVtx, refGeom});
        }
        Require(collector.Packets.size() == expected.size(),
                "paged equivalence draw count mismatch");
        for (size_t i = 0; i < expected.size(); ++i) {
            const auto& pkt = collector.Packets[i];
            std::array<uint32_t, 0x300> gotRegs{};
            std::array<std::array<float, 4>, 96> gotVtx{};
            std::array<std::array<float, 4>, 96> gotGeom{};
            pkt.Registers.CopyTo(gotRegs);
            pkt.VertexShader.FloatUniforms.CopyTo(gotVtx);
            pkt.GeometryShaderView().FloatUniforms.CopyTo(gotGeom);
            if (!SameBits(gotRegs, expected[i].Regs)) {
                for (size_t r = 0; r < gotRegs.size(); ++r) {
                    if (gotRegs[r] != expected[i].Regs[r]) {
                        std::fprintf(stderr,
                                     "round=%d draw=%zu reg=0x%03zx got=0x%08x exp=0x%08x\n",
                                     round, i, r, gotRegs[r], expected[i].Regs[r]);
                        break;
                    }
                }
                Fail("paged Registers diverged from flat reference across rollover");
            }
            Require(SameBits(gotVtx, expected[i].VtxFloats),
                    "paged VertexShader.FloatUniforms diverged from flat reference");
            Require(SameBits(gotGeom, expected[i].GeomFloats),
                    "paged GeometryShader.FloatUniforms diverged from flat reference");
            // Check paged vs flat lighting decoder equivalence on pooled slabs.
            if ((i & 31U) == 0U) {
                const auto& pagedLight = Fast::Sm3dl::DecodePicaFragmentLighting(pkt.Registers);
                const auto& flatLight = Fast::Sm3dl::DecodePicaFragmentLighting(
                    std::span<const uint32_t>(expected[i].Regs));
                Require(SameBits(pagedLight, flatLight),
                        "DecodePicaFragmentLighting paged vs flat mismatch on pooled slab");
            }
        }
        // Verify non-const reads through operator[] NEVER detach or allocate!
        auto& nonConstPkt = collector.Packets.back();
        const uint64_t regSlabBefore = nonConstPkt.Registers.ImmutableSlabId();
        const uint16_t regSlotBefore = nonConstPkt.Registers.PageSlot(6U);
        const uint64_t fltSlabBefore = nonConstPkt.VertexShader.FloatUniforms.ImmutableSlabId();
        const uint16_t fltSlotBefore = nonConstPkt.VertexShader.FloatUniforms.PageSlot(0U);
        Require(regSlabBefore != 0U && fltSlabBefore != 0U,
                "frontend packet should reside in a pooled slab");
        const uint32_t rRead = nonConstPkt.Registers[0x0C0U];
        const float fRead = nonConstPkt.VertexShader.FloatUniforms[0][0];
        Require(rRead == expected.back().Regs[0x0C0U] &&
                    SameBits(fRead, expected.back().VtxFloats[0][0]),
                "non-const proxy read value mismatch");
        Require(nonConstPkt.Registers.ImmutableSlabId() == regSlabBefore &&
                    nonConstPkt.Registers.PageSlot(6U) == regSlotBefore &&
                    nonConstPkt.VertexShader.FloatUniforms.ImmutableSlabId() == fltSlabBefore &&
                    nonConstPkt.VertexShader.FloatUniforms.PageSlot(0U) == fltSlotBefore,
                "non-const operator[] read unexpectedly mutated paged storage");

        // Verify write isolation on a copy of a pooled packet.
        Sm3dlPicaDrawPacket copy = nonConstPkt;
        copy.Registers[0x0C0U] ^= 0x12345678U;
        copy.VertexShader.FloatUniforms[0][1] = 42.25F;
        Require(nonConstPkt.Registers[0x0C0U] == expected.back().Regs[0x0C0U] &&
                    copy.Registers[0x0C0U] == (expected.back().Regs[0x0C0U] ^ 0x12345678U),
                "paged Registers copy-on-write mutated source packet");
        Require(SameBits(static_cast<float>(nonConstPkt.VertexShader.FloatUniforms[0][1]),
                         expected.back().VtxFloats[0][1]) &&
                    copy.VertexShader.FloatUniforms[0][1] == 42.25F,
                "paged FloatUniforms copy-on-write mutated source packet");

        // CaptureState / RestoreState round-trip (round 0 mirrored, round 1 unmirrored).
        const nlohmann::json snap = fe.CaptureState();
        Sm3dlNativePicaFrontend restored(&collector);
        restored.SetDiagnosticHistoryEnabled(false);
        restored.SetInPlaceDrawPackets(true);
        Require(restored.RestoreState(snap, &error), error);
        const size_t beforeCount = collector.Packets.size();
        std::vector<uint32_t> trigger{1U, 0x000F022EU};
        Sm3dlGspCommandPacket cmd{};
        cmd.Control = static_cast<uint32_t>(Sm3dlGspCommandId::SubmitCommandList);
        cmd.Parameters[0] = 0x14000000U;
        cmd.Parameters[1] = static_cast<uint32_t>(trigger.size() * 4U);
        Require(restored.SubmitGspCommand(cmd, trigger, &error), error);
        Require(collector.Packets.size() == beforeCount + 1U,
                "restored frontend did not emit draw");
        std::array<uint32_t, 0x300> restoredRegs{};
        std::array<std::array<float, 4>, 96> restoredVtx{};
        std::array<std::array<float, 4>, 96> restoredGeom{};
        collector.Packets.back().Registers.CopyTo(restoredRegs);
        collector.Packets.back().VertexShader.FloatUniforms.CopyTo(restoredVtx);
        collector.Packets.back().GeometryShaderView().FloatUniforms.CopyTo(restoredGeom);
        Require(SameBits(restoredRegs, expected.back().Regs) &&
                    SameBits(restoredVtx, expected.back().VtxFloats) &&
                    SameBits(restoredGeom, expected.back().GeomFloats),
                "CaptureState/RestoreState round-trip lost paged state");
    }

    // 2. Submission queue CoW uniform edits (ScaleRow cache hit + rollover +
    //    AddRow + ScaleComponents) must match flat math without aliasing earlier draws.
    {
        constexpr uint32_t kGuestBase = 0x14000000U;
        constexpr uint32_t kPhysBase = 0x20000000U;
        std::vector<uint8_t> ram(64U * 1024U, 0U);
        Sm3dlPicaPhysicalMemoryView memView(
            {Sm3dlPicaPhysicalMemoryRegion{kPhysBase, kGuestBase, ram.size()}},
            [&](uint32_t addr, size_t size) -> std::span<const uint8_t> {
                if (addr < kGuestBase || addr - kGuestBase + size > ram.size()) return {};
                return {ram.data() + (addr - kGuestBase), size};
            },
            {}, {}, true);
        Sm3dlNativePicaSubmissionQueue queue(memView);
        queue.SetLeanCapture(true);
        Sm3dlNativePicaFrontend qFe(&queue);
        qFe.SetDiagnosticHistoryEnabled(false);
        qFe.SetInPlaceDrawPackets(true);

        // Configure minimal valid non-indexed draw with constant c87 & c10.
        std::vector<uint32_t> setup;
        appendReg(setup, 0x11EU, (240U << 12U) | 399U);
        appendReg(setup, 0x041U, 0x3F6400U);
        appendReg(setup, 0x043U, 0x3F3C00U);
        appendReg(setup, 0x200U, kPhysBase >> 4U);
        appendReg(setup, 0x203U, 0x00000002U); // 1 loader, 1 attr
        appendReg(setup, 0x204U, 0x00000000U);
        appendReg(setup, 0x205U, 0x10000000U);
        appendReg(setup, 0x228U, 3U);
        // Set c87 = {2, 4, 6, 8} and c10 = {1, 2, 3, 4}
        appendReg(setup, 0x2C0U, 0x80000000U | 87U);
        for (float v : {8.0F, 6.0F, 4.0F, 2.0F}) appendReg(setup, 0x2C1U, std::bit_cast<uint32_t>(v));
        appendReg(setup, 0x2C0U, 0x80000000U | 10U);
        for (float v : {4.0F, 3.0F, 2.0F, 1.0F}) appendReg(setup, 0x2C1U, std::bit_cast<uint32_t>(v));
        if ((setup.size() & 1U) != 0U) setup.push_back(0U);

        auto runQueueCmd = [&](const std::vector<uint32_t>& words) {
            Sm3dlGspCommandPacket cmd{};
            cmd.Control = static_cast<uint32_t>(Sm3dlGspCommandId::SubmitCommandList);
            cmd.Parameters[0] = kGuestBase;
            cmd.Parameters[1] = static_cast<uint32_t>(words.size() * 4U);
            Require(qFe.SubmitGspCommand(cmd, words, &error), error);
        };
        runQueueCmd(setup);

        const std::vector<uint32_t> drawOnly{1U, 0x000F022EU};
        // Draw 0: scale c87 by 0.75 (populates ScaledUniformPageCache)
        queue.ScaleNextDrawVertexUniformRow(87U, 0.75F);
        runQueueCmd(drawOnly);
        // Draw 1: same scale on c87 (hits ScaledUniformPageCache, same slot!)
        queue.ScaleNextDrawVertexUniformRow(87U, 0.75F);
        runQueueCmd(drawOnly);
        // Draw 2: different scale 0.5 on c87 + add to c10..c16 + component scale on c10.x and c10.z
        queue.ScaleNextDrawVertexUniformRow(87U, 0.5F);
        std::array<std::array<float, 4>, 7> addRows{};
        addRows[0] = {10.0F, 0.0F, 0.0F, 0.0F};
        addRows[3] = {0.0F, 5.0F, 0.0F, 0.0F}; // row 13 (next page!)
        queue.AddToNextDrawVertexUniformRows(10U, addRows);
        std::array<std::array<uint64_t, 2>, 4> compMask{};
        compMask[0][0] = uint64_t{1} << 10U;
        compMask[2][0] = uint64_t{1} << 10U;
        queue.ScaleNextDrawVertexUniformComponents(compMask, 3.0F);
        runQueueCmd(drawOnly);
        // Draw 3: unscaled draw - must still see original {2, 4, 6, 8} and {1, 2, 3, 4}!
        runQueueCmd(drawOnly);

        std::vector<Sm3dlPicaDrawSubmission> subs;
        std::vector<Sm3dlPicaCompletionSubmission> comps;
        std::vector<Sm3dlPicaDisplayTransferSubmission> xfers;
        std::vector<Sm3dlPicaMemoryFillSubmission> fills;
        queue.TakePendingAll(subs, comps, xfers, fills);
        Require(subs.size() == 4U, "expected 4 submission-queue draws");
        const std::array<float, 4> exp0{1.5F, 3.0F, 4.5F, 6.0F};
        const std::array<float, 4> exp2{1.0F, 2.0F, 3.0F, 4.0F};
        // c10 = ({1,2,3,4} + {10,0,0,0}) with x,z scaled by 3 => {33, 2, 9, 4}
        const std::array<float, 4> exp2c10{33.0F, 2.0F, 9.0F, 4.0F};
        const std::array<float, 4> exp2c13{0.0F, 5.0F, 0.0F, 0.0F};
        const std::array<float, 4> expOrig87{2.0F, 4.0F, 6.0F, 8.0F};
        const std::array<float, 4> expOrig10{1.0F, 2.0F, 3.0F, 4.0F};
        const std::array<float, 4> expZero{0.0F, 0.0F, 0.0F, 0.0F};
        Require(subs[0].Packet.VertexShader.FloatUniforms[87] == exp0, "draw 0 c87 scale mismatch");
        Require(subs[1].Packet.VertexShader.FloatUniforms[87] == exp0, "draw 1 cached c87 scale mismatch");
        Require(subs[0].Packet.VertexShader.FloatUniforms.PageSlot(87U >> 2U) ==
                    subs[1].Packet.VertexShader.FloatUniforms.PageSlot(87U >> 2U),
                "draw 1 did not reuse cached scaled uniform slot");
        Require(subs[2].Packet.VertexShader.FloatUniforms[87] == exp2 &&
                    subs[2].Packet.VertexShader.FloatUniforms[10] == exp2c10 &&
                    subs[2].Packet.VertexShader.FloatUniforms[13] == exp2c13,
                "draw 2 scale/add/component-scale mismatch");
        Require(subs[3].Packet.VertexShader.FloatUniforms[87] == expOrig87 &&
                    subs[3].Packet.VertexShader.FloatUniforms[10] == expOrig10 &&
                    subs[3].Packet.VertexShader.FloatUniforms[13] == expZero,
                "submission-queue CoW leaked back into unscaled draw 3");
    }

    // 3. Lighting LUT single-unit command handler and unchanged re-upload skip
    //    must match a diagnostic-history reference frontend bit-for-bit
    //    (including config cursor, last data register word, partial-table
    //    changes, repeated overwrites of one table, and 256-entry wraparound).
    {
        struct LutCollector final : Sm3dlPicaPacketSink {
            std::vector<Sm3dlPicaDrawPacket> Packets;
            bool SubmitHardwareRegisterWrite(const Sm3dlPicaHardwareRegisterWrite&,
                                             std::string*) override { return true; }
            bool SubmitDrawPacket(const Sm3dlPicaDrawPacket& p, std::string*) override {
                Packets.push_back(p);
                return true;
            }
            bool SubmitDrawPacketSource(const Sm3dlPicaDrawPacketSource& s,
                                        std::string*) override {
                Packets.emplace_back(s);
                return true;
            }
        } fastCol, refCol;

        Sm3dlNativePicaFrontend fastFe(&fastCol);
        fastFe.SetDiagnosticHistoryEnabled(false);
        fastFe.SetInPlaceDrawPackets(true);
        Sm3dlNativePicaFrontend refFe(&refCol);
        refFe.SetDiagnosticHistoryEnabled(true);
        refFe.SetInPlaceDrawPackets(false);

        auto sendBoth = [&](const std::vector<uint32_t>& words) {
            Sm3dlGspCommandPacket cmd{};
            cmd.Control = static_cast<uint32_t>(Sm3dlGspCommandId::SubmitCommandList);
            cmd.Parameters[0] = 0x14000000U;
            cmd.Parameters[1] = static_cast<uint32_t>(words.size() * 4U);
            Require(fastFe.SubmitGspCommand(cmd, words, &error), error);
            Require(refFe.SubmitGspCommand(cmd, words, &error), error);
        };
        auto appendLutBurst = [](std::vector<uint32_t>& w, uint32_t table, uint32_t startIdx,
                                 const std::vector<uint32_t>& vals) {
            w.push_back((table << 8U) | (startIdx & 0xFFU));
            w.push_back(0x000F01C5U);
            w.push_back(vals[0]);
            w.push_back((static_cast<uint32_t>(vals.size() - 1U) << 20U) | 0x000F01C8U);
            for (size_t i = 1; i < vals.size(); ++i) w.push_back(vals[i]);
            if ((w.size() & 1U) != 0U) w.push_back(0U);
        };
        std::vector<uint32_t> lutA(64U), lutB(64U), lutC(64U);
        for (uint32_t i = 0; i < 64U; ++i) {
            lutA[i] = 0x00100000U | (i * 17U);
            lutB[i] = 0x00200000U | (i * 29U);
            lutC[i] = 0x00300000U | (i * 43U);
        }
        // Draw 0: upload table 0=A, table 1=B.
        // Draw 1: re-upload identical table 0=A, table 1=B (must skip + share snapshot).
        // Draw 2: change table 0=C, re-upload identical table 1=B (partial skip).
        // Draw 3: change table 0=A then overwrite table 0=B in same draw + wrap index 254 on table 3.
        // Draw 4: re-upload identical table 0=B, table 1=B (must share snapshot with Draw 3).
        for (int step = 0; step < 5; ++step) {
            std::vector<uint32_t> w;
            if (step == 0 || step == 1) {
                appendLutBurst(w, 0U, 0U, lutA);
                appendLutBurst(w, 1U, 0U, lutB);
            } else if (step == 2) {
                appendLutBurst(w, 0U, 0U, lutC);
                appendLutBurst(w, 1U, 0U, lutB);
            } else if (step == 3) {
                appendLutBurst(w, 0U, 0U, lutA);
                appendLutBurst(w, 0U, 0U, lutB);
                appendLutBurst(w, 3U, 254U, {0x111U, 0x222U, 0x333U, 0x444U});
            } else {
                appendLutBurst(w, 0U, 0U, lutB);
                appendLutBurst(w, 1U, 0U, lutB);
            }
            appendReg(w, 0x22EU, 1U);
            sendBoth(w);
        }
        Require(fastCol.Packets.size() == 5U && refCol.Packets.size() == 5U,
                "lighting LUT equivalence draw count mismatch");
        Require(fastCol.Packets[0].LightingLuts == fastCol.Packets[1].LightingLuts,
                "identical lighting LUT re-upload did not keep shared snapshot");
        Require(fastCol.Packets[3].LightingLuts == fastCol.Packets[4].LightingLuts,
                "post-transition identical lighting LUT re-upload did not keep shared snapshot");
        for (size_t i = 0; i < 5U; ++i) {
            Require(fastCol.Packets[i].Registers.BitEquals(refCol.Packets[i].Registers),
                    "lighting LUT command handler register state diverged from reference");
            Require(fastCol.Packets[i].LightingLuts->ContentHash ==
                        refCol.Packets[i].LightingLuts->ContentHash &&
                        SameBits(fastCol.Packets[i].LightingLuts->PackedEntries,
                                 refCol.Packets[i].LightingLuts->PackedEntries),
                    "lighting LUT snapshot diverged from diagnostic reference");
        }
    }

    // 3b. Pure-store command dispatch (single, ungrouped multi-word, grouped
    //     pure runs, partial masks, boundary crossings into uniform runs /
    //     draws), bulk float24/float32 uniform uploads (including special
    //     float24 bit patterns, index wraparound past 96, and non-mirrored
    //     geometry shader), and DecodeSm3dlPicaDrawState DecodeFloat24 /
    //     DecodeColor must match the diagnostic reference bit-for-bit.
    {
        struct FastRefCollector final : Sm3dlPicaPacketSink {
            std::vector<Sm3dlPicaDrawPacket> Packets;
            bool SubmitHardwareRegisterWrite(const Sm3dlPicaHardwareRegisterWrite&,
                                             std::string*) override { return true; }
            bool SubmitDrawPacket(const Sm3dlPicaDrawPacket& p, std::string*) override {
                Packets.push_back(p);
                return true;
            }
            bool SubmitDrawPacketSource(const Sm3dlPicaDrawPacketSource& s,
                                        std::string*) override {
                Packets.emplace_back(s);
                return true;
            }
        } fastCol, refCol;

        Sm3dlNativePicaFrontend fastFe(&fastCol);
        fastFe.SetDiagnosticHistoryEnabled(false);
        fastFe.SetInPlaceDrawPackets(true);
        Sm3dlNativePicaFrontend refFe(&refCol);
        refFe.SetDiagnosticHistoryEnabled(true);
        refFe.SetInPlaceDrawPackets(false);

        auto sendBoth = [&](const std::vector<uint32_t>& words) {
            Sm3dlGspCommandPacket cmd{};
            cmd.Control = static_cast<uint32_t>(Sm3dlGspCommandId::SubmitCommandList);
            cmd.Parameters[0] = 0x14000000U;
            cmd.Parameters[1] = static_cast<uint32_t>(words.size() * 4U);
            Require(fastFe.SubmitGspCommand(cmd, words, &error), error);
            Require(refFe.SubmitGspCommand(cmd, words, &error), error);
        };
        auto packF24 = [](uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
            // Order: d in w0[31:8], c in w0[7:0]|w1[31:16], b in w1[15:0]|w2[31:24], a in w2[23:0].
            return std::array<uint32_t, 3>{
                ((d & 0xFFFFFFU) << 8U) | ((c >> 16U) & 0xFFU),
                ((c & 0xFFFFU) << 16U) | ((b >> 8U) & 0xFFFFU),
                ((b & 0xFFU) << 24U) | (a & 0xFFFFFFU),
            };
        };

        std::vector<uint32_t> cmds;
        // Single pure-store writes with full and partial masks.
        cmds.push_back(0x11223344U); cmds.push_back(0x000F0041U);
        cmds.push_back(0xAABBCCDDU); cmds.push_back(0x00050041U); // bytes 0 & 2
        cmds.push_back(0x55667788U); cmds.push_back(0x000A0041U); // bytes 1 & 3
        // Ungrouped multi-word pure store (full mask + partial mask).
        cmds.push_back(0x01020304U); cmds.push_back((3U << 20U) | 0x000F0042U);
        cmds.push_back(0x11121314U); cmds.push_back(0x21222324U); cmds.push_back(0x31323334U);
        cmds.push_back(0x00000000U); // align to 8 bytes
        cmds.push_back(0xFFEEDDCCU); cmds.push_back((2U << 20U) | 0x00030042U);
        cmds.push_back(0x99887766U); cmds.push_back(0x55443322U);
        // Grouped pure-store run (full mask + partial mask) well inside effect-free range.
        cmds.push_back(0x10101010U); cmds.push_back(0x80000000U | (4U << 20U) | 0x000F0050U);
        cmds.push_back(0x20202020U); cmds.push_back(0x30303030U);
        cmds.push_back(0x40404040U); cmds.push_back(0x50505050U);
        cmds.push_back(0x0A0B0C0DU); cmds.push_back(0x80000000U | (2U << 20U) | 0x000C0051U);
        cmds.push_back(0x1A1B1C1DU); cmds.push_back(0x2A2B2C2DU);
        // Bulk float24 upload with special encodings (+0, -0, subnormal, 1.0, max finite, +Inf, -Inf, NaN).
        const auto f24Vec0 = packF24(0x000000U, 0x800000U, 0x000001U, 0x3F0000U);
        const auto f24Vec1 = packF24(0x7EFFFFU, 0x7F0000U, 0xFF0000U, 0x7F0001U);
        cmds.push_back(4U); cmds.push_back(0x000F02C0U); // start at c4, float24
        cmds.push_back(f24Vec0[0]); cmds.push_back((5U << 20U) | 0x000F02C1U);
        cmds.push_back(f24Vec0[1]); cmds.push_back(f24Vec0[2]);
        cmds.push_back(f24Vec1[0]); cmds.push_back(f24Vec1[1]); cmds.push_back(f24Vec1[2]);
        cmds.push_back(0x00000000U); // pad (extraDataLength=5 is odd)
        // Grouped run crossing from 0x2C0 (pure store) into 0x2C1..0x2C4 (float uniform run!).
        cmds.push_back(0x80000000U | 95U); cmds.push_back(0x80000000U | (4U << 20U) | 0x000F02C0U);
        cmds.push_back(std::bit_cast<uint32_t>(4.0F));
        cmds.push_back(std::bit_cast<uint32_t>(3.0F));
        cmds.push_back(std::bit_cast<uint32_t>(2.0F));
        cmds.push_back(std::bit_cast<uint32_t>(1.0F));
        // Wraparound past index 96 in float32 bulk loop.
        cmds.push_back(0x80000000U | 95U); cmds.push_back(0x000F02C0U);
        cmds.push_back(std::bit_cast<uint32_t>(8.0F)); cmds.push_back((7U << 20U) | 0x000F02C1U);
        for (float v : {7.0F, 6.0F, 5.0F, 12.0F, 11.0F, 10.0F, 9.0F}) {
            cmds.push_back(std::bit_cast<uint32_t>(v));
        }
        cmds.push_back(0x00000000U); // pad (extraDataLength=7 is odd)
        // Grouped run crossing from 0x22C (pure store) into 0x22E (draw trigger!).
        cmds.push_back(0x00000001U); cmds.push_back(0x80000000U | (2U << 20U) | 0x000F022CU);
        cmds.push_back(0x00000002U); cmds.push_back(0x00000001U);
        if ((cmds.size() & 1U) != 0U) cmds.push_back(0U);

        sendBoth(cmds);
        // Also test non-mirrored geometry shader bulk upload.
        std::vector<uint32_t> gsCmds;
        gsCmds.push_back(1U); gsCmds.push_back(0x000F0244U); // exclusive GS
        gsCmds.push_back(2U); gsCmds.push_back(0x000F02C0U);
        gsCmds.push_back(f24Vec1[0]); gsCmds.push_back((2U << 20U) | 0x000F02C1U);
        gsCmds.push_back(f24Vec1[1]); gsCmds.push_back(f24Vec1[2]);
        gsCmds.push_back(1U); gsCmds.push_back(0x000F022EU);
        sendBoth(gsCmds);

        Require(fastCol.Packets.size() == 2U && refCol.Packets.size() == 2U,
                "pure-store/uniform equivalence draw count mismatch");
        for (size_t i = 0; i < 2U; ++i) {
            Require(fastCol.Packets[i].Registers.BitEquals(refCol.Packets[i].Registers),
                    "pure-store command dispatch register state diverged");
            Require(fastCol.Packets[i].VertexShader.FloatUniforms.BitEquals(
                        refCol.Packets[i].VertexShader.FloatUniforms),
                    "bulk vertex float uniform upload diverged");
            Require(fastCol.Packets[i].GeometryShaderView().FloatUniforms.BitEquals(
                        refCol.Packets[i].GeometryShaderView().FloatUniforms),
                    "geometry float uniform mirror state diverged");
        }
        // Truncated extra data on a pure-store register must still fail cleanly.
        const std::vector<uint32_t> trunc{0x12345678U, (4U << 20U) | 0x000F0041U};
        Sm3dlGspCommandPacket truncCmd{};
        truncCmd.Control = static_cast<uint32_t>(Sm3dlGspCommandId::SubmitCommandList);
        truncCmd.Parameters[0] = 0x14000000U;
        truncCmd.Parameters[1] = static_cast<uint32_t>(trunc.size() * 4U);
        std::string fastErr, refErr;
        Require(!fastFe.SubmitGspCommand(truncCmd, trunc, &fastErr) &&
                    !refFe.SubmitGspCommand(truncCmd, trunc, &refErr),
                "truncated pure-store command must fail");

        // Verify DecodeSm3dlPicaDrawState DecodeColor LUT (all 256 bytes) & DecodeFloat24.
        std::array<uint32_t, 0x300> regs{};
        for (uint32_t b = 0; b < 256U; b += 4U) {
            regs[0x103U] = b | ((b + 1U) << 8U) | ((b + 2U) << 16U) | ((b + 3U) << 24U);
            regs[0x041U] = (b == 0U) ? 0x000000U : (b == 4U) ? 0x800000U : (b == 8U) ? 0x000001U : 0x3F0000U;
            regs[0x043U] = (b == 0U) ? 0x7EFFFFU : (b == 4U) ? 0x7F0000U : (b == 8U) ? 0xFF0000U : 0x7F0001U;
            Sm3dlPicaDecodedDrawState dec{};
            Require(DecodeSm3dlPicaDrawState(regs, false, dec, &error), error);
            for (uint32_t c = 0; c < 4U; ++c) {
                const float expColor = static_cast<float>(b + c) / 255.0F;
                Require(SameBits(dec.OutputMerger.Blend.ConstantColor[c], expColor),
                        "DecodeColor LUT diverged from division");
            }
            const auto refF24 = [](uint32_t raw) {
                const uint32_t mantissa = raw & 0xFFFFU;
                uint32_t exp = (raw >> 16U) & 0x7FU;
                uint32_t ieee = (raw >> 23U) << 31U;
                if ((raw & 0x7FFFFFU) != 0U) {
                    exp = exp == 0x7FU ? 0xFFU : exp + 64U;
                    ieee |= (mantissa << 7U) | (exp << 23U);
                }
                return std::bit_cast<float>(ieee);
            };
            Require(SameBits(dec.Viewport.HalfWidth, refF24(regs[0x041U])) &&
                        SameBits(dec.Viewport.HalfHeight, refF24(regs[0x043U])),
                    "DecodeFloat24 fast path diverged from reference");
        }
    }

    // 4. NativeA32Memory direct memory view fast paths (geometry/texture cache
    //    versionHit skipping View(), DeferWrites invalidation, unmapped error,
    //    aliased physical mappings, exact Resources reserve, and RT stamp cache
    //    with RestoreState reset) must match a lambda-backed reference view.
    {
        NativeA32Memory memory;
        Require(memory.MapRegion({"fcram", 0x14000000U, 0x4000U, true, false}, &error), error);
        std::array<uint8_t, 36> vertexBytes{};
        for (size_t i = 0; i < vertexBytes.size(); ++i) vertexBytes[i] = static_cast<uint8_t>(0x10U + i);
        std::array<uint8_t, 256> textureBytes{};
        for (size_t i = 0; i < textureBytes.size(); ++i) textureBytes[i] = static_cast<uint8_t>(0x40U + (i & 0x7FU));
        std::array<uint8_t, 6> indexBytes{0U, 0U, 1U, 0U, 2U, 0U};
        Require(memory.WriteBytes(0x14000100U, vertexBytes), "write vertex bytes");
        Require(memory.WriteBytes(0x14000200U, indexBytes), "write index bytes");
        Require(memory.WriteBytes(0x14001000U, textureBytes), "write texture bytes");

        const std::vector<Sm3dlPicaPhysicalMemoryRegion> singleRegion{
            {0x20000000U, 0x14000000U, 0x4000U}};
        Sm3dlPicaPhysicalMemoryView fastView(memory, singleRegion);
        Require(fastView.HasNativeMemory() && !fastView.HasPhysicalAliases(),
                "single-region NativeA32Memory view flags mismatch");
        Sm3dlPicaPhysicalMemoryView refView(
            singleRegion,
            [&memory](uint32_t addr, size_t sz) { return memory.SynchronousReadView(addr, sz); },
            [&memory](uint32_t addr, size_t sz) { return memory.RangeWriteGeneration(addr, sz); },
            [&memory](uint32_t addr, size_t sz) { return memory.IsMapped(addr, sz); },
            true);
        Require(!refView.HasNativeMemory(), "lambda reference view must not set HasNativeMemory");

        Sm3dlNativePicaSubmissionQueue fastQueue(fastView, false);
        Sm3dlNativePicaSubmissionQueue refQueue(refView, false);
        fastQueue.SetRuntimeProfilingEnabled(true);
        refQueue.SetRuntimeProfilingEnabled(true);

        auto makePacket = [&](uint32_t vertexPhysOffset, uint32_t colorPhys) {
            Sm3dlPicaDrawPacket pkt;
            pkt.Indexed = true;
            pkt.Registers[0x11CU] = colorPhys >> 3U;
            pkt.Registers[0x11DU] = 0x20003000U >> 3U;
            pkt.Registers[0x11EU] = (0x01000000U) | (15U << 12U) | 16U;
            pkt.Registers[0x116U] = 0U; // RGBA8 color
            pkt.Registers[0x117U] = 3U; // D24S8 depth
            pkt.Registers[0x200U] = (0x20000000U / 16U) << 1U;
            pkt.Registers[0x201U] = 0x0000000BU; // attr0 float3
            pkt.Registers[0x202U] = 0x00000000U; // 1 attribute
            pkt.Registers[0x203U] = vertexPhysOffset;
            pkt.Registers[0x204U] = 0x00000000U;
            pkt.Registers[0x205U] = (1U << 28U) | (12U << 16U);
            pkt.Registers[0x227U] = 0x80000200U; // 16-bit indices at +0x200
            pkt.Registers[0x228U] = 3U;
            pkt.Registers[0x080U] = 1U; // tex0 enabled
            pkt.Registers[0x082U] = (8U << 16U) | 8U;
            pkt.Registers[0x085U] = 0x20001000U >> 3U;
            pkt.Registers[0x08EU] = 0U; // RGBA8
            return pkt;
        };

        auto compareLast = [&](std::string_view label) {
            auto fDraws = fastQueue.TakePendingDraws();
            auto rDraws = refQueue.TakePendingDraws();
            Require(fDraws.size() == 1U && rDraws.size() == 1U, label);
            Require(fDraws[0].Resources.size() == 3U && rDraws[0].Resources.size() == 3U, label);
            for (size_t i = 0; i < 3U; ++i) {
                const auto& fr = fDraws[0].Resources[i];
                const auto& rr = rDraws[0].Resources[i];
                Require(fr.Kind == rr.Kind && fr.Slot == rr.Slot &&
                            fr.PhysicalAddress == rr.PhysicalAddress &&
                            fr.ContentVersion == rr.ContentVersion &&
                            fr.ContentHash == rr.ContentHash &&
                            fr.BaseLevelContentHash == rr.BaseLevelContentHash &&
                            std::ranges::equal(fr.ResolvedBytes(), rr.ResolvedBytes()),
                        label);
            }
        };

        const auto pkt = makePacket(0x100U, 0x20002000U);
        // Miss then versionHit (skipping View() on fastQueue).
        Require(fastQueue.SubmitDrawPacket(pkt, &error) && refQueue.SubmitDrawPacket(pkt, &error), error);
        compareLast("initial NativeA32Memory draw mismatch");
        Require(fastQueue.SubmitDrawPacket(pkt, &error) && refQueue.SubmitDrawPacket(pkt, &error), error);
        compareLast("cached versionHit NativeA32Memory draw mismatch");
        Require(fastQueue.RuntimeProfile().GeometrySnapshotVersionHits == 2U &&
                    fastQueue.RuntimeProfile().TextureSnapshotCacheHits == 1U,
                "fast versionHit counters did not advance");

        // Guest writes invalidate both geometry and texture versionHit.
        const std::array<uint8_t, 4> newVtx{0xAAU, 0xBBU, 0xCCU, 0xDDU};
        const std::array<uint8_t, 4> newTex{0x99U, 0x88U, 0x77U, 0x66U};
        Require(memory.WriteBytes(0x14000100U, newVtx) && memory.WriteBytes(0x14001000U, newTex),
                "guest update failed");
        Require(fastQueue.SubmitDrawPacket(pkt, &error) && refQueue.SubmitDrawPacket(pkt, &error), error);
        compareLast("post-write NativeA32Memory draw mismatch");

        // DeferWrites invalidates versionHit immediately even before readback!
        const std::array<std::pair<uint32_t, size_t>, 1> defRange{{{0x14000100U, 16U}}};
        Require(memory.DeferWrites(defRange, [](uint32_t, std::span<uint8_t> out) {
            std::fill(out.begin(), out.end(), 0x5AU);
            return true;
        }), "DeferWrites setup failed");
        Require(fastQueue.SubmitDrawPacket(pkt, &error) && refQueue.SubmitDrawPacket(pkt, &error), error);
        auto fDef = fastQueue.TakePendingDraws();
        auto rDef = refQueue.TakePendingDraws();
        Require(fDef.size() == 1U && rDef.size() == 1U &&
                    fDef[0].Resources[1].ResolvedBytes()[0] == 0x5AU &&
                    std::ranges::equal(fDef[0].Resources[1].ResolvedBytes(),
                                       rDef[0].Resources[1].ResolvedBytes()),
                "DeferWrites did not invalidate fast versionHit");

        // Failing DeferWrites reader must still fail fastQueue (not serve stale cache).
        Require(memory.DeferWrites(defRange, [](uint32_t, std::span<uint8_t>) { return false; }),
                "failing DeferWrites setup failed");
        Require(!fastQueue.SubmitDrawPacket(pkt, &error),
                "fastQueue served stale geometry across failing DeferWrites");
        Require(!refQueue.SubmitDrawPacket(pkt, &error),
                "refQueue unexpectedly accepted failing DeferWrites");
        // Overwrite with clean bytes to clear the failing deferred write.
        Require(memory.WriteBytes(0x14000100U, vertexBytes), "clear failing deferred write");

        // Unmapped vertex buffer must fail identically.
        const auto badPkt = makePacket(0x5000U, 0x20002000U);
        Require(!fastQueue.SubmitDrawPacket(badPkt, &error) && !refQueue.SubmitDrawPacket(badPkt, &error),
                "unmapped geometry did not fail");

        // Render-target stamp cache + RestoreState reset.
        Require(fastQueue.SubmitDrawPacket(pkt, &error), error);
        (void)fastQueue.TakePendingDraws();
        Require(!fastQueue.RenderTargetWrittenSinceDraw(0x20002000U), "clean RT reported written");
        const auto saved = fastQueue.CaptureState();
        Require(fastQueue.RestoreState(saved, &error), error);
        Require(!fastQueue.RenderTargetWrittenSinceDraw(0x20002000U), "restored RT stamp not cleared");
        Require(fastQueue.SubmitDrawPacket(pkt, &error), error);
        (void)fastQueue.TakePendingDraws();
        const std::array<uint8_t, 4> rtTouch{1U, 2U, 3U, 4U};
        Require(memory.WriteBytes(0x14002000U, rtTouch), "write RT memory");
        Require(fastQueue.RenderTargetWrittenSinceDraw(0x20002000U),
                "cached RT stamp missed post-restore guest write");

        // Physical alias view sets HasPhysicalAliases() and stays coherent across alias writes.
        Require(memory.MapRegion({"alias", 0x15000000U, 0x4000U, true, false}, &error), error);
        Require(memory.WriteBytes(0x15000100U, vertexBytes), "write alias vtx");
        Require(memory.WriteBytes(0x15000200U, indexBytes), "write alias idx");
        Require(memory.WriteBytes(0x15001000U, textureBytes), "write alias tex");
        Sm3dlPicaPhysicalMemoryView aliasView(
            memory, {{0x20000000U, 0x14000000U, 0x4000U},
                     {0x20000000U, 0x15000000U, 0x4000U}});
        Require(aliasView.HasNativeMemory() && aliasView.HasPhysicalAliases(),
                "aliased view did not detect physical aliases");
        Sm3dlNativePicaSubmissionQueue aliasQueue(aliasView, false);
        aliasQueue.BindGuestWriteObservation([&memory](uint32_t addr, size_t sz) {
            return memory.ObserveWrites(addr, sz);
        });
        Require(aliasQueue.SubmitDrawPacket(pkt, &error), error);
        const auto firstAliasBytes = aliasQueue.TakePendingDraws()[0].Resources[1].Bytes;
        const std::array<uint8_t, 4> aliasUpdate{0xEEU, 0xDDU, 0xCCU, 0xBBU};
        Require(memory.WriteBytes(0x14000100U, aliasUpdate), "write alias 0");
        Require(aliasQueue.SubmitDrawPacket(pkt, &error), error);
        const auto updatedAlias = aliasQueue.TakePendingDraws()[0].Resources[1].ResolvedBytes();
        Require(updatedAlias[0] == 0xEEU && updatedAlias[1] == 0xDDU,
                "aliased NativeA32Memory view served stale cache bytes");
        (void)firstAliasBytes;

        // 5. Uninitialized Sm3dlPicaDecodedDrawState constructed over poisoned
        //    bytes must decode identically to a default-initialized state, and
        //    SetNextDrawDecodedState must match fresh decode and never leak
        //    across draws (including after a rejected draw).
        alignas(Sm3dlPicaDecodedDrawState) std::array<uint8_t, sizeof(Sm3dlPicaDecodedDrawState)> poisonStorage;
        poisonStorage.fill(0xA5U);
        auto* uninitState = ::new (poisonStorage.data()) Sm3dlPicaDecodedDrawState(kSm3dlPicaUninitialized);
        Sm3dlPicaDecodedDrawState defaultState;
        Require(DecodeSm3dlPicaDrawState(pkt, *uninitState, &error), error);
        Require(DecodeSm3dlPicaDrawState(pkt, defaultState, &error), error);
        Require(SameDrawState(*uninitState, defaultState),
                "uninitialized Sm3dlPicaDecodedDrawState diverged after decode");
        uninitState->~Sm3dlPicaDecodedDrawState();

        Sm3dlPicaDrawPacket pkt2 = makePacket(0x100U, 0x20002000U);
        pkt2.Registers[0x11EU] = (0x01000000U) | (7U << 12U) | 8U; // 8x8 target
        pkt2.Registers[0x228U] = 3U;
        Sm3dlPicaDecodedDrawState predecoded1;
        Require(DecodeSm3dlPicaDrawState(pkt, predecoded1, &error), error);

        fastQueue.SetNextDrawDecodedState(&predecoded1);
        Require(fastQueue.SubmitDrawPacket(pkt, &error), error);
        Require(refQueue.SubmitDrawPacket(pkt, &error), error);
        const auto fPre = fastQueue.TakePendingDraws();
        const auto rPre = refQueue.TakePendingDraws();
        Require(fPre.size() == 1U && rPre.size() == 1U &&
                    SameDrawState(fPre[0].State, rPre[0].State),
                "SetNextDrawDecodedState diverged from fresh decode");

        // Rejected draw must consume mNextDrawDecodedState so pkt2 decodes fresh.
        Sm3dlPicaDecodedDrawState predecodedBad;
        Require(DecodeSm3dlPicaDrawState(badPkt, predecodedBad, &error), error);
        fastQueue.SetNextDrawDecodedState(&predecodedBad);
        Require(!fastQueue.SubmitDrawPacket(badPkt, &error), "expected badPkt rejection");
        Require(fastQueue.SubmitDrawPacket(pkt2, &error), error);
        const auto fAfterReject = fastQueue.TakePendingDraws();
        Require(fAfterReject.size() == 1U &&
                    fAfterReject[0].State.Framebuffer.Width == 8U &&
                    fAfterReject[0].State.Framebuffer.Height == 8U,
                "SetNextDrawDecodedState leaked past a rejected draw");
    }
}

void TestFragmentStructuralCacheAndFloatDecodeEquivalence() {
    // 1. Exhaustive 65,536-value bit-exact check for DecodeFloat16 in both
    //    PopulateSm3dlPicaFragmentUniformState and DecodePicaFragmentLighting,
    //    plus comprehensive DecodeFloat20 check covering every exponent/sign/edge.
    {
        Sm3dlPicaDrawPacket pkt;
        pkt.Registers[0x08FU] = 1U;
        for (uint32_t raw = 0; raw < 65536U; raw += 2U) {
            pkt.Registers[0x130U] = raw | ((raw + 1U) << 16U);
            pkt.Registers[0x144U] = raw | ((raw + 1U) << 16U);
            Sm3dlPicaFragmentUniformState uniforms(kSm3dlPicaUninitialized);
            PopulateSm3dlPicaFragmentUniformState(pkt, uniforms);
            const float ref0 = RefDecodeFloat16(raw);
            const float ref1 = RefDecodeFloat16(raw + 1U);
            Require(SameFloatBits(uniforms.ShadowBiasConstant, ref0) &&
                        SameFloatBits(uniforms.ShadowBiasLinear, ref1),
                    "DecodeFloat16 in fragment uniforms diverged from std::ldexp");
            Require(SameFloatBits(uniforms.Lighting.Position[0][0], ref0) &&
                        SameFloatBits(uniforms.Lighting.Position[0][1], ref1),
                    "DecodeFloat16 in fragment lighting diverged from std::ldexp");
            const bool cleanBit =
                (uniforms.LightingRevision & kSm3dlPicaLightingRevisionCleanBit) != 0U;
            const auto hasNaNOrNegZero = [](float v) {
                const uint32_t bits = std::bit_cast<uint32_t>(v);
                return (bits & 0x7FFFFFFFU) > 0x7F800000U || bits == 0x80000000U;
            };
            const bool expectClean =
                !hasNaNOrNegZero(ref0) && !hasNaNOrNegZero(ref1);
            Require(cleanBit == expectClean,
                    "LightingRevision clean bit mismatched NaN/-0.0f presence");
        }

        const std::array<uint32_t, 7> mantissas{
            0x000U, 0x001U, 0x002U, 0x555U, 0xAAAU, 0xFFEU, 0xFFFU};
        for (uint32_t sign = 0; sign < 2U; ++sign) {
            for (uint32_t exp = 0; exp < 128U; ++exp) {
                for (const uint32_t mant : mantissas) {
                    const uint32_t raw = (sign << 19U) | (exp << 12U) | mant;
                    pkt.Registers[0x14AU] = raw;
                    pkt.Registers[0x14BU] = raw ^ 0x80000U;
                    const auto& lit =
                        Fast::Sm3dl::DecodePicaFragmentLighting(pkt.Registers);
                    Require(SameFloatBits(lit.Lights[0].DistanceAttenuationBias,
                                          RefDecodeFloat20(raw)) &&
                                SameFloatBits(lit.Lights[0].DistanceAttenuationScale,
                                              RefDecodeFloat20(raw ^ 0x80000U)),
                            "DecodeFloat20 in fragment lighting diverged from std::ldexp");
                }
            }
        }
    }

    // 2. FragmentStructuralStates cache parity & invalidation on every
    //    structural register/flag/LUT/mode change.
    {
        auto luts = std::make_shared<Sm3dlPicaLightingLutState>();
        luts->ContentHash = 0x1122334455667788ULL;
        luts->ContentHashAvailable = true;

        Sm3dlPicaVulkanShaderSourceCache cache;
        cache.UberFragments = true;

        auto verifyAgainstUncached = [&](const Sm3dlPicaDrawSubmission& sub,
                                         const char* label) {
            Sm3dlPicaVulkanDrawPlan cachedPlan;
            Sm3dlPicaVulkanDrawPlan refPlan;
            std::string errCached, errRef;
            const bool okCached =
                BuildSm3dlPicaVulkanDrawPlan(sub, cachedPlan, &errCached, &cache);
            const bool okRef =
                BuildSm3dlPicaVulkanDrawPlan(sub, refPlan, &errRef, nullptr);
            Require(okCached == okRef,
                    std::string("cached vs uncached build success mismatch: ") + label);
            if (!okRef) return;
            // Uncached build does not attach UberFragmentShader; check it separately
            // when UberFragments is enabled on cache.
            refPlan.UberFragmentShader = cachedPlan.UberFragmentShader;
            refPlan.SharedUberFragmentShaderSource =
                cachedPlan.SharedUberFragmentShaderSource;
            RequireSamePlanComplete(refPlan, cachedPlan, label);
        };

        // Warm lit + textured base draw.
        VariantSpec baseSpec;
        baseSpec.Lit = true;
        baseSpec.Textured = true;
        baseSpec.Seed = 11U;
        auto baseSub = BuildVariantSubmission(baseSpec, luts);
        verifyAgainstUncached(baseSub, "B29 base lit+tex miss");
        const size_t entriesAfterBase = cache.FragmentStructuralStates.size();
        const uint64_t hitsBefore = cache.FragmentHits;

        // Non-structural changes (TEV constant color, light diffuse color, vertex floats)
        // must hit FragmentStructuralStates without adding an entry and match uncached.
        {
            auto sameStruct = baseSub;
            sameStruct.Packet.Registers[0x0C3U] ^= 0x00112233U;
            sameStruct.Packet.Registers[0x142U] ^= 0x00010203U;
            sameStruct.Packet.VertexShader.FloatUniforms[0][0] += 3.5F;
            verifyAgainstUncached(sameStruct, "B29 non-structural hit");
            Require(cache.FragmentHits == hitsBefore + 1U,
                    "B29 expected FragmentStructuralStates hit on non-structural change");
            Require(cache.FragmentStructuralStates.size() == entriesAfterBase,
                    "B29 non-structural change must not add structural cache entry");
        }

        // Mutate each structural input one by one and verify full plan parity.
        auto mutateReg = [&](uint16_t reg, uint32_t value, const char* label) {
            auto sub = baseSub;
            sub.Packet.Registers[reg] = value;
            std::string err;
            if (!DecodeSm3dlPicaDrawState(sub.Packet, sub.State, &err)) return;
            verifyAgainstUncached(sub, label);
        };
        mutateReg(0x0C0U, 0x00000000U, "B29 tev0 sources");
        mutateReg(0x0C1U, 0x00000010U, "B29 tev0 operands");
        mutateReg(0x0C2U, 0x00000000U, "B29 tev0 ops");
        mutateReg(0x0C4U, 0x00010001U, "B29 tev0 scale");
        mutateReg(0x08FU, 0U, "B29 lighting off");
        mutateReg(0x0E0U, 5U | (1U << 16U), "B29 fog enabled");
        mutateReg(0x100U, (baseSub.Packet.Registers[0x100U] & ~3U) | 1U, "B29 frag mode");
        mutateReg(0x104U, baseSub.Packet.Registers[0x104U] ^ 0x11U, "B29 alpha test");
        mutateReg(0x1C2U, 2U, "B29 light count");
        mutateReg(0x1C3U, baseSub.Packet.Registers[0x1C3U] ^ (1U << 27U), "B29 light config0");
        mutateReg(0x1C4U, baseSub.Packet.Registers[0x1C4U] ^ 1U, "B29 light config1");
        mutateReg(0x1C6U, 1U, "B29 light global disable");
        mutateReg(0x1D0U, baseSub.Packet.Registers[0x1D0U] ^ 2U, "B29 lut abs");
        mutateReg(0x1D1U, baseSub.Packet.Registers[0x1D1U] ^ 1U, "B29 lut input");
        mutateReg(0x1D2U, baseSub.Packet.Registers[0x1D2U] ^ 1U, "B29 lut scale");
        mutateReg(0x1D9U, 0x76543201U, "B29 light permutation");
        mutateReg(0x149U, baseSub.Packet.Registers[0x149U] ^ 3U, "B29 light0 flags");
        mutateReg(0x0A8U, baseSub.Packet.Registers[0x0A8U] ^ 1U, "B29 proctex reg");

        // Missing LightingLuts on a lit draw that uses LUTs must fail cleanly on
        // a cold cache without poisoning subsequent valid draws, and on a warm
        // cache must miss the valid-LUT structural entry so FragmentFeatures
        // still reports the missing LUTs.
        {
            auto noLuts = baseSub;
            noLuts.Packet.LightingLuts.reset();
            Sm3dlPicaVulkanShaderSourceCache coldCache;
            Sm3dlPicaVulkanDrawPlan coldPlan;
            std::string coldErr;
            Require(!BuildSm3dlPicaVulkanDrawPlan(noLuts, coldPlan, &coldErr, &coldCache),
                    "B29 cold missing lighting luts must fail");
            Require(coldCache.FragmentStructuralStates.empty(),
                    "B29 failed fragment generation must not populate structural cache");
            Require(BuildSm3dlPicaVulkanDrawPlan(baseSub, coldPlan, &coldErr, &coldCache),
                    "B29 valid draw after failed draw must succeed");

            Sm3dlPicaVulkanDrawPlan warmNoLuts;
            std::string warmErr;
            if (BuildSm3dlPicaVulkanDrawPlan(noLuts, warmNoLuts, &warmErr, &cache)) {
                const auto expectedFeatures =
                    AnalyzeSm3dlPicaFragmentFeatures(noLuts.Packet, noLuts.State);
                Require(warmNoLuts.FragmentFeatures == expectedFeatures &&
                            !warmNoLuts.FragmentFeatures.FullySupported(),
                        "B29 warm missing lighting luts hit stale valid-LUT FragmentFeatures");
            }
        }
        // Raster-depth flag change (Viewport.DepthRange) must invalidate structural key.
        {
            auto depthSub = baseSub;
            depthSub.State.Viewport.ZBuffering = true;
            depthSub.State.Viewport.DepthRange = -1.0F;
            depthSub.State.Viewport.NearPlane = 0.0F;
            verifyAgainstUncached(depthSub, "B29 raster depth on");
            depthSub.State.Viewport.NearPlane = 0.25F;
            verifyAgainstUncached(depthSub, "B29 raster depth off");
        }
        // ProcTex enabled + mutated LUT must invalidate structural key.
        {
            VariantSpec ptSpec;
            ptSpec.Textured = true;
            ptSpec.ProcTexMode = 2;
            ptSpec.Seed = 21U;
            auto ptSub = BuildVariantSubmission(ptSpec, luts);
            verifyAgainstUncached(ptSub, "B29 proctex custom LUT 1");
            ptSub.Packet.ProcTexLuts.Color[0] ^= 0x00112233U;
            verifyAgainstUncached(ptSub, "B29 proctex custom LUT mutated");
        }

        // 3. RasterStateCache, GeometryIdentityCache, CustomFixedBindingL1,
        //    and copy-safe structural L1 invalidation parity vs uncached.
        {
            // Warm cache with a draw that uses custom default attributes.
            auto customSub = baseSub;
            customSub.State.VertexInput.AttributeCount = 4U;
            customSub.State.VertexInput.Attributes[3].Default = true;
            customSub.State.ShaderInterface.InputRegisterByAttribute[3] = 3U;
            customSub.Packet.DefaultAttributes[3] = {0.25F, 0.5F, 0.75F, 1.0F};
            verifyAgainstUncached(customSub, "B29 raster/geom/fixed base miss");
            // Exact repeat -> L1 hits across vertex, fragment, raster, geometry, fixed.
            verifyAgainstUncached(customSub, "B29 raster/geom/fixed repeat hit");
            // Change custom default attribute -> must invalidate CustomFixedBindingL1 & GeometryContentVersion.
            {
                auto mod = customSub;
                mod.Packet.DefaultAttributes[3] = {0.1F, 0.2F, 0.3F, 0.4F};
                verifyAgainstUncached(mod, "B29 custom fixed binding changed");
                verifyAgainstUncached(customSub, "B29 custom fixed binding back to slot 0");
            }
            // Mutate every raster-state category on State and Registers[0x100..0x107].
            auto mutateState = [&](auto fn, const char* label) {
                auto mod = customSub;
                fn(mod);
                verifyAgainstUncached(mod, label);
            };
            mutateState([](auto& s) { s.State.Topology = Sm3dlPicaPrimitiveTopology::TriangleStrip; }, "B29 raster topology");
            mutateState([](auto& s) { s.State.CullMode = Sm3dlPicaCullMode::KeepClockwise; }, "B29 raster cull");
            mutateState([](auto& s) { s.State.Framebuffer.ColorFormat ^= 1U; }, "B29 raster color fmt");
            mutateState([](auto& s) { s.State.Framebuffer.DepthFormat ^= 1U; }, "B29 raster depth fmt");
            mutateState([](auto& s) { s.State.Framebuffer.Flipped = !s.State.Framebuffer.Flipped; }, "B29 raster flipped");
            mutateState([](auto& s) { s.State.Framebuffer.ColorWriteEnabled = !s.State.Framebuffer.ColorWriteEnabled; }, "B29 raster color write");
            mutateState([](auto& s) { s.State.Framebuffer.DepthStencilWriteEnabled = !s.State.Framebuffer.DepthStencilWriteEnabled; }, "B29 raster ds write");
            mutateState([](auto& s) { s.State.Scissor.Mode = Sm3dlPicaScissorMode::Exclude; }, "B29 raster scissor");
            mutateState([](auto& s) { s.State.OutputMerger.ColorWriteMask ^= 0x5U; }, "B29 raster write mask");
            mutateState([](auto& s) { s.State.OutputMerger.LogicOperation = Sm3dlPicaLogicOperation::Xor; }, "B29 raster logic op");
            mutateState([](auto& s) { s.State.OutputMerger.Depth.TestEnabled = !s.State.OutputMerger.Depth.TestEnabled; }, "B29 raster depth test");
            mutateState([](auto& s) { s.State.OutputMerger.Depth.WriteEnabled = !s.State.OutputMerger.Depth.WriteEnabled; }, "B29 raster depth write");
            mutateState([](auto& s) { s.State.OutputMerger.Depth.Compare = Sm3dlPicaCompareFunction::Greater; }, "B29 raster depth cmp");
            mutateState([](auto& s) { s.State.OutputMerger.Stencil.Enabled = !s.State.OutputMerger.Stencil.Enabled; }, "B29 raster stencil en");
            mutateState([](auto& s) { s.State.OutputMerger.Stencil.Compare = Sm3dlPicaCompareFunction::Equal; }, "B29 raster stencil cmp");
            mutateState([](auto& s) { s.State.OutputMerger.Stencil.CompareMask ^= 0xFU; }, "B29 raster stencil cmask");
            mutateState([](auto& s) { s.State.OutputMerger.Stencil.WriteMask ^= 0x3U; }, "B29 raster stencil wmask");
            mutateState([](auto& s) { s.State.OutputMerger.Stencil.Fail = Sm3dlPicaStencilAction::Replace; }, "B29 raster stencil fail");
            mutateState([](auto& s) { s.State.OutputMerger.Stencil.DepthFail = Sm3dlPicaStencilAction::Invert; }, "B29 raster stencil dfail");
            mutateState([](auto& s) { s.State.OutputMerger.Stencil.Pass = Sm3dlPicaStencilAction::Increment; }, "B29 raster stencil pass");
            mutateState([](auto& s) { s.State.OutputMerger.Blend.Enabled = !s.State.OutputMerger.Blend.Enabled; }, "B29 raster blend en");
            mutateState([](auto& s) { s.State.OutputMerger.Blend.ColorEquation = Sm3dlPicaBlendEquation::Subtract; }, "B29 raster blend ceq");
            mutateState([](auto& s) { s.State.OutputMerger.Blend.AlphaEquation = Sm3dlPicaBlendEquation::Maximum; }, "B29 raster blend aeq");
            mutateState([](auto& s) { s.State.OutputMerger.Blend.SourceColor = Sm3dlPicaBlendFactor::One; }, "B29 raster blend srcc");
            mutateState([](auto& s) { s.State.OutputMerger.Blend.DestinationColor = Sm3dlPicaBlendFactor::Zero; }, "B29 raster blend dstc");
            mutateState([](auto& s) { s.State.OutputMerger.Blend.SourceAlpha = Sm3dlPicaBlendFactor::ConstantAlpha; }, "B29 raster blend srca");
            mutateState([](auto& s) { s.State.OutputMerger.Blend.DestinationAlpha = Sm3dlPicaBlendFactor::OneMinusSourceAlpha; }, "B29 raster blend dsta");
            mutateState([](auto& s) { s.State.Textures[0].WrapS ^= 1U; }, "B29 raster tex0 wraps");
            mutateState([](auto& s) { s.State.Textures[0].WrapT ^= 1U; }, "B29 raster tex0 wrapt");
            mutateState([](auto& s) { s.State.Textures[0].MinLinear = !s.State.Textures[0].MinLinear; }, "B29 raster tex0 min");
            mutateState([](auto& s) { s.State.Textures[0].MagLinear = !s.State.Textures[0].MagLinear; }, "B29 raster tex0 mag");
            mutateState([](auto& s) { s.Packet.Registers[0x102U] ^= 0x01020304U; }, "B29 raster reg 0x102");
            mutateState([](auto& s) { s.Packet.Registers[0x106U] ^= 0x000000AAU; }, "B29 raster reg 0x106");
            // GeometryIdentityCache: changing vertex ContentVersion must update GeometryContentVersion
            // while GeometryIdentity stays identical; changing SourcePhysicalAddress must change GeometryIdentity.
            mutateState([](auto& s) {
                for (auto& r : s.Resources) {
                    if (r.Kind == Sm3dlPicaResourceKind::VertexLoader) r.ContentVersion += 7U;
                }
            }, "B29 geom content version change");
            mutateState([](auto& s) {
                for (auto& r : s.Resources) {
                    if (r.Kind == Sm3dlPicaResourceKind::VertexLoader) r.PhysicalAddress += 0x100U;
                }
            }, "B29 geom phys addr change");
            // Copying a warm shader cache must clear its L1 pointer tables cleanly.
            {
                Sm3dlPicaVulkanShaderSourceCache copiedCache = cache;
                Sm3dlPicaVulkanDrawPlan copiedPlan;
                Sm3dlPicaVulkanDrawPlan refPlan;
                std::string err1, err2;
                Require(BuildSm3dlPicaVulkanDrawPlan(customSub, copiedPlan, &err1, &copiedCache), err1);
                Require(BuildSm3dlPicaVulkanDrawPlan(customSub, refPlan, &err2, nullptr), err2);
                refPlan.UberFragmentShader = copiedPlan.UberFragmentShader;
                refPlan.SharedUberFragmentShaderSource = copiedPlan.SharedUberFragmentShaderSource;
                RequireSamePlanComplete(refPlan, copiedPlan, "B29 copied shaderCache L1 safety");
            }
            // Immortal default fixed binding bytes (no custom default attributes):
            // verify unowned shared_ptr resolves to (0,0,0,1) and MutableBytes()
            // detaches safely without corrupting subsequent plans.
            {
                auto noDefaultsSub = baseSub;
                for (auto& attr : noDefaultsSub.State.VertexInput.Attributes) {
                    attr.Default = false;
                }
                Sm3dlPicaVulkanDrawPlan p1, p2;
                std::string e1, e2;
                Require(BuildSm3dlPicaVulkanDrawPlan(noDefaultsSub, p1, &e1, &cache), e1);
                Require(!p1.VertexBindings.empty(), "default fixed binding missing");
                auto& fb1 = p1.VertexBindings.back();
                Require(fb1.SharedBytes != nullptr, "default fixed binding should use SharedBytes");
                Require(fb1.SharedBytes.use_count() == 0, "default fixed binding should use unowned aliasing shared_ptr");
                Require(fb1.ResolvedBytes().size() == 16U, "default fixed binding size 16");
                auto& mut = fb1.MutableBytes();
                Require(fb1.SharedBytes == nullptr && mut.size() == 16U, "MutableBytes detaches immortal shared_ptr");
                mut[0] = 0x5AU;
                Require(BuildSm3dlPicaVulkanDrawPlan(noDefaultsSub, p2, &e2, &cache), e2);
                Require(p2.VertexBindings.back().ResolvedBytes()[0] == 0U,
                        "mutating detached fixed binding must not affect subsequent plans");
            }
            // Toggle kCaches on -> warm 2-way raster/256-slot pipeline/geom -> toggle off
            // -> repeat consecutive & alternating raster states: every plan must match uncached.
            {
                const uint32_t savedBits = Fast::PicaAbCycle::gState.Bits.load();
                auto altSub = customSub;
                altSub.State.CullMode = Sm3dlPicaCullMode::KeepClockwise;
                altSub.State.OutputMerger.Blend.Enabled = !altSub.State.OutputMerger.Blend.Enabled;
                Fast::PicaAbCycle::gState.Bits.store(Fast::PicaAbCycle::kCaches);
                verifyAgainstUncached(customSub, "kCaches=1 custom 1");
                verifyAgainstUncached(customSub, "kCaches=1 custom LastRasterSlot hit");
                verifyAgainstUncached(altSub, "kCaches=1 alt 1");
                verifyAgainstUncached(altSub, "kCaches=1 alt LastRasterSlot hit");
                Fast::PicaAbCycle::gState.Bits.store(0U);
                verifyAgainstUncached(altSub, "kCaches=0 after toggle alt");
                verifyAgainstUncached(altSub, "kCaches=0 alt LastRasterSlot hit");
                verifyAgainstUncached(customSub, "kCaches=0 custom");
                verifyAgainstUncached(customSub, "kCaches=0 custom LastRasterSlot hit");
                Fast::PicaAbCycle::gState.Bits.store(savedBits);
            }
        }
    }
}

void TestRangeWriteGenerationAndBatchedStampingEquivalence() {
    // 1. NativeA32Memory::RangeWriteGeneration across single-page, multi-page,
    //    cross-1MiB-group boundary, odd page counts, and zero-generation pages.
    {
        NativeA32Memory memory;
        std::string mapErr;
        constexpr uint32_t kGuestBase = 0x1F0F0000U;
        constexpr size_t kRegionBytes = 0x40000U; // 256 KiB crossing 0x1F100000 group boundary
        Require(memory.MapRegion({"vram", kGuestBase, kRegionBytes, true, false}, &mapErr),
                mapErr);
        // Single page and multi-page before any write (mapped region initializes pages).
        const auto gSingle0 = memory.RangeWriteGeneration(kGuestBase + 0x100U, 64U);
        const auto gCross0 = memory.RangeWriteGeneration(kGuestBase, kRegionBytes);
        Require(gSingle0.has_value() && gCross0.has_value(),
                "initial mapped generations available");
        // Write to a page inside the second 1 MiB group (odd page index).
        const uint32_t secondGroupAddr = 0x1F105000U;
        const std::array<uint8_t, 16> patch{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
        Require(memory.WriteBytes(secondGroupAddr, patch), "write second group");
        const auto gPage = memory.RangeWriteGeneration(secondGroupAddr, 16U);
        const auto gCross1 = memory.RangeWriteGeneration(kGuestBase, kRegionBytes);
        const auto gOdd = memory.RangeWriteGeneration(secondGroupAddr - 0x2000U, 0x3000U);
        Require(gPage.has_value() && gCross1.has_value() && gOdd.has_value(),
                "updated generations available");
        Require(*gCross1 == *gPage && *gOdd == *gPage && *gPage > *gCross0,
                "group-wise RangeWriteGeneration max mismatch across 1 MiB boundary");
        // Unmapped tail must return nullopt.
        Require(!memory.RangeWriteGeneration(kGuestBase, kRegionBytes + 0x1000U).has_value(),
                "unmapped range must return nullopt");
        // Range with escaped write pointer must return nullopt; unaffected page stays valid.
        Require(memory.GetWritePointer(secondGroupAddr, 16U) != nullptr,
                "obtain escaped write pointer");
        Require(!memory.RangeWriteGeneration(kGuestBase, kRegionBytes).has_value(),
                "escaped write pointer must invalidate overlapping RangeWriteGeneration");
        Require(memory.RangeWriteGeneration(kGuestBase, 0x1000U).has_value(),
                "non-overlapping page must remain valid with escaped pointer elsewhere");
    }

    // 2. Command-list batched render-target stamping: repeated draws to the same
    //    target, mid-list target switch, post-list CPU write detection, and
    //    fast burst/jump/direct-first uniform parity against diagnostic frontend.
    {
        NativeA32Memory mem;
        std::string mapErr;
        constexpr uint32_t kGuest = 0x14000000U;
        constexpr uint32_t kPhys = 0x20000000U;
        constexpr size_t kSize = 0x100000U; // 1 MiB
        Require(mem.MapRegion({"fcram", kGuest, kSize, true, false}, &mapErr), mapErr);
        // Vertex + index data at +0x1000 / +0x2000
        std::array<float, 18> verts{};
        verts[0] = 0.0F; verts[1] = 0.0F; verts[2] = 0.5F;
        verts[3] = 1.0F; verts[4] = 0.0F; verts[5] = 0.5F;
        verts[6] = 0.0F; verts[7] = 1.0F; verts[8] = 0.5F;
        Require(mem.WriteBytes(kGuest + 0x1000U,
                               {reinterpret_cast<const uint8_t*>(verts.data()),
                                sizeof(verts)}),
                "write verts");
        const std::array<uint8_t, 6> idx{0, 1, 2, 0, 1, 2};
        Require(mem.WriteBytes(kGuest + 0x2000U, idx), "write indices");

        Sm3dlPicaPhysicalMemoryView view(
            mem, {Sm3dlPicaPhysicalMemoryRegion{kPhys, kGuest, kSize}});
        Sm3dlNativePicaSubmissionQueue fastQ(view, true);
        Sm3dlNativePicaSubmissionQueue refQ(view, true);
        Sm3dlNativePicaFrontend fastFe(&fastQ);
        Sm3dlNativePicaFrontend refFe(&refQ);
        fastFe.SetDiagnosticHistoryEnabled(false);
        fastFe.SetInPlaceDrawPackets(true);
        refFe.SetDiagnosticHistoryEnabled(true);
        fastFe.SetCommandBufferViewReader(MakeSm3dlPicaCommandBufferViewReader(view));
        fastFe.SetCommandBufferReader(MakeSm3dlPicaCommandBufferReader(view));
        refFe.SetCommandBufferViewReader(MakeSm3dlPicaCommandBufferViewReader(view));
        refFe.SetCommandBufferReader(MakeSm3dlPicaCommandBufferReader(view));

        constexpr uint32_t kColorA = kPhys + 0x20000U;
        constexpr uint32_t kDepthA = kPhys + 0x40000U;
        constexpr uint32_t kColorB = kPhys + 0x60000U;
        constexpr uint32_t kDepthB = kPhys + 0x80000U;

        auto appendReg = [](std::vector<uint32_t>& w, uint16_t reg, uint32_t val) {
            w.push_back(val);
            w.push_back(0x000F0000U | reg);
        };
        auto appendRun = [](std::vector<uint32_t>& w, uint16_t reg,
                            std::span<const uint32_t> vals, bool grouped) {
            w.push_back(vals[0]);
            const uint32_t extra = static_cast<uint32_t>(vals.size() - 1U);
            w.push_back((grouped ? 0x80000000U : 0U) | (extra << 20U) | 0x000F0000U | reg);
            for (size_t i = 1U; i < vals.size(); ++i) w.push_back(vals[i]);
            if ((w.size() & 1U) != 0U) w.push_back(0U);
        };

        // Jump target list: draws twice to Target A, switches to Target B and draws once,
        // exercising burst pure stores, float24 (2 vectors) & float32 (1 vector) direct-first
        // uniforms, and ungrouped lighting LUT command.
        std::vector<uint32_t> body;
        appendReg(body, 0x2CBU, 0U);
        appendReg(body, 0x2CCU, 0x88000000U);
        appendReg(body, 0x2D5U, 0U);
        appendReg(body, 0x2D6U, 0U);
        appendReg(body, 0x04FU, 1U);
        appendReg(body, 0x050U, 0x03020100U);
        appendReg(body, 0x2B9U, 0U);
        appendReg(body, 0x2BAU, 0U);
        appendReg(body, 0x2BBU, 0U);
        appendReg(body, 0x2BDU, 1U);
        appendReg(body, 0x200U, kPhys >> 3U);
        appendReg(body, 0x201U, 0x0000000AU);
        appendReg(body, 0x202U, 0U);
        appendReg(body, 0x203U, 0x1000U);
        appendReg(body, 0x204U, 0U);
        appendReg(body, 0x205U, (12U << 16U) | (1U << 28U));
        appendReg(body, 0x227U, 0x2000U);
        appendReg(body, 0x228U, 6U);
        appendReg(body, 0x116U, 3U);
        appendReg(body, 0x117U, 0U);
        appendReg(body, 0x11DU, kColorA >> 3U);
        appendReg(body, 0x11CU, kDepthA >> 3U);
        appendReg(body, 0x11EU, 32U | (31U << 12U) | (1U << 24U));
        // Float24 uniform upload starting at data reg (6 words = 2 vectors)
        appendReg(body, 0x2C0U, 4U);
        const std::array<uint32_t, 6> f24Words{
            0x3F000000U, 0x00003F00U, 0x00000000U,
            0xBF00003FU, 0x00000000U, 0x003F0000U};
        appendRun(body, 0x2C1U, f24Words, false);
        // Float32 uniform upload starting at data reg (4 words = 1 vector)
        appendReg(body, 0x2C0U, 0x80000008U);
        const std::array<uint32_t, 4> f32Words{
            0x3F800000U, 0x3F000000U, 0xBE800000U, 0x00000000U};
        appendRun(body, 0x2C1U, f32Words, false);
        // Ungrouped LUT command
        appendReg(body, 0x1C5U, 0U);
        const std::array<uint32_t, 4> lutWords{0x10U, 0x20U, 0x30U, 0x40U};
        appendRun(body, 0x1C8U, lutWords, false);
        // Draw #1 and #2 to Target A
        appendReg(body, 0x22FU, 1U);
        appendReg(body, 0x0C3U, 0x11223344U);
        appendReg(body, 0x22FU, 1U);
        // Switch framebuffer to Target B and draw #3
        appendReg(body, 0x11DU, kColorB >> 3U);
        appendReg(body, 0x11CU, kDepthB >> 3U);
        appendReg(body, 0x22FU, 1U);
        if ((body.size() & 1U) != 0U) body.push_back(0U);

        const uint32_t jumpPhys = kPhys + 0x8000U;
        Require(mem.WriteBytes(kGuest + 0x8000U,
                               {reinterpret_cast<const uint8_t*>(body.data()),
                                body.size() * sizeof(uint32_t)}),
                "write jump body");
        std::vector<uint32_t> kick;
        appendReg(kick, 0x238U, static_cast<uint32_t>((body.size() * sizeof(uint32_t)) / 8U));
        appendReg(kick, 0x23AU, jumpPhys >> 3U);
        appendReg(kick, 0x23CU, 1U);

        Sm3dlGspCommandPacket cmd{};
        cmd.Control = static_cast<uint32_t>(Sm3dlGspCommandId::SubmitCommandList);
        cmd.Parameters[0] = kGuest + 0x6000U;
        cmd.Parameters[1] = static_cast<uint32_t>(kick.size() * sizeof(uint32_t));
        std::string err;
        Require(fastFe.SubmitGspCommand(cmd, kick, &err), err);
        Require(refFe.SubmitGspCommand(cmd, kick, &err), err);

        // Both frontends must emit identical draws and register/float/LUT state.
        const auto fastDraws = fastQ.TakePendingDraws();
        const auto refDraws = refQ.TakePendingDraws();
        Require(fastDraws.size() == 3U && refDraws.size() == 3U, "expected 3 draws");
        for (size_t i = 0; i < 3U; ++i) {
            Require(SameDrawState(fastDraws[i].State, refDraws[i].State),
                    "batched/fast frontend state mismatch");
            Require(fastDraws[i].Packet.Registers == refDraws[i].Packet.Registers,
                    "batched/fast frontend registers mismatch");
            Require(fastDraws[i].Packet.VertexShader.FloatUniforms ==
                        refDraws[i].Packet.VertexShader.FloatUniforms,
                    "batched/fast frontend float uniforms mismatch");
            Require(fastDraws[i].Packet.LightingLuts->PackedEntries ==
                        refDraws[i].Packet.LightingLuts->PackedEntries,
                    "batched/fast frontend LUT mismatch");
        }
        // Both Target A and Target B must be stamped clean right after SubmitGspCommand.
        Require(!fastQ.RenderTargetWrittenSinceDraw(kColorA) &&
                    !fastQ.RenderTargetWrittenSinceDraw(kDepthA) &&
                    !fastQ.RenderTargetWrittenSinceDraw(kColorB) &&
                    !fastQ.RenderTargetWrittenSinceDraw(kDepthB),
                "batched targets should start clean");
        // Writing to Target A flips only Target A; Target B stays clean.
        const std::array<uint8_t, 4> marker{0xAA, 0xBB, 0xCC, 0xDD};
        Require(mem.WriteBytes(kGuest + 0x20000U, marker), "touch color A");
        Require(fastQ.RenderTargetWrittenSinceDraw(kColorA) &&
                    !fastQ.RenderTargetWrittenSinceDraw(kDepthA) &&
                    !fastQ.RenderTargetWrittenSinceDraw(kColorB) &&
                    !fastQ.RenderTargetWrittenSinceDraw(kDepthB),
                "CPU write to flushed Target A must be detected");
        // Writing to Target B flips Target B.
        Require(mem.WriteBytes(kGuest + 0x60000U, marker), "touch color B");
        Require(fastQ.RenderTargetWrittenSinceDraw(kColorB) &&
                    !fastQ.RenderTargetWrittenSinceDraw(kDepthB),
                "CPU write to end-of-batch Target B must be detected");
    }
}

void TestSmallTrivialVectorAndPlanFastPathsEquivalence() {
    // 1. Sm3dlPicaSmallTrivialVector inline + >16 heap spill + copy + move + shrink.
    {
        Sm3dlPicaSmallTrivialVector<Sm3dlPicaVulkanVertexAttribute, 16> v;
        Require(v.empty() && v.size() == 0U, "small vec starts empty");
        for (uint8_t i = 0; i < 16U; ++i) {
            v.push_back({i, 0U, Sm3dlPicaVertexFormat::Float, 4U,
                         static_cast<uint16_t>(i * 16U)});
        }
        Require(v.size() == 16U && v[15].Location == 15U && v[15].ByteOffset == 240U,
                "small vec inline 16");
        // Copy and move while inline.
        auto copyInline = v;
        Require(copyInline.size() == 16U && copyInline[7].ByteOffset == 112U,
                "small vec inline copy");
        auto movedInline = std::move(copyInline);
        Require(movedInline.size() == 16U && copyInline.empty() &&
                    movedInline[12].Location == 12U,
                "small vec inline move");
        // Spill past 16 elements to heap.
        v.push_back({16U, 1U, Sm3dlPicaVertexFormat::UnsignedByte, 2U, 32U});
        v.emplace_back(Sm3dlPicaVulkanVertexAttribute{
            17U, 1U, Sm3dlPicaVertexFormat::SignedShort, 3U, 48U});
        Require(v.size() == 18U && v[0].Location == 0U && v[16].Location == 16U &&
                    v[17].ByteOffset == 48U,
                "small vec heap spill");
        auto copyHeap = v;
        auto movedHeap = std::move(copyHeap);
        Require(movedHeap.size() == 18U && copyHeap.empty() &&
                    movedHeap[17].Location == 17U,
                "small vec heap copy/move");
        // SetSizeUninitialized back to inline releases heap cleanly.
        movedHeap.SetSizeUninitialized(16U);
        Require(movedHeap.size() == 16U, "small vec shrink to inline");
    }

    // 2. Plan worker parity: 5 distinct fragment programs hitting the same raster
    //    slot (overflowing the 4-entry pipeline ring), attribute 12..15 mutation,
    //    and non-zero BooleanUniforms / IntegerUniforms / ShadowBias / TextureLodBias.
    {
        auto luts = std::make_shared<Sm3dlPicaLightingLutState>();
        luts->PackedEntries[0] = 0x00100077U;
        luts->ContentHash = ComputeSm3dlPicaLightingLutContentHash(*luts);
        luts->ContentHashAvailable = true;
        VariantSpec spec;
        spec.Textured = true;
        spec.Lit = true;
        spec.Seed = 99U;
        auto base = BuildVariantSubmission(spec, luts);
        Sm3dlPicaVulkanShaderSourceCache cache;
        cache.UberFragments = true;

        auto verify = [&](const Sm3dlPicaDrawSubmission& sub, const char* label) {
            Sm3dlPicaVulkanDrawPlan cachedPlan;
            Sm3dlPicaVulkanDrawPlan uncachedPlan;
            std::string err1, err2;
            Require(BuildSm3dlPicaVulkanDrawPlan(sub, cachedPlan, &err1, &cache), err1);
            Require(BuildSm3dlPicaVulkanDrawPlan(sub, uncachedPlan, &err2, nullptr), err2);
            uncachedPlan.UberFragmentShader = cachedPlan.UberFragmentShader;
            uncachedPlan.SharedUberFragmentShaderSource =
                cachedPlan.SharedUberFragmentShaderSource;
            RequireSamePlanComplete(uncachedPlan, cachedPlan, label);
        };

        // 5 distinct fragment programs sharing one raster state (tests 4-entry pipeline ring).
        for (uint32_t k = 0; k < 5U; ++k) {
            auto s = base;
            s.Packet.Registers[0x0C4U] = (k & 3U) | ((k & 1U) << 16U);
            s.Packet.Registers[0x08FU] = (k == 4U) ? 0U : 1U;
            verify(s, "B29 pipeline ring fill");
        }
        // Re-verify all 5 again in reverse order (exercises ring hit + eviction).
        for (uint32_t k = 5U; k > 0U; --k) {
            auto s = base;
            const uint32_t idx = k - 1U;
            s.Packet.Registers[0x0C4U] = (idx & 3U) | ((idx & 1U) << 16U);
            s.Packet.Registers[0x08FU] = (idx == 4U) ? 0U : 1U;
            verify(s, "B29 pipeline ring replay");
        }
        // Mutating attributes 12..15 must invalidate the raster state cache.
        {
            auto s = base;
            s.State.VertexInput.Attributes[13].Format = Sm3dlPicaVertexFormat::SignedShort;
            s.State.VertexInput.Attributes[13].ComponentCount = 2U;
            verify(s, "B29 raster attr 13 mutation");
        }
        // Non-zero BooleanUniforms, IntegerUniforms, ShadowBias (0x130), and TextureLodBias.
        {
            auto s = base;
            s.Packet.VertexShader.BooleanUniforms[0] = true;
            s.Packet.VertexShader.BooleanUniforms[15] = true;
            s.Packet.VertexShader.IntegerUniforms[2] = {3U, 7U, 11U, 19U};
            s.Packet.Registers[0x130U] = (0x3C00U << 16U) | 0x3800U;
            s.Packet.Registers[0x084U] = 0x1F00U; // negative signed13 LOD bias
            s.Packet.Registers[0x094U] = 0x0180U; // positive signed13 LOD bias
            verify(s, "B29 non-zero bool/int/shadow/lod uniforms");
        }
    }
}

void TestIncrementalDrawStateAndFloat24SimdEquivalence() {
    // 1. NativeA32Memory::RangeWriteGeneration uniform 4x-unrolled path, tail
    //    lengths, single-page mutations at every offset, and zero-page errors.
    {
        NativeA32Memory mem;
        std::string err;
        constexpr uint32_t kBase = 0x18000000U;
        constexpr size_t kPages = 96U;
        Require(mem.MapRegion({"rt", kBase, kPages * 0x1000U, true, false}, &err), err);
        const auto gInit = mem.RangeWriteGeneration(kBase, 0x1000U);
        Require(gInit.has_value() && *gInit != 0U, "initial generation present");
        for (size_t count : {size_t{1}, size_t{2}, size_t{3}, size_t{4}, size_t{5},
                             size_t{6}, size_t{7}, size_t{8}, size_t{9}, size_t{13},
                             size_t{64}, size_t{96}}) {
            const auto g = mem.RangeWriteGeneration(kBase, count * 0x1000U);
            Require(g.has_value() && *g == *gInit,
                    "uniform RangeWriteGeneration mismatch");
        }
        // Mutate individual pages at positions exercising cur, unrolled body, and tail.
        const std::array<uint8_t, 4> patch{0x11, 0x22, 0x33, 0x44};
        for (size_t pageIdx : {size_t{0}, size_t{1}, size_t{2}, size_t{3},
                               size_t{4}, size_t{5}, size_t{11}, size_t{95}}) {
            Require(mem.WriteBytes(kBase + static_cast<uint32_t>(pageIdx) * 0x1000U, patch),
                    "write page");
            const auto gPage =
                mem.RangeWriteGeneration(kBase + static_cast<uint32_t>(pageIdx) * 0x1000U, 4U);
            const auto gAll = mem.RangeWriteGeneration(kBase, kPages * 0x1000U);
            Require(gPage.has_value() && gAll.has_value() && *gAll == *gPage,
                    "mixed RangeWriteGeneration max mismatch");
        }
        // Escaped write pointer at offset 0, middle, or last must yield nullopt.
        for (size_t badPage : {size_t{95}, size_t{5}, size_t{0}}) {
            NativeA32Memory m2;
            Require(m2.MapRegion({"rt2", kBase, kPages * 0x1000U, true, false}, &err), err);
            Require(m2.GetWritePointer(kBase + static_cast<uint32_t>(badPage) * 0x1000U, 4U) != nullptr,
                    "escape page");
            Require(!m2.RangeWriteGeneration(kBase, kPages * 0x1000U).has_value(),
                    "zero-generation page must return nullopt");
        }
    }

    // 2. DecodeSm3dlPicaDrawStatePartial vs full DecodeSm3dlPicaDrawState across
    //    both flat-array and paged-view overloads, all 6 dirty groups, indexed
    //    toggling, and validation error preservation.
    {
        std::array<uint32_t, 0x300> regs{};
        regs[0x040U] = 1U;
        regs[0x041U] = 0x3E0000U;
        regs[0x043U] = 0x3D8000U;
        regs[0x04DU] = 0x3F0000U;
        regs[0x04EU] = 0x000000U;
        regs[0x065U] = 1U;
        regs[0x066U] = (10U << 16U) | 5U;
        regs[0x067U] = (200U << 16U) | 300U;
        regs[0x068U] = (4U << 16U) | 8U;
        regs[0x06DU] = 1U;
        regs[0x080U] = 0x2007U;
        regs[0x082U] = (64U << 16U) | 32U;
        regs[0x083U] = 0x01001106U;
        regs[0x085U] = 0x20001000U >> 3U;
        regs[0x08EU] = 2U;
        regs[0x100U] = 0x00000100U;
        regs[0x101U] = 0x76540100U;
        regs[0x103U] = 0x80402010U;
        regs[0x105U] = 0xFF80FF11U;
        regs[0x106U] = 0x00000210U;
        regs[0x107U] = 0x00001F51U;
        regs[0x113U] = 0xFU;
        regs[0x115U] = 3U;
        regs[0x116U] = 3U;
        regs[0x117U] = 0U;
        regs[0x11CU] = 0x1F200000U >> 3U;
        regs[0x11DU] = 0x1F000000U >> 3U;
        regs[0x11EU] = (239U << 12U) | 400U;
        regs[0x200U] = 0x20000000U >> 3U;
        regs[0x201U] = 0x000000BAU;
        regs[0x202U] = (2U << 28U) | (1U << 18U);
        regs[0x203U] = 0x0100U;
        regs[0x204U] = 0x00000010U;
        regs[0x205U] = (16U << 16U) | (2U << 28U);
        // Loader 9 spans page 16 [30, 31] and page 17 [0]; loader 11 lives on page 17.
        regs[0x21EU] = 0x0400U;
        regs[0x21FU] = 0x00000002U;
        regs[0x220U] = (8U << 16U) | (1U << 28U);
        regs[0x227U] = 0x80000800U;
        regs[0x228U] = 36U;
        regs[0x229U] = 2U;
        regs[0x22AU] = 3U;
        regs[0x25EU] = 1U << 8U;
        regs[0x2B9U] = 3U;
        regs[0x2BAU] = 0x12U;
        regs[0x2BBU] = 0x76543210U;
        regs[0x2BCU] = 0xFEDCBA98U;
        regs[0x2BDU] = 0x000FU;

        Sm3dlPicaDecodedDrawState flatInc{};
        Sm3dlPicaDecodedDrawState pagedInc{};
        Sm3dlPicaDecodedDrawState fullRef{};
        std::string err;
        Require(DecodeSm3dlPicaDrawState(regs, true, flatInc, &err), err);
        Sm3dlPicaRegisterFile pagedRegs;
        pagedRegs = regs;
        Require(DecodeSm3dlPicaDrawState(
                    static_cast<Fast::Renderer3ds::PicaPagedRegisterView>(pagedRegs),
                    true, pagedInc, &err),
                err);

        auto verifyPartial = [&](uint8_t groups, bool indexed, const char* label) {
            pagedRegs = regs;
            std::string eRef, eFlat, ePaged;
            Require(DecodeSm3dlPicaDrawState(regs, indexed, fullRef, &eRef), label);
            Require(DecodeSm3dlPicaDrawStatePartial(regs, indexed, groups, flatInc, &eFlat),
                    label);
            Require(DecodeSm3dlPicaDrawStatePartial(
                        static_cast<Fast::Renderer3ds::PicaPagedRegisterView>(pagedRegs),
                        indexed, groups, pagedInc, &ePaged),
                    label);
            Require(SameDrawState(flatInc, fullRef), label);
            Require(SameDrawState(pagedInc, fullRef), label);
        };

        // Mutate each group independently and check parity.
        regs[0x040U] = 2U;
        regs[0x068U] = (12U << 16U) | 16U;
        verifyPartial(Sm3dlPicaDrawStateDirtyGroup::kViewportScissor, true,
                      "partial kViewportScissor");

        regs[0x080U] = 0x0003U;
        regs[0x092U] = (128U << 16U) | 64U;
        regs[0x095U] = 0x20008000U >> 3U;
        verifyPartial(Sm3dlPicaDrawStateDirtyGroup::kTextures, false,
                      "partial kTextures + indexed toggle");

        regs[0x101U] = 0x01010000U;
        regs[0x11DU] = 0x1F040000U >> 3U;
        verifyPartial(Sm3dlPicaDrawStateDirtyGroup::kFramebufferOutput, false,
                      "partial kFramebufferOutput");

        regs[0x203U] = 0x0200U;
        regs[0x228U] = 48U;
        regs[0x229U] = 0U;
        verifyPartial(Sm3dlPicaDrawStateDirtyGroup::kVertexInput, true,
                      "partial kVertexInput");

        // Page-17-only mutation (loader 9 word 2, loader 10, index, count, GS, offset).
        regs[0x220U] = (16U << 16U) | (2U << 28U);
        regs[0x221U] = 0x0500U;
        regs[0x222U] = 0x00000010U;
        regs[0x223U] = (20U << 16U) | (1U << 28U);
        regs[0x227U] = 0x00000C00U;
        regs[0x228U] = 72U;
        regs[0x229U] = 2U;
        regs[0x22AU] = 9U;
        verifyPartial(Sm3dlPicaDrawStateDirtyGroup::kVertexPage17, false,
                      "partial kVertexPage17 only");

        // Page-16 base-address change must also refresh page-17 loader/index addresses.
        regs[0x200U] = 0x20100000U >> 3U;
        verifyPartial(Sm3dlPicaDrawStateDirtyGroup::kVertexPage16, true,
                      "partial kVertexPage16 base propagation");

        regs[0x25EU] = 2U << 8U;
        verifyPartial(Sm3dlPicaDrawStateDirtyGroup::kTopology, true,
                      "partial kTopology");

        regs[0x2BAU] = 0x44U;
        regs[0x2BDU] = 0x001FU;
        verifyPartial(Sm3dlPicaDrawStateDirtyGroup::kShaderInterface, true,
                      "partial kShaderInterface");

        // Zero dirty groups still updates Indexed without altering other fields.
        verifyPartial(0U, false, "partial zero groups indexed toggle");

        // Validation error must match full decode and leave cached state intact.
        const Sm3dlPicaDecodedDrawState savedBeforeError = flatInc;
        auto badRegs = regs;
        badRegs[0x040U] = 3U; // invalid cull mode
        std::string errFull, errPartial;
        Require(!DecodeSm3dlPicaDrawState(badRegs, false, fullRef, &errFull),
                "expected invalid cull mode error");
        Require(!DecodeSm3dlPicaDrawStatePartial(
                    badRegs, false, Sm3dlPicaDrawStateDirtyGroup::kViewportScissor,
                    flatInc, &errPartial),
                "expected partial invalid cull mode error");
        Require(errFull == errPartial, "partial error message mismatch");
        Require(SameDrawState(flatInc, savedBeforeError),
                "failed partial decode mutated state");
    }

    // 3. SIMD DecodePackedFloat24Words equivalence via frontend vertex uniform
    //    command stream across all special bit patterns and 4,096 mixed lanes.
    {
        auto refFloat24Bits = [](uint32_t raw) -> uint32_t {
            const uint32_t body = raw & 0x7FFFFFU;
            const uint32_t sign = (raw & 0x800000U) << 8U;
            const uint32_t bias = body >= 0x7F0000U ? 0x40000000U : 0x20000000U;
            return body == 0U ? sign : (sign | ((body << 7U) + bias));
        };
        std::vector<uint32_t> patterns{
            0x000000U, 0x800000U, // +0, -0
            0x000001U, 0x00FFFFU, 0x800001U, 0x80FFFFU, // subnormal range
            0x010000U, 0x3F0000U, 0x3F8000U, 0x400000U, // small / 1.0 / 2.0
            0x7EFFFFU, 0xFEFFFFU, // max finite
            0x7F0000U, 0xFF0000U, // +inf, -inf
            0x7F0001U, 0x7FFFFFU, 0xFF0001U, 0xFFFFFFU, // NaNs
        };
        uint32_t rng = 0x13579BDFU;
        while (patterns.size() < 4096U) {
            rng ^= rng << 13U;
            rng ^= rng >> 17U;
            rng ^= rng << 5U;
            patterns.push_back(rng & 0xFFFFFFU);
        }

        struct FloatUniformCaptureSink final : Sm3dlPicaPacketSink {
            std::array<std::array<float, 4>, 96> LastFloats{};
            bool SubmitHardwareRegisterWrite(
                const Sm3dlPicaHardwareRegisterWrite&,
                std::string*) override {
                return true;
            }
            bool SubmitDrawPacket(const Sm3dlPicaDrawPacket& packet,
                                  std::string*) override {
                for (size_t r = 0; r < 96U; ++r) {
                    LastFloats[r] = packet.VertexShader.FloatUniforms[r];
                }
                return true;
            }
        } sink;

        Sm3dlNativePicaFrontend frontend(&sink);
        frontend.SetDiagnosticHistoryEnabled(false);
        std::string err;
        for (size_t base = 0; base < patterns.size(); base += 64U * 4U) {
            const size_t vectors =
                std::min<size_t>(64U, (patterns.size() - base) / 4U);
            std::vector<uint32_t> cmd;
            cmd.reserve(2U + 2U + vectors * 3U + 4U);
            // Set vertex float uniform index to 0 (float24 mode: bit 31 = 0).
            cmd.push_back(0x00000000U);
            cmd.push_back(0x000F02C0U);
            // Burst-write 3*vectors words to 0x2C1 (grouped, extra = 3*vectors - 1).
            const uint32_t totalWords = static_cast<uint32_t>(vectors * 3U);
            auto packWords = [&](size_t vecIdx) {
                const size_t idx = base + vecIdx * 4U;
                const uint32_t f0 = patterns[idx];
                const uint32_t f1 = patterns[idx + 1U];
                const uint32_t f2 = patterns[idx + 2U];
                const uint32_t f3 = patterns[idx + 3U];
                return std::array<uint32_t, 3>{
                    (f3 << 8U) | (f2 >> 16U),
                    ((f2 & 0xFFFFU) << 16U) | (f1 >> 8U),
                    ((f1 & 0xFFU) << 24U) | f0,
                };
            };
            const auto first = packWords(0U);
            cmd.push_back(first[0]);
            cmd.push_back(((totalWords - 1U) << 20U) | 0x000F02C1U);
            cmd.push_back(first[1]);
            cmd.push_back(first[2]);
            for (size_t v = 1U; v < vectors; ++v) {
                const auto w = packWords(v);
                cmd.push_back(w[0]);
                cmd.push_back(w[1]);
                cmd.push_back(w[2]);
            }
            if ((cmd.size() & 1U) != 0U) cmd.push_back(0U);
            // Trigger draw to flush uniforms to sink.
            cmd.push_back(1U);
            cmd.push_back(0x000F022EU);
            Sm3dlGspCommandPacket pkt{};
            pkt.Control = static_cast<uint32_t>(Sm3dlGspCommandId::SubmitCommandList);
            pkt.Parameters[0] = 0x20000000U;
            pkt.Parameters[1] = static_cast<uint32_t>(cmd.size() * sizeof(uint32_t));
            Require(frontend.SubmitGspCommand(pkt, cmd, &err), err);
            for (size_t v = 0; v < vectors; ++v) {
                const size_t idx = base + v * 4U;
                const auto& got = sink.LastFloats[v];
                const std::array<uint32_t, 4> expected{
                    refFloat24Bits(patterns[idx]),
                    refFloat24Bits(patterns[idx + 1U]),
                    refFloat24Bits(patterns[idx + 2U]),
                    refFloat24Bits(patterns[idx + 3U]),
                };
                for (size_t lane = 0; lane < 4U; ++lane) {
                    const uint32_t gotBits = std::bit_cast<uint32_t>(got[lane]);
                    Require(gotBits == expected[lane],
                            "SIMD DecodePackedFloat24Words bit mismatch");
                }
            }
        }
    }

    // 4. Submission queue incremental decode cache across pooled-slab single-page
    //    mutations, identical-page Indexed toggles, error recovery, and RestoreState.
    {
        NativeA32Memory mem;
        std::string err;
        constexpr uint32_t kGuest = 0x14000000U;
        constexpr uint32_t kPhys = 0x20000000U;
        constexpr size_t kSize = 0x100000U;
        Require(mem.MapRegion({"fcram", kGuest, kSize, true, false}, &err), err);
        std::array<float, 12> verts{0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0};
        Require(mem.WriteBytes(kGuest + 0x1000U,
                               {reinterpret_cast<const uint8_t*>(verts.data()),
                                sizeof(verts)}),
                "write verts");
        const std::array<uint8_t, 6> idx{0, 1, 2, 1, 2, 3};
        Require(mem.WriteBytes(kGuest + 0x2000U, idx), "write idx");
        std::vector<uint8_t> texBytes(64U * 64U * 4U, 0x5AU);
        Require(mem.WriteBytes(kGuest + 0x10000U, texBytes), "write tex");

        Sm3dlPicaPhysicalMemoryView view(
            mem, {Sm3dlPicaPhysicalMemoryRegion{kPhys, kGuest, kSize}});
        Sm3dlNativePicaSubmissionQueue queue(view, true);
        Sm3dlNativePicaFrontend fe(&queue);
        fe.SetDiagnosticHistoryEnabled(false);
        fe.SetInPlaceDrawPackets(true);

        auto appendReg = [](std::vector<uint32_t>& w, uint16_t reg, uint32_t val) {
            w.push_back(val);
            w.push_back(0x000F0000U | reg);
        };
        auto submitCmd = [&](const std::vector<uint32_t>& words) -> bool {
            Sm3dlGspCommandPacket pkt{};
            pkt.Control = static_cast<uint32_t>(Sm3dlGspCommandId::SubmitCommandList);
            pkt.Parameters[0] = kPhys;
            pkt.Parameters[1] = static_cast<uint32_t>(words.size() * sizeof(uint32_t));
            std::string e;
            return fe.SubmitGspCommand(pkt, words, &e);
        };

        std::vector<uint32_t> init;
        appendReg(init, 0x040U, 1U);
        appendReg(init, 0x068U, (2U << 16U) | 4U);
        appendReg(init, 0x080U, 0x0001U);
        appendReg(init, 0x082U, (64U << 16U) | 64U);
        appendReg(init, 0x085U, (kPhys + 0x10000U) >> 3U);
        appendReg(init, 0x08EU, 0U);
        appendReg(init, 0x116U, 3U);
        appendReg(init, 0x117U, 0U);
        appendReg(init, 0x11CU, (kPhys + 0x40000U) >> 3U);
        appendReg(init, 0x11DU, (kPhys + 0x20000U) >> 3U);
        appendReg(init, 0x11EU, (15U << 12U) | 16U);
        appendReg(init, 0x200U, kPhys >> 3U);
        appendReg(init, 0x201U, 0x0000000AU);
        appendReg(init, 0x202U, 0U);
        appendReg(init, 0x203U, 0x1000U);
        appendReg(init, 0x204U, 0U);
        appendReg(init, 0x205U, (12U << 16U) | (1U << 28U));
        appendReg(init, 0x227U, 0x2000U);
        appendReg(init, 0x228U, 3U);
        appendReg(init, 0x22EU, 1U); // draw arrays (non-indexed)
        appendReg(init, 0x22FU, 1U); // identical pages, indexed=true
        appendReg(init, 0x040U, 2U); // single-page vp/scissor mutation
        appendReg(init, 0x22FU, 1U);
        appendReg(init, 0x25EU, 1U << 8U); // topology-only mutation
        appendReg(init, 0x22EU, 1U);
        Require(submitCmd(init), "submit incremental draw sequence");

        // Trigger a failing draw (bad cull mode), then restore valid cull mode.
        std::vector<uint32_t> badDraw;
        appendReg(badDraw, 0x040U, 3U);
        appendReg(badDraw, 0x22EU, 1U);
        Require(!submitCmd(badDraw), "expected bad cull draw to fail");
        std::vector<uint32_t> recover;
        appendReg(recover, 0x040U, 0U);
        appendReg(recover, 0x22FU, 1U);
        Require(submitCmd(recover), "expected draw after failure to recover");

        auto batch = queue.TakePendingBatch();
        Require(batch.Draws.size() == 5U, "expected 5 successful draws");
        for (const auto& draw : batch.Draws) {
            Sm3dlPicaDecodedDrawState refState{};
            Require(DecodeSm3dlPicaDrawState(draw.Packet, refState, &err), err);
            Require(SameDrawState(draw.State, refState),
                    "submission incremental draw state diverged from full decode");
        }
        Require(!batch.Draws[0].State.VertexInput.Indexed &&
                    batch.Draws[1].State.VertexInput.Indexed,
                "identical-page draw must still update Indexed flag");
        Require(batch.Draws[4].State.CullMode == Sm3dlPicaCullMode::KeepAll,
                "recovered draw cull mode mismatch");

        // Save/Restore must invalidate cached decoded state cleanly.
        const auto saved = queue.CaptureState();
        Require(queue.RestoreState(saved, &err), err);
        std::vector<uint32_t> postRestore;
        appendReg(postRestore, 0x22EU, 1U);
        Require(submitCmd(postRestore), "post-restore draw");
        auto postBatch = queue.TakePendingBatch();
        Require(postBatch.Draws.size() == 1U, "expected 1 post-restore draw");
        Sm3dlPicaDecodedDrawState postRef{};
        Require(DecodeSm3dlPicaDrawState(postBatch.Draws[0].Packet, postRef, &err), err);
        Require(SameDrawState(postBatch.Draws[0].State, postRef),
                "post-restore draw state mismatch");
    }
}

void TestSmallResourceVectorAndOverrideMaskEquivalence() {
    // 1. Sm3dlPicaSmallVector inline/heap lifetime, copy, move, erase, and spill.
    {
        static int sLiveTracked = 0;
        struct Tracked {
            int Value = 0;
            bool Alive = false;
            Tracked() noexcept : Value(0), Alive(true) { ++sLiveTracked; }
            explicit Tracked(int v) noexcept : Value(v), Alive(true) { ++sLiveTracked; }
            Tracked(const Tracked& o) : Value(o.Value), Alive(true) { ++sLiveTracked; }
            Tracked(Tracked&& o) noexcept : Value(o.Value), Alive(true) {
                o.Value = -1;
                ++sLiveTracked;
            }
            Tracked& operator=(const Tracked& o) {
                Value = o.Value;
                return *this;
            }
            Tracked& operator=(Tracked&& o) noexcept {
                if (this != &o) {
                    Value = o.Value;
                    o.Value = -1;
                }
                return *this;
            }
            ~Tracked() noexcept {
                if (Alive) {
                    Alive = false;
                    --sLiveTracked;
                }
            }
        };
        static_assert(std::is_nothrow_move_constructible_v<Tracked>);
        static_assert(std::is_nothrow_move_assignable_v<Tracked>);
        {
            Sm3dlPicaSmallVector<Tracked, 5> v;
            Require(v.empty() && v.size() == 0U && v.capacity() == 5U,
                    "small vector initial state");
            for (int i = 0; i < 5; ++i) v.emplace_back(10 + i);
            Require(v.size() == 5U && v.capacity() == 5U && v.front().Value == 10 &&
                        v.back().Value == 14,
                    "small vector inline fill");
            // Copy inline -> inline.
            Sm3dlPicaSmallVector<Tracked, 5> copyInline(v);
            Require(copyInline.size() == 5U && copyInline.capacity() == 5U &&
                        copyInline[3].Value == 13,
                    "small vector inline copy");
            // Spill to heap (> 5).
            v.emplace_back(15);
            v.push_back(Tracked(16));
            const Tracked seventeen(17);
            v.push_back(seventeen);
            Require(v.size() == 8U && v.capacity() >= 8U && v[7].Value == 17,
                    "small vector heap spill");
            // Copy heap -> heap, self-copy, inline <- heap, heap <- inline.
            Sm3dlPicaSmallVector<Tracked, 5> copyHeap(v);
            Require(copyHeap.size() == 8U && copyHeap[6].Value == 16,
                    "small vector heap copy ctor");
            const auto& selfRef = copyHeap;
            copyHeap = selfRef;
            Require(copyHeap.size() == 8U && copyHeap[0].Value == 10,
                    "small vector self copy assign");
            copyInline = copyHeap;
            Require(copyInline.size() == 8U && copyInline[7].Value == 17,
                    "small vector inline = heap copy assign");
            Sm3dlPicaSmallVector<Tracked, 5> smallSrc;
            smallSrc.emplace_back(99);
            copyInline = smallSrc;
            Require(copyInline.size() == 1U && copyInline[0].Value == 99,
                    "small vector heap = inline copy assign");
            // Move constructors and move assignments across inline & heap.
            Sm3dlPicaSmallVector<Tracked, 5> movedHeap(std::move(copyHeap));
            Require(movedHeap.size() == 8U && movedHeap[5].Value == 15 &&
                        copyHeap.empty(),
                    "small vector heap move ctor");
            Sm3dlPicaSmallVector<Tracked, 5> movedInline(std::move(smallSrc));
            Require(movedInline.size() == 1U && movedInline[0].Value == 99 &&
                        smallSrc.empty(),
                    "small vector inline move ctor");
            movedInline = std::move(movedHeap);
            Require(movedInline.size() == 8U && movedInline[2].Value == 12 &&
                        movedHeap.empty(),
                    "small vector inline = heap move assign");
            Sm3dlPicaSmallVector<Tracked, 5> smallDst;
            smallDst.emplace_back(77);
            movedInline = std::move(smallDst);
            Require(movedInline.size() == 1U && movedInline[0].Value == 77 &&
                        smallDst.empty(),
                    "small vector heap = inline move assign");
            // Erase (const_iterator and iterator), pop_back, clear, reserve.
            v.erase(static_cast<const Sm3dlPicaSmallVector<Tracked, 5>&>(v).begin() + 2);
            Require(v.size() == 7U && v[2].Value == 13 && v.back().Value == 17,
                    "small vector erase middle");
            v.pop_back();
            Require(v.size() == 6U && v.back().Value == 16,
                    "small vector pop_back");
            v.clear();
            Require(v.empty(), "small vector clear");
            v.reserve(20U);
            Require(v.capacity() >= 20U, "small vector reserve");
            v.emplace_back(42);
            Require(v.size() == 1U && v[0].Value == 42, "small vector post-clear emplace");
        }
        Require(sLiveTracked == 0, "small vector leaked or double-destroyed Tracked instances");
    }

    // 2. Submission queue one-shot override mask (all 8 overrides, rejection
    //    consumption, RestoreState clearing, and >5 resources heap spill).
    {
        NativeA32Memory mem;
        std::string err;
        constexpr uint32_t kGuest = 0x14000000U;
        constexpr uint32_t kPhys = 0x20000000U;
        constexpr size_t kSize = 0x100000U;
        Require(mem.MapRegion({"fcram", kGuest, kSize, true, false}, &err), err);
        std::array<float, 16> verts{};
        Require(mem.WriteBytes(kGuest + 0x1000U,
                               {reinterpret_cast<const uint8_t*>(verts.data()),
                                sizeof(verts)}),
                "write verts");
        const std::array<uint8_t, 6> idx{0, 1, 2, 0, 1, 2};
        Require(mem.WriteBytes(kGuest + 0x2000U, idx), "write idx");
        std::vector<uint8_t> texBytes(8U * 8U * 4U, 0x3CU);
        Require(mem.WriteBytes(kGuest + 0x10000U, texBytes), "write tex0");
        Require(mem.WriteBytes(kGuest + 0x11000U, texBytes), "write tex1");
        Require(mem.WriteBytes(kGuest + 0x12000U, texBytes), "write tex2");

        Sm3dlPicaPhysicalMemoryView view(
            mem, {Sm3dlPicaPhysicalMemoryRegion{kPhys, kGuest, kSize}});
        Sm3dlNativePicaSubmissionQueue queue(view, true);
        Sm3dlNativePicaFrontend fe(&queue);
        fe.SetDiagnosticHistoryEnabled(false);
        fe.SetInPlaceDrawPackets(true);

        auto appendReg = [](std::vector<uint32_t>& w, uint16_t reg, uint32_t val) {
            w.push_back(val);
            w.push_back(0x000F0000U | reg);
        };
        auto submitCmd = [&](const std::vector<uint32_t>& words) -> bool {
            Sm3dlGspCommandPacket pkt{};
            pkt.Control = static_cast<uint32_t>(Sm3dlGspCommandId::SubmitCommandList);
            pkt.Parameters[0] = kPhys;
            pkt.Parameters[1] = static_cast<uint32_t>(words.size() * sizeof(uint32_t));
            std::string e;
            return fe.SubmitGspCommand(pkt, words, &e);
        };

        // Configure 4 active vertex loaders + 3 enabled textures + indexed draw = 8 resources (> 5).
        std::vector<uint32_t> setup;
        appendReg(setup, 0x040U, 0U);
        appendReg(setup, 0x068U, (10U << 16U) | 10U);
        appendReg(setup, 0x080U, 0x0007U); // enable tex 0, 1, 2
        appendReg(setup, 0x082U, (8U << 16U) | 8U);
        appendReg(setup, 0x085U, (kPhys + 0x10000U) >> 3U);
        appendReg(setup, 0x08EU, 0U);
        appendReg(setup, 0x092U, (8U << 16U) | 8U);
        appendReg(setup, 0x095U, (kPhys + 0x11000U) >> 3U);
        appendReg(setup, 0x096U, 0U);
        appendReg(setup, 0x09AU, (8U << 16U) | 8U);
        appendReg(setup, 0x09DU, (kPhys + 0x12000U) >> 3U);
        appendReg(setup, 0x09EU, 0U);
        appendReg(setup, 0x116U, 3U);
        appendReg(setup, 0x117U, 0U);
        appendReg(setup, 0x11CU, (kPhys + 0x40000U) >> 3U);
        appendReg(setup, 0x11DU, (kPhys + 0x20000U) >> 3U);
        appendReg(setup, 0x11EU, (31U << 12U) | 32U);
        appendReg(setup, 0x200U, kPhys >> 3U);
        appendReg(setup, 0x201U, 0x0000000AU);
        appendReg(setup, 0x202U, 0U);
        for (uint16_t loader = 0U; loader < 4U; ++loader) {
            const uint16_t base = static_cast<uint16_t>(0x203U + loader * 3U);
            appendReg(setup, base, 0x1000U + loader * 4U);
            appendReg(setup, static_cast<uint16_t>(base + 1U), 0U);
            appendReg(setup, static_cast<uint16_t>(base + 2U), (12U << 16U) | (1U << 28U));
        }
        appendReg(setup, 0x227U, 0x2000U);
        appendReg(setup, 0x228U, 3U);
        // Upload float32 uniform rows 0..7 = 1.0F.
        appendReg(setup, 0x2C0U, 0x80000000U);
        for (int i = 0; i < 32; ++i) appendReg(setup, 0x2C1U, 0x3F800000U);
        Require(submitCmd(setup), "setup >5 resource state");

        std::vector<uint32_t> drawOne;
        appendReg(drawOne, 0x22FU, 1U);

        // Draw 0: all overrides set -> must apply to Draw 0 only and spill Resources to 8 entries.
        Sm3dlPicaViewportState vp{};
        vp.CornerX = 12;
        vp.CornerY = 14;
        vp.HalfWidth = 80.0F;
        vp.HalfHeight = 60.0F;
        vp.WidePlacement = 2U;
        vp.WideCanvasShift = 9.0F;
        queue.SetNextDrawViewport(vp);
        Sm3dlPicaScissorState srcClip{};
        srcClip.Mode = Sm3dlPicaScissorMode::Include;
        srcClip.X1 = 1; srcClip.Y1 = 2; srcClip.X2 = 20; srcClip.Y2 = 22;
        Sm3dlPicaScissorState dstClip{};
        dstClip.Mode = Sm3dlPicaScissorMode::Include;
        dstClip.X1 = 3; dstClip.Y1 = 4; dstClip.X2 = 25; dstClip.Y2 = 26;
        queue.SetNextDrawSourceClip(srcClip);
        queue.SetNextDrawTargetClip(dstClip);
        queue.SetNextDrawWidescreen(1U, -5.0F);
        Sm3dlPicaFlatRowFacts flat{};
        flat.Known = true;
        flat.PositionOnly = {0x3ULL, 0ULL};
        queue.SetNextDrawFlatRows(flat);
        std::array<std::array<float, 4>, 7> addRows{};
        addRows[0] = {1.0F, 2.0F, 3.0F, 4.0F};
        queue.AddToNextDrawVertexUniformRows(0U, addRows);
        queue.ScaleNextDrawVertexUniformRow(0U, 2.0F);
        std::array<std::array<uint64_t, 2>, 4> compMask{};
        compMask[0][0] = 1ULL << 7U;
        queue.ScaleNextDrawVertexUniformComponents(compMask, 0.5F);
        Require(submitCmd(drawOne), "submit overridden draw");

        // Draw 1: no overrides -> must have zero leaked overrides.
        Require(submitCmd(drawOne), "submit clean draw after overrides");

        // Draw 2: Viewport override with non-zero WidePlacement WITHOUT SetNextDrawWidescreen
        //         -> WidePlacement/WideCanvasShift must be zeroed.
        queue.SetNextDrawViewport(vp);
        Require(submitCmd(drawOne), "submit viewport-only draw");

        // Rejected draw with pending overrides must consume all overrides.
        queue.SetNextDrawWidescreen(2U, 7.0F);
        queue.SetNextDrawFlatRows(flat);
        queue.ScaleNextDrawVertexUniformRow(1U, 5.0F);
        std::vector<uint32_t> badDraw;
        appendReg(badDraw, 0x040U, 3U);
        appendReg(badDraw, 0x22FU, 1U);
        Require(!submitCmd(badDraw), "rejected draw must fail");
        std::vector<uint32_t> goodDraw;
        appendReg(goodDraw, 0x040U, 0U);
        appendReg(goodDraw, 0x22FU, 1U);
        Require(submitCmd(goodDraw), "draw after rejected draw");

        auto batch = queue.TakePendingBatch();
        Require(batch.Draws.size() == 4U, "expected 4 draws");
        Require(batch.Draws[0].Resources.size() == 8U &&
                    batch.Draws[0].Resources.capacity() >= 8U,
                "expected 8 resources spilled beyond inline capacity 5");
        Require(batch.Draws[0].State.Viewport.CornerX == 12 &&
                    batch.Draws[0].State.Viewport.WidePlacement == 1U &&
                    batch.Draws[0].State.Viewport.WideCanvasShift == -5.0F &&
                    batch.Draws[0].State.Scissor.X1 == 3 &&
                    batch.Draws[0].State.FlatRows.Known &&
                    batch.Draws[0].State.FlatRows.PositionOnly[0] == 0x3ULL,
                "Draw 0 state overrides mismatch");
        Require(batch.Draws[0].Packet.VertexShader.FloatUniforms[0][0] == 4.0F &&
                    batch.Draws[0].Packet.VertexShader.FloatUniforms[0][3] == 10.0F &&
                    batch.Draws[0].Packet.VertexShader.FloatUniforms[7][0] == 0.5F,
                "Draw 0 uniform overrides mismatch");
        Require(batch.Draws[1].State.Viewport.WidePlacement == 0U &&
                    batch.Draws[1].State.Viewport.WideCanvasShift == 0.0F &&
                    !batch.Draws[1].State.FlatRows.Known &&
                    batch.Draws[1].Packet.VertexShader.FloatUniforms[0][0] == 1.0F &&
                    batch.Draws[1].Packet.VertexShader.FloatUniforms[7][0] == 1.0F,
                "Draw 1 leaked overrides from Draw 0");
        Require(batch.Draws[2].State.Viewport.CornerX == 12 &&
                    batch.Draws[2].State.Viewport.WidePlacement == 0U &&
                    batch.Draws[2].State.Viewport.WideCanvasShift == 0.0F,
                "Viewport override leaked WidePlacement without SetNextDrawWidescreen");
        Require(batch.Draws[3].State.Viewport.WidePlacement == 0U &&
                    !batch.Draws[3].State.FlatRows.Known &&
                    batch.Draws[3].Packet.VertexShader.FloatUniforms[1][0] == 1.0F,
                "Rejected draw failed to consume overrides");

        // RestoreState must clear pending overrides cleanly.
        const auto saved = queue.CaptureState();
        queue.SetNextDrawWidescreen(2U, 3.0F);
        queue.SetNextDrawFlatRows(flat);
        Require(queue.RestoreState(saved, &err), err);
        Require(submitCmd(drawOne), "post-restore draw after cleared overrides");
        auto post = queue.TakePendingBatch();
        Require(post.Draws.size() == 1U &&
                    post.Draws[0].State.Viewport.WidePlacement == 0U &&
                    !post.Draws[0].State.FlatRows.Known,
                "RestoreState failed to clear pending overrides");

        // TransformNextDrawProjectionRows: row0' = row0*s0 + pitch*row3, row1' = row1*s1,
        // row2 & row3 unchanged, and cleared cleanly before the following draw.
        queue.TransformNextDrawProjectionRows(0U, 0.8F, -0.2F, 0.75F);
        Require(submitCmd(drawOne), "submit projection-transformed draw");
        Require(submitCmd(drawOne), "submit clean draw after projection transform");
        auto projBatch = queue.TakePendingBatch();
        Require(projBatch.Draws.size() == 2U, "expected 2 projection-test draws");
        const auto& fu0 = projBatch.Draws[0].Packet.VertexShader.FloatUniforms;
        const auto& fu1 = projBatch.Draws[1].Packet.VertexShader.FloatUniforms;
        // Original rows 0..3 are all 1.0F in this test fixture:
        // row0' = 1.0*0.8 + (-0.2)*1.0 = 0.6F; row1' = 1.0*0.75 = 0.75F; row2/row3 = 1.0F.
        Require(std::abs(fu0[0][0] - 0.6F) < 1.0e-5F &&
                    std::abs(fu0[0][3] - 0.6F) < 1.0e-5F &&
                    std::abs(fu0[1][0] - 0.75F) < 1.0e-5F &&
                    fu0[2][0] == 1.0F && fu0[3][0] == 1.0F,
                "TransformNextDrawProjectionRows produced wrong uniform rows");
        Require(fu1[0][0] == 1.0F && fu1[1][0] == 1.0F,
                "TransformNextDrawProjectionRows leaked to subsequent draw");
    }
}

void TestDrawPacketCompactCowAndFrontendFastPath() {
    static_assert(sizeof(Sm3dlPicaDrawPacket) <= 448U,
                  "Sm3dlPicaDrawPacket regressed above compact COW footprint");

    // 1. Sm3dlPicaSharedLightBinding: default, custom, COW isolation, TakeOrCopy.
    {
        Sm3dlPicaSharedLightBinding empty;
        Require(!empty.HasValue() && empty.IsDefault(),
                "default shared light binding should be null and default");

        Fast::Renderer3ds::PicaNativeLightBinding defaultVal{};
        empty = defaultVal;
        Require(!empty.HasValue() && empty.IsDefault(),
                "assigning default light binding must keep null storage");

        Fast::Renderer3ds::PicaNativeLightBinding custom{};
        custom.Sources[0].Kind =
            Fast::Renderer3ds::PicaNativeLightSource::Type::Directional;
        custom.Sources[0].SourceIdentity = 99U;
        custom.WorldToView = std::array<float, 16>{
            1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F,
            0.0F, 0.0F, 1.0F, 0.0F, 3.0F, 4.0F, 5.0F, 1.0F};

        Sm3dlPicaSharedLightBinding shared(custom);
        Require(shared.HasValue() && !shared.IsDefault() && shared == custom,
                "custom shared light binding mismatch");
        Sm3dlPicaSharedLightBinding copy = shared;
        Require(copy == shared && !copy.IsDefault(),
                "copied shared light binding mismatch");

        // Mutating copy detaches cleanly without affecting original.
        copy.Mutable().Sources[0].SourceIdentity = 123U;
        Require(shared.Value().Sources[0].SourceIdentity == 99U &&
                    copy.Value().Sources[0].SourceIdentity == 123U,
                "shared light binding COW isolation failed");

        // Mutating back to default makes IsDefault() return true again.
        copy.Mutable() = {};
        Require(copy.IsDefault(),
                "mutated-to-default shared light binding must report IsDefault()");

        // TakeOrCopy on shared storage copies; on unique storage moves and resets.
        Sm3dlPicaSharedLightBinding alias = shared;
        const auto copiedOut = alias.TakeOrCopy();
        Require(copiedOut == custom && alias.HasValue() && shared == custom,
                "TakeOrCopy on shared storage mutated owner");
        alias.Reset();
        const auto movedOut = shared.TakeOrCopy();
        Require(movedOut == custom && !shared.HasValue() && shared.IsDefault(),
                "TakeOrCopy on unique storage did not move and reset");
    }

    // 2. GeometryShader mirrored vs custom COW isolation on Sm3dlPicaDrawPacket.
    {
        Sm3dlPicaDrawPacket pkt;
        Require(!pkt.GeometryShaderMirrorsVertex() &&
                    pkt.GeometryShaderView().ProgramWordCount == 0U,
                "default packet should have empty non-mirrored geometry shader");
        pkt.VertexShader.ProgramWordCount = 4U;
        pkt.VertexShader.Program[0] = 0x11223344U;
        Require(pkt.GeometryShaderView().ProgramWordCount == 0U,
                "mutating VertexShader on default packet must not mutate empty GeometryShader");
        pkt.SetGeometryShader(pkt.VertexShader);
        Require(pkt.GeometryShaderMirrorsVertex() &&
                    pkt.GeometryShaderView().ProgramWordCount == 4U &&
                    pkt.GeometryShaderView().Program[0] == 0x11223344U,
                "SetGeometryShader(VertexShader) did not mirror");

        Sm3dlPicaDrawPacket copy = pkt;
        copy.MutableGeometryShader().Program[0] = 0xAABBCCDDU;
        Require(!copy.GeometryShaderMirrorsVertex() &&
                    copy.GeometryShaderView().Program[0] == 0xAABBCCDDU &&
                    pkt.GeometryShaderMirrorsVertex() &&
                    pkt.GeometryShaderView().Program[0] == 0x11223344U,
                "GeometryShader COW detach broke isolation");
    }

    // 3. Frontend fast vs diagnostic-slow equivalence with multi-draw composition
    //    spans (light binding caching), repeated/mutated default attributes,
    //    and clean + already-dirty float24 uniform page uploads (incl. -0, inf, nan).
    {
        struct CollectorSink final : Sm3dlPicaPacketSink {
            std::vector<Sm3dlPicaDrawPacket> Packets;
            bool SubmitHardwareRegisterWrite(const Sm3dlPicaHardwareRegisterWrite&,
                                             std::string*) override {
                return true;
            }
            bool SubmitDrawPacket(const Sm3dlPicaDrawPacket& packet,
                                  std::string*) override {
                Packets.push_back(packet);
                return true;
            }
            bool SubmitDrawPacketSource(const Sm3dlPicaDrawPacketSource& source,
                                        std::string*) override {
                Packets.emplace_back(source);
                return true;
            }
        };

        CollectorSink fastCol;
        CollectorSink slowCol;
        Sm3dlNativePicaFrontend fastFe(&fastCol);
        Sm3dlNativePicaFrontend slowFe(&slowCol);
        fastFe.SetDiagnosticHistoryEnabled(false);
        fastFe.SetInPlaceDrawPackets(true);
        slowFe.SetDiagnosticHistoryEnabled(true);
        slowFe.SetInPlaceDrawPackets(false);

        const uint32_t kListAddr = 0x14004000U;
        std::vector<uint32_t> words;
        const auto appendWord = [&](uint32_t val, uint32_t hdr) {
            words.push_back(val);
            words.push_back(hdr);
        };
        const auto appendDefaultAttr = [&](uint32_t idx, uint32_t w0, uint32_t w1,
                                           uint32_t w2) {
            // Grouped 4-word write to 0x232..0x235 (extra=3, mask=0xF, grouped=1).
            words.push_back(idx);
            words.push_back(0x803F0232U);
            words.push_back(w0);
            words.push_back(w1);
            words.push_back(w2);
            if ((words.size() & 1U) != 0U) words.push_back(0U);
        };
        const auto appendFloat24Burst = [&](uint32_t startRow,
                                            const std::vector<uint32_t>& raw) {
            appendWord(startRow, 0x000F02C0U); // float24 mode, uniform index
            // Ungrouped write to 0x2C1 with extra = raw.size() - 1.
            words.push_back(raw[0]);
            words.push_back((static_cast<uint32_t>(raw.size() - 1U) << 20U) |
                            0x000F02C1U);
            for (size_t i = 1; i < raw.size(); ++i) words.push_back(raw[i]);
            if ((words.size() & 1U) != 0U) words.push_back(0U);
        };

        // Pure-store burst + masked store + grouped pure-store run.
        appendWord(0x11111111U, 0x000F0040U);
        appendWord(0x22222222U, 0x000F0041U);
        appendWord(0x00AA00BBU, 0x00050041U); // partial mask
        words.push_back(0x01020304U);
        words.push_back(0x802F0050U); // grouped pure-store 0x50..0x52
        words.push_back(0x05060708U);
        words.push_back(0x090A0B0CU);

        // Default attr 2 = (1, 0, -0, 1) and float24 rows spanning 2 pages
        // (including 0, -0, normal, inf, nan) written twice so second write hits
        // already-dirty pages.
        appendDefaultAttr(2U, 0x3F00003FU, 0x00008000U, 0x0000003FU);
        const std::vector<uint32_t> f24A{
            0x3F000080U, 0x00007F00U, 0x007F8001U, // row 0: nan/inf/-0/normal
            0x00000000U, 0x00000000U, 0x00000000U, // row 1: all +0
            0x80000080U, 0x00008000U, 0x00800000U, // row 2: all -0
            0x4000003FU, 0x80003F00U, 0x003F0000U, // row 3: mixed normals
            0x3F000040U, 0x00003F80U, 0x00BF0000U, // row 4: next page
            0x7F0000FFU, 0x00007F00U, 0x00000000U, // row 5: inf/-inf/0
        };
        appendFloat24Burst(0U, f24A);

        const uint32_t draw0Begin = kListAddr + static_cast<uint32_t>(words.size() * 4U);
        appendWord(1U, 0x000F022EU); // draw 0 (span 0, custom light A)
        // Re-upload identical default attr 2 -> should reuse DefaultAttributes snapshot!
        appendDefaultAttr(2U, 0x3F00003FU, 0x00008000U, 0x0000003FU);
        // Overwrite rows 0..5 again while pages are clean after draw 0, then overwrite
        // row 1..3 on already-dirty page 0.
        const std::vector<uint32_t> f24B{
            0x4100003FU, 0x00003F00U, 0x003F0000U,
            0x42000040U, 0x00004000U, 0x00400000U,
            0x80000000U, 0x00000000U, 0x00000000U,
        };
        appendFloat24Burst(0U, f24B);
        appendFloat24Burst(1U, f24B); // page 0 already dirty -> unconditional path!
        appendWord(1U, 0x000F022EU); // draw 1 (span 0, same custom light A)
        const uint32_t draw0End = kListAddr + static_cast<uint32_t>(words.size() * 4U);

        // Mutate default attr 2 -> must detach snapshot for draw 2.
        const uint32_t draw2Begin = draw0End;
        appendDefaultAttr(2U, 0x40000040U, 0x00004000U, 0x00400000U);
        appendWord(1U, 0x000F022FU); // draw 2 (span 1, default light)
        const uint32_t draw2End = kListAddr + static_cast<uint32_t>(words.size() * 4U);

        const uint32_t draw3Begin = draw2End;
        appendWord(1U, 0x000F022EU); // draw 3 (span 2, custom light B)
        const uint32_t draw3End = kListAddr + static_cast<uint32_t>(words.size() * 4U);

        std::vector<Sm3dlPicaCommandListCompositionSpan> spans;
        Sm3dlPicaCommandListCompositionSpan s0{
            draw0Begin, draw0End,
            {Sm3dlPicaCompositionLayer::OpaqueWorld,
             Sm3dlPicaCompositionProvenance::NativeCmbDrawPass, 0x100U, 1U}};
        s0.LightBinding.Sources[0].Kind =
            Fast::Renderer3ds::PicaNativeLightSource::Type::Directional;
        s0.LightBinding.Sources[0].SourceIdentity = 7U;
        Sm3dlPicaCommandListCompositionSpan s1{
            draw2Begin, draw2End,
            {Sm3dlPicaCompositionLayer::OpaqueWorld,
             Sm3dlPicaCompositionProvenance::NativeCmbDrawPass, 0x200U, 2U}};
        // s1.LightBinding stays default.
        Sm3dlPicaCommandListCompositionSpan s2{
            draw3Begin, draw3End,
            {Sm3dlPicaCompositionLayer::OpaqueWorld,
             Sm3dlPicaCompositionProvenance::NativeCmbDrawPass, 0x300U, 3U}};
        s2.LightBinding.Sources[1].Kind =
            Fast::Renderer3ds::PicaNativeLightSource::Type::Point;
        s2.LightBinding.Sources[1].SourceIdentity = 19U;
        spans.push_back(s0);
        spans.push_back(s1);
        spans.push_back(s2);

        Sm3dlGspCommandPacket cmd{};
        cmd.Control = static_cast<uint32_t>(Sm3dlGspCommandId::SubmitCommandList);
        cmd.Parameters[0] = kListAddr;
        cmd.Parameters[1] = static_cast<uint32_t>(words.size() * 4U);

        std::string err;
        fastFe.SetNextCommandListCompositionSpans(kListAddr, cmd.Parameters[1], spans);
        slowFe.SetNextCommandListCompositionSpans(kListAddr, cmd.Parameters[1], spans);
        Require(fastFe.SubmitGspCommand(cmd, words, &err), err);
        Require(slowFe.SubmitGspCommand(cmd, words, &err), err);

        Require(fastCol.Packets.size() == 4U && slowCol.Packets.size() == 4U,
                "expected 4 draws from fast and slow frontend paths");
        for (size_t i = 0; i < 4U; ++i) {
            const auto& f = fastCol.Packets[i];
            const auto& s = slowCol.Packets[i];
            Require(f.Registers.BitEquals(s.Registers),
                    "compact frontend fast vs slow Registers mismatch");
            Require(f.VertexShader.FloatUniforms.BitEquals(s.VertexShader.FloatUniforms),
                    "compact frontend fast vs slow FloatUniforms mismatch");
            Require(f.GeometryShaderView().FloatUniforms.BitEquals(
                        s.GeometryShaderView().FloatUniforms),
                    "compact frontend fast vs slow GeometryShader mismatch");
            Require(SameBits(f.DefaultAttributes.Values(), s.DefaultAttributes.Values()),
                    "compact frontend fast vs slow DefaultAttributes mismatch");
            Require(f.LightBinding == s.LightBinding,
                    "compact frontend fast vs slow LightBinding mismatch");
            Require(f.GeometryShaderMirrorsVertex(),
                    "mirrored frontend draw should not allocate custom GeometryShader");
        }
        // Draw 0 & Draw 1 had identical default attributes -> shared COW storage.
        Require(fastCol.Packets[0].DefaultAttributes.SameStorage(
                    fastCol.Packets[1].DefaultAttributes),
                "identical default attribute re-upload should reuse COW storage");
        Require(!fastCol.Packets[1].DefaultAttributes.SameStorage(
                    fastCol.Packets[2].DefaultAttributes),
                "mutated default attribute must detach COW storage");
        // Draw 2 had default span light binding -> null storage (HasValue() == false).
        Require(fastCol.Packets[0].LightBinding.HasValue() &&
                    fastCol.Packets[1].LightBinding.HasValue() &&
                    !fastCol.Packets[2].LightBinding.HasValue() &&
                    fastCol.Packets[2].LightBinding.IsDefault() &&
                    fastCol.Packets[3].LightBinding.HasValue() &&
                    fastCol.Packets[3].LightBinding.Value().Sources[1].SourceIdentity == 19U,
                "span light binding caching produced unexpected storage state");
    }
}

} // namespace

int main() {
    TestLightingDecoderEquivalence();
    TestPlansUniformsDeferredAndInterpolation();
    TestFrontendJumpLutProcTexAndDrawState();
    TestPagedStateAndSubmissionEquivalence();
    TestFragmentStructuralCacheAndFloatDecodeEquivalence();
    TestRangeWriteGenerationAndBatchedStampingEquivalence();
    TestSmallTrivialVectorAndPlanFastPathsEquivalence();
    TestIncrementalDrawStateAndFloat24SimdEquivalence();
    TestSmallResourceVectorAndOverrideMaskEquivalence();
    TestDrawPacketCompactCowAndFrontendFastPath();
    std::puts("sm3dl_pica_draw_copy_equivalence_tests: ok");
    return 0;
}
