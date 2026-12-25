#include <cstdlib>
#include "sm3dl_native_pica_vulkan_bridge.h"
#include "starboard_runtime_toggles.h"
#include "starboard_title_identity.h"
#include "sm3dl_native_vertex_binaries.h"

#include "fast/backends/pica_ab_cycle.h"
#include "fast/sm3dl/pica_uniform_layout.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <limits>
#include <memory>

namespace Sm3dlNativeGame {
std::span<const Fast::Renderer3ds::PicaVertexArtifact> NativePicaVertexProgramFamily() {
    return TitleVertexArtifacts();
}
std::span<const Fast::Renderer::PassShaderArtifact> NativePicaTitlePassPrograms() {
    return TitlePassArtifacts();
}
namespace {

std::atomic<uint32_t> gDistanceFogStrengthPercent{100U};

constexpr uint64_t kIdentityFogLutIdentity =
    std::numeric_limits<uint64_t>::max();

const Sm3dlPicaFragmentUniformState::FogLutArray& IdentityFogLut() noexcept {
    static const Sm3dlPicaFragmentUniformState::FogLutArray kIdentity = [] {
        Sm3dlPicaFragmentUniformState::FogLutArray lut{};
        for (auto& entry : lut) {
            entry = {1.0F, 0.0F};
        }
        return lut;
    }();
    return kIdentity;
}

template <typename Destination, typename Source>
Destination SameValueEnum(Source source) {
    return static_cast<Destination>(static_cast<uint8_t>(source));
}

static_assert(offsetof(Sm3dlPicaVertexUniformState, BooleanMask) ==
              Fast::Sm3dl::kPicaPackedVertexBooleanMaskOffset);
static_assert(offsetof(Sm3dlPicaVertexUniformState, FlipViewport) ==
              Fast::Sm3dl::kPicaPackedVertexFlipViewportOffset);
static_assert(offsetof(Sm3dlPicaVertexUniformState, CanonicalizeNormquat) ==
              Fast::Sm3dl::kPicaPackedVertexCanonicalizeNormquatOffset);
static_assert(offsetof(Sm3dlPicaVertexUniformState, PaddingZero) ==
              Fast::Sm3dl::kPicaPackedVertexCanonicalizeNormquatOffset +
                  sizeof(int32_t));
static_assert(offsetof(Sm3dlPicaVertexUniformState, Integers) ==
              Fast::Sm3dl::kPicaPackedVertexIntegerOffset);
static_assert(offsetof(Sm3dlPicaVertexUniformState, Floats) ==
              Fast::Sm3dl::kPicaPackedVertexFloatOffset);
static_assert(sizeof(Sm3dlPicaVertexUniformState) ==
              Fast::Sm3dl::kPicaPackedVertexUniformSize);

static_assert(offsetof(Sm3dlPicaFragmentLightingUniformState, Specular0) == 0U);
static_assert(offsetof(Sm3dlPicaFragmentLightingUniformState, Specular1) ==
              Fast::Sm3dl::kPicaPackedFragmentLightingSpecular1Offset -
                  Fast::Sm3dl::kPicaPackedFragmentLightingSpecular0Offset);
static_assert(offsetof(Sm3dlPicaFragmentLightingUniformState, Diffuse) ==
              Fast::Sm3dl::kPicaPackedFragmentLightingDiffuseOffset -
                  Fast::Sm3dl::kPicaPackedFragmentLightingSpecular0Offset);
static_assert(offsetof(Sm3dlPicaFragmentLightingUniformState, Ambient) ==
              Fast::Sm3dl::kPicaPackedFragmentLightingAmbientOffset -
                  Fast::Sm3dl::kPicaPackedFragmentLightingSpecular0Offset);
static_assert(offsetof(Sm3dlPicaFragmentLightingUniformState, Position) ==
              Fast::Sm3dl::kPicaPackedFragmentLightingPositionOffset -
                  Fast::Sm3dl::kPicaPackedFragmentLightingSpecular0Offset);
static_assert(offsetof(Sm3dlPicaFragmentLightingUniformState, SpotDirection) ==
              Fast::Sm3dl::kPicaPackedFragmentLightingSpotDirectionOffset -
                  Fast::Sm3dl::kPicaPackedFragmentLightingSpecular0Offset);
static_assert(offsetof(Sm3dlPicaFragmentLightingUniformState, Attenuation) ==
              Fast::Sm3dl::kPicaPackedFragmentLightingAttenuationOffset -
                  Fast::Sm3dl::kPicaPackedFragmentLightingSpecular0Offset);
static_assert(offsetof(Sm3dlPicaFragmentLightingUniformState, GlobalAmbient) ==
              Fast::Sm3dl::kPicaPackedFragmentLightingGlobalAmbientOffset -
                  Fast::Sm3dl::kPicaPackedFragmentLightingSpecular0Offset);
static_assert(sizeof(Sm3dlPicaFragmentLightingUniformState) ==
              Fast::Sm3dl::kPicaPackedFragmentShadowTextureBiasOffset -
                  Fast::Sm3dl::kPicaPackedFragmentLightingSpecular0Offset);

static_assert(offsetof(Sm3dlPicaFragmentUniformState, CombinerBufferColor) -
                  offsetof(Sm3dlPicaFragmentUniformState, TevConstants) ==
              Fast::Sm3dl::kPicaPackedFragmentCombinerBufferOffset -
                  Fast::Sm3dl::kPicaPackedFragmentTevConstantsOffset);
static_assert(offsetof(Sm3dlPicaFragmentUniformState, AlphaReference) -
                  offsetof(Sm3dlPicaFragmentUniformState, TevConstants) ==
              Fast::Sm3dl::kPicaPackedFragmentAlphaReferenceOffset -
                  Fast::Sm3dl::kPicaPackedFragmentTevConstantsOffset);
static_assert(offsetof(Sm3dlPicaFragmentUniformState, ShadowOrthographic) -
                  offsetof(Sm3dlPicaFragmentUniformState, ShadowTextureBias) ==
              Fast::Sm3dl::kPicaPackedFragmentShadowOrthographicOffset -
                  Fast::Sm3dl::kPicaPackedFragmentShadowTextureBiasOffset);
static_assert(offsetof(Sm3dlPicaFragmentUniformState, ShadowBiasConstant) -
                  offsetof(Sm3dlPicaFragmentUniformState, ShadowTextureBias) ==
              Fast::Sm3dl::kPicaPackedFragmentShadowBiasConstantOffset -
                  Fast::Sm3dl::kPicaPackedFragmentShadowTextureBiasOffset);
static_assert(offsetof(Sm3dlPicaFragmentUniformState, ShadowBiasLinear) -
                  offsetof(Sm3dlPicaFragmentUniformState, ShadowTextureBias) ==
              Fast::Sm3dl::kPicaPackedFragmentShadowBiasLinearOffset -
                  Fast::Sm3dl::kPicaPackedFragmentShadowTextureBiasOffset);
static_assert(offsetof(Sm3dlPicaFragmentUniformState, LightingProgram) -
                  offsetof(Sm3dlPicaFragmentUniformState, TevProgram) ==
              Fast::Sm3dl::kPicaPackedFragmentLightingProgramOffset -
                  Fast::Sm3dl::kPicaPackedFragmentTevProgramOffset);
static_assert(offsetof(Sm3dlPicaFragmentUniformState, FragmentControl) -
                  offsetof(Sm3dlPicaFragmentUniformState, TevProgram) ==
              Fast::Sm3dl::kPicaPackedFragmentControlOffset -
                  Fast::Sm3dl::kPicaPackedFragmentTevProgramOffset);

void PackVertexUniformsInto(
    const Sm3dlPicaVertexUniformState& uniforms, bool flipViewport,
    bool canonicalizeNormquat, uint8_t* bytes) {
    std::memcpy(bytes +
                    Fast::Sm3dl::kPicaPackedVertexBooleanMaskOffset,
                &uniforms.BooleanMask,
                sizeof(uniforms.BooleanMask));
    const int32_t flip = flipViewport ? 1 : 0;
    std::memcpy(bytes +
                    Fast::Sm3dl::kPicaPackedVertexFlipViewportOffset,
                &flip, sizeof(flip));
    const int32_t canon = canonicalizeNormquat ? 1 : 0;
    std::memcpy(bytes +
                    Fast::Sm3dl::kPicaPackedVertexCanonicalizeNormquatOffset,
                &canon, sizeof(canon));
    const uint32_t paddingZero = 0U;
    std::memcpy(bytes +
                    Fast::Sm3dl::kPicaPackedVertexCanonicalizeNormquatOffset +
                    sizeof(canon),
                &paddingZero, sizeof(paddingZero));
    std::memcpy(bytes + Fast::Sm3dl::kPicaPackedVertexIntegerOffset,
                uniforms.Integers.data(),
                sizeof(uniforms.Integers));
    std::memcpy(bytes + Fast::Sm3dl::kPicaPackedVertexFloatOffset,
                uniforms.Floats.data(),
                sizeof(uniforms.Floats));
}

template <size_t Bytes>
[[gnu::always_inline]] inline bool BytesEqualFixed(
    const void* a, const void* b) noexcept {
    static_assert(Bytes >= 16U);
    if constexpr ((Bytes % 16U) == 0U) {
        return Sm3dlPicaBytesEqualFixed16<Bytes>(a, b);
    } else {
        const auto* pa = static_cast<const uint8_t*>(a);
        const auto* pb = static_cast<const uint8_t*>(b);
        constexpr size_t kAligned = (Bytes / 16U) * 16U;
#if defined(__ARM_NEON) || defined(__aarch64__)
        uint8x16_t diff = veorq_u8(vld1q_u8(pa + (Bytes - 16U)),
                                   vld1q_u8(pb + (Bytes - 16U)));
        for (size_t off = 0U; off < kAligned; off += 16U) {
            diff = vorrq_u8(diff, veorq_u8(vld1q_u8(pa + off),
                                           vld1q_u8(pb + off)));
        }
        return vmaxvq_u32(vreinterpretq_u32_u8(diff)) == 0U;
#elif defined(__SSE2__)
        __m128i diff = _mm_xor_si128(
            _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(pa + (Bytes - 16U))),
            _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(pb + (Bytes - 16U))));
        for (size_t off = 0U; off < kAligned; off += 16U) {
            diff = _mm_or_si128(
                diff,
                _mm_xor_si128(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(pa + off)),
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(pb + off))));
        }
        return _mm_movemask_epi8(_mm_cmpeq_epi8(diff, _mm_setzero_si128())) ==
               0xFFFF;
#else
        return std::memcmp(pa, pb, Bytes) == 0;
#endif
    }
}

template <size_t Bytes>
[[gnu::always_inline]] inline bool CopyBytesIfDifferentFixed(
    uint8_t* dst, const void* src) noexcept {
    if (BytesEqualFixed<Bytes>(dst, src)) {
        return false;
    }
    std::memcpy(dst, src, Bytes);
    return true;
}

struct PackedViewportFogBlock {
    float DepthRange;
    float NearPlane;
    int32_t WBuffering;
    std::array<float, 4> FogColor;
};
static_assert(sizeof(PackedViewportFogBlock) == 28U);
static_assert(Fast::Sm3dl::kPicaPackedFragmentDepthOffsetOffset ==
              Fast::Sm3dl::kPicaPackedFragmentDepthScaleOffset + 4U);
static_assert(Fast::Sm3dl::kPicaPackedFragmentWBufferingOffset ==
              Fast::Sm3dl::kPicaPackedFragmentDepthScaleOffset + 8U);
static_assert(Fast::Sm3dl::kPicaPackedFragmentFogColorOffset ==
              Fast::Sm3dl::kPicaPackedFragmentDepthScaleOffset + 12U);

constexpr size_t kPackedTevHeaderBytes =
    sizeof(Sm3dlPicaFragmentUniformState::TevConstants) +
    sizeof(Sm3dlPicaFragmentUniformState::CombinerBufferColor) +
    sizeof(Sm3dlPicaFragmentUniformState::AlphaReference);
static_assert(kPackedTevHeaderBytes == 116U);

constexpr size_t kPackedShadowBytes =
    sizeof(Sm3dlPicaFragmentUniformState::ShadowTextureBias) +
    sizeof(Sm3dlPicaFragmentUniformState::ShadowOrthographic) +
    sizeof(Sm3dlPicaFragmentUniformState::ShadowBiasConstant) +
    sizeof(Sm3dlPicaFragmentUniformState::ShadowBiasLinear);
static_assert(kPackedShadowBytes == 16U);
static_assert(sizeof(Sm3dlPicaFragmentUniformState::TextureLodBias) == 16U);
static_assert(sizeof(Sm3dlPicaFragmentUniformState::FragmentControl) == 16U);
static_assert(sizeof(Sm3dlPicaProcTexUniformState::Registers) == 32U);

bool PackFragmentUniformsInto(
    const Sm3dlPicaFragmentUniformState& uniforms,
    const std::array<uint32_t, 4>& effectiveFragmentControl,
    const PackedViewportFogBlock& vf,
    uint64_t fogIdentity,
    uint32_t fogStrengthPercent,
    uint64_t procTexIdentity,
    uint8_t* bytes,
    bool slotInitialized,
    uint64_t& lastProcTexLutIdentity,
    uint64_t& lastFogLutIdentity,
    uint64_t& lastLightingRevision,
    uint64_t& lastProgramRevision) noexcept {
    bool changed = !slotInitialized;
    if (changed) {
        std::memcpy(bytes + Fast::Sm3dl::kPicaPackedFragmentTevConstantsOffset,
                    &uniforms.TevConstants, kPackedTevHeaderBytes);
    } else {
        changed |= CopyBytesIfDifferentFixed<kPackedTevHeaderBytes>(
            bytes + Fast::Sm3dl::kPicaPackedFragmentTevConstantsOffset,
            &uniforms.TevConstants);
    }
    if (changed) {
        std::memcpy(bytes + Fast::Sm3dl::kPicaPackedFragmentDepthScaleOffset,
                    &vf, sizeof(vf));
    } else {
        changed |= CopyBytesIfDifferentFixed<sizeof(vf)>(
            bytes + Fast::Sm3dl::kPicaPackedFragmentDepthScaleOffset, &vf);
    }
    constexpr size_t kFogLutBytes =
        sizeof(Sm3dlPicaFragmentUniformState::FogLutArray);
    // Sm3dlPicaZeroDefaultArray::MutationIdentity() returns 0 iff all-zero,
    // and PackedFragmentSlot::Bytes/LastFogLutIdentity start all-zero.
    if (fogIdentity != lastFogLutIdentity) {
        if (fogIdentity == 0U) {
            std::memset(bytes + Fast::Sm3dl::kPicaPackedFragmentFogLutOffset, 0,
                        kFogLutBytes);
        } else if (fogIdentity == kIdentityFogLutIdentity) {
            std::memcpy(bytes + Fast::Sm3dl::kPicaPackedFragmentFogLutOffset,
                        IdentityFogLut().data(), kFogLutBytes);
        } else if (fogStrengthPercent < 100U) {
            const float s = static_cast<float>(fogStrengthPercent) * 0.01F;
            const float invS = 1.0F - s;
            Sm3dlPicaFragmentUniformState::FogLutArray scaledLut{};
            for (size_t i = 0U; i < scaledLut.size(); ++i) {
                scaledLut[i][0] = invS + uniforms.FogLut[i][0] * s;
                scaledLut[i][1] = uniforms.FogLut[i][1] * s;
            }
            std::memcpy(bytes + Fast::Sm3dl::kPicaPackedFragmentFogLutOffset,
                        scaledLut.data(), kFogLutBytes);
        } else {
            std::memcpy(bytes + Fast::Sm3dl::kPicaPackedFragmentFogLutOffset,
                        uniforms.FogLut.data(), kFogLutBytes);
        }
        lastFogLutIdentity = fogIdentity;
        changed = true;
    }
    if (changed) {
        std::memcpy(bytes +
                        Fast::Sm3dl::kPicaPackedFragmentTextureLodBiasOffset,
                    uniforms.TextureLodBias.data(),
                    sizeof(uniforms.TextureLodBias));
    } else {
        changed |= CopyBytesIfDifferentFixed<sizeof(uniforms.TextureLodBias)>(
            bytes + Fast::Sm3dl::kPicaPackedFragmentTextureLodBiasOffset,
            uniforms.TextureLodBias.data());
    }
    const uint64_t lightingRevision = uniforms.LightingRevision;
    if (lightingRevision != kSm3dlPicaLightingDisabledRevision &&
        (lightingRevision == 0U || lightingRevision != lastLightingRevision)) {
        std::memcpy(bytes +
                        Fast::Sm3dl::kPicaPackedFragmentLightingSpecular0Offset,
                    &uniforms.Lighting, sizeof(uniforms.Lighting));
        lastLightingRevision = lightingRevision;
        changed = true;
    }
    if (changed) {
        std::memcpy(bytes +
                        Fast::Sm3dl::kPicaPackedFragmentShadowTextureBiasOffset,
                    &uniforms.ShadowTextureBias, kPackedShadowBytes);
    } else {
        changed |= CopyBytesIfDifferentFixed<kPackedShadowBytes>(
            bytes + Fast::Sm3dl::kPicaPackedFragmentShadowTextureBiasOffset,
            &uniforms.ShadowTextureBias);
    }
    static_assert(sizeof(uniforms.TevProgram) == 112U);
    static_assert(sizeof(uniforms.LightingProgram) == 256U);
    constexpr size_t kProgramBytes =
        Fast::Sm3dl::kPicaPackedFragmentControlOffset -
        Fast::Sm3dl::kPicaPackedFragmentTevProgramOffset;
    static_assert(kProgramBytes ==
                  sizeof(uniforms.TevProgram) + sizeof(uniforms.LightingProgram));
    const uint64_t programRevision = uniforms.ProgramRevision;
    if (programRevision == kSm3dlPicaProgramUnusedRevision) {
        return changed;
    }
    if (programRevision == 0U || programRevision != lastProgramRevision) {
        std::memcpy(bytes + Fast::Sm3dl::kPicaPackedFragmentTevProgramOffset,
                    &uniforms.TevProgram, kProgramBytes);
        std::memcpy(bytes + Fast::Sm3dl::kPicaPackedFragmentControlOffset,
                    effectiveFragmentControl.data(),
                    sizeof(effectiveFragmentControl));
        lastProgramRevision = programRevision;
        changed = true;
    } else if (changed) {
        std::memcpy(bytes + Fast::Sm3dl::kPicaPackedFragmentControlOffset,
                    effectiveFragmentControl.data(),
                    sizeof(effectiveFragmentControl));
    } else {
        changed |= CopyBytesIfDifferentFixed<sizeof(effectiveFragmentControl)>(
            bytes + Fast::Sm3dl::kPicaPackedFragmentControlOffset,
            effectiveFragmentControl.data());
    }
    if (changed) {
        std::memcpy(bytes + Fast::Sm3dl::kPicaPackedFragmentProcTexOffset,
                    uniforms.ProcTexProgram.Registers.data(),
                    sizeof(uniforms.ProcTexProgram.Registers));
    } else {
        changed |=
            CopyBytesIfDifferentFixed<sizeof(uniforms.ProcTexProgram.Registers)>(
                bytes + Fast::Sm3dl::kPicaPackedFragmentProcTexOffset,
                uniforms.ProcTexProgram.Registers.data());
    }
    constexpr size_t kProcTexLutOffset =
        Fast::Sm3dl::kPicaPackedFragmentProcTexOffset +
        sizeof(uniforms.ProcTexProgram.Registers);
    constexpr size_t kProcTexLutBytes =
        sizeof(Sm3dlPicaProcTexUniformState::LutTable);
    static_assert(kProcTexLutOffset + kProcTexLutBytes ==
                  Fast::Sm3dl::kPicaPackedFragmentUniformSize);
    if (procTexIdentity != lastProcTexLutIdentity) {
        if (procTexIdentity == 0U) {
            std::memset(bytes + kProcTexLutOffset, 0, kProcTexLutBytes);
        } else {
            std::memcpy(bytes + kProcTexLutOffset,
                        uniforms.ProcTexProgram.Lut.data(), kProcTexLutBytes);
        }
        lastProcTexLutIdentity = procTexIdentity;
        changed = true;
    }
    return changed;
}

uint64_t NextFragmentScratchTag() noexcept {
    static std::atomic<uint64_t> nextTag{1U};
    return nextTag.fetch_add(1U, std::memory_order_relaxed) << 48U;
}

struct PackedFragmentSlot {
    alignas(16) std::array<uint8_t, Fast::Sm3dl::kPicaPackedFragmentUniformSize>
        Bytes{};
    uint64_t LastSlotKey = 0U;
    uint64_t LastFogLutIdentity = 0U;
    uint64_t LastLightingRevision = 0U;
    uint64_t LastProgramRevision = 0U;
    uint64_t LastProcTexLutIdentity = 0U;
    uint64_t Generation = 0U;
};

struct PackedUniformScratch {
    alignas(16) std::array<uint8_t, Fast::Sm3dl::kPicaPackedVertexUniformSize>
        Vertex{};
    std::array<PackedFragmentSlot, 128U> FragmentSlots{};
    size_t LastFragmentSlotIdx = 0U;
    uint64_t FragmentScratchTag = NextFragmentScratchTag();
    uint64_t NextFragmentGeneration = 1U;
    std::array<Sm3dl::Renderer::PicaVertexBindingView, 16> Bindings{};
    std::array<Sm3dl::Renderer::PicaVertexAttributeView, 16> Attributes{};
    std::array<Sm3dl::Renderer::PicaTextureView, 3> Textures{};
    Sm3dl::Renderer::PicaDrawView Draw{};
    const Sm3dlPicaTemporalVertexProgram* LastTemporalProgramPtr = nullptr;
    uint64_t LastTemporalProgramId = 0U;
    bool HasTemporalVertexProgram = false;
    bool HasUberFragmentShader = false;
    bool HasLightingLut = false;
    bool HasFullViewFields = false;
    bool InUse = false;
};

// Shared across all WithSm3dlPicaVulkanDrawView template instantiations and
// allocated lazily on the heap so Switch static TLS stays tiny.
PackedUniformScratch& ThreadPackedUniformScratch() {
    thread_local std::unique_ptr<PackedUniformScratch> scratch;
    if (scratch == nullptr) [[unlikely]] {
        scratch = std::make_unique<PackedUniformScratch>();
    }
    return *scratch;
}

// Builds the backend view of a plan and hands it to `consume`; the view and
// the packed state it references live only for that call. A view without
// fragment state carries no fragment uniforms or textures.
template <typename Consume>
bool WithSm3dlPicaVulkanDrawView(
    const Sm3dlPicaVulkanDrawPlan& plan, std::string* error,
    uint64_t renderTargetNamespace,
    const Sm3dlPicaVulkanDrawOverrides* overrides,
    Sm3dlPicaVulkanDrawBridgeTiming* timing, bool fragmentState,
    bool minimalView, Consume&& consume) {
    using Clock = std::chrono::steady_clock;
    auto phaseStart =
        timing != nullptr ? Clock::now() : Clock::time_point{};
    const auto& vertexUniformState = overrides != nullptr && overrides->VertexUniforms != nullptr
                                         ? *overrides->VertexUniforms
                                         : plan.VertexShader.Uniforms;
    const auto& fragmentUniformState = overrides != nullptr && overrides->FragmentUniforms != nullptr
                                           ? *overrides->FragmentUniforms
                                           : plan.FragmentShader.Uniforms;
    const auto& viewport =
        overrides != nullptr && overrides->Viewport != nullptr ? *overrides->Viewport : plan.State.Viewport;
    const std::span<const Sm3dlPicaVulkanVertexBinding> vertexBindings =
        overrides != nullptr && overrides->VertexBindings != nullptr
            ? std::span<const Sm3dlPicaVulkanVertexBinding>(
                  *overrides->VertexBindings)
            : std::span<const Sm3dlPicaVulkanVertexBinding>(
                  plan.VertexBindings.data(), plan.VertexBindings.size());
    const auto& blendConstantColor = overrides != nullptr && overrides->BlendConstantColor != nullptr
                                         ? *overrides->BlendConstantColor
                                         : plan.State.OutputMerger.Blend.ConstantColor;
    const bool depthOnly = overrides != nullptr && overrides->DepthOnly;
#if !defined(__SWITCH__)
    // SM3DL_DEPTH_PREPASS_REAL_FRAGMENT=1 (desktop test): the copy keeps
    // the draw's own fragment program and only writes no colour.
    static const bool realFragment = [] {
        const char* value = std::getenv("SM3DL_DEPTH_PREPASS_REAL_FRAGMENT");
        return value != nullptr && value[0] == '1';
    }();
    // SM3DL_DEPTH_PREPASS_GREEN=1 (desktop test): the copies' program
    // writes pure green, so a picture shows any copy whose colour mask
    // was not applied.
    static const bool green = [] {
        const char* value = std::getenv("SM3DL_DEPTH_PREPASS_GREEN");
        return value != nullptr && value[0] == '1';
    }();
#else
    constexpr bool realFragment = false;
    constexpr bool green = false;
#endif
    const bool plainDepthOnly = depthOnly && !realFragment && !green;
    const bool replaceFragmentShader = depthOnly && !realFragment;
    PackedUniformScratch& tlsScratch = ThreadPackedUniformScratch();
    const bool useTls = !tlsScratch.InUse;
    if (useTls) {
        tlsScratch.InUse = true;
    }
    struct ReleaseTls {
        bool Release = false;
        PackedUniformScratch* Scratch = nullptr;
        ~ReleaseTls() {
            if (Release) Scratch->InUse = false;
        }
    } releaseTls{useTls, &tlsScratch};
    std::unique_ptr<PackedUniformScratch> fallbackScratch;
    if (!useTls) {
        fallbackScratch = std::make_unique<PackedUniformScratch>();
    }
    PackedUniformScratch& scratch = useTls ? tlsScratch : *fallbackScratch;
    const int32_t flip = plan.State.Framebuffer.Flipped ? 1 : 0;
    const bool canonicalizeNormquat =
        ShouldCanonicalizePicaVertexNormalQuaternion(
            StarboardCtr::GetTitleIdentity().CanonicalizeVertexNormalQuaternion,
            plan.FragmentFeatures, fragmentUniformState);
    const int32_t canon = canonicalizeNormquat ? 1 : 0;
    std::span<const uint8_t> vertexUniforms;
    if (vertexUniformState.FlipViewport == flip &&
        vertexUniformState.CanonicalizeNormquat == canon &&
        vertexUniformState.PaddingZero == 0U) {
        vertexUniforms = std::span<const uint8_t>(
            reinterpret_cast<const uint8_t*>(&vertexUniformState),
            Fast::Sm3dl::kPicaPackedVertexUniformSize);
    } else {
        uint8_t* vertexPtr = scratch.Vertex.data();
        PackVertexUniformsInto(vertexUniformState,
                               plan.State.Framebuffer.Flipped,
                               canonicalizeNormquat, vertexPtr);
        vertexUniforms = std::span<const uint8_t>(
            vertexPtr, Fast::Sm3dl::kPicaPackedVertexUniformSize);
    }
    const uint32_t fogStrengthPercent = PicaDistanceFogStrengthPercent();
    const bool fogDisabled = (fogStrengthPercent == 0U);
    const bool needFragmentUniforms = fragmentState && !plainDepthOnly;
    std::span<const uint8_t> fragmentUniforms;
    uint64_t fragmentUniformGeneration = 0U;
    if (needFragmentUniforms) {
        const PackedViewportFogBlock vf{
            viewport.DepthRange, viewport.NearPlane,
            viewport.ZBuffering ? 0 : 1, fragmentUniformState.FogColor};
        std::array<uint32_t, 4> effectiveFragmentControl =
            fragmentUniformState.FragmentControl;
        if (fogDisabled) {
            const uint32_t ctrl0 = effectiveFragmentControl[0];
            effectiveFragmentControl[0] =
                ((ctrl0 & 7U) == 5U) ? (ctrl0 & ~7U) : ctrl0;
        }
        const uint64_t progRev = fragmentUniformState.ProgramRevision;
        const uint64_t lightRev = fragmentUniformState.LightingRevision;
        const bool progUnused = (progRev == kSm3dlPicaProgramUnusedRevision);
        const bool lightDisabled =
            (lightRev == kSm3dlPicaLightingDisabledRevision);
        const uint64_t rawFogId = fragmentUniformState.FogLut.MutationIdentity();
        uint64_t fogId = kIdentityFogLutIdentity;
        if (!fogDisabled) {
            if (fogStrengthPercent >= 100U || rawFogId == 0U) {
                fogId = rawFogId;
            } else {
                fogId = (rawFogId ^ (static_cast<uint64_t>(fogStrengthPercent) *
                                     0x9E3779B97F4A7C15ULL)) | 1ULL;
                if (fogId == kIdentityFogLutIdentity) {
                    fogId ^= 2ULL;
                }
            }
        }
        const uint64_t procTexId =
            progUnused
                ? 0U
                : fragmentUniformState.ProcTexProgram.Lut.MutationIdentity();
        const auto& lastSlot = scratch.FragmentSlots[scratch.LastFragmentSlotIdx];
        const uint8_t* lastPtr = lastSlot.Bytes.data();
        const bool sameAsLast =
            lastSlot.Generation != 0U && progRev != 0U && lightRev != 0U &&
            (progUnused || lastSlot.LastProgramRevision == progRev) &&
            (lightDisabled || lastSlot.LastLightingRevision == lightRev) &&
            lastSlot.LastFogLutIdentity == fogId &&
            (progUnused || lastSlot.LastProcTexLutIdentity == procTexId) &&
            (progUnused ||
             BytesEqualFixed<sizeof(effectiveFragmentControl)>(
                 lastPtr + Fast::Sm3dl::kPicaPackedFragmentControlOffset,
                 effectiveFragmentControl.data())) &&
            BytesEqualFixed<sizeof(vf)>(
                lastPtr + Fast::Sm3dl::kPicaPackedFragmentDepthScaleOffset,
                &vf) &&
            BytesEqualFixed<kPackedTevHeaderBytes>(
                lastPtr + Fast::Sm3dl::kPicaPackedFragmentTevConstantsOffset,
                &fragmentUniformState.TevConstants) &&
            BytesEqualFixed<sizeof(fragmentUniformState.TextureLodBias)>(
                lastPtr + Fast::Sm3dl::kPicaPackedFragmentTextureLodBiasOffset,
                fragmentUniformState.TextureLodBias.data()) &&
            BytesEqualFixed<kPackedShadowBytes>(
                lastPtr +
                    Fast::Sm3dl::kPicaPackedFragmentShadowTextureBiasOffset,
                &fragmentUniformState.ShadowTextureBias) &&
            (progUnused ||
             BytesEqualFixed<sizeof(fragmentUniformState.ProcTexProgram.Registers)>(
                 lastPtr + Fast::Sm3dl::kPicaPackedFragmentProcTexOffset,
                 fragmentUniformState.ProcTexProgram.Registers.data()));
        if (sameAsLast) {
            fragmentUniformGeneration = lastSlot.Generation;
            fragmentUniforms = std::span<const uint8_t>(
                lastPtr, Fast::Sm3dl::kPicaPackedFragmentUniformSize);
        } else {
            // Mix the fast-varying material header (TEV constants, combiner color,
            // alpha ref, fragment control, fog color, depth/LUT ids) into the slot
            // index so alternating materials sharing the same ProgramRevision and
            // LightingRevision land in distinct slots and preserve their Generation
            // for O(1) backend fast-path reuse.
            auto mix64 = [](uint64_t h, uint64_t v) noexcept {
                h ^= v * 0x9E3779B97F4A7C15ULL;
                return (h << 27U) | (h >> 37U);
            };
            uint64_t slotKey = progRev;
            slotKey = mix64(slotKey, lightRev);
            slotKey = mix64(slotKey, fogId);
            slotKey = mix64(slotKey, procTexId);
            const auto* tevBytes = reinterpret_cast<const uint8_t*>(
                &fragmentUniformState.TevConstants);
            uint64_t tevFold0 = 0U;
            uint64_t tevFold1 = 0U;
            for (size_t off = 0U; off < 112U; off += 16U) {
                uint64_t w0 = 0U;
                uint64_t w1 = 0U;
                std::memcpy(&w0, tevBytes + off, 8U);
                std::memcpy(&w1, tevBytes + off + 8U, 8U);
                tevFold0 = mix64(tevFold0, w0);
                tevFold1 = mix64(tevFold1, w1);
            }
            uint32_t alphaBits = 0U;
            std::memcpy(&alphaBits, &fragmentUniformState.AlphaReference, 4U);
            uint64_t fog0 = 0U;
            uint64_t fog1 = 0U;
            std::memcpy(&fog0, fragmentUniformState.FogColor.data(), 8U);
            std::memcpy(&fog1, fragmentUniformState.FogColor.data() + 2U, 8U);
            uint32_t depthRangeBits = 0U;
            uint32_t nearPlaneBits = 0U;
            std::memcpy(&depthRangeBits, &viewport.DepthRange, 4U);
            std::memcpy(&nearPlaneBits, &viewport.NearPlane, 4U);
            const uint64_t vpWord =
                (static_cast<uint64_t>(depthRangeBits) |
                 (static_cast<uint64_t>(nearPlaneBits) << 32U)) ^
                (viewport.ZBuffering ? 0ULL : 1ULL);
            slotKey ^= tevFold0 ^ (tevFold1 * 0xBF58476D1CE4E5B9ULL);
            if (!progUnused) {
                uint64_t ctrl0 = 0U;
                uint64_t ctrl1 = 0U;
                std::memcpy(&ctrl0, effectiveFragmentControl.data(), 8U);
                std::memcpy(&ctrl1, effectiveFragmentControl.data() + 2U, 8U);
                slotKey = mix64(slotKey, ctrl0 ^ (ctrl1 * 0x94D049BB133111EBULL));
            }
            slotKey = mix64(slotKey,
                            fog0 ^ fog1 ^ (static_cast<uint64_t>(alphaBits) << 17U));
            slotKey = mix64(slotKey, vpWord);
            slotKey ^= slotKey >> 33U;
            slotKey *= 0xFF51AFD7ED558CCDULL;
            slotKey ^= slotKey >> 33U;
            constexpr size_t fragmentSlotMask = 127U;
            const size_t slotIdx = static_cast<size_t>(slotKey) & fragmentSlotMask;
            auto& fragmentSlot = scratch.FragmentSlots[slotIdx];
            uint8_t* fragmentPtr = fragmentSlot.Bytes.data();
            // Skip redundant pre-copy byte comparisons when the 64-bit slot key
            // mismatches (eviction / distinct material); exact byte comparison
            // still runs whenever LastSlotKey == slotKey so reuse is collision-proof.
            const bool slotMayMatch =
                fragmentSlot.Generation != 0U && fragmentSlot.LastSlotKey == slotKey;
            const bool slotChanged = PackFragmentUniformsInto(
                fragmentUniformState, effectiveFragmentControl, vf, fogId,
                fogStrengthPercent, procTexId, fragmentPtr, slotMayMatch,
                fragmentSlot.LastProcTexLutIdentity,
                fragmentSlot.LastFogLutIdentity,
                fragmentSlot.LastLightingRevision,
                fragmentSlot.LastProgramRevision);
            fragmentSlot.LastSlotKey = slotKey;
            if (slotChanged) {
                const uint64_t localGen = scratch.NextFragmentGeneration++;
                if ((localGen & ((uint64_t{1} << 48U) - 1U)) == 0U) [[unlikely]] {
                    scratch.FragmentScratchTag = NextFragmentScratchTag();
                    scratch.NextFragmentGeneration = 2U;
                    fragmentSlot.Generation = scratch.FragmentScratchTag | 1U;
                } else {
                    fragmentSlot.Generation = scratch.FragmentScratchTag | localGen;
                }
            }
            scratch.LastFragmentSlotIdx = slotIdx;
            fragmentUniformGeneration = fragmentSlot.Generation;
            fragmentUniforms = std::span<const uint8_t>(
                fragmentPtr, Fast::Sm3dl::kPicaPackedFragmentUniformSize);
        }
    }
    if (timing != nullptr) {
        const auto now = Clock::now();
        timing->UniformPackingSeconds +=
            std::chrono::duration<double>(now - phaseStart).count();
        phaseStart = now;
    }

    auto& bindings = scratch.Bindings;
    if (vertexBindings.size() > bindings.size()) {
        if (error != nullptr) {
            *error = "native PICA draw exceeds the 16 vertex binding limit";
        }
        return false;
    }
    size_t bindingCount = 0;
    for (const auto& binding : vertexBindings) {
      const bool hasBacking =
          binding.SharedBytes != nullptr && binding.SharedBackingVersion != 0U;
      bindings[bindingCount++] = {
          binding.Binding,
          binding.ByteStride,
          binding.InputRate == Sm3dlPicaVertexInputRate::PerInstance,
          binding.ResolvedBytes(),
          hasBacking ? binding.SharedBackingVersion : 0U,
          hasBacking ? binding.SharedByteOffset : 0U,
          hasBacking ? std::span<const uint8_t>(*binding.SharedBytes)
                     : std::span<const uint8_t>{}};
    }
    auto& attributes = scratch.Attributes;
    const size_t attributeCount = plan.VertexAttributes.size();
    if (attributeCount > attributes.size()) {
        if (error != nullptr) {
            *error = "native PICA draw exceeds the 16 vertex attribute limit";
        }
        return false;
    }
    static_assert(sizeof(Sm3dlPicaVulkanVertexAttribute) ==
                  sizeof(Sm3dl::Renderer::PicaVertexAttributeView));
    static_assert(offsetof(Sm3dlPicaVulkanVertexAttribute, Location) ==
                  offsetof(Sm3dl::Renderer::PicaVertexAttributeView, Location));
    static_assert(offsetof(Sm3dlPicaVulkanVertexAttribute, Binding) ==
                  offsetof(Sm3dl::Renderer::PicaVertexAttributeView, Binding));
    static_assert(offsetof(Sm3dlPicaVulkanVertexAttribute, Format) ==
                  offsetof(Sm3dl::Renderer::PicaVertexAttributeView, Format));
    static_assert(offsetof(Sm3dlPicaVulkanVertexAttribute, ComponentCount) ==
                  offsetof(Sm3dl::Renderer::PicaVertexAttributeView, ComponentCount));
    static_assert(offsetof(Sm3dlPicaVulkanVertexAttribute, ByteOffset) ==
                  offsetof(Sm3dl::Renderer::PicaVertexAttributeView, ByteOffset));
    static_assert(std::is_trivially_copyable_v<Sm3dlPicaVulkanVertexAttribute> &&
                  std::is_trivially_copyable_v<Sm3dl::Renderer::PicaVertexAttributeView>);
    if (attributeCount != 0U) {
        std::memcpy(attributes.data(), plan.VertexAttributes.data(),
                    attributeCount * sizeof(Sm3dl::Renderer::PicaVertexAttributeView));
    }
    auto& textures = scratch.Textures;
    if (plan.Textures.size() > textures.size()) {
        if (error != nullptr) {
            *error = "native PICA draw exceeds the three texture unit limit";
        }
        return false;
    }
    size_t textureCount = 0;
    if (fragmentState && !plainDepthOnly) {
        for (const auto& texture : plan.Textures) {
            textures[textureCount++] = {
                texture.Slot, texture.State.Width, texture.State.Height,
                texture.State.Format, texture.State.Type, texture.State.WrapS,
                texture.State.WrapT, texture.State.MinLinear,
                texture.State.MagLinear, texture.State.MipLinear,
                texture.State.LodBiasRaw, texture.State.MinMipLevel,
                texture.State.MaxMipLevel, texture.State.PhysicalAddress,
                texture.ResolvedNativeBytes(), texture.NativeContentHash,
                texture.NativeContentHashAvailable,
                texture.NativeBaseLevelContentHash,
                texture.NativeBaseLevelContentHashAvailable,
                texture.CopyReferences,
                texture.State.BorderColor};
        }
    }

    Sm3dl::Renderer::PicaDrawView& draw = scratch.Draw;
    draw.SubmissionId = plan.SubmissionId;
    draw.RenderTargetNamespace = renderTargetNamespace;
    draw.CommandListAddress = plan.CommandListAddress;
    draw.CommandListOffsetWords = plan.CommandListOffsetWords;
    draw.CompositionDomain =
        SameValueEnum<Sm3dl::Renderer::PicaCompositionDomain>(
            plan.CompositionDomain);
    if (minimalView) {
        draw.Composition.Layer =
            SameValueEnum<Sm3dl::Renderer::PicaCompositionLayer>(
                plan.Composition.Layer);
        if (scratch.HasFullViewFields) [[unlikely]] {
            draw.Composition = {};
            draw.Composition.Layer =
                SameValueEnum<Sm3dl::Renderer::PicaCompositionLayer>(
                    plan.Composition.Layer);
            draw.LightBinding = {};
            draw.CanonicalDescriptorSchemaVersion = 0U;
            draw.CanonicalVertexProgramId = 0U;
            draw.CanonicalFragmentProgramId = 0U;
            draw.CanonicalRasterStateId = 0U;
            draw.CanonicalPipelineId = 0U;
            draw.CanonicalDynamicStateId = 0U;
            draw.CanonicalFullRegisterStateId = 0U;
            draw.VertexArtifacts = {};
            draw.FragmentShaderHooks = {};
            draw.UberFragmentShaderHooks = {};
            draw.FragmentFeatures = {};
            draw.PositionAttributeLocation = 0xffU;
            draw.TexCoord0AttributeLocation = 0xffU;
            scratch.HasFullViewFields = false;
        }
    } else {
        draw.Composition = {
            SameValueEnum<Sm3dl::Renderer::PicaCompositionLayer>(
                plan.Composition.Layer),
            SameValueEnum<Sm3dl::Renderer::PicaCompositionProvenance>(
                plan.Composition.Provenance),
            plan.Composition.SourcePc,
            plan.Composition.NativeValue,
            plan.Composition.NativeProjectedShadow,
            plan.Composition.NativeActorGeometry,
            plan.Composition.NativeActorIdentity,
            plan.Composition.IsolatedLighting,
            plan.Composition.TemporalIdentity,
        };
    }
    const bool hasCustomLightBinding =
        !minimalView &&
        ((overrides != nullptr && overrides->LightBinding != nullptr)
             ? !overrides->LightBinding->IsDefault()
             : (!plan.HasKnownDefaultLightBinding() &&
                !plan.LightBinding.IsDefault()));
    if (hasCustomLightBinding) {
        draw.LightBinding =
            overrides != nullptr && overrides->LightBinding != nullptr
                ? *overrides->LightBinding
                : plan.LightBinding;
    }
    struct ClearLightBinding {
        bool Active = false;
        Sm3dl::Renderer::PicaDrawView* Draw = nullptr;
        ~ClearLightBinding() {
            if (Active) {
                Draw->LightBinding = {};
            }
        }
    } clearLightBinding{hasCustomLightBinding, &draw};
    if (!minimalView) {
        draw.CanonicalDescriptorSchemaVersion =
            plan.CanonicalIdentity.SchemaVersion;
        draw.CanonicalVertexProgramId =
            plan.CanonicalIdentity.VertexProgramId;
        draw.CanonicalFragmentProgramId =
            plan.CanonicalIdentity.FragmentProgramId;
        draw.CanonicalRasterStateId = plan.CanonicalIdentity.RasterStateId;
        draw.CanonicalPipelineId = plan.CanonicalIdentity.PipelineId;
        draw.CanonicalDynamicStateId = plan.CanonicalIdentity.DynamicStateId;
        draw.CanonicalFullRegisterStateId =
            plan.CanonicalIdentity.FullRegisterStateId;
    }
    draw.VertexShaderKey = plan.VertexShader.StateKey;
    draw.VertexShaderSource = plan.ResolvedVertexShaderSource();
    draw.VertexShaderSourceIdentity = plan.VertexShader.SourceIdentity;
    draw.PrewarmedVertexDkshKey = plan.VertexShader.PrewarmedDkshKey;
    draw.PrewarmedVertexUsedUniformBytes =
        plan.VertexShader.PrewarmedUsedUniformBytes;
    draw.VertexShaderDialectFlags = plan.VertexShader.DialectFlags;
    draw.FallbackVertexShaderSource = plan.ResolvedFallbackVertexShaderSource();
    if (!minimalView) {
        // Immutable title-owned family: the backend selects the effective program
        // after applying typed instrumentation, never by a scene/material identity.
        draw.VertexArtifacts = TitleVertexArtifacts();
    }
    // Keep TemporalVertexProgram populated even for minimalView backends:
    // deko3d's widescreen panel/fade coverage check reads
    // TemporalVertexProgram.Hooks.TransformProgram().
    if (const auto* temporalProgram = plan.VertexShader.TemporalProgram.get();
        temporalProgram != nullptr) {
        if (!scratch.HasTemporalVertexProgram ||
            scratch.LastTemporalProgramPtr != temporalProgram ||
            scratch.LastTemporalProgramId != temporalProgram->InstanceId) {
            draw.TemporalVertexProgram = {
                temporalProgram->Hooks,
                temporalProgram->PreviousRegisterState,
                temporalProgram->PreviousMainBody,
            };
            scratch.LastTemporalProgramPtr = temporalProgram;
            scratch.LastTemporalProgramId = temporalProgram->InstanceId;
            scratch.HasTemporalVertexProgram = true;
        }
    } else if (scratch.HasTemporalVertexProgram) {
        draw.TemporalVertexProgram = {};
        scratch.LastTemporalProgramPtr = nullptr;
        scratch.LastTemporalProgramId = 0U;
        scratch.HasTemporalVertexProgram = false;
    }
    if (!replaceFragmentShader) {
        draw.FragmentShaderKey = plan.FragmentShader.StateKey;
        draw.FragmentShaderSource = plan.ResolvedFragmentShaderSource();
        draw.FragmentShaderSourceIdentity =
            plan.FragmentShader.SourceIdentity;
        draw.PrewarmedFragmentDkshKey = plan.FragmentShader.PrewarmedDkshKey;
        draw.PrewarmedFragmentUsedUniformBytes =
            plan.FragmentShader.PrewarmedUsedUniformBytes;
        draw.FragmentShaderDialectFlags = plan.FragmentShader.DialectFlags;
        draw.PrewarmedFragmentStageFlags =
            plan.FragmentShader.PrewarmedStageFlags;
        if (!minimalView) {
            draw.FragmentShaderHooks = plan.FragmentShader.Hooks;
        }
        if (plan.SharedUberFragmentShaderSource != nullptr) {
            draw.UberFragmentShaderKey = plan.UberFragmentShader.StateKey;
            draw.UberFragmentShaderSource = *plan.SharedUberFragmentShaderSource;
            draw.UberFragmentShaderSourceIdentity =
                plan.UberFragmentShader.SourceIdentity;
            if (!minimalView) {
                draw.UberFragmentShaderHooks = plan.UberFragmentShader.Hooks;
            }
            scratch.HasUberFragmentShader = true;
        } else if (scratch.HasUberFragmentShader) {
            draw.UberFragmentShaderKey = 0U;
            draw.UberFragmentShaderSource = {};
            draw.UberFragmentShaderSourceIdentity = {};
            if (!minimalView) {
                draw.UberFragmentShaderHooks = {};
            }
            scratch.HasUberFragmentShader = false;
        }
    } else {
        draw.FragmentShaderKey = 0U;
        draw.FragmentShaderSource = {};
        draw.FragmentShaderSourceIdentity = {};
        draw.PrewarmedFragmentDkshKey = 0U;
        draw.PrewarmedFragmentUsedUniformBytes = 0U;
        draw.FragmentShaderDialectFlags = 0U;
        draw.PrewarmedFragmentStageFlags = 0U;
        if (!minimalView) {
            draw.FragmentShaderHooks = {};
        }
        if (scratch.HasUberFragmentShader) {
            draw.UberFragmentShaderKey = 0U;
            draw.UberFragmentShaderSource = {};
            draw.UberFragmentShaderSourceIdentity = {};
            if (!minimalView) {
                draw.UberFragmentShaderHooks = {};
            }
            scratch.HasUberFragmentShader = false;
        }
    }
    if (!minimalView) {
        draw.FragmentFeatures.SurfaceColorResponse = plan.FragmentFeatures.SurfaceColorResponse;
        draw.FragmentFeatures.SchemaVersion =
            plan.FragmentFeatures.FragmentLighting.Available()
                ? Sm3dl::Renderer::kPicaFragmentFeatureSchemaVersion
                : Sm3dl::Renderer::kPicaFragmentFeatureLegacySchemaVersion;
        draw.FragmentFeatures.FragmentLightingEnabled =
            plan.FragmentFeatures.FragmentLightingEnabled;
        draw.FragmentFeatures.FogEnabled =
            fogDisabled ? false : plan.FragmentFeatures.FogEnabled;
        draw.FragmentFeatures.FogFlip = plan.FragmentFeatures.FogFlip;
        draw.FragmentFeatures.FogMode =
            fogDisabled ? 0U : plan.FragmentFeatures.FogMode;
        draw.FragmentFeatures.FragmentLighting =
            plan.FragmentFeatures.FragmentLighting;
        scratch.HasFullViewFields = true;
    }
    draw.VertexUniformBytes = vertexUniforms;
    draw.VertexUniformBytesFrameStable =
        (overrides != nullptr && overrides->FrameStableVertexUniforms) &&
        (vertexUniforms.data() != scratch.Vertex.data());
    draw.FragmentUniformBytes = fragmentUniforms;
    draw.FragmentUniformGeneration = fragmentUniformGeneration;
    draw.VertexBindings =
        std::span<const Sm3dl::Renderer::PicaVertexBindingView>(
        bindings.data(), bindingCount);
    draw.VertexAttributes =
        std::span<const Sm3dl::Renderer::PicaVertexAttributeView>(
            attributes.data(), attributeCount);
    draw.GeometryIdentity = plan.GeometryIdentity;
    draw.GeometryContentVersion = plan.GeometryContentVersion;
    draw.GeometryIdentityAvailable =
        plan.GeometryIdentityAvailable &&
        (overrides == nullptr || overrides->VertexBindings == nullptr);
    if (!minimalView) {
        const auto semantics =
            ResolveSm3dlCmbVertexSemanticLocations(plan.State);
        draw.PositionAttributeLocation = semantics.Position;
        draw.TexCoord0AttributeLocation = semantics.TexCoord0;
    }
    draw.IndexBytes = plan.ResolvedIndexBytes();
    draw.Indexed = plan.Indexed;
    draw.IndicesAre16Bit = plan.IndicesAre16Bit;
    draw.BaseVertex = plan.BaseVertex;
    draw.VertexCount = plan.VertexCount;
    draw.Textures = std::span<const Sm3dl::Renderer::PicaTextureView>(
        textures.data(), textureCount);
    if (!plainDepthOnly && plan.LightingLuts != nullptr) {
        draw.LightingLut.PackedEntries = plan.LightingLuts->PackedEntries;
        draw.LightingLut.ContentHash = plan.LightingLuts->ContentHash;
        draw.LightingLut.ContentHashAvailable =
            plan.LightingLuts->ContentHashAvailable;
        scratch.HasLightingLut = true;
    } else if (scratch.HasLightingLut) {
        draw.LightingLut = {};
        scratch.HasLightingLut = false;
    }
    draw.Topology = SameValueEnum<Sm3dl::Renderer::PicaTopology>(
        plan.State.Topology);
    draw.CullMode = SameValueEnum<Sm3dl::Renderer::NativeCullMode>(
        plan.State.CullMode);
    draw.ViewportX = static_cast<float>(viewport.CornerX);
    draw.ViewportY = static_cast<float>(viewport.CornerY);
    draw.ViewportWidth = viewport.HalfWidth * 2.0F;
    draw.ViewportHeight = viewport.HalfHeight * 2.0F;
    // Expand the shifted viewport edge without pulling the opposite edge
    // inward so hardware [-1, +1] NDC clipping never cuts off the outer row
    // or column on either side.
    if (viewport.SubpixelShiftX < 0.0F) {
        draw.ViewportX += viewport.SubpixelShiftX;
        draw.ViewportWidth -= viewport.SubpixelShiftX;
    } else if (viewport.SubpixelShiftX > 0.0F) {
        draw.ViewportWidth += viewport.SubpixelShiftX;
    }
    if (viewport.SubpixelShiftY < 0.0F) {
        draw.ViewportY += viewport.SubpixelShiftY;
        draw.ViewportHeight -= viewport.SubpixelShiftY;
    } else if (viewport.SubpixelShiftY > 0.0F) {
        draw.ViewportHeight += viewport.SubpixelShiftY;
    }
    draw.WidescreenPlacement = viewport.WidePlacement;
    draw.WidescreenCanvasShift = viewport.WideCanvasShift;
    draw.BottomScrimAlpha = viewport.BottomScrimAlpha;
    draw.BottomScrimHeightFrac = viewport.BottomScrimHeightFrac;
    draw.GlyphOutline = viewport.GlyphOutline;
    draw.GlyphOutlineGain = viewport.GlyphOutlineGain;
    draw.DepthRange = viewport.DepthRange;
    draw.NearPlane = viewport.NearPlane;
    draw.WBuffering = !viewport.ZBuffering;
    draw.FramebufferFlipped = plan.State.Framebuffer.Flipped;
    draw.FramebufferWidth = plan.State.Framebuffer.Width;
    draw.FramebufferHeight = plan.State.Framebuffer.Height;
    draw.FramebufferColorPhysicalAddress =
        plan.State.Framebuffer.ColorPhysicalAddress;
    draw.FramebufferDepthPhysicalAddress =
        plan.State.Framebuffer.DepthPhysicalAddress;
    draw.FramebufferColorFormat = plan.State.Framebuffer.ColorFormat;
    draw.FramebufferDepthFormat = plan.State.Framebuffer.DepthFormat;
    draw.ScissorMode = static_cast<uint8_t>(plan.State.Scissor.Mode);
    draw.ScissorX1 = plan.State.Scissor.X1;
    draw.ScissorY1 = plan.State.Scissor.Y1;
    draw.ScissorX2 = plan.State.Scissor.X2;
    draw.ScissorY2 = plan.State.Scissor.Y2;
    draw.ColorWriteMask = plan.State.OutputMerger.ColorWriteMask;
    draw.FragmentOperationMode =
        plan.State.OutputMerger.FragmentOperationMode;
    draw.LogicOperation =
        SameValueEnum<Sm3dl::Renderer::PicaLogicOperation>(
            plan.State.OutputMerger.LogicOperation);
    draw.Blend.Enabled = plan.State.OutputMerger.Blend.Enabled;
    draw.Blend.EquationRgb =
        SameValueEnum<Sm3dl::Renderer::NativeBlendEquation>(
        plan.State.OutputMerger.Blend.ColorEquation);
    draw.Blend.EquationAlpha =
        SameValueEnum<Sm3dl::Renderer::NativeBlendEquation>(
        plan.State.OutputMerger.Blend.AlphaEquation);
    draw.Blend.SourceRgb =
        SameValueEnum<Sm3dl::Renderer::NativeBlendFactor>(
        plan.State.OutputMerger.Blend.SourceColor);
    draw.Blend.DestRgb =
        SameValueEnum<Sm3dl::Renderer::NativeBlendFactor>(
        plan.State.OutputMerger.Blend.DestinationColor);
    draw.Blend.SourceAlpha =
        SameValueEnum<Sm3dl::Renderer::NativeBlendFactor>(
        plan.State.OutputMerger.Blend.SourceAlpha);
    draw.Blend.DestAlpha =
        SameValueEnum<Sm3dl::Renderer::NativeBlendFactor>(
        plan.State.OutputMerger.Blend.DestinationAlpha);
    std::copy(blendConstantColor.begin(), blendConstantColor.end(),
              draw.Blend.ConstantColor);
    const auto alphaTest = DecodeSm3dlPicaAlphaTest(fragmentUniformState.FragmentControl[1]);
    draw.AlphaTestEnabled = alphaTest.Enabled;
    draw.AlphaCompare =
        SameValueEnum<Sm3dl::Renderer::PicaCompareFunction>(alphaTest.Compare);
    draw.AlphaReference = alphaTest.Reference;
    draw.DepthTestEnabled = plan.State.OutputMerger.Depth.TestEnabled;
    draw.DepthWriteEnabled = plan.State.OutputMerger.Depth.WriteEnabled;
    draw.DepthCompare =
        SameValueEnum<Sm3dl::Renderer::PicaCompareFunction>(
            plan.State.OutputMerger.Depth.Compare);
    const auto& stencil = plan.State.OutputMerger.Stencil;
    draw.Stencil.Enabled = stencil.Enabled;
    draw.Stencil.Compare =
        SameValueEnum<Sm3dl::Renderer::PicaCompareFunction>(stencil.Compare);
    draw.Stencil.Reference = stencil.Reference;
    draw.Stencil.CompareMask = stencil.CompareMask;
    draw.Stencil.WriteMask = stencil.WriteMask;
    draw.Stencil.Fail =
        SameValueEnum<Sm3dl::Renderer::PicaStencilAction>(stencil.Fail);
    draw.Stencil.DepthFail =
        SameValueEnum<Sm3dl::Renderer::PicaStencilAction>(stencil.DepthFail);
    draw.Stencil.Pass =
        SameValueEnum<Sm3dl::Renderer::PicaStencilAction>(stencil.Pass);
    draw.DepthOnly = depthOnly;
    if (depthOnly) {
        // The depth-only copy of an opaque draw (config/depth_prepass; see
        // PicaDrawView::DepthOnly): the same vertex side, a fragment program
        // without outputs, no colour.
        static const auto depthOnlyIdentity =
            Sm3dl::Renderer::IdentifyPicaShaderSource(
                Fast::Renderer3ds::kPicaDepthOnlyFragmentSource);
#if !defined(__SWITCH__)
        static const char* const kGreenSource =
            "#version 450\nlayout(location = 0) out vec4 pica_color;\nvoid main() { pica_color = vec4(0.0, 1.0, 0.0, 1.0); }\n";
        static const auto greenIdentity = Sm3dl::Renderer::IdentifyPicaShaderSource(kGreenSource);
#endif
        if (green && !realFragment) {
#if !defined(__SWITCH__)
            draw.FragmentShaderKey = 0xD3E9740000000002ULL;
            draw.FragmentShaderSource = kGreenSource;
            draw.FragmentShaderSourceIdentity = greenIdentity;
            draw.PrewarmedFragmentDkshKey = 0U;
            draw.PrewarmedFragmentUsedUniformBytes = 0U;
            draw.FragmentShaderDialectFlags = 0U;
            draw.PrewarmedFragmentStageFlags = 0U;
#endif
        } else if (!realFragment) {
            draw.FragmentShaderKey = 0xD3E9740000000001ULL;
            draw.FragmentShaderSource = Fast::Renderer3ds::kPicaDepthOnlyFragmentSource;
            draw.FragmentShaderSourceIdentity = depthOnlyIdentity;
            draw.PrewarmedFragmentDkshKey = 0U;
            draw.PrewarmedFragmentUsedUniformBytes = 0U;
            draw.FragmentShaderDialectFlags = 0U;
            draw.PrewarmedFragmentStageFlags = 0U;
        }
        draw.ColorWriteMask = 0U;
        draw.Blend.Enabled = false;
        draw.AlphaTestEnabled = false;
        draw.LogicOperation = Sm3dl::Renderer::PicaLogicOperation::Copy;
    }
    if (timing != nullptr) {
        const auto now = Clock::now();
        timing->ViewConstructionSeconds +=
            std::chrono::duration<double>(now - phaseStart).count();
        phaseStart = now;
    }
    const bool submitted = consume(draw);
    if (timing != nullptr) {
        timing->BackendSubmissionSeconds +=
            std::chrono::duration<double>(Clock::now() - phaseStart).count();
    }
    return submitted;
}

} // namespace

Sm3dlPicaAlphaTest DecodeSm3dlPicaAlphaTest(uint32_t alphaTestRegister) {
    return {
        (alphaTestRegister & 1U) != 0U,
        static_cast<uint8_t>((alphaTestRegister >> 4U) & 7U),
        static_cast<uint8_t>((alphaTestRegister >> 8U) & 0xFFU),
    };
}

void SetPicaDistanceFogStrengthPercent(uint32_t percent) noexcept {
    gDistanceFogStrengthPercent.store(std::min<uint32_t>(percent, 100U),
                                      std::memory_order_relaxed);
}

uint32_t PicaDistanceFogStrengthPercent() noexcept {
    const uint32_t configured =
        gDistanceFogStrengthPercent.load(std::memory_order_relaxed);
    if (Fast::PicaAbCycle::Toggled(Fast::PicaAbCycle::kDisableFog)) {
        return configured == 0U ? 100U : 0U;
    }
    return configured;
}

void SetPicaDistanceFogEnabled(bool enabled) noexcept {
    SetPicaDistanceFogStrengthPercent(enabled ? 100U : 0U);
}

bool PicaDistanceFogDisabled() noexcept {
    return PicaDistanceFogStrengthPercent() == 0U;
}

bool SubmitSm3dlPicaVulkanDrawPlan(
    Sm3dl::Renderer::PicaRenderBackend& renderingApi,
    const Sm3dlPicaVulkanDrawPlan& plan, std::string* error,
    uint64_t renderTargetNamespace,
    const Sm3dlPicaVulkanDrawOverrides* overrides,
    Sm3dlPicaVulkanDrawBridgeTiming* timing) {
    return WithSm3dlPicaVulkanDrawView(
        plan, error, renderTargetNamespace, overrides, timing, true,
        renderingApi.UsesMinimalPicaDrawView(),
        [&](const Sm3dl::Renderer::PicaDrawView& draw) {
            return renderingApi.SubmitPicaDraw(draw, error);
        });
}

bool PrepareSm3dlPicaVulkanSequenceDraw(
    Sm3dl::Renderer::PicaRenderBackend& renderingApi,
    const Sm3dlPicaVulkanDrawPlan& plan, std::string* error,
    uint64_t renderTargetNamespace,
    const Sm3dlPicaVulkanDrawOverrides* overrides) {
    // Preparation consumers inspect more than shadow alpha testing: grass
    // classifies explicit/twin sources and evaluates alpha-blended overlays.
    // Preserve the same texture identities, payloads and TEV/uniform state as
    // submission, including opaque and non-alpha-tested transparent draws.
    return WithSm3dlPicaVulkanDrawView(
        plan, error, renderTargetNamespace, overrides, nullptr, true, false,
        [&](const Sm3dl::Renderer::PicaDrawView& draw) {
            return renderingApi.PreparePicaSequenceDraw(draw, error);
        });
}

bool SubmitSm3dlPicaVulkanDisplayTransfer(
    Sm3dl::Renderer::PicaRenderBackend& renderingApi,
    const Sm3dlPicaDisplayTransferSubmission& submission,
    bool present, std::string* error, uint64_t renderTargetNamespace,
    bool materializeGuest,
    Sm3dl::Renderer::PicaPresentationMode presentationMode,
    bool sharedColorTarget) {
    const auto& transfer = submission.Transfer;
    Sm3dl::Renderer::PicaDisplayTransferView view;
    view.CompletionId = submission.CompletionId;
    view.RenderTargetNamespace = renderTargetNamespace;
    view.InputPhysicalAddress = submission.InputPhysicalAddress;
    view.OutputPhysicalAddress = submission.OutputPhysicalAddress;
    view.InputLineOffset = submission.InputLineOffset;
    view.InputCopyReferences = submission.InputCopyReferences;
    view.ScanoutCropX = submission.ScanoutCropX;
    view.ScanoutCropY = submission.ScanoutCropY;
    view.ScanoutCropWidth = submission.ScanoutCropWidth;
    view.ScanoutCropHeight = submission.ScanoutCropHeight;
    view.ScanoutSourceX = submission.ScanoutSourceX;
    view.ScanoutSourceY = submission.ScanoutSourceY;
    view.ScanoutSourceWidth = submission.ScanoutSourceWidth;
    view.ScanoutSourceHeight = submission.ScanoutSourceHeight;
    view.PictureInPictureHeightFraction = submission.PictureInPictureHeightFraction;
    view.PresentRectX = submission.PresentRectX;
    view.PresentRectY = submission.PresentRectY;
    view.PresentRectWidth = submission.PresentRectWidth;
    view.PresentRectHeight = submission.PresentRectHeight;
    view.PresentRoundMask = submission.PresentRoundMask;
    view.SharedColorTarget = sharedColorTarget;
    view.InputWidth = static_cast<uint16_t>(transfer.InputSize & 0xFFFFU);
    view.InputHeight = static_cast<uint16_t>(transfer.InputSize >> 16U);
    const uint16_t declaredOutputWidth =
        static_cast<uint16_t>(transfer.OutputSize & 0xFFFFU);
    const uint16_t declaredOutputHeight =
        static_cast<uint16_t>(transfer.OutputSize >> 16U);
    const uint32_t scaling = (transfer.Flags >> 24U) & 3U;
    view.OutputWidth = static_cast<uint16_t>(
        declaredOutputWidth >> (scaling != 0U ? 1U : 0U));
    view.OutputHeight = static_cast<uint16_t>(
        declaredOutputHeight >> (scaling == 2U ? 1U : 0U));
    view.Flags = transfer.Flags;
    view.TextureCopyBytes = transfer.TextureCopyBytes;
    view.AfterDrawSubmissionId = submission.AfterDrawSubmissionId;
    view.MaterializeGuest = materializeGuest;
    if (transfer.TextureCopyBytes != 0U) {
        view.OutputWidth = declaredOutputWidth;
        view.OutputHeight = declaredOutputHeight;
    }
    view.Present = present;
    view.PresentationMode = presentationMode;
    return renderingApi.SubmitPicaDisplayTransfer(view, error);
}

bool ClearSm3dlPicaVulkanRenderTarget(
    Sm3dl::Renderer::PicaRenderBackend& renderingApi,
    uint64_t renderTargetNamespace,
    uint32_t colorPhysicalAddress, std::string* error) {
    return renderingApi.ClearPicaRenderTarget(
        renderTargetNamespace, colorPhysicalAddress, error);
}

bool SubmitSm3dlPicaVulkanMemoryFill(
    Sm3dl::Renderer::PicaRenderBackend& renderingApi,
    const Sm3dlPicaMemoryFillSubmission& submission,
    std::string* error, uint64_t renderTargetNamespace) {
    Sm3dl::Renderer::PicaMemoryFillView view;
    view.RenderTargetNamespace = renderTargetNamespace;
    view.StartPhysicalAddress = submission.StartPhysicalAddress;
    view.EndPhysicalAddress = submission.EndPhysicalAddress;
    view.Value = submission.Value;
    view.Control = submission.Control;
    return renderingApi.SubmitPicaMemoryFill(view, error);
}

} // namespace Sm3dlNativeGame
