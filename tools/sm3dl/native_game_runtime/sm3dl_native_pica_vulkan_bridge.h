#pragma once

#include "sm3dl/renderer/pica_render_backend.h"
#include "fast/renderer/pass_shader_artifact.h"
#include "sm3dl_native_pica_submission.h"
#include "sm3dl_native_pica_vulkan_plan.h"

#include <string>

namespace Sm3dlNativeGame {
std::span<const Fast::Renderer3ds::PicaVertexArtifact> NativePicaVertexProgramFamily();
// Shadow-caster and surface-lighting vertex programs derived from the family.
std::span<const Fast::Renderer::PassShaderArtifact> NativePicaTitlePassPrograms();

struct Sm3dlPicaVulkanDrawBridgeTiming {
    double UniformPackingSeconds = 0.0;
    double ViewConstructionSeconds = 0.0;
    double BackendSubmissionSeconds = 0.0;
};

// PICA alpha-test register (0x104): enable bit, compare function, reference.
struct Sm3dlPicaAlphaTest {
    bool Enabled = false;
    uint8_t Compare = 1U; // Always
    uint8_t Reference = 0U;
};
Sm3dlPicaAlphaTest DecodeSm3dlPicaAlphaTest(uint32_t alphaTestRegister);

// Live distance-fog strength slider (0..100%, default 100%). Disabling (0%)
// substitutes an identity fog LUT and clears the parametric fog mode bit;
// intermediate strengths (1..99%) scale the fog LUT smoothly toward identity
// so precompiled shader packs remain 100% cache-hit with zero recompilation.
void SetPicaDistanceFogStrengthPercent(uint32_t percent) noexcept;
[[nodiscard]] uint32_t PicaDistanceFogStrengthPercent() noexcept;
void SetPicaDistanceFogEnabled(bool enabled) noexcept;
[[nodiscard]] bool PicaDistanceFogDisabled() noexcept;

// Fast scan of active 4-row float uniform pages (bit p = rows 4p..4p+3) for
// IEEE NaN/Inf values so FastVertexMul draws cleanly fall back to accurate
// PICA sanitize_mul semantics when unused bone/uniform rows hold non-finite bits.
[[nodiscard]] bool HasNonFiniteSm3dlPicaVertexFloatUniforms(
    const Sm3dlPicaVertexUniformState& uniforms,
    uint32_t nonZeroPageMask = 0x00FFFFFFU) noexcept;

bool SubmitSm3dlPicaVulkanDrawPlan(
    Sm3dl::Renderer::PicaRenderBackend& renderingApi,
    const Sm3dlPicaVulkanDrawPlan& plan,
    std::string* error = nullptr,
    uint64_t renderTargetNamespace = 0,
    const Sm3dlPicaVulkanDrawOverrides* overrides = nullptr,
    Sm3dlPicaVulkanDrawBridgeTiming* timing = nullptr);

// Hands a draw of the published sequence to the backend ahead of execution
// (vertex side; fragment uniforms and textures too when the alpha test is
// enabled or the backend asks for them); the draw is still submitted later
// in native order.
bool PrepareSm3dlPicaVulkanSequenceDraw(
    Sm3dl::Renderer::PicaRenderBackend& renderingApi,
    const Sm3dlPicaVulkanDrawPlan& plan,
    std::string* error = nullptr,
    uint64_t renderTargetNamespace = 0,
    const Sm3dlPicaVulkanDrawOverrides* overrides = nullptr);

bool SubmitSm3dlPicaVulkanDisplayTransfer(
    Sm3dl::Renderer::PicaRenderBackend& renderingApi,
    const Sm3dlPicaDisplayTransferSubmission& transfer,
    bool present,
    std::string* error = nullptr,
    uint64_t renderTargetNamespace = 0,
    bool materializeGuest = false,
    Sm3dl::Renderer::PicaPresentationMode presentationMode =
        Sm3dl::Renderer::PicaPresentationMode::Replace,
    bool sharedColorTarget = false);

bool ClearSm3dlPicaVulkanRenderTarget(
    Sm3dl::Renderer::PicaRenderBackend& renderingApi,
    uint64_t renderTargetNamespace,
    uint32_t colorPhysicalAddress, std::string* error = nullptr);

bool SubmitSm3dlPicaVulkanMemoryFill(
    Sm3dl::Renderer::PicaRenderBackend& renderingApi,
    const Sm3dlPicaMemoryFillSubmission& fill,
    std::string* error = nullptr,
    uint64_t renderTargetNamespace = 0);

} // namespace Sm3dlNativeGame
