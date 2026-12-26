// deko3d PICA path, package 5 (docs/DEKO3D_PROGRESSO.md): render targets,
// fills and clears, pipeline state, the draw, display transfers and the
// scanout. Behaviour follows the GL backend (gfx_opengl_pica.cpp,
// SubmitPicaDraw / SubmitPicaDisplayTransfer / ClearPicaRenderTarget /
// SubmitPicaMemoryFill); the pure decisions are in
// fast/backends/gfx_deko3d_pica_pipeline.h.
//
// Not here yet (documented in DEKO3D_PROGRESSO.md): Shadow2D producers
// (skipped, counted), dynamic resolution, the post-processing chain
// (FXAA/SMAA/EASU/RCAS), the widescreen menu corner passes and the
// relocated-menu nearest sampling.
#include "fast/backends/gfx_deko3d.h"
#include "fast/backends/pica_ab_cycle.h"

#if defined(__SWITCH__)
#include "fast/sm3dl/gl_widescreen_menu_policy.h"
#include "fast/sm3dl/gl_widescreen_policy.h"
#include "sm3dl/renderer/ui_presentation_layout.h"
#include "fast/sm3dl/pica_uniform_layout.h"
#include "fast/renderer3ds/pica_draw_coverage.h"
#include "fast/backends/gfx_deko3d_shader_pack.h"
#include "fast/backends/pica_widescreen_placement.h"
#include "gfx_deko3d_api.h"
#include "gfx_deko3d_scanout_dksh.h"
#include "gfx_opengl_pica_scale.h"
#include "gfx_opengl_pica_uniform_trim.h"
#include "fast/backends/gl_pica_dynamic_scale.h"

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include <switch.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>

namespace Fast {
using WindowAcquireHook = void (*)(bool after);
WindowAcquireHook GetWindowAcquireHook();

namespace {
using namespace Fast::Deko3d;

// The pure header returns deko3d's enum values.
static_assert(DkCompareOp_Never == 1 && DkCompareOp_Always == 8 && DkCompareOp_Lequal == 4);
static_assert(DkStencilOp_Keep == 1 && DkStencilOp_DecrWrap == 8);
static_assert(DkLogicOp_Copy == kDekoLogicOpCopy && DkLogicOp_Set == 15 && DkLogicOp_Nand == 14);
static_assert(DkBlendOp_Add == 1 && DkBlendOp_Max == 5);
static_assert(DkBlendFactor_SrcAlphaSaturate == 11 && DkBlendFactor_InvConstAlpha == (4 | 0x20));
static_assert(DkPrimitive_Triangles == 4 && DkPrimitive_TriangleStrip == 5 && DkPrimitive_TriangleFan == 6);

// Keys of the built-in scanout stages in the ShaderStore (not text hashes).
constexpr uint64_t kScanoutVertexKey = 0xDE0C3D5CA0000001ULL;
constexpr uint64_t kScanoutFragmentKey = 0xDE0C3D5CA0000002ULL;
constexpr uint64_t kDepthOnlyFragmentKey = 0xDE0C3D5CA0000003ULL;
constexpr uint64_t kScanoutFxaaFragmentKey = 0xDE0C3D5CA0000004ULL;
constexpr uint64_t kScanoutRoundFragmentKey = 0xDE0C3D5CA0000006ULL;
constexpr uint64_t kScanoutPostFragmentKey = 0xDE0C3D5CA0000008ULL;
constexpr uint64_t kScanoutBloomDownFragmentKey = 0xDE0C3D5CA0000009ULL;
constexpr uint64_t kScanoutBloomBlurFragmentKey = 0xDE0C3D5CA000000AULL;
constexpr uint64_t kScanoutAoFragmentKey = 0xDE0C3D5CA000000BULL;
constexpr uint64_t kScanoutXbrzFreescaleFragmentKey = 0xDE0C3D5CA000000CULL;
constexpr uint64_t kScanoutDepthResolveFragmentKey = 0xDE0C3D5CA000000DULL;

std::optional<std::string> ReadConfigFirstLine(std::string_view configName) {
    if (!ConfigFilePresent(configName)) {
        return std::nullopt;
    }
    std::string rel("config/");
    rel.append(configName.data(), configName.size());
    std::ifstream file(SwitchPath(rel));
    std::string text;
    if (!file || !std::getline(file, text)) {
        return std::nullopt;
    }
    return text;
}

// Same files and limits as the GL backend's ReadPicaGlResolutionScale.
float ReadResolutionScale() {
    const auto docked = ReadConfigFirstLine("resolution_scale_docked");
    const auto common = ReadConfigFirstLine("resolution_scale");
    const float scale = PicaGlScale::SelectDeko3dResolutionScale(
        docked ? &*docked : nullptr, common ? &*common : nullptr,
        appletGetOperationMode() == AppletOperationMode_Console);
    return PicaGlScale::FitResolutionScale(scale, 16384);
}

DkScissor ToDkScissor(const PicaRect& rect, uint32_t width, uint32_t height) {
    const PicaRect clipped = ClipPicaRect(rect, width, height);
    return {static_cast<uint32_t>(clipped.X), static_cast<uint32_t>(clipped.Y), static_cast<uint32_t>(clipped.Width),
            static_cast<uint32_t>(clipped.Height)};
}

[[nodiscard]] inline bool DkAttribsEqual(
    const std::array<DkVtxAttribState, kPicaVertexAttributeCount>& a,
    const std::array<DkVtxAttribState, kPicaVertexAttributeCount>& b) noexcept {
    static_assert(sizeof(a) == 64U);
    const auto* pa = reinterpret_cast<const uint8_t*>(a.data());
    const auto* pb = reinterpret_cast<const uint8_t*>(b.data());
#if defined(__aarch64__) && defined(__ARM_NEON)
    const uint8x16_t d0 = veorq_u8(vld1q_u8(pa), vld1q_u8(pb));
    const uint8x16_t d1 = veorq_u8(vld1q_u8(pa + 16U), vld1q_u8(pb + 16U));
    const uint8x16_t d2 = veorq_u8(vld1q_u8(pa + 32U), vld1q_u8(pb + 32U));
    const uint8x16_t d3 = veorq_u8(vld1q_u8(pa + 48U), vld1q_u8(pb + 48U));
    return vmaxvq_u32(vreinterpretq_u32_u8(vorrq_u8(vorrq_u8(d0, d1), vorrq_u8(d2, d3)))) == 0U;
#else
    uint64_t diff = 0U;
    for (size_t offset = 0U; offset < 64U; offset += 8U) {
        uint64_t wa = 0U;
        uint64_t wb = 0U;
        std::memcpy(&wa, pa + offset, 8U);
        std::memcpy(&wb, pb + offset, 8U);
        diff |= (wa ^ wb);
    }
    return diff == 0U;
#endif
}

[[nodiscard]] inline bool DkBuffersEqual(
    const std::array<DkVtxBufferState, kPicaVertexAttributeCount>& a,
    const std::array<DkVtxBufferState, kPicaVertexAttributeCount>& b, uint32_t bufferCount) noexcept {
    static_assert(sizeof(DkVtxBufferState) == 8U);
    const auto* pa = reinterpret_cast<const uint8_t*>(a.data());
    const auto* pb = reinterpret_cast<const uint8_t*>(b.data());
    uint64_t diff = 0U;
    for (uint32_t index = 0U; index < bufferCount; ++index) {
        uint64_t wa = 0U;
        uint64_t wb = 0U;
        std::memcpy(&wa, pa + static_cast<size_t>(index) * 8U, 8U);
        std::memcpy(&wb, pb + static_cast<size_t>(index) * 8U, 8U);
        diff |= (wa ^ wb);
    }
    return diff == 0U;
}

[[nodiscard]] inline bool Float4BitEqual(const float* a, const float* b) noexcept {
    uint64_t a0 = 0U;
    uint64_t a1 = 0U;
    uint64_t b0 = 0U;
    uint64_t b1 = 0U;
    std::memcpy(&a0, a, 8U);
    std::memcpy(&a1, a + 2, 8U);
    std::memcpy(&b0, b, 8U);
    std::memcpy(&b1, b + 2, 8U);
    return ((a0 ^ b0) | (a1 ^ b1)) == 0U;
}
} // namespace

void GfxRenderingAPIDeko3d::InitPica() {
    mWidescreenMenus = Sm3dl::GlWidescreenMenusEnabled();
    float widescreen = 1.0F;
    if (Sm3dl::GlWidescreenEnabled()) {
        widescreen = Sm3dl::GlWidescreenFactor(mDevice.Width(), mDevice.Height());
    }
    mTargets.Init(mDevice, mResources, ReadResolutionScale(), widescreen);
    const bool docked = appletGetOperationMode() == AppletOperationMode_Console;
    mTargets.SetDocked(docked);
    mResources.SetDocked(docked);
    if (const auto lean = ReadConfigFirstLine("gl_lean")) {
        mPicaLean = PicaGlScale::ParseLeanSetting(*lean, true);
    }
    if (const auto invert = ReadConfigFirstLine("deko3d_cull_invert")) {
        mCullInvert = invert->empty() || (*invert)[0] != '0';
    }
    if (const auto flip = ReadConfigFirstLine("deko3d_flip_y")) {
        mFlipY = flip->empty() || (*flip)[0] != '0';
    }
    if (const auto dock = ReadConfigFirstLine("deko3d_dynamic_dock")) {
        mDynamicDock = dock->empty() || (*dock)[0] != '0';
    }
    if (const auto leanBar = ReadConfigFirstLine("deko3d_lean_barriers")) {
        mLeanBarriers = leanBar->empty() || (*leanBar)[0] != '0';
    }
    if (const auto blitBar = ReadConfigFirstLine("deko3d_blit_barrier")) {
        mBlitBarrier = blitBar->empty() || (*blitBar)[0] != '0';
    }
    if (const auto direct = ReadConfigFirstLine("deko3d_direct_scanout")) {
        mDirectScanout = direct->empty() || (*direct)[0] != '0';
    }
    if (const auto dedupe = ReadConfigFirstLine("deko3d_depth_fill_dedupe")) {
        mDepthFillDedupe = dedupe->empty() || (*dedupe)[0] != '0';
    }
    if (const auto barrier = ReadConfigFirstLine("deko3d_scanout_barrier")) {
        mScanoutBarrier = barrier->find("full") != std::string::npos ? DkBarrier_Full : DkBarrier_Fragments;
    }
    if (const auto vertexMode = ReadConfigFirstLine("shader_compile_vertex")) {
        mVertexCompile = Deko3d::ParseVertexCompilePolicy(*vertexMode);
    }
    switch (mVertexCompile.Mode) {
    case Deko3d::VertexCompileMode::Skip:
        Deko3d::Log("programs: vertex stages the console compiles: in the background, draws skipped meanwhile");
        break;
    case Deko3d::VertexCompileMode::Wait:
        Deko3d::Log("programs: vertex stages the console compiles: the picture waits at most %u ms per frame, "
                    "then draws are skipped until they are ready",
                    mVertexCompile.WaitBudgetMs);
        break;
    case Deko3d::VertexCompileMode::Block:
        Deko3d::Log("programs: vertex stages the console compiles: the picture waits");
        break;
    }
    if (const auto drop = ReadConfigFirstLine("deko3d_alpha_zero_drop")) {
        mAlphaZeroDrop = Deko3d::ResolveDeko3dAlphaZeroDrop(true, *drop);
    } else if (const char* envDrop = std::getenv("SM3DL_GL_ALPHA_ZERO_DROP");
               envDrop != nullptr && *envDrop != '\0') {
        mAlphaZeroDrop = Deko3d::ResolveDeko3dAlphaZeroDrop(true, envDrop);
    } else {
        mAlphaZeroDrop = Deko3d::ResolveDeko3dAlphaZeroDrop(false, {});
    }
    {
        // ReadConfigFirstLine gives nothing for an empty file (the switches above
        // need content; port/stage-switch.sh writes "1"). Support both
        // config/deko3d_early_submit_draws (preferred diagnostic override) and
        // config/deko3d_early_submit (legacy); default is 64U.
        const bool drawsPresent = ConfigFilePresent("deko3d_early_submit_draws") &&
                                  std::ifstream(SwitchPath("config/deko3d_early_submit_draws")).good();
        const bool legacyPresent = !drawsPresent && ConfigFilePresent("deko3d_early_submit") &&
                                   std::ifstream(SwitchPath("config/deko3d_early_submit")).good();
        const bool present = drawsPresent || legacyPresent;
        const auto early = drawsPresent
                               ? ReadConfigFirstLine("deko3d_early_submit_draws")
                               : (legacyPresent ? ReadConfigFirstLine("deko3d_early_submit") : std::nullopt);
        mEarlySubmitDraws =
            Deko3d::ResolveDeko3dEarlySubmitDraws(present, early.has_value() ? *early : std::string());
        Deko3d::Log("pica: early submit %u draws per part (0: the scene goes to the GPU in one piece)",
                    mEarlySubmitDraws);
    }
    Deko3d::Log("pica: direct scanout %d (barrier %d), depth fill dedupe %d, alpha zero drop %d",
                mDirectScanout ? 1 : 0, static_cast<int>(mScanoutBarrier), mDepthFillDedupe ? 1 : 0,
                mAlphaZeroDrop ? 1 : 0);
    if (const auto barrier = ReadConfigFirstLine("deko3d_barrier")) {
        mImageBarrierMode = DkBarrier_None;
        mImageBarrierFlags = 0U;
        const auto has = [&](const char* word) { return barrier->find(word) != std::string::npos; };
        if (has("full")) {
            mImageBarrierMode = DkBarrier_Full;
        } else if (has("primitives")) {
            mImageBarrierMode = DkBarrier_Primitives;
        } else if (has("fragments")) {
            mImageBarrierMode = DkBarrier_Fragments;
        }
        mImageBarrierFlags |= has("image") ? static_cast<uint32_t>(DkInvalidateFlags_Image) : 0U;
        mImageBarrierFlags |= has("descriptors") ? static_cast<uint32_t>(DkInvalidateFlags_Descriptors) : 0U;
        mImageBarrierFlags |= has("shader") ? static_cast<uint32_t>(DkInvalidateFlags_Shader) : 0U;
        mImageBarrierFlags |= has("l2") ? static_cast<uint32_t>(DkInvalidateFlags_L2Cache) : 0U;
        Deko3d::Log("pica: image barrier \"%s\" (mode %d, flags %x)", barrier->c_str(),
                    static_cast<int>(mImageBarrierMode), mImageBarrierFlags);
    }
    if (const auto fxaa = ReadConfigFirstLine("fxaa")) {
        mFxaa = fxaa->empty() || (*fxaa)[0] != '0';
    }
    if (const auto grade = ReadConfigFirstLine("post_grade")) {
        mGrade = grade->empty() || (*grade)[0] != '0';
    }
    if (const auto bloom = ReadConfigFirstLine("post_bloom")) {
        mBloom = bloom->empty() || (*bloom)[0] != '0';
    }
    if (const auto ao = ReadConfigFirstLine("post_ao")) {
        mAo = ao->empty() || (*ao)[0] != '0';
    }
    if (const auto noHud = ReadConfigFirstLine("post_nohud")) {
        mPostNoHud = noHud->empty() || (*noHud)[0] != '0';
    }
    if (const auto repaint = ReadConfigFirstLine("post_repaint")) {
        mPostRepaint = repaint->empty() || (*repaint)[0] != '0';
    }
    if (const auto tune = ReadConfigFirstLine("post_tune")) {
        mPostTuning = ParsePicaPostTuning(*tune);
        Deko3d::Log("pica: post tune \"%s\": lift %.3f gi %.3f gisat %.3f gifade %.3f ao %.3f r %.2f k %.2f max %.3f "
                    "light %.2f depth %u debug %u",
                    tune->c_str(), static_cast<double>(mPostTuning.Lift),
                    static_cast<double>(mPostTuning.GiStrength), static_cast<double>(mPostTuning.GiSaturation),
                    static_cast<double>(mPostTuning.GiBlackFade), static_cast<double>(mPostTuning.Ao),
                    static_cast<double>(mPostTuning.AoRadius), static_cast<double>(mPostTuning.AoGain),
                    static_cast<double>(mPostTuning.AoMaxRelative), static_cast<double>(mPostTuning.AoLightReduce),
                    mPostTuning.AoDepthMode, mPostTuning.Debug);
        Deko3d::Log("pica: post tune grade: exposure %.4f gamma %.3f sat %.3f vib %.3f cas %.2f/%.3f bloom %.3f "
                    "bloomth %.2f lightroom %.2f",
                    static_cast<double>(mPostTuning.Exposure), static_cast<double>(mPostTuning.Gamma),
                    static_cast<double>(mPostTuning.Saturation), static_cast<double>(mPostTuning.Vibrance),
                    static_cast<double>(mPostTuning.SharpenStrength), static_cast<double>(mPostTuning.SharpenLimit),
                    static_cast<double>(mPostTuning.BloomMix), static_cast<double>(mPostTuning.BloomThreshold),
                    static_cast<double>(mPostTuning.LightroomStrength));
    }
    Deko3d::Log("pica: remaster depth AO configured %d (strength %.2f, radius %.2f native px)", mAo ? 1 : 0,
                static_cast<double>(mPostTuning.Ao), static_cast<double>(mPostTuning.AoRadius));
    Deko3d::Log("pica: remaster pass at HUD-less transfers %d", mPostNoHud ? 1 : 0);
    Deko3d::Log("pica: remaster pass re-armed by full-viewport copy repaints %d", mPostRepaint ? 1 : 0);
    {
        const bool msaaConfigPresent = ConfigFilePresent("deko3d_msaa") &&
                                       std::ifstream(SwitchPath("config/deko3d_msaa")).good();
        const auto msaaLine = msaaConfigPresent ? ReadConfigFirstLine("deko3d_msaa") : std::nullopt;
        mMsaaConfigMode = Deko3d::ParseDeko3dMsaaConfig(
            Deko3d::DefaultDeko3dMsaaMode(), msaaConfigPresent,
            msaaLine.has_value() ? std::string_view(*msaaLine) : std::string_view{});
        const auto initRemaster = PicaAbCycle::CurrentRemasterSwitches(mGrade, mBloom, mAo);
        const bool initDepthSampling =
            initRemaster.Grade &&
            ((initRemaster.Ao && (mPostTuning.Ao > 0.0F || mPostTuning.AoShine > 0.0F)) ||
             (mPostTuning.CasFarFade > 0.0F && mPostTuning.SharpenStrength > 0.0F &&
              mPostTuning.AoDepthMode <= 1U));
        const uint8_t initMsaaSamples =
            Deko3d::ResolveDeko3dMsaaSamples(mMsaaConfigMode, docked, initDepthSampling);
        (void)mTargets.SetMsaaSamples(initMsaaSamples);
        Deko3d::Log("targets: msaa %s (%s, mode=%u, depth_sampling=%d)",
                    initMsaaSamples == 8U ? "8x"
                                          : (initMsaaSamples == 4U ? "4x" : (initMsaaSamples == 2U ? "2x" : "off")),
                    docked ? "docked" : "handheld", static_cast<unsigned>(mMsaaConfigMode),
                    initDepthSampling ? 1 : 0);
    }
    PicaSamplerKey linear;
    linear.MinLinear = true;
    linear.MagLinear = true;
    mLinearClampSampler = mResources.SamplerSlot(linear);
    mNearestClampSampler = mResources.SamplerSlot(PicaSamplerKey{});
    mScanoutVertex = mShaders.Embedded(kScanoutVertexKey, std::span<const uint8_t>(kScanoutVertexDksh));
    mScanoutFragment = mShaders.Embedded(kScanoutFragmentKey, std::span<const uint8_t>(kScanoutFragmentDksh));
    mScanoutFxaaFragment =
        mShaders.Embedded(kScanoutFxaaFragmentKey, std::span<const uint8_t>(kScanoutFxaaFragmentDksh));
    mDepthOnlyFragment = mShaders.Embedded(kDepthOnlyFragmentKey, std::span<const uint8_t>(kDepthOnlyFragmentDksh));
    mScanoutRoundFragment =
        mShaders.Embedded(kScanoutRoundFragmentKey, std::span<const uint8_t>(kScanoutRoundFragmentDksh));
    mScanoutPostFragment =
        mShaders.Embedded(kScanoutPostFragmentKey, std::span<const uint8_t>(kScanoutPostFragmentDksh));
    mScanoutAoFragment =
        mShaders.Embedded(kScanoutAoFragmentKey, std::span<const uint8_t>(kScanoutAoFragmentDksh));
    mScanoutBloomDownFragment =
        mShaders.Embedded(kScanoutBloomDownFragmentKey, std::span<const uint8_t>(kScanoutBloomDownFragmentDksh));
    mScanoutBloomBlurFragment =
        mShaders.Embedded(kScanoutBloomBlurFragmentKey, std::span<const uint8_t>(kScanoutBloomBlurFragmentDksh));
    mScanoutXbrzFreescaleFragment = mShaders.Embedded(
        kScanoutXbrzFreescaleFragmentKey, std::span<const uint8_t>(kScanoutXbrzFreescaleFragmentDksh));
    mScanoutDepthResolveFragment = mShaders.Embedded(
        kScanoutDepthResolveFragmentKey, std::span<const uint8_t>(kScanoutDepthResolveFragmentDksh));
    const bool scaleForceReady = mScanoutVertex != nullptr && mScanoutXbrzFreescaleFragment != nullptr;
    mResources.SetGpuScaleForceShadersReady(scaleForceReady);
    Deko3d::Log("pica: remaster bloom %s, configured %d; half-res ao %s, configured %d; gpu xbrz %s",
                (mScanoutBloomDownFragment != nullptr && mScanoutBloomBlurFragment != nullptr) ? "ready" : "MISSING",
                mBloom ? 1 : 0, mScanoutAoFragment != nullptr ? "ready" : "MISSING", mAo ? 1 : 0,
                scaleForceReady ? "ready" : "MISSING");
    Deko3d::Log("pica: scanout shaders %s (fxaa %s, configured %d; post grade %s, configured %d), cull invert %d, "
                "flip y %d, lean %d",
                mScanoutVertex != nullptr && mScanoutFragment != nullptr ? "ready" : "MISSING",
                mScanoutFxaaFragment != nullptr ? "ready" : "MISSING", mFxaa ? 1 : 0,
                mScanoutPostFragment != nullptr ? "ready" : "MISSING", mGrade ? 1 : 0,
                mCullInvert ? 1 : 0, mFlipY ? 1 : 0, mPicaLean ? 1 : 0);
}

void GfxRenderingAPIDeko3d::BindMultisampleMode(uint8_t samples) {
    const uint8_t normalized = (samples == 8U || samples == 4U || samples == 2U) ? samples : 1U;
    if (mDrawState.MultisampleValid && mDrawState.MultisampleSamples == normalized) {
        return;
    }
    const DkMultisampleState ms = Deko3d::MakeDkMultisampleState(normalized);
    dkCmdBufBindMultisampleState(mDevice.Cmd(), &ms);
    mDrawState.MultisampleValid = true;
    mDrawState.MultisampleSamples = normalized;
}

bool GfxRenderingAPIDeko3d::ResolvePicaTargetMsaaIfDirty(PicaTarget& target, bool exitMsaa) {
    bool resolved = false;
    if (target.MsaaColorDirty) {
        MarkDrawRun();
        resolved = mTargets.ResolveMsaaIfDirty(target);
    }
    if (exitMsaa && target.MsaaActive) {
        target.MsaaActive = false;
        target.ColorClearValid = false;
        if (mBoundTarget == &target && mBoundTargetIsMsaa) {
            mBoundTarget = nullptr;
            mBoundDepth = nullptr;
            mBoundTargetIsMsaa = false;
            mBoundDepthIsMsaa = false;
        }
    }
    return resolved;
}

void GfxRenderingAPIDeko3d::BindPicaTarget(PicaTarget& target, PicaDepthTarget* depth) {
    const bool wantMsaa =
        target.MsaaActive && target.MsaaSamples > 1U && target.MsaaMemory != nullptr &&
        (depth == nullptr || (depth->MsaaSamples == target.MsaaSamples && depth->MsaaMemory != nullptr));
    const uint8_t samples = wantMsaa ? target.MsaaSamples : 1U;
    if (depth != nullptr) {
        if (!wantMsaa && depth->Pending1xClear) {
            // Materialize deferred 1x depth clear when a post-resolve 1x draw
            // enables depth testing/writing on this depth surface.
            depth->Pending1xClear = false;
            BindMultisampleMode(1U);
            DkCmdBuf cmd = mDevice.Cmd();
            dkCmdBufBindRenderTargets(cmd, nullptr, 0, &depth->DepthView);
            const DkScissor clearScissor = {0, 0, depth->Alloc.Width, depth->Alloc.Height};
            dkCmdBufSetScissors(cmd, 0, &clearScissor, 1);
            mDrawState.ScissorValid = false;
            dkCmdBufClearDepthStencil(cmd, true, depth->Pending1xClearDepth, depth->Pending1xClearStencilMask,
                                      depth->Pending1xClearStencil);
            mDevice.NoteRenderTargetWrite();
            mBoundTarget = nullptr;
            mBoundDepth = depth;
            mBoundTargetIsMsaa = false;
            mBoundDepthIsMsaa = false;
        }
        if (mBoundTarget == &target && mBoundDepth == depth && mBoundTargetIsMsaa == wantMsaa &&
            mBoundDepthIsMsaa == wantMsaa) {
            BindMultisampleMode(samples);
            return;
        }
        BindMultisampleMode(samples);
        const DkImageView* colors[] = {wantMsaa ? &target.ColorMsaaView : &target.ColorView};
        const DkImageView* depthView = wantMsaa ? &depth->DepthMsaaView : &depth->DepthView;
        dkCmdBufBindRenderTargets(mDevice.Cmd(), colors, 1, depthView);
        mBoundTarget = &target;
        mBoundDepth = depth;
        mBoundTargetIsMsaa = wantMsaa;
        mBoundDepthIsMsaa = wantMsaa;
        return;
    }
    if (mBoundTarget == &target && mBoundTargetIsMsaa == wantMsaa &&
        (mBoundDepth == nullptr || mBoundDepthIsMsaa == wantMsaa)) {
        BindMultisampleMode(samples);
        return;
    }
    BindMultisampleMode(samples);
    const DkImageView* colors[] = {wantMsaa ? &target.ColorMsaaView : &target.ColorView};
    dkCmdBufBindRenderTargets(mDevice.Cmd(), colors, 1, nullptr);
    mBoundTarget = &target;
    mBoundDepth = nullptr;
    mBoundTargetIsMsaa = wantMsaa;
    mBoundDepthIsMsaa = false;
}

void GfxRenderingAPIDeko3d::BindPicaDepthOnly(PicaDepthTarget& depth, bool useMsaa) {
    const bool wantMsaa = useMsaa && depth.MsaaSamples > 1U && depth.MsaaMemory != nullptr;
    const uint8_t samples = wantMsaa ? depth.MsaaSamples : 1U;
    if (mBoundDepth == &depth && mBoundDepthIsMsaa == wantMsaa &&
        (mBoundTarget == nullptr || mBoundTargetIsMsaa == wantMsaa)) {
        BindMultisampleMode(samples);
        return;
    }
    BindMultisampleMode(samples);
    dkCmdBufBindRenderTargets(mDevice.Cmd(), nullptr, 0, wantMsaa ? &depth.DepthMsaaView : &depth.DepthView);
    mBoundTarget = nullptr;
    mBoundDepth = &depth;
    mBoundTargetIsMsaa = false;
    mBoundDepthIsMsaa = wantMsaa;
}

void GfxRenderingAPIDeko3d::FlushPicaInvalidations() {
    static_assert(Deko3d::kDekoBarrierNone == static_cast<uint32_t>(DkBarrier_None));
    static_assert(Deko3d::kDekoBarrierFragments == static_cast<uint32_t>(DkBarrier_Fragments));
    static_assert(Deko3d::kDekoBarrierPrimitives == static_cast<uint32_t>(DkBarrier_Primitives));
    static_assert(Deko3d::kDekoBarrierFull == static_cast<uint32_t>(DkBarrier_Full));
    static_assert(Deko3d::kDekoInvalidateImage == static_cast<uint32_t>(DkInvalidateFlags_Image));
    static_assert(Deko3d::kDekoInvalidateShader == static_cast<uint32_t>(DkInvalidateFlags_Shader));
    static_assert(Deko3d::kDekoInvalidateDescriptors == static_cast<uint32_t>(DkInvalidateFlags_Descriptors));
    static_assert(Deko3d::kDekoInvalidateL2Cache == static_cast<uint32_t>(DkInvalidateFlags_L2Cache));
    if (!mResources.HasPendingInvalidation() && !mShaders.HasCodeWritten()) [[likely]] {
        return;
    }
    const bool beginFrame = mResources.TakeBeginFrameInvalidate();
    const bool descWritten = mResources.TakeDescriptorWritten();
    const bool imageUploaded = mResources.TakeImageUploaded();
    const bool geometryUploaded = mResources.TakeGeometryUploaded();
    const bool codeWritten = mShaders.TakeCodeWritten();
    const Deko3d::PicaInvalidationBarrierPlan plan = Deko3d::PlanPicaInvalidationBarrier(
        mLeanBarriers, static_cast<uint32_t>(mImageBarrierMode), mImageBarrierFlags, beginFrame, descWritten,
        imageUploaded, geometryUploaded, codeWritten);
    const auto mode = static_cast<DkBarrier>(plan.Mode);
    const uint32_t flags = plan.Flags;
    if (flags != 0U || mode != DkBarrier_None) {
        DkCmdBuf cmd = mDevice.Cmd();
        if (Deko3d::ShouldEmitInvalidationPreL2Wfi(flags, mDevice.RenderTargetDirty(),
                                                   mDevice.CompressedTargetDirty(), beginFrame, descWritten,
                                                   geometryUploaded, codeWritten)) {
            dkCmdBufBarrier(cmd, DkBarrier_Full, 0U);
            mDevice.ClearRenderTargetDirty();
            mDevice.ClearCompressedTargetDirty();
        }
        mDevice.Checkpoint("barrier.before", static_cast<uint64_t>(mode), flags);
        dkCmdBufBarrier(cmd, mode, flags);
        if (mode == DkBarrier_Full) {
            mDevice.ClearRenderTargetDirty();
            mDevice.ClearCompressedTargetDirty();
        }
        mDevice.Checkpoint("barrier.after", static_cast<uint64_t>(mode), flags);
    }
    if (descWritten) {
        mDrawState.TexturesValid = false;
    }
    if (codeWritten) {
        mDrawState.ShadersValid = false;
    }
}

void GfxRenderingAPIDeko3d::MarkDrawRun() {
    mDevice.Mark(mDrawRunStencil ? Deko3d::Device::GpuMark::Stencil : Deko3d::Device::GpuMark::Draws);
    mDrawRunStencil = false;
}

// After a recorded draw: every N draws of a frame's scene the commands so far
// go to the GPU (Device::SubmitScenePart). Everything a recorded draw reads
// was written before its commands (stream memory, descriptors and geometry
// in memory no earlier command of a frame in flight uses), which is what
// already lets the GPU run one frame behind the render thread.
void GfxRenderingAPIDeko3d::MaybeSubmitScenePart() {
    if (mPartFrame != mDevice.Frame()) {
        mPartFrame = mDevice.Frame();
        mDrawsPreviousFrame = mDrawsThisFrame;
        mDrawsThisFrame = 0U;
        mDrawsSincePart = 0U;
        mPartsSubmittedThisFrame = 0U;
    }
    ++mDrawsThisFrame;
    const uint32_t perPart = Deko3d::EarlySubmitPartDraws(mFrameEffectiveEarlySubmitDraws, mDrawsPreviousFrame);
    if (perPart == 0U || mDevice.SyncCheck()) {
        return; // off, or the sync check submits after every operation itself
    }
    ++mDrawsSincePart;
    if (!Deko3d::ShouldSubmitEarlyScenePart(perPart, mDrawsThisFrame, mDrawsSincePart, mPartsSubmittedThisFrame,
                                            mDrawsPreviousFrame)) {
        return;
    }
    mDrawsSincePart = 0U;
    ++mPartsSubmittedThisFrame;
    // The run of draws goes on after the part: its kind is kept.
    mDevice.SubmitScenePart(mDrawRunStencil ? Deko3d::Device::GpuMark::Stencil : Deko3d::Device::GpuMark::Draws);
}

void GfxRenderingAPIDeko3d::PreservePicaDirectSnapshot(PicaTarget& target) {
    if (!target.PendingDirectSnapshot.has_value()) {
        return;
    }
    const PicaPendingDirectSnapshot snap = *target.PendingDirectSnapshot;
    target.PendingDirectSnapshot.reset();
    if (snap.CompletionId == 0U || snap.CapturedVersion != target.Version || !snap.Plan.Valid) {
        return;
    }
    PicaDisplay* display = mTargets.GetDisplay(snap.TargetNamespace, snap.OutputAddress, snap.Plan.OutputWidth,
                                               snap.Plan.OutputHeight, snap.Plan.AllocWidth, snap.Plan.AllocHeight);
    if (display == nullptr || display->LastCompletionId == snap.CompletionId) {
        return;
    }
    ResolvePicaTargetMsaaIfDirty(target, false);
    DkCmdBuf cmd = mDevice.Cmd();
    MarkDrawRun();
    dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_Image);
    mDevice.ClearRenderTargetDirty();
    mDevice.ClearCompressedTargetDirty();
    const DkImageRect sourceRect = {0, snap.Plan.SourceY, 0, snap.Plan.SourceWidth, snap.Plan.SourceHeight, 1};
    const DkImageRect destRect = {0, 0, 0, snap.Plan.ContentWidth, snap.Plan.ContentHeight, 1};
    dkCmdBufBlitImage(cmd, &target.ColorView, &sourceRect, &display->View, &destRect,
                      snap.Plan.Linear ? DkBlitFlag_FilterLinear : DkBlitFlag_FilterNearest, 0);
    if (snap.Plan.ContentWidth < snap.Plan.AllocWidth || snap.Plan.ContentHeight < snap.Plan.AllocHeight) {
        const uint32_t cw = snap.Plan.ContentWidth;
        const uint32_t ch = snap.Plan.ContentHeight;
        const uint32_t bandX = std::min<uint32_t>(2U, snap.Plan.AllocWidth - cw);
        const uint32_t bandY = std::min<uint32_t>(2U, snap.Plan.AllocHeight - ch);
        const uint32_t srcLastX = snap.Plan.SourceWidth - 1U;
        const uint32_t srcLastY = snap.Plan.SourceY + snap.Plan.SourceHeight - 1U;
        if (bandX > 0U) {
            const DkImageRect from = {srcLastX, snap.Plan.SourceY, 0, 1, snap.Plan.SourceHeight, 1};
            const DkImageRect to = {cw, 0, 0, bandX, ch, 1};
            dkCmdBufBlitImage(cmd, &target.ColorView, &from, &display->View, &to, DkBlitFlag_FilterNearest, 0);
        }
        if (bandY > 0U) {
            const DkImageRect from = {0, srcLastY, 0, snap.Plan.SourceWidth, 1, 1};
            const DkImageRect to = {0, ch, 0, cw, bandY, 1};
            dkCmdBufBlitImage(cmd, &target.ColorView, &from, &display->View, &to, DkBlitFlag_FilterNearest, 0);
        }
        if (bandX > 0U && bandY > 0U) {
            const DkImageRect from = {srcLastX, srcLastY, 0, 1, 1, 1};
            const DkImageRect to = {cw, ch, 0, bandX, bandY, 1};
            dkCmdBufBlitImage(cmd, &target.ColorView, &from, &display->View, &to, DkBlitFlag_FilterNearest, 0);
        }
    }
    // 2D engine blits require DkBarrier_Full (DkBarrier_Fragments only orders
    // 3D ROP, not 2D engine copies). Only emit L2Cache | Descriptors (behind a
    // pre-WFI) when GetDisplay wrote a new descriptor slot from the CPU.
    const Deko3d::PicaPostFxBarrierPlan postBlit =
        Deko3d::PlanPicaPostFxBarrier(mResources.TakeDescriptorWritten(), false);
    if (postBlit.EmitPreWfi) {
        dkCmdBufBarrier(cmd, DkBarrier_Full, 0U);
    }
    dkCmdBufBarrier(cmd, static_cast<DkBarrier>(postBlit.Mode), postBlit.Flags);
    mDevice.ClearRenderTargetDirty();
    mDevice.ClearCompressedTargetDirty();
    display->LastCopy = {target.Id, target.Version, snap.Plan.SourceY, snap.Plan.SourceWidth, snap.Plan.SourceHeight,
                         snap.Plan.Linear};
    display->LastCompletionId = snap.CompletionId;
    display->ContentWidth = snap.Plan.ContentWidth;
    display->ContentHeight = snap.Plan.ContentHeight;
    display->Saw3dDraws = target.Saw3dDrawSinceClear;
    display->FxaaApplied = target.FxaaAppliedSinceClear;
    display->MsaaResolved = target.MsaaSamples > 1U;
    ++mCounters.PicaTransfers;
    mDevice.Checkpoint("transfer.cow", snap.Plan.SourceWidth, snap.Plan.SourceHeight);
}

void GfxRenderingAPIDeko3d::PreservePicaDirectSnapshotsAtAddress(uint64_t targetNamespace, uint32_t colorAddress) {
    if (colorAddress == 0U) {
        return;
    }
    mTargets.ForEach([&](const PicaColorTargetKey& key, PicaTarget& target) {
        if (key.Namespace == targetNamespace && key.ColorAddress == colorAddress &&
            target.PendingDirectSnapshot.has_value()) [[unlikely]] {
            PreservePicaDirectSnapshot(target);
        }
    });
}

void GfxRenderingAPIDeko3d::SnapshotDirectTargetsForReset() {
    if (!mDeviceReady) {
        return;
    }
    bool recordedAny = false;
    const auto ensureAndRecord = [&]() {
        if (!recordedAny) {
            EnsureFrame();
            recordedAny = true;
        }
    };
    mTargets.ForEach([&](const PicaColorTargetKey&, PicaTarget& target) {
        if (target.PendingDirectSnapshot.has_value()) {
            ensureAndRecord();
            PreservePicaDirectSnapshot(target);
        }
    });
    const auto snapshotDirect = [&](const LastDirectPrimaryScanout& direct) {
        if (!direct.Valid || !direct.Plan.Valid) {
            return;
        }
        const auto [key, source] = mTargets.FindColor(
            direct.TargetNamespace, direct.InputAddress,
            direct.InputWidth, direct.InputHeight,
            direct.InputLineOffset, direct.OutputHeight,
            direct.Plan.Linear ? 1U : 0U);
        if (source == nullptr) {
            return;
        }
        const PicaTransferPlan& plan = direct.Plan;
        PicaDisplay* display = mTargets.GetDisplay(
            direct.TargetNamespace, direct.OutputAddress,
            plan.OutputWidth, plan.OutputHeight, plan.AllocWidth, plan.AllocHeight);
        if (display == nullptr) {
            return;
        }
        ensureAndRecord();
        ResolvePicaTargetMsaaIfDirty(*source, false);
        DkCmdBuf cmd = mDevice.Cmd();
        MarkDrawRun();
        dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_Image);
        mDevice.ClearRenderTargetDirty();
        mDevice.ClearCompressedTargetDirty();
        const DkImageRect sourceRect = {0, plan.SourceY, 0, plan.SourceWidth, plan.SourceHeight, 1};
        const DkImageRect destRect = {0, 0, 0, plan.ContentWidth, plan.ContentHeight, 1};
        dkCmdBufBlitImage(cmd, &source->ColorView, &sourceRect, &display->View, &destRect,
                          plan.Linear ? DkBlitFlag_FilterLinear : DkBlitFlag_FilterNearest, 0);
        dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_Image);
        display->LastCopy = {};
        display->LastCompletionId = direct.CompletionId;
        display->ContentWidth = plan.ContentWidth;
        display->ContentHeight = plan.ContentHeight;
        display->Saw3dDraws = source->Saw3dDrawSinceClear;
        display->FxaaApplied = source->FxaaAppliedSinceClear;
        display->MsaaResolved = source->MsaaSamples > 1U;
    };
    snapshotDirect(mLastDirectPrimaryScanout);
    snapshotDirect(mLastDirectOverlayScanout);
    if (recordedAny || mDevice.FrameOpen()) {
        mDevice.Submit();
        mDevice.WaitIdle();
    }
}

void GfxRenderingAPIDeko3d::ApplyPicaColorFill(const GfxNativePicaMemoryFillView& fill, const PicaColorTargetKey& key,
                                               PicaTarget& target) {
    const auto color = DecodePicaClearColor(fill, key.ColorFormat);
    const bool fullClear = target.HwCompressed || (target.MsaaSamples > 1U && target.MsaaMemory != nullptr);
    const Deko3d::PicaRect preClearRect = Deko3d::PlanPicaColorClearRect(
        fullClear, target.Extent.Width, target.Extent.Height, target.Alloc.Width, target.Alloc.Height);
    if ((!target.MsaaMemory || target.MsaaActive) &&
        Deko3d::CanDedupePicaColorFill(target.ColorClearValid, target.ColorClearRgba, color,
                                       target.ColorClearWidth, target.ColorClearHeight,
                                       static_cast<uint32_t>(preClearRect.Width),
                                       static_cast<uint32_t>(preClearRect.Height))) {
        // Target already holds this exact RGBA across the clear rect with zero
        // writes since: skip the redundant clear and preserve any pending
        // direct snapshot without triggering a 2D CoW blit.
        Deko3d::RearmPicaTargetPostPass(target);
        ++mCounters.PicaFills;
        return;
    }
    // Drain prior-frame TEX/scanout reads before Frame N's first ROP clear on
    // target.Color (mandatory on GM20B, especially with HwCompression).
    FlushPicaInvalidations();
    if (target.PendingDirectSnapshot.has_value()) [[unlikely]] {
        PreservePicaDirectSnapshot(target);
    }
    if (mTargets.ApplyDynamicScaleAtColorClear(key, target)) {
        mBoundTarget = nullptr;
        mBoundDepth = nullptr;
        mBoundTargetIsMsaa = false;
        mBoundDepthIsMsaa = false;
        mDrawState.MultisampleValid = false;
        mDrawState.ScissorValid = false;
    }
    target.MsaaActive = target.MsaaSamples > 1U && target.MsaaMemory != nullptr;
    BindPicaTarget(target, nullptr);
    DkCmdBuf cmd = mDevice.Cmd();
    MarkDrawRun();
    const Deko3d::PicaRect clearRect = Deko3d::PlanPicaColorClearRect(
        target.HwCompressed || target.MsaaActive, target.Extent.Width, target.Extent.Height, target.Alloc.Width,
        target.Alloc.Height);
    const DkScissor scissor = {static_cast<uint32_t>(clearRect.X), static_cast<uint32_t>(clearRect.Y),
                               static_cast<uint32_t>(clearRect.Width), static_cast<uint32_t>(clearRect.Height)};
    dkCmdBufSetScissors(cmd, 0, &scissor, 1);
    mDrawState.ScissorValid = false;
    dkCmdBufClearColorFloat(cmd, 0, DkColorMask_RGBA, color[0], color[1], color[2], color[3]);
    mDevice.NoteRenderTargetWrite();
    if (target.HwCompressed) {
        mDevice.NoteCompressedTargetWrite();
    }
    if (target.MsaaActive) {
        target.MsaaColorDirty = true;
    }
    Deko3d::RearmPicaTargetPostPass(target);
    mTargets.BumpTargetWrite(target);
    target.ColorClearValid = true;
    target.ColorClearRgba = color;
    target.ColorClearWidth = static_cast<uint32_t>(clearRect.Width);
    target.ColorClearHeight = static_cast<uint32_t>(clearRect.Height);
    ++mCounters.PicaFills;
    mDevice.Mark(Deko3d::Device::GpuMark::Fill);
    mDevice.Checkpoint("fill", fill.StartPhysicalAddress, fill.EndPhysicalAddress);
}

void GfxRenderingAPIDeko3d::ApplyPicaDepthFill(const GfxNativePicaMemoryFillView& fill, const PicaDepthTargetKey& key,
                                               PicaDepthTarget& depth) {
    const auto [depthValue, stencil] = DecodePicaClearDepthStencil(fill, key.DepthFormat);
    const uint8_t stencilMask = PicaDepthFillClearsStencil(key.DepthFormat) ? 0xFF : 0x00;
    const Deko3d::PicaRect clearRect = Deko3d::PlanPicaDepthClearRect(
        depth.Alloc.Width, depth.Alloc.Height, depth.ActiveWidth, depth.ActiveHeight);
    const uint32_t clearW = static_cast<uint32_t>(clearRect.Width);
    const uint32_t clearH = static_cast<uint32_t>(clearRect.Height);
    // Exactly the previous clear and no draw into the depth surface since: the
    // buffer already holds these values (covering at least the active DRS rect).
    const bool repeated = mDepthFillDedupe && depth.DepthClearValid &&
                          std::memcmp(&depth.DepthClearDepth, &depthValue, sizeof(depthValue)) == 0 &&
                          depth.DepthClearStencilMask == stencilMask && depth.DepthClearStencil == stencil &&
                          depth.DepthClearWidth >= clearW && depth.DepthClearHeight >= clearH;
    if (repeated) {
        ++mCounters.PicaDepthFillsRepeated;
        ++mCounters.PicaFills;
        return;
    }
    const bool useMsaa = depth.MsaaSamples > 1U && depth.MsaaMemory != nullptr;
    BindPicaDepthOnly(depth, useMsaa);
    DkCmdBuf cmd = mDevice.Cmd();
    MarkDrawRun();
    const DkScissor scissor = {0, 0, clearW, clearH};
    dkCmdBufSetScissors(cmd, 0, &scissor, 1);
    mDrawState.ScissorValid = false;
    dkCmdBufClearDepthStencil(cmd, true, depthValue, stencilMask, stencil);
    mDevice.NoteRenderTargetWrite();
    if (useMsaa) {
        depth.Pending1xClear = true;
        depth.Pending1xClearDepth = depthValue;
        depth.Pending1xClearStencilMask = stencilMask;
        depth.Pending1xClearStencil = stencil;
    } else {
        depth.Pending1xClear = false;
    }
    depth.DepthClearValid = true;
    depth.DepthClearDepth = depthValue;
    depth.DepthClearStencilMask = stencilMask;
    depth.DepthClearStencil = stencil;
    depth.DepthClearWidth = clearW;
    depth.DepthClearHeight = clearH;
    ++mCounters.PicaFills;
    mDevice.Mark(Deko3d::Device::GpuMark::Fill);
    mDevice.Checkpoint("fill.depth", fill.StartPhysicalAddress, fill.EndPhysicalAddress);
}

bool GfxRenderingAPIDeko3d::ApplyPendingPicaColorFills(const PicaColorTargetKey& key, PicaTarget& target) {
    if (target.AppliedFillSerial >= mNextFillSerial || mPendingFills.empty()) {
        return false;
    }
    bool applied = false;
    for (const Deko3d::PendingPicaFill& pending : mPendingFills) {
        if (pending.Serial <= target.AppliedFillSerial) {
            continue;
        }
        if (pending.Fill.RenderTargetNamespace != key.Namespace) {
            continue;
        }
        if (!PicaFillCoversColor(pending.Fill, key)) {
            continue;
        }
        ApplyPicaColorFill(pending.Fill, key, target);
        applied = true;
    }
    target.AppliedFillSerial = mNextFillSerial;
    return applied;
}

bool GfxRenderingAPIDeko3d::ApplyPendingPicaDepthFills(const PicaDepthTargetKey& key, PicaDepthTarget& depth) {
    if (depth.AppliedFillSerial >= mNextFillSerial || mPendingFills.empty()) {
        return false;
    }
    bool applied = false;
    for (const Deko3d::PendingPicaFill& pending : mPendingFills) {
        if (pending.Serial <= depth.AppliedFillSerial) {
            continue;
        }
        if (pending.Fill.RenderTargetNamespace != key.Namespace) {
            continue;
        }
        if (!PicaFillCoversDepth(pending.Fill, key)) {
            continue;
        }
        ApplyPicaDepthFill(pending.Fill, key, depth);
        applied = true;
    }
    depth.AppliedFillSerial = mNextFillSerial;
    return applied;
}

namespace {
// config/deko3d_sync_check: everything the failing draw recorded, to find
// which state the GPU rejected.
void LogFailedPicaDraw(const GfxNativePicaDrawView& draw, const Deko3d::PicaDrawResources& res,
                       const Deko3d::PicaTarget& target, uint64_t shadersLoaded) {
    using Deko3d::Log;
    Log("failed draw: %llu shader stage(s) loaded by this draw; pack keys vs %016llx fs %016llx",
        static_cast<unsigned long long>(shadersLoaded),
        static_cast<unsigned long long>(Deko3d::ShaderTextKey(Deko3d::ShaderStage::Vertex, draw.VertexShaderSource)),
        static_cast<unsigned long long>(
            Deko3d::ShaderTextKey(Deko3d::ShaderStage::Fragment, draw.FragmentShaderSource)));
    // Keep shader texts out of logs/ (testers attach logs/ to public bug reports).
    std::error_code dirError;
    std::filesystem::create_directories(Deko3d::SwitchPath("shadercache/failed"), dirError);
    const auto save = [](const std::string& path, std::string_view text) {
        if (std::FILE* file = std::fopen(path.c_str(), "wb")) {
            std::fwrite(text.data(), 1, text.size(), file);
            std::fclose(file);
        }
    };
    save(Deko3d::SwitchPath("shadercache/failed/deko3d_failed_draw.vert"), draw.VertexShaderSource);
    save(Deko3d::SwitchPath("shadercache/failed/deko3d_failed_draw.frag"), draw.FragmentShaderSource);
    Log("failed draw: vs %016llx fs %016llx topology %u indexed %d (16-bit %d, %u index bytes, base %d) vertices %u",
        static_cast<unsigned long long>(draw.VertexShaderKey), static_cast<unsigned long long>(draw.FragmentShaderKey),
        static_cast<unsigned>(draw.Topology), draw.Indexed ? 1 : 0, draw.IndicesAre16Bit ? 1 : 0, res.IndexBytes,
        static_cast<int>(draw.BaseVertex), draw.VertexCount);
    Log("failed draw: framebuffer %ux%u colour %08x fmt %u depth %08x fmt %u flipped %d; target %ux%u scale %.2f wide %d",
        draw.FramebufferWidth, draw.FramebufferHeight, draw.FramebufferColorPhysicalAddress,
        draw.FramebufferColorFormat, draw.FramebufferDepthPhysicalAddress, draw.FramebufferDepthFormat,
        draw.FramebufferFlipped ? 1 : 0, target.Extent.Width, target.Extent.Height,
        static_cast<double>(target.Extent.Scale), target.Extent.Wide ? 1 : 0);
    Log("failed draw: viewport %.1f %.1f %.1f %.1f scissor mode %u (%u %u %u %u) cull %u mask %x op mode %u logic %u",
        static_cast<double>(draw.ViewportX), static_cast<double>(draw.ViewportY),
        static_cast<double>(draw.ViewportWidth), static_cast<double>(draw.ViewportHeight), draw.ScissorMode,
        draw.ScissorX1, draw.ScissorY1, draw.ScissorX2, draw.ScissorY2, static_cast<unsigned>(draw.CullMode),
        draw.ColorWriteMask, draw.FragmentOperationMode, static_cast<unsigned>(draw.LogicOperation));
    Log("failed draw: blend %d eq %u/%u factors %u %u %u %u; depth test %d write %d cmp %u; stencil %d cmp %u ref %u "
        "masks %x/%x ops %u %u %u; alpha test %d",
        draw.Blend.Enabled ? 1 : 0, static_cast<unsigned>(draw.Blend.EquationRgb),
        static_cast<unsigned>(draw.Blend.EquationAlpha), static_cast<unsigned>(draw.Blend.SourceRgb),
        static_cast<unsigned>(draw.Blend.DestRgb), static_cast<unsigned>(draw.Blend.SourceAlpha),
        static_cast<unsigned>(draw.Blend.DestAlpha), draw.DepthTestEnabled ? 1 : 0, draw.DepthWriteEnabled ? 1 : 0,
        static_cast<unsigned>(draw.DepthCompare), draw.Stencil.Enabled ? 1 : 0,
        static_cast<unsigned>(draw.Stencil.Compare), draw.Stencil.Reference, draw.Stencil.CompareMask,
        draw.Stencil.WriteMask, static_cast<unsigned>(draw.Stencil.Fail), static_cast<unsigned>(draw.Stencil.DepthFail),
        static_cast<unsigned>(draw.Stencil.Pass), draw.AlphaTestEnabled ? 1 : 0);
    const Deko3d::PicaVertexPlan& plan = res.VertexPlan();
    Log("failed draw: uniforms vs %u bytes @%010llx fs %u bytes @%010llx; textures %08x %08x %08x lut %08x; "
        "stream %u bytes @%010llx index @%010llx",
        res.VertexUniformBytes, static_cast<unsigned long long>(res.VertexUniforms), res.FragmentUniformBytes,
        static_cast<unsigned long long>(res.FragmentUniforms), res.Textures[0], res.Textures[1], res.Textures[2],
        res.LightingLut, plan.StreamBytes, static_cast<unsigned long long>(res.VertexStream),
        static_cast<unsigned long long>(res.IndexStream));
    for (const auto& texture : draw.Textures) {
        Log("failed draw:   texture slot %u %ux%u format %u type %u mips %u-%u wrap %u/%u @%08x (%zu bytes)",
            texture.Slot, texture.Width, texture.Height, texture.NativeFormat, texture.NativeType, texture.MinMipLevel,
            texture.MaxMipLevel, texture.NativeWrapS, texture.NativeWrapT, texture.PhysicalAddress,
            texture.NativeBytes.size());
    }
    Log("failed draw: vertex bindings %04x attributes %04x (%zu bindings, %zu attributes in the view)",
        plan.BindingMask, plan.AttributeMask, draw.VertexBindings.size(), draw.VertexAttributes.size());
    for (uint32_t index = 0U; index < Deko3d::kPicaVertexAttributeCount; ++index) {
        const bool binding = (plan.BindingMask & (1U << index)) != 0U;
        const bool attribute = (plan.AttributeMask & (1U << index)) != 0U;
        if (!binding && !attribute) {
            continue;
        }
        const auto& a = plan.Attributes[index];
        Log("failed draw:   [%u] binding offset %u stride %u per instance %d | attribute binding %u offset %u kind %u "
            "components %u",
            index, plan.BindingOffset[index], plan.BindingStride[index], plan.BindingPerInstance[index] ? 1 : 0,
            static_cast<unsigned>(a.Binding), static_cast<unsigned>(a.Offset), static_cast<unsigned>(a.Kind),
            static_cast<unsigned>(a.Components));
    }
}
} // namespace

bool GfxRenderingAPIDeko3d::SubmitPicaDraw(const GfxNativePicaDrawView& draw, std::string* error) {
    mAllowMissingSourceAfterReset = false;
    const auto reject = [&](const char* why) {
        if (mCounters.PicaDrawsRejected++ < 10U) {
            Deko3d::Log("draw rejected: %s", why);
        }
        if (error != nullptr) {
            *error = why;
        }
        return false;
    };
    if (mCalls.Draws++ == 0U) {
        Deko3d::Log("pica: first draw (ns %llu, framebuffer %ux%u colour %08x depth %08x, %u vertices)",
                    static_cast<unsigned long long>(draw.RenderTargetNamespace), draw.FramebufferWidth,
                    draw.FramebufferHeight, draw.FramebufferColorPhysicalAddress,
                    draw.FramebufferDepthPhysicalAddress, draw.VertexCount);
    }
    if (!mDeviceReady) {
        return true;
    }
    const bool hasVertexShader = !draw.VertexShaderSource.empty() || draw.PrewarmedVertexDkshKey != 0U;
    const bool hasFragmentShader = !draw.FragmentShaderSource.empty() || draw.PrewarmedFragmentDkshKey != 0U;
    if (!hasVertexShader || !hasFragmentShader || draw.VertexCount == 0U ||
        draw.VertexBindings.empty() || draw.VertexAttributes.empty()) {
        return reject("PICA draw is incomplete");
    }
    if (draw.FragmentOperationMode != 0U && draw.FragmentOperationMode != 3U) {
        return reject("PICA fragment operation is unsupported");
    }
    if (draw.ScissorMode == 1U) {
        return reject("PICA exclude scissor requires shader emulation");
    }
    if (draw.ScissorMode != 0U && draw.ScissorMode != 3U) {
        return reject("invalid PICA scissor mode");
    }
    if (draw.FramebufferWidth == 0U || draw.FramebufferHeight == 0U) {
        return reject("PICA framebuffer has zero extent");
    }
    EnsureFrame();
    if (!draw.DepthOnly && mFrameGrassEnabled) [[unlikely]] {
        Deko3d::GrassObserveDraw(draw, mDevice.Frame()); // config/grass
    }

    const PicaColorTargetKey colorKey = MakePicaColorTargetKey(draw);
    const PicaDepthTargetKey depthKey = MakePicaDepthTargetKey(draw);
    if (!draw.DepthOnly && draw.ColorWriteMask != 0U &&
        mTargets.MayHaveColorAddress(colorKey.ColorAddress) &&
        !mTargets.HasExactColorKey(colorKey)) [[unlikely]] {
        PreservePicaDirectSnapshotsAtAddress(colorKey.Namespace, colorKey.ColorAddress);
    }
    bool colorCreated = false;
    PicaTarget* target = mTargets.Get(colorKey, &colorCreated);
    if (colorCreated) {
        mBoundTarget = nullptr;
        mBoundDepth = nullptr;
        mBoundTargetIsMsaa = false;
        mBoundDepthIsMsaa = false;
        mDrawState.MultisampleValid = false;
        mDrawState.ScissorValid = false;
    }
    if (target == nullptr) {
        ++mCounters.PicaDrawsSkipped;
        return true;
    }
    const bool needDepthTarget = Deko3d::ShouldAllocatePicaDepthTarget(
        draw.DepthOnly, draw.DepthTestEnabled, draw.DepthWriteEnabled, draw.Stencil.Enabled);
    bool depthCreated = false;
    PicaDepthTarget* depth =
        needDepthTarget ? mTargets.GetDepth(depthKey, &depthCreated) : mTargets.FindDepth(depthKey);
    if (depthCreated) {
        mBoundTarget = nullptr;
        mBoundDepth = nullptr;
        mBoundTargetIsMsaa = false;
        mBoundDepthIsMsaa = false;
        mDrawState.MultisampleValid = false;
        mDrawState.ScissorValid = false;
    }
    if (needDepthTarget && depth == nullptr) {
        ++mCounters.PicaDrawsSkipped;
        return true;
    }
    if (depth != nullptr) {
        target->LastDepthKey = depthKey;
    }
    if (target->DynamicEligible && target->ScaleSerial != PicaGlDynamicScale::gState.FrameSerial) {
        if (target->PendingDirectSnapshot.has_value()) [[unlikely]] {
            PreservePicaDirectSnapshot(*target);
        }
        if (mTargets.ApplyDynamicScale(colorKey, *target)) {
            mBoundTarget = nullptr;
            mBoundDepth = nullptr;
            mBoundTargetIsMsaa = false;
            mBoundDepthIsMsaa = false;
            mDrawState.MultisampleValid = false;
            mDrawState.ScissorValid = false;
        }
    } else if (target->SecondaryLowerScreen) {
        if (target->PendingDirectSnapshot.has_value()) [[unlikely]] {
            PreservePicaDirectSnapshot(*target);
        }
        if (mTargets.ApplySecondaryScale(colorKey, *target)) {
            mBoundTarget = nullptr;
            mBoundDepth = nullptr;
            mBoundTargetIsMsaa = false;
            mBoundDepthIsMsaa = false;
            mDrawState.MultisampleValid = false;
            mDrawState.ScissorValid = false;
        }
    }
    mResources.SetDrsLodBiasQuarters(ComputePicaDrsLodBiasQuarters(
        PicaTargetNominalScale(target->Extent), PicaTargetNominalScale(target->Alloc)));
    if (target->AppliedFillSerial < mNextFillSerial) [[unlikely]] {
        ApplyPendingPicaColorFills(colorKey, *target);
    }
    if (depth != nullptr) {
        depth->ActiveWidth = target->Extent.Width;
        depth->ActiveHeight = target->Extent.Height;
        if (depth->AppliedFillSerial < mNextFillSerial) [[unlikely]] {
            ApplyPendingPicaDepthFills(depthKey, *depth);
        }
        // If DRS grew after an earlier active-extent depth clear (e.g. an eager
        // SubmitPicaMemoryFill before DRS changed), extend the clear over the newly
        // exposed depth pixels so grown borders never read stale Z/S values.
        if (depth->DepthClearValid &&
            (depth->DepthClearWidth < target->Extent.Width || depth->DepthClearHeight < target->Extent.Height)) {
            const uint32_t clearW = std::min(target->Extent.Width, depth->Alloc.Width);
            const uint32_t clearH = std::min(target->Extent.Height, depth->Alloc.Height);
            BindPicaDepthOnly(*depth, depth->MsaaSamples > 1U && depth->MsaaMemory != nullptr);
            DkCmdBuf clearCmd = mDevice.Cmd();
            const DkScissor clearScissor = {0, 0, clearW, clearH};
            dkCmdBufSetScissors(clearCmd, 0, &clearScissor, 1);
            mDrawState.ScissorValid = false;
            dkCmdBufClearDepthStencil(clearCmd, true, depth->DepthClearDepth, depth->DepthClearStencilMask,
                                      depth->DepthClearStencil);
            mDevice.NoteRenderTargetWrite();
            depth->DepthClearWidth = clearW;
            depth->DepthClearHeight = clearH;
        }
    }
    if (draw.FragmentOperationMode == 3U) {
        // Shadow2D producer: writes an R32UI image through image stores,
        // which no packed program declares yet. Its consumers read the
        // "no shadow" fallback (0xFFFFFFFF).
        ++mCounters.PicaShadowProducersSkipped;
        ++mCounters.PicaDrawsSkipped;
        return true;
    }

    // GPU lean of the GL backend: fold identity (One, Zero) and no-op
    // ((Zero, One) / LogicOp::NoOp) output-merger states before resolving
    // shaders, textures, geometry, or streaming uniform buffers.
    const PicaOutputMergerPlan merger = PlanPicaOutputMerger(draw.Blend, draw.LogicOperation, draw.ColorWriteMask);
    const bool stencilWrites = draw.Stencil.Enabled && draw.Stencil.WriteMask != 0U &&
                               !(draw.Stencil.Fail == Renderer3ds::PicaStencilAction::Keep &&
                                 draw.Stencil.DepthFail == Renderer3ds::PicaStencilAction::Keep &&
                                 draw.Stencil.Pass == Renderer3ds::PicaStencilAction::Keep);
    if (merger.ColorMask == 0U && !draw.DepthWriteEnabled && !stencilWrites) {
        ++mCounters.PicaNoEffectSkipped;
        return true;
    }

    // Colour-mask-zero stencil/depth passes (such as stencil shadow volume
    // extrusions) without effective alpha test or fragment side effects never
    // write colour or discard pixels: bind the empty depth-only fragment shader
    // and skip fragment uniform streaming and texture binds completely.
    const bool effectiveAlphaTest =
        draw.AlphaTestEnabled && draw.AlphaCompare != GfxNativePicaCompareFunction::Always;
    const bool noColorShader =
        draw.DepthOnly ||
        (merger.ColorMask == 0U && !effectiveAlphaTest &&
         mDepthOnlyFragment != nullptr && IsPlainNoSideEffectFragment(draw));

    const bool syncCheck = mDevice.SyncCheck();
    const uint64_t shadersLoadedBefore = syncCheck ? mShaders.Stats().Loaded : 0U;
    PicaProgram program;
    const bool stagesSteady = mPendingVertexStages.empty() && mPendingFragmentStages.empty();
    const bool hasIds = stagesSteady && hasVertexShader &&
                        draw.VertexShaderSourceIdentity.Available() &&
                        (noColorShader ||
                         (hasFragmentShader && draw.FragmentShaderSourceIdentity.Available()));
    const auto matchesProgramEntry = [&](const LastProgramCache& entry) noexcept {
        return entry.Valid && entry.DepthOnly == noColorShader &&
               entry.VertexId == draw.VertexShaderSourceIdentity &&
               (noColorShader || entry.FragmentId == draw.FragmentShaderSourceIdentity);
    };
    bool programCached = false;
    if (hasIds) {
        if (matchesProgramEntry(mLastProgramCache)) {
            program = mLastProgramCache.Program;
            programCached = true;
        } else {
            const size_t l1Idx = ProgramL1Index(
                draw.VertexShaderSourceIdentity.Id,
                noColorShader ? 0ULL : draw.FragmentShaderSourceIdentity.Id, noColorShader);
            const auto& slot = mProgramL1[l1Idx];
            if (matchesProgramEntry(slot)) {
                program = slot.Program;
                mLastProgramCache = slot;
                programCached = true;
            }
        }
    }
    if (programCached) {
        if (draw.DepthOnly) {
            ++mCounters.PicaDepthOnlyDraws;
        } else {
            mCounters.Programs.Count(noColorShader ? Deko3d::PicaProgramPick::Specialized : program.Pick);
        }
    } else {
        program = ResolvePicaProgram(draw, noColorShader);
        if (program.Vertex != nullptr && program.Fragment != nullptr && hasIds &&
            (noColorShader || program.Pick == Deko3d::PicaProgramPick::Specialized)) {
            const LastProgramCache entry{true, noColorShader, draw.VertexShaderSourceIdentity,
                                         noColorShader ? Renderer3ds::PicaShaderSourceIdentity{}
                                                       : draw.FragmentShaderSourceIdentity,
                                         program};
            mLastProgramCache = entry;
            const size_t l1Idx = ProgramL1Index(
                entry.VertexId.Id, noColorShader ? 0ULL : entry.FragmentId.Id, noColorShader);
            mProgramL1[l1Idx] = entry;
        }
    }
    const uint64_t blockingTimeoutsNow = mShaders.Stats().BlockingTimeouts;
    const bool blockingTimeoutOccurred = blockingTimeoutsNow != mLastBlockingTimeouts;
    mLastBlockingTimeouts = blockingTimeoutsNow;
    const bool drawSkipped = program.Vertex == nullptr || program.Fragment == nullptr;
    const Deko3d::PicaUberFallbackStatePlan uberPlan = Deko3d::PlanPicaUberFallbackState(
        noColorShader ? Deko3d::PicaProgramPick::Specialized : program.Pick, mDrawState.LastDrawUsedUber,
        blockingTimeoutOccurred, drawSkipped);
    if (uberPlan.InvalidateProgramL1) {
        InvalidateProgramCaches();
    }
    if (uberPlan.ForceRebindBindings) {
        mDrawState.ShadersValid = false;
        mDrawState.FragmentUboValid = false;
        mDrawState.TexturesValid = false;
    }
    mDrawState.LastDrawUsedUber = uberPlan.NextLastDrawUsedUber;
    if (drawSkipped) {
        ++mCounters.PicaDrawsSkipped;
        return true;
    }
    std::array<DkResHandle, 3> copiedTextures{};
    bool hasCopiedTextures = false;
    bool anyCopyReference = false;
    // Any sampled copy holds a 3D scene the post pass has not run on yet
    // (IsPicaSceneCompositeDrawForPost).
    bool copySourceUnprocessed3d = false;
    bool targetRebound = false;
    if (!noColorShader && !draw.Textures.empty()) {
        for (const auto& texture : draw.Textures) {
            if (!texture.CopyReferences.empty()) {
                anyCopyReference = true;
                if (texture.Slot < copiedTextures.size() && ClassifyPicaTexture(texture) == PicaTextureUse::Color) {
                    bool unprocessed = false;
                    const DkResHandle resolved = mTargets.ResolveCopyTexture(texture, draw.RenderTargetNamespace,
                                                                             &targetRebound, &unprocessed);
                    if (resolved != 0U) {
                        copiedTextures[texture.Slot] = resolved;
                        hasCopiedTextures = true;
                        copySourceUnprocessed3d = copySourceUnprocessed3d || unprocessed;
                    }
                }
            } else if (texture.Slot < copiedTextures.size() && ClassifyPicaTexture(texture) == PicaTextureUse::Color &&
                       mTargets.MayHaveColorAddress(texture.PhysicalAddress)) {
                bool unprocessed = false;
                const DkResHandle resolved =
                    mTargets.ResolveDirectTargetTexture(texture, draw.RenderTargetNamespace, &unprocessed);
                if (resolved != 0U) {
                    copiedTextures[texture.Slot] = resolved;
                    hasCopiedTextures = true;
                    anyCopyReference = true;
                    copySourceUnprocessed3d = copySourceUnprocessed3d || unprocessed;
                }
            }
        }
    }
    if (targetRebound) {
        mBoundTarget = nullptr;
        mBoundDepth = nullptr;
        mBoundTargetIsMsaa = false;
        mBoundDepthIsMsaa = false;
        mDrawState.MultisampleValid = false;
        mDrawState.ScissorValid = false;
        mDrawState.TexturesValid = false;
    } else if (hasCopiedTextures) {
        mDrawState.TexturesValid = false;
    }
    // config/post_repaint: a full-viewport copy repaint over a picture that
    // already had the pass hides the pass (MSR); re-arm it so it runs on the
    // repainted picture at the next HUD draw (or at the HUD-less transfer).
    const bool repaintScene =
        mPostRepaint && hasCopiedTextures && FramePostPassActive() &&
        Deko3d::RepaintsPassedPicaScene(anyCopyReference, draw.Textures.size(), draw.ViewportX, draw.ViewportY,
                                        draw.ViewportWidth, draw.ViewportHeight, draw.FramebufferWidth,
                                        draw.FramebufferHeight, target->Saw3dDrawSinceClear,
                                        target->FxaaAppliedSinceClear);
    if (repaintScene) {
        target->FxaaAppliedSinceClear = false;
        if (mPostRepaintLogs < 2U) [[unlikely]] {
            ++mPostRepaintLogs;
            Deko3d::Log("pica: remaster pass re-armed by a full-viewport copy repaint (target %ux%u)",
                        target->Extent.Width, target->Extent.Height);
        }
    }
    // The 3D-only post pass (FXAA / remaster grade) runs on the top-screen
    // target: portrait on most titles; a widescreen-widened target is the top
    // screen by construction even when it is landscape (e.g. a 2x horizontal
    // AA buffer, native 512x400 -> 2304x1920 docked). Dedicated secondary
    // lower-screen targets never run a 2nd full Bloom/AO/Post pass.
    const bool needFxaaClass = Deko3d::PicaDrawNeedsFxaaClass(
        target->SecondaryLowerScreen, draw.DepthOnly, draw.ColorWriteMask,
        target->Extent.Width, target->Extent.Height, target->Extent.Wide,
        target->Saw3dDrawSinceClear, target->FxaaAppliedSinceClear,
        FramePostPassActive(), target->MsaaActive);
    bool is2dUi = false;
    const size_t fragmentUsedBytes =
        uberPlan.DisableFragmentUniformTrim ? PicaGlUniformTrim::kAll : program.FragmentUsedBytes;
    if (!mResources.Prepare(draw, mDrawResources, &mDrawPrepareError, hasCopiedTextures ? &copiedTextures : nullptr,
                            mGeometryCacheEnabled, program.VertexUsedBytes, fragmentUsedBytes, needFxaaClass,
                            &is2dUi, noColorShader)) {
        if (mResources.HasPendingScaleForceJobs()) [[unlikely]] {
            mResources.DiscardPendingScaleForceJobs();
        }
        if (mCounters.PicaDrawsRejected++ < 10U) {
            Deko3d::Log("draw rejected: %s", mDrawPrepareError.c_str());
        }
        return true;
    }
    if (mResources.HasPendingScaleForceJobs()) [[unlikely]] {
        ExecutePendingScaleForcePasses();
    }
    ++mCounters.PicaDrawsPrepared;
    mDevice.Checkpoint("prepare", mCalls.Draws, draw.VertexCount);
    if (RecordPicaDraw(draw, program, merger, *target, depth, anyCopyReference, copySourceUnprocessed3d,
                       needFxaaClass, is2dUi, noColorShader, repaintScene)) {
        ++mCounters.PicaDrawsIssued;
    }
    mDevice.Checkpoint("draw", mCalls.Draws, draw.VertexCount);
    if (syncCheck && mDevice.TakeSyncFailure()) [[unlikely]] {
        LogFailedPicaDraw(draw, mDrawResources, *target, mShaders.Stats().Loaded - shadersLoadedBefore);
    }
    MaybeSubmitScenePart();
    return true;
}

bool GfxRenderingAPIDeko3d::RecordPicaDraw(const GfxNativePicaDrawView& draw, const PicaProgram& program,
                                           const Deko3d::PicaOutputMergerPlan& merger,
                                           PicaTarget& target, PicaDepthTarget* depth, bool anyCopyReference,
                                           bool copySourceUnprocessed3d, bool needFxaaClass, bool is2dUi,
                                           bool noColorShader, bool repaintsPassedScene) {
    // Compute viewport and scissor up front so zero-area draws return before
    // mutating bound GPU state.
    const float scale = target.Extent.Scale;
    PicaRect viewport;
    PicaRect scissor;
    if (!target.Extent.Wide) {
        viewport = PlanPicaViewport(draw.ViewportX, draw.ViewportY, draw.ViewportWidth, draw.ViewportHeight, scale);
        scissor = PlanPicaScissor(draw.ScissorMode, draw.ScissorX1, draw.ScissorY1, draw.ScissorX2, draw.ScissorY2,
                                  scale, target.Extent.Width, target.Extent.Height);
    } else {
        if (draw.FramebufferHeight == 416U && draw.ViewportHeight >= 398.0F && draw.ViewportHeight <= 402.0F &&
            draw.ViewportY >= 0.0F && draw.ViewportY <= 16.0F) {
            mLastPaddedTopViewportY = draw.ViewportY;
        }
        const float activeOriginY = draw.FramebufferHeight == 416U ? mLastPaddedTopViewportY : 0.0F;
        const bool uniformsAvailable =
            draw.VertexUniformBytes.size() >= Sm3dl::kPicaPackedVertexFloatOffset + 4U * Sm3dl::kPicaPackedVec4Bytes;
        const bool hasProj = mWidescreenMenus && uniformsAvailable && draw.WidescreenPlacement == 0U;
        const uint8_t* rawProj =
            hasProj ? (draw.VertexUniformBytes.data() + Sm3dl::kPicaPackedVertexFloatOffset) : nullptr;
        const bool texturesEmpty = draw.Textures.empty();
        const uint8_t compDomain = static_cast<uint8_t>(draw.CompositionDomain);
        const uint8_t compLayer = static_cast<uint8_t>(draw.Composition.Layer);
        const auto matchesWideEntry = [&](const WideViewportCache& entry) noexcept -> bool {
            return entry.Valid && entry.UniformsAvailable == uniformsAvailable && entry.HasProj == hasProj &&
                   entry.AnyCopyReference == anyCopyReference && entry.TexturesEmpty == texturesEmpty &&
                   entry.WidescreenPlacement == draw.WidescreenPlacement && entry.CompositionDomain == compDomain &&
                   entry.CompositionLayer == compLayer && entry.ScissorMode == draw.ScissorMode &&
                   entry.WidescreenCanvasShift == draw.WidescreenCanvasShift &&
                   entry.ActiveContentOriginY == activeOriginY && entry.ViewportX == draw.ViewportX &&
                   entry.ViewportY == draw.ViewportY && entry.ViewportWidth == draw.ViewportWidth &&
                   entry.ViewportHeight == draw.ViewportHeight &&
                   (draw.ScissorMode != 3U ||
                    (entry.ScissorX1 == draw.ScissorX1 && entry.ScissorY1 == draw.ScissorY1 &&
                     entry.ScissorX2 == draw.ScissorX2 && entry.ScissorY2 == draw.ScissorY2)) &&
                   entry.FramebufferWidth == draw.FramebufferWidth &&
                   entry.FramebufferHeight == draw.FramebufferHeight && entry.TargetWidth == target.Extent.Width &&
                   entry.TargetHeight == target.Extent.Height && entry.Scale == scale &&
                   entry.ScaleY == target.Extent.ScaleY &&
                   (!hasProj || [&]() noexcept {
                       if (entry.ProjUnknown) {
                           float r12 = 0.0F;
                           float r13 = 0.0F;
                           std::memcpy(&r12, rawProj + 48U, sizeof(r12));
                           std::memcpy(&r13, rawProj + 52U, sizeof(r13));
                           constexpr float kEpsilon = 1.0e-6F;
                           if (!(std::abs(r12) <= kEpsilon && std::abs(r13) <= kEpsilon)) {
                               return true;
                           }
                       }
                       const uint8_t* a = entry.ProjBytes.data();
                       const uint8_t* b = rawProj;
#if defined(__aarch64__) && defined(__ARM_NEON)
                       const uint32x4_t d0 = veorq_u32(vld1q_u32(reinterpret_cast<const uint32_t*>(a)),
                                                       vld1q_u32(reinterpret_cast<const uint32_t*>(b)));
                       const uint32x4_t d1 = veorq_u32(vld1q_u32(reinterpret_cast<const uint32_t*>(a + 16U)),
                                                       vld1q_u32(reinterpret_cast<const uint32_t*>(b + 16U)));
                       const uint32x4_t d2 = veorq_u32(vld1q_u32(reinterpret_cast<const uint32_t*>(a + 32U)),
                                                       vld1q_u32(reinterpret_cast<const uint32_t*>(b + 32U)));
                       const uint32x4_t d3 = veorq_u32(vld1q_u32(reinterpret_cast<const uint32_t*>(a + 48U)),
                                                       vld1q_u32(reinterpret_cast<const uint32_t*>(b + 48U)));
                       return vmaxvq_u32(vorrq_u32(vorrq_u32(d0, d1), vorrq_u32(d2, d3))) == 0U;
#else
                       return std::memcmp(a, b, 64U) == 0;
#endif
                   }());
        };
        size_t hitIdx = kWideViewportCacheSlots;
        for (size_t idx = 0U; idx < kWideViewportCacheSlots; ++idx) {
            if (matchesWideEntry(mWideViewportCache[idx])) {
                hitIdx = idx;
                break;
            }
        }
        if (hitIdx < kWideViewportCacheSlots) {
            viewport = mWideViewportCache[hitIdx].Viewport;
            scissor = mWideViewportCache[hitIdx].Scissor;
            if (hitIdx != 0U) {
                const WideViewportCache promoted = mWideViewportCache[hitIdx];
                for (size_t j = hitIdx; j > 0U; --j) {
                    mWideViewportCache[j] = mWideViewportCache[j - 1U];
                }
                mWideViewportCache[0] = promoted;
            }
        } else {
            const float nominalScale = PicaTargetNominalScale(target.Extent);
            const auto wideResult = ResolvePicaWidescreenPlacement(
                draw, target.Extent.WideFactor,
                {.MenusEnabled = mWidescreenMenus,
                 .AllowSplitCorners = false,
                 .CollectRelocatedBounds = false,
                 .AnyCopyReference = anyCopyReference,
                 .ProjectionCache = {&mLastProjectionValid, &mLastProjectionBytes, &mLastProjectionScales}});
            const bool needsCoverage = wideResult.NeedsCoverage;
            const auto& placement = wideResult.Placement;
            Sm3dl::GlWidescreenPresentedAxisInput axisInput;
            axisInput.ViewportY = draw.ViewportY;
            axisInput.ViewportHeight = draw.ViewportHeight;
            axisInput.GuestScissor = draw.ScissorMode == 3U;
            axisInput.ScissorY1 = draw.ScissorY1;
            axisInput.ScissorY2 = draw.ScissorY2;
            axisInput.FramebufferHeight = draw.FramebufferHeight;
            axisInput.ActiveContentHeight = draw.FramebufferHeight == 416U ? 400U : draw.FramebufferHeight;
            axisInput.ActiveContentOriginY = activeOriginY;
            axisInput.TargetHeight = target.Extent.Height;
            axisInput.ResolutionScale = nominalScale;
            axisInput.TargetScaleY = target.Extent.ScaleY;
            const auto axis = Sm3dl::ResolveGlWidescreenPresentedAxis(placement, axisInput);
            const auto edgeX = [&](float native) { return static_cast<int32_t>(std::lround(native * scale)); };
            const int32_t viewportX0 = edgeX(draw.ViewportX);
            viewport = {viewportX0, axis.ViewportBegin,
                        std::max<int32_t>(0, edgeX(draw.ViewportX + draw.ViewportWidth) - viewportX0),
                        axis.ViewportEnd - axis.ViewportBegin};
            int32_t scissorX0 = 0;
            int32_t scissorX1 = static_cast<int32_t>(target.Extent.Width);
            if (draw.ScissorMode == 3U) {
                scissorX0 = edgeX(static_cast<float>(draw.ScissorX1));
                scissorX1 =
                    draw.ScissorX2 >= draw.ScissorX1 ? edgeX(static_cast<float>(draw.ScissorX2) + 1.0F) : scissorX0;
            }
            scissor = {scissorX0, axis.ScissorBegin, std::max<int32_t>(0, scissorX1 - scissorX0),
                       axis.ScissorEnd - axis.ScissorBegin};
            if (!needsCoverage) {
                for (size_t j = kWideViewportCacheSlots - 1U; j > 0U; --j) {
                    mWideViewportCache[j] = mWideViewportCache[j - 1U];
                }
                WideViewportCache& dst = mWideViewportCache[0];
                dst.Valid = true;
                dst.UniformsAvailable = uniformsAvailable;
                dst.HasProj = hasProj;
                dst.ProjUnknown =
                    hasProj && mLastProjectionValid &&
                    mLastProjectionScales.Shape == Sm3dl::GlProjectionShape::Unknown;
                dst.AnyCopyReference = anyCopyReference;
                dst.TexturesEmpty = texturesEmpty;
                dst.WidescreenPlacement = draw.WidescreenPlacement;
                dst.CompositionDomain = compDomain;
                dst.CompositionLayer = compLayer;
                dst.ScissorMode = draw.ScissorMode;
                dst.WidescreenCanvasShift = draw.WidescreenCanvasShift;
                dst.ActiveContentOriginY = activeOriginY;
                dst.ViewportX = draw.ViewportX;
                dst.ViewportY = draw.ViewportY;
                dst.ViewportWidth = draw.ViewportWidth;
                dst.ViewportHeight = draw.ViewportHeight;
                dst.ScissorX1 = draw.ScissorX1;
                dst.ScissorY1 = draw.ScissorY1;
                dst.ScissorX2 = draw.ScissorX2;
                dst.ScissorY2 = draw.ScissorY2;
                dst.FramebufferWidth = draw.FramebufferWidth;
                dst.FramebufferHeight = draw.FramebufferHeight;
                dst.TargetWidth = target.Extent.Width;
                dst.TargetHeight = target.Extent.Height;
                dst.Scale = scale;
                dst.ScaleY = target.Extent.ScaleY;
                if (hasProj) {
                    std::memcpy(dst.ProjBytes.data(), rawProj, 64U);
                }
                dst.Viewport = viewport;
                dst.Scissor = scissor;
            }
        }
    }
    if (viewport.Width <= 0 || viewport.Height <= 0) {
        ++mCounters.PicaNoEffectSkipped;
        return false;
    }
    const DkScissor dkScissor = ToDkScissor(scissor, target.Extent.Width, target.Extent.Height);
    if (dkScissor.width == 0U || dkScissor.height == 0U) {
        ++mCounters.PicaNoEffectSkipped;
        return false;
    }
    const PicaDrawResources& res = mDrawResources;
    const uint32_t indexSize = res.IndexIs16Bit ? 2U : 1U;
    if (draw.Indexed && (res.IndexStream == DK_GPU_ADDR_INVALID || res.IndexBytes % indexSize != 0U)) {
        if (mCounters.PicaDrawsRejected++ < 10U) {
            Deko3d::Log("draw rejected: PICA indexed draw has no/partial indices");
        }
        return false;
    }

    if (Deko3d::ShouldPreserveDirectSnapshotOnDraw(draw.DepthOnly, merger.ColorMask,
                                                   target.PendingDirectSnapshot.has_value())) [[unlikely]] {
        PreservePicaDirectSnapshot(target);
    }
    if (!draw.DepthOnly && merger.ColorMask != 0U &&
        mTargets.ColorAddressShared(draw.RenderTargetNamespace, draw.FramebufferColorPhysicalAddress)) [[unlikely]] {
        PreservePicaDirectSnapshotsAtAddress(draw.RenderTargetNamespace,
                                             draw.FramebufferColorPhysicalAddress);
    }
    if (needFxaaClass && merger.ColorMask != 0U) {
        const bool is3dWorld = Deko3d::IsPica3dWorldDrawForFxaa(draw, is2dUi, anyCopyReference);
        if (is3dWorld) {
            target.Saw3dDrawSinceClear = true;
            target.PostArmedByComposite = false;
        } else if (!target.Saw3dDrawSinceClear &&
                   Deko3d::IsPicaSceneCompositeDrawForPost(anyCopyReference, copySourceUnprocessed3d, draw.DepthOnly,
                                                           viewport.X, viewport.Y, viewport.Width, viewport.Height,
                                                           target.Extent.Width, target.Extent.Height)) {
            // A fullscreen composite of a scene rendered elsewhere (MSR): the
            // pass runs on the next HUD draw (or at the transfer, post_nohud).
            target.Saw3dDrawSinceClear = true;
            target.PostArmedByComposite = true;
            ++mCounters.PicaPostCompositeArms;
        } else if (repaintsPassedScene) {
            // The repaint is the scene itself (config/post_repaint): the
            // re-armed pass runs after it, at the next HUD draw.
        } else if (is2dUi && !(mPostRepaint && anyCopyReference) &&
                   !Deko3d::IsPicaPostProcessDrawForFxaa(draw, merger.ColorMask, anyCopyReference,
                                                         viewport.X, viewport.Y, viewport.Width, viewport.Height,
                                                         dkScissor.width, dkScissor.height,
                                                         target.Extent.Width, target.Extent.Height)) {
            const bool needMsaaSplit = target.MsaaActive && target.Saw3dDrawSinceClear;
            const bool needPostPass =
                PicaPostPassDue(target.Saw3dDrawSinceClear, target.FxaaAppliedSinceClear, FramePostPassActive());
            if (needMsaaSplit) {
                ResolvePicaTargetMsaaIfDirty(target, /*exitMsaa=*/true);
            }
            if (needPostPass) {
                // The scene's depth: what the last 3D draws into this target bound
                // (this HUD draw's own depth when nothing is bound).
                // mBoundDepth only ever holds a PicaDepthTarget (BindPicaTarget, BindPicaDepthOnly).
                PicaDepthTarget* sceneDepth =
                    (mBoundTarget == &target && mBoundDepth != nullptr)
                        ? const_cast<PicaDepthTarget*>(static_cast<const PicaDepthTarget*>(mBoundDepth))
                        : (depth != nullptr ? depth
                           : (target.LastDepthKey.has_value() ? mTargets.FindDepth(*target.LastDepthKey) : nullptr));
                ApplyTargetFxaa(target, sceneDepth);
            }
        }
    }
    if (merger.ColorMask != 0U && !draw.DepthOnly &&
        draw.BottomScrimAlpha > 0.005F && draw.BottomScrimHeightFrac > 0.005F &&
        mUiSolidVertex != nullptr && mUiSolidFragment != nullptr) [[unlikely]] {
        DrawTargetBottomScrim(target, draw.BottomScrimAlpha, draw.BottomScrimHeightFrac);
    }
    DkCmdBuf cmd = mDevice.Cmd();
    FlushPicaInvalidations();
    mDevice.Checkpoint("draw.barrier");
    const bool depthStencilInert =
        !draw.DepthWriteEnabled && !draw.Stencil.Enabled &&
        (!draw.DepthTestEnabled || draw.DepthCompare == Renderer3ds::PicaCompareFunction::Always);
    if (depth == nullptr || (depthStencilInert && (mBoundTarget != &target || mBoundDepth == nullptr))) {
        BindPicaTarget(target, nullptr);
    } else {
        BindPicaTarget(target, depth);
        if (!depthStencilInert) {
            depth->DepthClearValid = false;
        }
    }
    if (merger.ColorMask != 0U) {
        mTargets.BumpTargetWrite(target);
    }
    mDevice.Checkpoint("draw.target");

    if (!mDrawState.ShadersValid || mDrawState.VertexShader != program.Vertex ||
        mDrawState.FragmentShader != program.Fragment) {
        const DkShader* shaders[] = {program.Vertex, program.Fragment};
        dkCmdBufBindShaders(cmd, DkStageFlag_Vertex | DkStageFlag_Fragment, shaders, 2);
        mDrawState.ShadersValid = true;
        mDrawState.VertexShader = program.Vertex;
        mDrawState.FragmentShader = program.Fragment;
    }
    mDevice.Checkpoint("draw.shaders");

    if (res.VertexUniforms != DK_GPU_ADDR_INVALID &&
        (!mDrawState.VertexUboValid || mDrawState.VertexUboGpu != res.VertexUniforms ||
         mDrawState.VertexUboBytes != res.VertexUniformBytes)) {
        dkCmdBufBindUniformBuffer(cmd, DkStage_Vertex, 0, res.VertexUniforms, res.VertexUniformBytes);
        mDrawState.VertexUboValid = true;
        mDrawState.VertexUboGpu = res.VertexUniforms;
        mDrawState.VertexUboBytes = res.VertexUniformBytes;
    }
    if (!noColorShader) {
        if (res.FragmentUniforms != DK_GPU_ADDR_INVALID &&
            (!mDrawState.FragmentUboValid || mDrawState.FragmentUboGpu != res.FragmentUniforms ||
             mDrawState.FragmentUboBytes != res.FragmentUniformBytes)) {
            dkCmdBufBindUniformBuffer(cmd, DkStage_Fragment, 4, res.FragmentUniforms, res.FragmentUniformBytes);
            mDrawState.FragmentUboValid = true;
            mDrawState.FragmentUboGpu = res.FragmentUniforms;
            mDrawState.FragmentUboBytes = res.FragmentUniformBytes;
        }
        if (!mDrawState.TexturesValid || mDrawState.Textures != res.Textures) {
            dkCmdBufBindTextures(cmd, DkStage_Fragment, 1, res.Textures.data(), static_cast<uint32_t>(res.Textures.size()));
            mDrawState.Textures = res.Textures;
        }
        if (!mDrawState.TexturesValid || mDrawState.LightingLut != res.LightingLut) {
            dkCmdBufBindTexture(cmd, DkStage_Fragment, 13, res.LightingLut);
            mDrawState.LightingLut = res.LightingLut;
        }
        mDrawState.TexturesValid = true;
    }
    mDevice.Checkpoint("draw.uniforms");

    // Vertices: compact buffer slots [0 .. ActiveBufferCount), with absent
    // attributes mapped to CompactConstantBinding instead of binding 16 slots.
    if (res.CachedGeometry != nullptr) {
        const PicaCachedGeometry& cached = *res.CachedGeometry;
        const uint32_t bufferCount = cached.DkBufferCount;
        if (!mDrawState.VertexInputValid || mDrawState.VertexInputCacheRevision != cached.CacheRevision) {
            const bool layoutMatched =
                mDrawState.VertexInputValid && mDrawState.VertexInputLayoutId != 0U &&
                mDrawState.VertexInputLayoutId == cached.DkLayoutId;
            if (!layoutMatched &&
                (!mDrawState.VertexInputValid || mDrawState.VertexInputLayoutId != 0U ||
                 mDrawState.ActiveBufferCount != bufferCount ||
                 !DkAttribsEqual(mDrawState.Attribs, cached.DkAttribs) ||
                 !DkBuffersEqual(mDrawState.Buffers, cached.DkBuffers, bufferCount))) {
                dkCmdBufBindVtxAttribState(cmd, cached.DkAttribs.data(),
                                           static_cast<uint32_t>(cached.DkAttribs.size()));
                dkCmdBufBindVtxBufferState(cmd, cached.DkBuffers.data(), bufferCount);
                mDrawState.VertexInputValid = true;
                mDrawState.Attribs = cached.DkAttribs;
                std::memcpy(mDrawState.Buffers.data(), cached.DkBuffers.data(),
                            bufferCount * sizeof(DkVtxBufferState));
                mDrawState.ActiveBufferCount = static_cast<uint8_t>(bufferCount);
            }
            mDrawState.VertexInputLayoutId = cached.DkLayoutId;
            dkCmdBufBindVtxBuffers(cmd, 0, cached.DkExtents.data(), bufferCount);
            mDrawState.VertexInputCacheRevision = cached.CacheRevision;
        }
    } else {
        std::array<DkVtxAttribState, kPicaVertexAttributeCount> attributes;
        std::array<DkVtxBufferState, kPicaVertexAttributeCount> buffers;
        std::array<DkBufExtents, kPicaVertexAttributeCount> extents;
        const uint32_t bufferCount = FillDkVertexInputState(
            res.Vertices, res.VertexStream, mResources.ConstantAttribute(), attributes, buffers, extents);
        if (!mDrawState.VertexInputValid || mDrawState.ActiveBufferCount != bufferCount ||
            !DkAttribsEqual(mDrawState.Attribs, attributes) ||
            !DkBuffersEqual(mDrawState.Buffers, buffers, bufferCount)) {
            dkCmdBufBindVtxAttribState(cmd, attributes.data(), static_cast<uint32_t>(attributes.size()));
            dkCmdBufBindVtxBufferState(cmd, buffers.data(), bufferCount);
            mDrawState.VertexInputValid = true;
            mDrawState.Attribs = attributes;
            std::memcpy(mDrawState.Buffers.data(), buffers.data(), bufferCount * sizeof(DkVtxBufferState));
            mDrawState.ActiveBufferCount = static_cast<uint8_t>(bufferCount);
            mDrawState.VertexInputLayoutId = 0U;
        }
        dkCmdBufBindVtxBuffers(cmd, 0, extents.data(), bufferCount);
        mDrawState.VertexInputCacheRevision = 0U;
    }
    mDevice.Checkpoint("draw.vertex");

    // Output merger: blend, else the logic op (COPY = off).
    if (merger.BlendEnable) {
        const uint64_t blendKey =
            static_cast<uint64_t>(static_cast<uint8_t>(draw.Blend.EquationRgb)) |
            (static_cast<uint64_t>(static_cast<uint8_t>(draw.Blend.EquationAlpha)) << 8U) |
            (static_cast<uint64_t>(static_cast<uint8_t>(draw.Blend.SourceRgb)) << 16U) |
            (static_cast<uint64_t>(static_cast<uint8_t>(draw.Blend.DestRgb)) << 24U) |
            (static_cast<uint64_t>(static_cast<uint8_t>(draw.Blend.SourceAlpha)) << 32U) |
            (static_cast<uint64_t>(static_cast<uint8_t>(draw.Blend.DestAlpha)) << 40U);
        if (!mDrawState.BlendStateValid || mDrawState.BlendKey != blendKey) {
            DkBlendState blend{};
            dkBlendStateDefaults(&blend);
            blend.colorBlendOp = static_cast<DkBlendOp>(DekoBlendOp(draw.Blend.EquationRgb));
            blend.alphaBlendOp = static_cast<DkBlendOp>(DekoBlendOp(draw.Blend.EquationAlpha));
            blend.srcColorBlendFactor = static_cast<DkBlendFactor>(DekoBlendFactor(draw.Blend.SourceRgb));
            blend.dstColorBlendFactor = static_cast<DkBlendFactor>(DekoBlendFactor(draw.Blend.DestRgb));
            blend.srcAlphaBlendFactor = static_cast<DkBlendFactor>(DekoBlendFactor(draw.Blend.SourceAlpha));
            blend.dstAlphaBlendFactor = static_cast<DkBlendFactor>(DekoBlendFactor(draw.Blend.DestAlpha));
            dkCmdBufBindBlendState(cmd, 0, &blend);
            mDrawState.BlendStateValid = true;
            mDrawState.BlendKey = blendKey;
        }
        if (merger.UsesConstantColor &&
            (!mDrawState.BlendConstValid ||
             !Float4BitEqual(mDrawState.BlendConst.data(), draw.Blend.ConstantColor))) {
            dkCmdBufSetBlendConst(cmd, draw.Blend.ConstantColor[0], draw.Blend.ConstantColor[1],
                                  draw.Blend.ConstantColor[2], draw.Blend.ConstantColor[3]);
            mDrawState.BlendConstValid = true;
            std::memcpy(mDrawState.BlendConst.data(), draw.Blend.ConstantColor,
                        sizeof(draw.Blend.ConstantColor));
        }
    }
    // Fragments with alpha zero of an alpha-blended draw that writes neither
    // depth nor stencil change nothing; the alpha test drops them before the
    // blend touches the target.
    const bool alphaZeroDrop = mFrameAlphaZeroDropActive && merger.BlendEnable && merger.AlphaZeroKeepsDestination &&
                               !draw.DepthWriteEnabled && !draw.Stencil.Enabled && draw.FragmentOperationMode == 0U;
    if (alphaZeroDrop) {
        ++mCounters.PicaDrawsAlphaZeroDrop;
    }
    if (!mDrawState.OutputMergerValid || mDrawState.BlendEnable != merger.BlendEnable ||
        mDrawState.LogicOp != merger.LogicOp || mDrawState.AlphaZeroDrop != alphaZeroDrop) {
        DkColorState colorState;
        dkColorStateDefaults(&colorState);
        if (merger.BlendEnable) {
            dkColorStateSetBlendEnable(&colorState, 0, true);
        } else {
            colorState.logicOp = static_cast<DkLogicOp>(merger.LogicOp);
        }
        if (alphaZeroDrop) {
            colorState.alphaCompareOp = DkCompareOp_Greater;
            if (!mDrawState.AlphaRefZeroSet) {
                dkCmdBufSetAlphaRef(cmd, 0.0F);
                mDrawState.AlphaRefZeroSet = true;
            }
        }
        dkCmdBufBindColorState(cmd, &colorState);
        mDrawState.BlendEnable = merger.BlendEnable;
        mDrawState.LogicOp = merger.LogicOp;
        mDrawState.AlphaZeroDrop = alphaZeroDrop;
    }
    if (!mDrawState.OutputMergerValid || mDrawState.ColorMask != merger.ColorMask) {
        DkColorWriteState writeState;
        dkColorWriteStateDefaults(&writeState);
        dkColorWriteStateSetMask(&writeState, 0, merger.ColorMask);
        dkCmdBufBindColorWriteState(cmd, &writeState);
        mDrawState.ColorMask = merger.ColorMask;
    }
    mDrawState.OutputMergerValid = true;
    mDevice.Checkpoint("draw.blend");

    const bool depthTestEnable = (depth != nullptr) && (draw.DepthTestEnabled || draw.DepthWriteEnabled);
    const uint8_t depthCompare = draw.DepthTestEnabled ? DekoCompareOp(draw.DepthCompare) : 8U;
    uint64_t depthStencilKey =
        (depthTestEnable ? 1ULL : 0ULL) | (draw.DepthWriteEnabled ? 2ULL : 0ULL) |
        (static_cast<uint64_t>(depthCompare) << 2U) | (draw.Stencil.Enabled ? (1ULL << 10U) : 0ULL);
    if (draw.Stencil.Enabled) {
        depthStencilKey |= (static_cast<uint64_t>(static_cast<uint8_t>(draw.Stencil.Fail)) << 16U) |
                           (static_cast<uint64_t>(static_cast<uint8_t>(draw.Stencil.DepthFail)) << 24U) |
                           (static_cast<uint64_t>(static_cast<uint8_t>(draw.Stencil.Pass)) << 32U) |
                           (static_cast<uint64_t>(static_cast<uint8_t>(draw.Stencil.Compare)) << 40U);
        const auto wm = static_cast<uint8_t>(draw.Stencil.WriteMask);
        const auto ref = static_cast<uint8_t>(draw.Stencil.Reference);
        const auto cm = static_cast<uint8_t>(draw.Stencil.CompareMask);
        if (!mDrawState.StencilDynamicValid || mDrawState.StencilWriteMask != wm || mDrawState.StencilRef != ref ||
            mDrawState.StencilCompareMask != cm) {
            dkCmdBufSetStencil(cmd, DkFace_FrontAndBack, wm, ref, cm);
            mDrawState.StencilDynamicValid = true;
            mDrawState.StencilWriteMask = wm;
            mDrawState.StencilRef = ref;
            mDrawState.StencilCompareMask = cm;
        }
    }
    if (!mDrawState.DepthStencilValid || mDrawState.DepthStencilKey != depthStencilKey) {
        DkDepthStencilState depthStencil;
        dkDepthStencilStateDefaults(&depthStencil);
        depthStencil.depthTestEnable = depthTestEnable;
        depthStencil.depthWriteEnable = draw.DepthWriteEnabled;
        depthStencil.depthCompareOp = static_cast<DkCompareOp>(depthCompare);
        depthStencil.stencilTestEnable = draw.Stencil.Enabled;
        if (draw.Stencil.Enabled) {
            const auto fail = static_cast<DkStencilOp>(DekoStencilOp(draw.Stencil.Fail));
            const auto depthFail = static_cast<DkStencilOp>(DekoStencilOp(draw.Stencil.DepthFail));
            const auto pass = static_cast<DkStencilOp>(DekoStencilOp(draw.Stencil.Pass));
            const auto compare = static_cast<DkCompareOp>(DekoCompareOp(draw.Stencil.Compare));
            depthStencil.stencilFrontFailOp = fail;
            depthStencil.stencilFrontDepthFailOp = depthFail;
            depthStencil.stencilFrontPassOp = pass;
            depthStencil.stencilFrontCompareOp = compare;
            depthStencil.stencilBackFailOp = fail;
            depthStencil.stencilBackDepthFailOp = depthFail;
            depthStencil.stencilBackPassOp = pass;
            depthStencil.stencilBackCompareOp = compare;
        }
        dkCmdBufBindDepthStencilState(cmd, &depthStencil);
        mDrawState.DepthStencilValid = true;
        mDrawState.DepthStencilKey = depthStencilKey;
    }

    // Clip at near/far like the PICA (GL disables GL_DEPTH_CLAMP here).
    const PicaCullPlan cull = PlanPicaCull(draw.CullMode, draw.FramebufferFlipped, mCullInvert);
    const DkFace dkCull = !cull.Enabled ? DkFace_None : (cull.CullFront ? DkFace_Front : DkFace_Back);
    const DkFrontFace dkFront = cull.FrontCcw ? DkFrontFace_CCW : DkFrontFace_CW;
    // A depth-only copy (PicaDrawView::DepthOnly, config/depth_prepass)
    // writes its depth pushed back by a few depth units.
    if (!mDrawState.RasterValid || mDrawState.CullMode != dkCull || mDrawState.FrontFace != dkFront ||
        mDrawState.DepthBias != draw.DepthOnly) {
        DkRasterizerState rasterizer;
        dkRasterizerStateDefaults(&rasterizer);
        rasterizer.depthClampEnable = 0;
        rasterizer.cullMode = dkCull;
        rasterizer.frontFace = dkFront;
        rasterizer.depthBiasEnableMask = draw.DepthOnly ? DkPolygonFlag_All : 0U;
        dkCmdBufBindRasterizerState(cmd, &rasterizer);
        if (draw.DepthOnly && !mDrawState.DepthBiasValueSet) {
            dkCmdBufSetDepthBias(cmd, Renderer3ds::kPicaDepthOnlyBiasUnits, 0.0F, 0.0F);
            mDrawState.DepthBiasValueSet = true;
        }
        mDrawState.RasterValid = true;
        mDrawState.CullMode = dkCull;
        mDrawState.FrontFace = dkFront;
        mDrawState.DepthBias = draw.DepthOnly;
    }
    mDevice.Checkpoint("draw.raster");

    if (!mDrawState.ViewportValid || !(mDrawState.Viewport == viewport)) {
        ApplyDkViewport(cmd, static_cast<float>(viewport.X), static_cast<float>(viewport.Y),
                        static_cast<float>(viewport.Width), static_cast<float>(viewport.Height));
        mDrawState.ViewportValid = true;
        mDrawState.Viewport = viewport;
    }
    if (!mDrawState.ScissorValid || mDrawState.Scissor.x != dkScissor.x || mDrawState.Scissor.y != dkScissor.y ||
        mDrawState.Scissor.width != dkScissor.width || mDrawState.Scissor.height != dkScissor.height) {
        dkCmdBufSetScissors(cmd, 0, &dkScissor, 1);
        mDrawState.ScissorValid = true;
        mDrawState.Scissor = dkScissor;
    }
    mDevice.Checkpoint("draw.viewport");

    // GPU marks: a change between stencil draws and other draws ends a run.
    if (draw.Stencil.Enabled != mDrawRunStencil) {
        MarkDrawRun();
        mDrawRunStencil = draw.Stencil.Enabled;
    }
    const auto primitive = static_cast<DkPrimitive>(DekoPrimitive(draw.Topology));
    if (draw.Indexed) {
        const DkIdxFormat idxFormat = res.IndexIs16Bit ? DkIdxFormat_Uint16 : DkIdxFormat_Uint8;
        if (!mDrawState.IndexValid || mDrawState.IndexFormat != idxFormat ||
            mDrawState.IndexStream != res.IndexStream) {
            dkCmdBufBindIdxBuffer(cmd, idxFormat, res.IndexStream);
            mDrawState.IndexValid = true;
            mDrawState.IndexFormat = idxFormat;
            mDrawState.IndexStream = res.IndexStream;
        }
    }
    const auto issueDraw = [&]() {
        if (draw.Indexed) {
            dkCmdBufDrawIndexed(cmd, primitive, res.IndexBytes / indexSize, 1, 0, draw.BaseVertex, 0);
        } else {
            dkCmdBufDraw(cmd, primitive, draw.VertexCount, 1, 0, 0);
        }
    };
    const PicaGlyphOutlinePlan outlinePlan =
        PlanPicaGlyphOutline(draw.GlyphOutline, scale, merger, draw.Blend, draw.DepthOnly,
                             draw.GlyphOutlineGain);
    if (outlinePlan.Active) [[unlikely]] {
        // Two-tier feathered outline: DkBlendOp_Max ignores ConstAlpha blend
        // factors on Maxwell hardware, so gather outer coverage (max_outer)
        // into target alpha, scale target alpha once by OuterWeight/InnerWeight
        // using a single clip-space triangle, gather inner coverage via Max
        // (max(OuterWeight/InnerWeight * outer, inner)), scale target alpha
        // once by InnerWeight (= max(OuterWeight * outer, InnerWeight * inner)),
        // then darken target RGB once by (1 - dstA) and clear dstA before
        // drawing the glyph itself on top.
        static constexpr std::array<std::array<float, 2>, 16> kOuterRing{{
            {1.0000F, 0.0000F},  {0.9239F, 0.3827F},  {0.7071F, 0.7071F},  {0.3827F, 0.9239F},
            {0.0000F, 1.0000F},  {-0.3827F, 0.9239F}, {-0.7071F, 0.7071F}, {-0.9239F, 0.3827F},
            {-1.0000F, 0.0000F}, {-0.9239F, -0.3827F}, {-0.7071F, -0.7071F}, {-0.3827F, -0.9239F},
            {0.0000F, -1.0000F}, {0.3827F, -0.9239F}, {0.7071F, -0.7071F}, {0.9239F, -0.3827F},
        }};
        static constexpr std::array<std::array<float, 2>, 8> kInnerRing{{
            {0.5000F, 0.0000F},  {0.3536F, 0.3536F},  {0.0000F, 0.5000F},  {-0.3536F, 0.3536F},
            {-0.5000F, 0.0000F}, {-0.3536F, -0.3536F}, {0.0000F, -0.5000F}, {0.3536F, -0.3536F},
        }};
        const float reach = outlinePlan.ReachPixels;
        const auto drawAt = [&](float dx, float dy) {
            ApplyDkViewport(cmd, static_cast<float>(viewport.X) + dx * reach,
                            static_cast<float>(viewport.Y) + dy * reach,
                            static_cast<float>(viewport.Width), static_cast<float>(viewport.Height));
            issueDraw();
        };

        DkColorState outlineColor;
        dkColorStateDefaults(&outlineColor);
        dkColorStateSetBlendEnable(&outlineColor, 0, true);
        dkCmdBufBindColorState(cmd, &outlineColor);

        DkColorWriteState alphaOnly;
        dkColorWriteStateDefaults(&alphaOnly);
        dkColorWriteStateSetMask(&alphaOnly, 0, DkColorMask_A);
        DkColorWriteState allChannels;
        dkColorWriteStateDefaults(&allChannels);
        dkColorWriteStateSetMask(&allChannels, 0, DkColorMask_RGBA);

        DkBlendState gatherMax{};
        dkBlendStateDefaults(&gatherMax);
        gatherMax.colorBlendOp = DkBlendOp_Add;
        gatherMax.srcColorBlendFactor = DkBlendFactor_Zero;
        gatherMax.dstColorBlendFactor = DkBlendFactor_One;
        gatherMax.alphaBlendOp = DkBlendOp_Max;
        gatherMax.srcAlphaBlendFactor = DkBlendFactor_One;
        gatherMax.dstAlphaBlendFactor = DkBlendFactor_One;

        dkCmdBufClearColorFloat(cmd, 0, DkColorMask_A, 0.0F, 0.0F, 0.0F, 0.0F);
        dkCmdBufBindColorWriteState(cmd, &alphaOnly);
        dkCmdBufBindBlendState(cmd, 0, &gatherMax);

        constexpr uint32_t kSolidParamsBytes = AlignUp(20U * sizeof(float), DK_UNIFORM_BUF_ALIGNMENT);
        constexpr float kSolidTri[3 * 8] = {
            -1.0F, -1.0F, 0.0F, 1.0F, 0.0F, 0.0F, 0.0F, 1.0F,
             3.0F, -1.0F, 0.0F, 1.0F, 0.0F, 0.0F, 0.0F, 1.0F,
            -1.0F,  3.0F, 0.0F, 1.0F, 0.0F, 0.0F, 0.0F, 1.0F,
        };
        StreamSpan solidParams{};
        StreamSpan solidVerts{};
        bool useTwoTierScale = mUiSolidVertex != nullptr && mUiSolidFragment != nullptr &&
                               target.Extent.Width != 0U && target.Extent.Height != 0U;
        if (useTwoTierScale) {
            solidParams = mDevice.Stream(kSolidParamsBytes, DK_UNIFORM_BUF_ALIGNMENT);
            solidVerts = mDevice.Stream(sizeof(kSolidTri), 16U);
            if (solidParams.Cpu == nullptr || solidVerts.Cpu == nullptr) {
                useTwoTierScale = false;
            } else {
                static constexpr float kIdentityParams[20] = {
                    1.0F, 0.0F, 0.0F, 0.0F,
                    0.0F, 1.0F, 0.0F, 0.0F,
                    0.0F, 0.0F, 1.0F, 0.0F,
                    0.0F, 0.0F, 0.0F, 1.0F,
                    1.0F, 0.0F, 0.0F, 0.0F,
                };
                std::memcpy(solidParams.Cpu, kIdentityParams, sizeof(kIdentityParams));
                std::memcpy(solidVerts.Cpu, kSolidTri, sizeof(kSolidTri));
            }
        }

        if (useTwoTierScale) {
            const auto bindSolidPipeline = [&]() {
                DkRasterizerState quadRaster;
                dkRasterizerStateDefaults(&quadRaster);
                quadRaster.cullMode = DkFace_None;
                dkCmdBufBindRasterizerState(cmd, &quadRaster);
                DkDepthStencilState quadDepth;
                dkDepthStencilStateDefaults(&quadDepth);
                quadDepth.depthTestEnable = 0;
                quadDepth.depthWriteEnable = 0;
                quadDepth.stencilTestEnable = 0;
                dkCmdBufBindDepthStencilState(cmd, &quadDepth);
                ApplyDkViewport(cmd, 0.0F, 0.0F, static_cast<float>(target.Extent.Width),
                                static_cast<float>(target.Extent.Height));
                DkVtxAttribState attributes[2] = {};
                attributes[0].bufferId = 0;
                attributes[0].offset = 0;
                attributes[0].size = DkVtxAttribSize_4x32;
                attributes[0].type = DkVtxAttribType_Float;
                attributes[1].bufferId = 0;
                attributes[1].offset = 16;
                attributes[1].size = DkVtxAttribSize_4x32;
                attributes[1].type = DkVtxAttribType_Float;
                const DkVtxBufferState buffer = {8U * sizeof(float), 0U};
                const DkBufExtents extent = {solidVerts.Gpu, sizeof(kSolidTri)};
                dkCmdBufBindVtxAttribState(cmd, attributes, 2);
                dkCmdBufBindVtxBufferState(cmd, &buffer, 1);
                dkCmdBufBindVtxBuffers(cmd, 0, &extent, 1);
                const DkShader* uiShaders[] = {mUiSolidVertex, mUiSolidFragment};
                dkCmdBufBindShaders(cmd, DkStageFlag_Vertex | DkStageFlag_Fragment, uiShaders, 2);
                dkCmdBufBindUniformBuffer(cmd, DkStage_Vertex, 0, solidParams.Gpu, kSolidParamsBytes);
            };
            const auto rebindPicaPipeline = [&]() {
                const DkShader* picaShaders[] = {program.Vertex, program.Fragment};
                dkCmdBufBindShaders(cmd, DkStageFlag_Vertex | DkStageFlag_Fragment, picaShaders, 2);
                if (res.VertexUniforms != DK_GPU_ADDR_INVALID) {
                    dkCmdBufBindUniformBuffer(cmd, DkStage_Vertex, 0, res.VertexUniforms, res.VertexUniformBytes);
                }
                if (res.CachedGeometry != nullptr) {
                    const PicaCachedGeometry& cached = *res.CachedGeometry;
                    dkCmdBufBindVtxAttribState(cmd, cached.DkAttribs.data(),
                                               static_cast<uint32_t>(cached.DkAttribs.size()));
                    dkCmdBufBindVtxBufferState(cmd, cached.DkBuffers.data(), cached.DkBufferCount);
                    dkCmdBufBindVtxBuffers(cmd, 0, cached.DkExtents.data(), cached.DkBufferCount);
                } else {
                    std::array<DkVtxAttribState, kPicaVertexAttributeCount> attributes;
                    std::array<DkVtxBufferState, kPicaVertexAttributeCount> buffers;
                    std::array<DkBufExtents, kPicaVertexAttributeCount> extents;
                    const uint32_t bufferCount = FillDkVertexInputState(
                        res.Vertices, res.VertexStream, mResources.ConstantAttribute(), attributes, buffers, extents);
                    dkCmdBufBindVtxAttribState(cmd, attributes.data(), static_cast<uint32_t>(attributes.size()));
                    dkCmdBufBindVtxBufferState(cmd, buffers.data(), bufferCount);
                    dkCmdBufBindVtxBuffers(cmd, 0, extents.data(), bufferCount);
                }
                DkDepthStencilState picaDepth;
                dkDepthStencilStateDefaults(&picaDepth);
                picaDepth.depthTestEnable = depthTestEnable;
                picaDepth.depthWriteEnable = draw.DepthWriteEnabled;
                picaDepth.depthCompareOp = static_cast<DkCompareOp>(depthCompare);
                picaDepth.stencilTestEnable = draw.Stencil.Enabled;
                if (draw.Stencil.Enabled) {
                    const auto fail = static_cast<DkStencilOp>(DekoStencilOp(draw.Stencil.Fail));
                    const auto depthFail = static_cast<DkStencilOp>(DekoStencilOp(draw.Stencil.DepthFail));
                    const auto pass = static_cast<DkStencilOp>(DekoStencilOp(draw.Stencil.Pass));
                    const auto compare = static_cast<DkCompareOp>(DekoCompareOp(draw.Stencil.Compare));
                    picaDepth.stencilFrontFailOp = fail;
                    picaDepth.stencilFrontDepthFailOp = depthFail;
                    picaDepth.stencilFrontPassOp = pass;
                    picaDepth.stencilFrontCompareOp = compare;
                    picaDepth.stencilBackFailOp = fail;
                    picaDepth.stencilBackDepthFailOp = depthFail;
                    picaDepth.stencilBackPassOp = pass;
                    picaDepth.stencilBackCompareOp = compare;
                }
                dkCmdBufBindDepthStencilState(cmd, &picaDepth);
                DkRasterizerState picaRaster;
                dkRasterizerStateDefaults(&picaRaster);
                picaRaster.depthClampEnable = 0;
                picaRaster.cullMode = dkCull;
                picaRaster.frontFace = dkFront;
                picaRaster.depthBiasEnableMask = draw.DepthOnly ? DkPolygonFlag_All : 0U;
                dkCmdBufBindRasterizerState(cmd, &picaRaster);
            };

            // 1) Gather outer 16-tap halo into target alpha, then scale once by OuterWeight/InnerWeight.
            for (const auto& pt : kOuterRing) {
                drawAt(pt[0], pt[1]);
            }
            DkBlendState scaleAlpha{};
            dkBlendStateDefaults(&scaleAlpha);
            scaleAlpha.colorBlendOp = DkBlendOp_Add;
            scaleAlpha.srcColorBlendFactor = DkBlendFactor_Zero;
            scaleAlpha.dstColorBlendFactor = DkBlendFactor_One;
            scaleAlpha.alphaBlendOp = DkBlendOp_Add;
            scaleAlpha.srcAlphaBlendFactor = DkBlendFactor_Zero;
            scaleAlpha.dstAlphaBlendFactor = DkBlendFactor_ConstAlpha;
            bindSolidPipeline();
            dkCmdBufBindColorWriteState(cmd, &alphaOnly);
            dkCmdBufBindBlendState(cmd, 0, &scaleAlpha);
            dkCmdBufSetBlendConst(cmd, 0.0F, 0.0F, 0.0F, outlinePlan.OuterToInnerRatio);
            dkCmdBufDraw(cmd, DkPrimitive_Triangles, 3, 1, 0, 0);

            // 2) Gather inner 8-tap core via Max, then scale combined alpha once by InnerWeight.
            rebindPicaPipeline();
            dkCmdBufBindBlendState(cmd, 0, &gatherMax);
            for (const auto& pt : kInnerRing) {
                drawAt(pt[0], pt[1]);
            }
            bindSolidPipeline();
            dkCmdBufBindColorWriteState(cmd, &alphaOnly);
            if (outlinePlan.GainDoublings != 0U) {
                // Saturating gain: dstA = min(1, dstA + 1 * dstA) per pass (the
                // solid triangle outputs alpha 1), so dim glyphs outline fully.
                DkBlendState doubleAlpha{};
                dkBlendStateDefaults(&doubleAlpha);
                doubleAlpha.colorBlendOp = DkBlendOp_Add;
                doubleAlpha.srcColorBlendFactor = DkBlendFactor_Zero;
                doubleAlpha.dstColorBlendFactor = DkBlendFactor_One;
                doubleAlpha.alphaBlendOp = DkBlendOp_Add;
                doubleAlpha.srcAlphaBlendFactor = DkBlendFactor_DstAlpha;
                doubleAlpha.dstAlphaBlendFactor = DkBlendFactor_One;
                dkCmdBufBindBlendState(cmd, 0, &doubleAlpha);
                for (uint8_t pass = 0U; pass < outlinePlan.GainDoublings; ++pass) {
                    dkCmdBufDraw(cmd, DkPrimitive_Triangles, 3, 1, 0, 0);
                }
            }
            dkCmdBufBindBlendState(cmd, 0, &scaleAlpha);
            dkCmdBufSetBlendConst(cmd, 0.0F, 0.0F, 0.0F, outlinePlan.InnerWeight);
            dkCmdBufDraw(cmd, DkPrimitive_Triangles, 3, 1, 0, 0);

            // 3) Darken target RGB once by (1 - dstAlpha) and clear target alpha.
            DkBlendState darkenRgb{};
            dkBlendStateDefaults(&darkenRgb);
            darkenRgb.colorBlendOp = DkBlendOp_Add;
            darkenRgb.srcColorBlendFactor = DkBlendFactor_Zero;
            darkenRgb.dstColorBlendFactor = DkBlendFactor_InvDstAlpha;
            darkenRgb.alphaBlendOp = DkBlendOp_Add;
            darkenRgb.srcAlphaBlendFactor = DkBlendFactor_Zero;
            darkenRgb.dstAlphaBlendFactor = DkBlendFactor_Zero;
            dkCmdBufBindColorWriteState(cmd, &allChannels);
            dkCmdBufBindBlendState(cmd, 0, &darkenRgb);
            dkCmdBufDraw(cmd, DkPrimitive_Triangles, 3, 1, 0, 0);

            rebindPicaPipeline();
        } else {
            for (const auto& pt : kOuterRing) {
                drawAt(pt[0], pt[1]);
            }
            for (const auto& pt : kInnerRing) {
                drawAt(pt[0], pt[1]);
            }
            dkCmdBufBindColorWriteState(cmd, &allChannels);
            DkBlendState darkenRgb{};
            dkBlendStateDefaults(&darkenRgb);
            darkenRgb.colorBlendOp = DkBlendOp_Add;
            darkenRgb.srcColorBlendFactor = DkBlendFactor_Zero;
            darkenRgb.dstColorBlendFactor = DkBlendFactor_InvDstAlpha;
            darkenRgb.alphaBlendOp = DkBlendOp_Add;
            darkenRgb.srcAlphaBlendFactor = DkBlendFactor_Zero;
            darkenRgb.dstAlphaBlendFactor = DkBlendFactor_Zero;
            dkCmdBufBindBlendState(cmd, 0, &darkenRgb);
            drawAt(0.0F, 0.0F);
            for (const auto& pt : kInnerRing) {
                drawAt(pt[0], pt[1]);
            }
            for (const auto& pt : kOuterRing) {
                drawAt(pt[0], pt[1]);
            }
        }

        DkColorWriteState writeState;
        dkColorWriteStateDefaults(&writeState);
        dkColorWriteStateSetMask(&writeState, 0, merger.ColorMask);
        dkCmdBufBindColorWriteState(cmd, &writeState);
        ApplyDkViewport(cmd, static_cast<float>(viewport.X), static_cast<float>(viewport.Y),
                        static_cast<float>(viewport.Width), static_cast<float>(viewport.Height));
        DkBlendState blend{};
        dkBlendStateDefaults(&blend);
        blend.colorBlendOp = static_cast<DkBlendOp>(DekoBlendOp(draw.Blend.EquationRgb));
        blend.alphaBlendOp = static_cast<DkBlendOp>(DekoBlendOp(draw.Blend.EquationAlpha));
        blend.srcColorBlendFactor = static_cast<DkBlendFactor>(DekoBlendFactor(draw.Blend.SourceRgb));
        blend.dstColorBlendFactor = static_cast<DkBlendFactor>(DekoBlendFactor(draw.Blend.DestRgb));
        blend.srcAlphaBlendFactor = static_cast<DkBlendFactor>(DekoBlendFactor(draw.Blend.SourceAlpha));
        blend.dstAlphaBlendFactor = static_cast<DkBlendFactor>(DekoBlendFactor(draw.Blend.DestAlpha));
        dkCmdBufBindBlendState(cmd, 0, &blend);
        if (merger.UsesConstantColor) {
            dkCmdBufSetBlendConst(cmd, draw.Blend.ConstantColor[0], draw.Blend.ConstantColor[1],
                                  draw.Blend.ConstantColor[2], draw.Blend.ConstantColor[3]);
            mDrawState.BlendConstValid = true;
            std::memcpy(mDrawState.BlendConst.data(), draw.Blend.ConstantColor,
                        sizeof(draw.Blend.ConstantColor));
        } else {
            mDrawState.BlendConstValid = false;
        }
        DkColorState colorState;
        dkColorStateDefaults(&colorState);
        dkColorStateSetBlendEnable(&colorState, 0, true);
        if (alphaZeroDrop) {
            colorState.alphaCompareOp = DkCompareOp_Greater;
        }
        dkCmdBufSetAlphaRef(cmd, 0.0F);
        mDrawState.AlphaRefZeroSet = true;
        dkCmdBufBindColorState(cmd, &colorState);
    }
    issueDraw();
    mDevice.NoteRenderTargetWrite();
    if (target.HwCompressed && merger.ColorMask != 0U) {
        mDevice.NoteCompressedTargetWrite();
    }
    if (mBoundTargetIsMsaa && merger.ColorMask != 0U) {
        target.MsaaColorDirty = true;
    }
    return true;
}

bool GfxRenderingAPIDeko3d::SubmitPicaRawTextureCopy(const GfxNativePicaDisplayTransferView& transfer,
                                                     std::string* error) {
    ++mCalls.Transfers;
    if (!mDeviceReady) {
        if (transfer.MaterializeGuest && mPhysicalMemoryComplete && !mPhysicalMemoryComplete(transfer.CompletionId)) {
            if (error != nullptr) {
                *error = "raw PICA copy completion failed";
            }
            return false;
        }
        return true;
    }
    EnsureFrame();
    Deko3d::PicaTargets::PicaRawCopyTargets rawTargets;
    PicaRawCopy::RawCopyPlan plan;
    bool alreadyHandled = false;
    bool needsGuestComplete = false;
    std::string why;
    if (!mTargets.PlanRawCopy(transfer, rawTargets, plan, alreadyHandled, needsGuestComplete, &why)) {
        if (mCounters.PicaTransfersRejected++ < 10U) {
            Deko3d::Log("raw copy rejected: %s (ns %llu, %08x -> %08x, bytes %u, in %ux%u, out %ux%u)", why.c_str(),
                        static_cast<unsigned long long>(transfer.RenderTargetNamespace), transfer.InputPhysicalAddress,
                        transfer.OutputPhysicalAddress, transfer.TextureCopyBytes, transfer.InputWidth,
                        transfer.InputHeight, transfer.OutputWidth, transfer.OutputHeight);
        }
        if (error != nullptr) {
            *error = why;
        }
        return false;
    }
    if (alreadyHandled) {
        if (needsGuestComplete && mPhysicalMemoryComplete && !mPhysicalMemoryComplete(transfer.CompletionId)) {
            if (error != nullptr) {
                *error = "raw PICA copy completion failed";
            }
            return false;
        }
        return true;
    }
    ApplyPendingPicaColorFills(*rawTargets.SourceKey, *rawTargets.SourceTarget);
    for (const auto& [dstKey, dstTarget] : rawTargets.DestinationUpdates) {
        if (dstKey == nullptr || dstTarget == nullptr) {
            continue;
        }
        if (dstTarget->PendingDirectSnapshot.has_value()) [[unlikely]] {
            PreservePicaDirectSnapshot(*dstTarget);
        }
        ApplyPendingPicaColorFills(*dstKey, *dstTarget);
    }
    for (const auto& [retiredKey, retiredTarget] : rawTargets.RetiredTargets) {
        (void)retiredKey;
        if (retiredTarget != nullptr && retiredTarget->PendingDirectSnapshot.has_value()) [[unlikely]] {
            PreservePicaDirectSnapshot(*retiredTarget);
        }
    }
    ResolvePicaTargetMsaaIfDirty(*rawTargets.SourceTarget, false);
    if (!mTargets.CaptureRawCopy(transfer, rawTargets, std::move(plan), &why)) {
        if (mCounters.PicaTransfersRejected++ < 10U) {
            Deko3d::Log("raw copy failed: %s", why.c_str());
        }
        if (error != nullptr) {
            *error = why;
        }
        return false;
    }
    if (!rawTargets.RetiredTargets.empty()) {
        mBoundTarget = nullptr;
        mBoundDepth = nullptr;
        mBoundTargetIsMsaa = false;
        mBoundDepthIsMsaa = false;
        mDrawState.MultisampleValid = false;
        mDrawState.ScissorValid = false;
    }
    if (transfer.MaterializeGuest && mPhysicalMemoryComplete && !mPhysicalMemoryComplete(transfer.CompletionId)) {
        if (error != nullptr) {
            *error = "raw PICA copy completion failed";
        }
        return false;
    }
    ++mCounters.PicaTransfers;
    return true;
}

bool GfxRenderingAPIDeko3d::SubmitPicaCopyDisplayTransfer(const GfxNativePicaDisplayTransferView& transfer,
                                                          std::string* error) {
    ++mCalls.Transfers;
    if (!mDeviceReady) {
        return true;
    }
    EnsureFrame();
    bool targetRebound = false;
    std::string why;
    if (!mTargets.CaptureCopyDisplayTransfer(transfer, &targetRebound, &why)) {
        if (mCounters.PicaTransfersRejected++ < 10U) {
            Deko3d::Log("copy transfer rejected: %s (ns %llu, %08x %ux%u -> %08x, flags %08x, refs %zu)", why.c_str(),
                        static_cast<unsigned long long>(transfer.RenderTargetNamespace), transfer.InputPhysicalAddress,
                        transfer.InputWidth, transfer.InputHeight, transfer.OutputPhysicalAddress, transfer.Flags,
                        transfer.InputCopyReferences.size());
        }
        if (error != nullptr) {
            *error = why;
        }
        return false;
    }
    if (targetRebound) {
        mBoundTarget = nullptr;
        mBoundDepth = nullptr;
        mBoundTargetIsMsaa = false;
        mBoundDepthIsMsaa = false;
        mDrawState.MultisampleValid = false;
        mDrawState.ScissorValid = false;
        mDrawState.TexturesValid = false;
    }
    if (transfer.MaterializeGuest && mPhysicalMemoryComplete && !mPhysicalMemoryComplete(transfer.CompletionId)) {
        if (error != nullptr) {
            *error = "copy display transfer completion failed";
        }
        return false;
    }
    ++mCounters.PicaTransfers;
    return true;
}

bool GfxRenderingAPIDeko3d::ReadPicaRawTextureCopyBytes(uint64_t renderTargetNamespace, uint64_t completionId,
                                                        uint64_t afterDrawSubmissionId, uint32_t physicalAddress,
                                                        std::span<uint8_t> bytes, std::string* error) {
    if (!mDeviceReady) {
        if (error != nullptr) {
            *error = "deko3d device not ready for raw copy readback";
        }
        return false;
    }
    EnsureFrame();
    return mTargets.ReadRawCopyBytes(renderTargetNamespace, completionId, afterDrawSubmissionId,
                                     physicalAddress, bytes, error);
}

bool GfxRenderingAPIDeko3d::SubmitPicaDisplayTransfer(const GfxNativePicaDisplayTransferView& transfer,
                                                      std::string* error) {
    if (transfer.TextureCopyBytes != 0U) {
        return SubmitPicaRawTextureCopy(transfer, error);
    }
    if (!transfer.InputCopyReferences.empty()) {
        return SubmitPicaCopyDisplayTransfer(transfer, error);
    }
    const auto reject = [&](const char* why, const PicaColorTargetKey* srcKey = nullptr) {
        if (mCounters.PicaTransfersRejected++ < 10U) {
            Deko3d::Log("transfer rejected: %s (ns %llu, %08x %ux%u+%u -> %08x %ux%u, flags %08x, src %ux%u)", why,
                        static_cast<unsigned long long>(transfer.RenderTargetNamespace), transfer.InputPhysicalAddress,
                        transfer.InputWidth, transfer.InputHeight, transfer.InputLineOffset,
                        transfer.OutputPhysicalAddress, transfer.OutputWidth, transfer.OutputHeight, transfer.Flags,
                        srcKey != nullptr ? srcKey->Width : 0U, srcKey != nullptr ? srcKey->Height : 0U);
        }
        if (error != nullptr) {
            *error = why;
        }
        return false;
    };
    const uint64_t transferCall = mCalls.Transfers++;
    if (transfer.Present) {
        ++mCalls.Presents;
    }
    if (transferCall == 0U || (transfer.Present && mCalls.Presents == 1U)) {
        Deko3d::Log("pica: first %s (ns %llu, %08x %ux%u -> %08x %ux%u, flags %08x, mode %u)",
                    transfer.Present ? "presented transfer" : "transfer",
                    static_cast<unsigned long long>(transfer.RenderTargetNamespace), transfer.InputPhysicalAddress,
                    transfer.InputWidth, transfer.InputHeight, transfer.OutputPhysicalAddress, transfer.OutputWidth,
                    transfer.OutputHeight, transfer.Flags, static_cast<unsigned>(transfer.PresentationMode));
    }
    if (!mDeviceReady) {
        return true;
    }
    EnsureFrame();
    const auto [key, source] =
        mTargets.FindColor(transfer.RenderTargetNamespace, transfer.InputPhysicalAddress, transfer.InputWidth,
                           transfer.InputHeight, transfer.InputLineOffset, transfer.OutputHeight,
                           (transfer.Flags >> 24U) & 3U);
    if (source == nullptr) {
        if (transfer.Present) {
            if (PicaDisplay* preserved = mTargets.FindDisplay(transfer.RenderTargetNamespace,
                                                              transfer.OutputPhysicalAddress);
                preserved != nullptr && preserved->ContentWidth > 0U && preserved->ContentHeight > 0U &&
                preserved->AllocWidth > 0U && preserved->AllocHeight > 0U &&
                preserved->Width > 0U && preserved->Height > 0U) {
                PicaTransferPlan fallbackPlan{};
                fallbackPlan.Valid = true;
                fallbackPlan.OutputWidth = preserved->Width;
                fallbackPlan.OutputHeight = preserved->Height;
                fallbackPlan.AllocWidth = preserved->AllocWidth;
                fallbackPlan.AllocHeight = preserved->AllocHeight;
                fallbackPlan.ContentWidth = preserved->ContentWidth;
                fallbackPlan.ContentHeight = preserved->ContentHeight;
                fallbackPlan.Flip = PicaTransferFlipFromFlags(transfer.Flags);
                const float preservedAllocScale =
                    preserved->Width > 0U
                        ? static_cast<float>(preserved->AllocWidth) / static_cast<float>(preserved->Width)
                        : mTargets.Scale();
                ++mCounters.PicaTransfersRepeated;
                DrawPicaScanout(transfer, *preserved, fallbackPlan, preservedAllocScale);
                mDevice.Checkpoint("scanout.preserved", transfer.OutputPhysicalAddress, 0);
                return true;
            }
            BindWindowTarget(); // the window still shows the clear
        }
        if (mAllowMissingSourceAfterReset) {
            return true;
        }
        return reject("PICA display transfer source is missing");
    }
    const PicaTransferPlan plan = PlanPicaTransfer(transfer, key->Width, key->Height, source->Extent.Scale,
                                                   source->Extent.ScaleY, source->Extent.Width,
                                                   source->Extent.Height, source->Alloc.Scale,
                                                   source->Alloc.ScaleY, source->Extent.SsaaHalfX);
    const float sourceNominalScale = PicaTargetNominalScale(source->Extent);
    const float sourceNominalAllocScale = PicaTargetNominalScale(source->Alloc);
    if (!plan.Valid) {
        if (transfer.Present) {
            BindWindowTarget();
        }
        return reject(plan.Error, key);
    }
    if (!transfer.Present &&
        !IsPresentablePicaLcdDisplayTransfer(transfer.Flags, plan.OutputWidth, plan.OutputHeight)) {
        // Plain (non-raw-copy, non-chained) display transfers only populate
        // scanout-only PicaDisplay images. Non-LCD targets (e.g. 2x2 VRAM
        // downscales such as 256x200 or 32x64, or tiled outputs) are never
        // presented, so skip their offscreen blit and DkBarrier_Full pair.
        return true;
    }
    // A frame without 2D HUD draws (cutscenes, attract demos) never reaches
    // the HUD split that runs the 3D-only remaster pass, and the scanout's
    // would pop in and out as the HUD shows and hides. Run the HUD-split pass
    // here while the scene's depth is still bound (config/post_nohud "0": off).
    // Never run this pass on dedicated secondary lower-screen targets (even on
    // their very first lower-screen transfer before SecondaryLowerScreen latches).
    const bool promotedToPrimaryTop =
        transfer.PresentationMode == GfxNativePicaPresentationMode::Replace && plan.OutputHeight > 320U;
    const bool secondaryLowerNow =
        !promotedToPrimaryTop &&
        (source->SecondaryLowerScreen ||
         (!source->HasPrimaryTopTransfer && plan.OutputHeight <= 320U && key->Height > plan.OutputHeight));
    if (Deko3d::PicaTransferNeedsNoHudPostPass(
            mPostNoHud, secondaryLowerNow, source->Saw3dDrawSinceClear, source->FxaaAppliedSinceClear,
            transfer.PresentationMode == GfxNativePicaPresentationMode::Replace, FramePostPassActive())) {
        if (source->PendingDirectSnapshot.has_value()) [[unlikely]] {
            PreservePicaDirectSnapshot(*source);
        }
        // Resolve scene depth even when an intervening depthless copy-repaint
        // or lower-screen pass unbound the target, so the remaster pass still
        // runs once at internal target resolution instead of falling back to
        // full-window scanout post-processing on every step and repeat frame.
        PicaDepthTarget* sceneDepth =
            (mBoundTarget == source && mBoundDepth != nullptr)
                ? const_cast<PicaDepthTarget*>(static_cast<const PicaDepthTarget*>(mBoundDepth))
                : (source->LastDepthKey.has_value() ? mTargets.FindDepth(*source->LastDepthKey) : nullptr);
        ApplyTargetFxaa(*source, sceneDepth);
        ++mCounters.PicaNoHudPostPasses;
    }
    // Ensure any unresolved hardware MSAA colour writes (e.g. 2D-only frames,
    // HUD-less frames with post_nohud=0, or post-disabled frames) resolve into
    // 1x source->Color before direct scanout or 2D display blit reads it.
    ResolvePicaTargetMsaaIfDirty(*source, false);
    if (ShouldLatchSharedOutputTarget(transfer.PresentationMode, transfer.InputLineOffset)) {
        source->SharedOutput = true;
        source->SharedOutputLastFrame = mDevice.Frame();
    }
    const bool sharedOutputRecent =
        IsSharedOutputTargetActive(source->SharedOutput, mDevice.Frame(), source->SharedOutputLastFrame);
    const bool sharedColorTarget =
        transfer.SharedColorTarget || sharedOutputRecent ||
        mTargets.ColorAddressShared(key->Namespace, key->ColorAddress);
    // Direct scanout samples the target itself without copying into a
    // PicaDisplay image, arming a copy-on-write guard so any later fill/clear
    // or draw (e.g. a shared colour VRAM clear) snapshots the target first.
    // When that snapshot already captured this exact CompletionId, reuse it.
    // config/deko3d_direct_scanout "0" forces copies on every transfer.
    if (transfer.PresentationMode == GfxNativePicaPresentationMode::Replace && plan.OutputHeight > 320U) {
        source->HasPrimaryTopTransfer = true;
        if (source->SecondaryLowerScreen) {
            source->SecondaryLowerScreen = false;
            source->SecondaryDesiredScale = 0.0F;
            source->DynamicEligible = ResolvePicaTargetDynamicEligibleAfterPrimary(
                key->Width, key->Height, Sm3dl::NativeTopScreenTargetWidth(), kTopScreenPhysicalHeight);
            if (std::abs(source->Extent.Scale - source->Alloc.Scale) > 0.01F) {
                source->Extent = source->Alloc;
            }
        }
    } else if (!source->HasPrimaryTopTransfer &&
               plan.OutputHeight <= 320U && key->Height > plan.OutputHeight) {
        source->SecondaryLowerScreen = true;
        source->DynamicEligible = false;
        mTargets.ReleaseTargetMsaa(*source);
    }
    if (source->SecondaryLowerScreen) {
        source->SecondaryDesiredScale = Deko3d::ResolvePicaSecondaryLowerScale(
            source->Alloc.Scale, transfer.Present,
            transfer.PresentationMode == GfxNativePicaPresentationMode::CenteredOverlay,
            transfer.PresentRectHeight);
    }
    const bool allowSubRectDirect =
        source->SecondaryLowerScreen && !source->HasPrimaryTopTransfer;
    // 512x400 half-X SSAA targets carry 32 native pixels of PoT X stride
    // padding (e.g. 1152x1920 vs 1080x1920 output); PlanPicaScanoutUv already
    // clamps U to [0.5/allocW, (contentW - 0.5)/allocW], so full-height primary
    // scanouts can read target.Color directly without a 1080p blit copy.
    const bool allowPaddedPrimaryDirect =
        source->Alloc.SsaaHalfX &&
        transfer.PresentationMode == GfxNativePicaPresentationMode::Replace &&
        plan.AllocWidth <= source->Alloc.Width &&
        plan.AllocHeight == source->Alloc.Height;
    PicaDisplay* capturedDisplay = mTargets.FindDisplay(transfer.RenderTargetNamespace, transfer.OutputPhysicalAddress);
    // A target that recently fed a second (lower/overlay) output shares its
    // VRAM colour buffer between screens: the other screen's pass can land in
    // it at any later point (often in another sample, after the 2-frame
    // SharedOutput recency window lapsed on sub-60 Hz scenes such as NSMB2's
    // 20 Hz World Map), so never scan its live target out for an unpresented
    // transfer whose display snapshot was invalidated.
    const bool multiScreenTarget =
        IsMultiScreenOutputTarget(source->SharedOutput, mDevice.Frame(), source->SharedOutputLastFrame);
    const bool displayInvalidated =
        capturedDisplay != nullptr && capturedDisplay->LastCompletionId == 0U &&
        (sharedColorTarget || multiScreenTarget ||
         transfer.PresentationMode != GfxNativePicaPresentationMode::Replace ||
         plan.OutputHeight <= 320U);
    const bool canDirect =
        !(!transfer.Present && displayInvalidated) &&
        CanDirectScanoutPicaTransfer(mDirectScanout, source->ColorSlot < PicaResources::kMaxImages, plan,
                                     source->Alloc.Width, source->Alloc.Height) &&
        (allowSubRectDirect || allowPaddedPrimaryDirect ||
         (plan.AllocWidth == source->Alloc.Width && plan.AllocHeight == source->Alloc.Height));
    const PicaDirectSnapshotAction action = PlanPicaDirectSnapshot(
        canDirect, transfer.Present, transfer.CompletionId,
        capturedDisplay != nullptr, capturedDisplay != nullptr ? capturedDisplay->LastCompletionId : 0U);
    if (action == PicaDirectSnapshotAction::ReuseCapturedDisplay) {
        ++mCounters.PicaTransfersRepeated;
        if (source->DynamicEligible) {
            auto& dynamic = PicaGlDynamicScale::gState;
            dynamic.PresentedFrames.fetch_add(1U, std::memory_order_relaxed);
            dynamic.PresentedScaleMilli.fetch_add(
                static_cast<uint64_t>(std::lround(sourceNominalScale * 1000.0F)), std::memory_order_relaxed);
        }
        DrawPicaScanout(transfer, *capturedDisplay, plan, sourceNominalAllocScale);
        if (transfer.PresentationMode == GfxNativePicaPresentationMode::Replace) {
            mLastDirectPrimaryScanout = {};
            mPreservedTopScanout = {
                true,
                transfer.RenderTargetNamespace,
                transfer.OutputPhysicalAddress,
                transfer.Flags,
                sourceNominalAllocScale,
            };
        }
        mDevice.Checkpoint("scanout", transfer.OutputPhysicalAddress, 0);
        return true;
    }
    if (action == PicaDirectSnapshotAction::ScanoutLiveTarget) {
        if (!transfer.Present) {
            const bool capturedCopyMatchesLive =
                capturedDisplay != nullptr && capturedDisplay->LastCopy.Valid() &&
                capturedDisplay->LastCopy.Target == source->Id &&
                capturedDisplay->LastCopy.Version == source->Version;
            if (ShouldDiscardStaleDirectSnapshot(
                    transfer.CompletionId, capturedDisplay != nullptr,
                    capturedDisplay != nullptr ? capturedDisplay->LastCompletionId : 0U,
                    capturedCopyMatchesLive, multiScreenTarget,
                    transfer.SharedColorTarget)) {
                // A replayed/interpolated 60 FPS pass rendered a newer source
                // version of an exclusive upper target for the same guest
                // CompletionId; clear the older step snapshot so Present scans
                // out the fresh interpolated frame. Shared multi-screen targets
                // keep their snapshot (the newer version is the other screen).
                capturedDisplay->LastCompletionId = 0U;
                capturedDisplay->LastCopy = {};
            }
            if (transfer.CompletionId != 0U &&
                ShouldArmDirectSnapshot(sharedColorTarget, transfer.PresentationMode)) {
                if (source->PendingDirectSnapshot.has_value() &&
                    source->PendingDirectSnapshot->OutputAddress != transfer.OutputPhysicalAddress) {
                    PreservePicaDirectSnapshot(*source);
                }
                source->PendingDirectSnapshot = PicaPendingDirectSnapshot{
                    transfer.RenderTargetNamespace,
                    transfer.OutputPhysicalAddress,
                    transfer.CompletionId,
                    source->Version,
                    plan,
                    false,
                };
            }
            return true;
        }
        if (source->SampledVersion != source->Version) {
            ++mCounters.PicaTransfersDirect;
        } else {
            ++mCounters.PicaTransfersRepeated;
        }
        if (source->DynamicEligible) {
            auto& dynamic = PicaGlDynamicScale::gState;
            dynamic.PresentedFrames.fetch_add(1U, std::memory_order_relaxed);
            dynamic.PresentedScaleMilli.fetch_add(
                static_cast<uint64_t>(std::lround(sourceNominalScale * 1000.0F)), std::memory_order_relaxed);
        }
        if (source->SampledVersion != source->Version) {
            // Rendering into the image ends before it is sampled (the
            // barrier the copy path issues after its blit).
            MarkDrawRun();
            // The comparison cycle turns full <-> fragments; when HwCompression
            // is active on the target, always upgrade to DkBarrier_Full so
            // Subch-6 MemOpB never races in-flight C32_2CRA ROP writes.
            const DkBarrier configuredBarrier =
                !PicaAbCycle::Toggled(PicaAbCycle::kBarrier)
                    ? mScanoutBarrier
                    : (mScanoutBarrier == DkBarrier_Full ? DkBarrier_Fragments : DkBarrier_Full);
            const DkBarrier scanoutBarrier =
                Deko3d::ShouldUseFullRopToTexBarrier(source->HwCompressed, configuredBarrier == DkBarrier_Full)
                    ? DkBarrier_Full
                    : DkBarrier_Fragments;
            dkCmdBufBarrier(mDevice.Cmd(), scanoutBarrier, DkInvalidateFlags_Image);
            if (scanoutBarrier == DkBarrier_Full) {
                mDevice.ClearRenderTargetDirty();
                mDevice.ClearCompressedTargetDirty();
            }
            mDevice.Mark(Deko3d::Device::GpuMark::Barrier);
            source->SampledVersion = source->Version;
        }
        PicaDisplay view;
        view.ImageSlot = source->ColorSlot;
        view.Width = plan.OutputWidth;
        view.Height = plan.OutputHeight;
        view.AllocWidth = source->Alloc.Width;
        view.AllocHeight = source->Alloc.Height;
        view.ContentWidth = plan.ContentWidth;
        view.ContentHeight = plan.ContentHeight;
        view.Saw3dDraws = source->Saw3dDrawSinceClear;
        view.FxaaApplied = source->FxaaAppliedSinceClear;
        view.MsaaResolved = source->MsaaSamples > 1U;
        view.HwCompressed = source->HwCompressed;
        DrawPicaScanout(transfer, view, plan, sourceNominalAllocScale);
        if (transfer.PresentationMode == GfxNativePicaPresentationMode::Replace) {
            mLastDirectPrimaryScanout = {
                true,
                transfer.RenderTargetNamespace,
                transfer.InputPhysicalAddress,
                transfer.InputWidth,
                transfer.InputHeight,
                transfer.InputLineOffset,
                transfer.OutputPhysicalAddress,
                transfer.OutputHeight,
                transfer.CompletionId,
                plan,
            };
            mPreservedTopScanout = {
                true,
                transfer.RenderTargetNamespace,
                transfer.OutputPhysicalAddress,
                transfer.Flags,
                sourceNominalAllocScale,
            };
        } else {
            mLastDirectOverlayScanout = {
                true,
                transfer.RenderTargetNamespace,
                transfer.InputPhysicalAddress,
                transfer.InputWidth,
                transfer.InputHeight,
                transfer.InputLineOffset,
                transfer.OutputPhysicalAddress,
                transfer.OutputHeight,
                transfer.CompletionId,
                plan,
            };
        }
        if (ShouldKeepDirectSnapshotAfterPresent(sharedColorTarget, transfer.PresentationMode) &&
            transfer.CompletionId != 0U) {
            source->PendingDirectSnapshot = PicaPendingDirectSnapshot{
                transfer.RenderTargetNamespace,
                transfer.OutputPhysicalAddress,
                transfer.CompletionId,
                source->Version,
                plan,
                transfer.PresentationMode == Renderer3ds::PicaPresentationMode::Replace,
            };
        } else if (source->PendingDirectSnapshot.has_value() &&
                   source->PendingDirectSnapshot->OutputAddress == transfer.OutputPhysicalAddress &&
                   source->PendingDirectSnapshot->CompletionId == transfer.CompletionId) {
            source->PendingDirectSnapshot.reset();
        }
        mDevice.Checkpoint("scanout", transfer.OutputPhysicalAddress, 1);
        return true;
    }
    PicaDisplay* display = mTargets.GetDisplay(transfer.RenderTargetNamespace, transfer.OutputPhysicalAddress,
                                               plan.OutputWidth, plan.OutputHeight, plan.AllocWidth,
                                               plan.AllocHeight);
    if (display == nullptr) {
        if (transfer.Present) {
            BindWindowTarget();
        }
        return reject("deko3d display image memory");
    }
    const PicaDisplayCopy copy{source->Id, source->Version, plan.SourceY, plan.SourceWidth, plan.SourceHeight, plan.Linear};
    DkCmdBuf cmd = mDevice.Cmd();
    const bool reuseCapturedCompletion =
        transfer.Present && transfer.CompletionId != 0U && display->LastCompletionId == transfer.CompletionId;
    if (transfer.Present && transfer.PresentationMode != GfxNativePicaPresentationMode::Replace &&
        source->HasPrimaryTopTransfer && display->LastCompletionId == 0U) {
        // An invalidated non-primary display must wait for a fresh off-screen
        // snapshot blit rather than presenting stale pixels or blitting the
        // live top-screen primary target into the overlay box.
        static uint32_t invalidatedOverlaySkipLogs = 0U;
        if (invalidatedOverlaySkipLogs++ < 4U) {
            Deko3d::Log("pica: skipped invalidated overlay present (ns %llu, src %08x -> out %08x, cid %llu)",
                        static_cast<unsigned long long>(transfer.RenderTargetNamespace),
                        transfer.InputPhysicalAddress, transfer.OutputPhysicalAddress,
                        static_cast<unsigned long long>(transfer.CompletionId));
        }
        return true;
    }
    const bool preserveCapturedOverlayOnSharedPrimary =
        transfer.Present && transfer.PresentationMode != GfxNativePicaPresentationMode::Replace &&
        display->LastCompletionId != 0U && source->HasPrimaryTopTransfer;
    if (reuseCapturedCompletion || preserveCapturedOverlayOnSharedPrimary ||
        (mPicaLean && display->LastCopy.Valid() && display->LastCopy == copy)) {
        // PresentExisting re-presents the exact snapshot captured when this
        // transfer originally ran (before later draws overwrote the shared
        // VRAM source target), or a repeated identical transfer.
        if (!transfer.Present && transfer.CompletionId != 0U) {
            display->LastCompletionId = transfer.CompletionId;
        }
        ++mCounters.PicaTransfersRepeated;
    } else {
        if (Deko3d::ShouldEmit2dBlitPreBarrier(source->HwCompressed, mBlitBarrier)) {
            dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_Image);
            mDevice.ClearRenderTargetDirty();
            mDevice.ClearCompressedTargetDirty();
        }
        const DkImageRect sourceRect = {0, plan.SourceY, 0, plan.SourceWidth, plan.SourceHeight, 1};
        const DkImageRect destRect = {0, 0, 0, plan.ContentWidth, plan.ContentHeight, 1};
        dkCmdBufBlitImage(cmd, &source->ColorView, &sourceRect, &display->View, &destRect,
                          plan.Linear ? DkBlitFlag_FilterLinear : DkBlitFlag_FilterNearest, 0);
        if (plan.ContentWidth < plan.AllocWidth || plan.ContentHeight < plan.AllocHeight) {
            // Dynamic resolution: the bilinear scanout reads up to two texels
            // past the content, where an older, larger copy may still lie:
            // replicate the source target's edge column, row, and corner
            // directly into the two-texel guard band (no intermediate barriers).
            const uint32_t cw = plan.ContentWidth;
            const uint32_t ch = plan.ContentHeight;
            const uint32_t bandX = std::min<uint32_t>(2U, plan.AllocWidth - cw);
            const uint32_t bandY = std::min<uint32_t>(2U, plan.AllocHeight - ch);
            const uint32_t srcLastX = plan.SourceWidth - 1U;
            const uint32_t srcLastY = plan.SourceY + plan.SourceHeight - 1U;
            if (bandX > 0U) {
                const DkImageRect from = {srcLastX, plan.SourceY, 0, 1, plan.SourceHeight, 1};
                const DkImageRect to = {cw, 0, 0, bandX, ch, 1};
                dkCmdBufBlitImage(cmd, &source->ColorView, &from, &display->View, &to, DkBlitFlag_FilterNearest, 0);
            }
            if (bandY > 0U) {
                const DkImageRect from = {0, srcLastY, 0, plan.SourceWidth, 1, 1};
                const DkImageRect to = {0, ch, 0, cw, bandY, 1};
                dkCmdBufBlitImage(cmd, &source->ColorView, &from, &display->View, &to, DkBlitFlag_FilterNearest, 0);
            }
            if (bandX > 0U && bandY > 0U) {
                const DkImageRect from = {srcLastX, srcLastY, 0, 1, 1, 1};
                const DkImageRect to = {cw, ch, 0, bandX, bandY, 1};
                dkCmdBufBlitImage(cmd, &source->ColorView, &from, &display->View, &to, DkBlitFlag_FilterNearest, 0);
            }
        }
        const Deko3d::PicaPostFxBarrierPlan postTransferBlit =
            Deko3d::PlanPicaPostFxBarrier(mResources.TakeDescriptorWritten(), false);
        if (postTransferBlit.EmitPreWfi) {
            dkCmdBufBarrier(cmd, DkBarrier_Full, 0U);
        }
        dkCmdBufBarrier(cmd, static_cast<DkBarrier>(postTransferBlit.Mode), postTransferBlit.Flags);
        mDevice.ClearRenderTargetDirty();
        mDevice.ClearCompressedTargetDirty();
        display->LastCopy = copy;
        display->LastCompletionId = transfer.CompletionId;
        display->ContentWidth = plan.ContentWidth;
        display->ContentHeight = plan.ContentHeight;
        display->Saw3dDraws = source->Saw3dDrawSinceClear;
        display->FxaaApplied = source->FxaaAppliedSinceClear;
        display->MsaaResolved = source->MsaaSamples > 1U;
        mDevice.Checkpoint("transfer", plan.SourceWidth, plan.SourceHeight);
        ++mCounters.PicaTransfers;
    }
    if (transfer.Present && source->DynamicEligible) {
        auto& dynamic = PicaGlDynamicScale::gState;
        dynamic.PresentedFrames.fetch_add(1U, std::memory_order_relaxed);
        dynamic.PresentedScaleMilli.fetch_add(static_cast<uint64_t>(std::lround(sourceNominalScale * 1000.0F)),
                                              std::memory_order_relaxed);
    }
    if (transfer.Present) {
        DrawPicaScanout(transfer, *display, plan, sourceNominalAllocScale);
        if (transfer.PresentationMode == GfxNativePicaPresentationMode::Replace) {
            mLastDirectPrimaryScanout = {};
            mPreservedTopScanout = {
                true,
                transfer.RenderTargetNamespace,
                transfer.OutputPhysicalAddress,
                transfer.Flags,
                sourceNominalAllocScale,
            };
        }
        mDevice.Checkpoint("scanout", transfer.OutputPhysicalAddress, 0);
    }
    return true;
}

bool GfxRenderingAPIDeko3d::RenderPicaBloom(uint32_t sourceSlot, const PicaScanoutUvParams& sourceUv,
                                            PicaBloomPlan* planOut, bool sourceHwCompressed) {
    if (mScanoutVertex == nullptr || mScanoutBloomDownFragment == nullptr || mScanoutBloomBlurFragment == nullptr ||
        sourceSlot >= PicaResources::kMaxImages || sourceUv.RcpTexU <= 0.0F || sourceUv.RcpTexV <= 0.0F) {
        return false;
    }
    const auto allocW = static_cast<uint32_t>(std::max(1.0F, std::round(1.0F / sourceUv.RcpTexU)));
    const auto allocH = static_cast<uint32_t>(std::max(1.0F, std::round(1.0F / sourceUv.RcpTexV)));
    const auto contentW = static_cast<uint32_t>(std::max(1.0F, std::round(sourceUv.ScaleU / sourceUv.RcpTexU)));
    const auto contentH = static_cast<uint32_t>(std::max(1.0F, std::round(sourceUv.ScaleV / sourceUv.RcpTexV)));
    // Size the bloom images from target.Alloc so dynamic-resolution steps reuse
    // the same GPU blocks and render into the active [0, Width) x [0, Height)
    // sub-rect instead of destroying and recreating two memory blocks per step.
    PicaBloomPlan plan = PlanPicaBloom(contentW, contentH, allocW, allocH);
    ApplyPicaBloomTuning(plan, mPostTuning);
    if (plan.Width == 0U || plan.AllocWidth == 0U || !mTargets.EnsureBloom(plan.AllocWidth, plan.AllocHeight)) {
        return false;
    }
    if (planOut != nullptr) {
        *planOut = plan;
    }
    const bool wantWide = mPostTuning.BloomWide > 0.001F && plan.WideWidth > 0U && plan.WideHeight > 0U;
    const bool wideReady = wantWide && mTargets.EnsureBloomWide(plan.WideAllocWidth, plan.WideAllocHeight);
    const uint32_t passCount = wideReady ? 6U : 3U;
    const StreamSpan params = mDevice.Stream(passCount * DK_UNIFORM_BUF_ALIGNMENT, DK_UNIFORM_BUF_ALIGNMENT);
    if (params.Cpu == nullptr) {
        return false;
    }
    PicaBloomImages& images = mTargets.Bloom();
    const bool flip = Deko3d::ClipYSwizzleNegates(mFlipY);
    for (int pass = 0; pass < static_cast<int>(passCount); ++pass) {
        const PicaBloomPassParams pp = BuildPicaBloomPassParams(sourceUv, flip, plan, pass, mPostTuning);
        std::memcpy(static_cast<uint8_t*>(params.Cpu) + static_cast<size_t>(pass) * DK_UNIFORM_BUF_ALIGNMENT, &pp,
                    sizeof(pp));
    }
    DkCmdBuf cmd = mDevice.Cmd();
    BindMultisampleMode(1U);
    const bool descriptorWritten = mResources.TakeDescriptorWritten();
    const bool codeWritten = mShaders.TakeCodeWritten();
    const Deko3d::PicaPostFxBarrierPlan preBloom =
        Deko3d::PlanPicaPostFxBarrier(descriptorWritten, codeWritten);
    if (preBloom.EmitPreWfi) {
        dkCmdBufBarrier(cmd, DkBarrier_Full, 0U);
    }
    dkCmdBufBarrier(cmd, static_cast<DkBarrier>(preBloom.Mode), preBloom.Flags);
    mDevice.ClearRenderTargetDirty();
    mDevice.ClearCompressedTargetDirty();
    (void)sourceHwCompressed;

    DkRasterizerState rasterizer;
    dkRasterizerStateDefaults(&rasterizer);
    rasterizer.cullMode = DkFace_None;
    dkCmdBufBindRasterizerState(cmd, &rasterizer);
    DkDepthStencilState depthStencil;
    dkDepthStencilStateDefaults(&depthStencil);
    depthStencil.depthTestEnable = 0;
    depthStencil.depthWriteEnable = 0;
    depthStencil.stencilTestEnable = 0;
    dkCmdBufBindDepthStencilState(cmd, &depthStencil);
    DkColorState colorState;
    dkColorStateDefaults(&colorState);
    dkCmdBufBindColorState(cmd, &colorState);
    DkColorWriteState writeState;
    dkColorWriteStateDefaults(&writeState);
    dkCmdBufBindColorWriteState(cmd, &writeState);
    dkCmdBufBindVtxAttribState(cmd, nullptr, 0);
    dkCmdBufBindVtxBufferState(cmd, nullptr, 0);
    const DkScissor whole = {0, 0, plan.Width, plan.Height};
    dkCmdBufSetScissors(cmd, 0, &whole, 1);
    ApplyDkViewport(cmd, 0.0F, 0.0F, static_cast<float>(plan.Width), static_cast<float>(plan.Height));
    // Non-aliasing 3-image bloom pipeline per in-flight slot:
    // down: source -> [0]; blur U: [0] -> [1]; blur V: [1] -> [2].
    const auto& outputs = Deko3d::kPicaBloomPassOutputIndices;
    const uint32_t inputs[3] = {sourceSlot, images.Slot[0], images.Slot[1]};
    const Deko3d::PicaPostFxBarrierPlan betweenPasses = Deko3d::PlanPicaPostFxBarrier(false, false);
    for (int pass = 0; pass < 3; ++pass) {
        if (pass > 0) {
            dkCmdBufBarrier(cmd, static_cast<DkBarrier>(betweenPasses.Mode), betweenPasses.Flags);
            mDevice.ClearRenderTargetDirty();
        }
        const DkImageView* colors[] = {&images.View[outputs[pass]]};
        dkCmdBufBindRenderTargets(cmd, colors, 1, nullptr);
        const DkShader* shaders[] = {mScanoutVertex,
                                     pass == 0 ? mScanoutBloomDownFragment : mScanoutBloomBlurFragment};
        dkCmdBufBindShaders(cmd, DkStageFlag_Vertex | DkStageFlag_Fragment, shaders, 2);
        dkCmdBufBindUniformBuffer(cmd, DkStage_Fragment, 0,
                                  params.Gpu + static_cast<DkGpuAddr>(pass) * DK_UNIFORM_BUF_ALIGNMENT,
                                  DK_UNIFORM_BUF_ALIGNMENT);
        dkCmdBufBindTexture(cmd, DkStage_Fragment, 0, dkMakeTextureHandle(inputs[pass], mLinearClampSampler));
        dkCmdBufDraw(cmd, DkPrimitive_Triangles, 3, 1, 0, 0);
        mDevice.NoteRenderTargetWrite();
    }
    if (wideReady) {
        // Optional 1/16 wide atmospheric halo passes (bloomwide > 0):
        // Pass 3: [2] -> Wide[0] (wide H-blur + 2x downsample)
        // Pass 4: Wide[0] -> Wide[1] (wide V-blur)
        // Pass 5: Wide[1] -> [2] (ConstAlpha RGB composite preserving [2].a local luma)
        // All GPU-only ROP->TEX barriers use PlanPicaPostFxBarrier(false, false)
        // = DkBarrier_Full + DkInvalidateFlags_Image (never L2Cache).
        const DkShader* blurShaders[] = {mScanoutVertex, mScanoutBloomBlurFragment};
        const DkScissor wideScissor = {0, 0, plan.WideWidth, plan.WideHeight};
        dkCmdBufSetScissors(cmd, 0, &wideScissor, 1);
        ApplyDkViewport(cmd, 0.0F, 0.0F, static_cast<float>(plan.WideWidth), static_cast<float>(plan.WideHeight));
        const uint32_t wideInputs[2] = {images.Slot[2], images.WideSlot[0]};
        for (int wp = 0; wp < 2; ++wp) {
            const int pass = 3 + wp;
            dkCmdBufBarrier(cmd, static_cast<DkBarrier>(betweenPasses.Mode), betweenPasses.Flags);
            mDevice.ClearRenderTargetDirty();
            const DkImageView* wideColors[] = {&images.WideView[wp]};
            dkCmdBufBindRenderTargets(cmd, wideColors, 1, nullptr);
            dkCmdBufBindShaders(cmd, DkStageFlag_Vertex | DkStageFlag_Fragment, blurShaders, 2);
            dkCmdBufBindUniformBuffer(cmd, DkStage_Fragment, 0,
                                      params.Gpu + static_cast<DkGpuAddr>(pass) * DK_UNIFORM_BUF_ALIGNMENT,
                                      DK_UNIFORM_BUF_ALIGNMENT);
            dkCmdBufBindTexture(cmd, DkStage_Fragment, 0,
                                dkMakeTextureHandle(wideInputs[wp], mLinearClampSampler));
            dkCmdBufDraw(cmd, DkPrimitive_Triangles, 3, 1, 0, 0);
            mDevice.NoteRenderTargetWrite();
        }
        // Pass 5: hardware ROP blend Wide[1].rgb into Bloom[2].rgb by ConstAlpha = bloomWide.
        dkCmdBufBarrier(cmd, static_cast<DkBarrier>(betweenPasses.Mode), betweenPasses.Flags);
        mDevice.ClearRenderTargetDirty();
        dkCmdBufSetScissors(cmd, 0, &whole, 1);
        ApplyDkViewport(cmd, 0.0F, 0.0F, static_cast<float>(plan.Width), static_cast<float>(plan.Height));
        DkColorState wideColorState;
        dkColorStateDefaults(&wideColorState);
        dkColorStateSetBlendEnable(&wideColorState, 0, true);
        DkBlendState wideBlend;
        dkBlendStateDefaults(&wideBlend);
        dkBlendStateSetOps(&wideBlend, DkBlendOp_Add, DkBlendOp_Add);
        dkBlendStateSetFactors(&wideBlend, DkBlendFactor_ConstAlpha, DkBlendFactor_InvConstAlpha,
                               DkBlendFactor_Zero, DkBlendFactor_One);
        dkCmdBufBindBlendState(cmd, 0, &wideBlend);
        dkCmdBufBindColorState(cmd, &wideColorState);
        dkCmdBufSetBlendConst(cmd, 0.0F, 0.0F, 0.0F, std::clamp(mPostTuning.BloomWide, 0.0F, 1.0F));
        DkColorWriteState wideWrite;
        dkColorWriteStateDefaults(&wideWrite);
        dkColorWriteStateSetMask(&wideWrite, 0, DkColorMask_RGB);
        dkCmdBufBindColorWriteState(cmd, &wideWrite);
        const DkImageView* dstColors[] = {&images.View[2]};
        dkCmdBufBindRenderTargets(cmd, dstColors, 1, nullptr);
        dkCmdBufBindShaders(cmd, DkStageFlag_Vertex | DkStageFlag_Fragment, blurShaders, 2);
        dkCmdBufBindUniformBuffer(cmd, DkStage_Fragment, 0,
                                  params.Gpu + static_cast<DkGpuAddr>(5U) * DK_UNIFORM_BUF_ALIGNMENT,
                                  DK_UNIFORM_BUF_ALIGNMENT);
        dkCmdBufBindTexture(cmd, DkStage_Fragment, 0,
                            dkMakeTextureHandle(images.WideSlot[1], mLinearClampSampler));
        dkCmdBufDraw(cmd, DkPrimitive_Triangles, 3, 1, 0, 0);
        mDevice.NoteRenderTargetWrite();
    }
    ++mCounters.PicaBloomPasses;
    const bool swizzleSet = mDrawState.ViewportSwizzleSet;
    mBoundTarget = nullptr;
    mBoundDepth = nullptr;
    mBoundTargetIsMsaa = false;
    mBoundDepthIsMsaa = false;
    mDrawState.Reset();
    mDrawState.ViewportSwizzleSet = swizzleSet;
    return true;
}

bool GfxRenderingAPIDeko3d::RenderPicaHalfResAo(uint32_t depthSlot, const PicaTargetExtent& extent,
                                                const PicaTargetExtent& alloc, PicaAoPlan* planOut) {
    if (mScanoutVertex == nullptr || mScanoutAoFragment == nullptr || depthSlot >= PicaResources::kMaxImages ||
        alloc.Width == 0U || alloc.Height == 0U) {
        return false;
    }
    const uint32_t contentW = PicaPostPassContentWidth(extent);
    const uint32_t contentH = extent.Height;
    const PicaAoPlan plan = PlanPicaHalfResAo(contentW, contentH, alloc.Width, alloc.Height);
    if (plan.Width == 0U || plan.Height == 0U || !mTargets.EnsureAo(plan.AllocWidth, plan.AllocHeight)) {
        return false;
    }
    if (planOut != nullptr) {
        *planOut = plan;
    }
    const StreamSpan params = mDevice.Stream(DK_UNIFORM_BUF_ALIGNMENT, DK_UNIFORM_BUF_ALIGNMENT);
    if (params.Cpu == nullptr) {
        return false;
    }
    const float rcpW = 1.0F / static_cast<float>(alloc.Width);
    const float rcpH = 1.0F / static_cast<float>(alloc.Height);
    const float stepU = mPostTuning.AoRadius * PicaTargetNominalScale(extent) * rcpW;
    const float stepV = mPostTuning.AoRadius * extent.ScaleY * rcpH;
    const bool flip = Deko3d::ClipYSwizzleNegates(mFlipY);
    const PicaAoPassParams aoParams =
        BuildPicaAoPassParams(flip, plan, alloc.Width, alloc.Height, mPostTuning, stepU, stepV);
    std::memcpy(params.Cpu, &aoParams, sizeof(aoParams));

    DkCmdBuf cmd = mDevice.Cmd();
    BindMultisampleMode(1U);
    const bool descriptorWritten = mResources.TakeDescriptorWritten();
    const bool codeWritten = mShaders.TakeCodeWritten();
    const Deko3d::PicaPostFxBarrierPlan preAo =
        Deko3d::PlanPicaPostFxBarrier(descriptorWritten, codeWritten);
    if (preAo.EmitPreWfi) {
        dkCmdBufBarrier(cmd, DkBarrier_Full, 0U);
    }
    dkCmdBufBarrier(cmd, static_cast<DkBarrier>(preAo.Mode), preAo.Flags);
    mDevice.ClearRenderTargetDirty();
    mDevice.ClearCompressedTargetDirty();

    const DkImageView* colors[] = {&mTargets.Ao().View};
    dkCmdBufBindRenderTargets(cmd, colors, 1, nullptr);
    const DkScissor whole = {0, 0, plan.Width, plan.Height};
    dkCmdBufSetScissors(cmd, 0, &whole, 1);

    DkRasterizerState rasterizer;
    dkRasterizerStateDefaults(&rasterizer);
    rasterizer.cullMode = DkFace_None;
    dkCmdBufBindRasterizerState(cmd, &rasterizer);
    DkDepthStencilState depthStencil;
    dkDepthStencilStateDefaults(&depthStencil);
    depthStencil.depthTestEnable = 0;
    depthStencil.depthWriteEnable = 0;
    depthStencil.stencilTestEnable = 0;
    dkCmdBufBindDepthStencilState(cmd, &depthStencil);
    DkColorState colorState;
    dkColorStateDefaults(&colorState);
    dkCmdBufBindColorState(cmd, &colorState);
    DkColorWriteState writeState;
    dkColorWriteStateDefaults(&writeState);
    dkCmdBufBindColorWriteState(cmd, &writeState);
    dkCmdBufBindVtxAttribState(cmd, nullptr, 0);
    dkCmdBufBindVtxBufferState(cmd, nullptr, 0);
    ApplyDkViewport(cmd, 0.0F, 0.0F, static_cast<float>(plan.Width), static_cast<float>(plan.Height));

    const DkShader* shaders[] = {mScanoutVertex, mScanoutAoFragment};
    dkCmdBufBindShaders(cmd, DkStageFlag_Vertex | DkStageFlag_Fragment, shaders, 2);
    dkCmdBufBindUniformBuffer(cmd, DkStage_Fragment, 0, params.Gpu, DK_UNIFORM_BUF_ALIGNMENT);
    dkCmdBufBindTexture(cmd, DkStage_Fragment, 0, dkMakeTextureHandle(depthSlot, mNearestClampSampler));
    dkCmdBufDraw(cmd, DkPrimitive_Triangles, 3, 1, 0, 0);
    mDevice.NoteRenderTargetWrite();

    const bool swizzleSet = mDrawState.ViewportSwizzleSet;
    mBoundTarget = nullptr;
    mBoundDepth = nullptr;
    mBoundTargetIsMsaa = false;
    mBoundDepthIsMsaa = false;
    mDrawState.Reset();
    mDrawState.ViewportSwizzleSet = swizzleSet;
    return true;
}

void GfxRenderingAPIDeko3d::ExecutePendingScaleForcePasses() {
    const auto jobs = mResources.PendingScaleForceJobs();
    if (jobs.empty()) {
        return;
    }
    if (mScanoutVertex == nullptr || mScanoutXbrzFreescaleFragment == nullptr) {
        mResources.DiscardPendingScaleForceJobs();
        return;
    }
    // Close any open stencil draw run before xBRZ passes so upscaling is
    // never misattributed to stencil GPU time.
    if (mDrawRunStencil) {
        MarkDrawRun();
    }
    DkCmdBuf cmd = mDevice.Cmd();
    BindMultisampleMode(1U);
    // Drain prior 3D ROP/TEX/copy-engine work and invalidate image, L2,
    // descriptor, and shader caches before sampling freshly uploaded source
    // textures (or sub-uploaded dirty atlas tiles / sub-tile HD pack images)
    // and rendering into reusable xBRZ targets.
    (void)mResources.TakeBeginFrameInvalidate();
    (void)mResources.TakeImageUploaded();
    (void)mResources.TakeDescriptorWritten();
    const bool codeWritten = mShaders.TakeCodeWritten();
    const uint32_t preFlags =
        DkInvalidateFlags_Image | DkInvalidateFlags_L2Cache | DkInvalidateFlags_Descriptors |
        (codeWritten ? static_cast<uint32_t>(DkInvalidateFlags_Shader) : 0U);
    if (Deko3d::ShouldEmitPreL2InvalidateWfi(preFlags, mDevice.RenderTargetDirty() || mDevice.CompressedTargetDirty())) {
        dkCmdBufBarrier(cmd, DkBarrier_Full, 0U);
    }
    dkCmdBufBarrier(cmd, DkBarrier_Full, preFlags);
    mDevice.ClearRenderTargetDirty();
    mDevice.ClearCompressedTargetDirty();

    const uint32_t jobCount = static_cast<uint32_t>(jobs.size());
    const StreamSpan params = mDevice.Stream(jobCount * DK_UNIFORM_BUF_ALIGNMENT, DK_UNIFORM_BUF_ALIGNMENT);
    if (params.Cpu == nullptr) {
        mResources.DiscardPendingScaleForceJobs();
        return;
    }

    DkRasterizerState rasterizer;
    dkRasterizerStateDefaults(&rasterizer);
    rasterizer.cullMode = DkFace_None;
    dkCmdBufBindRasterizerState(cmd, &rasterizer);
    DkDepthStencilState depthStencil;
    dkDepthStencilStateDefaults(&depthStencil);
    depthStencil.depthTestEnable = 0;
    depthStencil.depthWriteEnable = 0;
    depthStencil.stencilTestEnable = 0;
    dkCmdBufBindDepthStencilState(cmd, &depthStencil);
    DkColorState colorState;
    dkColorStateDefaults(&colorState);
    dkCmdBufBindColorState(cmd, &colorState);
    DkColorWriteState writeState;
    dkColorWriteStateDefaults(&writeState);
    dkCmdBufBindColorWriteState(cmd, &writeState);
    dkCmdBufBindVtxAttribState(cmd, nullptr, 0);
    dkCmdBufBindVtxBufferState(cmd, nullptr, 0);

    const DkShader* xbrzShaders[] = {mScanoutVertex, mScanoutXbrzFreescaleFragment};
    const bool flip = Deko3d::ClipYSwizzleNegates(mFlipY);
    bool xbrzShaderBound = false;
    for (uint32_t i = 0U; i < jobCount; ++i) {
        const auto& job = jobs[i];
        DkImageView dstView{};
        if (!mResources.BuildPendingScaleForceRenderView(job, dstView)) {
            continue;
        }
        if (job.SeedBlitFromDynamicSource && job.IsDynamicSlot) {
            DkImageView srcView{};
            if (mResources.BuildDynamicSourceView(job.DynamicSlotIndex, srcView)) {
                const DkImageRect srcRect = {0U, 0U, 0U, job.SrcWidth, job.SrcHeight, 1U};
                const DkImageRect dstRect = {0U, 0U, 0U, job.DstWidth, job.DstHeight, 1U};
                dkCmdBufBlitImage(cmd, &srcView, &srcRect, &dstView, &dstRect, DkBlitFlag_FilterLinear, 0U);
                // Drain Subch 3 2D seed blit before Subch 0 3D ROP xBRZ band draw.
                dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_Image);
                mDevice.NoteRenderTargetWrite();
            }
        }
        if (!job.SkipUpscale) {
            const PicaScaleForcePassParams sfParams =
                BuildPicaScaleForcePassParams(job.SrcWidth, job.SrcHeight, job.DstWidth, job.DstHeight, flip);
            const DkGpuAddr uboGpu = params.Gpu + static_cast<DkGpuAddr>(i) * DK_UNIFORM_BUF_ALIGNMENT;
            std::memcpy(static_cast<uint8_t*>(params.Cpu) + static_cast<size_t>(i) * DK_UNIFORM_BUF_ALIGNMENT,
                        &sfParams, sizeof(sfParams));
            const DkResHandle srcHandle = dkMakeTextureHandle(job.SrcImageSlot, job.SrcSamplerSlot);

            const DkImageView* dstColors[] = {&dstView};
            dkCmdBufBindRenderTargets(cmd, dstColors, 1, nullptr);
            ApplyDkViewport(cmd, 0.0F, 0.0F, static_cast<float>(job.DstWidth), static_cast<float>(job.DstHeight));
            if (!xbrzShaderBound) {
                dkCmdBufBindShaders(cmd, DkStageFlag_Vertex | DkStageFlag_Fragment, xbrzShaders, 2);
                xbrzShaderBound = true;
            }
            dkCmdBufBindUniformBuffer(cmd, DkStage_Fragment, 0, uboGpu, DK_UNIFORM_BUF_ALIGNMENT);
            dkCmdBufBindTexture(cmd, DkStage_Fragment, 0, srcHandle);
            if (job.ScissorRects.empty()) {
                const DkScissor dstScissor = {0U, 0U, job.DstWidth, job.DstHeight};
                dkCmdBufSetScissors(cmd, 0, &dstScissor, 1);
                dkCmdBufDraw(cmd, DkPrimitive_Triangles, 3, 1, 0, 0);
            } else {
                for (const Deko3d::DirtyAtlasRect& r : job.ScissorRects) {
                    if (r.Empty()) {
                        continue;
                    }
                    const DkScissor sc = {r.X, r.Y, r.W, r.H};
                    dkCmdBufSetScissors(cmd, 0, &sc, 1);
                    dkCmdBufDraw(cmd, DkPrimitive_Triangles, 3, 1, 0, 0);
                }
            }
            mDevice.NoteRenderTargetWrite();
            ++mCounters.PicaScaleForcePasses;
        }
        if (!job.SubTileBlits.empty()) {
            if (!job.SkipUpscale) {
                // Drain 3D ROP xBRZ writes before Subch 3 2D-engine blits
                // composite matched HD pack sub-tiles on top (GPU-only, no L2Cache).
                dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_Image);
                mDevice.ClearRenderTargetDirty();
            }
            for (const auto& blit : job.SubTileBlits) {
                DkImageView packView{};
                if (!mResources.BuildSubTilePackView(blit.PackKey, packView)) {
                    continue;
                }
                const DkImageRect srcRect = {blit.SrcRect.X, blit.SrcRect.Y, 0U, blit.SrcRect.W, blit.SrcRect.H, 1U};
                const DkImageRect dstRect = {blit.DstRect.X, blit.DstRect.Y, 0U, blit.DstRect.W, blit.DstRect.H, 1U};
                const uint32_t flags = blit.UseLinearFilter ? DkBlitFlag_FilterLinear : DkBlitFlag_FilterNearest;
                dkCmdBufBlitImage(cmd, &packView, &srcRect, &dstView, &dstRect, flags, 0U);
                mDevice.NoteRenderTargetWrite();
                mResources.NoteSubTileBlitExecuted();
            }
        }
        mDevice.Checkpoint("xbrz", job.DstWidth, job.DstHeight);
    }

    // Full GM20B ROP/2D -> TEX barrier before the upcoming PICA draw samples
    // the newly rendered 2x/4x xBRZ target(s).
    const Deko3d::PicaPostFxBarrierPlan postSf =
        Deko3d::PlanPicaPostFxBarrier(mResources.TakeDescriptorWritten(), false);
    if (postSf.EmitPreWfi) {
        dkCmdBufBarrier(cmd, DkBarrier_Full, 0U);
    }
    dkCmdBufBarrier(cmd, static_cast<DkBarrier>(postSf.Mode), postSf.Flags);
    mDevice.ClearRenderTargetDirty();
    mDevice.ClearCompressedTargetDirty();
    mResources.ClearPendingScaleForceJobs();

    const bool swizzleSet = mDrawState.ViewportSwizzleSet;
    mBoundTarget = nullptr;
    mBoundDepth = nullptr;
    mBoundTargetIsMsaa = false;
    mBoundDepthIsMsaa = false;
    mDrawState.Reset();
    mDrawState.ViewportSwizzleSet = swizzleSet;
}

bool GfxRenderingAPIDeko3d::ResolvePicaDepthMsaaForSampling(PicaDepthTarget& depth, uint32_t contentW,
                                                            uint32_t contentH) {
    if (mScanoutVertex == nullptr || mScanoutDepthResolveFragment == nullptr || depth.MsaaSamples <= 1U ||
        depth.MsaaMemory == nullptr || depth.Memory == nullptr || contentW == 0U || contentH == 0U) {
        return false;
    }
    const uint32_t msaaSlot = mTargets.EnsureDepthMsaaSampleSlot(depth);
    if (msaaSlot >= PicaResources::kMaxImages) {
        return false;
    }
    const uint32_t resolveW = std::min(contentW, depth.Alloc.Width);
    const uint32_t resolveH = std::min(contentH, depth.Alloc.Height);
    if (resolveW == 0U || resolveH == 0U) {
        return false;
    }
    DkCmdBuf cmd = mDevice.Cmd();
    // Order prior 3D MSAA depth ROP writes before TEX samples DepthMsaa (GPU-only
    // barrier unless a freshly written image descriptor or shader code needs flush).
    const Deko3d::PicaPostFxBarrierPlan preResolve =
        Deko3d::PlanPicaPostFxBarrier(mResources.TakeDescriptorWritten(), mShaders.TakeCodeWritten());
    if (preResolve.EmitPreWfi) {
        dkCmdBufBarrier(cmd, DkBarrier_Full, 0U);
    }
    dkCmdBufBarrier(cmd, static_cast<DkBarrier>(preResolve.Mode), preResolve.Flags);
    mDevice.ClearRenderTargetDirty();
    mDevice.ClearCompressedTargetDirty();

    BindMultisampleMode(1U);
    dkCmdBufBindRenderTargets(cmd, nullptr, 0, &depth.DepthView);
    const DkScissor whole = {0, 0, resolveW, resolveH};
    dkCmdBufSetScissors(cmd, 0, &whole, 1);
    ApplyDkViewport(cmd, 0.0F, 0.0F, static_cast<float>(resolveW), static_cast<float>(resolveH));

    DkRasterizerState rasterizer;
    dkRasterizerStateDefaults(&rasterizer);
    rasterizer.cullMode = DkFace_None;
    dkCmdBufBindRasterizerState(cmd, &rasterizer);
    DkDepthStencilState depthStencil;
    dkDepthStencilStateDefaults(&depthStencil);
    depthStencil.depthTestEnable = 1;
    depthStencil.depthWriteEnable = 1;
    depthStencil.depthCompareOp = DkCompareOp_Always;
    depthStencil.stencilTestEnable = 0;
    dkCmdBufBindDepthStencilState(cmd, &depthStencil);
    DkColorState colorState;
    dkColorStateDefaults(&colorState);
    dkCmdBufBindColorState(cmd, &colorState);
    DkColorWriteState writeState;
    dkColorWriteStateDefaults(&writeState);
    dkColorWriteStateSetMask(&writeState, 0, 0U);
    dkCmdBufBindColorWriteState(cmd, &writeState);
    dkCmdBufBindVtxAttribState(cmd, nullptr, 0);
    dkCmdBufBindVtxBufferState(cmd, nullptr, 0);

    const DkShader* shaders[] = {mScanoutVertex, mScanoutDepthResolveFragment};
    dkCmdBufBindShaders(cmd, DkStageFlag_Vertex | DkStageFlag_Fragment, shaders, 2);
    dkCmdBufBindTexture(cmd, DkStage_Fragment, 0, dkMakeTextureHandle(msaaSlot, mNearestClampSampler));
    dkCmdBufDraw(cmd, DkPrimitive_Triangles, 3, 1, 0, 0);

    // GPU-only ROP -> TEX barrier so subsequent Depth AO / casfar passes see resolved 1x depth.
    dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_Image);
    mDevice.ClearRenderTargetDirty();
    mDevice.ClearCompressedTargetDirty();
    depth.Pending1xClear = false;
    depth.DepthClearValid = false;

    const bool swizzleSet = mDrawState.ViewportSwizzleSet;
    mBoundTarget = nullptr;
    mBoundDepth = nullptr;
    mBoundTargetIsMsaa = false;
    mBoundDepthIsMsaa = false;
    mDrawState.Reset();
    mDrawState.ViewportSwizzleSet = swizzleSet;
    return true;
}

void GfxRenderingAPIDeko3d::ApplyTargetFxaa(PicaTarget& target, PicaDepthTarget* sceneDepth) {
    // Hardware MSAA resolves ColorMsaa -> 1x Color before any post-processing
    // or 2D HUD draws, and exits MSAA so subsequent 2D UI draws land on 1x Color.
    ResolvePicaTargetMsaaIfDirty(target, /*exitMsaa=*/true);
    if (target.PostArmedByComposite) {
        // The bound depth belongs to the composite, not to the scene it shows.
        sceneDepth = nullptr;
    }
    const uint32_t contentW = PicaPostPassContentWidth(target.Extent);
    const uint32_t contentH = target.Extent.Height;
    const uint32_t allocW = target.Alloc.Width;
    const uint32_t allocH = target.Alloc.Height;
    if (contentW == 0U || contentH == 0U || allocW == 0U || allocH == 0U) {
        return;
    }
    if (Deko3d::ShouldSkipBlackoutPostEffects(Deko3dOpaqueBlackoutActive())) {
        // Verified solid-black fade frame: skip AO, Bloom, FXAA/Post/Grade,
        // barrier, and target swap completely.
        target.FxaaAppliedSinceClear = true;
        return;
    }
    const bool grade = mFrameGradeActive && mScanoutPostFragment != nullptr;
    const bool wantEdgeAa = target.MsaaSamples > 1U && mPostTuning.EdgeAa > 0.0F && mScanoutPostFragment != nullptr;
    const bool usePostShader = grade || wantEdgeAa;
    if (!usePostShader && target.MsaaSamples > 1U) {
        // Hardware MSAA already antialiased 3D geometry silhouettes; skip the
        // standalone FXAA-only fullscreen pass so interior textures stay sharp.
        target.FxaaAppliedSinceClear = true;
        return;
    }
    if (!mTargets.EnsureFxaaAlt(target)) {
        // Settled for this clear: later HUD draws do not retry the allocation.
        target.FxaaAppliedSinceClear = true;
        return;
    }
    PicaScanoutUvParams uvParams{};
    const float rcpW = 1.0F / static_cast<float>(allocW);
    const float rcpH = 1.0F / static_cast<float>(allocH);
    const float scaleU = static_cast<float>(contentW) * rcpW;
    const float scaleV = static_cast<float>(contentH) * rcpH;
    // Identity orientation inside target->Color (Reserved=1 disables portrait/landscape transpose).
    uvParams.Flip = Deko3d::ClipYSwizzleNegates(mFlipY) ? 1.0F : 0.0F;
    uvParams.Reserved = 1.0F;
    uvParams.ScaleU = scaleU;
    uvParams.ScaleV = scaleV;
    uvParams.OffsetU = 0.0F;
    uvParams.OffsetV = 0.0F;
    uvParams.MinU = 0.5F * rcpW;
    uvParams.MinV = 0.5F * rcpH;
    uvParams.MaxU = std::max(0.5F * rcpW, scaleU - 0.5F * rcpW);
    uvParams.MaxV = std::max(0.5F * rcpH, scaleV - 0.5F * rcpH);
    uvParams.RcpTexU = rcpW;
    uvParams.RcpTexV = rcpH;
    // Close any open stencil draw run before Bloom/Post so remaster passes are
    // never misattributed to gpu_stencil_ms when 3D ends on shadow volumes.
    if (mDrawRunStencil) {
        MarkDrawRun();
    }
    const bool skipBlackoutPostFx = Deko3d::ShouldSkipBlackoutPostEffects(Deko3dOpaqueBlackoutActive());
    const bool bloomMode = grade && mFrameBloomActive && !skipBlackoutPostFx;
    const bool needBloomImage = bloomMode && PicaPostNeedsBloomImage(mPostTuning);
    PicaBloomPlan bloomPlan{};
    const bool bloomRendered =
        needBloomImage && RenderPicaBloom(target.ColorSlot, uvParams, &bloomPlan, target.HwCompressed);
    const bool bloomPost = bloomMode && (!needBloomImage || bloomRendered);
    // Depth crease AO / convex shine and depth-attenuated CAS:
    // When hardware MSAA rendered into DepthMsaa (2DMS), resolve sample 0 into
    // 1x DepthStencil first so half-res AO and casfar read exact scene depth.
    uint32_t depthSampleSlot = PicaResources::kMaxImages;
    PicaAoPlan aoPlan{};
    bool aoRendered = false;
    const bool hasMatchingDepth = sceneDepth != nullptr && sceneDepth->Alloc.Width == allocW &&
                                  sceneDepth->Alloc.Height == allocH;
    const bool wantAo = grade && mFrameAoActive && !skipBlackoutPostFx &&
                        (mPostTuning.Ao > 0.0F || mPostTuning.AoShine > 0.0F) && hasMatchingDepth;
    const bool wantDepthCas = grade && !skipBlackoutPostFx && mPostTuning.CasFarFade > 0.0F &&
                              mPostTuning.SharpenStrength > 0.0F && mPostTuning.AoDepthMode <= 1U &&
                              hasMatchingDepth;
    if (wantAo || wantDepthCas) {
        bool depthReady = true;
        if (sceneDepth->MsaaSamples > 1U && sceneDepth->MsaaMemory != nullptr) {
            depthReady = ResolvePicaDepthMsaaForSampling(*sceneDepth, contentW, contentH);
        }
        if (depthReady) {
            depthSampleSlot = mTargets.EnsureDepthSampleSlot(*sceneDepth);
            if (wantAo && depthSampleSlot != PicaResources::kMaxImages) {
                aoRendered = RenderPicaHalfResAo(depthSampleSlot, target.Extent, target.Alloc, &aoPlan);
            }
        }
    }
    constexpr uint32_t kPostUboBytes =
        AlignUp(static_cast<uint32_t>(sizeof(PicaScanoutPostParams)), DK_UNIFORM_BUF_ALIGNMENT);
    const uint32_t postUboBytes = usePostShader ? kPostUboBytes : DK_UNIFORM_BUF_ALIGNMENT;
    const StreamSpan params = mDevice.Stream(postUboBytes, DK_UNIFORM_BUF_ALIGNMENT);
    if (params.Cpu == nullptr) {
        target.FxaaAppliedSinceClear = true; // settled: no retry this clear
        const bool swizzleSet = mDrawState.ViewportSwizzleSet;
        mBoundTarget = nullptr;
        mBoundDepth = nullptr;
        mBoundTargetIsMsaa = false;
        mBoundDepthIsMsaa = false;
        mDrawState.Reset();
        mDrawState.ViewportSwizzleSet = swizzleSet;
        return;
    }
    DkCmdBuf cmd = mDevice.Cmd();
    BindMultisampleMode(1U);
    const bool descriptorWritten = mResources.TakeDescriptorWritten();
    const bool codeWritten = mShaders.TakeCodeWritten();
    const Deko3d::PicaPostFxBarrierPlan prePost =
        Deko3d::PlanPicaPostFxBarrier(descriptorWritten, codeWritten);
    if (prePost.EmitPreWfi) {
        dkCmdBufBarrier(cmd, DkBarrier_Full, 0U);
    }
    dkCmdBufBarrier(cmd, static_cast<DkBarrier>(prePost.Mode), prePost.Flags);
    mDevice.ClearRenderTargetDirty();
    mDevice.ClearCompressedTargetDirty();

    const DkImageView* colors[] = {&target.FxaaAltView};
    dkCmdBufBindRenderTargets(cmd, colors, 1, nullptr);
    const DkScissor whole = {0, 0, contentW, contentH};
    dkCmdBufSetScissors(cmd, 0, &whole, 1);

    DkRasterizerState rasterizer;
    dkRasterizerStateDefaults(&rasterizer);
    rasterizer.cullMode = DkFace_None;
    dkCmdBufBindRasterizerState(cmd, &rasterizer);
    DkDepthStencilState depthStencil;
    dkDepthStencilStateDefaults(&depthStencil);
    depthStencil.depthTestEnable = 0;
    depthStencil.depthWriteEnable = 0;
    depthStencil.stencilTestEnable = 0;
    dkCmdBufBindDepthStencilState(cmd, &depthStencil);
    DkColorState colorState;
    dkColorStateDefaults(&colorState);
    dkCmdBufBindColorState(cmd, &colorState);
    DkColorWriteState writeState;
    dkColorWriteStateDefaults(&writeState);
    dkCmdBufBindColorWriteState(cmd, &writeState);
    dkCmdBufBindVtxAttribState(cmd, nullptr, 0);
    dkCmdBufBindVtxBufferState(cmd, nullptr, 0);

    ApplyDkViewport(cmd, 0.0F, 0.0F, static_cast<float>(contentW), static_cast<float>(contentH));

    if (usePostShader) {
        const bool fxaaActive = PicaPostFxaaActiveForTarget(
            mFrameFxaaActive, grade, mPostTuning.SharpenStrength,
            PicaTargetNominalScale(target.Extent), PicaTargetNominalScale(target.Alloc),
            target.MsaaSamples);
        PicaScanoutPostParams post =
            BuildPicaScanoutPostParams(uvParams, fxaaActive, grade, bloomPost, mPostTuning);
        EnablePicaScanoutPostEdgeAa(post, mPostTuning, target.MsaaSamples);
        if (bloomRendered) {
            SetPicaScanoutPostBloomSubrect(post, bloomPlan);
        }
        if (aoRendered) {
            EnablePicaScanoutPostAo(post, mPostTuning,
                                    mPostTuning.AoRadius * PicaTargetNominalScale(target.Extent) * rcpW,
                                    mPostTuning.AoRadius * target.Extent.ScaleY * rcpH);
            SetPicaScanoutPostHalfResAo(post, aoPlan, mPostTuning);
            ++mCounters.PicaAoPasses;
        }
        if (wantDepthCas && depthSampleSlot != PicaResources::kMaxImages) {
            EnablePicaScanoutPostDepthCas(post, mPostTuning);
        }
        std::memcpy(params.Cpu, &post, sizeof(post));
    } else {
        std::memcpy(params.Cpu, &uvParams, sizeof(uvParams));
    }

    const DkShader* shaders[] = {mScanoutVertex, usePostShader ? mScanoutPostFragment : mScanoutFxaaFragment};
    dkCmdBufBindShaders(cmd, DkStageFlag_Vertex | DkStageFlag_Fragment, shaders, 2);
    dkCmdBufBindUniformBuffer(cmd, DkStage_Fragment, 0, params.Gpu, postUboBytes);
    dkCmdBufBindTexture(cmd, DkStage_Fragment, 0, dkMakeTextureHandle(target.ColorSlot, mLinearClampSampler));
    if (usePostShader) {
        const uint32_t bloomSlot = bloomRendered ? mTargets.Bloom().ResultSlot() : target.ColorSlot;
        dkCmdBufBindTexture(cmd, DkStage_Fragment, 1, dkMakeTextureHandle(bloomSlot, mLinearClampSampler));
        const uint32_t depthSlot =
            (aoRendered || wantDepthCas) && depthSampleSlot != PicaResources::kMaxImages ? depthSampleSlot
                                                                                         : target.ColorSlot;
        dkCmdBufBindTexture(cmd, DkStage_Fragment, 2, dkMakeTextureHandle(depthSlot, mNearestClampSampler));
        const uint32_t halfAoSlot = aoRendered ? mTargets.Ao().Slot : target.ColorSlot;
        dkCmdBufBindTexture(cmd, DkStage_Fragment, 3, dkMakeTextureHandle(halfAoSlot, mNearestClampSampler));
    }
    dkCmdBufDraw(cmd, DkPrimitive_Triangles, 3, 1, 0, 0);
    mDevice.NoteRenderTargetWrite();
    if (target.HwCompressed) {
        mDevice.NoteCompressedTargetWrite();
    }

    std::swap(target.Memory, target.FxaaAltMemory);
    std::swap(target.Color, target.FxaaAltColor);
    std::swap(target.ColorSlot, target.FxaaAltSlot);
    std::swap(target.Bytes, target.FxaaAltBytes);
    // DkImageView holds a pointer to its DkImage; rebind views to the swapped slots.
    dkImageViewDefaults(&target.ColorView, &target.Color);
    dkImageViewDefaults(&target.FxaaAltView, &target.FxaaAltColor);
    mTargets.BumpTargetWrite(target);
    target.FxaaAppliedSinceClear = true;

    const bool swizzleSet = mDrawState.ViewportSwizzleSet;
    mBoundTarget = nullptr;
    mBoundDepth = nullptr;
    mBoundTargetIsMsaa = false;
    mBoundDepthIsMsaa = false;
    mDrawState.Reset();
    mDrawState.ViewportSwizzleSet = swizzleSet;
}

void GfxRenderingAPIDeko3d::DrawTargetBottomScrim(PicaTarget& target, float alpha, float heightFrac) {
    ResolvePicaTargetMsaaIfDirty(target, /*exitMsaa=*/true);
    const uint32_t contentW = PicaPostPassContentWidth(target.Extent);
    const uint32_t contentH = target.Extent.Height;
    if (contentW == 0U || contentH == 0U || mUiSolidVertex == nullptr || mUiSolidFragment == nullptr) {
        return;
    }
    const float aMax = std::clamp(alpha, 0.0F, 1.0F);
    const float hFrac = std::clamp(heightFrac, 0.05F, 0.70F);
    if (aMax <= 0.005F) {
        return;
    }
    // PICA portrait render targets store landscape screen-bottom at X = 0 (clip x = -1)
    // and screen-top at X = contentW (clip x = +1), with Y spanning left-to-right.
    const float x0 = -1.0F;
    const float x1 = -1.0F + 2.0F * (hFrac * 0.56F);
    const float x2 = -1.0F + 2.0F * (hFrac * 0.78F);
    const float x3 = -1.0F + 2.0F * hFrac;
    const float a0 = aMax;
    const float a1 = aMax * 0.94F;
    const float a2 = aMax * 0.64F;
    const float a3 = 0.0F;
    constexpr float kR = 0.026F;
    constexpr float kG = 0.022F;
    constexpr float kB = 0.020F;

    float verts[18 * 8];
    float* dst = verts;
    const auto emitBand = [&](float xa, float aa, float xb, float ab) noexcept {
        const auto push = [&](float x, float y, float a) noexcept {
            *dst++ = x;
            *dst++ = y;
            *dst++ = 0.0F;
            *dst++ = 1.0F;
            *dst++ = kR;
            *dst++ = kG;
            *dst++ = kB;
            *dst++ = a;
        };
        push(xa, -1.0F, aa);
        push(xb, -1.0F, ab);
        push(xb, 1.0F, ab);
        push(xa, -1.0F, aa);
        push(xb, 1.0F, ab);
        push(xa, 1.0F, aa);
    };
    emitBand(x0, a0, x1, a1);
    emitBand(x1, a1, x2, a2);
    emitBand(x2, a2, x3, a3);

    constexpr uint32_t kUiParamsBytes = 20U * sizeof(float);
    const StreamSpan params = mDevice.Stream(AlignUp(kUiParamsBytes, DK_UNIFORM_BUF_ALIGNMENT),
                                             DK_UNIFORM_BUF_ALIGNMENT);
    const StreamSpan stream = mDevice.Stream(sizeof(verts), 16U);
    if (params.Cpu == nullptr || stream.Cpu == nullptr) {
        return;
    }
    const float identityAndParams[20] = {
        1.0F, 0.0F, 0.0F, 0.0F,
        0.0F, 1.0F, 0.0F, 0.0F,
        0.0F, 0.0F, 1.0F, 0.0F,
        0.0F, 0.0F, 0.0F, 1.0F,
        1.0F, 0.0F, 0.0F, 0.0F,
    };
    std::memcpy(params.Cpu, identityAndParams, sizeof(identityAndParams));
    std::memcpy(stream.Cpu, verts, sizeof(verts));

    DkCmdBuf cmd = mDevice.Cmd();
    FlushPicaInvalidations();
    BindPicaTarget(target, nullptr);
    const DkScissor whole = {0, 0, contentW, contentH};
    dkCmdBufSetScissors(cmd, 0, &whole, 1);

    DkRasterizerState rasterizer;
    dkRasterizerStateDefaults(&rasterizer);
    rasterizer.cullMode = DkFace_None;
    dkCmdBufBindRasterizerState(cmd, &rasterizer);
    DkDepthStencilState depthStencil;
    dkDepthStencilStateDefaults(&depthStencil);
    depthStencil.depthTestEnable = 0;
    depthStencil.depthWriteEnable = 0;
    depthStencil.stencilTestEnable = 0;
    dkCmdBufBindDepthStencilState(cmd, &depthStencil);
    DkColorState colorState;
    dkColorStateDefaults(&colorState);
    dkColorStateSetBlendEnable(&colorState, 0, true);
    DkBlendState blendState;
    dkBlendStateDefaults(&blendState);
    dkBlendStateSetOps(&blendState, DkBlendOp_Add, DkBlendOp_Add);
    dkBlendStateSetFactors(&blendState, DkBlendFactor_SrcAlpha, DkBlendFactor_InvSrcAlpha,
                           DkBlendFactor_Zero, DkBlendFactor_One);
    dkCmdBufBindBlendState(cmd, 0, &blendState);
    dkCmdBufBindColorState(cmd, &colorState);
    DkColorWriteState writeState;
    dkColorWriteStateDefaults(&writeState);
    dkCmdBufBindColorWriteState(cmd, &writeState);

    ApplyDkViewport(cmd, 0.0F, 0.0F, static_cast<float>(contentW), static_cast<float>(contentH));

    DkVtxAttribState attributes[2] = {};
    attributes[0].bufferId = 0;
    attributes[0].offset = 0;
    attributes[0].size = DkVtxAttribSize_4x32;
    attributes[0].type = DkVtxAttribType_Float;
    attributes[1].bufferId = 0;
    attributes[1].offset = 16;
    attributes[1].size = DkVtxAttribSize_4x32;
    attributes[1].type = DkVtxAttribType_Float;
    const DkVtxBufferState buffer = {8U * sizeof(float), 0U};
    const DkBufExtents extent = {stream.Gpu, sizeof(verts)};
    dkCmdBufBindVtxAttribState(cmd, attributes, 2);
    dkCmdBufBindVtxBufferState(cmd, &buffer, 1);
    dkCmdBufBindVtxBuffers(cmd, 0, &extent, 1);

    const DkShader* shaders[] = {mUiSolidVertex, mUiSolidFragment};
    dkCmdBufBindShaders(cmd, DkStageFlag_Vertex | DkStageFlag_Fragment, shaders, 2);
    dkCmdBufBindUniformBuffer(cmd, DkStage_Vertex, 0, params.Gpu,
                              AlignUp(kUiParamsBytes, DK_UNIFORM_BUF_ALIGNMENT));
    dkCmdBufDraw(cmd, DkPrimitive_Triangles, 18, 1, 0, 0);
    mDevice.NoteRenderTargetWrite();
    if (target.HwCompressed) {
        mDevice.NoteCompressedTargetWrite();
    }
    mTargets.BumpTargetWrite(target);

    const bool swizzleSet = mDrawState.ViewportSwizzleSet;
    mBoundTarget = nullptr;
    mBoundDepth = nullptr;
    mBoundTargetIsMsaa = false;
    mBoundDepthIsMsaa = false;
    mDrawState.Reset();
    mDrawState.ViewportSwizzleSet = swizzleSet;
}

void GfxRenderingAPIDeko3d::DrawPicaScanout(const GfxNativePicaDisplayTransferView& transfer,
                                            const PicaDisplay& display, const PicaTransferPlan& plan,
                                            float allocScale) {
    mResources.PublishPendingReplacementUploads();
    BindWindowTarget();
    if (mScanoutVertex == nullptr || mScanoutFragment == nullptr) {
        return;
    }
    DkCmdBuf cmd = mDevice.Cmd();
    const uint32_t windowWidth = mDevice.Width();
    const uint32_t windowHeight = mDevice.Height();
    const bool overlay = transfer.PresentationMode == GfxNativePicaPresentationMode::AlphaOverlay;
    const bool pipTopRight =
        transfer.PresentationMode == GfxNativePicaPresentationMode::PictureInPictureTopRight;
    const bool pip =
        transfer.PresentationMode == GfxNativePicaPresentationMode::PictureInPicture || pipTopRight;
    const bool centeredOverlay = transfer.PresentationMode == GfxNativePicaPresentationMode::CenteredOverlay;
    // Shown through a circle (PresentRoundMask): blended, never the frame's base.
    const bool roundMask = transfer.PresentRoundMask > 0.0F && mScanoutRoundFragment != nullptr &&
                           (pip || centeredOverlay);
    bool scanoutBloomRendered = false;
    bool scanoutBloomMode = false;
    PicaBloomPlan scanoutBloomPlan{};
    if (!overlay && !pip && !centeredOverlay && !roundMask && display.Saw3dDraws && !display.FxaaApplied &&
        !Deko3d::ShouldSkipBlackoutPostEffects(Deko3dOpaqueBlackoutActive()) &&
        mScanoutPostFragment != nullptr && PicaAbCycle::CurrentRemasterSwitches(mGrade, mBloom, mAo).Bloom) {
        scanoutBloomMode = true;
        if (PicaPostNeedsBloomImage(mPostTuning)) {
            const PicaScanoutUvParams bloomUv = PlanPicaScanoutUv(
                plan.Flip, display.ContentWidth, display.ContentHeight, display.AllocWidth, display.AllocHeight,
                plan.OutputWidth, plan.OutputHeight, transfer.ScanoutCropX, transfer.ScanoutCropY,
                transfer.ScanoutCropWidth, transfer.ScanoutCropHeight, transfer.ScanoutSourceX,
                transfer.ScanoutSourceY, transfer.ScanoutSourceWidth, transfer.ScanoutSourceHeight);
            scanoutBloomRendered = RenderPicaBloom(display.ImageSlot, bloomUv, &scanoutBloomPlan, display.HwCompressed);
            if (scanoutBloomRendered) {
                BindWindowTarget(); // the bloom passes unbound the window
            }
        }
    }
    const bool hasCrop =
        transfer.ScanoutCropWidth > 0U && transfer.ScanoutCropHeight > 0U &&
        static_cast<uint32_t>(transfer.ScanoutCropX) + transfer.ScanoutCropWidth <= plan.OutputWidth &&
        static_cast<uint32_t>(transfer.ScanoutCropY) + transfer.ScanoutCropHeight <= plan.OutputHeight;
    const uint32_t scanoutWidth = hasCrop ? transfer.ScanoutCropWidth : plan.OutputWidth;
    const uint32_t scanoutHeight = hasCrop ? transfer.ScanoutCropHeight : plan.OutputHeight;
    const uint32_t scanoutAllocHeight =
        hasCrop && plan.OutputHeight != 0U
            ? std::max<uint32_t>(
                  1U, static_cast<uint32_t>(std::llround(
                          static_cast<double>(plan.AllocHeight) * static_cast<double>(scanoutHeight) /
                          static_cast<double>(plan.OutputHeight))))
            : plan.AllocHeight;
    PicaScanoutPlacement placement =
        PlanPicaScanout(scanoutWidth, scanoutHeight, scanoutAllocHeight, allocScale, windowWidth, windowHeight);
    const bool hasPresentRect =
        std::isfinite(transfer.PresentRectX) &&
        std::isfinite(transfer.PresentRectY) &&
        std::isfinite(transfer.PresentRectWidth) &&
        std::isfinite(transfer.PresentRectHeight) &&
        transfer.PresentRectWidth > 0.0F &&
        transfer.PresentRectHeight > 0.0F;
    if (hasPresentRect) {
        const float rx = transfer.PresentRectX * static_cast<float>(windowWidth);
        const float ry = transfer.PresentRectY * static_cast<float>(windowHeight);
        const float rw = transfer.PresentRectWidth * static_cast<float>(windowWidth);
        const float rh = transfer.PresentRectHeight * static_cast<float>(windowHeight);
        placement.Viewport = {static_cast<int32_t>(std::lround(rx)),
                              static_cast<int32_t>(std::lround(ry)),
                              std::max(1, static_cast<int32_t>(std::lround(rw))),
                              std::max(1, static_cast<int32_t>(std::lround(rh)))};
        placement.CoversWindow = false;
    } else if (pip || centeredOverlay) {
        const auto overlayRect = centeredOverlay
            ? ::Sm3dl::Renderer::PlaceUiCenteredOverlay(
                  windowWidth, windowHeight, static_cast<float>(scanoutHeight),
                  static_cast<float>(scanoutWidth))
            : ::Sm3dl::Renderer::PlaceUiPictureInPicture(
                  windowWidth, windowHeight, static_cast<float>(scanoutHeight),
                  static_cast<float>(scanoutWidth), pipTopRight,
                  transfer.PictureInPictureHeightFraction);
        if (overlayRect.Valid()) {
            placement.Viewport = {static_cast<int32_t>(std::lround(overlayRect.X)),
                                  static_cast<int32_t>(std::lround(overlayRect.Y)),
                                  std::max(1, static_cast<int32_t>(std::lround(overlayRect.Width))),
                                  std::max(1, static_cast<int32_t>(std::lround(overlayRect.Height)))};
            placement.CoversWindow = false;
        }
    }
    const DkScissor whole = {0, 0, windowWidth, windowHeight};
    dkCmdBufSetScissors(cmd, 0, &whole, 1);
    if (!overlay && !pip && !centeredOverlay && !(mPicaLean && placement.CoversWindow)) {
        dkCmdBufClearColorFloat(cmd, 0, DkColorMask_RGBA, mClearColor[0], mClearColor[1], mClearColor[2],
                                mClearColor[3]);
    }
    FlushPicaInvalidations();

    DkRasterizerState rasterizer;
    dkRasterizerStateDefaults(&rasterizer);
    rasterizer.cullMode = DkFace_None;
    dkCmdBufBindRasterizerState(cmd, &rasterizer);
    DkDepthStencilState depthStencil;
    dkDepthStencilStateDefaults(&depthStencil);
    depthStencil.depthTestEnable = 0;
    depthStencil.depthWriteEnable = 0;
    depthStencil.stencilTestEnable = 0;
    dkCmdBufBindDepthStencilState(cmd, &depthStencil);
    DkColorState colorState;
    dkColorStateDefaults(&colorState);
    if (overlay || roundMask) {
        dkColorStateSetBlendEnable(&colorState, 0, true);
        DkBlendState blend;
        dkBlendStateDefaults(&blend);
        dkBlendStateSetOps(&blend, DkBlendOp_Add, DkBlendOp_Add);
        dkBlendStateSetFactors(&blend, DkBlendFactor_SrcAlpha, DkBlendFactor_InvSrcAlpha, DkBlendFactor_SrcAlpha,
                               DkBlendFactor_InvSrcAlpha);
        dkCmdBufBindBlendState(cmd, 0, &blend);
    }
    dkCmdBufBindColorState(cmd, &colorState);
    DkColorWriteState writeState;
    dkColorWriteStateDefaults(&writeState);
    if (!overlay && !roundMask && !(mPicaLean && placement.CoversWindow)) {
        dkColorWriteStateSetMask(&writeState, 0, DkColorMask_RGB);
    }
    dkCmdBufBindColorWriteState(cmd, &writeState);

    ApplyDkViewport(cmd, static_cast<float>(placement.Viewport.X), static_cast<float>(placement.Viewport.Y),
                    static_cast<float>(placement.Viewport.Width), static_cast<float>(placement.Viewport.Height));

    constexpr uint32_t kScanoutPostUboBytes =
        AlignUp(static_cast<uint32_t>(sizeof(PicaScanoutPostParams)), DK_UNIFORM_BUF_ALIGNMENT);
    const StreamSpan params = mDevice.Stream(kScanoutPostUboBytes, DK_UNIFORM_BUF_ALIGNMENT);
    if (params.Cpu == nullptr) {
        return;
    }
    PicaScanoutUvParams uvParams = PlanPicaScanoutUv(
        plan.Flip, display.ContentWidth, display.ContentHeight, display.AllocWidth, display.AllocHeight,
        plan.OutputWidth, plan.OutputHeight, transfer.ScanoutCropX, transfer.ScanoutCropY,
        transfer.ScanoutCropWidth, transfer.ScanoutCropHeight, transfer.ScanoutSourceX,
        transfer.ScanoutSourceY, transfer.ScanoutSourceWidth, transfer.ScanoutSourceHeight);
    if (roundMask) {
        // Soft edge about two window pixels wide (scanout_round_fsh.glsl).
        uvParams.Reserved = 4.0F / static_cast<float>(std::max(8, std::min(placement.Viewport.Width,
                                                                          placement.Viewport.Height)));
    }
    const bool skipBlackoutPostFx = Deko3d::ShouldSkipBlackoutPostEffects(Deko3dOpaqueBlackoutActive());
    const bool postEligible =
        !overlay && !pip && !centeredOverlay && display.Saw3dDraws && !display.FxaaApplied && !skipBlackoutPostFx;
    const bool fxaaOn = !display.MsaaResolved && (mFxaa != PicaAbCycle::Toggled(PicaAbCycle::kFxaa));
    const bool gradeEnabled = postEligible && !roundMask && mScanoutPostFragment != nullptr &&
                              PicaAbCycle::CurrentRemasterSwitches(mGrade, mBloom, mAo).Grade;
    const bool edgeAaEnabled = postEligible && !roundMask && display.MsaaResolved &&
                               mPostTuning.EdgeAa > 0.0F && mScanoutPostFragment != nullptr;
    const bool postShaderEnabled = gradeEnabled || edgeAaEnabled;
    const bool fxaaEnabled = postEligible && mScanoutFxaaFragment != nullptr && fxaaOn;
    if (postShaderEnabled) {
        const bool scanoutBloomPost =
            gradeEnabled && scanoutBloomMode && (!PicaPostNeedsBloomImage(mPostTuning) || scanoutBloomRendered);
        const float currentScale =
            display.AllocWidth > 0U
                ? allocScale * static_cast<float>(display.ContentWidth) / static_cast<float>(display.AllocWidth)
                : allocScale;
        const bool scanoutFxaaActive = PicaPostFxaaActiveAtScale(
            fxaaOn, gradeEnabled, mPostTuning.SharpenStrength, currentScale, allocScale);
        PicaScanoutPostParams post =
            BuildPicaScanoutPostParams(uvParams, scanoutFxaaActive, gradeEnabled, scanoutBloomPost, mPostTuning);
        EnablePicaScanoutPostEdgeAa(post, mPostTuning, display.MsaaResolved ? 2U : 1U);
        if (gradeEnabled && scanoutBloomRendered) {
            SetPicaScanoutPostBloomSubrect(post, scanoutBloomPlan);
        }
        std::memcpy(params.Cpu, &post, sizeof(post));
    } else {
        std::memcpy(params.Cpu, &uvParams, sizeof(uvParams));
    }
    const DkShader* shaders[] = {mScanoutVertex, roundMask           ? mScanoutRoundFragment
                                                 : postShaderEnabled ? mScanoutPostFragment
                                                 : fxaaEnabled       ? mScanoutFxaaFragment
                                                                     : mScanoutFragment};
    dkCmdBufBindShaders(cmd, DkStageFlag_Vertex | DkStageFlag_Fragment, shaders, 2);
    dkCmdBufBindUniformBuffer(cmd, DkStage_Fragment, 0, params.Gpu,
                              postShaderEnabled ? kScanoutPostUboBytes : DK_UNIFORM_BUF_ALIGNMENT);
    dkCmdBufBindTexture(cmd, DkStage_Fragment, 0, dkMakeTextureHandle(display.ImageSlot, mLinearClampSampler));
    if (postShaderEnabled) {
        const uint32_t bloomSlot =
            (gradeEnabled && scanoutBloomRendered) ? mTargets.Bloom().ResultSlot() : display.ImageSlot;
        dkCmdBufBindTexture(cmd, DkStage_Fragment, 1, dkMakeTextureHandle(bloomSlot, mLinearClampSampler));
        // No depth at scanout: AO stays off, bindings 2 and 3 only get valid images.
        dkCmdBufBindTexture(cmd, DkStage_Fragment, 2, dkMakeTextureHandle(display.ImageSlot, mNearestClampSampler));
        dkCmdBufBindTexture(cmd, DkStage_Fragment, 3, dkMakeTextureHandle(display.ImageSlot, mNearestClampSampler));
    }
    dkCmdBufBindVtxAttribState(cmd, nullptr, 0);
    dkCmdBufBindVtxBufferState(cmd, nullptr, 0);
    dkCmdBufDraw(cmd, DkPrimitive_Triangles, 3, 1, 0, 0);
    mDevice.NoteRenderTargetWrite();
    const bool swizzleSet = mDrawState.ViewportSwizzleSet;
    mDrawState.Reset();
    mDrawState.ViewportSwizzleSet = swizzleSet;
    ++mCounters.PicaScanouts;
}

bool GfxRenderingAPIDeko3d::ClearPicaRenderTarget(uint64_t renderTargetNamespace, uint32_t colorPhysicalAddress,
                                                  std::string* error) {
    if (mCalls.Clears++ == 0U) {
        Deko3d::Log("pica: first render-target clear (ns %llu, colour %08x)",
                    static_cast<unsigned long long>(renderTargetNamespace), colorPhysicalAddress);
    }
    if (colorPhysicalAddress == 0U) {
        if (error != nullptr) {
            *error = "PICA render-target clear is incomplete";
        }
        return false;
    }
    if (!mDeviceReady) {
        return true;
    }
    EnsureFrame();
    // Drain prior-frame TEX/scanout reads before Frame N's first ROP clear on
    // target.Color (mandatory on GM20B, especially with HwCompression).
    FlushPicaInvalidations();
    mTargets.ForEach([&](const PicaColorTargetKey& key, PicaTarget& target) {
        if (key.Namespace != renderTargetNamespace || key.ColorAddress != colorPhysicalAddress) {
            return;
        }
        if (target.PendingDirectSnapshot.has_value()) [[unlikely]] {
            PreservePicaDirectSnapshot(target);
        }
        if (mTargets.ApplyDynamicScaleAtColorClear(key, target)) {
            mBoundTarget = nullptr;
            mBoundDepth = nullptr;
            mBoundTargetIsMsaa = false;
            mBoundDepthIsMsaa = false;
            mDrawState.MultisampleValid = false;
            mDrawState.ScissorValid = false;
        }
        PicaDepthTarget* depth = target.LastDepthKey.has_value() ? mTargets.FindDepth(*target.LastDepthKey) : nullptr;
        target.MsaaActive = target.MsaaSamples > 1U && target.MsaaMemory != nullptr;
        BindPicaTarget(target, depth);
        DkCmdBuf cmd = mDevice.Cmd();
        const Deko3d::PicaRect clearRect = Deko3d::PlanPicaColorClearRect(
            target.HwCompressed || target.MsaaActive, target.Extent.Width, target.Extent.Height, target.Alloc.Width,
            target.Alloc.Height);
        const DkScissor scissor = {static_cast<uint32_t>(clearRect.X), static_cast<uint32_t>(clearRect.Y),
                                   static_cast<uint32_t>(clearRect.Width), static_cast<uint32_t>(clearRect.Height)};
        dkCmdBufSetScissors(cmd, 0, &scissor, 1);
        mDrawState.ScissorValid = false;
        dkCmdBufClearColorFloat(cmd, 0, DkColorMask_RGBA, 0.0F, 0.0F, 0.0F, 0.0F);
        mDevice.NoteRenderTargetWrite();
        if (target.HwCompressed) {
            mDevice.NoteCompressedTargetWrite();
        }
        if (target.MsaaActive) {
            target.MsaaColorDirty = true;
        }
        Deko3d::RearmPicaTargetPostPass(target);
        if (depth != nullptr) {
            depth->ActiveWidth = target.Extent.Width;
            depth->ActiveHeight = target.Extent.Height;
            dkCmdBufClearDepthStencil(cmd, true, 1.0F, 0xFF, 0);
            if (mBoundDepthIsMsaa) {
                depth->Pending1xClear = true;
                depth->Pending1xClearDepth = 1.0F;
                depth->Pending1xClearStencilMask = 0xFFU;
                depth->Pending1xClearStencil = 0U;
            } else {
                depth->Pending1xClear = false;
            }
            depth->DepthClearValid = true;
            depth->DepthClearDepth = 1.0F;
            depth->DepthClearStencilMask = 0xFF;
            depth->DepthClearStencil = 0;
            depth->DepthClearWidth = static_cast<uint32_t>(clearRect.Width);
            depth->DepthClearHeight = static_cast<uint32_t>(clearRect.Height);
        }
        mTargets.BumpTargetWrite(target);
        ++mCounters.PicaClears;
        mDevice.Checkpoint("clear", key.ColorAddress, target.LastDepthKey ? target.LastDepthKey->DepthAddress : 0U);
    });
    return true;
}

void GfxRenderingAPIDeko3d::DiscardSupersededPrimarySnapshot(uint64_t renderTargetNamespace,
                                                             uint32_t colorPhysicalAddress) noexcept {
    if (!mDeviceReady || colorPhysicalAddress == 0U) {
        return;
    }
    mTargets.ForEach([&](const PicaColorTargetKey& key, PicaTarget& target) {
        if (key.Namespace == renderTargetNamespace && key.ColorAddress == colorPhysicalAddress &&
            target.PendingDirectSnapshot.has_value() &&
            (target.PendingDirectSnapshot->AfterPrimaryPresent || target.SecondaryLowerScreen)) {
            target.PendingDirectSnapshot.reset();
        }
    });
}

void GfxRenderingAPIDeko3d::InvalidateNonPrimaryPicaDisplaySnapshots(uint64_t renderTargetNamespace,
                                                                   uint32_t primaryOutputAddress) noexcept {
    if (!mDeviceReady) {
        return;
    }
    mTargets.InvalidateNonPrimaryDisplays(renderTargetNamespace, primaryOutputAddress);
}

bool GfxRenderingAPIDeko3d::SubmitPicaMemoryFill(const GfxNativePicaMemoryFillView& fill, std::string* error) {
    if (mCalls.Fills++ == 0U) {
        Deko3d::Log("pica: first memory fill (ns %llu, %08x-%08x, control %04x)",
                    static_cast<unsigned long long>(fill.RenderTargetNamespace), fill.StartPhysicalAddress,
                    fill.EndPhysicalAddress, fill.Control);
    }
    if (fill.StartPhysicalAddress == 0U || fill.EndPhysicalAddress <= fill.StartPhysicalAddress ||
        (fill.Control & 1U) == 0U) {
        if (error != nullptr) {
            *error = "PICA memory fill is incomplete";
        }
        return false;
    }
    if (!mDeviceReady) {
        return true;
    }
    EnsureFrame();
    Deko3d::UpsertPendingPicaFill(mPendingFills, mNextFillSerial, fill);
    mTargets.ForEach([&](const PicaColorTargetKey& key, PicaTarget& target) { ApplyPendingPicaColorFills(key, target); });
    mTargets.ForEachDepth(
        [&](const PicaDepthTargetKey& key, PicaDepthTarget& depth) { ApplyPendingPicaDepthFills(key, depth); });
    return true;
}

bool GfxRenderingAPIDeko3d::SetPinnedPicaTextureCopies(
    std::span<const Renderer3ds::PicaTextureCopyReference> copies, std::string*) {
    mTargets.SetPinnedCopies(copies);
    return true;
}

bool GfxRenderingAPIDeko3d::PresentPreservedPicaScanout() {
    if (!mDeviceReady || !mPreservedTopScanout.Valid) {
        return false;
    }
    PicaDisplay* preserved =
        mTargets.FindDisplay(mPreservedTopScanout.TargetNamespace, mPreservedTopScanout.OutputAddress);
    if (preserved == nullptr || preserved->ContentWidth == 0U || preserved->ContentHeight == 0U ||
        preserved->AllocWidth == 0U || preserved->AllocHeight == 0U ||
        preserved->Width == 0U || preserved->Height == 0U) {
        return false;
    }
    EnsureFrame();
    GfxNativePicaDisplayTransferView view{};
    view.RenderTargetNamespace = mPreservedTopScanout.TargetNamespace;
    view.OutputPhysicalAddress = mPreservedTopScanout.OutputAddress;
    view.OutputWidth = preserved->Width;
    view.OutputHeight = preserved->Height;
    view.Flags = mPreservedTopScanout.Flags;
    view.Present = true;
    view.PresentationMode = GfxNativePicaPresentationMode::Replace;
    PicaTransferPlan plan{};
    plan.Valid = true;
    plan.OutputWidth = preserved->Width;
    plan.OutputHeight = preserved->Height;
    plan.AllocWidth = preserved->AllocWidth;
    plan.AllocHeight = preserved->AllocHeight;
    plan.ContentWidth = preserved->ContentWidth;
    plan.ContentHeight = preserved->ContentHeight;
    plan.Flip = PicaTransferFlipFromFlags(mPreservedTopScanout.Flags);
    ++mCounters.PicaTransfersRepeated;
    DrawPicaScanout(view, *preserved, plan, mPreservedTopScanout.AllocScale);
    mDevice.Checkpoint("scanout.held", mPreservedTopScanout.OutputAddress, 0);
    return true;
}

bool GfxRenderingAPIDeko3d::ResetPicaState(std::string*) {
    Deko3d::Log("pica: reset %llu", static_cast<unsigned long long>(++mCalls.Resets));
    if (!mDeviceReady) {
        return true;
    }
    // Preserve the last presented display image across target teardown so
    // savestate loads hold the previous scene cleanly instead of flashing black
    // while the restored guest renders its first frame.
    SnapshotDirectTargetsForReset();
    if (mDevice.FrameOpen()) {
        mDevice.Submit();
    }
    mDevice.WaitIdle();
    mTargets.Reset(/*preserveDisplays=*/true);
    mAllowMissingSourceAfterReset = true;
    mLastDirectPrimaryScanout = {};
    mLastDirectOverlayScanout = {};
    mResources.ClearExternalUniformPointers();
    mResources.ClearGeometryCache();
    mPendingFills.clear();
    mNextFillSerial = 0U;
    mBoundTarget = nullptr;
    mBoundDepth = nullptr;
    mBoundTargetIsMsaa = false;
    mBoundDepthIsMsaa = false;
    mDrawState.Reset();
    return true;
}

float GfxRenderingAPIDeko3d::PicaNamespaceResolutionScale(uint64_t targetNamespace) const noexcept {
    return mTargets.NamespaceScale(targetNamespace);
}

bool GfxRenderingAPIDeko3d::SetPicaNamespaceResolutionScale(uint64_t targetNamespace, float scale) {
    if (!mDeviceReady) {
        return false;
    }
    EnsureFrame();
    mBoundTarget = nullptr;
    mBoundDepth = nullptr;
    mBoundTargetIsMsaa = false;
    mBoundDepthIsMsaa = false;
    mDrawState.MultisampleValid = false;
    return mTargets.SetNamespaceScale(targetNamespace, scale);
}

} // namespace Fast
#endif
