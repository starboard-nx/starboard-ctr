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
#include <atomic>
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
constexpr uint64_t kScanoutColorResolveFragmentKey = 0xDE0C3D5CA000000EULL;
constexpr uint64_t kScanoutAoMsaaFragmentKey = 0xDE0C3D5CA000000FULL;
constexpr uint64_t kScanoutPostMsaaFragmentKey = 0xDE0C3D5CA0000010ULL;
constexpr uint64_t kScanoutSmaaEdgeFragmentKey = 0xDE0C3D5CA0000011ULL;
constexpr uint64_t kScanoutSmaaWeightFragmentKey = 0xDE0C3D5CA0000012ULL;
constexpr uint64_t kScanoutSmaaBlendFragmentKey = 0xDE0C3D5CA0000013ULL;
constexpr uint64_t kScanoutBloomDownMsaaFragmentKey = 0xDE0C3D5CA0000014ULL;
constexpr uint64_t kScanoutResolveGradeMsaaFragmentKey = 0xDE0C3D5CA0000015ULL;
constexpr uint64_t kScanoutPostSmaaFragmentKey = 0xDE0C3D5CA0000016ULL;
constexpr uint64_t kScanoutPostMsaaLeanFragmentKey = 0xDE0C3D5CA0000017ULL;
constexpr uint64_t kScanoutArtUpscaleFragmentKey = 0xDE0C3D5CA0000018ULL;
constexpr uint64_t kScanoutPostSmaaLeanFragmentKey = 0xDE0C3D5CA0000019ULL;
constexpr uint64_t kScanoutPostSmaaFastGi1FragmentKey = 0xDE0C3D5CA000001AULL;
constexpr uint64_t kScanoutPostSmaaFastGi2FragmentKey = 0xDE0C3D5CA000001BULL;
constexpr uint64_t kScanoutPostSmaaFastNoGiFragmentKey = 0xDE0C3D5CA000001CULL;
constexpr uint64_t kScanoutPostSmaaNoAoFragmentKey = 0xDE0C3D5CA000001DULL;
constexpr uint64_t kPicaNormquatAlignGeometryKey = 0xDE0C3D5CA000001EULL;
constexpr uint64_t kScanoutPostSmaaFastGi1VibFragmentKey = 0xDE0C3D5CA000001FULL;
#if defined(SM3DL_HAS_MSAA_POST_FAST_NOGI_VIB)
constexpr uint64_t kScanoutPostMsaaFastNoGiVibFragmentKey = 0xDE0C3D5CA0000020ULL;
#endif
#if defined(SM3DL_HAS_BLOOM_ADAPT_VS_HOIST)
constexpr uint64_t kScanoutBloomDownVertexKey = 0xDE0C3D5CA0000021ULL;
constexpr uint64_t kScanoutBloomDownMsaaVertexKey = 0xDE0C3D5CA0000022ULL;
#endif
#if defined(SM3DL_HAS_DIRECT_COPY_MSAA)
constexpr uint64_t kScanoutDirectCopyMsaaFragmentKey = 0xDE0C3D5CA0000023ULL;
#endif

std::atomic<uint64_t> gLeanSmaaPostPasses{0U};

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
        // Second token: a number keeps the fixed cap ("64 1", "64 2"), "auto"
        // (the default) and "aligned" send part 2 only at a drained boundary.
        mEarlySubmitPolicy = Deko3d::ParseEarlySubmitPartsPolicy(
            present, early.has_value() ? *early : std::string(), Deko3d::kEarlySubmitMaxPartsPerFrame);
        mEarlySubmitAdaptive.Reset();
        mRecentGpuBusyNs = 0U;
        mFrameEarlySubmitParts =
            Deko3d::PlanEarlySubmitFrameParts(mEarlySubmitPolicy, mEarlySubmitAdaptive.MaxParts());
        switch (mEarlySubmitPolicy.Mode) {
        case Deko3d::EarlySubmitPartsMode::Fixed:
            Deko3d::Log("pica: early submit %u draws per part (0: the scene goes to the GPU in one piece), "
                        "up to %u early parts per frame",
                        mEarlySubmitDraws, mEarlySubmitPolicy.FixedParts);
            break;
        case Deko3d::EarlySubmitPartsMode::Aligned:
            Deko3d::Log("pica: early submit %u draws per part (0: the scene goes to the GPU in one piece), "
                        "part 2 at a drained boundary within %u draws (aligned)",
                        mEarlySubmitDraws, Deko3d::kEarlySubmitAlignedWindowDraws);
            break;
        case Deko3d::EarlySubmitPartsMode::Auto:
            Deko3d::Log("pica: early submit %u draws per part (0: the scene goes to the GPU in one piece), "
                        "part 2 at a drained boundary within %u draws while the GPU idles 1 ms or more (auto)",
                        mEarlySubmitDraws, Deko3d::kEarlySubmitAlignedWindowDraws);
            break;
        }
    }
    {
        const bool tracePresent = ConfigFilePresent("trace_lighting_frames") &&
                                  std::ifstream(SwitchPath("config/trace_lighting_frames")).good();
        const auto traceLine = tracePresent ? ReadConfigFirstLine("trace_lighting_frames") : std::nullopt;
        mTraceLightingFrames = Deko3d::ParseTraceLightingFramesConfig(
            tracePresent, traceLine.has_value() ? std::string_view(*traceLine) : std::string_view{});
        if (mTraceLightingFrames != 0U) {
            Deko3d::Log("pica: lighting frame trace enabled (max %u frames, max %u lines)",
                        mTraceLightingFrames, kTraceLightingMaxLines);
        }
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
        mImageBarrierFlags |= has("zcull") ? static_cast<uint32_t>(DkInvalidateFlags_Zcull) : 0U;
        mImageBarrierFlags |= has("l2") ? static_cast<uint32_t>(DkInvalidateFlags_L2Cache) : 0U;
        Deko3d::Log("pica: image barrier \"%s\" (mode %d, flags %x)", barrier->c_str(),
                    static_cast<int>(mImageBarrierMode), mImageBarrierFlags);
    }
    if (const auto fxaa = ReadConfigFirstLine("fxaa")) {
        mPostAaMode = Deko3d::ParseDeko3dPostAaConfig(true, *fxaa);
    } else {
        mPostAaMode = Deko3d::kDeko3dPostAaModeFxaa;
    }
    if (const auto grade = ReadConfigFirstLine("post_grade")) {
        mGrade = grade->empty() || (*grade)[0] != '0';
    }
    if (const auto sharpen = ReadConfigFirstLine("post_sharpen")) {
        mSharpen = sharpen->empty() || (*sharpen)[0] != '0';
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
    if (const auto brightness = ReadConfigFirstLine("display_brightness")) {
        Deko3d::SetDisplayBrightnessPercent(Deko3d::ParseDisplayBrightnessPercent(*brightness));
    } else if (const char* envBrightness = std::getenv("SM3DL_DISPLAY_BRIGHTNESS");
               envBrightness != nullptr && *envBrightness != '\0') {
        Deko3d::SetDisplayBrightnessPercent(Deko3d::ParseDisplayBrightnessPercent(envBrightness));
    }
    if (const auto profile = ReadConfigFirstLine("color_profile")) {
        Deko3d::SetDisplayColorProfile(Deko3d::ParseDisplayColorProfile(*profile));
    } else if (const char* envProfile = std::getenv("SM3DL_COLOR_PROFILE");
               envProfile != nullptr && *envProfile != '\0') {
        Deko3d::SetDisplayColorProfile(Deko3d::ParseDisplayColorProfile(envProfile));
    }
    if (const auto screenScale = ReadConfigFirstLine("screen_scale")) {
        Deko3d::SetDisplayScreenScalePercent(Deko3d::ParseDisplayScreenScalePercent(*screenScale));
    } else if (const char* envScreenScale = std::getenv("SM3DL_SCREEN_SCALE");
               envScreenScale != nullptr && *envScreenScale != '\0') {
        Deko3d::SetDisplayScreenScalePercent(Deko3d::ParseDisplayScreenScalePercent(envScreenScale));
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
        const auto initRemaster = PicaAbCycle::CurrentRemasterSwitches(mGrade, mSharpen, mBloom, mAo);
        const bool initDepthSampling =
            (initRemaster.Ao && (mPostTuning.Ao > 0.0F || mPostTuning.AoShine > 0.0F)) ||
            (initRemaster.Sharpen && mPostTuning.CasFarFade > 0.0F && mPostTuning.SharpenStrength > 0.0F &&
             mPostTuning.AoDepthMode <= 1U);
        const uint8_t initMsaaSamples =
            Deko3d::ResolveDeko3dMsaaSamples(mMsaaConfigMode, docked, initDepthSampling);
        (void)mTargets.SetDepthSamplingEnabled(initDepthSampling);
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
#if defined(SM3DL_HAS_BLOOM_ADAPT_VS_HOIST)
    mScanoutBloomDownVertex =
        mShaders.Embedded(kScanoutBloomDownVertexKey, std::span<const uint8_t>(kScanoutBloomDownVertexDksh));
    mScanoutBloomDownMsaaVertex = mShaders.Embedded(
        kScanoutBloomDownMsaaVertexKey, std::span<const uint8_t>(kScanoutBloomDownMsaaVertexDksh));
#else
    mScanoutBloomDownVertex = mScanoutVertex;
    mScanoutBloomDownMsaaVertex = mScanoutVertex;
#endif
    mScanoutBloomDownFragment =
        mShaders.Embedded(kScanoutBloomDownFragmentKey, std::span<const uint8_t>(kScanoutBloomDownFragmentDksh));
    mScanoutBloomDownMsaaFragment = mShaders.Embedded(
        kScanoutBloomDownMsaaFragmentKey, std::span<const uint8_t>(kScanoutBloomDownMsaaFragmentDksh));
    mScanoutBloomBlurFragment =
        mShaders.Embedded(kScanoutBloomBlurFragmentKey, std::span<const uint8_t>(kScanoutBloomBlurFragmentDksh));
    mScanoutXbrzFreescaleFragment = mShaders.Embedded(
        kScanoutXbrzFreescaleFragmentKey, std::span<const uint8_t>(kScanoutXbrzFreescaleFragmentDksh));
    mScanoutDepthResolveFragment = mShaders.Embedded(
        kScanoutDepthResolveFragmentKey, std::span<const uint8_t>(kScanoutDepthResolveFragmentDksh));
    mScanoutColorResolveFragment = mShaders.Embedded(
        kScanoutColorResolveFragmentKey, std::span<const uint8_t>(kScanoutColorResolveFragmentDksh));
#if defined(SM3DL_HAS_DIRECT_COPY_MSAA)
    mScanoutDirectCopyMsaaFragment = mShaders.Embedded(
        kScanoutDirectCopyMsaaFragmentKey, std::span<const uint8_t>(kScanoutDirectCopyMsaaFragmentDksh));
#endif
    mScanoutAoMsaaFragment = mShaders.Embedded(
        kScanoutAoMsaaFragmentKey, std::span<const uint8_t>(kScanoutAoMsaaFragmentDksh));
    mScanoutPostMsaaFragment = mShaders.Embedded(
        kScanoutPostMsaaFragmentKey, std::span<const uint8_t>(kScanoutPostMsaaFragmentDksh));
    mScanoutPostMsaaLeanFragment = mShaders.Embedded(
        kScanoutPostMsaaLeanFragmentKey, std::span<const uint8_t>(kScanoutPostMsaaLeanFragmentDksh));
#if defined(SM3DL_HAS_MSAA_POST_FAST_NOGI_VIB)
    mScanoutPostMsaaFastNoGiVibFragment = mShaders.Embedded(
        kScanoutPostMsaaFastNoGiVibFragmentKey,
        std::span<const uint8_t>(kScanoutPostMsaaFastNoGiVibFragmentDksh));
#endif
    mScanoutResolveGradeMsaaFragment = mShaders.Embedded(
        kScanoutResolveGradeMsaaFragmentKey, std::span<const uint8_t>(kScanoutResolveGradeMsaaFragmentDksh));
    mScanoutSmaaEdgeFragment = mShaders.Embedded(
        kScanoutSmaaEdgeFragmentKey, std::span<const uint8_t>(kScanoutSmaaEdgeFragmentDksh));
    mScanoutSmaaWeightFragment = mShaders.Embedded(
        kScanoutSmaaWeightFragmentKey, std::span<const uint8_t>(kScanoutSmaaWeightFragmentDksh));
    mScanoutSmaaBlendFragment = mShaders.Embedded(
        kScanoutSmaaBlendFragmentKey, std::span<const uint8_t>(kScanoutSmaaBlendFragmentDksh));
    mScanoutPostSmaaFragment = mShaders.Embedded(
        kScanoutPostSmaaFragmentKey, std::span<const uint8_t>(kScanoutPostSmaaFragmentDksh));
    const DkShader* artUpscaleFrag = mShaders.Embedded(
        kScanoutArtUpscaleFragmentKey, std::span<const uint8_t>(kScanoutArtUpscaleFragmentDksh));
    mScanoutPostSmaaLeanFragment = mShaders.Embedded(
        kScanoutPostSmaaLeanFragmentKey, std::span<const uint8_t>(kScanoutPostSmaaLeanFragmentDksh));
#if defined(SM3DL_HAS_FUSED_SMAA_POST_PERMUTATIONS)
    mScanoutPostSmaaFastGi1Fragment = mShaders.Embedded(
        kScanoutPostSmaaFastGi1FragmentKey, std::span<const uint8_t>(kScanoutPostSmaaFastGi1FragmentDksh));
    mScanoutPostSmaaFastGi2Fragment = mShaders.Embedded(
        kScanoutPostSmaaFastGi2FragmentKey, std::span<const uint8_t>(kScanoutPostSmaaFastGi2FragmentDksh));
    mScanoutPostSmaaFastNoGiFragment = mShaders.Embedded(
        kScanoutPostSmaaFastNoGiFragmentKey, std::span<const uint8_t>(kScanoutPostSmaaFastNoGiFragmentDksh));
    mScanoutPostSmaaNoAoFragment = mShaders.Embedded(
        kScanoutPostSmaaNoAoFragmentKey, std::span<const uint8_t>(kScanoutPostSmaaNoAoFragmentDksh));
#if defined(SM3DL_HAS_FUSED_SMAA_POST_VIB_ONLY)
    (void)mShaders.Embedded(
        kScanoutPostSmaaFastGi1VibFragmentKey, std::span<const uint8_t>(kScanoutPostSmaaFastGi1VibFragmentDksh));
#endif
#endif
    {
        const bool normquatGsPresent = ConfigFilePresent("deko3d_normquat_gs") &&
                                       std::ifstream(SwitchPath("config/deko3d_normquat_gs")).good();
        const auto normquatGsLine = normquatGsPresent ? ReadConfigFirstLine("deko3d_normquat_gs") : std::nullopt;
        mNormquatGsMode = Deko3d::ParseDeko3dNormquatGsConfig(
            normquatGsPresent,
            normquatGsLine.has_value() ? std::string_view(*normquatGsLine) : std::string_view{});
    }
    mPicaNormquatAlignGeometry = mShaders.Embedded(
        kPicaNormquatAlignGeometryKey, std::span<const uint8_t>(kPicaNormquatAlignGeometryDksh));
    Deko3d::Log("pica: normquat_gs mode=%s ready=%d",
                Deko3d::Deko3dNormquatGsModeName(mNormquatGsMode),
                mPicaNormquatAlignGeometry != nullptr ? 1 : 0);
    {
        // An empty file opts in too (ReadConfigFirstLine gives nothing for it).
        const bool cutoutPresent = ConfigFilePresent("deko3d_cutout_prepass") &&
                                   std::ifstream(SwitchPath("config/deko3d_cutout_prepass")).good();
        const auto cutoutLine = cutoutPresent ? ReadConfigFirstLine("deko3d_cutout_prepass") : std::nullopt;
        mCutoutPrepass = Deko3d::ResolveDeko3dCutoutPrepass(
            cutoutPresent, cutoutLine.has_value() ? std::string_view(*cutoutLine) : std::string_view{});
    }
    SetDeko3dCutoutPrepassActive(mCutoutPrepass);
    Deko3d::Log("pica: cutout_prepass=%s", mCutoutPrepass ? "on" : "off");
    {
        const bool indexReusePresent = ConfigFilePresent("deko3d_index_base_reuse") &&
                                       std::ifstream(SwitchPath("config/deko3d_index_base_reuse")).good();
        const auto indexReuseLine =
            indexReusePresent ? ReadConfigFirstLine("deko3d_index_base_reuse") : std::nullopt;
        mIndexBaseReuse = Deko3d::ResolveDeko3dIndexBaseReuse(
            indexReusePresent,
            indexReuseLine.has_value() ? std::string_view(*indexReuseLine) : std::string_view{});
        Deko3d::Log("pica: index_base_reuse=%s", mIndexBaseReuse ? "on" : "off");
    }
    {
        const bool foldPresent = ConfigFilePresent("deko3d_depth_bias_fold") &&
                                 std::ifstream(SwitchPath("config/deko3d_depth_bias_fold")).good();
        const auto foldLine = foldPresent ? ReadConfigFirstLine("deko3d_depth_bias_fold") : std::nullopt;
        mDepthBiasFoldMode = Deko3d::ParseDeko3dDepthBiasFoldConfig(
            foldPresent, foldLine.has_value() ? std::string_view(*foldLine) : std::string_view{});
        Renderer3ds::SetPicaDepthBiasFoldMode(mDepthBiasFoldMode);
        const bool scalePresent = ConfigFilePresent("deko3d_depth_bias_scale") &&
                                  std::ifstream(SwitchPath("config/deko3d_depth_bias_scale")).good();
        const auto scaleLine = scalePresent ? ReadConfigFirstLine("deko3d_depth_bias_scale") : std::nullopt;
        mDepthBiasScale = Deko3d::ParseDeko3dDepthBiasScaleConfig(
            scalePresent, scaleLine.has_value() ? std::string_view(*scaleLine) : std::string_view{});
        Deko3d::Log("pica: depth_bias_fold=%u scale=%.4f",
                    static_cast<unsigned>(mDepthBiasFoldMode), static_cast<double>(mDepthBiasScale));
    }
    {
        const bool flipRoSkipPresent = ConfigFilePresent("deko3d_zcull_flip_ro_skip") &&
                                       std::ifstream(SwitchPath("config/deko3d_zcull_flip_ro_skip")).good();
        const auto flipRoSkipLine =
            flipRoSkipPresent ? ReadConfigFirstLine("deko3d_zcull_flip_ro_skip") : std::nullopt;
        mZcullFlipRoSkip = Deko3d::ResolveDeko3dCutoutPrepass(
            flipRoSkipPresent,
            flipRoSkipLine.has_value() ? std::string_view(*flipRoSkipLine) : std::string_view{});
        Deko3d::Log("pica: zcull_flip_ro_skip=%s", mZcullFlipRoSkip ? "on" : "off");
    }
    {
        const bool calibPresent = ConfigFilePresent("deko3d_depth_bias_calib") &&
                                  std::ifstream(SwitchPath("config/deko3d_depth_bias_calib")).good();
        const auto calibLine = calibPresent ? ReadConfigFirstLine("deko3d_depth_bias_calib") : std::nullopt;
        if (Deko3d::ResolveDeko3dCutoutPrepass(
                calibPresent, calibLine.has_value() ? std::string_view(*calibLine) : std::string_view{})) {
            RunDepthBiasCalibrationProbe();
        }
    }
#ifdef __SWITCH__
    {
        const bool zcullCalibPresent = ConfigFilePresent("deko3d_zcull_flip_calib") &&
                                       std::ifstream(SwitchPath("config/deko3d_zcull_flip_calib")).good();
        const auto zcullCalibLine =
            zcullCalibPresent ? ReadConfigFirstLine("deko3d_zcull_flip_calib") : std::nullopt;
        if (Deko3d::ResolveDeko3dCutoutPrepass(
                zcullCalibPresent,
                zcullCalibLine.has_value() ? std::string_view(*zcullCalibLine) : std::string_view{})) {
            RunZcullFlipCalibrationProbe();
        }
    }
#endif
    {
        const bool stripProbePresent = ConfigFilePresent("deko3d_strip_copy_probe") &&
                                       std::ifstream(SwitchPath("config/deko3d_strip_copy_probe")).good();
        const auto stripProbeLine =
            stripProbePresent ? ReadConfigFirstLine("deko3d_strip_copy_probe") : std::nullopt;
        if (Deko3d::ResolveDeko3dCutoutPrepass(
                stripProbePresent,
                stripProbeLine.has_value() ? std::string_view(*stripProbeLine) : std::string_view{})) {
            RunStripCopyHardwareProbe();
        }
    }
    gLeanSmaaPostPasses.store(0U, std::memory_order_relaxed);
    const bool scaleForceReady = mScanoutVertex != nullptr && mScanoutXbrzFreescaleFragment != nullptr;
    mResources.SetGpuScaleForceShadersReady(scaleForceReady);
    Deko3d::Log("pica: remaster bloom %s, configured %d; half-res ao %s, configured %d; gpu xbrz %s (art_upscale %s)",
                (mScanoutBloomDownFragment != nullptr && mScanoutBloomBlurFragment != nullptr) ? "ready" : "MISSING",
                mBloom ? 1 : 0, mScanoutAoFragment != nullptr ? "ready" : "MISSING", mAo ? 1 : 0,
                scaleForceReady ? "ready" : "MISSING",
                artUpscaleFrag != nullptr ? "ready" : "MISSING");
    Deko3d::Log("pica: scanout shaders %s (fxaa %s, smaa %s, fused_smaa_post %s, lean_smaa_post %s, "
                "smaa_perms[gi1=%d gi2=%d nogi=%d noao=%d], lean_msaa_post %s, fast_msaa_nogi_vib %s, resolve_grade_msaa %s, post_aa %s; "
                "post grade %s, configured %d), cull invert %d, flip y %d, lean %d",
                mScanoutVertex != nullptr && mScanoutFragment != nullptr ? "ready" : "MISSING",
                mScanoutFxaaFragment != nullptr ? "ready" : "MISSING",
                SmaaShadersReady() ? "ready" : "MISSING",
                FusedSmaaPostShadersReady() ? "ready" : "MISSING",
                mScanoutPostSmaaLeanFragment != nullptr ? "ready" : "MISSING",
                mScanoutPostSmaaFastGi1Fragment != nullptr ? 1 : 0,
                mScanoutPostSmaaFastGi2Fragment != nullptr ? 1 : 0,
                mScanoutPostSmaaFastNoGiFragment != nullptr ? 1 : 0,
                mScanoutPostSmaaNoAoFragment != nullptr ? 1 : 0,
                mScanoutPostMsaaLeanFragment != nullptr ? "ready" : "MISSING",
                mScanoutPostMsaaFastNoGiVibFragment != nullptr ? "ready" : "MISSING",
                mScanoutResolveGradeMsaaFragment != nullptr ? "ready" : "MISSING",
                mPostAaMode == Deko3d::kDeko3dPostAaModeSmaa
                    ? "smaa"
                    : (mPostAaMode == Deko3d::kDeko3dPostAaModeFxaa ? "fxaa" : "off"),
                mScanoutPostFragment != nullptr ? "ready" : "MISSING", mGrade ? 1 : 0,
                mCullInvert ? 1 : 0, mFlipY ? 1 : 0, mPicaLean ? 1 : 0);
}

void GfxRenderingAPIDeko3d::BindMultisampleMode(uint8_t samples, bool alphaToCoverage) {
    const uint8_t normalized = (samples == 8U || samples == 4U || samples == 2U) ? samples : 1U;
    const bool effectiveA2c = normalized > 1U && alphaToCoverage;
    if (mDrawState.MultisampleValid && mDrawState.MultisampleSamples == normalized &&
        mDrawState.MultisampleAlphaToCoverage == effectiveA2c) {
        return;
    }
    const DkMultisampleState ms = Deko3d::MakeDkMultisampleState(normalized, effectiveA2c);
    dkCmdBufBindMultisampleState(mDevice.Cmd(), &ms);
    mDrawState.MultisampleValid = true;
    mDrawState.MultisampleSamples = normalized;
    mDrawState.MultisampleAlphaToCoverage = effectiveA2c;
}

void GfxRenderingAPIDeko3d::FormatDiagnosticSnapshot(void* user, char* outBuf, size_t outBufSize) {
    if (outBuf == nullptr || outBufSize == 0U) {
        return;
    }
    const auto* self = static_cast<const GfxRenderingAPIDeko3d*>(user);
    if (self == nullptr) {
        outBuf[0] = '\0';
        return;
    }
    const auto* target = static_cast<const Deko3d::PicaTarget*>(self->mBoundTarget);
    const auto* depth = static_cast<const Deko3d::PicaDepthTarget*>(self->mBoundDepth);
    std::snprintf(
        outBuf, outBufSize,
        "target=%ux%u(alloc=%ux%u,msaa=%u,active=%d,dirty=%d,cbc=%d) depth=%ux%u(msaa=%u,cbc=%d) "
        "bound_msaa=%d/%d cfg_msaa=%u depth_samp=%d lean_smaa_post=%llu calls(d=%llu f=%llu t=%llu) issued=%llu",
        target != nullptr ? target->Extent.Width : 0U, target != nullptr ? target->Extent.Height : 0U,
        target != nullptr ? target->Alloc.Width : 0U, target != nullptr ? target->Alloc.Height : 0U,
        target != nullptr ? static_cast<unsigned>(target->MsaaSamples) : 0U,
        (target != nullptr && target->MsaaActive) ? 1 : 0,
        (target != nullptr && target->MsaaColorDirty) ? 1 : 0,
        (target != nullptr && target->HwCompressed) ? 1 : 0,
        depth != nullptr ? depth->Alloc.Width : 0U, depth != nullptr ? depth->Alloc.Height : 0U,
        depth != nullptr ? static_cast<unsigned>(depth->MsaaSamples) : 0U,
        (depth != nullptr && (self->mBoundDepthIsMsaa ? depth->MsaaHwCompressed : depth->HwCompressed)) ? 1 : 0,
        self->mBoundTargetIsMsaa ? 1 : 0, self->mBoundDepthIsMsaa ? 1 : 0,
        static_cast<unsigned>(self->mTargets.MsaaSamples()),
        self->mTargets.DepthSamplingEnabled() ? 1 : 0,
        static_cast<unsigned long long>(gLeanSmaaPostPasses.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(self->mCalls.Draws),
        static_cast<unsigned long long>(self->mCalls.Fills),
        static_cast<unsigned long long>(self->mCalls.Transfers),
        static_cast<unsigned long long>(self->mCounters.PicaDrawsIssued));
}

bool GfxRenderingAPIDeko3d::SeedPicaTargetMsaaFrom1xBackdrop(PicaTarget& target) {
    if (mScanoutVertex == nullptr || mScanoutFxaaFragment == nullptr ||
        target.MsaaSamples <= 1U || target.MsaaMemory == nullptr || target.Memory == nullptr) {
        return false;
    }
    const uint32_t allocW = target.Alloc.Width;
    const uint32_t allocH = target.Alloc.Height;
    const uint32_t width =
        std::min(target.Extent.Width > 0U ? target.Extent.Width : allocW, allocW);
    const uint32_t height =
        std::min(target.Extent.Height > 0U ? target.Extent.Height : allocH, allocH);
    if (allocW == 0U || allocH == 0U || width == 0U || height == 0U) {
        return false;
    }
    const uint32_t colorSlot = mTargets.EnsureColorSlot(target);
    if (colorSlot >= PicaResources::kMaxImages) {
        return false;
    }
    const StreamSpan params = mDevice.Stream(DK_UNIFORM_BUF_ALIGNMENT, DK_UNIFORM_BUF_ALIGNMENT);
    if (params.Cpu == nullptr) {
        return false;
    }
    const PicaScanoutUvParams uvParams = BuildPicaMsaaSeedUvParams(
        width, height, allocW, allocH, Deko3d::ClipYSwizzleNegates(mFlipY));
    std::memcpy(params.Cpu, &uvParams, sizeof(uvParams));

    DkCmdBuf cmd = mDevice.Cmd();
    // Order prior 1x 3D ROP backdrop writes before TEX samples ColorView;
    // also flush descriptors/code if EnsureColorSlot wrote a fresh image slot.
    const Deko3d::PicaPostFxBarrierPlan preSeed =
        Deko3d::PlanPicaPostFxBarrier(mResources.TakeDescriptorWritten(), mShaders.TakeCodeWritten());
    if (preSeed.EmitPreWfi) {
        dkCmdBufBarrier(cmd, DkBarrier_Full, 0U);
    }
    dkCmdBufBarrier(cmd, static_cast<DkBarrier>(preSeed.Mode), preSeed.Flags);
    mDevice.ClearRenderTargetDirty();
    mDevice.ClearCompressedTargetDirty();

    BindMultisampleMode(target.MsaaSamples);
    const DkImageView* colors[] = {&target.ColorMsaaView};
    dkCmdBufBindRenderTargets(cmd, colors, 1, nullptr);
    const DkScissor scissor = {0U, 0U, width, height};
    dkCmdBufSetScissors(cmd, 0, &scissor, 1);
    ApplyDkViewport(cmd, 0.0F, 0.0F, static_cast<float>(width), static_cast<float>(height));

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

    UnbindPicaGeometryShaderIfActive(cmd);
    const DkShader* shaders[] = {mScanoutVertex, mScanoutFxaaFragment};
    dkCmdBufBindShaders(cmd, DkStageFlag_Vertex | DkStageFlag_Fragment, shaders, 2);
    dkCmdBufBindUniformBuffer(cmd, DkStage_Fragment, 0, params.Gpu, DK_UNIFORM_BUF_ALIGNMENT);
    dkCmdBufBindTexture(cmd, DkStage_Fragment, 0, dkMakeTextureHandle(colorSlot, mNearestClampSampler));
    dkCmdBufDraw(cmd, DkPrimitive_Triangles, 3, 1, 0, 0);
    mDevice.NoteRenderTargetWrite();
    if (target.HwCompressed) {
        mDevice.NoteCompressedTargetWrite();
    }
    mDevice.Checkpoint("msaa.seed", width, height);

    const bool swizzleSet = mDrawState.ViewportSwizzleSet;
    mBoundTarget = nullptr;
    mBoundDepth = nullptr;
    mBoundTargetIsMsaa = false;
    mBoundDepthIsMsaa = false;
    mDrawState.Reset();
    mDrawState.ViewportSwizzleSet = swizzleSet;
    return true;
}

void GfxRenderingAPIDeko3d::ActivatePicaTargetMsaa(PicaTarget& target, PicaDepthTarget* depth) {
    if (target.MsaaSamples <= 1U || target.MsaaMemory == nullptr || target.MsaaActive) {
        return;
    }
    target.MsaaPendingActivation = false;
    target.MsaaActive = true;
    target.MsaaDrawnBoundsValid = false;
    if (target.MsaaPendingColorClear) {
        FlushPicaInvalidations();
        MarkDrawRun();
        DkCmdBuf cmd = mDevice.Cmd();
        BindMultisampleMode(target.MsaaSamples);
        const bool pairDepth =
            depth != nullptr && depth->MsaaSamples == target.MsaaSamples && depth->MsaaMemory != nullptr &&
            depth->PendingMsaaClear;
        const DkImageView* msaaColors[] = {&target.ColorMsaaView};
        dkCmdBufBindRenderTargets(cmd, msaaColors, 1, pairDepth ? &depth->DepthMsaaView : nullptr);
        const Deko3d::PicaRect clearRect = Deko3d::PlanPicaColorClearRect(
            target.HwCompressed, target.Extent.Width, target.Extent.Height, target.Alloc.Width, target.Alloc.Height);
        const DkScissor colorScissor = {static_cast<uint32_t>(clearRect.X), static_cast<uint32_t>(clearRect.Y),
                                        static_cast<uint32_t>(clearRect.Width), static_cast<uint32_t>(clearRect.Height)};
        dkCmdBufSetScissors(cmd, 0, &colorScissor, 1);
        mDrawState.ScissorValid = false;
        dkCmdBufClearColorFloat(cmd, 0, DkColorMask_RGBA, target.MsaaPendingColorClearRgba[0],
                                target.MsaaPendingColorClearRgba[1], target.MsaaPendingColorClearRgba[2],
                                target.MsaaPendingColorClearRgba[3]);
        mDevice.NoteRenderTargetWrite();
        if (target.HwCompressed) {
            mDevice.NoteCompressedTargetWrite();
        }
        target.MsaaPendingColorClear = false;
        target.Pending1xColorClear = false;
        target.MsaaHas1xBackdrop = false;
        target.MsaaColorDirty = true;
        target.ColorClearValid = true;
        target.ColorClearRgba = target.MsaaPendingColorClearRgba;
        target.ColorClearWidth = static_cast<uint32_t>(clearRect.Width);
        target.ColorClearHeight = static_cast<uint32_t>(clearRect.Height);
        if (pairDepth) {
            const Deko3d::PicaRect depthRect = Deko3d::PlanPicaDepthClearRect(
                depth->Alloc.Width, depth->Alloc.Height, depth->ActiveWidth, depth->ActiveHeight,
                depth->MsaaHwCompressed, mDevice.ZcullEnabled());
            if (depthRect.X != clearRect.X || depthRect.Y != clearRect.Y ||
                depthRect.Width != clearRect.Width || depthRect.Height != clearRect.Height) {
                const DkScissor depthScissor = {static_cast<uint32_t>(depthRect.X), static_cast<uint32_t>(depthRect.Y),
                                                static_cast<uint32_t>(depthRect.Width),
                                                static_cast<uint32_t>(depthRect.Height)};
                dkCmdBufSetScissors(cmd, 0, &depthScissor, 1);
            }
            dkCmdBufClearDepthStencil(cmd, true, depth->PendingMsaaClearDepth, depth->PendingMsaaClearStencilMask,
                                      depth->PendingMsaaClearStencil);
            const bool depthFullAlloc =
                depthRect.X == 0 && depthRect.Y == 0 &&
                static_cast<uint32_t>(depthRect.Width) == depth->Alloc.Width &&
                static_cast<uint32_t>(depthRect.Height) == depth->Alloc.Height;
            if (mZcullTracker.OnDepthClear(mDevice.ZcullEnabled(), depth->MsaaImageId, true, depthFullAlloc,
                                           depth->PendingMsaaClearDepth)) {
                dkCmdBufBarrier(cmd, DkBarrier_None, DkInvalidateFlags_Zcull);
                mCounters.PicaZcull.NoteClearBarrier();
            }
            if (depth->MsaaHwCompressed) {
                mDevice.NoteCompressedTargetWrite();
            }
            depth->PendingMsaaClear = false;
            depth->MsaaAuthoritative = true;
            depth->DepthClearValid = true;
            depth->DepthClearDepth = depth->PendingMsaaClearDepth;
            depth->DepthClearStencilMask = depth->PendingMsaaClearStencilMask;
            depth->DepthClearStencil = depth->PendingMsaaClearStencil;
            if ((depth->PendingMsaaClearStencilMask & Deko3d::kPicaCutoutStencilTagBit) != 0U) {
                depth->StencilHighBitClean =
                    (depth->PendingMsaaClearStencil & Deko3d::kPicaCutoutStencilTagBit) == 0U;
            }
            depth->DepthClearWidth = static_cast<uint32_t>(depthRect.Width);
            depth->DepthClearHeight = static_cast<uint32_t>(depthRect.Height);
        }
        mBoundTarget = &target;
        mBoundDepth = pairDepth ? depth : nullptr;
        mBoundTargetIsMsaa = true;
        mBoundDepthIsMsaa = pairDepth;
        mDevice.Mark(Deko3d::Device::GpuMark::Fill);
    } else if (target.MsaaHas1xBackdrop) {
        MarkDrawRun();
        (void)SeedPicaTargetMsaaFrom1xBackdrop(target);
        target.MsaaHas1xBackdrop = false;
        target.MsaaColorDirty = true;
    }
}

bool GfxRenderingAPIDeko3d::ReenterPicaTargetMsaaFrom1x(PicaTarget& target) {
    if (target.MsaaSamples <= 1U || target.MsaaMemory == nullptr || target.MsaaActive) {
        return target.MsaaActive;
    }
    MarkDrawRun();
    if (!SeedPicaTargetMsaaFrom1xBackdrop(target)) {
        return false;
    }
    target.MsaaActive = true;
    target.MsaaPendingActivation = false;
    target.MsaaColorDirty = true;
    target.Pending1xColorClear = false;
    target.MsaaPendingColorClear = false;
    target.MsaaHas1xBackdrop = false;
    target.MsaaDrawnBoundsValid = false;
    target.Saw1xColorDrawSinceMsaaExit = false;
    target.ColorClearValid = false;
    ++mCounters.PicaMsaaReenters;
    return true;
}

bool GfxRenderingAPIDeko3d::ResolvePicaColorMsaaSubRect(PicaTarget& target, uint32_t resolveW, uint32_t resolveH,
                                                         bool foldZcull) {
    if (mScanoutVertex == nullptr || mScanoutColorResolveFragment == nullptr || target.MsaaSamples <= 1U ||
        target.MsaaMemory == nullptr || target.Memory == nullptr || resolveW == 0U || resolveH == 0U) {
        return false;
    }
    const uint32_t msaaSlot = mTargets.EnsureColorMsaaSampleSlot(target);
    if (msaaSlot >= PicaResources::kMaxImages) {
        return false;
    }
    const StreamSpan params = mDevice.Stream(DK_UNIFORM_BUF_ALIGNMENT, DK_UNIFORM_BUF_ALIGNMENT);
    if (params.Cpu == nullptr) {
        return false;
    }
    const std::array<float, 4> resolveParams{static_cast<float>(target.MsaaSamples), 0.0F, 0.0F, 0.0F};
    std::memcpy(params.Cpu, resolveParams.data(), sizeof(resolveParams));

    DkCmdBuf cmd = mDevice.Cmd();
    const Deko3d::PicaPostFxBarrierPlan preResolve =
        Deko3d::PlanPicaPostFxBarrier(mResources.TakeDescriptorWritten(), mShaders.TakeCodeWritten());
    if (preResolve.EmitPreWfi) {
        dkCmdBufBarrier(cmd, DkBarrier_Full, 0U);
    }
    dkCmdBufBarrier(cmd, static_cast<DkBarrier>(preResolve.Mode), preResolve.Flags);
    mDevice.ClearRenderTargetDirty();
    mDevice.ClearCompressedTargetDirty();

    BindMultisampleMode(1U);
    const DkImageView* colors[] = {&target.ColorView};
    dkCmdBufBindRenderTargets(cmd, colors, 1, nullptr);
    const DkScissor whole = {0U, 0U, resolveW, resolveH};
    dkCmdBufSetScissors(cmd, 0, &whole, 1);
    ApplyDkViewport(cmd, 0.0F, 0.0F, static_cast<float>(resolveW), static_cast<float>(resolveH));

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

    UnbindPicaGeometryShaderIfActive(cmd);
    const DkShader* shaders[] = {mScanoutVertex, mScanoutColorResolveFragment};
    dkCmdBufBindShaders(cmd, DkStageFlag_Vertex | DkStageFlag_Fragment, shaders, 2);
    dkCmdBufBindUniformBuffer(cmd, DkStage_Fragment, 0, params.Gpu, DK_UNIFORM_BUF_ALIGNMENT);
    dkCmdBufBindTexture(cmd, DkStage_Fragment, 0, dkMakeTextureHandle(msaaSlot, mNearestClampSampler));
    dkCmdBufDraw(cmd, DkPrimitive_Triangles, 3, 1, 0, 0);
    mDevice.NoteRenderTargetWrite();
    if (target.HwCompressed) {
        mDevice.NoteCompressedTargetWrite();
    }

    dkCmdBufBarrier(cmd, DkBarrier_Full,
                    DkInvalidateFlags_Image | (foldZcull ? DkInvalidateFlags_Zcull : 0U));
    mDevice.ClearRenderTargetDirty();
    mDevice.ClearCompressedTargetDirty();
    target.MsaaColorDirty = false;
    target.Pending1xColorClear = false;
    mTargets.NoteMsaaResolve();
    mDevice.Checkpoint("msaa.resolve.subrect", resolveW, resolveH);

    const bool swizzleSet = mDrawState.ViewportSwizzleSet;
    mBoundTarget = nullptr;
    mBoundDepth = nullptr;
    mBoundTargetIsMsaa = false;
    mBoundDepthIsMsaa = false;
    mDrawState.Reset();
    mDrawState.ViewportSwizzleSet = swizzleSet;
    return true;
}

bool GfxRenderingAPIDeko3d::ResolvePicaTargetMsaaIfDirty(PicaTarget& target, bool exitMsaa, bool fullExtent) {
    bool resolved = false;
    bool rebound = false;
    const bool foldZcull =
        exitMsaa && mDevice.ZcullEnabled() &&
        (mZcullTracker.PendingInvalidate || !mZcullTracker.CleanSinceInvalidate);
    if (target.MsaaColorDirty || target.Pending1xColorClear) {
        MarkDrawRun();
        const uint32_t resolveW = fullExtent ? target.Alloc.Width
                                             : std::min(target.Extent.Width > 0U ? target.Extent.Width : target.Alloc.Width,
                                                        target.Alloc.Width);
        const uint32_t resolveH = fullExtent ? target.Alloc.Height
                                             : std::min(target.Extent.Height > 0U ? target.Extent.Height : target.Alloc.Height,
                                                        target.Alloc.Height);
        if (target.MsaaColorDirty &&
            Deko3d::ShouldUseSubRectShaderMsaaResolve(resolveW, resolveH, target.Alloc.Width, target.Alloc.Height,
                                                      target.MsaaSamples) &&
            ResolvePicaColorMsaaSubRect(target, resolveW, resolveH, foldZcull)) {
            resolved = true;
        } else {
            resolved = mTargets.ResolveMsaaIfDirty(target, fullExtent, &rebound, foldZcull);
        }
        if (resolved && foldZcull) {
            mZcullTracker.OnDepthResolveOrExternalWrite(/*alreadyInvalidatedByBarrier=*/true);
        }
    }
    if (rebound) {
        mBoundTarget = nullptr;
        mBoundDepth = nullptr;
        mBoundTargetIsMsaa = false;
        mBoundDepthIsMsaa = false;
        mDrawState.MultisampleValid = false;
        mDrawState.ScissorValid = false;
    }
    if (exitMsaa) {
        if (target.MsaaActive) {
            target.MsaaActive = false;
            target.Saw1xColorDrawSinceMsaaExit = false;
            target.ColorClearValid = false;
            if (mBoundTarget == &target && mBoundTargetIsMsaa) {
                mBoundTarget = nullptr;
                mBoundDepth = nullptr;
                mBoundTargetIsMsaa = false;
                mBoundDepthIsMsaa = false;
            }
        }
        target.MsaaPendingActivation = false;
        target.MsaaPendingColorClear = false;
        target.MsaaHas1xBackdrop = false;
    }
    return resolved;
}

void GfxRenderingAPIDeko3d::BindPicaTarget(PicaTarget& target, PicaDepthTarget* depth, bool alphaToCoverage) {
    const bool wantMsaa =
        target.MsaaActive && target.MsaaSamples > 1U && target.MsaaMemory != nullptr &&
        (depth == nullptr || (depth->MsaaSamples == target.MsaaSamples && depth->MsaaMemory != nullptr));
    if (!wantMsaa && target.MsaaActive && target.MsaaColorDirty) {
        // Defensive coherence guard: if a paired depth target lacks MSAA
        // backing (e.g. OOM fallback), resolve ColorMsaa -> 1x Color before
        // binding 1x ColorView so subsequent draws do not get clobbered.
        (void)ResolvePicaTargetMsaaIfDirty(target, /*exitMsaa=*/true);
    }
    const uint8_t samples = wantMsaa ? target.MsaaSamples : 1U;
    if (!wantMsaa && target.Pending1xColorClear) {
        // Materialize deferred 1x colour clear before a 1x draw (2D UI or
        // <=320 lower-screen pass on a shared MSAA-capable target).
        const Deko3d::PicaRect clearRect = Deko3d::PlanPicaColorClearRect(
            target.HwCompressed, target.Extent.Width, target.Extent.Height, target.Alloc.Width, target.Alloc.Height);
        BindMultisampleMode(1U);
        DkCmdBuf cmd = mDevice.Cmd();
        const DkImageView* colors[] = {&target.ColorView};
        dkCmdBufBindRenderTargets(cmd, colors, 1, nullptr);
        const DkScissor clearScissor = {static_cast<uint32_t>(clearRect.X), static_cast<uint32_t>(clearRect.Y),
                                        static_cast<uint32_t>(clearRect.Width), static_cast<uint32_t>(clearRect.Height)};
        dkCmdBufSetScissors(cmd, 0, &clearScissor, 1);
        mDrawState.ScissorValid = false;
        dkCmdBufClearColorFloat(cmd, 0, DkColorMask_RGBA, target.Pending1xColorClearRgba[0],
                                target.Pending1xColorClearRgba[1], target.Pending1xColorClearRgba[2],
                                target.Pending1xColorClearRgba[3]);
        mDevice.NoteRenderTargetWrite();
        if (target.HwCompressed) {
            mDevice.NoteCompressedTargetWrite();
        }
        target.Pending1xColorClear = false;
        target.ColorClearValid = true;
        target.ColorClearRgba = target.Pending1xColorClearRgba;
        target.ColorClearWidth = static_cast<uint32_t>(clearRect.Width);
        target.ColorClearHeight = static_cast<uint32_t>(clearRect.Height);
        mBoundTarget = &target;
        mBoundDepth = nullptr;
        mBoundTargetIsMsaa = false;
        mBoundDepthIsMsaa = false;
    } else if (wantMsaa && target.MsaaPendingColorClear) {
        const Deko3d::PicaRect clearRect = Deko3d::PlanPicaColorClearRect(
            target.HwCompressed, target.Extent.Width, target.Extent.Height, target.Alloc.Width, target.Alloc.Height);
        BindMultisampleMode(samples);
        DkCmdBuf cmd = mDevice.Cmd();
        const DkImageView* colors[] = {&target.ColorMsaaView};
        dkCmdBufBindRenderTargets(cmd, colors, 1, nullptr);
        const DkScissor clearScissor = {static_cast<uint32_t>(clearRect.X), static_cast<uint32_t>(clearRect.Y),
                                        static_cast<uint32_t>(clearRect.Width), static_cast<uint32_t>(clearRect.Height)};
        dkCmdBufSetScissors(cmd, 0, &clearScissor, 1);
        mDrawState.ScissorValid = false;
        dkCmdBufClearColorFloat(cmd, 0, DkColorMask_RGBA, target.MsaaPendingColorClearRgba[0],
                                target.MsaaPendingColorClearRgba[1], target.MsaaPendingColorClearRgba[2],
                                target.MsaaPendingColorClearRgba[3]);
        mDevice.NoteRenderTargetWrite();
        if (target.HwCompressed) {
            mDevice.NoteCompressedTargetWrite();
        }
        target.MsaaPendingColorClear = false;
        target.Pending1xColorClear = false;
        target.MsaaHas1xBackdrop = false;
        target.MsaaColorDirty = true;
        target.ColorClearValid = true;
        target.ColorClearRgba = target.MsaaPendingColorClearRgba;
        target.ColorClearWidth = static_cast<uint32_t>(clearRect.Width);
        target.ColorClearHeight = static_cast<uint32_t>(clearRect.Height);
        mBoundTarget = &target;
        mBoundDepth = nullptr;
        mBoundTargetIsMsaa = true;
        mBoundDepthIsMsaa = false;
    }
    if (depth != nullptr) {
        MaterializePendingPicaDepthClear(*depth, wantMsaa);
        if (mBoundTarget == &target && mBoundDepth == depth && mBoundTargetIsMsaa == wantMsaa &&
            mBoundDepthIsMsaa == wantMsaa) {
            BindMultisampleMode(samples, alphaToCoverage);
            return;
        }
        BindMultisampleMode(samples, alphaToCoverage);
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
        BindMultisampleMode(samples, alphaToCoverage);
        return;
    }
    BindMultisampleMode(samples, alphaToCoverage);
    const DkImageView* colors[] = {wantMsaa ? &target.ColorMsaaView : &target.ColorView};
    dkCmdBufBindRenderTargets(mDevice.Cmd(), colors, 1, nullptr);
    mBoundTarget = &target;
    mBoundDepth = nullptr;
    mBoundTargetIsMsaa = wantMsaa;
    mBoundDepthIsMsaa = false;
}

void GfxRenderingAPIDeko3d::MaterializePendingPicaDepthClear(PicaDepthTarget& depth, bool wantMsaa) {
    if (wantMsaa && depth.PendingMsaaClear && depth.MsaaSamples > 1U && depth.MsaaMemory != nullptr) {
        depth.PendingMsaaClear = false;
        depth.MsaaAuthoritative = true;
        const Deko3d::PicaRect clearRect = Deko3d::PlanPicaDepthClearRect(
            depth.Alloc.Width, depth.Alloc.Height, depth.ActiveWidth, depth.ActiveHeight,
            depth.MsaaHwCompressed, mDevice.ZcullEnabled());
        BindMultisampleMode(depth.MsaaSamples);
        DkCmdBuf cmd = mDevice.Cmd();
        dkCmdBufBindRenderTargets(cmd, nullptr, 0, &depth.DepthMsaaView);
        const DkScissor clearScissor = {static_cast<uint32_t>(clearRect.X), static_cast<uint32_t>(clearRect.Y),
                                        static_cast<uint32_t>(clearRect.Width),
                                        static_cast<uint32_t>(clearRect.Height)};
        dkCmdBufSetScissors(cmd, 0, &clearScissor, 1);
        mDrawState.ScissorValid = false;
        dkCmdBufClearDepthStencil(cmd, true, depth.PendingMsaaClearDepth, depth.PendingMsaaClearStencilMask,
                                  depth.PendingMsaaClearStencil);
        const bool depthFullAlloc =
            clearRect.X == 0 && clearRect.Y == 0 &&
            static_cast<uint32_t>(clearRect.Width) == depth.Alloc.Width &&
            static_cast<uint32_t>(clearRect.Height) == depth.Alloc.Height;
        if (mZcullTracker.OnDepthClear(mDevice.ZcullEnabled(), depth.MsaaImageId, true, depthFullAlloc,
                                       depth.PendingMsaaClearDepth)) {
            dkCmdBufBarrier(cmd, DkBarrier_None, DkInvalidateFlags_Zcull);
            mCounters.PicaZcull.NoteClearBarrier();
        }
        mDevice.NoteRenderTargetWrite();
        if (depth.MsaaHwCompressed) {
            mDevice.NoteCompressedTargetWrite();
        }
        if ((depth.PendingMsaaClearStencilMask & Deko3d::kPicaCutoutStencilTagBit) != 0U) {
            depth.StencilHighBitClean =
                (depth.PendingMsaaClearStencil & Deko3d::kPicaCutoutStencilTagBit) == 0U;
        }
        depth.DepthClearWidth = static_cast<uint32_t>(clearRect.Width);
        depth.DepthClearHeight = static_cast<uint32_t>(clearRect.Height);
        mBoundTarget = nullptr;
        mBoundDepth = &depth;
        mBoundTargetIsMsaa = false;
        mBoundDepthIsMsaa = true;
    } else if (!wantMsaa && depth.Pending1xClear) {
        // Materialize deferred 1x depth clear when a 1x draw enables depth
        // testing/writing on this depth surface.
        depth.Pending1xClear = false;
        depth.MsaaAuthoritative = false;
        const Deko3d::PicaRect clearRect = Deko3d::PlanPicaDepthClearRect(
            depth.Alloc.Width, depth.Alloc.Height, depth.ActiveWidth, depth.ActiveHeight,
            depth.HwCompressed, mDevice.ZcullEnabled());
        BindMultisampleMode(1U);
        DkCmdBuf cmd = mDevice.Cmd();
        dkCmdBufBindRenderTargets(cmd, nullptr, 0, &depth.DepthView);
        const DkScissor clearScissor = {static_cast<uint32_t>(clearRect.X), static_cast<uint32_t>(clearRect.Y),
                                        static_cast<uint32_t>(clearRect.Width),
                                        static_cast<uint32_t>(clearRect.Height)};
        dkCmdBufSetScissors(cmd, 0, &clearScissor, 1);
        mDrawState.ScissorValid = false;
        dkCmdBufClearDepthStencil(cmd, true, depth.Pending1xClearDepth, depth.Pending1xClearStencilMask,
                                  depth.Pending1xClearStencil);
        const bool depthFullAlloc =
            clearRect.X == 0 && clearRect.Y == 0 &&
            static_cast<uint32_t>(clearRect.Width) == depth.Alloc.Width &&
            static_cast<uint32_t>(clearRect.Height) == depth.Alloc.Height;
        if (mZcullTracker.OnDepthClear(mDevice.ZcullEnabled(), depth.ImageId, false, depthFullAlloc,
                                       depth.Pending1xClearDepth)) {
            dkCmdBufBarrier(cmd, DkBarrier_None, DkInvalidateFlags_Zcull);
            mCounters.PicaZcull.NoteClearBarrier();
        }
        mDevice.NoteRenderTargetWrite();
        if (depth.HwCompressed) {
            mDevice.NoteCompressedTargetWrite();
        }
        if ((depth.Pending1xClearStencilMask & Deko3d::kPicaCutoutStencilTagBit) != 0U) {
            depth.StencilHighBitClean =
                (depth.Pending1xClearStencil & Deko3d::kPicaCutoutStencilTagBit) == 0U;
        }
        depth.DepthClearWidth = static_cast<uint32_t>(clearRect.Width);
        depth.DepthClearHeight = static_cast<uint32_t>(clearRect.Height);
        mBoundTarget = nullptr;
        mBoundDepth = &depth;
        mBoundTargetIsMsaa = false;
        mBoundDepthIsMsaa = false;
    }
}

void GfxRenderingAPIDeko3d::BindPicaDepthOnly(PicaDepthTarget& depth, bool useMsaa) {
    const bool wantMsaa = useMsaa && depth.MsaaSamples > 1U && depth.MsaaMemory != nullptr;
    const uint8_t samples = wantMsaa ? depth.MsaaSamples : 1U;
    if (Deko3d::CanSkipBindPicaDepthOnly(mBoundTarget == nullptr, mBoundDepth == &depth,
                                         mBoundDepthIsMsaa, wantMsaa)) {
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
    static_assert(Deko3d::kDekoInvalidateZcull == static_cast<uint32_t>(DkInvalidateFlags_Zcull));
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

// After a recorded draw: at the draws Deko3d::ShouldSubmitEarlyScenePart picks
// (part 1 at ~64 draws, and on heavy frames part 2 around the middle of the
// draws that are left) the commands so far go to the GPU
// (Device::SubmitScenePart). Everything a recorded draw reads
// was written before its commands (stream memory, descriptors and geometry
// in memory no earlier command of a frame in flight uses), which is what
// already lets the GPU run one frame behind the render thread.
void GfxRenderingAPIDeko3d::BeginScenePartFrame() {
    if (mPartFrame == mDevice.Frame()) [[likely]] {
        return;
    }
    mPartFrame = mDevice.Frame();
    mDrawsPreviousFrame = mDrawsThisFrame;
    mDrawsThisFrame = 0U;
    mDrawsSincePart = 0U;
    mShadedDrawsPreviousFrame = mShadedDrawsThisFrame;
    mShadedDrawsThisFrame = 0U;
    mShadedDrawsSincePart = 0U;
    mPart1DrawsSincePart = 0U;
    mPrepassDrawsThisFrame = 0U;
    mPartsSubmittedThisFrame = 0U;
    mAlignedPartSettled = false;
}

void GfxRenderingAPIDeko3d::MaybeSubmitScenePart(bool depthOnly, bool alphaZeroDrop) {
    BeginScenePartFrame();
    ++mDrawsThisFrame;
    ++mDrawsSincePart;
    const bool countSteady = Deko3d::EarlySubmitCountsDrawInSteadyState(depthOnly);
    const bool countPart1 = Deko3d::EarlySubmitCountsDrawForPart1(depthOnly, alphaZeroDrop);
    if (countSteady) {
        ++mShadedDrawsThisFrame;
        ++mShadedDrawsSincePart;
        if (countPart1) {
            ++mPart1DrawsSincePart;
        }
    } else {
        ++mPrepassDrawsThisFrame;
    }
    mDevice.NoteSceneDraws(mShadedDrawsThisFrame); // adaptive cap matches steady-state part 2 draws
    if (mPrepassDrawsThisFrame != 0U) {
        mDevice.NoteScenePrepass(true);
    }
    if (mDevice.SyncCheck()) {
        return; // the sync check submits after every operation itself
    }
    const uint32_t perPart = Deko3d::EarlySubmitPartDraws(mFrameEffectiveEarlySubmitDraws, mShadedDrawsPreviousFrame);
    const bool commandPressureHigh = Deko3d::IsEarlySubmitCommandPressureHigh(
        mDevice.CommandChunksSinceSubmit(), perPart, mDrawsSincePart);
    if (perPart == 0U && !commandPressureHigh) {
        return; // off, and below both command-chunk and emergency draw safety thresholds
    }
    if (!commandPressureHigh && !countSteady) {
        return; // never kick off mid-prepass on a depth-only draw
    }
    if (!commandPressureHigh && mPartsSubmittedThisFrame == 0U && !countPart1) {
        return; // alpha-zero-drop draws do not consume Part 1's initial kickoff budget
    }
    const uint32_t effectivePerPart =
        (!commandPressureHigh && mPartsSubmittedThisFrame == 0U)
            ? Deko3d::AdjustEarlySubmitPart1ForPrepass(perPart, mPrepassDrawsThisFrame)
            : perPart;
    const uint32_t evalDraws = commandPressureHigh ? mDrawsThisFrame : mShadedDrawsThisFrame;
    const uint32_t evalSince =
        commandPressureHigh
            ? mDrawsSincePart
            : (mPartsSubmittedThisFrame == 0U ? mPart1DrawsSincePart : mShadedDrawsSincePart);
    const uint32_t evalPrev = commandPressureHigh ? mDrawsPreviousFrame : mShadedDrawsPreviousFrame;
    if (!Deko3d::ShouldSubmitEarlyScenePart(effectivePerPart, evalDraws, evalSince, mPartsSubmittedThisFrame, evalPrev,
                                            commandPressureHigh, mFrameEarlySubmitParts.PostDrawMaxParts,
                                            mFrameEarlySubmitParts.BalancedSecondPart)) {
        return;
    }
    // The run of draws goes on after the part: its kind is kept.
    const uint32_t steadyMaxParts =
        std::max(Deko3d::kEarlySubmitMaxPartsPerFrame, mFrameEarlySubmitParts.PostDrawMaxParts);
    if (mDevice.SubmitScenePart(mDrawRunStencil ? Deko3d::Device::GpuMark::Stencil : Deko3d::Device::GpuMark::Draws,
                                commandPressureHigh, steadyMaxParts)) {
        mDrawsSincePart = 0U;
        mShadedDrawsSincePart = 0U;
        mPart1DrawsSincePart = 0U;
        ++mPartsSubmittedThisFrame;
    }
}

// Track 3 Wave D2a, "auto" and "aligned": part 2 at a drained boundary. Called
// at the start of a draw, after the barriers that precede it and before
// anything of it that writes a render target. When a DkBarrier_Full is the
// last render-target event recorded (Device::RenderTargetDirty() is false),
// Device::Submit() adds no barrier of its own, so the part costs one
// dkQueueFlush and no WFI drain in the middle of a pass. The window is the
// kEarlySubmitAlignedWindowDraws (24) draws from the draw the unaligned
// schedule would have used; without a drained boundary in it the frame has no
// part 2 (Deko3d::PlanAlignedSecondScenePart). The window counts shaded draws,
// but the boundary in front of a depth-only prepass copy is looked at as well
// (Deko3d::EarlySubmitAlignedBoundaryChecksDraw).
void GfxRenderingAPIDeko3d::MaybeSubmitAlignedScenePart(bool depthOnly) {
    if (!mFrameEarlySubmitParts.AlignedSecondPart || !Deko3d::EarlySubmitAlignedBoundaryChecksDraw(depthOnly)) [[likely]] {
        return;
    }
    BeginScenePartFrame();
    if (mAlignedPartSettled || mDevice.SyncCheck()) {
        return;
    }
    const uint32_t perPart = Deko3d::EarlySubmitPartDraws(mFrameEffectiveEarlySubmitDraws, mShadedDrawsPreviousFrame);
    const bool drained = !Deko3d::ShouldEmitPreSubmitRenderBarrier(mDevice.RenderTargetDirty() ||
                                                                   mDevice.CompressedTargetDirty());
    const Deko3d::EarlySubmitAlignedStep step = Deko3d::PlanAlignedSecondScenePart(
        perPart, mShadedDrawsThisFrame, mShadedDrawsSincePart, mPartsSubmittedThisFrame, mShadedDrawsPreviousFrame,
        drained, mFrameEarlySubmitParts.BalancedSecondPart);
    if (step == Deko3d::EarlySubmitAlignedStep::Expired) {
        mAlignedPartSettled = true;
        mDevice.NoteAlignedScenePart(false);
        return;
    }
    if (step != Deko3d::EarlySubmitAlignedStep::Submit) {
        return;
    }
    if (mDevice.SubmitScenePart(mDrawRunStencil ? Deko3d::Device::GpuMark::Stencil : Deko3d::Device::GpuMark::Draws,
                                /*commandPressureHigh=*/false)) {
        mDrawsSincePart = 0U;
        mShadedDrawsSincePart = 0U;
        mPart1DrawsSincePart = 0U;
        ++mPartsSubmittedThisFrame;
        mAlignedPartSettled = true;
        mDevice.NoteAlignedScenePart(true);
    }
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
    if (Deko3d::PicaTransferNeedsNoHudPostPass(
            mPostNoHud, target.SecondaryLowerScreen || snap.Plan.OutputHeight <= 320U,
            target.Saw3dDrawSinceClear, target.FxaaAppliedSinceClear,
            /*isReplacePresentation=*/true, FramePostPassActive())) {
        PicaDepthTarget* sceneDepth =
            (mBoundTarget == &target && mBoundDepth != nullptr)
                ? const_cast<PicaDepthTarget*>(static_cast<const PicaDepthTarget*>(mBoundDepth))
                : (target.LastDepthKey.has_value() ? mTargets.FindDepth(*target.LastDepthKey) : nullptr);
        ApplyTargetFxaa(target, sceneDepth);
        ++mCounters.PicaNoHudPostPasses;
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
    display->MsaaSamples = target.MsaaSamples;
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

void GfxRenderingAPIDeko3d::SnapshotDirectTargetsForReset(bool submitAndWait) {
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
        display->MsaaSamples = source->MsaaSamples;
    };
    snapshotDirect(mLastDirectPrimaryScanout);
    snapshotDirect(mLastDirectOverlayScanout);
    if (submitAndWait && (recordedAny || mDevice.FrameOpen())) {
        mDevice.Submit();
        mDevice.WaitIdle();
    }
}

void GfxRenderingAPIDeko3d::ApplyPicaColorFill(const GfxNativePicaMemoryFillView& fill, const PicaColorTargetKey& key,
                                               PicaTarget& target) {
    const auto color = DecodePicaClearColor(fill, key.ColorFormat);
    const bool msaaCapable = target.MsaaSamples > 1U && target.MsaaMemory != nullptr;
    if (msaaCapable) {
        if (target.Pending1xColorClear && target.MsaaPendingColorClear &&
            !target.MsaaActive && !target.MsaaColorDirty &&
            target.MsaaPendingColorClearRgba == color) {
            Deko3d::RearmPicaTargetPostPass(target);
            ++mCounters.PicaFills;
            return;
        }
    } else {
        const Deko3d::PicaRect preClearRect = Deko3d::PlanPicaColorClearRect(
            target.HwCompressed, target.Extent.Width, target.Extent.Height, target.Alloc.Width, target.Alloc.Height);
        if (Deko3d::CanDedupePicaColorFill(target.ColorClearValid, target.ColorClearRgba, color,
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
    }
    // Drain prior-frame TEX/scanout reads before Frame N's first ROP clear on
    // target.Color (mandatory on GM20B, especially with HwCompression).
    FlushPicaInvalidations();
    if (target.PendingDirectSnapshot.has_value()) [[unlikely]] {
        PreservePicaDirectSnapshot(target);
    }
    if (mTargets.ApplyDynamicScaleAtColorClear(key, target)) {
        mEarlySubmitAdaptive.NoteRenderScaleChanged();
        mBoundTarget = nullptr;
        mBoundDepth = nullptr;
        mBoundTargetIsMsaa = false;
        mBoundDepthIsMsaa = false;
        mDrawState.MultisampleValid = false;
        mDrawState.ScissorValid = false;
    }
    if (msaaCapable) {
        // Lazy 3D MSAA: defer both MSAA and 1x clears until the first draw
        // reveals whether this pass is a top-screen 3D pass (MSAA clear only)
        // or a 2D / <=320 lower-screen / clear-only pass (1x clear only, zero
        // MSAA clear and zero MSAA resolve).
        Deko3d::RearmPicaTargetPostPass(target);
        target.MsaaActive = false;
        target.MsaaPendingActivation = true;
        target.MsaaColorDirty = false;
        target.MsaaPendingColorClear = true;
        target.MsaaPendingColorClearRgba = color;
        target.Pending1xColorClear = true;
        target.Pending1xColorClearRgba = color;
        target.MsaaHas1xBackdrop = false;
        target.MsaaDrawnBoundsValid = false;
        mTargets.BumpTargetWrite(target);
        target.ColorClearValid = false;
        ++mCounters.PicaFills;
        mDevice.Checkpoint("fill.defer", fill.StartPhysicalAddress, fill.EndPhysicalAddress);
        return;
    }
    BindPicaTarget(target, nullptr);
    DkCmdBuf cmd = mDevice.Cmd();
    MarkDrawRun();
    const Deko3d::PicaRect clearRect = Deko3d::PlanPicaColorClearRect(
        target.HwCompressed, target.Extent.Width, target.Extent.Height, target.Alloc.Width,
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
    const auto rearmPairedTargetsOnDepthClear = [&]() {
        mTargets.ForEach([&](const PicaColorTargetKey&, PicaTarget& target) {
            if (!target.LastDepthKey.has_value() || !(*target.LastDepthKey == key)) {
                return;
            }
            if (Deko3d::PicaTargetMsaaShouldRearmOnDepthClear(
                    target.MsaaSamples, target.MsaaMemory != nullptr,
                    target.MsaaActive || target.MsaaPendingActivation,
                    target.SecondaryLowerScreen, target.RawCopy1xPending,
                    target.PresentedSinceLastRearm, target.Saw1xColorDrawSinceMsaaExit)) {
                Deko3d::RearmPicaTargetPostPass(target);
            }
        });
    };
    const auto [depthValue, stencil] = DecodePicaClearDepthStencil(fill, key.DepthFormat);
    const uint8_t stencilMask = PicaDepthFillClearsStencil(key.DepthFormat) ? 0xFF : 0x00;
    const bool useMsaa = depth.MsaaSamples > 1U && depth.MsaaMemory != nullptr;
    const Deko3d::PicaRect clearRect = Deko3d::PlanPicaDepthClearRect(
        depth.Alloc.Width, depth.Alloc.Height, depth.ActiveWidth, depth.ActiveHeight,
        useMsaa ? depth.MsaaHwCompressed : depth.HwCompressed, mDevice.ZcullEnabled());
    const uint32_t clearW = static_cast<uint32_t>(clearRect.Width);
    const uint32_t clearH = static_cast<uint32_t>(clearRect.Height);
    // Exactly the previous clear and no draw into the depth surface since: the
    // buffer already holds these values (covering at least the active DRS rect).
    const bool repeated = mDepthFillDedupe && depth.DepthClearValid &&
                          std::memcmp(&depth.DepthClearDepth, &depthValue, sizeof(depthValue)) == 0 &&
                          depth.DepthClearStencilMask == stencilMask && depth.DepthClearStencil == stencil &&
                          depth.DepthClearWidth >= clearW && depth.DepthClearHeight >= clearH;
    if (repeated) {
        rearmPairedTargetsOnDepthClear();
        ++mCounters.PicaDepthFillsRepeated;
        ++mCounters.PicaFills;
        return;
    }
    if (useMsaa) {
        // Lazy 3D MSAA: defer both 2DMS and 1x depth clears until a draw binds
        // depth so 2D / <=320 lower-screen passes never clear the 4x DepthMsaa surface.
        depth.PendingMsaaClear = true;
        depth.PendingMsaaClearDepth = depthValue;
        depth.PendingMsaaClearStencilMask = stencilMask;
        depth.PendingMsaaClearStencil = stencil;
        depth.Pending1xClear = true;
        depth.Pending1xClearDepth = depthValue;
        depth.Pending1xClearStencilMask = stencilMask;
        depth.Pending1xClearStencil = stencil;
        depth.MsaaAuthoritative = false;
        depth.DepthClearValid = true;
        depth.DepthClearDepth = depthValue;
        depth.DepthClearStencilMask = stencilMask;
        depth.DepthClearStencil = stencil;
        if ((stencilMask & Deko3d::kPicaCutoutStencilTagBit) != 0U) {
            depth.StencilHighBitClean = (stencil & Deko3d::kPicaCutoutStencilTagBit) == 0U;
        }
        depth.DepthClearWidth = clearW;
        depth.DepthClearHeight = clearH;
        rearmPairedTargetsOnDepthClear();
        ++mCounters.PicaFills;
        mDevice.Checkpoint("fill.depth.defer", fill.StartPhysicalAddress, fill.EndPhysicalAddress);
        return;
    }
    BindPicaDepthOnly(depth, false);
    DkCmdBuf cmd = mDevice.Cmd();
    MarkDrawRun();
    const DkScissor scissor = {0, 0, clearW, clearH};
    dkCmdBufSetScissors(cmd, 0, &scissor, 1);
    mDrawState.ScissorValid = false;
    dkCmdBufClearDepthStencil(cmd, true, depthValue, stencilMask, stencil);
    const bool depthFullAlloc =
        clearRect.X == 0 && clearRect.Y == 0 && clearW == depth.Alloc.Width && clearH == depth.Alloc.Height;
    if (mZcullTracker.OnDepthClear(mDevice.ZcullEnabled(), depth.ImageId, false, depthFullAlloc, depthValue)) {
        dkCmdBufBarrier(cmd, DkBarrier_None, DkInvalidateFlags_Zcull);
        mCounters.PicaZcull.NoteClearBarrier();
    }
    mDevice.NoteRenderTargetWrite();
    if (depth.HwCompressed) {
        mDevice.NoteCompressedTargetWrite();
    }
    depth.PendingMsaaClear = false;
    depth.Pending1xClear = false;
    depth.MsaaAuthoritative = false;
    depth.DepthClearValid = true;
    depth.DepthClearDepth = depthValue;
    depth.DepthClearStencilMask = stencilMask;
    depth.DepthClearStencil = stencil;
    if ((stencilMask & Deko3d::kPicaCutoutStencilTagBit) != 0U) {
        depth.StencilHighBitClean = (stencil & Deko3d::kPicaCutoutStencilTagBit) == 0U;
    }
    depth.DepthClearWidth = clearW;
    depth.DepthClearHeight = clearH;
    rearmPairedTargetsOnDepthClear();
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

void GfxRenderingAPIDeko3d::MaybeTraceLightingDraw(const GfxNativePicaDrawView& draw,
                                                   const Deko3d::PicaTarget& target,
                                                   bool isLowerPass, bool noColorShader,
                                                   uint8_t colorMask) {
    if (mTraceLightingFrames == 0U || mTraceLightingLinesLogged >= kTraceLightingMaxLines ||
        draw.DepthOnly || noColorShader || colorMask == 0U || isLowerPass ||
        target.SecondaryLowerScreen ||
        (!target.HasPrimaryTopTransfer && draw.FramebufferHeight <= 320U)) {
        return;
    }
    const auto& fl = draw.FragmentFeatures.FragmentLighting;
    if (!draw.FragmentFeatures.FragmentLightingEnabled || !fl.Available()) {
        return;
    }
    const uint8_t lightCount = std::min<uint8_t>(fl.ActiveLightCount, 8U);
    const bool hasBump = fl.BumpMode != Renderer3ds::PicaFragmentLightingBumpMode::None;
    if (lightCount < 2U && !hasBump) {
        return;
    }
    const uint64_t frame = mDevice.Frame();
    if (frame != mTraceLightingLastFrame) {
        if (mTraceLightingFramesSeen >= mTraceLightingFrames) {
            return;
        }
        mTraceLightingLastFrame = frame;
        ++mTraceLightingFramesSeen;
        mTraceLightingLoggedThisFrame = 0U;
    }
    const uint32_t maxPerFrame =
        Deko3d::TraceLightingMaxLinesPerFrame(mTraceLightingFrames, kTraceLightingMaxLines);
    if (mTraceLightingLoggedThisFrame >= maxPerFrame) {
        return;
    }

    auto fnv64 = [](const uint8_t* data, size_t len) noexcept -> uint64_t {
        uint64_t h = 0xCBF29CE484222325ULL;
        for (size_t i = 0U; i < len; ++i) {
            h ^= static_cast<uint64_t>(data[i]);
            h *= 0x00000100000001B3ULL;
        }
        return h;
    };
    uint8_t activeLightMask = 0U;
    for (uint8_t slot = 0U; slot < lightCount; ++slot) {
        const uint8_t idx = fl.LightPermutation[slot];
        if (idx < 8U) {
            activeLightMask |= static_cast<uint8_t>(1U << idx);
        }
    }
    uint64_t lutHash = draw.LightingLut.ContentHashAvailable ? draw.LightingLut.ContentHash : 0ULL;
    if (lutHash == 0ULL && !draw.LightingLut.PackedEntries.empty()) {
        lutHash = fnv64(reinterpret_cast<const uint8_t*>(draw.LightingLut.PackedEntries.data()),
                        draw.LightingLut.PackedEntries.size() * sizeof(uint32_t));
    }
    const size_t hashBytes = std::min<size_t>(
        draw.FragmentUniformBytes.size(), Sm3dl::kPicaPackedFragmentLegacyUniformSize);
    const uint64_t uboHash =
        hashBytes != 0U ? fnv64(draw.FragmentUniformBytes.data(), hashBytes) : 0ULL;
    const uint64_t frameSig =
        uboHash ^ (lutHash * 0x9E3779B97F4A7C15ULL) ^
        (static_cast<uint64_t>(activeLightMask) << 8U) ^
        static_cast<uint64_t>(fl.BumpMode);
    for (uint32_t i = 0U; i < mTraceLightingLoggedThisFrame && i < mTraceLightingFrameHashes.size(); ++i) {
        if (mTraceLightingFrameHashes[i] == frameSig) {
            return;
        }
    }
    if (mTraceLightingLoggedThisFrame < mTraceLightingFrameHashes.size()) {
        mTraceLightingFrameHashes[mTraceLightingLoggedThisFrame] = frameSig;
    }

    const uint32_t drawIndex = (mPartFrame == frame) ? mDrawsThisFrame : 0U;
    char line[512];
    int written = std::snprintf(
        line, sizeof(line),
        "light-trace: f=%llu d=%u v=%u mask=%02x b=%u lut=%016llx ubo=%016llx",
        static_cast<unsigned long long>(frame), drawIndex, draw.VertexCount,
        static_cast<unsigned>(activeLightMask), static_cast<unsigned>(fl.BumpMode),
        static_cast<unsigned long long>(lutHash), static_cast<unsigned long long>(uboHash));
    size_t pos = (written > 0 && static_cast<size_t>(written) < sizeof(line))
                     ? static_cast<size_t>(written)
                     : (sizeof(line) - 1U);
    const size_t lightingPosOffset =
        draw.FragmentUniformBytesCompact ? Sm3dl::kPicaPackedFragmentCompactLightingPositionOffset
                                         : Sm3dl::kPicaPackedFragmentLightingPositionOffset;
    const size_t lightingDiffuseOffset =
        draw.FragmentUniformBytesCompact ? Sm3dl::kPicaPackedFragmentCompactLightingDiffuseOffset
                                         : Sm3dl::kPicaPackedFragmentLightingDiffuseOffset;
    const size_t lightingAttenOffset =
        draw.FragmentUniformBytesCompact ? Sm3dl::kPicaPackedFragmentCompactLightingAttenuationOffset
                                         : Sm3dl::kPicaPackedFragmentLightingAttenuationOffset;
    const size_t minLightUniformBytes =
        lightingAttenOffset + Sm3dl::kPicaPackedFragmentLightingArrayBytes;
    const bool hasLightUniforms = draw.FragmentUniformBytes.size() >= minLightUniformBytes;
    for (uint8_t slot = 0U; slot < lightCount && pos + 8U < sizeof(line); ++slot) {
        const uint8_t idx = fl.LightPermutation[slot];
        if (idx >= 8U) {
            continue;
        }
        std::array<float, 4> posVec{};
        std::array<float, 4> diffVec{};
        std::array<float, 4> attenVec{};
        if (hasLightUniforms) {
            const uint8_t* base = draw.FragmentUniformBytes.data();
            const size_t off = static_cast<size_t>(idx) * Sm3dl::kPicaPackedVec4Bytes;
            std::memcpy(posVec.data(), base + lightingPosOffset + off, sizeof(posVec));
            std::memcpy(diffVec.data(), base + lightingDiffuseOffset + off, sizeof(diffVec));
            std::memcpy(attenVec.data(), base + lightingAttenOffset + off, sizeof(attenVec));
        }
        // lighting_attenuation[i]: .x = AttenBias, .y = AttenScale.
        const int n = std::snprintf(
            line + pos, sizeof(line) - pos,
            " L%u(p=%.2f,%.2f,%.2f c=%.2f,%.2f,%.2f as=%.3f ab=%.3f dir=%u)",
            static_cast<unsigned>(idx),
            static_cast<double>(posVec[0]), static_cast<double>(posVec[1]), static_cast<double>(posVec[2]),
            static_cast<double>(diffVec[0]), static_cast<double>(diffVec[1]), static_cast<double>(diffVec[2]),
            static_cast<double>(attenVec[1]), static_cast<double>(attenVec[0]),
            fl.Lights[idx].Directional ? 1U : 0U);
        if (n <= 0 || static_cast<size_t>(n) >= sizeof(line) - pos) {
            break;
        }
        pos += static_cast<size_t>(n);
    }
    Deko3d::Log("%s", line);
    ++mTraceLightingLoggedThisFrame;
    ++mTraceLightingLinesLogged;
}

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
        mZcullTracker.OnDepthResolveOrExternalWrite(/*alreadyInvalidatedByBarrier=*/false);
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
            mEarlySubmitAdaptive.NoteRenderScaleChanged();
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
        const bool depthUseMsaa = depth->MsaaSamples > 1U && depth->MsaaMemory != nullptr;
        const bool depthClearDeferred = depthUseMsaa ? depth->PendingMsaaClear : depth->Pending1xClear;
        if (!depthClearDeferred && depth->DepthClearValid &&
            (depth->DepthClearWidth < target->Extent.Width || depth->DepthClearHeight < target->Extent.Height)) {
            const bool depthCompressed = depthUseMsaa ? depth->MsaaHwCompressed : depth->HwCompressed;
            const Deko3d::PicaRect growRect = Deko3d::PlanPicaDepthClearRect(
                depth->Alloc.Width, depth->Alloc.Height, target->Extent.Width, target->Extent.Height,
                depthCompressed, mDevice.ZcullEnabled());
            const uint32_t clearW = static_cast<uint32_t>(growRect.Width);
            const uint32_t clearH = static_cast<uint32_t>(growRect.Height);
            BindPicaDepthOnly(*depth, depthUseMsaa);
            DkCmdBuf clearCmd = mDevice.Cmd();
            const DkScissor clearScissor = {0, 0, clearW, clearH};
            dkCmdBufSetScissors(clearCmd, 0, &clearScissor, 1);
            mDrawState.ScissorValid = false;
            dkCmdBufClearDepthStencil(clearCmd, true, depth->DepthClearDepth, depth->DepthClearStencilMask,
                                      depth->DepthClearStencil);
            const bool growFullAlloc =
                growRect.X == 0 && growRect.Y == 0 && clearW == depth->Alloc.Width && clearH == depth->Alloc.Height;
            if (mZcullTracker.OnDepthClear(mDevice.ZcullEnabled(),
                                           depthUseMsaa ? depth->MsaaImageId : depth->ImageId, depthUseMsaa,
                                           growFullAlloc, depth->DepthClearDepth)) {
                dkCmdBufBarrier(clearCmd, DkBarrier_None, DkInvalidateFlags_Zcull);
                mCounters.PicaZcull.NoteClearBarrier();
            }
            mDevice.NoteRenderTargetWrite();
            if (depthCompressed) {
                mDevice.NoteCompressedTargetWrite();
            }
            depth->DepthClearWidth = clearW;
            depth->DepthClearHeight = clearH;
            depth->MsaaAuthoritative = depthUseMsaa;
            if (depthUseMsaa) {
                depth->Pending1xClear = true;
                depth->Pending1xClearDepth = depth->DepthClearDepth;
                depth->Pending1xClearStencilMask = depth->DepthClearStencilMask;
                depth->Pending1xClearStencil = depth->DepthClearStencil;
            }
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
    PicaOutputMergerPlan merger = PlanPicaOutputMerger(
        draw.Blend, draw.LogicOperation, draw.ColorWriteMask, draw.FramebufferColorFormat);
    const bool stencilWrites = draw.Stencil.Enabled && draw.Stencil.WriteMask != 0U &&
                               !(draw.Stencil.Fail == Renderer3ds::PicaStencilAction::Keep &&
                                 draw.Stencil.DepthFail == Renderer3ds::PicaStencilAction::Keep &&
                                 draw.Stencil.Pass == Renderer3ds::PicaStencilAction::Keep);
    if (merger.ColorMask == 0U && !draw.DepthWriteEnabled && !stencilWrites) {
        ++mCounters.PicaNoEffectSkipped;
        return true;
    }
    const bool bottomScrimActive =
        draw.BottomScrimAlpha > 0.005F && draw.BottomScrimHeightFrac > 0.005F;
    // Whole-draw drop for blended draws whose TEV alpha chain statically
    // evaluates to exact 0.0 for every fragment and whose output-merger state
    // leaves color/depth/stencil untouched when srcA == 0.
    if (!draw.DepthOnly && draw.TevProgram != nullptr &&
        Deko3d::IsPicaDrawProvablyAlphaZeroNoOp(
            merger, draw.DepthWriteEnabled, stencilWrites, draw.FragmentOperationMode,
            draw.GlyphOutline > 0.0F, bottomScrimActive,
            *draw.TevProgram, draw.FragmentUniformBytes)) {
        ++mCounters.PicaAlphaZeroSkippedDraws;
        mCounters.PicaAlphaZeroSkippedVertices += draw.VertexCount;
        ++mCounters.PicaNoEffectSkipped;
        return true;
    }
    if (!draw.DepthOnly &&
        Deko3d::IsPicaDrawProvablyConstantBlendNoOp(
            merger, draw.Blend, draw.DepthWriteEnabled, stencilWrites,
            draw.FragmentOperationMode, bottomScrimActive)) {
        ++mCounters.PicaNoEffectSkipped;
        return true;
    }
    if (!draw.DepthOnly &&
        Deko3d::IsPicaDrawProvablyConstantBlendIdentity(
            merger, draw.Blend, draw.GlyphOutline > 0.0F)) {
        merger.BlendEnable = false;
        merger.LogicOp = Deko3d::kDekoLogicOpCopy;
        merger.UsesConstantColor = false;
    }

    // Phase 1 alpha-test folding: prove trivial or constant-TEV AlwaysPass /
    // AlwaysFail before resolving shaders, textures, or streaming buffers.
    Deko3d::PicaAlphaTestEvaluation alphaEval{};
    const bool canEvalAlphaTest =
        !draw.DepthOnly && draw.AlphaTestEnabled && draw.FragmentOperationMode == 0U &&
        draw.GlyphOutline <= 0.0F;
    const bool fragLightingActive =
        draw.FragmentLightingEnabled || draw.FragmentFeatures.FragmentLightingEnabled;
    const uint8_t fragFresnelSelector =
        draw.FragmentLightingEnabled
            ? draw.FragmentLightingFresnelSelector
            : (draw.FragmentFeatures.FragmentLighting.Available()
                   ? draw.FragmentFeatures.FragmentLighting.FresnelSelector
                   : uint8_t{3U});
    const Deko3d::PicaAlphaByteRange fragPrimaryAlphaRange =
        Deko3d::ComputePicaFragmentPrimaryAlphaRange(fragLightingActive, fragFresnelSelector);
    const Deko3d::PicaAlphaByteRange fragSecondaryAlphaRange =
        Deko3d::ComputePicaFragmentSecondaryAlphaRange(fragLightingActive, fragFresnelSelector);
    if (canEvalAlphaTest) {
        static constexpr std::array<bool, 3> kNoOpaqueTextures{false, false, false};
        alphaEval = Deko3d::EvaluatePicaAlphaTestOutcome(
            draw.AlphaTestEnabled, draw.AlphaCompare, draw.AlphaReference,
            draw.TevProgram, draw.FragmentUniformBytes, draw.FragmentUniformBytesCompact,
            kNoOpaqueTextures, Deko3d::PicaAlphaByteRange{0, 255}, fragPrimaryAlphaRange,
            fragSecondaryAlphaRange);
        if (alphaEval.Outcome == Deko3d::PicaAlphaTestOutcome::AlwaysFail) {
            ++mCounters.PicaAlphaTestAlwaysFailSkippedDraws;
            mCounters.PicaAlphaTestAlwaysFailSkippedVertices += draw.VertexCount;
            ++mCounters.PicaNoEffectSkipped;
            return true;
        }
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
    const bool preferNoDiscardPhase1 =
        !noColorShader &&
        alphaEval.Outcome == Deko3d::PicaAlphaTestOutcome::AlwaysPass &&
        draw.NoDiscardFragmentShaderKey != 0U;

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
               entry.PreferNoDiscard == preferNoDiscardPhase1 &&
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
                noColorShader ? 0ULL : draw.FragmentShaderSourceIdentity.Id, noColorShader,
                preferNoDiscardPhase1);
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
        program = ResolvePicaProgram(draw, noColorShader, preferNoDiscardPhase1);
        if (program.Vertex != nullptr && program.Fragment != nullptr && hasIds &&
            (noColorShader || program.Pick == Deko3d::PicaProgramPick::Specialized)) {
            const LastProgramCache entry{true, noColorShader, preferNoDiscardPhase1,
                                         draw.VertexShaderSourceIdentity,
                                         noColorShader ? Renderer3ds::PicaShaderSourceIdentity{}
                                                       : draw.FragmentShaderSourceIdentity,
                                         program};
            mLastProgramCache = entry;
            const size_t l1Idx = ProgramL1Index(
                entry.VertexId.Id, noColorShader ? 0ULL : entry.FragmentId.Id, noColorShader,
                preferNoDiscardPhase1);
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
        mDrawState.FragmentUbo.Invalidate();
        mDrawState.TexturesValid = false;
    }
    mDrawState.LastDrawUsedUber = uberPlan.NextLastDrawUsedUber;
    if (drawSkipped) {
        ++mCounters.PicaDrawsSkipped;
        return true;
    }
    if ((draw.VertexShaderDialectFlags & Deko3d::kShaderDialectBoolSpecialized) != 0U) {
        if (program.VertexUsedFallback) {
            ++mCounters.PicaBoolSpecFallbackDraws;
        } else {
            ++mCounters.PicaBoolSpecDraws;
        }
    }
    if ((draw.VertexShaderDialectFlags & Deko3d::kShaderDialectPositionOnly) != 0U &&
        !program.VertexUsedFallback) {
        ++mCounters.PicaPosOnlyDraws;
    }
    std::array<DkResHandle, 3> copiedTextures{};
    std::array<bool, 3> copiedTextureOpaque{false, false, false};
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
                    bool copyOpaque = false;
                    const DkResHandle resolved = mTargets.ResolveCopyTexture(texture, draw.RenderTargetNamespace,
                                                                             &targetRebound, &unprocessed,
                                                                             &copyOpaque);
                    if (resolved != 0U) {
                        copiedTextures[texture.Slot] = resolved;
                        copiedTextureOpaque[texture.Slot] = copyOpaque;
                        hasCopiedTextures = true;
                        copySourceUnprocessed3d = copySourceUnprocessed3d || unprocessed;
                    }
                }
            } else if (texture.Slot < copiedTextures.size() && ClassifyPicaTexture(texture) == PicaTextureUse::Color &&
                       mTargets.MayHaveColorAddress(texture.PhysicalAddress)) {
                bool unprocessed = false;
                const DkResHandle resolved =
                    mTargets.ResolveDirectTargetTexture(texture, draw.RenderTargetNamespace, &unprocessed,
                                                        &targetRebound);
                if (resolved != 0U) {
                    copiedTextures[texture.Slot] = resolved;
                    copiedTextureOpaque[texture.Slot] = false;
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
    // config/post_repaint: a full-viewport copy repaint over a 3D target
    // replaces the pre-repaint picture; record the repaint so pre-repaint
    // ApplyTargetFxaa is skipped on steady-state frames and runs once after
    // the repaint at the next HUD draw (or at the HUD-less transfer).
    const bool repaintScene =
        mPostRepaint && hasCopiedTextures && FramePostPassActive() &&
        target->Saw3dDrawSinceClear &&
        Deko3d::IsFullViewportPicaCopyRepaint(anyCopyReference, draw.Textures.size(), draw.ViewportX, draw.ViewportY,
                                              draw.ViewportWidth, draw.ViewportHeight, draw.FramebufferWidth,
                                              draw.FramebufferHeight);
    if (repaintScene) {
        const bool wasPassed = target->FxaaAppliedSinceClear;
        target->RepaintedSinceClear = true;
        if (target->RepaintsSinceClear < 4U) {
            ++target->RepaintsSinceClear;
        }
        if (target->LastRepaintFrame == 0U || mDevice.Frame() > target->LastRepaintFrame + 2U) {
            target->ExpectedRepaintsPerFrame = target->RepaintsSinceClear;
        } else if (target->RepaintsSinceClear > target->ExpectedRepaintsPerFrame) {
            target->ExpectedRepaintsPerFrame = target->RepaintsSinceClear;
        }
        target->LastRepaintFrame = mDevice.Frame();
        target->FxaaAppliedSinceClear = false;
        if (wasPassed && mPostRepaintLogs < 2U) [[unlikely]] {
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
    const bool canRearmMsaaPostTransfer = Deko3d::PicaTargetMsaaShouldRearmOnPostTransfer3dDraw(
        target->MsaaSamples, target->MsaaMemory != nullptr,
        target->MsaaActive || target->MsaaPendingActivation,
        target->SecondaryLowerScreen, target->RawCopy1xPending, target->PresentedSinceLastRearm);
    const bool canRearm1xPostTransfer = Deko3d::PicaTargetPostPassShouldRearmOnPostTransfer3dDraw(
        target->SecondaryLowerScreen, target->FxaaAppliedSinceClear,
        target->PresentedSinceLastRearm, FramePostPassActive());
    const bool needFxaaClass = Deko3d::PicaDrawNeedsFxaaClass(
        target->SecondaryLowerScreen, draw.DepthOnly, draw.ColorWriteMask,
        target->Extent.Width, target->Extent.Height, target->Extent.Wide,
        target->Saw3dDrawSinceClear, target->FxaaAppliedSinceClear,
        FramePostPassActive(),
        target->MsaaActive || target->MsaaPendingActivation ||
            canRearmMsaaPostTransfer || canRearm1xPostTransfer);
    bool is2dUi = false;
    const size_t fragmentUsedBytes =
        uberPlan.DisableFragmentUniformTrim ? PicaGlUniformTrim::kAll : program.FragmentUsedBytes;
    const bool useFloatLut =
        !noColorShader &&
        (program.FragmentStageFlags & Deko3d::kShaderStageFlagFloatLut) != 0U;
    const bool compactFragmentUbo =
        !noColorShader &&
        (program.FragmentStageFlags & Deko3d::kShaderStageFlagCompactFragmentUbo) != 0U;
    if (!draw.DepthOnly) {
        mShadedVertexUsedBytes.Remember(draw.VertexShaderKey, program.VertexUsedBytes);
    }
    const size_t prepareVertexUsedBytes =
        (draw.DepthOnly && draw.VertexUniformBytesFrameStable)
            ? mShadedVertexUsedBytes.ExpandForDepthPrepass(draw.VertexShaderKey, program.VertexUsedBytes)
            : program.VertexUsedBytes;
    if (!mResources.Prepare(draw, mDrawResources, &mDrawPrepareError, hasCopiedTextures ? &copiedTextures : nullptr,
                            mGeometryCacheEnabled, prepareVertexUsedBytes, fragmentUsedBytes, needFxaaClass,
                            &is2dUi, noColorShader, useFloatLut, compactFragmentUbo,
                            hasCopiedTextures ? &copiedTextureOpaque : nullptr)) {
        if (mResources.HasPendingScaleForceJobs()) [[unlikely]] {
            mResources.DiscardPendingScaleForceJobs();
        }
        if (mCounters.PicaDrawsRejected++ < 10U) {
            Deko3d::Log("draw rejected: %s", mDrawPrepareError.c_str());
        }
        return true;
    }
    // Phase 2 alpha-test folding: now that sampled textures' OpaqueAlpha flags
    // and cached static vertex geometry are known, re-evaluate dynamic alpha
    // tests through the exact TEV alpha prover (including PrimaryColor.a and
    // FragmentPrimaryColor.a) and switch to the precompiled ready-only
    // no-discard Early-Z fragment shader when provably AlwaysPass (or skip whole
    // if AlwaysFail).
    const bool anyOpaqueTexPhase2 =
        mDrawResources.TextureOpaqueAlpha[0] || mDrawResources.TextureOpaqueAlpha[1] ||
        mDrawResources.TextureOpaqueAlpha[2];
    bool primTevReadsSrc0 = false;
    bool primNeedsInput = false;
    bool primHasMinAbs = false;
    float primMinAbs = 0.0F;
    bool primAllNonNeg = true;
    bool primOpaque = false;
    if (canEvalAlphaTest && !noColorShader &&
        alphaEval.Outcome == Deko3d::PicaAlphaTestOutcome::Dynamic &&
        draw.TevProgram != nullptr) {
        Deko3d::PicaAlphaByteRange primaryAlphaRange{0, 255};
        const auto& primProv = draw.PrimaryColorAlphaProvenance;
        primTevReadsSrc0 = Deko3d::PicaTevAlphaReadsSource(*draw.TevProgram, 0U);
        const auto kindNeedsInput = [](Renderer3ds::PicaPrimaryColorAlphaKind k) noexcept -> bool {
            return k == Renderer3ds::PicaPrimaryColorAlphaKind::Input ||
                   k == Renderer3ds::PicaPrimaryColorAlphaKind::InputTimesUniform ||
                   k == Renderer3ds::PicaPrimaryColorAlphaKind::InputTimesTwoUniforms ||
                   k == Renderer3ds::PicaPrimaryColorAlphaKind::InputTimesUniformSum;
        };
        const bool isBinaryClamp =
            primProv.Kind == Renderer3ds::PicaPrimaryColorAlphaKind::MinOfTwo ||
            primProv.Kind == Renderer3ds::PicaPrimaryColorAlphaKind::MaxOfTwo;
        const bool term0NeedsInput =
            isBinaryClamp ? kindNeedsInput(primProv.Term0Kind) : kindNeedsInput(primProv.Kind);
        const bool term1NeedsInput = isBinaryClamp && kindNeedsInput(primProv.Term1Kind);
        primNeedsInput = term0NeedsInput || term1NeedsInput;
        if (primProv.Kind != Renderer3ds::PicaPrimaryColorAlphaKind::Unknown &&
            primTevReadsSrc0) {
            const auto resolveInputMinAbs = [&](uint8_t inputReg, uint8_t inputComp,
                                                float& minAbsOut, bool& allNonNegOut) -> bool {
                const Renderer3ds::PicaVertexAttributeView* matchedAttr = nullptr;
                for (const auto& attr : draw.VertexAttributes) {
                    if (attr.Location == inputReg) {
                        matchedAttr = &attr;
                        break;
                    }
                }
                if (matchedAttr == nullptr) {
                    return false;
                }
                if (inputComp == 3U && matchedAttr->ComponentCount < 4U) {
                    // FillDkVertexInputState maps 1/2/3-component attributes to
                    // DkVtxAttribSize_{1,2,3}x*, where HW vertex fetch fills
                    // the missing .w lane (component 3) with exact +1.0F.
                    minAbsOut = 1.0F;
                    allNonNegOut = true;
                    return true;
                }
                if (inputComp >= matchedAttr->ComponentCount) {
                    return false;
                }
                const Renderer3ds::PicaVertexBindingView* matchedBinding = nullptr;
                for (const auto& b : draw.VertexBindings) {
                    if (b.Binding == matchedAttr->Binding) {
                        matchedBinding = &b;
                        break;
                    }
                }
                if (matchedBinding == nullptr) {
                    return false;
                }
                if (matchedBinding->PerInstance) {
                    minAbsOut = Deko3d::ComputePicaVertexAttributeComponentMinAbs(
                        matchedBinding->Bytes, matchedBinding->ByteStride, true,
                        matchedAttr->Format, matchedAttr->ComponentCount,
                        matchedAttr->ByteOffset, inputComp, &allNonNegOut);
                    return true;
                }
                if (mDrawResources.CachedGeometry == nullptr) {
                    return false;
                }
                const auto* cachedGeo = mDrawResources.CachedGeometry;
                const uint8_t fmtKey = static_cast<uint8_t>(matchedAttr->Format);
                for (uint8_t i = 0U; i < cachedGeo->ColorAttribAlphaMemoCount; ++i) {
                    const auto& m = cachedGeo->ColorAttribAlphaMemos[i];
                    if (m.Binding == matchedAttr->Binding && m.Format == fmtKey &&
                        m.ComponentCount == matchedAttr->ComponentCount &&
                        m.ComponentIndex == inputComp &&
                        m.ByteOffset == matchedAttr->ByteOffset && !m.PerInstance) {
                        minAbsOut = m.MinAbs;
                        allNonNegOut = m.AllNonNegative;
                        return true;
                    }
                }
                minAbsOut = Deko3d::ComputePicaVertexAttributeComponentMinAbs(
                    matchedBinding->Bytes, matchedBinding->ByteStride, false,
                    matchedAttr->Format, matchedAttr->ComponentCount,
                    matchedAttr->ByteOffset, inputComp, &allNonNegOut);
                if (cachedGeo->ColorAttribAlphaMemoCount <
                    cachedGeo->ColorAttribAlphaMemos.size()) {
                    cachedGeo->ColorAttribAlphaMemos[cachedGeo->ColorAttribAlphaMemoCount++] = {
                        matchedAttr->Binding,
                        fmtKey,
                        matchedAttr->ComponentCount,
                        inputComp,
                        matchedAttr->ByteOffset,
                        false,
                        allNonNegOut,
                        minAbsOut,
                    };
                }
                return true;
            };
            float minAbs0 = 0.0F;
            bool allNonNeg0 = true;
            const bool hasMinAbs0 =
                term0NeedsInput && resolveInputMinAbs(primProv.InputReg, primProv.InputComp,
                                                      minAbs0, allNonNeg0);
            float minAbs1 = 0.0F;
            bool allNonNeg1 = true;
            const bool hasMinAbs1 =
                term1NeedsInput && resolveInputMinAbs(primProv.Term1InputReg, primProv.Term1InputComp,
                                                      minAbs1, allNonNeg1);
            primHasMinAbs = (!term0NeedsInput || hasMinAbs0) && (!term1NeedsInput || hasMinAbs1);
            primMinAbs = (term0NeedsInput && term1NeedsInput) ? std::min(minAbs0, minAbs1)
                                                              : (term0NeedsInput ? minAbs0 : minAbs1);
            primAllNonNeg = (!term0NeedsInput || allNonNeg0) && (!term1NeedsInput || allNonNeg1);
            primaryAlphaRange = Deko3d::EvaluatePicaPrimaryColorAlphaRange(
                primProv, draw.VertexUniformBytes, hasMinAbs0, minAbs0, allNonNeg0,
                hasMinAbs1, minAbs1, allNonNeg1);
        }
        primOpaque = (primaryAlphaRange.MinByte >= 254);
        if (primOpaque) {
            ++mCounters.PicaAlphaPromoPrimaryOpaqueDraws;
        }
        if (anyOpaqueTexPhase2 || primOpaque) {
            alphaEval = Deko3d::EvaluatePicaAlphaTestOutcome(
                draw.AlphaTestEnabled, draw.AlphaCompare, draw.AlphaReference,
                draw.TevProgram, draw.FragmentUniformBytes, draw.FragmentUniformBytesCompact,
                mDrawResources.TextureOpaqueAlpha, primaryAlphaRange, fragPrimaryAlphaRange,
                fragSecondaryAlphaRange);
            if (alphaEval.Outcome == Deko3d::PicaAlphaTestOutcome::AlwaysFail) {
                if (mResources.HasPendingScaleForceJobs()) [[unlikely]] {
                    mResources.DiscardPendingScaleForceJobs();
                }
                ++mCounters.PicaAlphaTestAlwaysFailSkippedDraws;
                mCounters.PicaAlphaTestAlwaysFailSkippedVertices += draw.VertexCount;
                ++mCounters.PicaNoEffectSkipped;
                return true;
            }
            if (alphaEval.Outcome == Deko3d::PicaAlphaTestOutcome::AlwaysPass &&
                (program.FragmentStageFlags & Deko3d::kShaderStageFlagNoDiscard) == 0U &&
                draw.NoDiscardFragmentShaderKey != 0U) {
                PicaProgram altProgram = program;
                if (TryResolveNoDiscardFragment(draw, altProgram)) {
                    const bool altUseFloatLut =
                        (altProgram.FragmentStageFlags & Deko3d::kShaderStageFlagFloatLut) != 0U;
                    const bool altCompactUbo =
                        (altProgram.FragmentStageFlags & Deko3d::kShaderStageFlagCompactFragmentUbo) != 0U;
                    const bool altUboSizeOk =
                        altProgram.FragmentUsedBytes == static_cast<size_t>(-1) ||
                        mDrawResources.FragmentUniformBytes == 0U ||
                        altProgram.FragmentUsedBytes <= mDrawResources.FragmentUniformBytes;
                    if (altUseFloatLut == useFloatLut && altCompactUbo == compactFragmentUbo && altUboSizeOk) {
                        program.Fragment = altProgram.Fragment;
                        program.FragmentUsedBytes = altProgram.FragmentUsedBytes;
                        program.FragmentStageFlags = altProgram.FragmentStageFlags;
                    }
                }
            }
        }
    }
    if (canEvalAlphaTest && !noColorShader &&
        (program.FragmentStageFlags & Deko3d::kShaderStageFlagNoDiscard) == 0U) {
        if (alphaEval.Outcome == Deko3d::PicaAlphaTestOutcome::AlwaysPass) {
            if (draw.NoDiscardFragmentShaderKey == 0U) {
                ++mCounters.PicaAlphaPromoNoKeyDraws;
            } else {
                ++mCounters.PicaAlphaPromoNoStageDraws;
            }
        } else if (alphaEval.Outcome == Deko3d::PicaAlphaTestOutcome::Dynamic &&
                   draw.TevProgram != nullptr &&
                   Deko3d::PicaTevAlphaAllReadTexturesOpaque(*draw.TevProgram,
                                                             mDrawResources.TextureOpaqueAlpha)) {
            ++mCounters.PicaAlphaPromoTexOpaqueNoEzDraws;
            if (!primTevReadsSrc0) {
                ++mCounters.PicaAlphaPromoWhyNoRead;
            } else if (draw.PrimaryColorAlphaProvenance.Kind ==
                       Renderer3ds::PicaPrimaryColorAlphaKind::Unknown) {
                ++mCounters.PicaAlphaPromoWhyUnknown;
                switch (draw.PrimaryColorAlphaProvenance.UnknownWhy) {
                    case Renderer3ds::PicaPrimaryColorAlphaUnknownWhy::Gs:
                        ++mCounters.PicaAlphaPromoUnkGs;
                        break;
                    case Renderer3ds::PicaPrimaryColorAlphaUnknownWhy::Loop:
                        ++mCounters.PicaAlphaPromoUnkLoop;
                        break;
                    case Renderer3ds::PicaPrimaryColorAlphaUnknownWhy::Branch:
                        ++mCounters.PicaAlphaPromoUnkBranch;
                        break;
                    case Renderer3ds::PicaPrimaryColorAlphaUnknownWhy::Op:
                        ++mCounters.PicaAlphaPromoUnkOp;
                        break;
                    case Renderer3ds::PicaPrimaryColorAlphaUnknownWhy::Out:
                        ++mCounters.PicaAlphaPromoUnkOut;
                        break;
                    case Renderer3ds::PicaPrimaryColorAlphaUnknownWhy::NoFlat:
                    case Renderer3ds::PicaPrimaryColorAlphaUnknownWhy::None:
                    default:
                        ++mCounters.PicaAlphaPromoUnkNoFlat;
                        break;
                }
            } else if (primNeedsInput && !primHasMinAbs) {
                ++mCounters.PicaAlphaPromoWhyInputNoAttr;
            } else if (primNeedsInput && (primMinAbs < 0.999F ||
                                          (draw.PrimaryColorAlphaProvenance.RequirePositive && !primAllNonNeg))) {
                ++mCounters.PicaAlphaPromoWhyInputLt1;
            } else if (!primOpaque) {
                ++mCounters.PicaAlphaPromoWhyUniformLt1;
            } else if (Deko3d::PicaTevAlphaReadsSource(*draw.TevProgram, 14U)) {
                ++mCounters.PicaAlphaPromoWhyTevConst;
            } else if (Deko3d::PicaTevAlphaReadsSource(*draw.TevProgram, 1U) ||
                       Deko3d::PicaTevAlphaReadsSource(*draw.TevProgram, 2U)) {
                ++mCounters.PicaAlphaPromoWhyFragLit;
            } else {
                ++mCounters.PicaAlphaPromoWhyTevOther;
            }
        }
    }
    if (mResources.HasPendingScaleForceJobs()) [[unlikely]] {
        ExecutePendingScaleForcePasses();
    }
    ++mCounters.PicaDrawsPrepared;
    mDevice.Checkpoint("prepare", mCalls.Draws, draw.VertexCount);
    // config/deko3d_cutout_prepass (off by default): look for the two stages of
    // the two-pass early-Z cutout only when the draw itself qualifies. Off,
    // nothing here runs and RecordPicaDraw() only counts the candidates.
    PicaCutoutStages cutoutStages;
    if (mCutoutPrepass) [[unlikely]] {
        Deko3d::PicaCutoutTwoPassInfo probe = MakePicaCutoutTwoPassInfo(
            draw, program, merger, noColorShader, alphaEval.Outcome == Deko3d::PicaAlphaTestOutcome::AlwaysPass);
        probe.HasDepth = depth != nullptr;
        probe.AllowStrictDepthStencilTag = depth != nullptr && depth->StencilHighBitClean;
        probe.AlphaOnlyStageReady = true;
        probe.ColorStageReady = true;
        if (Deko3d::PlanPicaCutoutTwoPass(probe).Use) {
            ResolvePicaCutoutStages(draw, program, cutoutStages);
        }
    }
    bool drawAlphaZeroDrop = false;
    if (RecordPicaDraw(draw, program, merger, *target, depth, anyCopyReference, copySourceUnprocessed3d,
                       needFxaaClass, is2dUi, noColorShader, repaintScene, colorKey.Namespace, alphaEval,
                       cutoutStages, &drawAlphaZeroDrop)) {
        ++mCounters.PicaDrawsIssued;
    }
    mDevice.Checkpoint("draw", mCalls.Draws, draw.VertexCount);
    if (syncCheck && mDevice.TakeSyncFailure()) [[unlikely]] {
        LogFailedPicaDraw(draw, mDrawResources, *target, mShaders.Stats().Loaded - shadersLoadedBefore);
    }
    MaybeSubmitScenePart(draw.DepthOnly, drawAlphaZeroDrop);
    return true;
}

Deko3d::PicaCutoutTwoPassInfo GfxRenderingAPIDeko3d::MakePicaCutoutTwoPassInfo(
    const GfxNativePicaDrawView& draw, const PicaProgram& program, const Deko3d::PicaOutputMergerPlan& merger,
    bool noColorShader, bool alphaAlwaysPass) const noexcept {
    Deko3d::PicaCutoutTwoPassInfo info{};
    info.Enabled = mCutoutPrepass;
    info.NoColorShader = noColorShader;
    info.DepthTestEnabled = draw.DepthTestEnabled;
    info.DepthWriteEnabled = draw.DepthWriteEnabled;
    info.DepthCompare = draw.DepthCompare;
    info.AlphaTestEnabled = draw.AlphaTestEnabled;
    info.AlphaCompare = draw.AlphaCompare;
    info.AlphaReference = static_cast<uint8_t>(draw.AlphaReference);
    info.AlphaAlwaysPass = alphaAlwaysPass;
    info.FragmentLightingEnabled =
        draw.FragmentLightingEnabled || draw.FragmentFeatures.FragmentLightingEnabled;
    info.ProgramSpecialized = program.Pick == Deko3d::PicaProgramPick::Specialized;
    info.ShaderHasDiscard = (program.FragmentStageFlags & Deko3d::kShaderStageFlagNoDiscard) == 0U;
    info.ShaderWritesFragDepth = (program.FragmentStageFlags & Deko3d::kShaderStageFlagNoFragDepth) == 0U;
    info.ShaderStoresImage = (program.FragmentStageFlags & Deko3d::kShaderStageFlagNoImageStore) == 0U;
    info.StencilEnabled = draw.Stencil.Enabled;
    info.BlendEnable = merger.BlendEnable;
    info.LogicOpIsCopy = merger.LogicOp == Deko3d::kDekoLogicOpCopy;
    info.ColorMask = static_cast<uint8_t>(merger.ColorMask);
    info.FragmentOperationMode = static_cast<uint8_t>(draw.FragmentOperationMode);
    info.GlyphOutlineActive = !(draw.GlyphOutline == 0.0F);
    return info;
}

bool GfxRenderingAPIDeko3d::RecordPicaDraw(const GfxNativePicaDrawView& draw, const PicaProgram& program,
                                           const Deko3d::PicaOutputMergerPlan& merger,
                                           PicaTarget& target, PicaDepthTarget* depth, bool anyCopyReference,
                                           bool copySourceUnprocessed3d, bool needFxaaClass, bool is2dUi,
                                           bool noColorShader, bool repaintsPassedScene, uint64_t targetNamespace,
                                           Deko3d::PicaAlphaTestEvaluation alphaEval,
                                           PicaCutoutStages cutoutStages, bool* alphaZeroDropOut) {
    // Compute viewport and scissor up front so zero-area draws return before
    // mutating bound GPU state.
    const bool shaderWritesFragDepth =
        (program.FragmentStageFlags & Deko3d::kShaderStageFlagNoFragDepth) == 0U;
    const Deko3d::PicaViewportDepthPlan depthViewport = Deko3d::PlanPicaViewportDepth(
        draw.DepthRange, draw.NearPlane, !draw.WBuffering, draw.FragmentOperationMode,
        /*fogEnabled=*/false, /*usesBeforeDepthHook=*/false,
        /*allowNonDefaultFold=*/!shaderWritesFragDepth, /*z24DepthFormat=*/true,
        /*allowDepthBiasFold=*/mDepthBiasFoldMode != 0U);
    if (!shaderWritesFragDepth && !depthViewport.Folded) [[unlikely]] {
        ++mCounters.PicaDepthFoldMismatchDraws;
    }
    const float scale = target.Extent.Scale;
    PicaViewportF viewport;
    PicaRect scissor;
    if (!target.Extent.Wide) {
        viewport = PlanPicaViewportF(draw.ViewportX, draw.ViewportY, draw.ViewportWidth, draw.ViewportHeight, scale);
        viewport.Near = depthViewport.Near;
        viewport.Far = depthViewport.Far;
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
        const bool hasProj = (draw.WidescreenPlacement == 0U) && mWidescreenMenus && uniformsAvailable;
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
                   entry.ViewportNear == depthViewport.Near && entry.ViewportFar == depthViewport.Far &&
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
            const float viewportX0F = draw.ViewportX * scale;
            const float viewportX1F = (draw.ViewportX + draw.ViewportWidth) * scale;
            viewport = {viewportX0F, axis.ViewportBeginF,
                        std::max(0.0F, viewportX1F - viewportX0F),
                        std::max(0.0F, axis.ViewportEndF - axis.ViewportBeginF),
                        depthViewport.Near, depthViewport.Far};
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
                dst.ViewportNear = depthViewport.Near;
                dst.ViewportFar = depthViewport.Far;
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
    if (!(viewport.Width > 0.0F) || !(viewport.Height > 0.0F)) {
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
    const bool stencilWrites = draw.Stencil.Enabled && draw.Stencil.WriteMask != 0U &&
                               !(draw.Stencil.Fail == Renderer3ds::PicaStencilAction::Keep &&
                                 draw.Stencil.DepthFail == Renderer3ds::PicaStencilAction::Keep &&
                                 draw.Stencil.Pass == Renderer3ds::PicaStencilAction::Keep);
    const bool effectiveDepthTest =
        draw.DepthTestEnabled && draw.DepthCompare != Renderer3ds::PicaCompareFunction::Always;
    const bool depthStencilInert =
        !draw.DepthWriteEnabled && !draw.Stencil.Enabled && !effectiveDepthTest;
    const bool isLowerPass = Deko3d::IsPicaSharedTargetLowerScreenDraw(
        draw.FramebufferHeight, draw.ViewportHeight, target.MsaaActive,
        target.Saw3dDrawSinceClear, target.PresentedSinceLastRearm);
    if (mTraceLightingFrames != 0U) [[unlikely]] {
        MaybeTraceLightingDraw(draw, target, isLowerPass, noColorShader, merger.ColorMask);
    }
    const bool primaryTopViewport =
        draw.FramebufferHeight > 320U && draw.ViewportHeight > 320.5F;
    if (!isLowerPass && primaryTopViewport &&
        Deko3d::PicaDrawRequiresMsaaForDepthOrStencil(
            depth != nullptr, draw.DepthOnly, merger.ColorMask,
            draw.DepthWriteEnabled, stencilWrites, depthStencilInert)) {
        if (Deko3d::PicaTargetMsaaShouldRearmOnPostTransfer3dDraw(
                target.MsaaSamples, target.MsaaMemory != nullptr,
                target.MsaaActive || target.MsaaPendingActivation,
                target.SecondaryLowerScreen, target.RawCopy1xPending,
                target.PresentedSinceLastRearm) ||
            Deko3d::PicaTargetPostPassShouldRearmOnPostTransfer3dDraw(
                target.SecondaryLowerScreen, target.FxaaAppliedSinceClear,
                target.PresentedSinceLastRearm, FramePostPassActive())) {
            Deko3d::RearmPicaTargetPostPass(target);
        }
        if (Deko3d::PicaTargetMsaaShouldActivateOnDraw(target.MsaaSamples, target.MsaaMemory != nullptr,
                                                       target.MsaaPendingActivation, true,
                                                       draw.FramebufferHeight, draw.ViewportHeight)) {
            ActivatePicaTargetMsaa(target, depth);
        }
    }
    // Promote fullscreen DepthCompare=Always constant-depth / constant-color
    // clear quads into hardware fast-clear + ZCULL reset (zero ZCULL drain).
    if (depth != nullptr && !shaderWritesFragDepth && !depthViewport.UseDepthBias &&
        draw.DepthWriteEnabled &&
        (!draw.DepthTestEnabled || draw.DepthCompare == Renderer3ds::PicaCompareFunction::Always)) {
        const bool bottomScrimActive =
            merger.ColorMask != 0U && !draw.DepthOnly &&
            draw.BottomScrimAlpha > 0.005F && draw.BottomScrimHeightFrac > 0.005F;
        const bool useClearMsaa =
            target.MsaaActive && target.MsaaSamples > 1U && target.MsaaMemory != nullptr;
        const bool msaaDepthCompatible =
            !useClearMsaa || (depth->MsaaSamples == target.MsaaSamples && depth->MsaaMemory != nullptr);
        if (msaaDepthCompatible) {
            const Deko3d::PicaFullscreenClearQuadMatch clearQuad =
                Deko3d::TryMatchPicaFullscreenClearQuad(
                    draw, merger, viewport, dkScissor.x, dkScissor.y, dkScissor.width, dkScissor.height,
                    target.Extent.Width, target.Extent.Height, /*hasDepthTarget=*/true, anyCopyReference,
                    bottomScrimActive, mCullInvert, alphaEval.Outcome, /*depthBiasEnabled=*/false);
            if (clearQuad.Matched) {
                DkCmdBuf cmd = mDevice.Cmd();
                FlushPicaInvalidations();
                MarkDrawRun();
                if (clearQuad.ClearColor) {
                    BindPicaTarget(target, depth, /*alphaToCoverage=*/false);
                } else {
                    MaterializePendingPicaDepthClear(*depth, useClearMsaa);
                    BindPicaDepthOnly(*depth, useClearMsaa);
                }
                if (clearQuad.ClearColor) {
                    const bool colorCompressed = target.HwCompressed;
                    const Deko3d::PicaRect colorRect =
                        clearQuad.ColorMask == 0xFU
                            ? Deko3d::PlanPicaColorClearRect(colorCompressed, target.Extent.Width,
                                                             target.Extent.Height, target.Alloc.Width,
                                                             target.Alloc.Height)
                            : Deko3d::PicaRect{0, 0, static_cast<int32_t>(target.Extent.Width),
                                               static_cast<int32_t>(target.Extent.Height)};
                    const DkScissor colorScissor = {
                        static_cast<uint32_t>(colorRect.X), static_cast<uint32_t>(colorRect.Y),
                        static_cast<uint32_t>(colorRect.Width), static_cast<uint32_t>(colorRect.Height)};
                    dkCmdBufSetScissors(cmd, 0, &colorScissor, 1);
                    mDrawState.ScissorValid = false;
                    dkCmdBufClearColorFloat(cmd, 0, clearQuad.ColorMask,
                                            clearQuad.ColorRgba[0], clearQuad.ColorRgba[1],
                                            clearQuad.ColorRgba[2], clearQuad.ColorRgba[3]);
                    mTargets.BumpTargetWrite(target);
                    mDevice.NoteRenderTargetWrite();
                    if (colorCompressed) {
                        mDevice.NoteCompressedTargetWrite();
                    }
                    if (useClearMsaa) {
                        target.MsaaColorDirty = true;
                        target.MsaaHas1xBackdrop = false;
                        target.MsaaDrawnBoundsValid = false;
                    }
                    if (clearQuad.ColorMask == 0xFU && !useClearMsaa) {
                        target.ColorClearValid = true;
                        target.ColorClearRgba = clearQuad.ColorRgba;
                        target.ColorClearWidth = colorScissor.width;
                        target.ColorClearHeight = colorScissor.height;
                    } else {
                        target.ColorClearValid = false;
                    }
                    if (!useClearMsaa && (target.MsaaSamples <= 1U || target.MsaaMemory == nullptr) &&
                        clearQuad.ColorMask == 0xFU &&
                        (target.PresentedSinceLastRearm || target.FxaaAppliedSinceClear)) {
                        Deko3d::RearmPicaTargetPostPass(target);
                    }
                }
                {
                    const bool depthCompressed = useClearMsaa ? depth->MsaaHwCompressed : depth->HwCompressed;
                    const Deko3d::PicaRect depthRect = Deko3d::PlanPicaDepthClearRect(
                        depth->Alloc.Width, depth->Alloc.Height, target.Extent.Width, target.Extent.Height,
                        depthCompressed, mDevice.ZcullEnabled());
                    const DkScissor depthScissor = {
                        static_cast<uint32_t>(depthRect.X), static_cast<uint32_t>(depthRect.Y),
                        static_cast<uint32_t>(depthRect.Width), static_cast<uint32_t>(depthRect.Height)};
                    dkCmdBufSetScissors(cmd, 0, &depthScissor, 1);
                    mDrawState.ScissorValid = false;
                    dkCmdBufClearDepthStencil(cmd, true, clearQuad.ClearDepthValue,
                                              clearQuad.StencilMask, clearQuad.StencilValue);
                    const bool depthFullAlloc =
                        depthRect.X == 0 && depthRect.Y == 0 &&
                        depthScissor.width == depth->Alloc.Width &&
                        depthScissor.height == depth->Alloc.Height;
                    if (mZcullTracker.OnDepthClear(mDevice.ZcullEnabled(),
                                                   useClearMsaa ? depth->MsaaImageId : depth->ImageId,
                                                   useClearMsaa, depthFullAlloc,
                                                   clearQuad.ClearDepthValue)) {
                        dkCmdBufBarrier(cmd, DkBarrier_None, DkInvalidateFlags_Zcull);
                        mCounters.PicaZcull.NoteClearBarrier();
                    }
                    mDevice.NoteRenderTargetWrite();
                    if (depthCompressed) {
                        mDevice.NoteCompressedTargetWrite();
                    }
                    depth->MsaaAuthoritative = useClearMsaa;
                    const bool depthFullTarget =
                        depthRect.X == 0 && depthRect.Y == 0 &&
                        depthScissor.width >= target.Extent.Width &&
                        depthScissor.height >= target.Extent.Height &&
                        depthScissor.width >= depth->ActiveWidth &&
                        depthScissor.height >= depth->ActiveHeight;
                    const bool syncsAlternateSurface =
                        clearQuad.StencilMask == 0xFFU ||
                        depth->MsaaSamples <= 1U || depth->MsaaMemory == nullptr;
                    depth->StencilHighBitClean = Deko3d::UpdatePicaDepthStencilHighBitClean(
                        depth->StencilHighBitClean, clearQuad.ClearStencil,
                        clearQuad.StencilMask, clearQuad.StencilValue,
                        depthFullTarget, syncsAlternateSurface);
                    if (clearQuad.StencilMask == 0xFFU) {
                        if (useClearMsaa) {
                            depth->Pending1xClear = true;
                            depth->Pending1xClearDepth = clearQuad.ClearDepthValue;
                            depth->Pending1xClearStencilMask = 0xFFU;
                            depth->Pending1xClearStencil = clearQuad.StencilValue;
                        } else if (depth->MsaaSamples > 1U && depth->MsaaMemory != nullptr) {
                            depth->PendingMsaaClear = true;
                            depth->PendingMsaaClearDepth = clearQuad.ClearDepthValue;
                            depth->PendingMsaaClearStencilMask = 0xFFU;
                            depth->PendingMsaaClearStencil = clearQuad.StencilValue;
                        }
                        depth->DepthClearValid = true;
                        depth->DepthClearDepth = clearQuad.ClearDepthValue;
                        depth->DepthClearStencilMask = 0xFFU;
                        depth->DepthClearStencil = clearQuad.StencilValue;
                        depth->DepthClearWidth = depthScissor.width;
                        depth->DepthClearHeight = depthScissor.height;
                    } else {
                        depth->DepthClearValid = false;
                    }
                }
                ++mCounters.PicaClearQuadsPromoted;
                ++mCounters.PicaClears;
                mDevice.Mark(Deko3d::Device::GpuMark::Fill);
                mDevice.Checkpoint("draw.clear_quad", target.Extent.Width, target.Extent.Height);
                return true;
            }
        }
    }
    const bool explicitUiDomainOrLayer =
        draw.CompositionDomain == Renderer3ds::PicaCompositionDomain::Ui ||
        draw.CompositionDomain == Renderer3ds::PicaCompositionDomain::Screen ||
        draw.Composition.Layer == Renderer3ds::PicaCompositionLayer::Ui;
    bool noted3dDrawForSplitGuard = false;
    if (needFxaaClass && merger.ColorMask != 0U && !isLowerPass) {
        const bool is3dWorld = Deko3d::IsPica3dWorldDrawForFxaa(draw, is2dUi, anyCopyReference);
        if (is3dWorld) {
            if (primaryTopViewport &&
                (Deko3d::PicaTargetMsaaShouldRearmOnPostTransfer3dDraw(
                     target.MsaaSamples, target.MsaaMemory != nullptr,
                     target.MsaaActive || target.MsaaPendingActivation,
                     target.SecondaryLowerScreen, target.RawCopy1xPending,
                     target.PresentedSinceLastRearm) ||
                 Deko3d::PicaTargetPostPassShouldRearmOnPostTransfer3dDraw(
                     target.SecondaryLowerScreen, target.FxaaAppliedSinceClear,
                     target.PresentedSinceLastRearm, FramePostPassActive()))) {
                Deko3d::RearmPicaTargetPostPass(target);
            }
            if (Deko3d::PicaTargetMsaaShouldActivateOnDraw(target.MsaaSamples, target.MsaaMemory != nullptr,
                                                           target.MsaaPendingActivation, true,
                                                           draw.FramebufferHeight, draw.ViewportHeight)) {
                ActivatePicaTargetMsaa(target, depth);
            }
            target.Saw3dDrawSinceClear = true;
            target.PostArmedByComposite = false;
            target.PostSplitGuard.Note3dDraw(primaryTopViewport, effectiveDepthTest, is2dUi);
            noted3dDrawForSplitGuard = true;
        } else if (!target.Saw3dDrawSinceClear &&
                   Deko3d::IsPicaSceneCompositeDrawForPost(anyCopyReference, copySourceUnprocessed3d, draw.DepthOnly,
                                                           viewport.X, viewport.Y, viewport.Width, viewport.Height,
                                                           target.Extent.Width, target.Extent.Height)) {
            // A fullscreen composite of a scene rendered elsewhere: the
            // pass runs on the next HUD draw (or at the transfer, post_nohud).
            target.Saw3dDrawSinceClear = true;
            target.PostArmedByComposite = true;
            ++mCounters.PicaPostCompositeArms;
        } else if (repaintsPassedScene) {
            // The repaint is a fullscreen 2D textured quad replacing the scene
            // (config/post_repaint): exit MSAA so it renders directly into 1x
            // Color without wasting 2x-4x fillrate or a second MSAA resolve.
            if (target.MsaaActive) {
                ResolvePicaTargetMsaaIfDirty(target, /*exitMsaa=*/true);
            }
        } else if (is2dUi && !(mPostRepaint && anyCopyReference) &&
                   !Deko3d::PicaDrawBlocksMsaaExitSplit(
                       depth != nullptr, draw.DepthOnly, merger.ColorMask,
                       draw.DepthWriteEnabled, draw.Stencil.Enabled, depthStencilInert,
                       draw.CompositionDomain, draw.Composition.Layer, draw.WidescreenPlacement,
                       effectiveDepthTest) &&
                   !Deko3d::IsPicaPostProcessDrawForFxaa(draw, merger.ColorMask, anyCopyReference,
                                                         viewport.X, viewport.Y, viewport.Width, viewport.Height,
                                                         dkScissor.width, dkScissor.height,
                                                         target.Extent.Width, target.Extent.Height)) {
            const bool needMsaaSplit = target.MsaaActive && target.Saw3dDrawSinceClear;
            const bool deferPostForRepaint = Deko3d::ShouldDeferPicaPostPassUntilRepaint(
                mPostRepaint, target.RepaintedSinceClear, mDevice.Frame(), target.LastRepaintFrame,
                target.RepaintsSinceClear, target.ExpectedRepaintsPerFrame);
            const bool skipOffscreenPost = Deko3d::ShouldSkipOffscreenPicaPostPass(
                mPostRepaint, target.HasPrimaryTopTransfer, target.PostArmedByComposite,
                mTargets.HasPrimaryTopTargetInNamespace(targetNamespace));
            const bool needPostPass =
                !deferPostForRepaint && !skipOffscreenPost &&
                PicaPostPassDue(target.Saw3dDrawSinceClear, target.FxaaAppliedSinceClear, FramePostPassActive());
            if ((needPostPass || needMsaaSplit) &&
                target.PostSplitGuard.ShouldDeferSplit(explicitUiDomainOrLayer)) {
                ++mCounters.PicaMsaaPostSplitDeferrals;
            } else if (needPostPass || needMsaaSplit) {
                target.PostSplitGuard.NoteDrawSplit(explicitUiDomainOrLayer);
                // The scene's depth: what the last 3D draws into this target bound
                // (including depth-only/stencil passes where mBoundTarget is nullptr,
                // or this HUD draw's own depth when nothing is bound).
                // mBoundDepth only ever holds a PicaDepthTarget (BindPicaTarget, BindPicaDepthOnly).
                const auto* boundDepthPtr = static_cast<const PicaDepthTarget*>(mBoundDepth);
                const bool boundDepthMatchesTarget =
                    boundDepthPtr != nullptr &&
                    (mBoundTarget == &target ||
                     (mBoundTarget == nullptr &&
                      boundDepthPtr->Alloc.Width == target.Alloc.Width &&
                      boundDepthPtr->Alloc.Height == target.Alloc.Height));
                PicaDepthTarget* sceneDepth =
                    boundDepthMatchesTarget
                        ? const_cast<PicaDepthTarget*>(boundDepthPtr)
                        : (depth != nullptr ? depth
                           : (target.LastDepthKey.has_value() ? mTargets.FindDepth(*target.LastDepthKey) : nullptr));
                if (needPostPass) {
                    ApplyTargetFxaa(target, sceneDepth);
                } else {
                    RecordPicaDepthProbes(target, sceneDepth);
                    ResolvePicaTargetMsaaIfDirty(target, /*exitMsaa=*/true);
                }
            }
        }
    }
    if (!noted3dDrawForSplitGuard && !isLowerPass && !target.SecondaryLowerScreen &&
        merger.ColorMask != 0U && primaryTopViewport && !explicitUiDomainOrLayer &&
        draw.WidescreenPlacement != 2U && (effectiveDepthTest || draw.Stencil.Enabled)) {
        target.PostSplitGuard.NotePostSplitDepth3dDraw(true, is2dUi);
    }
    const bool shouldActivateAuthoritativeMsaaDepth =
        Deko3d::PicaTargetMsaaShouldActivateForAuthoritativeDepth(
            isLowerPass, target.SecondaryLowerScreen, target.MsaaSamples, target.MsaaMemory != nullptr,
            target.MsaaActive, target.MsaaPendingActivation, depth != nullptr,
            depth != nullptr ? depth->MsaaSamples : uint8_t{1U},
            depth != nullptr && depth->MsaaMemory != nullptr,
            depth != nullptr && depth->MsaaAuthoritative,
            effectiveDepthTest, draw.Stencil.Enabled, draw.DepthWriteEnabled, is2dUi);
    const bool shouldReenterAuthoritativeMsaaDepth =
        Deko3d::PicaTargetMsaaShouldReenterForAuthoritativeDepth(
            isLowerPass, target.SecondaryLowerScreen, target.MsaaSamples, target.MsaaMemory != nullptr,
            target.MsaaActive, target.MsaaPendingActivation, depth != nullptr,
            depth != nullptr ? depth->MsaaSamples : uint8_t{1U},
            depth != nullptr && depth->MsaaMemory != nullptr,
            depth != nullptr && depth->MsaaAuthoritative,
            effectiveDepthTest, draw.Stencil.Enabled, draw.DepthWriteEnabled, is2dUi);
    const bool bindDepthOnlyForDraw = Deko3d::ShouldBindPicaDepthOnlyForDraw(noColorShader, depth != nullptr);
    if (!bindDepthOnlyForDraw) {
        if (shouldActivateAuthoritativeMsaaDepth) {
            ActivatePicaTargetMsaa(target, depth);
        } else if (shouldReenterAuthoritativeMsaaDepth) {
            (void)ReenterPicaTargetMsaaFrom1x(target);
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
    // The barriers that precede this draw are recorded and nothing of it has
    // written a render target yet: the one place a part 2 can go out without a
    // barrier of its own ("auto" / "aligned").
    MaybeSubmitAlignedScenePart(draw.DepthOnly);
    const bool bindDepthless = depth == nullptr || (depthStencilInert && (mBoundTarget != &target || mBoundDepth == nullptr));
    const uint8_t effectiveDrawSamples =
        (target.MsaaActive && target.MsaaSamples > 1U && target.MsaaMemory != nullptr &&
         (bindDepthless || (depth->MsaaSamples == target.MsaaSamples && depth->MsaaMemory != nullptr)))
            ? target.MsaaSamples
            : 1U;
    const bool wantAlphaToCoverage = Deko3d::ShouldEnablePicaMsaaAlphaToCoverage(
        effectiveDrawSamples, draw.DepthOnly, merger.ColorMask, draw.AlphaTestEnabled,
        draw.AlphaCompare, merger.BlendEnable, is2dUi, draw.FragmentOperationMode);
    // config/deko3d_cutout_prepass: the final two-pass decision of this draw,
    // now that its depth binding and alpha-to-coverage are known.
    Deko3d::PicaCutoutTwoPassInfo cutoutInfo = MakePicaCutoutTwoPassInfo(
        draw, program, merger, noColorShader, alphaEval.Outcome == Deko3d::PicaAlphaTestOutcome::AlwaysPass);
    cutoutInfo.HasDepth = depth != nullptr && !bindDepthless;
    cutoutInfo.AlphaToCoverage = wantAlphaToCoverage;
    cutoutInfo.AllowStrictDepthStencilTag = depth != nullptr && !bindDepthless && depth->StencilHighBitClean;
    cutoutInfo.AlphaOnlyStageReady = cutoutStages.AlphaOnly != nullptr;
    cutoutInfo.ColorStageReady = cutoutStages.Color != nullptr;
    const Deko3d::PicaCutoutTwoPassPlan cutoutPlan = Deko3d::PlanPicaCutoutTwoPass(cutoutInfo);
    const bool cutoutDryRunEligible =
        cutoutPlan.Reason == Deko3d::PicaCutoutTwoPassReason::SkippedOff &&
        Deko3d::ClassifyPicaCutoutTwoPassDryRun(cutoutInfo) == Deko3d::PicaCutoutTwoPassReason::TwoPass;
    mCounters.PicaCutoutTwoPass.NoteDraw(cutoutPlan.Reason, draw.VertexCount, cutoutDryRunEligible);
    if (depth != nullptr && !bindDepthless && !cutoutPlan.Use &&
        draw.Stencil.Enabled &&
        (draw.Stencil.WriteMask & Deko3d::kPicaCutoutStencilTagBit) != 0U &&
        (draw.Stencil.Fail != Renderer3ds::PicaStencilAction::Keep ||
         draw.Stencil.DepthFail != Renderer3ds::PicaStencilAction::Keep ||
         draw.Stencil.Pass != Renderer3ds::PicaStencilAction::Keep)) {
        depth->StencilHighBitClean = false;
    }
    if (bindDepthOnlyForDraw) {
        const bool depthUseMsaa =
            (effectiveDrawSamples > 1U || shouldActivateAuthoritativeMsaaDepth ||
             shouldReenterAuthoritativeMsaaDepth) &&
            depth->MsaaSamples > 1U && depth->MsaaMemory != nullptr;
        MaterializePendingPicaDepthClear(*depth, depthUseMsaa);
        BindPicaDepthOnly(*depth, depthUseMsaa);
        if (!depthStencilInert) {
            depth->DepthClearValid = false;
        }
    } else if (bindDepthless) {
        BindPicaTarget(target, nullptr, wantAlphaToCoverage);
    } else {
        BindPicaTarget(target, depth, wantAlphaToCoverage);
        if (!depthStencilInert) {
            depth->DepthClearValid = false;
        }
    }
    if (merger.ColorMask != 0U) {
        mTargets.BumpTargetWrite(target);
    }
    mDevice.Checkpoint("draw.target");

    const bool shadersWereValid = mDrawState.ShadersValid;
    const Deko3d::PicaShaderRebindPlan shaderRebind = Deko3d::PlanPicaShaderRebind(
        mDrawState.ShadersValid, mDrawState.VertexShader, mDrawState.FragmentShader,
        program.Vertex, program.Fragment);
    if (shaderRebind.BindVertex && shaderRebind.BindFragment) {
        const DkShader* shaders[] = {program.Vertex, program.Fragment};
        dkCmdBufBindShaders(cmd, DkStageFlag_Vertex | DkStageFlag_Fragment, shaders, 2);
        mDrawState.ShadersValid = true;
        mDrawState.VertexShader = program.Vertex;
        mDrawState.FragmentShader = program.Fragment;
    } else if (shaderRebind.BindVertex) {
        dkCmdBufBindShaders(cmd, DkStageFlag_Vertex, &program.Vertex, 1);
        mDrawState.VertexShader = program.Vertex;
    } else if (shaderRebind.BindFragment) {
        dkCmdBufBindShaders(cmd, DkStageFlag_Fragment, &program.Fragment, 1);
        mDrawState.FragmentShader = program.Fragment;
    }
    const bool fragmentLightingEnabled =
        draw.FragmentLightingEnabled || draw.FragmentFeatures.FragmentLightingEnabled;
    const uint8_t bumpTextureSlotMask =
        (draw.BumpTextureSlotMask != 0U)
            ? static_cast<uint8_t>(draw.BumpTextureSlotMask & 0x07U)
            : Deko3d::ComputePicaBumpTextureSlotMask(draw.FragmentFeatures);
    const bool vsIsPositionOnly =
        (draw.VertexShaderDialectFlags & Deko3d::kShaderDialectPositionOnly) != 0U;
    // Without the embedded geometry shader every lit draw classifies as SkippedOff.
    const uint8_t normquatGsMode =
        mPicaNormquatAlignGeometry != nullptr ? mNormquatGsMode : Deko3d::kDeko3dNormquatGsModeOff;
    const Deko3d::PicaNormquatGsReason normquatGsReason = Deko3d::ClassifyPicaNormquatAlignGeometryShader(
        normquatGsMode, noColorShader || vsIsPositionOnly, draw.DepthOnly, is2dUi,
        fragmentLightingEnabled, draw.NormquatCanonicalized, bumpTextureSlotMask,
        draw.Topology, draw.GlyphOutline, program.VertexStageUsedPreCanonFallback);
    mCounters.PicaNormquatGs.NoteDraw(normquatGsReason);
    const DkShader* wantGeom =
        Deko3d::PicaNormquatGsReasonBindsShader(normquatGsReason) ? mPicaNormquatAlignGeometry : nullptr;
    if (wantGeom != nullptr) {
        if (!shadersWereValid || mDrawState.GeometryShader != wantGeom || !mGeometryShaderBound) {
            dkCmdBufBindShaders(cmd, DkStageFlag_Geometry, &wantGeom, 1);
            mGeometryShaderBound = true;
            mDrawState.GeometryShader = wantGeom;
        }
    } else {
        UnbindPicaGeometryShaderIfActive(cmd);
    }
    mDevice.Checkpoint("draw.shaders");

    // Uniform buffers: an equal (address, bytes) pair is not bound again
    // (Deko3d::PicaUniformBindSlot; mDrawState.Reset() forgets both slots).
    if (res.VertexUniforms != DK_GPU_ADDR_INVALID &&
        mDrawState.VertexUbo.ShouldBind(res.VertexUniforms, res.VertexUniformBytes)) {
        dkCmdBufBindUniformBuffer(cmd, DkStage_Vertex, 0, res.VertexUniforms, res.VertexUniformBytes);
    }
    if (!noColorShader) {
        if (res.FragmentUniforms != DK_GPU_ADDR_INVALID &&
            mDrawState.FragmentUbo.ShouldBind(res.FragmentUniforms, res.FragmentUniformBytes)) {
            dkCmdBufBindUniformBuffer(cmd, DkStage_Fragment, 4, res.FragmentUniforms, res.FragmentUniformBytes);
        }
        // Only the span of texture units that changed (units 1 .. 3).
        const Deko3d::PicaSlotRun textureRun =
            Deko3d::PlanPicaSlotSpanRebind(mDrawState.TexturesValid, mDrawState.Textures, res.Textures);
        if (textureRun.Count != 0U) {
            dkCmdBufBindTextures(cmd, DkStage_Fragment, 1U + textureRun.First,
                                 res.Textures.data() + textureRun.First, textureRun.Count);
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
            if (!layoutMatched) {
                // Attribute state and buffer state each only when its own half
                // changed (Wave C4, Deko3d::PlanPicaVertexInputRebind).
                const Deko3d::PicaVertexInputRebindPlan inputRebind = Deko3d::PlanPicaVertexInputRebind(
                    mDrawState.VertexInputValid, DkAttribsEqual(mDrawState.Attribs, cached.DkAttribs),
                    mDrawState.ActiveBufferCount == bufferCount,
                    DkBuffersEqual(mDrawState.Buffers, cached.DkBuffers, bufferCount));
                if (inputRebind.BindAttribs) {
                    dkCmdBufBindVtxAttribState(cmd, cached.DkAttribs.data(),
                                               static_cast<uint32_t>(cached.DkAttribs.size()));
                    mDrawState.Attribs = cached.DkAttribs;
                }
                if (inputRebind.BindBuffers) {
                    dkCmdBufBindVtxBufferState(cmd, cached.DkBuffers.data(), bufferCount);
                    std::memcpy(mDrawState.Buffers.data(), cached.DkBuffers.data(),
                                bufferCount * sizeof(DkVtxBufferState));
                    mDrawState.ActiveBufferCount = static_cast<uint8_t>(bufferCount);
                }
                mDrawState.VertexInputValid = true;
            }
            mDrawState.VertexInputLayoutId = cached.DkLayoutId;
            BindPicaVtxBuffersElided(cmd, cached.DkExtents.data(), bufferCount);
            mDrawState.VertexInputCacheRevision = cached.CacheRevision;
        }
    } else {
        std::array<DkVtxAttribState, kPicaVertexAttributeCount> attributes;
        std::array<DkVtxBufferState, kPicaVertexAttributeCount> buffers;
        std::array<DkBufExtents, kPicaVertexAttributeCount> extents;
        const uint32_t bufferCount = FillDkVertexInputState(
            res.Vertices, res.VertexStream, mResources.ConstantAttribute(), attributes, buffers, extents);
        const Deko3d::PicaVertexInputRebindPlan inputRebind = Deko3d::PlanPicaVertexInputRebind(
            mDrawState.VertexInputValid, DkAttribsEqual(mDrawState.Attribs, attributes),
            mDrawState.ActiveBufferCount == bufferCount, DkBuffersEqual(mDrawState.Buffers, buffers, bufferCount));
        if (inputRebind.BindAttribs) {
            dkCmdBufBindVtxAttribState(cmd, attributes.data(), static_cast<uint32_t>(attributes.size()));
            mDrawState.Attribs = attributes;
        }
        if (inputRebind.BindBuffers) {
            dkCmdBufBindVtxBufferState(cmd, buffers.data(), bufferCount);
            std::memcpy(mDrawState.Buffers.data(), buffers.data(), bufferCount * sizeof(DkVtxBufferState));
            mDrawState.ActiveBufferCount = static_cast<uint8_t>(bufferCount);
        }
        if (inputRebind.BindAttribs || inputRebind.BindBuffers) {
            mDrawState.VertexInputValid = true;
            mDrawState.VertexInputLayoutId = 0U;
        }
        BindPicaVtxBuffersElided(cmd, extents.data(), bufferCount);
        mDrawState.VertexInputCacheRevision = 0U;
    }
    mDevice.Checkpoint("draw.vertex");

    // Output merger: blend, else the logic op (COPY = off).
    if (merger.BlendEnable) {
        const auto srcRgb = Deko3d::ResolvePicaBlendFactorForColorFormat(draw.Blend.SourceRgb, draw.FramebufferColorFormat);
        const auto dstRgb = Deko3d::ResolvePicaBlendFactorForColorFormat(draw.Blend.DestRgb, draw.FramebufferColorFormat);
        const auto srcAlpha = Deko3d::ResolvePicaBlendFactorForColorFormat(draw.Blend.SourceAlpha, draw.FramebufferColorFormat);
        const auto dstAlpha = Deko3d::ResolvePicaBlendFactorForColorFormat(draw.Blend.DestAlpha, draw.FramebufferColorFormat);
        const uint64_t blendKey = Deko3d::PackPicaBlendStateKey(
            static_cast<uint8_t>(draw.Blend.EquationRgb), static_cast<uint8_t>(draw.Blend.EquationAlpha),
            static_cast<uint8_t>(srcRgb), static_cast<uint8_t>(dstRgb),
            static_cast<uint8_t>(srcAlpha), static_cast<uint8_t>(dstAlpha));
        if (!mDrawState.BlendStateValid || mDrawState.BlendKey != blendKey) {
            DkBlendState blend{};
            dkBlendStateDefaults(&blend);
            blend.colorBlendOp = static_cast<DkBlendOp>(DekoBlendOp(draw.Blend.EquationRgb));
            blend.alphaBlendOp = static_cast<DkBlendOp>(DekoBlendOp(draw.Blend.EquationAlpha));
            blend.srcColorBlendFactor = static_cast<DkBlendFactor>(DekoBlendFactor(srcRgb));
            blend.dstColorBlendFactor = static_cast<DkBlendFactor>(DekoBlendFactor(dstRgb));
            blend.srcAlphaBlendFactor = static_cast<DkBlendFactor>(DekoBlendFactor(srcAlpha));
            blend.dstAlphaBlendFactor = static_cast<DkBlendFactor>(DekoBlendFactor(dstAlpha));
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
    // blend touches the target. Read-only-Z/S alpha-tested draws whose
    // fragment shader omitted `discard;` run exact 256-entry ROP alpha testing
    // here while keeping hardware Early-Z enabled.
    const bool alphaZeroDrop = mFrameAlphaZeroDropActive && merger.BlendEnable && merger.AlphaZeroKeepsDestination &&
                               !draw.DepthWriteEnabled && !draw.Stencil.Enabled && draw.FragmentOperationMode == 0U;
    if (alphaZeroDropOut != nullptr) {
        *alphaZeroDropOut = alphaZeroDrop;
    }
    if (alphaZeroDrop) {
        ++mCounters.PicaDrawsAlphaZeroDrop;
        mCounters.PicaDrawsAlphaZeroDropVertices += draw.VertexCount;
    }
    const bool shaderHasNoDiscard =
        (program.FragmentStageFlags & Deko3d::kShaderStageFlagNoDiscard) != 0U;
    if (!noColorShader) {
        if (!shaderHasNoDiscard) {
            ++mCounters.PicaNoEarlyZAlphaTestDraws;
            mCounters.PicaNoEarlyZAlphaTestVertices += draw.VertexCount;
        } else if (draw.AlphaTestEnabled &&
                   draw.AlphaCompare != Renderer3ds::PicaCompareFunction::Always &&
                   alphaEval.Outcome == Deko3d::PicaAlphaTestOutcome::AlwaysPass) {
            ++mCounters.PicaAlphaAlwaysPassDraws;
            mCounters.PicaAlphaAlwaysPassVertices += draw.VertexCount;
            if (alphaEval.Proof == Deko3d::PicaAlphaTestProofKind::Trivial) {
                ++mCounters.PicaAlphaAlwaysPassTrivialDraws;
            } else if (alphaEval.Proof == Deko3d::PicaAlphaTestProofKind::TevOpaqueTex) {
                ++mCounters.PicaAlphaAlwaysPassTexDraws;
            }
        }
        if (shaderWritesFragDepth) {
            ++mCounters.PicaNoEarlyZFragDepthDraws;
            mCounters.PicaNoEarlyZFragDepthVertices += draw.VertexCount;
            const float nearZ = draw.NearPlane;
            const float farZ = draw.NearPlane - draw.DepthRange;
            if (draw.WBuffering) {
                ++mCounters.PicaNoEarlyZFragDepthWBufDraws;
            } else if (draw.FragmentOperationMode == 3U) {
                ++mCounters.PicaNoEarlyZFragDepthShadowDraws;
            } else if (!std::isfinite(draw.DepthRange) || !std::isfinite(nearZ) || !std::isfinite(farZ) ||
                       nearZ < 0.0F || nearZ > 1.0F || farZ < 0.0F || farZ > 1.0F) {
                ++mCounters.PicaNoEarlyZFragDepthOorDraws;
            } else {
                ++mCounters.PicaNoEarlyZFragDepthInRangeDraws;
            }
            if (mExplicitDepthSampleCount < kMaxExplicitDepthSamples) [[unlikely]] {
                uint32_t rangeBits = 0U;
                uint32_t nearBits = 0U;
                std::memcpy(&rangeBits, &draw.DepthRange, sizeof(rangeBits));
                std::memcpy(&nearBits, &draw.NearPlane, sizeof(nearBits));
                const uint8_t flags = static_cast<uint8_t>((draw.WBuffering ? 1U : 0U) |
                                                           (draw.DepthTestEnabled ? 2U : 0U) |
                                                           (draw.DepthWriteEnabled ? 4U : 0U) |
                                                           (draw.AlphaTestEnabled ? 8U : 0U) |
                                                           ((draw.FragmentOperationMode & 0x0FU) << 4U));
                bool seen = false;
                for (uint32_t i = 0U; i < mExplicitDepthSampleCount; ++i) {
                    const ExplicitDepthSampleKey& s = mExplicitDepthSamples[i];
                    if (s.DepthRangeBits == rangeBits && s.NearPlaneBits == nearBits && s.Flags == flags) {
                        seen = true;
                        break;
                    }
                }
                if (!seen) {
                    mExplicitDepthSamples[mExplicitDepthSampleCount] = {rangeBits, nearBits, flags};
                    ++mExplicitDepthSampleCount;
                    Deko3d::Log("pica: explicit depth sample #%u: range=%.6f near=%.6f far=%.6f "
                                "wbuf=%d dtest=%d dwrite=%d atest=%d op=%u v=%u",
                                mExplicitDepthSampleCount,
                                static_cast<double>(draw.DepthRange),
                                static_cast<double>(nearZ),
                                static_cast<double>(farZ),
                                draw.WBuffering ? 1 : 0,
                                draw.DepthTestEnabled ? 1 : 0,
                                draw.DepthWriteEnabled ? 1 : 0,
                                draw.AlphaTestEnabled ? 1 : 0,
                                static_cast<unsigned>(draw.FragmentOperationMode),
                                draw.VertexCount);
                }
            }
        }
    }
    const Deko3d::PicaRopAlphaTestPlan ropAlpha = Deko3d::PlanPicaRopAlphaTest(
        shaderHasNoDiscard && !noColorShader, draw.AlphaTestEnabled, draw.AlphaCompare, draw.AlphaReference,
        draw.DepthWriteEnabled, stencilWrites, draw.FragmentOperationMode, alphaZeroDrop,
        /*postModifiesAlpha=*/false, draw.GlyphOutline > 0.0F,
        alphaEval.Outcome == Deko3d::PicaAlphaTestOutcome::AlwaysPass);
    const bool needAlphaRef = ropAlpha.DkAlphaCompareOp != static_cast<uint8_t>(DkCompareOp_Always) &&
                              ropAlpha.DkAlphaCompareOp != static_cast<uint8_t>(DkCompareOp_Never);
    if (needAlphaRef &&
        (!mDrawState.AlphaRefValid ||
         std::memcmp(&mDrawState.LastAlphaRef, &ropAlpha.AlphaRef, sizeof(float)) != 0)) {
        dkCmdBufSetAlphaRef(cmd, ropAlpha.AlphaRef);
        mDrawState.LastAlphaRef = ropAlpha.AlphaRef;
        mDrawState.AlphaRefValid = true;
    }
    const uint32_t colorStateKey =
        Deko3d::PackPicaColorStateKey(merger.BlendEnable, merger.LogicOp, ropAlpha.DkAlphaCompareOp);
    if (!mDrawState.OutputMergerValid || mDrawState.ColorStateKey != colorStateKey) {
        DkColorState colorState;
        dkColorStateDefaults(&colorState);
        if (merger.BlendEnable) {
            dkColorStateSetBlendEnable(&colorState, 0, true);
        } else {
            colorState.logicOp = static_cast<DkLogicOp>(merger.LogicOp);
        }
        colorState.alphaCompareOp = static_cast<DkCompareOp>(ropAlpha.DkAlphaCompareOp);
        dkCmdBufBindColorState(cmd, &colorState);
        mDrawState.ColorStateKey = colorStateKey;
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
    Deko3d::PicaDepthStencilStateInfo depthStencilInfo{};
    depthStencilInfo.DepthTestEnable = depthTestEnable;
    depthStencilInfo.DepthWriteEnable = draw.DepthWriteEnabled;
    depthStencilInfo.DkDepthCompareOp = depthCompare;
    depthStencilInfo.StencilEnable = draw.Stencil.Enabled;
    if (draw.Stencil.Enabled) {
        depthStencilInfo.StencilFail = static_cast<uint8_t>(draw.Stencil.Fail);
        depthStencilInfo.StencilDepthFail = static_cast<uint8_t>(draw.Stencil.DepthFail);
        depthStencilInfo.StencilPass = static_cast<uint8_t>(draw.Stencil.Pass);
        depthStencilInfo.StencilCompare = static_cast<uint8_t>(draw.Stencil.Compare);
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
    // Canonical state and key: without the depth test (no depth target here)
    // the depth write and compare op do not exist, so they do not rebind.
    const Deko3d::PicaDepthStencilStatePlan depthStencilPlan = Deko3d::PlanPicaDepthStencilState(depthStencilInfo);
    if (!mDrawState.DepthStencilValid || mDrawState.DepthStencilKey != depthStencilPlan.Key) {
        DkDepthStencilState depthStencil;
        dkDepthStencilStateDefaults(&depthStencil);
        depthStencil.depthTestEnable = depthStencilPlan.DepthTestEnable;
        depthStencil.depthWriteEnable = depthStencilPlan.DepthWriteEnable;
        depthStencil.depthCompareOp = static_cast<DkCompareOp>(depthStencilPlan.DkDepthCompareOp);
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
        mDrawState.DepthStencilKey = depthStencilPlan.Key;
    }

    // Clip at near/far like the PICA (GL disables GL_DEPTH_CLAMP here).
    const PicaCullPlan cull = PlanPicaCull(draw.CullMode, draw.FramebufferFlipped, mCullInvert);
    const DkFace dkCull = !cull.Enabled ? DkFace_None : (cull.CullFront ? DkFace_Front : DkFace_Back);
    const DkFrontFace dkFront = cull.FrontCcw ? DkFrontFace_CCW : DkFrontFace_CW;
    // A depth-only copy (PicaDrawView::DepthOnly, config/depth_prepass)
    // writes its depth pushed back by a few depth units; folded small PICA
    // polygon-offset draws (DepthRange == -1, small NearPlane) apply their
    // exact Z24S8 LSB offset in hardware before Early-Z and ZCULL.
    const bool enableDepthBias = draw.DepthOnly || depthViewport.UseDepthBias;
    const float depthBiasUnits = Deko3d::ComputeDeko3dDepthBiasConstantFactor(
        depthViewport, mDepthBiasScale, draw.DepthOnly);
    if (depthViewport.UseDepthBias) {
        ++mCounters.PicaDepthBiasFoldedDraws;
    }
    if (!mDrawState.RasterValid || mDrawState.CullMode != dkCull || mDrawState.FrontFace != dkFront ||
        mDrawState.DepthBias != enableDepthBias) {
        DkRasterizerState rasterizer;
        dkRasterizerStateDefaults(&rasterizer);
        rasterizer.depthClampEnable = 0;
        rasterizer.cullMode = dkCull;
        rasterizer.frontFace = dkFront;
        rasterizer.depthBiasEnableMask = enableDepthBias ? DkPolygonFlag_All : 0U;
        dkCmdBufBindRasterizerState(cmd, &rasterizer);
        mDrawState.RasterValid = true;
        mDrawState.CullMode = dkCull;
        mDrawState.FrontFace = dkFront;
        mDrawState.DepthBias = enableDepthBias;
    }
    if (enableDepthBias &&
        (!mDrawState.DepthBiasValueSet ||
         std::memcmp(&mDrawState.DepthBiasUnits, &depthBiasUnits, sizeof(float)) != 0)) {
        dkCmdBufSetDepthBias(cmd, depthBiasUnits, 0.0F, 0.0F);
        mDrawState.DepthBiasValueSet = true;
        mDrawState.DepthBiasUnits = depthBiasUnits;
    }
    mDevice.Checkpoint("draw.raster");

    // Written only when it differs from the viewport in place (mDrawState.HwViewport).
    ApplyDkViewport(cmd, viewport.X, viewport.Y, viewport.Width, viewport.Height, viewport.Near, viewport.Far);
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
    uint32_t firstIndex = 0U;
    if (draw.Indexed) {
        const DkIdxFormat idxFormat = res.IndexIs16Bit ? DkIdxFormat_Uint16 : DkIdxFormat_Uint8;
        // Wave C4: indices a whole number of indices above the bound address
        // within the same DkMemBlock are reached through firstIndex, without a
        // new bind; cross-block transitions (e.g. stream ring <-> geometry slab
        // or slab A <-> slab B) always rebind cleanly.
        const bool sameIndexBlock = Deko3d::PicaIndexBlocksMatch(
            mDrawState.IndexBlockBase, res.IndexBlockBase, DK_GPU_ADDR_INVALID);
        const Deko3d::PicaIndexBindPlan indexBind = Deko3d::PlanPicaIndexBind(
            mIndexBaseReuse, mDrawState.IndexValid, mDrawState.IndexBase, mDrawState.IndexFormat == idxFormat,
            res.IndexStream, indexSize, res.IndexBytes / indexSize, sameIndexBlock);
        if (indexBind.Rebind) {
            dkCmdBufBindIdxBuffer(cmd, idxFormat, res.IndexStream);
            mDrawState.IndexValid = true;
            mDrawState.IndexFormat = idxFormat;
            mDrawState.IndexBase = res.IndexStream;
            mDrawState.IndexBlockBase = res.IndexBlockBase;
        }
        firstIndex = indexBind.FirstIndex;
    }
    Deko3d::PicaZcullDrawInfo zcullInfo{};
    zcullInfo.ZcullEnabled = mDevice.ZcullEnabled();
    zcullInfo.HasBoundDepth = mBoundDepth != nullptr;
    if (mBoundDepth != nullptr) {
        const auto* boundDepth = static_cast<const PicaDepthTarget*>(mBoundDepth);
        zcullInfo.DepthImageId = mBoundDepthIsMsaa ? boundDepth->MsaaImageId : boundDepth->ImageId;
        zcullInfo.DepthIsMsaa = mBoundDepthIsMsaa;
    }
    zcullInfo.DepthTestEnabled = depthTestEnable;
    zcullInfo.DepthWriteEnabled = draw.DepthWriteEnabled;
    zcullInfo.DkDepthCompareOp = depthCompare;
    zcullInfo.ShaderWritesFragDepth =
        shaderWritesFragDepth || (mDepthBiasFoldMode == 2U && depthViewport.UseDepthBias);
    if (cutoutPlan.Use && cutoutPlan.UseStencilTag) {
        zcullInfo.StencilEnabled = true;
        zcullInfo.StencilWriteMask = Deko3d::kPicaCutoutStencilTagBit;
        zcullInfo.StencilFailOrDepthFailModifies = false;
    } else {
        zcullInfo.StencilEnabled = draw.Stencil.Enabled;
        zcullInfo.StencilWriteMask = draw.Stencil.WriteMask;
        zcullInfo.StencilFailOrDepthFailModifies =
            draw.Stencil.Fail != Renderer3ds::PicaStencilAction::Keep ||
            draw.Stencil.DepthFail != Renderer3ds::PicaStencilAction::Keep;
    }
    zcullInfo.AllowReadOnlyFlipSkip = mZcullFlipRoSkip;
    const Deko3d::PicaZcullDrawActions zcullActions = mZcullTracker.PrepareDraw(zcullInfo);
    if (zcullActions.InvalidateBefore) {
        dkCmdBufBarrier(cmd, DkBarrier_Fragments, DkInvalidateFlags_Zcull);
    }
    mCounters.PicaZcull.NoteDraw(zcullActions);

    const auto issueSinglePass = [&]() {
        if (draw.Indexed) {
            dkCmdBufDrawIndexed(cmd, primitive, res.IndexBytes / indexSize, 1, firstIndex, draw.BaseVertex, 0);
        } else {
            dkCmdBufDraw(cmd, primitive, draw.VertexCount, 1, 0, 0);
        }
    };
    const auto issueDraw = [&]() {
        if (!cutoutPlan.Use) [[likely]] {
            issueSinglePass();
            return;
        }
        // config/deko3d_cutout_prepass, pass 1: depth only. Everything bound
        // above is the single-pass state of the draw (its depth test and depth
        // write, no blending, ROP alpha test off); only the fragment stage, the
        // color mask, and (for strict Less/Greater) the stencil tag change.
        // The AlphaOnlyDiscard stage kills the fragments the draw's own stage
        // kills, without lighting them.
        dkCmdBufBindShaders(cmd, DkStageFlag_Fragment, &cutoutStages.AlphaOnly, 1);
        DkColorWriteState cutoutWrite;
        dkColorWriteStateDefaults(&cutoutWrite);
        dkColorWriteStateSetMask(&cutoutWrite, 0, 0U);
        dkCmdBufBindColorWriteState(cmd, &cutoutWrite);
        if (cutoutPlan.UseStencilTag) {
            DkDepthStencilState pass1Depth;
            dkDepthStencilStateDefaults(&pass1Depth);
            pass1Depth.depthTestEnable = true;
            pass1Depth.depthWriteEnable = true;
            pass1Depth.depthCompareOp = static_cast<DkCompareOp>(cutoutPlan.Pass1DkDepthCompareOp);
            pass1Depth.stencilTestEnable = true;
            pass1Depth.stencilFrontCompareOp = DkCompareOp_Always;
            pass1Depth.stencilFrontFailOp = DkStencilOp_Keep;
            pass1Depth.stencilFrontDepthFailOp = DkStencilOp_Keep;
            pass1Depth.stencilFrontPassOp = DkStencilOp_Replace;
            pass1Depth.stencilBackCompareOp = DkCompareOp_Always;
            pass1Depth.stencilBackFailOp = DkStencilOp_Keep;
            pass1Depth.stencilBackDepthFailOp = DkStencilOp_Keep;
            pass1Depth.stencilBackPassOp = DkStencilOp_Replace;
            dkCmdBufBindDepthStencilState(cmd, &pass1Depth);
            dkCmdBufSetStencil(cmd, DkFace_FrontAndBack, Deko3d::kPicaCutoutStencilTagBit,
                               Deko3d::kPicaCutoutStencilTagBit, Deko3d::kPicaCutoutStencilTagBit);
        }
        issueSinglePass();
        // Pass 2: the no-discard early-Z color stage on the depth of pass 1
        // (EQUAL, no depth write), with the exact ROP alpha test in place of
        // the discard. For strict Less/Greater, stencil Equal(0x80) -> Zero
        // rejects prior-draw Z-ties and clears bit 0x80 back to 0 immediately.
        dkCmdBufBindShaders(cmd, DkStageFlag_Fragment, &cutoutStages.Color, 1);
        dkColorWriteStateSetMask(&cutoutWrite, 0, merger.ColorMask);
        dkCmdBufBindColorWriteState(cmd, &cutoutWrite);
        DkDepthStencilState cutoutDepth;
        dkDepthStencilStateDefaults(&cutoutDepth);
        cutoutDepth.depthTestEnable = true;
        cutoutDepth.depthWriteEnable = false;
        cutoutDepth.depthCompareOp = static_cast<DkCompareOp>(cutoutPlan.Pass2DkDepthCompareOp);
        if (cutoutPlan.UseStencilTag) {
            cutoutDepth.stencilTestEnable = true;
            cutoutDepth.stencilFrontCompareOp = DkCompareOp_Equal;
            cutoutDepth.stencilFrontFailOp = DkStencilOp_Keep;
            cutoutDepth.stencilFrontDepthFailOp = DkStencilOp_Keep;
            cutoutDepth.stencilFrontPassOp = DkStencilOp_Zero;
            cutoutDepth.stencilBackCompareOp = DkCompareOp_Equal;
            cutoutDepth.stencilBackFailOp = DkStencilOp_Keep;
            cutoutDepth.stencilBackDepthFailOp = DkStencilOp_Keep;
            cutoutDepth.stencilBackPassOp = DkStencilOp_Zero;
        } else {
            cutoutDepth.stencilTestEnable = false;
        }
        dkCmdBufBindDepthStencilState(cmd, &cutoutDepth);
        DkColorState cutoutColor;
        dkColorStateDefaults(&cutoutColor);
        cutoutColor.logicOp = static_cast<DkLogicOp>(merger.LogicOp);
        cutoutColor.alphaCompareOp = static_cast<DkCompareOp>(cutoutPlan.Pass2DkAlphaCompareOp);
        dkCmdBufBindColorState(cmd, &cutoutColor);
        // Consecutive cutouts share their reference: set it only when it changes.
        if (!mDrawState.AlphaRefValid ||
            std::memcmp(&mDrawState.LastAlphaRef, &cutoutPlan.Pass2AlphaRef, sizeof(float)) != 0) {
            dkCmdBufSetAlphaRef(cmd, cutoutPlan.Pass2AlphaRef);
            mDrawState.LastAlphaRef = cutoutPlan.Pass2AlphaRef;
            mDrawState.AlphaRefValid = true;
        }
        // Pass 2 is a draw of its own for the ZCULL hazard tracker.
        Deko3d::PicaZcullDrawInfo cutoutZcull = zcullInfo;
        cutoutZcull.DepthTestEnabled = true;
        cutoutZcull.DepthWriteEnabled = false;
        cutoutZcull.DkDepthCompareOp = cutoutPlan.Pass2DkDepthCompareOp;
        const Deko3d::PicaZcullDrawActions cutoutZcullActions = mZcullTracker.PrepareDraw(cutoutZcull);
        if (cutoutZcullActions.InvalidateBefore) {
            dkCmdBufBarrier(cmd, DkBarrier_Fragments, DkInvalidateFlags_Zcull);
        }
        mCounters.PicaZcull.NoteDraw(cutoutZcullActions);
        issueSinglePass();
        // What is bound now, for the next draw's redundant-state checks.
        mDrawState.FragmentShader = cutoutStages.Color;
        mDrawState.ColorMask = merger.ColorMask;
        if (cutoutPlan.UseStencilTag) {
            mDrawState.DepthStencilValid = false;
            mDrawState.StencilDynamicValid = false;
        } else {
            Deko3d::PicaDepthStencilStateInfo cutoutDepthInfo{};
            cutoutDepthInfo.DepthTestEnable = true;
            cutoutDepthInfo.DkDepthCompareOp = cutoutPlan.Pass2DkDepthCompareOp;
            mDrawState.DepthStencilKey = Deko3d::PlanPicaDepthStencilState(cutoutDepthInfo).Key;
        }
        mDrawState.ColorStateKey =
            Deko3d::PackPicaColorStateKey(false, merger.LogicOp, cutoutPlan.Pass2DkAlphaCompareOp);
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
                            static_cast<float>(viewport.Width), static_cast<float>(viewport.Height),
                            viewport.Near, viewport.Far);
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
        // Wave C5: the parameter block and the triangle are constants, so the
        // copies an earlier outlined draw of this device frame streamed are
        // read again instead of being streamed once per outlined draw.
        const uint64_t solidStreamFrame = mDevice.Frame();
        bool solidStreamsReused = false;
        if (useTwoTierScale) {
            uint64_t solidParamsGpu = 0U;
            uint64_t solidVertsGpu = 0U;
            if (mDrawState.OutlineSolidParams.Find(solidStreamFrame, kSolidParamsBytes, solidParamsGpu) &&
                mDrawState.OutlineSolidVerts.Find(solidStreamFrame, static_cast<uint32_t>(sizeof(kSolidTri)),
                                                  solidVertsGpu)) {
                solidParams.Gpu = solidParamsGpu;
                solidVerts.Gpu = solidVertsGpu;
                solidStreamsReused = true;
            }
        }
        if (useTwoTierScale && !solidStreamsReused) {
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
                mDrawState.OutlineSolidParams.Remember(solidStreamFrame, solidParams.Gpu, kSolidParamsBytes);
                mDrawState.OutlineSolidVerts.Remember(solidStreamFrame, solidVerts.Gpu,
                                                      static_cast<uint32_t>(sizeof(kSolidTri)));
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
                mDrawState.VtxExtents.Invalidate();
                UnbindPicaGeometryShaderIfActive(cmd);
                const DkShader* uiShaders[] = {mUiSolidVertex, mUiSolidFragment};
                dkCmdBufBindShaders(cmd, DkStageFlag_Vertex | DkStageFlag_Fragment, uiShaders, 2);
                dkCmdBufBindUniformBuffer(cmd, DkStage_Vertex, 0, solidParams.Gpu, kSolidParamsBytes);
            };
            const auto rebindPicaPipeline = [&]() {
                const DkShader* picaShaders[] = {program.Vertex, program.Fragment};
                dkCmdBufBindShaders(cmd, DkStageFlag_Vertex | DkStageFlag_Fragment, picaShaders, 2);
                if (res.VertexUniforms != DK_GPU_ADDR_INVALID) {
                    dkCmdBufBindUniformBuffer(cmd, DkStage_Vertex, 0, res.VertexUniforms, res.VertexUniformBytes);
                    (void)mDrawState.VertexUbo.ShouldBind(res.VertexUniforms, res.VertexUniformBytes);
                } else {
                    // The helper's parameter block stays in vertex slot 0.
                    mDrawState.VertexUbo.Invalidate();
                }
                if (res.CachedGeometry != nullptr) {
                    const PicaCachedGeometry& cached = *res.CachedGeometry;
                    dkCmdBufBindVtxAttribState(cmd, cached.DkAttribs.data(),
                                               static_cast<uint32_t>(cached.DkAttribs.size()));
                    dkCmdBufBindVtxBufferState(cmd, cached.DkBuffers.data(), cached.DkBufferCount);
                    dkCmdBufBindVtxBuffers(cmd, 0, cached.DkExtents.data(), cached.DkBufferCount);
                    mDrawState.VtxExtents.NoteAllBound(cached.DkExtents.data(), cached.DkBufferCount);
                } else {
                    std::array<DkVtxAttribState, kPicaVertexAttributeCount> attributes;
                    std::array<DkVtxBufferState, kPicaVertexAttributeCount> buffers;
                    std::array<DkBufExtents, kPicaVertexAttributeCount> extents;
                    const uint32_t bufferCount = FillDkVertexInputState(
                        res.Vertices, res.VertexStream, mResources.ConstantAttribute(), attributes, buffers, extents);
                    dkCmdBufBindVtxAttribState(cmd, attributes.data(), static_cast<uint32_t>(attributes.size()));
                    dkCmdBufBindVtxBufferState(cmd, buffers.data(), bufferCount);
                    dkCmdBufBindVtxBuffers(cmd, 0, extents.data(), bufferCount);
                    mDrawState.VtxExtents.NoteAllBound(extents.data(), bufferCount);
                }
                DkDepthStencilState picaDepth;
                dkDepthStencilStateDefaults(&picaDepth);
                picaDepth.depthTestEnable = depthStencilPlan.DepthTestEnable;
                picaDepth.depthWriteEnable = depthStencilPlan.DepthWriteEnable;
                picaDepth.depthCompareOp = static_cast<DkCompareOp>(depthStencilPlan.DkDepthCompareOp);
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
                picaRaster.depthBiasEnableMask = enableDepthBias ? DkPolygonFlag_All : 0U;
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
                        static_cast<float>(viewport.Width), static_cast<float>(viewport.Height),
                        viewport.Near, viewport.Far);
        const auto srcRgb = Deko3d::ResolvePicaBlendFactorForColorFormat(draw.Blend.SourceRgb, draw.FramebufferColorFormat);
        const auto dstRgb = Deko3d::ResolvePicaBlendFactorForColorFormat(draw.Blend.DestRgb, draw.FramebufferColorFormat);
        const auto srcAlpha = Deko3d::ResolvePicaBlendFactorForColorFormat(draw.Blend.SourceAlpha, draw.FramebufferColorFormat);
        const auto dstAlpha = Deko3d::ResolvePicaBlendFactorForColorFormat(draw.Blend.DestAlpha, draw.FramebufferColorFormat);
        DkBlendState blend{};
        dkBlendStateDefaults(&blend);
        blend.colorBlendOp = static_cast<DkBlendOp>(DekoBlendOp(draw.Blend.EquationRgb));
        blend.alphaBlendOp = static_cast<DkBlendOp>(DekoBlendOp(draw.Blend.EquationAlpha));
        blend.srcColorBlendFactor = static_cast<DkBlendFactor>(DekoBlendFactor(srcRgb));
        blend.dstColorBlendFactor = static_cast<DkBlendFactor>(DekoBlendFactor(dstRgb));
        blend.srcAlphaBlendFactor = static_cast<DkBlendFactor>(DekoBlendFactor(srcAlpha));
        blend.dstAlphaBlendFactor = static_cast<DkBlendFactor>(DekoBlendFactor(dstAlpha));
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
        colorState.alphaCompareOp = static_cast<DkCompareOp>(ropAlpha.DkAlphaCompareOp);
        if (needAlphaRef) {
            dkCmdBufSetAlphaRef(cmd, ropAlpha.AlphaRef);
            mDrawState.LastAlphaRef = ropAlpha.AlphaRef;
            mDrawState.AlphaRefValid = true;
        }
        dkCmdBufBindColorState(cmd, &colorState);
        mDrawState.ColorStateKey = Deko3d::PackPicaColorStateKey(true, merger.LogicOp, ropAlpha.DkAlphaCompareOp);
    }
    issueDraw();
    mDevice.NoteRenderTargetWrite();
    if (target.HwCompressed && merger.ColorMask != 0U) {
        mDevice.NoteCompressedTargetWrite();
    }
    if (mBoundDepth != nullptr && !depthStencilInert) {
        const auto* boundDepth = static_cast<const PicaDepthTarget*>(mBoundDepth);
        if (mBoundDepthIsMsaa ? boundDepth->MsaaHwCompressed : boundDepth->HwCompressed) {
            mDevice.NoteCompressedTargetWrite();
        }
        if (depth != nullptr && mBoundDepth == depth && mBoundDepthIsMsaa) {
            depth->MsaaAuthoritative = true;
        }
    }
    if (mBoundTargetIsMsaa && merger.ColorMask != 0U) {
        target.MsaaColorDirty = true;
        const int32_t vx0 = std::max<int32_t>(viewport.X, static_cast<int32_t>(dkScissor.x));
        const int32_t vy0 = std::max<int32_t>(viewport.Y, static_cast<int32_t>(dkScissor.y));
        const int32_t vx1 = std::min<int32_t>(viewport.X + viewport.Width,
                                              static_cast<int32_t>(dkScissor.x + dkScissor.width));
        const int32_t vy1 = std::min<int32_t>(viewport.Y + viewport.Height,
                                              static_cast<int32_t>(dkScissor.y + dkScissor.height));
        if (vx1 > vx0 && vy1 > vy0) {
            if (!target.MsaaDrawnBoundsValid) {
                target.MsaaDrawnMinX = vx0;
                target.MsaaDrawnMinY = vy0;
                target.MsaaDrawnMaxX = vx1;
                target.MsaaDrawnMaxY = vy1;
                target.MsaaDrawnBoundsValid = true;
            } else {
                target.MsaaDrawnMinX = std::min(target.MsaaDrawnMinX, vx0);
                target.MsaaDrawnMinY = std::min(target.MsaaDrawnMinY, vy0);
                target.MsaaDrawnMaxX = std::max(target.MsaaDrawnMaxX, vx1);
                target.MsaaDrawnMaxY = std::max(target.MsaaDrawnMaxY, vy1);
            }
        }
    } else if (Deko3d::PicaTargetMsaaShouldRecord1xDraw(isLowerPass, target.MsaaActive, target.MsaaSamples,
                                                       target.MsaaMemory != nullptr, merger.ColorMask)) {
        if (target.MsaaPendingActivation) {
            target.MsaaPendingColorClear = false;
            target.MsaaHas1xBackdrop = true;
        } else {
            target.Saw1xColorDrawSinceMsaaExit = true;
        }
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
    ResolvePicaTargetMsaaIfDirty(*rawTargets.SourceTarget, false, /*fullExtent=*/true);
    for (const auto& [dstKey, dstTarget] : rawTargets.DestinationUpdates) {
        (void)dstKey;
        if (dstTarget != nullptr && (dstTarget->MsaaColorDirty || dstTarget->Pending1xColorClear)) {
            ResolvePicaTargetMsaaIfDirty(*dstTarget, /*exitMsaa=*/true, /*fullExtent=*/true);
        }
    }
    bool rawCopyTargetRebound = false;
    if (!mTargets.CaptureRawCopy(transfer, rawTargets, std::move(plan), &rawCopyTargetRebound, &why)) {
        if (mCounters.PicaTransfersRejected++ < 10U) {
            Deko3d::Log("raw copy failed: %s", why.c_str());
        }
        if (error != nullptr) {
            *error = why;
        }
        return false;
    }
    if (rawCopyTargetRebound || !rawTargets.RetiredTargets.empty()) {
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
        if (mAllowMissingSourceAfterReset) {
            if (mCounters.PicaTransfersRejected++ < 10U) {
                Deko3d::Log("copy transfer skipped after target reset: %s (ns %llu, %08x %ux%u -> %08x, flags %08x, refs %zu)",
                            why.c_str(), static_cast<unsigned long long>(transfer.RenderTargetNamespace),
                            transfer.InputPhysicalAddress, transfer.InputWidth, transfer.InputHeight,
                            transfer.OutputPhysicalAddress, transfer.Flags, transfer.InputCopyReferences.size());
            }
            return true;
        }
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

bool GfxRenderingAPIDeko3d::ReadPicaDisplayTransferBytes(const GfxNativePicaDisplayTransferView& transfer,
                                                         uint32_t physicalAddress, std::span<uint8_t> bytes,
                                                         std::string* error) {
    if (bytes.empty()) {
        return true;
    }
    if (!mDeviceReady) {
        if (error != nullptr) {
            *error = "deko3d device not ready for display transfer readback";
        }
        return false;
    }
    const bool flipVertically = (transfer.Flags & 1U) != 0U;
    const bool inputLinear = (transfer.Flags & 2U) != 0U;
    const bool dontSwizzle = (transfer.Flags & 0x20U) != 0U;
    const uint32_t outputFormat = (transfer.Flags >> 12U) & 7U;
    const uint32_t scaling = (transfer.Flags >> 24U) & 3U;
    const bool outputTiled = (inputLinear != dontSwizzle);
    const uint32_t outW = transfer.OutputWidth;
    const uint32_t outH = transfer.OutputHeight;
    if (outW == 0U || outH == 0U || outputFormat > 4U || scaling > 2U ||
        (outputTiled && ((outW & 7U) != 0U || (outH & 7U) != 0U))) {
        if (error != nullptr) {
            *error = "PICA display transfer readback format or extent is unsupported";
        }
        return false;
    }
    const uint32_t bpp = Deko3d::PicaColorBytesPerPixel(static_cast<uint8_t>(outputFormat));
    const uint64_t totalOutBytes = uint64_t{outW} * outH * bpp;
    if (physicalAddress < transfer.OutputPhysicalAddress ||
        uint64_t{physicalAddress - transfer.OutputPhysicalAddress} + bytes.size() > totalOutBytes) {
        if (error != nullptr) {
            *error = "PICA display transfer readback range is outside output buffer";
        }
        return false;
    }
    EnsureFrame();
    const size_t sliceOffset = static_cast<size_t>(physicalAddress - transfer.OutputPhysicalAddress);
    if (mLastDisplayReadback.Frame == mDevice.Frame() &&
        mLastDisplayReadback.TargetNamespace == transfer.RenderTargetNamespace &&
        mLastDisplayReadback.OutputAddress == transfer.OutputPhysicalAddress &&
        mLastDisplayReadback.CompletionId == transfer.CompletionId &&
        mLastDisplayReadback.OutputWidth == transfer.OutputWidth &&
        mLastDisplayReadback.OutputHeight == transfer.OutputHeight &&
        mLastDisplayReadback.Flags == transfer.Flags &&
        mLastDisplayReadback.Bytes.size() == totalOutBytes) {
        std::memcpy(bytes.data(), mLastDisplayReadback.Bytes.data() + sliceOffset, bytes.size());
        return true;
    }

    PicaDisplay* display = mTargets.FindDisplay(transfer.RenderTargetNamespace, transfer.OutputPhysicalAddress);
    const auto [sourceKey, sourceTarget] =
        mTargets.FindColor(transfer.RenderTargetNamespace, transfer.InputPhysicalAddress, transfer.InputWidth,
                           transfer.InputHeight, transfer.InputLineOffset, transfer.OutputHeight, scaling);

    const DkImageView* srcView = nullptr;
    DkImageRect srcRect{};
    const char* srcKind = "none";

    const auto selectDisplay = [&](PicaDisplay& disp, const char* kindLabel) noexcept -> bool {
        if (disp.ContentWidth == 0U || disp.ContentHeight == 0U) {
            return false;
        }
        srcView = &disp.View;
        srcRect = {0U, 0U, 0U, disp.ContentWidth, disp.ContentHeight, 1U};
        srcKind = kindLabel;
        return true;
    };
    const auto selectLiveTarget = [&](const char* kindLabel) -> bool {
        if (sourceKey == nullptr || sourceTarget == nullptr) {
            return false;
        }
        const PicaTransferPlan plan = PlanPicaTransfer(
            transfer, sourceKey->Width, sourceKey->Height, sourceTarget->Extent.Scale,
            sourceTarget->Extent.ScaleY, sourceTarget->Extent.Width, sourceTarget->Extent.Height,
            sourceTarget->Alloc.Scale, sourceTarget->Alloc.ScaleY, sourceTarget->Extent.SsaaHalfX);
        if (!plan.Valid) {
            return false;
        }
        ResolvePicaTargetMsaaIfDirty(*sourceTarget, false);
        srcView = &sourceTarget->ColorView;
        srcRect = {0U, plan.SourceY, 0U, plan.SourceWidth, plan.SourceHeight, 1U};
        srcKind = kindLabel;
        return true;
    };

    // 1. Exact captured PicaDisplay snapshot for this CompletionId.
    if (display != nullptr && transfer.CompletionId != 0U && display->LastCompletionId == transfer.CompletionId) {
        (void)selectDisplay(*display, "display_exact");
    }
    // 2. Exact live PicaTarget matching direct scanout, pending CoW snapshot, or
    //    unpresented transfer on the unmodified target version.
    if (srcView == nullptr && sourceTarget != nullptr) {
        const bool matchesPendingSnap =
            sourceTarget->PendingDirectSnapshot.has_value() &&
            sourceTarget->PendingDirectSnapshot->OutputAddress == transfer.OutputPhysicalAddress &&
            (transfer.CompletionId == 0U ||
             sourceTarget->PendingDirectSnapshot->CompletionId == transfer.CompletionId) &&
            sourceTarget->PendingDirectSnapshot->CapturedVersion == sourceTarget->Version;
        const bool matchesPrimaryDirect =
            mLastDirectPrimaryScanout.Valid &&
            mLastDirectPrimaryScanout.TargetNamespace == transfer.RenderTargetNamespace &&
            mLastDirectPrimaryScanout.OutputAddress == transfer.OutputPhysicalAddress &&
            (transfer.CompletionId == 0U || mLastDirectPrimaryScanout.CompletionId == transfer.CompletionId) &&
            mLastDirectPrimaryScanout.SourceVersion == sourceTarget->Version;
        const bool matchesOverlayDirect =
            mLastDirectOverlayScanout.Valid &&
            mLastDirectOverlayScanout.TargetNamespace == transfer.RenderTargetNamespace &&
            mLastDirectOverlayScanout.OutputAddress == transfer.OutputPhysicalAddress &&
            (transfer.CompletionId == 0U || mLastDirectOverlayScanout.CompletionId == transfer.CompletionId) &&
            mLastDirectOverlayScanout.SourceVersion == sourceTarget->Version;
        const bool matchesUnpresentedLive =
            transfer.CompletionId != 0U &&
            sourceTarget->LastUnpresentedTransferCompletionId == transfer.CompletionId &&
            sourceTarget->LastUnpresentedTransferOutputAddress == transfer.OutputPhysicalAddress &&
            sourceTarget->LastUnpresentedTransferVersion == sourceTarget->Version;
        if (matchesPendingSnap || matchesPrimaryDirect || matchesOverlayDirect || matchesUnpresentedLive) {
            (void)selectLiveTarget("target_exact");
        }
    }
    // 3. Existing PicaDisplay for this output address (preserved snapshot before
    //    a shared color target was overwritten by another screen).
    if (srcView == nullptr && display != nullptr) {
        (void)selectDisplay(*display, "display_fallback");
    }
    // 4. Live PicaTarget fallback (e.g. exclusive direct-scanout target without
    //    an allocated PicaDisplay).
    if (srcView == nullptr && sourceTarget != nullptr) {
        (void)selectLiveTarget("target_fallback");
    }
    if (srcView == nullptr) {
        if (error != nullptr) {
            *error = "PICA display transfer GPU surface not found for readback";
        }
        return false;
    }

    std::vector<uint8_t> encoded;
    if (!mTargets.ReadViewAsPicaFramebuffer(*srcView, srcRect, outW, outH, static_cast<uint8_t>(outputFormat),
                                            outputTiled, flipVertically, encoded, error)) {
        return false;
    }
    if (encoded.size() != totalOutBytes) {
        if (error != nullptr) {
            *error = "PICA display transfer readback encoded size mismatch";
        }
        return false;
    }
    std::memcpy(bytes.data(), encoded.data() + sliceOffset, bytes.size());
    mLastDisplayReadback = {
        mDevice.Frame(),
        transfer.RenderTargetNamespace,
        transfer.OutputPhysicalAddress,
        transfer.CompletionId,
        transfer.OutputWidth,
        transfer.OutputHeight,
        transfer.Flags,
        std::move(encoded),
    };
    if (mCounters.PicaDisplayReadbacks++ < 8U) {
        Deko3d::Log("targets: display transfer readback #%llu via %s (ns %llu, cid %llu, %08x -> %08x %ux%u fmt=%u %s)",
                    static_cast<unsigned long long>(mCounters.PicaDisplayReadbacks), srcKind,
                    static_cast<unsigned long long>(transfer.RenderTargetNamespace),
                    static_cast<unsigned long long>(transfer.CompletionId), transfer.InputPhysicalAddress,
                    transfer.OutputPhysicalAddress, outW, outH, outputFormat, outputTiled ? "tiled" : "linear");
    }
    return true;
}

bool GfxRenderingAPIDeko3d::SubmitPicaDirectTargetCopyDisplayTransfer(
    const GfxNativePicaDisplayTransferView& transfer, std::string* error) {
    ++mCalls.Transfers;
    if (!mDeviceReady) {
        if (transfer.MaterializeGuest && mPhysicalMemoryComplete && !mPhysicalMemoryComplete(transfer.CompletionId)) {
            if (error != nullptr) {
                *error = "direct target copy display transfer completion failed";
            }
            return false;
        }
        return true;
    }
    EnsureFrame();
    bool needsGuestComplete = false;
    if (mTargets.CheckHandledDirectTargetCopy(transfer, needsGuestComplete)) {
        if (needsGuestComplete && mPhysicalMemoryComplete && !mPhysicalMemoryComplete(transfer.CompletionId)) {
            if (error != nullptr) {
                *error = "direct target copy display transfer completion failed";
            }
            return false;
        }
        return true;
    }
    PicaRawCopy::DirectTargetCopyDisplayTransferPlan plan;
    std::string why;
    if (!PicaRawCopy::PlanDirectTargetCopyDisplayTransfer(transfer, plan, &why)) {
        if (mCounters.PicaTransfersRejected++ < 10U) {
            Deko3d::Log("direct target copy rejected: %s (ns %llu, %08x %ux%u -> %08x %ux%u, flags %08x)", why.c_str(),
                        static_cast<unsigned long long>(transfer.RenderTargetNamespace), transfer.InputPhysicalAddress,
                        transfer.InputWidth, transfer.InputHeight, transfer.OutputPhysicalAddress,
                        transfer.OutputWidth, transfer.OutputHeight, transfer.Flags);
        }
        if (error != nullptr) {
            *error = why;
        }
        return false;
    }
    const auto [sourceKey, sourceTarget] =
        mTargets.FindColor(transfer.RenderTargetNamespace, transfer.InputPhysicalAddress, transfer.InputWidth,
                           transfer.InputHeight, transfer.InputLineOffset, transfer.OutputHeight,
                           (transfer.Flags >> 24U) & 3U);
    if (sourceKey == nullptr || sourceTarget == nullptr) {
        if (mAllowMissingSourceAfterReset) {
            return true;
        }
        if (!Deko3d::ShouldTreatMissingTransferSourceAsFatal(mAllowMissingSourceAfterReset, false)) {
            if (mCounters.PicaTransfersRejected++ < 10U) {
                Deko3d::Log("direct target copy skipped: source is missing (ns %llu, %08x %ux%u -> %08x %ux%u)",
                            static_cast<unsigned long long>(transfer.RenderTargetNamespace),
                            transfer.InputPhysicalAddress, transfer.InputWidth, transfer.InputHeight,
                            transfer.OutputPhysicalAddress, transfer.OutputWidth, transfer.OutputHeight);
            }
            return true;
        }
        if (error != nullptr) {
            *error = "direct target copy source is missing";
        }
        return false;
    }
    ApplyPendingPicaColorFills(*sourceKey, *sourceTarget);
    PicaTargets::DirectCopyMsaaShader msaaShader{};
    bool useDirectMsaa =
        Deko3d::ShouldUseDirectCopyMsaaDownsample(
            sourceTarget->MsaaActive, sourceTarget->MsaaSamples, sourceTarget->MsaaColorDirty,
            plan.HorizontalShift, plan.VerticalShift) &&
        sourceTarget->MsaaMemory != nullptr &&
        mScanoutVertex != nullptr && mScanoutDirectCopyMsaaFragment != nullptr;
    if (useDirectMsaa) {
        const uint32_t msaaSlot = mTargets.EnsureColorMsaaSampleSlot(*sourceTarget);
        if (msaaSlot < PicaResources::kMaxImages) {
            MarkDrawRun();
            UnbindPicaGeometryShaderIfActive(mDevice.Cmd());
            msaaShader.Vertex = mScanoutVertex;
            msaaShader.Fragment = mScanoutDirectCopyMsaaFragment;
            msaaShader.MsaaImageSlot = msaaSlot;
            msaaShader.NearestSampler = mNearestClampSampler;
            msaaShader.CodeWritten = mShaders.TakeCodeWritten();
        } else {
            useDirectMsaa = false;
        }
    }
    if (!useDirectMsaa) {
        // Resolve dirty hardware MSAA into 1x ColorView while keeping MsaaActive
        // intact (zero MSAA exit/re-enter penalty for subsequent scene/bloom draws).
        ResolvePicaTargetMsaaIfDirty(*sourceTarget, /*exitMsaa=*/false, /*fullExtent=*/false);
    }
    bool targetRebound = false;
    if (!mTargets.CaptureDirectTargetCopyDisplayTransfer(
            transfer, *sourceKey, *sourceTarget, plan, &targetRebound, &why,
            useDirectMsaa ? &msaaShader : nullptr)) {
        if (mCounters.PicaTransfersRejected++ < 10U) {
            Deko3d::Log("direct target copy failed: %s", why.c_str());
        }
        if (error != nullptr) {
            *error = why;
        }
        return false;
    }
    if (targetRebound) {
        const bool swizzleSet = mDrawState.ViewportSwizzleSet;
        mBoundTarget = nullptr;
        mBoundDepth = nullptr;
        mBoundTargetIsMsaa = false;
        mBoundDepthIsMsaa = false;
        if (useDirectMsaa) {
            mDrawState.Reset();
            mDrawState.ViewportSwizzleSet = swizzleSet;
        } else {
            mDrawState.MultisampleValid = false;
            mDrawState.ScissorValid = false;
            mDrawState.TexturesValid = false;
        }
    }
    if (transfer.MaterializeGuest && mPhysicalMemoryComplete && !mPhysicalMemoryComplete(transfer.CompletionId)) {
        if (error != nullptr) {
            *error = "direct target copy display transfer completion failed";
        }
        return false;
    }
    ++mCounters.PicaTransfers;
    return true;
}

bool GfxRenderingAPIDeko3d::SubmitPicaDisplayTransfer(const GfxNativePicaDisplayTransferView& transfer,
                                                      std::string* error) {
    if (transfer.TextureCopyBytes != 0U) {
        return SubmitPicaRawTextureCopy(transfer, error);
    }
    if (!transfer.InputCopyReferences.empty()) {
        return SubmitPicaCopyDisplayTransfer(transfer, error);
    }
    if (transfer.DirectTargetCopy) {
        return SubmitPicaDirectTargetCopyDisplayTransfer(transfer, error);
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
        if (!Deko3d::ShouldTreatMissingTransferSourceAsFatal(mAllowMissingSourceAfterReset, false)) {
            if (mCounters.PicaTransfersRejected++ < 10U) {
                Deko3d::Log("transfer skipped: PICA display transfer source is missing "
                            "(ns %llu, %08x %ux%u+%u -> %08x %ux%u, flags %08x)",
                            static_cast<unsigned long long>(transfer.RenderTargetNamespace),
                            transfer.InputPhysicalAddress, transfer.InputWidth, transfer.InputHeight,
                            transfer.InputLineOffset, transfer.OutputPhysicalAddress,
                            transfer.OutputWidth, transfer.OutputHeight, transfer.Flags);
            }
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
        if (transfer.CompletionId != 0U) {
            source->LastUnpresentedTransferCompletionId = transfer.CompletionId;
            source->LastUnpresentedTransferOutputAddress = transfer.OutputPhysicalAddress;
            source->LastUnpresentedTransferVersion = source->Version;
        }
        // Plain (non-raw-copy, non-chained) display transfers only populate
        // scanout-only PicaDisplay images. Non-LCD targets (e.g. 2x2 VRAM
        // downscales such as 256x200 or 32x64, or tiled outputs) are never
        // presented, so skip their offscreen blit and DkBarrier_Full pair while
        // counting and logging the first 10 skips for diagnosis.
        if (mCounters.PicaTransfersNonLcdSkipped++ < 10U) {
            Deko3d::Log("transfer skipped: non-presented non-LCD plain transfer "
                        "(ns %llu, %08x %ux%u+%u -> %08x %ux%u, flags %08x)",
                        static_cast<unsigned long long>(transfer.RenderTargetNamespace),
                        transfer.InputPhysicalAddress, transfer.InputWidth, transfer.InputHeight,
                        transfer.InputLineOffset, transfer.OutputPhysicalAddress,
                        plan.OutputWidth, plan.OutputHeight, transfer.Flags);
        }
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
    if (promotedToPrimaryTop) {
        mLastPrimaryTopFlip = plan.Flip;
    }
    if (promotedToPrimaryTop && key->Width == 256U && key->Height == 416U) {
        const bool hasFloatSource = transfer.ScanoutSourceWidth > 0.0F || transfer.ScanoutSourceHeight > 0.0F;
        const Deko3d::PicaRect readRect = Deko3d::PlanPicaTransferReadRect(
            plan, source->Extent.Width, source->Extent.Height,
            hasFloatSource ? 0U : transfer.ScanoutCropX,
            hasFloatSource ? 0U : transfer.ScanoutCropY,
            hasFloatSource ? 0U : transfer.ScanoutCropWidth,
            hasFloatSource ? 0U : transfer.ScanoutCropHeight);
        if (readRect.Width > 0 && readRect.Height > 0) {
            source->PrimaryTransferRect = readRect;
            source->PrimaryTransferRectValid = true;
        }
    }
    const bool secondaryLowerNow =
        !promotedToPrimaryTop &&
        (source->SecondaryLowerScreen || plan.OutputHeight <= 320U);
    if (Deko3d::PicaTransferNeedsNoHudPostPass(
            mPostNoHud, secondaryLowerNow, source->Saw3dDrawSinceClear, source->FxaaAppliedSinceClear,
            transfer.PresentationMode == GfxNativePicaPresentationMode::Replace, FramePostPassActive())) {
        if (source->PendingDirectSnapshot.has_value()) [[unlikely]] {
            const auto& pendingSnap = *source->PendingDirectSnapshot;
            if (Deko3d::ShouldResetPendingSnapshotBeforeNoHudPost(
                    pendingSnap.CompletionId, pendingSnap.OutputAddress,
                    transfer.CompletionId, transfer.OutputPhysicalAddress)) {
                source->PendingDirectSnapshot.reset();
            } else {
                PreservePicaDirectSnapshot(*source);
            }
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
    if (promotedToPrimaryTop && !secondaryLowerNow && source->Saw3dDrawSinceClear &&
        mDepthProbesRecordedFrame != mDevice.Frame() &&
        mPendingDepthProbeCountAtomic.load(std::memory_order_acquire) != 0U) {
        PicaDepthTarget* sceneDepth =
            (mBoundTarget == source && mBoundDepth != nullptr)
                ? const_cast<PicaDepthTarget*>(static_cast<const PicaDepthTarget*>(mBoundDepth))
                : (source->LastDepthKey.has_value() ? mTargets.FindDepth(*source->LastDepthKey) : nullptr);
        RecordPicaDepthProbes(*source, sceneDepth);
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
        if (source->RepaintsSinceClear > 0U && source->RepaintsSinceClear < source->ExpectedRepaintsPerFrame) {
            source->ExpectedRepaintsPerFrame = source->RepaintsSinceClear;
        }
        source->HasPrimaryTopTransfer = true;
        source->PresentedSinceLastRearm = true;
        if (source->SecondaryLowerScreen) {
            source->SecondaryLowerScreen = false;
            source->SecondaryDesiredScale = 0.0F;
            source->DynamicEligible = ResolvePicaTargetDynamicEligibleAfterPrimary(
                key->Width, key->Height, Sm3dl::NativeTopScreenTargetWidth(), kTopScreenPhysicalHeight);
            if (std::abs(source->Extent.Scale - source->Alloc.Scale) > 0.01F) {
                source->Extent = source->Alloc;
            }
            if (mTargets.EnsureTargetMsaa(*key, *source)) {
                mBoundTarget = nullptr;
                mBoundDepth = nullptr;
                mBoundTargetIsMsaa = false;
                mBoundDepthIsMsaa = false;
                mDrawState.MultisampleValid = false;
                mDrawState.ScissorValid = false;
            }
        }
    } else if (Deko3d::ShouldLatchPicaSecondaryLowerScreen(
                   source->HasPrimaryTopTransfer, plan.OutputHeight, key->Height)) {
        source->SecondaryLowerScreen = true;
        source->DynamicEligible = false;
        mTargets.ReleaseTargetMsaa(*source);
    }
    if (source->SecondaryLowerScreen) {
        float cropHeightFraction = 1.0F;
        if (transfer.ScanoutSourceWidth > 0.0F && transfer.ScanoutSourceHeight > 0.0F && plan.OutputWidth > 0U) {
            cropHeightFraction = std::clamp(
                transfer.ScanoutSourceWidth / static_cast<float>(plan.OutputWidth), 0.05F, 1.0F);
        } else if (transfer.ScanoutCropWidth > 0U && transfer.ScanoutCropHeight > 0U && plan.OutputWidth > 0U) {
            cropHeightFraction = std::clamp(
                static_cast<float>(transfer.ScanoutCropWidth) / static_cast<float>(plan.OutputWidth), 0.05F, 1.0F);
        }
        Deko3d::UpdatePicaSecondaryDesiredScale(
            source->Alloc.Scale, transfer.Present,
            transfer.PresentationMode == GfxNativePicaPresentationMode::CenteredOverlay,
            transfer.PresentRectHeight, transfer.PictureInPictureHeightFraction, cropHeightFraction,
            mDevice.Frame(), source->SecondaryLastPresentFrame, source->SecondaryFrameMaxPresentScale,
            source->SecondaryDesiredScale);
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
    // SharedOutput recency window lapsed on sub-60 Hz scenes such as a 20 Hz
    // 20 Hz World Map), so never scan its live target out for an unpresented
    // transfer whose display snapshot was invalidated.
    const bool multiScreenTarget = IsPicaSharedMultiScreenTarget(
        source->HasPrimaryTopTransfer,
        mTargets.ColorAddressShared(key->Namespace, key->ColorAddress),
        source->SharedOutput, mDevice.Frame(), source->SharedOutputLastFrame);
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
            } else if (transfer.CompletionId != 0U) {
                source->LastUnpresentedTransferCompletionId = transfer.CompletionId;
                source->LastUnpresentedTransferOutputAddress = transfer.OutputPhysicalAddress;
                source->LastUnpresentedTransferVersion = source->Version;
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
        view.MsaaSamples = source->MsaaSamples;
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
                source->Version,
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
                source->Version,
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
            MarkDrawRun();
            dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_Image);
            mDevice.ClearRenderTargetDirty();
            mDevice.ClearCompressedTargetDirty();
            mDevice.Mark(Deko3d::Device::GpuMark::Barrier);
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
        display->MsaaSamples = source->MsaaSamples;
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

// Emits a planned post-FX barrier. Only DkBarrier_Full drains ROP, so the
// dirty-target trackers that arm the pre-submit / pre-L2 WFI guards are
// cleared only then (a lean DkBarrier_Fragments barrier leaves them set).
template <typename Device>
static void EmitPicaPostBarrier(Device& device, DkCmdBuf cmd, const Deko3d::PicaPostFxBarrierPlan& plan) {
    if (plan.EmitPreWfi) {
        dkCmdBufBarrier(cmd, DkBarrier_Full, 0U);
    }
    dkCmdBufBarrier(cmd, static_cast<DkBarrier>(plan.Mode), plan.Flags);
    if (Deko3d::PicaPostBarrierDrainsRop(plan)) {
        device.ClearRenderTargetDirty();
        device.ClearCompressedTargetDirty();
    }
}

bool GfxRenderingAPIDeko3d::RenderPicaBloom(uint32_t sourceSlot, const PicaScanoutUvParams& sourceUv,
                                            PicaBloomPlan* planOut, bool sourceHwCompressed, bool applyGrade,
                                            bool sourceIsMsaa) {
    const DkShader* downVertShader = sourceIsMsaa ? mScanoutBloomDownMsaaVertex : mScanoutBloomDownVertex;
    const DkShader* downShader = sourceIsMsaa ? mScanoutBloomDownMsaaFragment : mScanoutBloomDownFragment;
    if (mScanoutVertex == nullptr || downVertShader == nullptr || downShader == nullptr ||
        mScanoutBloomBlurFragment == nullptr || sourceSlot >= PicaResources::kMaxImages ||
        sourceUv.RcpTexU <= 0.0F || sourceUv.RcpTexV <= 0.0F) {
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
        const PicaBloomPassParams pp = BuildPicaBloomPassParams(sourceUv, flip, plan, pass, mPostTuning, applyGrade);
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
    // Bloom images are strictly uncompressed RGBA16F color-only targets with no
    // depth/stencil or 2D-engine work and distinct Pass 0/1/2 destinations, so
    // between-pass ROP -> TEX ordering uses DkBarrier_Fragments | Image while
    // opening/closing barriers remain DkBarrier_Full and RenderTargetDirty stays set.
    const Deko3d::PicaPostFxBarrierPlan betweenPasses =
        Deko3d::PlanPicaBloomBetweenPassesBarrier(/*anyTargetHwCompressed=*/false);
    for (int pass = 0; pass < 3; ++pass) {
        if (pass > 0) {
            EmitPicaPostBarrier(mDevice, cmd, betweenPasses);
        }
        const DkImageView* colors[] = {&images.View[outputs[pass]]};
        dkCmdBufBindRenderTargets(cmd, colors, 1, nullptr);
        UnbindPicaGeometryShaderIfActive(cmd);
        const DkShader* shaders[] = {pass == 0 ? downVertShader : mScanoutVertex,
                                     pass == 0 ? downShader : mScanoutBloomBlurFragment};
        dkCmdBufBindShaders(cmd, DkStageFlag_Vertex | DkStageFlag_Fragment, shaders, 2);
        const DkGpuAddr passUboGpu = params.Gpu + static_cast<DkGpuAddr>(pass) * DK_UNIFORM_BUF_ALIGNMENT;
        dkCmdBufBindUniformBuffer(cmd, DkStage_Fragment, 0, passUboGpu, DK_UNIFORM_BUF_ALIGNMENT);
        const uint32_t passSampler = (pass == 0 && sourceIsMsaa) ? mNearestClampSampler : mLinearClampSampler;
        const DkResHandle passTexHandle = dkMakeTextureHandle(inputs[pass], passSampler);
        dkCmdBufBindTexture(cmd, DkStage_Fragment, 0, passTexHandle);
        if (pass == 0) {
            dkCmdBufBindUniformBuffer(cmd, DkStage_Vertex, 0, passUboGpu, DK_UNIFORM_BUF_ALIGNMENT);
            dkCmdBufBindTexture(cmd, DkStage_Vertex, 0, passTexHandle);
        }
        dkCmdBufDraw(cmd, DkPrimitive_Triangles, 3, 1, 0, 0);
        mDevice.NoteRenderTargetWrite();
    }
    if (wideReady) {
        // Optional 1/16 wide atmospheric halo passes (bloomwide > 0):
        // Pass 3: [2] -> Wide[0] (wide H-blur + 2x downsample)
        // Pass 4: Wide[0] -> Wide[1] (wide V-blur)
        // Pass 5: Wide[1] -> [2] (ConstAlpha RGB composite preserving [2].a local luma)
        // All GPU-only ROP->TEX barriers use PlanPicaPostColorChainBarrier:
        // DkBarrier_Full + DkInvalidateFlags_Image by default (never L2Cache).
        const DkShader* blurShaders[] = {mScanoutVertex, mScanoutBloomBlurFragment};
        const DkScissor wideScissor = {0, 0, plan.WideWidth, plan.WideHeight};
        dkCmdBufSetScissors(cmd, 0, &wideScissor, 1);
        ApplyDkViewport(cmd, 0.0F, 0.0F, static_cast<float>(plan.WideWidth), static_cast<float>(plan.WideHeight));
        const uint32_t wideInputs[2] = {images.Slot[2], images.WideSlot[0]};
        for (int wp = 0; wp < 2; ++wp) {
            const int pass = 3 + wp;
            EmitPicaPostBarrier(mDevice, cmd, betweenPasses);
            const DkImageView* wideColors[] = {&images.WideView[wp]};
            dkCmdBufBindRenderTargets(cmd, wideColors, 1, nullptr);
            UnbindPicaGeometryShaderIfActive(cmd);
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
        EmitPicaPostBarrier(mDevice, cmd, betweenPasses);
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
        UnbindPicaGeometryShaderIfActive(cmd);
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
                                                const PicaTargetExtent& alloc, PicaAoPlan* planOut,
                                                bool depthIsMsaa, bool depthAlreadyDrained) {
    const DkShader* aoShader = depthIsMsaa ? mScanoutAoMsaaFragment : mScanoutAoFragment;
    if (mScanoutVertex == nullptr || aoShader == nullptr || depthSlot >= PicaResources::kMaxImages ||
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
    const float stepPxX = mPostTuning.AoRadius * PicaTargetNominalScale(extent);
    const float stepPxY = mPostTuning.AoRadius * extent.ScaleY;
    const float stepU = stepPxX * rcpW;
    const float stepV = stepPxY * rcpH;
    const bool flip = Deko3d::ClipYSwizzleNegates(mFlipY);
    PicaAoPassParams aoParams =
        BuildPicaAoPassParams(flip, plan, alloc.Width, alloc.Height, mPostTuning, stepU, stepV);
    if (depthIsMsaa) {
        ConfigurePicaAoPassParamsForMsaa(aoParams, contentW, contentH, stepPxX, stepPxY);
    }
    std::memcpy(params.Cpu, &aoParams, sizeof(aoParams));

    DkCmdBuf cmd = mDevice.Cmd();
    BindMultisampleMode(1U);
    const bool descriptorWritten = mResources.TakeDescriptorWritten();
    const bool codeWritten = mShaders.TakeCodeWritten();
    const Deko3d::PicaOptionalPostFxBarrierPlan preAo =
        Deko3d::PlanPicaHalfResAoPreBarrier(depthAlreadyDrained, descriptorWritten, codeWritten);
    if (preAo.EmitBarrier) {
        if (preAo.Barrier.EmitPreWfi) {
            dkCmdBufBarrier(cmd, DkBarrier_Full, 0U);
        }
        dkCmdBufBarrier(cmd, static_cast<DkBarrier>(preAo.Barrier.Mode), preAo.Barrier.Flags);
        mDevice.ClearRenderTargetDirty();
        mDevice.ClearCompressedTargetDirty();
    }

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

    UnbindPicaGeometryShaderIfActive(cmd);
    const DkShader* shaders[] = {mScanoutVertex, aoShader};
    dkCmdBufBindShaders(cmd, DkStageFlag_Vertex | DkStageFlag_Fragment, shaders, 2);
    dkCmdBufBindUniformBuffer(cmd, DkStage_Fragment, 0, params.Gpu, DK_UNIFORM_BUF_ALIGNMENT);
    dkCmdBufBindTexture(cmd, DkStage_Fragment, 0, dkMakeTextureHandle(depthSlot, mNearestClampSampler));
    dkCmdBufDraw(cmd, DkPrimitive_Triangles, 3, 1, 0, 0);
    mDevice.NoteRenderTargetWrite();
    if (depthIsMsaa) {
        ++mCounters.PicaDirectMsaaAoPasses;
    }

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

    const uint32_t jobCount = static_cast<uint32_t>(jobs.size());
    struct PreparedScaleForceJob {
        uint32_t JobIndex = 0U;
        DkImageView Mip0View{};
        DkImageView PrevMipView{};
        uint32_t PrevMipW = 0U;
        uint32_t PrevMipH = 0U;
        uint32_t CompletedMipLevel = 0U;
        uint32_t PreSeededMipMask = 0U;
        std::vector<Deko3d::ScaleForceMipDownsampleRects> DynamicMipRects;
        bool HasStaticMipWork = false;
        bool HasDynamicMipWork = false;
    };
    std::vector<PreparedScaleForceJob> prepared;
    prepared.reserve(jobCount);
    bool anySeedBlit = false;
    bool anyUpscale = false;
    bool anySubTileBlits = false;
    bool anyPhase2MipWork = false;
    uint32_t maxMipLevels = 1U;
    uint32_t extraCompressedMipSeedUbos = 0U;
    const auto isPow2 = [](uint32_t v) noexcept -> bool { return v != 0U && (v & (v - 1U)) == 0U; };
    for (uint32_t i = 0U; i < jobCount; ++i) {
        const auto& job = jobs[i];
        DkImageView dstView{};
        if (!mResources.BuildPendingScaleForceRenderView(job, dstView)) {
            continue;
        }
        PreparedScaleForceJob p{};
        p.JobIndex = i;
        p.Mip0View = dstView;
        p.PrevMipView = dstView;
        p.PrevMipW = job.DstWidth;
        p.PrevMipH = job.DstHeight;
        if (job.SeedBlitFromDynamicSource && job.IsDynamicSlot) {
            anySeedBlit = true;
        }
        if (!job.SkipUpscale) {
            anyUpscale = true;
        }
        if (!job.SubTileBlits.empty()) {
            anySubTileBlits = true;
        }
        if (job.MipLevels > 1U) {
            if (!job.IsDynamicSlot) {
                p.HasStaticMipWork = true;
                anyPhase2MipWork = true;
                maxMipLevels = std::max<uint32_t>(maxMipLevels, job.MipLevels);
                if (!job.SkipUpscale && job.Scale == 4U && job.SrcImageCompressed &&
                    mScanoutFxaaFragment != nullptr && isPow2(job.SrcWidth) && isPow2(job.SrcHeight)) {
                    for (uint32_t lv = 2U; lv < job.MipLevels && lv < 32U; ++lv) {
                        const auto step = Deko3d::PlanScaleForceStaticMipStep(
                            lv, job.SrcWidth, job.SrcHeight, job.SrcMipLevels, job.DstWidth, job.DstHeight, true);
                        if (step.Source == Deko3d::ScaleForceMipSource::CopyNativeSourceMip &&
                            step.Width >= 2U && step.Height >= 2U) {
                            ++extraCompressedMipSeedUbos;
                        }
                    }
                }
            } else if (job.SeedBlitFromDynamicSource && job.SkipUpscale && job.SubTileBlits.empty()) {
                // Phase 1a seeds Mip 0, Mip 1, and Mip 2 directly from the
                // L2-hot DynamicSource (4 MiB read instead of 80 MiB Mip0/Mip1
                // readback, with zero inter-mip barriers): no Phase 2 work!
            } else {
                const Deko3d::DirtyAtlasRect fullDst{0U, 0U, job.DstWidth, job.DstHeight};
                if (!job.SeedBlitFromDynamicSource && !job.SkipUpscale && job.ScissorRects.empty()) {
                    const auto full =
                        Deko3d::ComputeScaleForceMipDownsampleRects(fullDst, job.DstWidth, job.DstHeight);
                    if (!full.Empty()) {
                        p.DynamicMipRects.push_back(full);
                    }
                } else {
                    const uint64_t halfAtlasArea =
                        (static_cast<uint64_t>(job.DstWidth) * static_cast<uint64_t>(job.DstHeight)) >> 1U;
                    uint64_t accumArea = 0U;
                    auto addRect = [&](const Deko3d::DirtyAtlasRect& r) {
                        const auto planned =
                            Deko3d::ComputeScaleForceMipDownsampleRects(r, job.DstWidth, job.DstHeight);
                        if (!planned.Empty()) {
                            accumArea += planned.Mip0.Area();
                            p.DynamicMipRects.push_back(planned);
                        }
                    };
                    if (!job.SkipUpscale) {
                        for (const Deko3d::DirtyAtlasRect& r : job.ScissorRects) {
                            addRect(r);
                        }
                    }
                    for (const auto& blit : job.SubTileBlits) {
                        addRect(blit.DstRect);
                    }
                    if (accumArea > halfAtlasArea) {
                        p.DynamicMipRects.clear();
                        const auto full =
                            Deko3d::ComputeScaleForceMipDownsampleRects(fullDst, job.DstWidth, job.DstHeight);
                        if (!full.Empty()) {
                            p.DynamicMipRects.push_back(full);
                        }
                    }
                }
                if (!p.DynamicMipRects.empty()) {
                    p.HasDynamicMipWork = true;
                    anyPhase2MipWork = true;
                    maxMipLevels = std::max<uint32_t>(maxMipLevels, std::min<uint32_t>(job.MipLevels, 3U));
                }
            }
        }
        prepared.push_back(std::move(p));
    }
    if (prepared.empty()) {
        mResources.ClearPendingScaleForceJobs();
        return;
    }

    StreamSpan params{};
    if (anyUpscale) {
        params = mDevice.Stream((jobCount + extraCompressedMipSeedUbos) * DK_UNIFORM_BUF_ALIGNMENT,
                                DK_UNIFORM_BUF_ALIGNMENT);
        if (params.Cpu == nullptr) {
            mResources.DiscardPendingScaleForceJobs();
            return;
        }
    }

    // Close any open stencil draw run before xBRZ passes so upscaling is
    // never misattributed to stencil GPU time.
    if (mDrawRunStencil) {
        MarkDrawRun();
    }
    DkCmdBuf cmd = mDevice.Cmd();

    // Minimal GM20B-safe pre-pass barrier:
    // - Only flush L2Cache / Descriptors / Shader (with pre-L2 WFI when a
    //   render target is dirty) if CPU/CopyEngine actually wrote memory,
    //   descriptors, or shader code since the last barrier.
    // - Pure Subch-0 3D upscale reading already-resident GPU memory uses
    //   DkBarrier_Fragments + Image (no full pipeline drain or L2 flush).
    // - Pure Subch-3 2D blits on already-resident GPU images (e.g. 100%
    //   HD-subtile-bypassed dynamic ticks) drain prior Subch-0 TEX reads with
    //   a single DkBarrier_Full without L2/Descriptor flush or 3D state reset.
    const bool beginFrame = mResources.TakeBeginFrameInvalidate();
    const bool imageUploaded = mResources.TakeImageUploaded();
    const bool descWritten = mResources.TakeDescriptorWritten();
    const bool codeWritten = mShaders.TakeCodeWritten();
    if (beginFrame || imageUploaded || descWritten || codeWritten) {
        const uint32_t preFlags =
            DkInvalidateFlags_Image | DkInvalidateFlags_L2Cache |
            ((beginFrame || descWritten) ? static_cast<uint32_t>(DkInvalidateFlags_Descriptors) : 0U) |
            ((beginFrame || codeWritten) ? static_cast<uint32_t>(DkInvalidateFlags_Shader) : 0U);
        if (Deko3d::ShouldEmitPreL2InvalidateWfi(
                preFlags, mDevice.RenderTargetDirty() || mDevice.CompressedTargetDirty())) {
            dkCmdBufBarrier(cmd, DkBarrier_Full, 0U);
        }
        dkCmdBufBarrier(cmd, DkBarrier_Full, preFlags);
        mDevice.ClearRenderTargetDirty();
        mDevice.ClearCompressedTargetDirty();
        if (descWritten) {
            mDrawState.TexturesValid = false;
        }
        if (codeWritten) {
            mDrawState.ShadersValid = false;
        }
    } else if (anySeedBlit || anySubTileBlits) {
        dkCmdBufBarrier(cmd, DkBarrier_Full, anyUpscale ? static_cast<uint32_t>(DkInvalidateFlags_Image) : 0U);
        mDevice.ClearRenderTargetDirty();
        mDevice.ClearCompressedTargetDirty();
    } else if (anyUpscale) {
        dkCmdBufBarrier(cmd, DkBarrier_Fragments, DkInvalidateFlags_Image);
    }

    // Phase 1a: Run any dynamic-atlas 2D linear seed blits first (seeding Mip 0,
    // Mip 1, and Mip 2 directly from the L2-hot DynamicSource with zero
    // inter-mip barriers), then drain Subch 3 only if Phase 1b 3D upscale runs.
    if (anySeedBlit) {
        bool emittedSeedBlit = false;
        for (const auto& p : prepared) {
            const auto& job = jobs[p.JobIndex];
            if (!(job.SeedBlitFromDynamicSource && job.IsDynamicSlot)) {
                continue;
            }
            DkImageView srcView{};
            if (mResources.BuildDynamicSourceView(job.DynamicSlotIndex, srcView)) {
                const bool hasSeedRect = !job.SeedSrcRect.Empty() && !job.SeedDstRect.Empty();
                const DkImageRect srcRect =
                    hasSeedRect
                        ? DkImageRect{job.SeedSrcRect.X, job.SeedSrcRect.Y, 0U, job.SeedSrcRect.W, job.SeedSrcRect.H, 1U}
                        : DkImageRect{0U, 0U, 0U, job.SrcWidth, job.SrcHeight, 1U};
                const DkImageRect dstRect =
                    hasSeedRect
                        ? DkImageRect{job.SeedDstRect.X, job.SeedDstRect.Y, 0U, job.SeedDstRect.W, job.SeedDstRect.H, 1U}
                        : DkImageRect{0U, 0U, 0U, job.DstWidth, job.DstHeight, 1U};
                dkCmdBufBlitImage(cmd, &srcView, &srcRect, &p.Mip0View, &dstRect, DkBlitFlag_FilterLinear, 0U);
                mDevice.NoteRenderTargetWrite();
                const uint32_t seedMipEnd = std::min<uint32_t>(job.MipLevels, 3U);
                for (uint32_t lv = 1U; lv < seedMipEnd; ++lv) {
                    DkImageView mipView{};
                    if (mResources.BuildPendingScaleForceRenderView(job, mipView, lv)) {
                        const uint32_t mipW = std::max<uint32_t>(1U, job.DstWidth >> lv);
                        const uint32_t mipH = std::max<uint32_t>(1U, job.DstHeight >> lv);
                        const DkImageRect mipDstRect =
                            hasSeedRect
                                ? DkImageRect{
                                      job.SeedDstRect.X >> lv,
                                      job.SeedDstRect.Y >> lv,
                                      0U,
                                      std::max<uint32_t>(1U, job.SeedDstRect.W >> lv),
                                      std::max<uint32_t>(1U, job.SeedDstRect.H >> lv),
                                      1U,
                                  }
                                : DkImageRect{0U, 0U, 0U, mipW, mipH, 1U};
                        const uint32_t mipFlags = (mipW == job.SrcWidth && mipH == job.SrcHeight)
                                                      ? DkBlitFlag_FilterNearest
                                                      : DkBlitFlag_FilterLinear;
                        dkCmdBufBlitImage(cmd, &srcView, &srcRect, &mipView, &mipDstRect, mipFlags, 0U);
                        mDevice.NoteRenderTargetWrite();
                    }
                }
                emittedSeedBlit = true;
            }
        }
        if (emittedSeedBlit && anyUpscale) {
            dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_Image);
            mDevice.ClearRenderTargetDirty();
            mDevice.ClearCompressedTargetDirty();
        }
    }

    // Phase 1b: Run base 2x/4x upscale pass ONLY when at least one job needs
    // 3D shader upscaling. Pure 2D blit jobs (100% HD-subtile-bypassed ticks
    // and Frame-0 seeds) skip all 3D state binds and keep the active 2x MSAA
    // scene render target bound intact on Subch 0.
    if (anyUpscale) {
        BindMultisampleMode(1U);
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

        const DkShader* artUpscaleFrag = mShaders.Embedded(
            kScanoutArtUpscaleFragmentKey, std::span<const uint8_t>(kScanoutArtUpscaleFragmentDksh));
        const bool flip = Deko3d::ClipYSwizzleNegates(mFlipY);
        const DkShader* boundFragShader = nullptr;
        uint32_t nextCompressedSeedUbo = jobCount;
        for (auto& p : prepared) {
            const auto& job = jobs[p.JobIndex];
            if (job.SkipUpscale) {
                continue;
            }
            const PicaScaleForcePassParams sfParams =
                BuildPicaScaleForcePassParams(job.SrcWidth, job.SrcHeight, job.DstWidth, job.DstHeight, flip);
            const DkGpuAddr uboGpu = params.Gpu + static_cast<DkGpuAddr>(p.JobIndex) * DK_UNIFORM_BUF_ALIGNMENT;
            std::memcpy(
                static_cast<uint8_t*>(params.Cpu) + static_cast<size_t>(p.JobIndex) * DK_UNIFORM_BUF_ALIGNMENT,
                &sfParams, sizeof(sfParams));
            const DkResHandle srcHandle = dkMakeTextureHandle(job.SrcImageSlot, job.SrcSamplerSlot);

            const DkImageView* dstColors[] = {&p.Mip0View};
            dkCmdBufBindRenderTargets(cmd, dstColors, 1, nullptr);
            ApplyDkViewport(cmd, 0.0F, 0.0F, static_cast<float>(job.DstWidth), static_cast<float>(job.DstHeight));
            const bool useSmoothFilter = job.Smooth2dArtwork || job.SmoothWorld;
            const DkShader* targetFrag =
                (useSmoothFilter && artUpscaleFrag != nullptr) ? artUpscaleFrag : mScanoutXbrzFreescaleFragment;
            if (boundFragShader != targetFrag) {
                UnbindPicaGeometryShaderIfActive(cmd);
                const DkShader* sfShaders[] = {mScanoutVertex, targetFrag};
                dkCmdBufBindShaders(cmd, DkStageFlag_Vertex | DkStageFlag_Fragment, sfShaders, 2);
                boundFragShader = targetFrag;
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

            // Static 4x compressed sources (e.g. hardware RGB_ETC2 world textures):
            // 2D engine blits cannot read block-compressed images, so seed Mip 2+
            // 1:1 from native source Mip (lv - 2) via a 1-tap 3D copy right here
            // with zero extra pipeline barriers.
            if (extraCompressedMipSeedUbos > 0U && !job.IsDynamicSlot && job.MipLevels > 2U &&
                job.Scale == 4U && job.SrcImageCompressed && mScanoutFxaaFragment != nullptr &&
                isPow2(job.SrcWidth) && isPow2(job.SrcHeight)) {
                const DkResHandle srcMipHandle =
                    dkMakeTextureHandle(job.SrcImageSlot, job.SrcNearestMipSamplerSlot);
                for (uint32_t lv = 2U; lv < job.MipLevels && lv < 32U; ++lv) {
                    const auto step = Deko3d::PlanScaleForceStaticMipStep(
                        lv, job.SrcWidth, job.SrcHeight, job.SrcMipLevels, job.DstWidth, job.DstHeight, true);
                    if (step.Source != Deko3d::ScaleForceMipSource::CopyNativeSourceMip ||
                        step.Width < 2U || step.Height < 2U ||
                        nextCompressedSeedUbo >= jobCount + extraCompressedMipSeedUbos) {
                        continue;
                    }
                    DkImageView mipView{};
                    if (!mResources.BuildPendingScaleForceRenderView(job, mipView, lv)) {
                        continue;
                    }
                    const PicaScanoutUvParams seedUv =
                        BuildPicaMsaaSeedUvParams(step.Width, step.Height, step.Width, step.Height, flip);
                    const uint32_t uboIdx = nextCompressedSeedUbo++;
                    const DkGpuAddr seedUboGpu =
                        params.Gpu + static_cast<DkGpuAddr>(uboIdx) * DK_UNIFORM_BUF_ALIGNMENT;
                    std::memcpy(static_cast<uint8_t*>(params.Cpu) +
                                    static_cast<size_t>(uboIdx) * DK_UNIFORM_BUF_ALIGNMENT,
                                &seedUv, sizeof(seedUv));
                    const DkImageView* mipRt[] = {&mipView};
                    dkCmdBufBindRenderTargets(cmd, mipRt, 1, nullptr);
                    ApplyDkViewport(cmd, 0.0F, 0.0F, static_cast<float>(step.Width), static_cast<float>(step.Height));
                    const DkScissor mipSc = {0U, 0U, step.Width, step.Height};
                    dkCmdBufSetScissors(cmd, 0, &mipSc, 1);
                    if (boundFragShader != mScanoutFxaaFragment) {
                        UnbindPicaGeometryShaderIfActive(cmd);
                        const DkShader* seedShaders[] = {mScanoutVertex, mScanoutFxaaFragment};
                        dkCmdBufBindShaders(cmd, DkStageFlag_Vertex | DkStageFlag_Fragment, seedShaders, 2);
                        boundFragShader = mScanoutFxaaFragment;
                    }
                    dkCmdBufBindUniformBuffer(cmd, DkStage_Fragment, 0, seedUboGpu, DK_UNIFORM_BUF_ALIGNMENT);
                    dkCmdBufBindTexture(cmd, DkStage_Fragment, 0, srcMipHandle);
                    dkCmdBufDraw(cmd, DkPrimitive_Triangles, 3, 1, 0, 0);
                    mDevice.NoteRenderTargetWrite();
                    p.PreSeededMipMask |= (1U << lv);
                }
            }
        }
    }

    // Phase 1c: Composite matched HD pack sub-tiles once after any 3D upscales.
    if (anySubTileBlits) {
        if (anyUpscale) {
            dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_Image);
            mDevice.ClearRenderTargetDirty();
        }
        for (const auto& p : prepared) {
            const auto& job = jobs[p.JobIndex];
            for (const auto& blit : job.SubTileBlits) {
                DkImageView packView{};
                if (!mResources.BuildSubTilePackView(blit.PackKey, packView)) {
                    continue;
                }
                const DkImageRect srcRect = {blit.SrcRect.X, blit.SrcRect.Y, 0U, blit.SrcRect.W, blit.SrcRect.H, 1U};
                const DkImageRect dstRect = {blit.DstRect.X, blit.DstRect.Y, 0U, blit.DstRect.W, blit.DstRect.H, 1U};
                const uint32_t flags = blit.UseLinearFilter ? DkBlitFlag_FilterLinear : DkBlitFlag_FilterNearest;
                dkCmdBufBlitImage(cmd, &packView, &srcRect, &p.Mip0View, &dstRect, flags, 0U);
                mDevice.NoteRenderTargetWrite();
                mResources.NoteSubTileBlitExecuted();
            }
        }
    }

    // Phase 2: Batch mip-pyramid generation grouped by mip level across all
    // mipmapped jobs (1 pipeline drain per mip level instead of per texture).
    for (uint32_t lv = 1U; lv < maxMipLevels; ++lv) {
        bool anyAtLevel = false;
        for (auto& p : prepared) {
            const auto& job = jobs[p.JobIndex];
            if (p.HasStaticMipWork && lv < job.MipLevels && p.CompletedMipLevel + 1U == lv) {
                if (lv < 32U && (p.PreSeededMipMask & (1U << lv)) != 0U) {
                    DkImageView seededView{};
                    if (mResources.BuildPendingScaleForceRenderView(job, seededView, lv)) {
                        p.PrevMipView = seededView;
                        p.PrevMipW = std::max<uint32_t>(1U, p.PrevMipW >> 1U);
                        p.PrevMipH = std::max<uint32_t>(1U, p.PrevMipH >> 1U);
                        p.CompletedMipLevel = lv;
                        continue;
                    }
                }
                anyAtLevel = true;
            } else if (p.HasDynamicMipWork && lv < job.MipLevels && lv <= 2U && p.CompletedMipLevel + 1U == lv) {
                anyAtLevel = true;
            }
        }
        if (!anyAtLevel) {
            continue;
        }
        dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_Image);
        if (lv == 1U) {
            mDevice.ClearRenderTargetDirty();
        }
        for (auto& p : prepared) {
            const auto& job = jobs[p.JobIndex];
            if (p.HasStaticMipWork && lv < job.MipLevels && p.CompletedMipLevel + 1U == lv) {
                const uint32_t curW = std::max<uint32_t>(1U, p.PrevMipW >> 1U);
                const uint32_t curH = std::max<uint32_t>(1U, p.PrevMipH >> 1U);
                DkImageView curView{};
                if (!mResources.BuildPendingScaleForceRenderView(job, curView, lv)) {
                    p.HasStaticMipWork = false;
                    continue;
                }
                const auto step = Deko3d::PlanScaleForceStaticMipStep(
                    lv, job.SrcWidth, job.SrcHeight, job.SrcMipLevels, job.DstWidth, job.DstHeight,
                    job.HasSrcImageKey && !job.SrcImageCompressed);
                DkImageView srcMipView{};
                if (step.Source == Deko3d::ScaleForceMipSource::CopyNativeSourceMip &&
                    step.Width == curW && step.Height == curH &&
                    mResources.BuildPendingScaleForceSourceView(job, srcMipView, step.SourceMipLevel)) {
                    const DkImageRect exactR = {0U, 0U, 0U, curW, curH, 1U};
                    dkCmdBufBlitImage(cmd, &srcMipView, &exactR, &curView, &exactR, DkBlitFlag_FilterNearest, 0U);
                } else {
                    const DkImageRect srcR = {0U, 0U, 0U, p.PrevMipW, p.PrevMipH, 1U};
                    const DkImageRect dstR = {0U, 0U, 0U, curW, curH, 1U};
                    dkCmdBufBlitImage(cmd, &p.PrevMipView, &srcR, &curView, &dstR, DkBlitFlag_FilterLinear, 0U);
                }
                p.PrevMipView = curView;
                p.PrevMipW = curW;
                p.PrevMipH = curH;
                p.CompletedMipLevel = lv;
                mDevice.NoteRenderTargetWrite();
            } else if (p.HasDynamicMipWork && lv < job.MipLevels && lv <= 2U && p.CompletedMipLevel + 1U == lv) {
                DkImageView curView{};
                if (!mResources.BuildPendingScaleForceRenderView(job, curView, lv)) {
                    p.HasDynamicMipWork = false;
                    continue;
                }
                for (const auto& mr : p.DynamicMipRects) {
                    const auto& srcRect = (lv == 1U) ? mr.Mip0 : mr.Mip1;
                    const auto& dstRect = (lv == 1U) ? mr.Mip1 : mr.Mip2;
                    const DkImageRect srcR = {srcRect.X, srcRect.Y, 0U, srcRect.W, srcRect.H, 1U};
                    const DkImageRect dstR = {dstRect.X, dstRect.Y, 0U, dstRect.W, dstRect.H, 1U};
                    dkCmdBufBlitImage(cmd, &p.PrevMipView, &srcR, &curView, &dstR, DkBlitFlag_FilterLinear, 0U);
                }
                p.PrevMipView = curView;
                p.CompletedMipLevel = lv;
                mDevice.NoteRenderTargetWrite();
            }
        }
    }

    for (const auto& p : prepared) {
        const auto& job = jobs[p.JobIndex];
        mDevice.Checkpoint(job.Smooth2dArtwork ? "art_upscale" : (job.SmoothWorld ? "smooth_world" : "xbrz"),
                           job.DstWidth, job.DstHeight);
    }

    // Minimal GM20B ROP/2D -> TEX barrier before the upcoming PICA draw samples
    // the updated target(s): pure Subch-0 uncompressed ROP -> TEX uses
    // DkBarrier_Fragments + Image; any Subch-3 2D blit or new descriptor uses
    // PlanPicaPostFxBarrier (DkBarrier_Full + Image, plus pre-WFI/Descriptors/L2
    // only when a descriptor was written).
    const bool postDescWritten = mResources.TakeDescriptorWritten();
    const bool used2dEngine = anySeedBlit || anySubTileBlits || anyPhase2MipWork;
    if (!used2dEngine && !postDescWritten) {
        dkCmdBufBarrier(cmd, DkBarrier_Fragments, DkInvalidateFlags_Image);
    } else {
        const Deko3d::PicaPostFxBarrierPlan postSf =
            Deko3d::PlanPicaPostFxBarrier(postDescWritten, false);
        if (postSf.EmitPreWfi) {
            dkCmdBufBarrier(cmd, DkBarrier_Full, 0U);
        }
        dkCmdBufBarrier(cmd, static_cast<DkBarrier>(postSf.Mode), postSf.Flags);
        mDevice.ClearRenderTargetDirty();
        mDevice.ClearCompressedTargetDirty();
        if (postDescWritten) {
            mDrawState.TexturesValid = false;
        }
    }
    mResources.ClearPendingScaleForceJobs();

    if (anyUpscale) {
        const bool swizzleSet = mDrawState.ViewportSwizzleSet;
        mBoundTarget = nullptr;
        mBoundDepth = nullptr;
        mBoundTargetIsMsaa = false;
        mBoundDepthIsMsaa = false;
        mDrawState.Reset();
        mDrawState.ViewportSwizzleSet = swizzleSet;
    }
}

bool GfxRenderingAPIDeko3d::ResolvePicaDepthMsaaForSampling(PicaDepthTarget& depth, uint32_t contentW,
                                                            uint32_t contentH) {
    if (mScanoutVertex == nullptr || mScanoutDepthResolveFragment == nullptr || depth.MsaaSamples <= 1U ||
        depth.MsaaMemory == nullptr || depth.Memory == nullptr || contentW == 0U || contentH == 0U) {
        return false;
    }
    if (depth.PendingMsaaClear) {
        const Deko3d::PicaRect clearRect = Deko3d::PlanPicaDepthClearRect(
            depth.Alloc.Width, depth.Alloc.Height, contentW, contentH, depth.HwCompressed, mDevice.ZcullEnabled());
        const uint32_t clearW = static_cast<uint32_t>(clearRect.Width);
        const uint32_t clearH = static_cast<uint32_t>(clearRect.Height);
        if (clearW == 0U || clearH == 0U) {
            return false;
        }
        DkCmdBuf cmd = mDevice.Cmd();
        BindMultisampleMode(1U);
        dkCmdBufBindRenderTargets(cmd, nullptr, 0, &depth.DepthView);
        const DkScissor whole = {0, 0, clearW, clearH};
        dkCmdBufSetScissors(cmd, 0, &whole, 1);
        dkCmdBufClearDepthStencil(cmd, true, depth.PendingMsaaClearDepth, depth.PendingMsaaClearStencilMask,
                                  depth.PendingMsaaClearStencil);
        dkCmdBufBindRenderTargets(cmd, nullptr, 0, nullptr);
        // Z24S8 depth clear (CBC-eligible) + Zcull invalidate: always DkBarrier_Full.
        EmitPicaPostBarrier(mDevice, cmd, Deko3d::PlanPicaDepthResolveBarrier(mDevice.ZcullEnabled()));
        mZcullTracker.OnDepthResolveOrExternalWrite(/*alreadyInvalidatedByBarrier=*/true);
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

    UnbindPicaGeometryShaderIfActive(cmd);
    const DkShader* shaders[] = {mScanoutVertex, mScanoutDepthResolveFragment};
    dkCmdBufBindShaders(cmd, DkStageFlag_Vertex | DkStageFlag_Fragment, shaders, 2);
    dkCmdBufBindTexture(cmd, DkStage_Fragment, 0, dkMakeTextureHandle(msaaSlot, mNearestClampSampler));
    dkCmdBufDraw(cmd, DkPrimitive_Triangles, 3, 1, 0, 0);

    // GPU-only ROP -> TEX barrier so subsequent Depth AO / casfar passes see resolved 1x depth.
    // Z24S8 depth write (CBC-eligible) + Zcull invalidate: always DkBarrier_Full.
    EmitPicaPostBarrier(mDevice, cmd, Deko3d::PlanPicaDepthResolveBarrier(mDevice.ZcullEnabled()));
    mZcullTracker.OnDepthResolveOrExternalWrite(/*alreadyInvalidatedByBarrier=*/true);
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

bool GfxRenderingAPIDeko3d::RenderPicaSmaa(PicaTarget& target, const PicaScanoutUvParams& uvParams,
                                           bool fuseWithPost, bool postPassFollows) {
    const bool shadersReady = fuseWithPost ? FusedSmaaPostShadersReady() : SmaaShadersReady();
    if (!shadersReady || target.MsaaSamples > 1U || target.Memory == nullptr) {
        return false;
    }
    const uint32_t contentW = PicaPostPassContentWidth(target.Extent);
    const uint32_t contentH = target.Extent.Height;
    const uint32_t allocW = target.Alloc.Width;
    const uint32_t allocH = target.Alloc.Height;
    if (contentW == 0U || contentH == 0U || allocW == 0U || allocH == 0U) {
        return false;
    }
    if ((!fuseWithPost && !mTargets.EnsureFxaaAlt(target)) || !mTargets.EnsureSmaa(allocW, allocH)) {
        return false;
    }
    const StreamSpan params = mDevice.Stream(DK_UNIFORM_BUF_ALIGNMENT, DK_UNIFORM_BUF_ALIGNMENT);
    if (params.Cpu == nullptr) {
        return false;
    }
    const PicaSmaaPassParams smaaParams = BuildPicaSmaaPassParams(uvParams, contentW, contentH);
    std::memcpy(params.Cpu, &smaaParams, sizeof(smaaParams));

    PicaSmaaTargets& smaa = mTargets.Smaa();
    DkCmdBuf cmd = mDevice.Cmd();
    BindMultisampleMode(1U);
    const bool descriptorWritten = mResources.TakeDescriptorWritten();
    const bool codeWritten = mShaders.TakeCodeWritten();
    const Deko3d::PicaPostFxBarrierPlan preSmaa =
        Deko3d::PlanPicaPostFxBarrier(descriptorWritten, codeWritten);
    if (preSmaa.EmitPreWfi) {
        dkCmdBufBarrier(cmd, DkBarrier_Full, 0U);
    }
    dkCmdBufBarrier(cmd, static_cast<DkBarrier>(preSmaa.Mode), preSmaa.Flags);
    mDevice.ClearRenderTargetDirty();
    mDevice.ClearCompressedTargetDirty();

    DkRasterizerState rasterizer;
    dkRasterizerStateDefaults(&rasterizer);
    rasterizer.cullMode = DkFace_None;
    dkCmdBufBindRasterizerState(cmd, &rasterizer);
    DkDepthStencilState depthStencil;
    dkDepthStencilStateDefaults(&depthStencil);
    depthStencil.depthTestEnable = 0;
    depthStencil.depthWriteEnable = 0;
    depthStencil.stencilTestEnable = 0;
    DkDepthStencilState smaaEdgeStencil = depthStencil;
    smaaEdgeStencil.stencilTestEnable = 1;
    smaaEdgeStencil.stencilFrontFailOp = DkStencilOp_Keep;
    smaaEdgeStencil.stencilFrontDepthFailOp = DkStencilOp_Keep;
    smaaEdgeStencil.stencilFrontPassOp = DkStencilOp_Replace;
    smaaEdgeStencil.stencilFrontCompareOp = DkCompareOp_Always;
    smaaEdgeStencil.stencilBackFailOp = DkStencilOp_Keep;
    smaaEdgeStencil.stencilBackDepthFailOp = DkStencilOp_Keep;
    smaaEdgeStencil.stencilBackPassOp = DkStencilOp_Replace;
    smaaEdgeStencil.stencilBackCompareOp = DkCompareOp_Always;
    DkDepthStencilState smaaWeightStencil = depthStencil;
    smaaWeightStencil.stencilTestEnable = 1;
    smaaWeightStencil.stencilFrontFailOp = DkStencilOp_Keep;
    smaaWeightStencil.stencilFrontDepthFailOp = DkStencilOp_Keep;
    smaaWeightStencil.stencilFrontPassOp = DkStencilOp_Keep;
    smaaWeightStencil.stencilFrontCompareOp = DkCompareOp_Equal;
    smaaWeightStencil.stencilBackFailOp = DkStencilOp_Keep;
    smaaWeightStencil.stencilBackDepthFailOp = DkStencilOp_Keep;
    smaaWeightStencil.stencilBackPassOp = DkStencilOp_Keep;
    smaaWeightStencil.stencilBackCompareOp = DkCompareOp_Equal;
    DkColorState colorState;
    dkColorStateDefaults(&colorState);
    dkCmdBufBindColorState(cmd, &colorState);
    DkColorWriteState writeState;
    dkColorWriteStateDefaults(&writeState);
    dkCmdBufBindColorWriteState(cmd, &writeState);
    dkCmdBufBindVtxAttribState(cmd, nullptr, 0);
    dkCmdBufBindVtxBufferState(cmd, nullptr, 0);
    const uint32_t extraBlendMargin = (!fuseWithPost && postPassFollows) ? 1U : 0U;
    const Deko3d::PicaRect smaaEdgeRect = Deko3d::PlanPicaPostPassScissor(
        contentW, contentH, target.PrimaryTransferRectValid, target.PrimaryTransferRect,
        Deko3d::kPicaSmaaEdgeScissorMarginPx + extraBlendMargin);
    const Deko3d::PicaRect smaaWeightRect = Deko3d::PlanPicaPostPassScissor(
        contentW, contentH, target.PrimaryTransferRectValid, target.PrimaryTransferRect,
        Deko3d::kPicaSmaaWeightScissorMarginPx + extraBlendMargin);
    const Deko3d::PicaRect smaaBlendRect = Deko3d::PlanPicaPostPassScissor(
        contentW, contentH, target.PrimaryTransferRectValid, target.PrimaryTransferRect,
        extraBlendMargin);
    const DkScissor smaaEdgeScissor = {
        static_cast<uint32_t>(smaaEdgeRect.X), static_cast<uint32_t>(smaaEdgeRect.Y),
        static_cast<uint32_t>(smaaEdgeRect.Width), static_cast<uint32_t>(smaaEdgeRect.Height)};
    const DkScissor smaaWeightScissor = {
        static_cast<uint32_t>(smaaWeightRect.X), static_cast<uint32_t>(smaaWeightRect.Y),
        static_cast<uint32_t>(smaaWeightRect.Width), static_cast<uint32_t>(smaaWeightRect.Height)};
    const DkScissor smaaBlendScissor = {
        static_cast<uint32_t>(smaaBlendRect.X), static_cast<uint32_t>(smaaBlendRect.Y),
        static_cast<uint32_t>(smaaBlendRect.Width), static_cast<uint32_t>(smaaBlendRect.Height)};
    const Deko3d::PicaRect smaaClearRect = Deko3d::PlanPicaColorClearRect(
        smaa.HwCompressed, contentW, contentH, smaa.Width, smaa.Height);
    const DkScissor smaaClearScissor = {
        static_cast<uint32_t>(smaaClearRect.X), static_cast<uint32_t>(smaaClearRect.Y),
        static_cast<uint32_t>(smaaClearRect.Width), static_cast<uint32_t>(smaaClearRect.Height)};
    ApplyDkViewport(cmd, 0.0F, 0.0F, static_cast<float>(contentW), static_cast<float>(contentH));
    dkCmdBufBindUniformBuffer(cmd, DkStage_Fragment, 0, params.Gpu, DK_UNIFORM_BUF_ALIGNMENT);

    // Pass 1: perceptual luma + chroma edge detection (target.Color -> smaa.Edges + stencil=1 on edge pixels).
    const DkImageView* edgesRt[] = {&smaa.EdgesView};
    dkCmdBufBindRenderTargets(cmd, edgesRt, 1, &smaa.StencilView);
    dkCmdBufSetScissors(cmd, 0, &smaaClearScissor, 1);
    dkCmdBufClearColorFloat(cmd, 0, DkColorMask_RGBA, 0.0F, 0.0F, 0.0F, 0.0F);
    dkCmdBufClearDepthStencil(cmd, false, 1.0F, 0xFF, 0);
    dkCmdBufSetScissors(cmd, 0, &smaaEdgeScissor, 1);
    dkCmdBufBindDepthStencilState(cmd, &smaaEdgeStencil);
    dkCmdBufSetStencil(cmd, DkFace_FrontAndBack, 0xFF, 1, 0xFF);
    UnbindPicaGeometryShaderIfActive(cmd);
    const DkShader* edgeShaders[] = {mScanoutVertex, mScanoutSmaaEdgeFragment};
    dkCmdBufBindShaders(cmd, DkStageFlag_Vertex | DkStageFlag_Fragment, edgeShaders, 2);
    dkCmdBufBindTexture(cmd, DkStage_Fragment, 0, dkMakeTextureHandle(target.ColorSlot, mNearestClampSampler));
    dkCmdBufDraw(cmd, DkPrimitive_Triangles, 3, 1, 0, 0);
    mDevice.NoteRenderTargetWrite();
    if (smaa.HwCompressed) {
        mDevice.NoteCompressedTargetWrite();
    }

    // Pass 1 cleared and wrote the S8 stencil plane that Pass 2 early-rejects
    // against, so this barrier always stays the strict DkBarrier_Full + Image.
    EmitPicaPostBarrier(mDevice, cmd, Deko3d::PlanPicaPostStencilWaveBarrier(mLeanBarriers, smaa.HwCompressed));

    // Pass 2: analytical subpixel trapezoid blend weights with 2-texel linear
    // edge search + early-stencil rejection (smaa.Edges [linear] -> smaa.Weights).
    const DkImageView* weightsRt[] = {&smaa.WeightsView};
    dkCmdBufBindRenderTargets(cmd, weightsRt, 1, &smaa.StencilView);
    dkCmdBufSetScissors(cmd, 0, &smaaClearScissor, 1);
    dkCmdBufClearColorFloat(cmd, 0, DkColorMask_RGBA, 0.0F, 0.0F, 0.0F, 0.0F);
    dkCmdBufSetScissors(cmd, 0, &smaaWeightScissor, 1);
    dkCmdBufBindDepthStencilState(cmd, &smaaWeightStencil);
    dkCmdBufSetStencil(cmd, DkFace_FrontAndBack, 0x00, 1, 0xFF);
    UnbindPicaGeometryShaderIfActive(cmd);
    const DkShader* weightShaders[] = {mScanoutVertex, mScanoutSmaaWeightFragment};
    dkCmdBufBindShaders(cmd, DkStageFlag_Vertex | DkStageFlag_Fragment, weightShaders, 2);
    dkCmdBufBindTexture(cmd, DkStage_Fragment, 0, dkMakeTextureHandle(smaa.EdgesSlot, mLinearClampSampler));
    dkCmdBufDraw(cmd, DkPrimitive_Triangles, 3, 1, 0, 0);
    mDevice.NoteRenderTargetWrite();
    if (smaa.HwCompressed) {
        mDevice.NoteCompressedTargetWrite();
    }
    dkCmdBufBindDepthStencilState(cmd, &depthStencil);

    if (!fuseWithPost) {
        // Pass 2 only tested stencil (Keep ops) and wrote smaa.Weights; Pass 3
        // samples it and renders target.FxaaAlt. Fold ZCULL invalidate into the
        // draining post-weights barrier so SMAA does not leave PendingInvalidate
        // armed on every frame (Fix A, zero extra barriers).
        Deko3d::PicaPostFxBarrierPlan postWeights =
            Deko3d::PlanPicaPostColorChainBarrier(mLeanBarriers, smaa.HwCompressed || target.HwCompressed);
        const bool zcullInvalidated =
            Deko3d::FoldPicaZcullIntoPostBarrier(postWeights, mDevice.ZcullEnabled());
        EmitPicaPostBarrier(mDevice, cmd, postWeights);
        mZcullTracker.OnDepthResolveOrExternalWrite(zcullInvalidated);

        // Pass 3 (standalone fallback when post pass is off): directional
        // neighborhood blending (target.Color + smaa.Weights -> target.FxaaAlt).
        const DkImageView* altRt[] = {&target.FxaaAltView};
        dkCmdBufBindRenderTargets(cmd, altRt, 1, nullptr);
        dkCmdBufSetScissors(cmd, 0, &smaaBlendScissor, 1);
        UnbindPicaGeometryShaderIfActive(cmd);
        const DkShader* blendShaders[] = {mScanoutVertex, mScanoutSmaaBlendFragment};
        dkCmdBufBindShaders(cmd, DkStageFlag_Vertex | DkStageFlag_Fragment, blendShaders, 2);
        dkCmdBufBindTexture(cmd, DkStage_Fragment, 0, dkMakeTextureHandle(target.ColorSlot, mLinearClampSampler));
        dkCmdBufBindTexture(cmd, DkStage_Fragment, 1, dkMakeTextureHandle(smaa.WeightsSlot, mNearestClampSampler));
        dkCmdBufDraw(cmd, DkPrimitive_Triangles, 3, 1, 0, 0);
        mDevice.NoteRenderTargetWrite();
        if (target.HwCompressed) {
            mDevice.NoteCompressedTargetWrite();
        }

        if (Deko3d::ShouldEmitSmaaTrailingBarrier(false, postPassFollows)) {
            // No post-FX pass follows: the next reader is unknown, keep DkBarrier_Full.
            EmitPicaPostBarrier(mDevice, cmd, Deko3d::PlanPicaPostTrailingBarrier());
        }

        std::swap(target.Memory, target.FxaaAltMemory);
        std::swap(target.Color, target.FxaaAltColor);
        std::swap(target.ColorSlot, target.FxaaAltSlot);
        std::swap(target.Bytes, target.FxaaAltBytes);
        dkImageViewDefaults(&target.ColorView, &target.Color);
        dkImageViewDefaults(&target.FxaaAltView, &target.FxaaAltColor);
        mTargets.BumpTargetWrite(target);
        mDevice.Checkpoint("smaa", contentW, contentH);
    } else {
        // Fused path: Pass 3 is performed inside scanout_post_smaa_fsh.glsl, and
        // the following Bloom / AO / Post pass opens with its own DkBarrier_Full
        // (which folds kDekoInvalidateZcull in Fix A).
        mZcullTracker.OnDepthResolveOrExternalWrite(/*alreadyInvalidatedByBarrier=*/false);
        mDevice.Checkpoint("smaa.weights", contentW, contentH);
    }
    ++mCounters.PicaSmaaPasses;

    const bool swizzleSet = mDrawState.ViewportSwizzleSet;
    mBoundTarget = nullptr;
    mBoundDepth = nullptr;
    mBoundTargetIsMsaa = false;
    mBoundDepthIsMsaa = false;
    mDrawState.Reset();
    mDrawState.ViewportSwizzleSet = swizzleSet;
    return true;
}

bool GfxRenderingAPIDeko3d::RenderPicaSmaaAndBloomInterleaved(PicaTarget& target, const PicaScanoutUvParams& uvParams,
                                                              PicaBloomPlan* planOut, bool applyGrade) {
    if (!FusedSmaaPostShadersReady() || mScanoutBloomDownVertex == nullptr ||
        mScanoutBloomDownFragment == nullptr || mScanoutBloomBlurFragment == nullptr ||
        target.MsaaSamples > 1U || target.Memory == nullptr || target.ColorSlot >= PicaResources::kMaxImages ||
        uvParams.RcpTexU <= 0.0F || uvParams.RcpTexV <= 0.0F) {
        return false;
    }
    const uint32_t contentW = PicaPostPassContentWidth(target.Extent);
    const uint32_t contentH = target.Extent.Height;
    const uint32_t allocW = target.Alloc.Width;
    const uint32_t allocH = target.Alloc.Height;
    if (contentW == 0U || contentH == 0U || allocW == 0U || allocH == 0U) {
        return false;
    }
    const auto bloomAllocW = static_cast<uint32_t>(std::max(1.0F, std::round(1.0F / uvParams.RcpTexU)));
    const auto bloomAllocH = static_cast<uint32_t>(std::max(1.0F, std::round(1.0F / uvParams.RcpTexV)));
    const auto bloomContentW = static_cast<uint32_t>(std::max(1.0F, std::round(uvParams.ScaleU / uvParams.RcpTexU)));
    const auto bloomContentH = static_cast<uint32_t>(std::max(1.0F, std::round(uvParams.ScaleV / uvParams.RcpTexV)));
    PicaBloomPlan plan = PlanPicaBloom(bloomContentW, bloomContentH, bloomAllocW, bloomAllocH);
    ApplyPicaBloomTuning(plan, mPostTuning);
    if (plan.Width == 0U || plan.AllocWidth == 0U || !mTargets.EnsureSmaa(allocW, allocH) ||
        !mTargets.EnsureBloom(plan.AllocWidth, plan.AllocHeight)) {
        return false;
    }
    const bool wantWide = mPostTuning.BloomWide > 0.001F && plan.WideWidth > 0U && plan.WideHeight > 0U;
    const bool wideReady = wantWide && mTargets.EnsureBloomWide(plan.WideAllocWidth, plan.WideAllocHeight);
    const uint32_t bloomPassCount = wideReady ? 6U : 3U;
    const StreamSpan params =
        mDevice.Stream((1U + bloomPassCount) * DK_UNIFORM_BUF_ALIGNMENT, DK_UNIFORM_BUF_ALIGNMENT);
    if (params.Cpu == nullptr) {
        return false;
    }
    if (planOut != nullptr) {
        *planOut = plan;
    }
    const PicaSmaaPassParams smaaParams = BuildPicaSmaaPassParams(uvParams, contentW, contentH);
    std::memcpy(params.Cpu, &smaaParams, sizeof(smaaParams));
    const bool flip = Deko3d::ClipYSwizzleNegates(mFlipY);
    for (int pass = 0; pass < static_cast<int>(bloomPassCount); ++pass) {
        const PicaBloomPassParams pp = BuildPicaBloomPassParams(uvParams, flip, plan, pass, mPostTuning, applyGrade);
        std::memcpy(static_cast<uint8_t*>(params.Cpu) + static_cast<size_t>(1 + pass) * DK_UNIFORM_BUF_ALIGNMENT, &pp,
                    sizeof(pp));
    }

    PicaSmaaTargets& smaa = mTargets.Smaa();
    PicaBloomImages& images = mTargets.Bloom();
    const DkGpuAddr smaaUboGpu = params.Gpu;
    const auto bloomUboGpu = [&](uint32_t pass) noexcept -> DkGpuAddr {
        return params.Gpu + static_cast<DkGpuAddr>(1U + pass) * DK_UNIFORM_BUF_ALIGNMENT;
    };

    DkCmdBuf cmd = mDevice.Cmd();
    BindMultisampleMode(1U);
    const bool descriptorWritten = mResources.TakeDescriptorWritten();
    const bool codeWritten = mShaders.TakeCodeWritten();
    const Deko3d::PicaPostFxBarrierPlan prePass =
        Deko3d::PlanPicaPostFxBarrier(descriptorWritten, codeWritten);
    if (prePass.EmitPreWfi) {
        dkCmdBufBarrier(cmd, DkBarrier_Full, 0U);
    }
    dkCmdBufBarrier(cmd, static_cast<DkBarrier>(prePass.Mode), prePass.Flags);
    mDevice.ClearRenderTargetDirty();
    mDevice.ClearCompressedTargetDirty();

    DkRasterizerState rasterizer;
    dkRasterizerStateDefaults(&rasterizer);
    rasterizer.cullMode = DkFace_None;
    dkCmdBufBindRasterizerState(cmd, &rasterizer);
    DkDepthStencilState depthStencil;
    dkDepthStencilStateDefaults(&depthStencil);
    depthStencil.depthTestEnable = 0;
    depthStencil.depthWriteEnable = 0;
    depthStencil.stencilTestEnable = 0;
    DkDepthStencilState smaaEdgeStencil = depthStencil;
    smaaEdgeStencil.stencilTestEnable = 1;
    smaaEdgeStencil.stencilFrontFailOp = DkStencilOp_Keep;
    smaaEdgeStencil.stencilFrontDepthFailOp = DkStencilOp_Keep;
    smaaEdgeStencil.stencilFrontPassOp = DkStencilOp_Replace;
    smaaEdgeStencil.stencilFrontCompareOp = DkCompareOp_Always;
    smaaEdgeStencil.stencilBackFailOp = DkStencilOp_Keep;
    smaaEdgeStencil.stencilBackDepthFailOp = DkStencilOp_Keep;
    smaaEdgeStencil.stencilBackPassOp = DkStencilOp_Replace;
    smaaEdgeStencil.stencilBackCompareOp = DkCompareOp_Always;
    DkDepthStencilState smaaWeightStencil = depthStencil;
    smaaWeightStencil.stencilTestEnable = 1;
    smaaWeightStencil.stencilFrontFailOp = DkStencilOp_Keep;
    smaaWeightStencil.stencilFrontDepthFailOp = DkStencilOp_Keep;
    smaaWeightStencil.stencilFrontPassOp = DkStencilOp_Keep;
    smaaWeightStencil.stencilFrontCompareOp = DkCompareOp_Equal;
    smaaWeightStencil.stencilBackFailOp = DkStencilOp_Keep;
    smaaWeightStencil.stencilBackDepthFailOp = DkStencilOp_Keep;
    smaaWeightStencil.stencilBackPassOp = DkStencilOp_Keep;
    smaaWeightStencil.stencilBackCompareOp = DkCompareOp_Equal;
    DkColorState colorState;
    dkColorStateDefaults(&colorState);
    dkCmdBufBindColorState(cmd, &colorState);
    DkColorWriteState writeState;
    dkColorWriteStateDefaults(&writeState);
    dkCmdBufBindColorWriteState(cmd, &writeState);
    dkCmdBufBindVtxAttribState(cmd, nullptr, 0);
    dkCmdBufBindVtxBufferState(cmd, nullptr, 0);

    const Deko3d::PicaRect smaaEdgeRect = Deko3d::PlanPicaPostPassScissor(
        contentW, contentH, target.PrimaryTransferRectValid, target.PrimaryTransferRect,
        Deko3d::kPicaSmaaEdgeScissorMarginPx);
    const Deko3d::PicaRect smaaWeightRect = Deko3d::PlanPicaPostPassScissor(
        contentW, contentH, target.PrimaryTransferRectValid, target.PrimaryTransferRect,
        Deko3d::kPicaSmaaWeightScissorMarginPx);
    const DkScissor smaaEdgeScissor = {
        static_cast<uint32_t>(smaaEdgeRect.X), static_cast<uint32_t>(smaaEdgeRect.Y),
        static_cast<uint32_t>(smaaEdgeRect.Width), static_cast<uint32_t>(smaaEdgeRect.Height)};
    const DkScissor smaaWeightScissor = {
        static_cast<uint32_t>(smaaWeightRect.X), static_cast<uint32_t>(smaaWeightRect.Y),
        static_cast<uint32_t>(smaaWeightRect.Width), static_cast<uint32_t>(smaaWeightRect.Height)};
    const Deko3d::PicaRect smaaClearRect = Deko3d::PlanPicaColorClearRect(
        smaa.HwCompressed, contentW, contentH, smaa.Width, smaa.Height);
    const DkScissor smaaClearScissor = {
        static_cast<uint32_t>(smaaClearRect.X), static_cast<uint32_t>(smaaClearRect.Y),
        static_cast<uint32_t>(smaaClearRect.Width), static_cast<uint32_t>(smaaClearRect.Height)};
    const DkScissor bloomScissor = {0, 0, plan.Width, plan.Height};
    const auto& outputs = Deko3d::kPicaBloomPassOutputIndices;
    // Wave 1 writes the S8 stencil (always strict); wave 2 writes smaa.Weights
    // (strict when CBC-compressed); later waves touch uncompressed bloom images only.
    const Deko3d::PicaPostFxBarrierPlan afterStencilWave =
        Deko3d::PlanPicaPostStencilWaveBarrier(mLeanBarriers, smaa.HwCompressed);
    const Deko3d::PicaPostFxBarrierPlan afterWeightsWave =
        Deko3d::PlanPicaPostColorChainBarrier(mLeanBarriers, smaa.HwCompressed);
    const Deko3d::PicaPostFxBarrierPlan betweenBloomPasses =
        Deko3d::PlanPicaBloomBetweenPassesBarrier(/*anyTargetHwCompressed=*/false);

    // Barrier 1 wave: SMAA Pass 1 (target.Color -> smaa.Edges + stencil=1) + Bloom Pass 0
    // (target.Color -> bloom[0]). Both read target.Color with zero dependency.
    ApplyDkViewport(cmd, 0.0F, 0.0F, static_cast<float>(contentW), static_cast<float>(contentH));
    const DkImageView* edgesRt[] = {&smaa.EdgesView};
    dkCmdBufBindRenderTargets(cmd, edgesRt, 1, &smaa.StencilView);
    dkCmdBufSetScissors(cmd, 0, &smaaClearScissor, 1);
    dkCmdBufClearColorFloat(cmd, 0, DkColorMask_RGBA, 0.0F, 0.0F, 0.0F, 0.0F);
    dkCmdBufClearDepthStencil(cmd, false, 1.0F, 0xFF, 0);
    dkCmdBufSetScissors(cmd, 0, &smaaEdgeScissor, 1);
    dkCmdBufBindDepthStencilState(cmd, &smaaEdgeStencil);
    dkCmdBufSetStencil(cmd, DkFace_FrontAndBack, 0xFF, 1, 0xFF);
    UnbindPicaGeometryShaderIfActive(cmd);
    const DkShader* edgeShaders[] = {mScanoutVertex, mScanoutSmaaEdgeFragment};
    dkCmdBufBindShaders(cmd, DkStageFlag_Vertex | DkStageFlag_Fragment, edgeShaders, 2);
    dkCmdBufBindUniformBuffer(cmd, DkStage_Fragment, 0, smaaUboGpu, DK_UNIFORM_BUF_ALIGNMENT);
    dkCmdBufBindTexture(cmd, DkStage_Fragment, 0, dkMakeTextureHandle(target.ColorSlot, mNearestClampSampler));
    dkCmdBufDraw(cmd, DkPrimitive_Triangles, 3, 1, 0, 0);
    mDevice.NoteRenderTargetWrite();
    if (smaa.HwCompressed) {
        mDevice.NoteCompressedTargetWrite();
    }

    dkCmdBufBindDepthStencilState(cmd, &depthStencil);
    dkCmdBufSetScissors(cmd, 0, &bloomScissor, 1);
    ApplyDkViewport(cmd, 0.0F, 0.0F, static_cast<float>(plan.Width), static_cast<float>(plan.Height));
    const DkImageView* bloom0Rt[] = {&images.View[outputs[0]]};
    dkCmdBufBindRenderTargets(cmd, bloom0Rt, 1, nullptr);
    UnbindPicaGeometryShaderIfActive(cmd);
    const DkShader* bloomDownShaders[] = {mScanoutBloomDownVertex, mScanoutBloomDownFragment};
    dkCmdBufBindShaders(cmd, DkStageFlag_Vertex | DkStageFlag_Fragment, bloomDownShaders, 2);
    const DkGpuAddr bloom0UboGpu = bloomUboGpu(0U);
    const DkResHandle bloom0TexHandle = dkMakeTextureHandle(target.ColorSlot, mLinearClampSampler);
    dkCmdBufBindUniformBuffer(cmd, DkStage_Vertex, 0, bloom0UboGpu, DK_UNIFORM_BUF_ALIGNMENT);
    dkCmdBufBindTexture(cmd, DkStage_Vertex, 0, bloom0TexHandle);
    dkCmdBufBindUniformBuffer(cmd, DkStage_Fragment, 0, bloom0UboGpu, DK_UNIFORM_BUF_ALIGNMENT);
    dkCmdBufBindTexture(cmd, DkStage_Fragment, 0, bloom0TexHandle);
    dkCmdBufDraw(cmd, DkPrimitive_Triangles, 3, 1, 0, 0);
    mDevice.NoteRenderTargetWrite();

    // Barrier 2 wave: SMAA Pass 2 (smaa.Edges -> smaa.Weights) + Bloom Pass 1
    // (bloom[0] -> bloom[1]). Independent inputs and outputs.
    EmitPicaPostBarrier(mDevice, cmd, afterStencilWave);

    ApplyDkViewport(cmd, 0.0F, 0.0F, static_cast<float>(contentW), static_cast<float>(contentH));
    const DkImageView* weightsRt[] = {&smaa.WeightsView};
    dkCmdBufBindRenderTargets(cmd, weightsRt, 1, &smaa.StencilView);
    dkCmdBufSetScissors(cmd, 0, &smaaClearScissor, 1);
    dkCmdBufClearColorFloat(cmd, 0, DkColorMask_RGBA, 0.0F, 0.0F, 0.0F, 0.0F);
    dkCmdBufSetScissors(cmd, 0, &smaaWeightScissor, 1);
    dkCmdBufBindDepthStencilState(cmd, &smaaWeightStencil);
    dkCmdBufSetStencil(cmd, DkFace_FrontAndBack, 0x00, 1, 0xFF);
    UnbindPicaGeometryShaderIfActive(cmd);
    const DkShader* weightShaders[] = {mScanoutVertex, mScanoutSmaaWeightFragment};
    dkCmdBufBindShaders(cmd, DkStageFlag_Vertex | DkStageFlag_Fragment, weightShaders, 2);
    dkCmdBufBindUniformBuffer(cmd, DkStage_Fragment, 0, smaaUboGpu, DK_UNIFORM_BUF_ALIGNMENT);
    dkCmdBufBindTexture(cmd, DkStage_Fragment, 0, dkMakeTextureHandle(smaa.EdgesSlot, mLinearClampSampler));
    dkCmdBufDraw(cmd, DkPrimitive_Triangles, 3, 1, 0, 0);
    mDevice.NoteRenderTargetWrite();
    if (smaa.HwCompressed) {
        mDevice.NoteCompressedTargetWrite();
    }
    dkCmdBufBindDepthStencilState(cmd, &depthStencil);

    dkCmdBufSetScissors(cmd, 0, &bloomScissor, 1);
    ApplyDkViewport(cmd, 0.0F, 0.0F, static_cast<float>(plan.Width), static_cast<float>(plan.Height));
    const DkImageView* bloom1Rt[] = {&images.View[outputs[1]]};
    dkCmdBufBindRenderTargets(cmd, bloom1Rt, 1, nullptr);
    UnbindPicaGeometryShaderIfActive(cmd);
    const DkShader* blurShaders[] = {mScanoutVertex, mScanoutBloomBlurFragment};
    dkCmdBufBindShaders(cmd, DkStageFlag_Vertex | DkStageFlag_Fragment, blurShaders, 2);
    dkCmdBufBindUniformBuffer(cmd, DkStage_Fragment, 0, bloomUboGpu(1U), DK_UNIFORM_BUF_ALIGNMENT);
    dkCmdBufBindTexture(cmd, DkStage_Fragment, 0, dkMakeTextureHandle(images.Slot[0], mLinearClampSampler));
    dkCmdBufDraw(cmd, DkPrimitive_Triangles, 3, 1, 0, 0);
    mDevice.NoteRenderTargetWrite();

    // Barrier 3 wave: Bloom Pass 2 (bloom[1] -> bloom[2]). Fold ZCULL
    // invalidate into the draining post-weights barrier (Fix A, zero extra
    // barriers) so SMAA does not arm a redundant PendingInvalidate.
    Deko3d::PicaPostFxBarrierPlan afterWeightsBarrier = afterWeightsWave;
    const bool zcullInvalidated =
        Deko3d::FoldPicaZcullIntoPostBarrier(afterWeightsBarrier, mDevice.ZcullEnabled());
    EmitPicaPostBarrier(mDevice, cmd, afterWeightsBarrier);
    mZcullTracker.OnDepthResolveOrExternalWrite(zcullInvalidated);

    const DkImageView* bloom2Rt[] = {&images.View[outputs[2]]};
    dkCmdBufBindRenderTargets(cmd, bloom2Rt, 1, nullptr);
    dkCmdBufBindUniformBuffer(cmd, DkStage_Fragment, 0, bloomUboGpu(2U), DK_UNIFORM_BUF_ALIGNMENT);
    dkCmdBufBindTexture(cmd, DkStage_Fragment, 0, dkMakeTextureHandle(images.Slot[1], mLinearClampSampler));
    dkCmdBufDraw(cmd, DkPrimitive_Triangles, 3, 1, 0, 0);
    mDevice.NoteRenderTargetWrite();

    if (wideReady) {
        const DkScissor wideScissor = {0, 0, plan.WideWidth, plan.WideHeight};
        dkCmdBufSetScissors(cmd, 0, &wideScissor, 1);
        ApplyDkViewport(cmd, 0.0F, 0.0F, static_cast<float>(plan.WideWidth), static_cast<float>(plan.WideHeight));
        const uint32_t wideInputs[2] = {images.Slot[2], images.WideSlot[0]};
        for (int wp = 0; wp < 2; ++wp) {
            const uint32_t pass = static_cast<uint32_t>(3 + wp);
            EmitPicaPostBarrier(mDevice, cmd, betweenBloomPasses);
            const DkImageView* wideColors[] = {&images.WideView[wp]};
            dkCmdBufBindRenderTargets(cmd, wideColors, 1, nullptr);
            UnbindPicaGeometryShaderIfActive(cmd);
            dkCmdBufBindShaders(cmd, DkStageFlag_Vertex | DkStageFlag_Fragment, blurShaders, 2);
            dkCmdBufBindUniformBuffer(cmd, DkStage_Fragment, 0, bloomUboGpu(pass), DK_UNIFORM_BUF_ALIGNMENT);
            dkCmdBufBindTexture(cmd, DkStage_Fragment, 0,
                                dkMakeTextureHandle(wideInputs[wp], mLinearClampSampler));
            dkCmdBufDraw(cmd, DkPrimitive_Triangles, 3, 1, 0, 0);
            mDevice.NoteRenderTargetWrite();
        }
        EmitPicaPostBarrier(mDevice, cmd, betweenBloomPasses);
        dkCmdBufSetScissors(cmd, 0, &bloomScissor, 1);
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
        UnbindPicaGeometryShaderIfActive(cmd);
        dkCmdBufBindShaders(cmd, DkStageFlag_Vertex | DkStageFlag_Fragment, blurShaders, 2);
        dkCmdBufBindUniformBuffer(cmd, DkStage_Fragment, 0, bloomUboGpu(5U), DK_UNIFORM_BUF_ALIGNMENT);
        dkCmdBufBindTexture(cmd, DkStage_Fragment, 0,
                            dkMakeTextureHandle(images.WideSlot[1], mLinearClampSampler));
        dkCmdBufDraw(cmd, DkPrimitive_Triangles, 3, 1, 0, 0);
        mDevice.NoteRenderTargetWrite();
    }

    mDevice.Checkpoint("smaa.weights", contentW, contentH);
    ++mCounters.PicaSmaaPasses;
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

void GfxRenderingAPIDeko3d::ApplyTargetFxaa(PicaTarget& target, PicaDepthTarget* sceneDepth) {
    if (target.PostArmedByComposite) {
        // The bound depth belongs to the composite, not to the scene it shows.
        sceneDepth = nullptr;
    }
    const uint32_t contentW = PicaPostPassContentWidth(target.Extent);
    const uint32_t contentH = target.Extent.Height;
    const uint32_t allocW = target.Alloc.Width;
    const uint32_t allocH = target.Alloc.Height;
    if (contentW == 0U || contentH == 0U || allocW == 0U || allocH == 0U) {
        ResolvePicaTargetMsaaIfDirty(target, /*exitMsaa=*/true);
        return;
    }
    const bool skipBlackoutPostFx = Deko3d::ShouldSkipBlackoutPostEffects(Deko3dOpaqueBlackoutActive());
    if (skipBlackoutPostFx) {
        // Verified solid-black fade frame: resolve MSAA if dirty and skip AO,
        // Bloom, FXAA/Post/Grade, barrier, and target swap completely.
        ResolvePicaTargetMsaaIfDirty(target, /*exitMsaa=*/true);
        target.FxaaAppliedSinceClear = true;
        return;
    }
    RecordPicaDepthProbes(target, sceneDepth);
    const bool bloomMode = mFrameBloomActive && mScanoutPostFragment != nullptr && !skipBlackoutPostFx;
    const bool grade = mScanoutPostFragment != nullptr &&
                       Deko3d::IsEffectivePicaTitleGradeActive(
                           mFrameGradeActive, mPostTuning, bloomMode, mFrameDisplayColorProfile);
    const bool sharpen = mFrameSharpenActive && mPostTuning.SharpenStrength > 0.0F && mScanoutPostFragment != nullptr;
    const bool hasMatchingDepth = sceneDepth != nullptr && sceneDepth->Alloc.Width == allocW &&
                                  sceneDepth->Alloc.Height == allocH;
    const bool wantAo = mFrameAoActive && mScanoutPostFragment != nullptr && !skipBlackoutPostFx &&
                        (mPostTuning.Ao > 0.0F || mPostTuning.AoShine > 0.0F) && hasMatchingDepth;
    const bool wantEdgeAa =
        Deko3d::ShouldEnablePicaMsaaEdgeAa(target.MsaaSamples, mPostTuning) &&
        mScanoutPostFragment != nullptr;
    const bool usePostShader = Deko3d::ShouldRunPicaPostShader(
        grade, sharpen, bloomMode, mPostTuning, wantAo, wantEdgeAa);
    const bool wantSmaa = Deko3d::ShouldUsePicaSmaa(
        mFrameSmaaActive, target.MsaaSamples, skipBlackoutPostFx,
        usePostShader ? (FusedSmaaPostShadersReady() || SmaaShadersReady()) : SmaaShadersReady());
    if (!usePostShader && target.MsaaSamples > 1U) {
        // Hardware MSAA already antialiased 3D geometry silhouettes; resolve
        // MSAA cleanly and skip the standalone FXAA-only fullscreen pass.
        ResolvePicaTargetMsaaIfDirty(target, /*exitMsaa=*/true);
        target.FxaaAppliedSinceClear = true;
        return;
    }
    if (!usePostShader && !wantSmaa && (!mFrameFxaaActive || mScanoutFxaaFragment == nullptr)) {
        ResolvePicaTargetMsaaIfDirty(target, /*exitMsaa=*/true);
        target.FxaaAppliedSinceClear = true;
        return;
    }
    const bool needBloomImage = bloomMode && PicaPostNeedsBloomImage(mPostTuning);
    const bool wantDepthCas = sharpen && !skipBlackoutPostFx && mPostTuning.CasFarFade > 0.0F &&
                              mPostTuning.AoDepthMode <= 1U && hasMatchingDepth;

    // Fused 2x MSAA resolve + 3D remaster post (including EdgeAA and Bloom/GI)
    // + direct half-res MSAA depth AO: eliminates standalone color resolve,
    // FxaaAlt allocation/swap, and Z24S8 depth resolve by reading
    // ColorMsaa/DepthMsaa (2DMS) directly and writing into 1x target.ColorView.
    const bool msaaColorLive =
        target.MsaaColorDirty ||
        (target.MsaaActive && !target.MsaaPendingColorClear && target.Saw3dDrawSinceClear);
    bool useFusedMsaa2x = Deko3d::CanUseFusedMsaa2xPostPass(
        target.MsaaSamples, target.MsaaMemory != nullptr, target.Memory != nullptr, msaaColorLive,
        target.PostArmedByComposite, usePostShader, needBloomImage, wantEdgeAa,
        mScanoutPostMsaaFragment != nullptr, wantAo, wantDepthCas, hasMatchingDepth,
        sceneDepth != nullptr ? sceneDepth->MsaaSamples : 1U,
        sceneDepth != nullptr && sceneDepth->MsaaMemory != nullptr,
        sceneDepth != nullptr && sceneDepth->MsaaHwCompressed,
        sceneDepth != nullptr && sceneDepth->PendingMsaaClear,
        mScanoutAoMsaaFragment != nullptr,
        mScanoutBloomDownMsaaVertex != nullptr && mScanoutBloomDownMsaaFragment != nullptr &&
        mScanoutBloomBlurFragment != nullptr);
    uint32_t fusedColorMsaaSlot = PicaResources::kMaxImages;
    uint32_t fusedDepthMsaaSlot = PicaResources::kMaxImages;
    if (useFusedMsaa2x) {
        fusedColorMsaaSlot = mTargets.EnsureColorMsaaSampleSlot(target);
        if (wantAo || wantDepthCas) {
            fusedDepthMsaaSlot = mTargets.EnsureDepthMsaaSampleSlot(*sceneDepth);
        }
        if (fusedColorMsaaSlot >= PicaResources::kMaxImages ||
            ((wantAo || wantDepthCas) && fusedDepthMsaaSlot >= PicaResources::kMaxImages)) {
            useFusedMsaa2x = false;
        }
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
    constexpr uint32_t kPostUboBytes =
        AlignUp(static_cast<uint32_t>(sizeof(PicaScanoutPostParams)), DK_UNIFORM_BUF_ALIGNMENT);

    if (useFusedMsaa2x) {
        // Close any open draw run before direct MSAA Bloom/AO + fused resolve/post.
        MarkDrawRun();
        PicaBloomPlan bloomPlan{};
        const bool bloomRendered =
            needBloomImage &&
            RenderPicaBloom(fusedColorMsaaSlot, uvParams, &bloomPlan, target.HwCompressed, grade,
                            /*sourceIsMsaa=*/true);
        const bool bloomPost = bloomMode && (!needBloomImage || bloomRendered);
        PicaAoPlan aoPlan{};
        bool aoRendered = false;
        if (wantAo) {
            aoRendered = RenderPicaHalfResAo(fusedDepthMsaaSlot, target.Extent, target.Alloc, &aoPlan,
                                             /*depthIsMsaa=*/true, /*depthAlreadyDrained=*/bloomRendered);
        }
        const StreamSpan params = mDevice.Stream(kPostUboBytes, DK_UNIFORM_BUF_ALIGNMENT);
        if (params.Cpu == nullptr) {
            ResolvePicaTargetMsaaIfDirty(target, /*exitMsaa=*/true);
            target.FxaaAppliedSinceClear = true;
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
        Deko3d::PicaPostFxBarrierPlan prePost =
            Deko3d::PlanPicaPostFxBarrier(descriptorWritten, codeWritten);
        const bool foldMsaaZcull = Deko3d::FoldPicaZcullIntoEndOf3dPostBarrier(
            prePost, mDevice.ZcullEnabled(),
            mZcullTracker.PendingInvalidate, mZcullTracker.CleanSinceInvalidate);
        if (prePost.EmitPreWfi) {
            dkCmdBufBarrier(cmd, DkBarrier_Full, 0U);
        }
        dkCmdBufBarrier(cmd, static_cast<DkBarrier>(prePost.Mode), prePost.Flags);
        if (foldMsaaZcull) {
            mZcullTracker.OnDepthResolveOrExternalWrite(/*alreadyInvalidatedByBarrier=*/true);
        }
        mDevice.ClearRenderTargetDirty();
        mDevice.ClearCompressedTargetDirty();

        const DkImageView* colors[] = {&target.ColorView};
        dkCmdBufBindRenderTargets(cmd, colors, 1, nullptr);
        const Deko3d::PicaRect postScissor = Deko3d::PlanPicaPostPassScissor(
            contentW, contentH, target.PrimaryTransferRectValid, target.PrimaryTransferRect);
        const DkScissor whole = {static_cast<uint32_t>(postScissor.X), static_cast<uint32_t>(postScissor.Y),
                                 static_cast<uint32_t>(postScissor.Width), static_cast<uint32_t>(postScissor.Height)};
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

        const float currentScale = PicaTargetNominalScale(target.Extent);
        PicaScanoutPostParams post =
            BuildPicaScanoutPostParams(uvParams, /*fxaa=*/false, grade, bloomPost, mPostTuning, sharpen);
        ApplyPicaDrsCasAttenuation(post, currentScale);
        if (wantEdgeAa) {
            EnablePicaScanoutPostEdgeAa(post, mPostTuning, target.MsaaSamples);
        }
        SetPicaScanoutPostMsaaMaxCoord(post, contentW, contentH);
        if (bloomRendered) {
            SetPicaScanoutPostBloomSubrect(post, bloomPlan);
        }
        if (aoRendered) {
            EnablePicaScanoutPostAo(post, mPostTuning,
                                    mPostTuning.AoRadius * currentScale * rcpW,
                                    mPostTuning.AoRadius * target.Extent.ScaleY * rcpH);
            SetPicaScanoutPostHalfResAo(post, aoPlan, mPostTuning);
            ++mCounters.PicaAoPasses;
        }
        if (wantDepthCas) {
            EnablePicaScanoutPostDepthCas(post, mPostTuning);
        }
        std::memcpy(params.Cpu, &post, sizeof(post));

        const bool postHasBloomOrGi =
            bloomPost && (post.BloomMix > 0.0F || post.GiStrength > 0.0F || post.GiContrast > 0.0F);
        const bool useFastResolveGrade = Deko3d::CanUseFastMsaa2xResolveGradePass(
            /*useFusedMsaa2x=*/true, post.Grade != 0.0F, post.SharpenStrength > 0.0F, postHasBloomOrGi,
            aoRendered, wantEdgeAa, wantDepthCas, post.Lightroom != 0.0F,
            mScanoutResolveGradeMsaaFragment != nullptr);
        const bool useFastMsaaNoGiVib =
            !useFastResolveGrade &&
            Deko3d::CanUseFastMsaa2xNoGiVibPostPass(post, target.MsaaSamples,
                                                    mScanoutPostMsaaFastNoGiVibFragment != nullptr);
        const bool useLeanMsaaPost =
            !useFastResolveGrade &&
            (useFastMsaaNoGiVib ||
             Deko3d::CanUseLeanMsaa2xPostPass(post, target.MsaaSamples, mScanoutPostMsaaLeanFragment != nullptr));
        const DkShader* postMsaaFrag =
            useFastResolveGrade
                ? mScanoutResolveGradeMsaaFragment
                : (useFastMsaaNoGiVib
                       ? mScanoutPostMsaaFastNoGiVibFragment
                       : (useLeanMsaaPost ? mScanoutPostMsaaLeanFragment : mScanoutPostMsaaFragment));
        UnbindPicaGeometryShaderIfActive(cmd);
        const DkShader* shaders[] = {
            mScanoutVertex,
            postMsaaFrag,
        };
        dkCmdBufBindShaders(cmd, DkStageFlag_Vertex | DkStageFlag_Fragment, shaders, 2);
        dkCmdBufBindUniformBuffer(cmd, DkStage_Fragment, 0, params.Gpu, kPostUboBytes);
        dkCmdBufBindTexture(cmd, DkStage_Fragment, 0,
                            dkMakeTextureHandle(fusedColorMsaaSlot, mNearestClampSampler));
        if (!useFastResolveGrade) {
            const uint32_t boundBloomSlot =
                bloomRendered ? mTargets.Bloom().ResultSlot() : PicaResources::kFallbackColorImage;
            dkCmdBufBindTexture(cmd, DkStage_Fragment, 1,
                                dkMakeTextureHandle(boundBloomSlot, mLinearClampSampler));
            if (!useLeanMsaaPost) {
                const uint32_t boundDepthMsaaSlot =
                    (aoRendered || wantDepthCas) ? fusedDepthMsaaSlot : fusedColorMsaaSlot;
                dkCmdBufBindTexture(cmd, DkStage_Fragment, 2,
                                    dkMakeTextureHandle(boundDepthMsaaSlot, mNearestClampSampler));
                const uint32_t boundAoSlot = aoRendered ? mTargets.Ao().Slot : PicaResources::kFallbackColorImage;
                dkCmdBufBindTexture(cmd, DkStage_Fragment, 3,
                                    dkMakeTextureHandle(boundAoSlot, mNearestClampSampler));
            }
        }
        dkCmdBufDraw(cmd, DkPrimitive_Triangles, 3, 1, 0, 0);

        mDevice.NoteRenderTargetWrite();
        if (target.HwCompressed) {
            mDevice.NoteCompressedTargetWrite();
        }
        target.MsaaColorDirty = false;
        target.Pending1xColorClear = false;
        target.MsaaActive = false;
        target.Saw1xColorDrawSinceMsaaExit = false;
        target.ColorClearValid = false;
        target.MsaaPendingActivation = false;
        target.MsaaPendingColorClear = false;
        target.MsaaHas1xBackdrop = false;
        mTargets.NoteMsaaResolve();
        mTargets.BumpTargetWrite(target);
        target.FxaaAppliedSinceClear = true;
        ++mCounters.PicaFusedMsaaPostPasses;
        if (useFastResolveGrade) {
            ++mCounters.PicaResolveGradeMsaaPasses;
        } else if (useFastMsaaNoGiVib) {
            ++mCounters.PicaLeanMsaaPostPasses;
            ++mCounters.PicaFastMsaaNoGiVibPasses;
        } else if (useLeanMsaaPost) {
            ++mCounters.PicaLeanMsaaPostPasses;
        }
        mDevice.Checkpoint(useFastResolveGrade
                               ? "msaa.resolve.grade"
                               : (useFastMsaaNoGiVib
                                      ? "msaa.fast_nogi_vib.post"
                                      : (useLeanMsaaPost ? "msaa.lean.post" : "msaa.fused.post")),
                           contentW, contentH);

        const bool swizzleSet = mDrawState.ViewportSwizzleSet;
        mBoundTarget = nullptr;
        mBoundDepth = nullptr;
        mBoundTargetIsMsaa = false;
        mBoundDepthIsMsaa = false;
        mDrawState.Reset();
        mDrawState.ViewportSwizzleSet = swizzleSet;
        return;
    }

    // Non-fused path: resolve hardware MSAA ColorMsaa -> 1x Color and exit MSAA
    // before Bloom, 1x depth resolve, post-processing, or subsequent 2D HUD draws.
    ResolvePicaTargetMsaaIfDirty(target, /*exitMsaa=*/true);
    if (!mTargets.EnsureFxaaAlt(target)) {
        // Settled for this clear: later HUD draws do not retry the allocation.
        target.FxaaAppliedSinceClear = true;
        return;
    }
    // Close any open draw/stencil run before SMAA/Bloom/Post so remaster passes
    // (including HUD-less runs) are cleanly separated in GPU timestamps.
    MarkDrawRun();
    // Clean-room analytical SMAA 1x:
    // - When post (Grade/CAS/Bloom/AO) also runs on a 1x target, run ONLY Pass 1
    //   (Edge) + Pass 2 (2-texel linear Weight) and fuse Pass 3 (Blend) directly
    //   into scanout_post_smaa_fsh.glsl (eliminates 1 full-screen pass & swap).
    // - When post is off, fall back to the standalone 3-pass RenderPicaSmaa.
    bool useFusedSmaaPost = Deko3d::CanUseFusedSmaaPostPass(
        wantSmaa, target.MsaaSamples, usePostShader, FusedSmaaPostShadersReady());
    bool smaaRendered = false;
    PicaBloomPlan bloomPlan{};
    bool bloomRendered = false;
    if (Deko3d::CanInterleaveFusedSmaaAndBloom(useFusedSmaaPost, needBloomImage) &&
        RenderPicaSmaaAndBloomInterleaved(target, uvParams, &bloomPlan, grade)) {
        smaaRendered = true;
        bloomRendered = true;
    } else {
        if (wantSmaa) {
            if (useFusedSmaaPost) {
                smaaRendered = RenderPicaSmaa(target, uvParams, /*fuseWithPost=*/true, /*postPassFollows=*/true);
                if (!smaaRendered) {
                    useFusedSmaaPost = false;
                }
            } else {
                smaaRendered = RenderPicaSmaa(target, uvParams, /*fuseWithPost=*/false, /*postPassFollows=*/usePostShader);
            }
        }
        if (!usePostShader && (smaaRendered || !mFrameFxaaActive || mScanoutFxaaFragment == nullptr)) {
            target.FxaaAppliedSinceClear = true;
            return;
        }
        bloomRendered =
            needBloomImage && RenderPicaBloom(target.ColorSlot, uvParams, &bloomPlan, target.HwCompressed, grade);
    }
    const bool bloomPost = bloomMode && (!needBloomImage || bloomRendered);
    // Depth crease AO / convex shine and depth-attenuated CAS:
    // When hardware MSAA rendered into DepthMsaa (2DMS), resolve sample 0 into
    // 1x DepthStencil first so half-res AO and casfar read exact scene depth.
    uint32_t depthSampleSlot = PicaResources::kMaxImages;
    PicaAoPlan aoPlan{};
    bool aoRendered = false;
    if (wantAo || wantDepthCas) {
        bool depthReady = true;
        bool depthResolvedForSampling = false;
        if (sceneDepth->MsaaSamples > 1U && sceneDepth->MsaaMemory != nullptr) {
            depthReady = ResolvePicaDepthMsaaForSampling(*sceneDepth, contentW, contentH);
            depthResolvedForSampling = depthReady;
        }
        if (depthReady) {
            depthSampleSlot = mTargets.EnsureDepthSampleSlot(*sceneDepth);
            if (wantAo && depthSampleSlot != PicaResources::kMaxImages) {
                aoRendered = RenderPicaHalfResAo(
                    depthSampleSlot, target.Extent, target.Alloc, &aoPlan,
                    /*depthIsMsaa=*/false,
                    /*depthAlreadyDrained=*/(smaaRendered || bloomRendered || depthResolvedForSampling));
            }
        }
    }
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
    Deko3d::PicaPostFxBarrierPlan prePost =
        Deko3d::PlanPicaPostFxBarrier(descriptorWritten, codeWritten);
    const bool foldPostZcull =
        (!smaaRendered || useFusedSmaaPost) &&
        Deko3d::FoldPicaZcullIntoEndOf3dPostBarrier(
            prePost, mDevice.ZcullEnabled(),
            mZcullTracker.PendingInvalidate, mZcullTracker.CleanSinceInvalidate);
    if (prePost.EmitPreWfi) {
        dkCmdBufBarrier(cmd, DkBarrier_Full, 0U);
    }
    dkCmdBufBarrier(cmd, static_cast<DkBarrier>(prePost.Mode), prePost.Flags);
    if (foldPostZcull) {
        mZcullTracker.OnDepthResolveOrExternalWrite(/*alreadyInvalidatedByBarrier=*/true);
    }
    mDevice.ClearRenderTargetDirty();
    mDevice.ClearCompressedTargetDirty();

    const DkImageView* colors[] = {&target.FxaaAltView};
    dkCmdBufBindRenderTargets(cmd, colors, 1, nullptr);
    const Deko3d::PicaRect postScissor = Deko3d::PlanPicaPostPassScissor(
        contentW, contentH, target.PrimaryTransferRectValid, target.PrimaryTransferRect);
    const DkScissor whole = {static_cast<uint32_t>(postScissor.X), static_cast<uint32_t>(postScissor.Y),
                             static_cast<uint32_t>(postScissor.Width), static_cast<uint32_t>(postScissor.Height)};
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

    Deko3d::FusedSmaaPostVariant smaaPostVariant = Deko3d::FusedSmaaPostVariant::Full;
    const DkShader* smaaPostFrag = mScanoutPostSmaaFragment;
    if (usePostShader) {
        const float currentScale = PicaTargetNominalScale(target.Extent);
        const bool fxaaActive = !smaaRendered && PicaPostFxaaActiveForTarget(
            mFrameFxaaActive, grade, sharpen ? mPostTuning.SharpenStrength : 0.0F,
            currentScale, PicaTargetNominalScale(target.Alloc),
            target.MsaaSamples);
        PicaScanoutPostParams post =
            BuildPicaScanoutPostParams(uvParams, fxaaActive, grade, bloomPost, mPostTuning, sharpen);
        ApplyPicaDrsCasAttenuation(post, currentScale);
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
        if (useFusedSmaaPost) {
            SetPicaScanoutPostMsaaMaxCoord(post, contentW, contentH);
            const Deko3d::FusedSmaaPostAvailableShaders avail{
                .Full = mScanoutPostSmaaFragment != nullptr,
                .NoAo = mScanoutPostSmaaNoAoFragment != nullptr,
                .Lean = mScanoutPostSmaaLeanFragment != nullptr,
                .FastNoGi = mScanoutPostSmaaFastNoGiFragment != nullptr,
                .FastGi1 = mScanoutPostSmaaFastGi1Fragment != nullptr,
                .FastGi2 = mScanoutPostSmaaFastGi2Fragment != nullptr,
            };
            smaaPostVariant = Deko3d::SelectFusedSmaaPostVariant(post, avail);
            switch (smaaPostVariant) {
                case Deko3d::FusedSmaaPostVariant::FastGi1:
                    smaaPostFrag = mScanoutPostSmaaFastGi1Fragment;
                    break;
                case Deko3d::FusedSmaaPostVariant::FastGi2:
                    smaaPostFrag = mScanoutPostSmaaFastGi2Fragment;
                    break;
                case Deko3d::FusedSmaaPostVariant::FastNoGi:
                    smaaPostFrag = mScanoutPostSmaaFastNoGiFragment;
                    break;
                case Deko3d::FusedSmaaPostVariant::Lean:
                    smaaPostFrag = mScanoutPostSmaaLeanFragment;
                    break;
                case Deko3d::FusedSmaaPostVariant::NoAo:
                    smaaPostFrag = mScanoutPostSmaaNoAoFragment;
                    break;
                case Deko3d::FusedSmaaPostVariant::Full:
                default:
                    smaaPostFrag = mScanoutPostSmaaFragment;
                    break;
            }
            if (smaaPostFrag == nullptr) {
                smaaPostVariant = Deko3d::FusedSmaaPostVariant::Full;
                smaaPostFrag = mScanoutPostSmaaFragment;
            }
#if defined(SM3DL_HAS_FUSED_SMAA_POST_VIB_ONLY)
            if (smaaPostVariant == Deko3d::FusedSmaaPostVariant::FastGi1 &&
                post.Grade != 0.0F && post.Exposure == 1.0F &&
                post.Saturation == 0.0F && post.Lift == 1.0F) {
                if (const DkShader* vibFrag = mShaders.FindReadyKey(
                        Deko3d::ShaderStage::Fragment, kScanoutPostSmaaFastGi1VibFragmentKey);
                    vibFrag != nullptr) {
                    smaaPostFrag = vibFrag;
                }
            }
#endif
        }
        std::memcpy(params.Cpu, &post, sizeof(post));
    } else {
        std::memcpy(params.Cpu, &uvParams, sizeof(uvParams));
    }

    const bool bindDepthAndAo =
        !useFusedSmaaPost || Deko3d::FusedSmaaPostVariantUsesDepthOrAo(smaaPostVariant);
    const DkShader* postFragShader =
        usePostShader
            ? (useFusedSmaaPost ? smaaPostFrag : mScanoutPostFragment)
            : mScanoutFxaaFragment;
    UnbindPicaGeometryShaderIfActive(cmd);
    const DkShader* shaders[] = {mScanoutVertex, postFragShader};
    dkCmdBufBindShaders(cmd, DkStageFlag_Vertex | DkStageFlag_Fragment, shaders, 2);
    dkCmdBufBindUniformBuffer(cmd, DkStage_Fragment, 0, params.Gpu, postUboBytes);
    dkCmdBufBindTexture(cmd, DkStage_Fragment, 0, dkMakeTextureHandle(target.ColorSlot, mLinearClampSampler));
    if (usePostShader) {
        const uint32_t bloomSlot = bloomRendered ? mTargets.Bloom().ResultSlot() : target.ColorSlot;
        dkCmdBufBindTexture(cmd, DkStage_Fragment, 1, dkMakeTextureHandle(bloomSlot, mLinearClampSampler));
        if (bindDepthAndAo) {
            const uint32_t depthSlot =
                (aoRendered || wantDepthCas) && depthSampleSlot != PicaResources::kMaxImages ? depthSampleSlot
                                                                                             : target.ColorSlot;
            dkCmdBufBindTexture(cmd, DkStage_Fragment, 2, dkMakeTextureHandle(depthSlot, mNearestClampSampler));
            const uint32_t halfAoSlot = aoRendered ? mTargets.Ao().Slot : target.ColorSlot;
            dkCmdBufBindTexture(cmd, DkStage_Fragment, 3, dkMakeTextureHandle(halfAoSlot, mNearestClampSampler));
        }
        if (useFusedSmaaPost) {
            dkCmdBufBindTexture(cmd, DkStage_Fragment, 4,
                                dkMakeTextureHandle(mTargets.Smaa().WeightsSlot, mNearestClampSampler));
            dkCmdBufBindTexture(cmd, DkStage_Fragment, 5,
                                dkMakeTextureHandle(mTargets.Smaa().EdgesSlot, mLinearClampSampler));
        }
    }
    dkCmdBufDraw(cmd, DkPrimitive_Triangles, 3, 1, 0, 0);
    mDevice.NoteRenderTargetWrite();
    if (target.HwCompressed) {
        mDevice.NoteCompressedTargetWrite();
    }
    if (useFusedSmaaPost) {
        ++mCounters.PicaFusedSmaaPostPasses;
        const char* smaaTag = "smaa.fused.post";
        switch (smaaPostVariant) {
            case Deko3d::FusedSmaaPostVariant::FastGi1:
                ++mCounters.PicaFusedSmaaPostFastGi1Passes;
                gLeanSmaaPostPasses.fetch_add(1U, std::memory_order_relaxed);
                smaaTag = "smaa.fast_gi1.post";
                break;
            case Deko3d::FusedSmaaPostVariant::FastGi2:
                ++mCounters.PicaFusedSmaaPostFastGi2Passes;
                gLeanSmaaPostPasses.fetch_add(1U, std::memory_order_relaxed);
                smaaTag = "smaa.fast_gi2.post";
                break;
            case Deko3d::FusedSmaaPostVariant::FastNoGi:
                ++mCounters.PicaFusedSmaaPostFastNoGiPasses;
                gLeanSmaaPostPasses.fetch_add(1U, std::memory_order_relaxed);
                smaaTag = "smaa.fast_nogi.post";
                break;
            case Deko3d::FusedSmaaPostVariant::Lean:
                gLeanSmaaPostPasses.fetch_add(1U, std::memory_order_relaxed);
                smaaTag = "smaa.lean.post";
                break;
            case Deko3d::FusedSmaaPostVariant::NoAo:
                ++mCounters.PicaFusedSmaaPostNoAoPasses;
                smaaTag = "smaa.no_ao.post";
                break;
            case Deko3d::FusedSmaaPostVariant::Full:
            default:
                break;
        }
        mDevice.Checkpoint(smaaTag, contentW, contentH);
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

    UnbindPicaGeometryShaderIfActive(cmd);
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
    const auto scanoutRemaster = PicaAbCycle::CurrentRemasterSwitches(mGrade, mSharpen, mBloom, mAo);
    const int8_t displayBrightness = mFrameDisplayBrightnessPercent;
    const uint8_t displayColorProfile = mFrameDisplayColorProfile;
    const uint8_t displayScreenScale = mFrameDisplayScreenScalePercent;
    const bool scanoutTitleGrade = Deko3d::IsEffectivePicaTitleGradeActive(
        scanoutRemaster.Grade, mPostTuning, scanoutRemaster.Bloom, displayColorProfile);
    if (!overlay && !pip && !centeredOverlay && !roundMask && display.Saw3dDraws && !display.FxaaApplied &&
        !Deko3d::ShouldSkipBlackoutPostEffects(Deko3dOpaqueBlackoutActive()) &&
        mScanoutPostFragment != nullptr && scanoutRemaster.Bloom) {
        scanoutBloomMode = true;
        if (PicaPostNeedsBloomImage(mPostTuning)) {
            const PicaScanoutUvParams bloomUv = PlanPicaScanoutUv(
                plan.Flip, display.ContentWidth, display.ContentHeight, display.AllocWidth, display.AllocHeight,
                plan.OutputWidth, plan.OutputHeight, transfer.ScanoutCropX, transfer.ScanoutCropY,
                transfer.ScanoutCropWidth, transfer.ScanoutCropHeight, transfer.ScanoutSourceX,
                transfer.ScanoutSourceY, transfer.ScanoutSourceWidth, transfer.ScanoutSourceHeight);
            scanoutBloomRendered = RenderPicaBloom(display.ImageSlot, bloomUv, &scanoutBloomPlan,
                                                   display.HwCompressed, scanoutTitleGrade);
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
    const PicaRect safeArea = ComputePicaScreenSafeArea(windowWidth, windowHeight, displayScreenScale);
    PicaScanoutPlacement placement = PlanPicaScanoutInSafeArea(
        scanoutWidth, scanoutHeight, scanoutAllocHeight, allocScale, windowWidth, windowHeight, displayScreenScale);
    const bool hasPresentRect =
        std::isfinite(transfer.PresentRectX) &&
        std::isfinite(transfer.PresentRectY) &&
        std::isfinite(transfer.PresentRectWidth) &&
        std::isfinite(transfer.PresentRectHeight) &&
        transfer.PresentRectWidth > 0.0F &&
        transfer.PresentRectHeight > 0.0F;
    if (hasPresentRect) {
        const float rx = static_cast<float>(safeArea.X) + transfer.PresentRectX * static_cast<float>(safeArea.Width);
        const float ry = static_cast<float>(safeArea.Y) + transfer.PresentRectY * static_cast<float>(safeArea.Height);
        const float rw = transfer.PresentRectWidth * static_cast<float>(safeArea.Width);
        const float rh = transfer.PresentRectHeight * static_cast<float>(safeArea.Height);
        placement.Viewport = {static_cast<int32_t>(std::lround(rx)),
                              static_cast<int32_t>(std::lround(ry)),
                              std::max(1, static_cast<int32_t>(std::lround(rw))),
                              std::max(1, static_cast<int32_t>(std::lround(rh)))};
        placement.CoversWindow = false;
    } else if (pip || centeredOverlay) {
        const auto overlayRect = centeredOverlay
            ? ::Sm3dl::Renderer::PlaceUiCenteredOverlay(
                  static_cast<uint32_t>(std::max(1, safeArea.Width)),
                  static_cast<uint32_t>(std::max(1, safeArea.Height)),
                  static_cast<float>(scanoutHeight),
                  static_cast<float>(scanoutWidth))
            : ::Sm3dl::Renderer::PlaceUiPictureInPicture(
                  static_cast<uint32_t>(std::max(1, safeArea.Width)),
                  static_cast<uint32_t>(std::max(1, safeArea.Height)),
                  static_cast<float>(scanoutHeight),
                  static_cast<float>(scanoutWidth), pipTopRight,
                  transfer.PictureInPictureHeightFraction);
        if (overlayRect.Valid()) {
            placement.Viewport = {safeArea.X + static_cast<int32_t>(std::lround(overlayRect.X)),
                                  safeArea.Y + static_cast<int32_t>(std::lround(overlayRect.Y)),
                                  std::max(1, static_cast<int32_t>(std::lround(overlayRect.Width))),
                                  std::max(1, static_cast<int32_t>(std::lround(overlayRect.Height)))};
            placement.CoversWindow = false;
        }
    }
    const DkScissor whole = {0, 0, windowWidth, windowHeight};
    dkCmdBufSetScissors(cmd, 0, &whole, 1);
    if (!overlay && !pip && !centeredOverlay && !(mPicaLean && placement.CoversWindow)) {
        if (displayScreenScale < 100U) {
            dkCmdBufClearColorFloat(cmd, 0, DkColorMask_RGBA, 0.0F, 0.0F, 0.0F, 1.0F);
        } else {
            dkCmdBufClearColorFloat(cmd, 0, DkColorMask_RGBA, mClearColor[0], mClearColor[1], mClearColor[2],
                                    mClearColor[3]);
        }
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
    const bool fxaaOn = !display.MsaaResolved && !display.FxaaApplied && mFrameFxaaActive;
    const bool gradeEnabled = postEligible && !roundMask && mScanoutPostFragment != nullptr &&
                              Deko3d::IsEffectivePicaTitleGradeActive(
                                  scanoutRemaster.Grade, mPostTuning, scanoutBloomMode, displayColorProfile);
    const bool displayGradeOverride =
        !roundMask && !skipBlackoutPostFx && mScanoutPostFragment != nullptr &&
        Deko3d::HasPicaDisplayScanoutGradeOverride(displayBrightness, displayColorProfile);
    const bool sharpenEnabled = postEligible && !roundMask && mScanoutPostFragment != nullptr &&
                                scanoutRemaster.Sharpen && mPostTuning.SharpenStrength > 0.0F;
    const bool bloomEnabled = postEligible && !roundMask && mScanoutPostFragment != nullptr && scanoutBloomMode;
    const bool edgeAaEnabled =
        postEligible && !roundMask && display.MsaaResolved &&
        Deko3d::ShouldEnablePicaMsaaEdgeAa(std::max<uint8_t>(2U, display.MsaaSamples), mPostTuning) &&
        mScanoutPostFragment != nullptr;
    const bool postShaderEnabled =
        displayGradeOverride ||
        Deko3d::ShouldRunPicaPostShader(gradeEnabled, sharpenEnabled, bloomEnabled, mPostTuning, false, edgeAaEnabled);
    const bool fxaaEnabled = postEligible && mScanoutFxaaFragment != nullptr && fxaaOn;
    if (postShaderEnabled) {
        const bool scanoutBloomPost =
            bloomEnabled && (!PicaPostNeedsBloomImage(mPostTuning) || scanoutBloomRendered);
        const float currentScale =
            display.AllocWidth > 0U
                ? allocScale * static_cast<float>(display.ContentWidth) / static_cast<float>(display.AllocWidth)
                : allocScale;
        const bool scanoutFxaaActive = postEligible && PicaPostFxaaActiveAtScale(
            fxaaOn, gradeEnabled, sharpenEnabled ? mPostTuning.SharpenStrength : 0.0F, currentScale, allocScale);
        PicaScanoutPostParams post =
            BuildPicaScanoutPostParams(uvParams, scanoutFxaaActive, gradeEnabled, scanoutBloomPost,
                                       mPostTuning, sharpenEnabled);
        if (displayGradeOverride) {
            ApplyPicaDisplayGradeOverrides(post, displayBrightness, displayColorProfile);
        }
        if (sharpenEnabled) {
            ApplyPicaDrsCasAttenuation(post, currentScale);
        }
        if (edgeAaEnabled) {
            EnablePicaScanoutPostEdgeAa(post, mPostTuning,
                                        display.MsaaResolved ? std::max<uint8_t>(2U, display.MsaaSamples) : 1U);
        }
        if (bloomEnabled && scanoutBloomRendered) {
            SetPicaScanoutPostBloomSubrect(post, scanoutBloomPlan);
        }
        std::memcpy(params.Cpu, &post, sizeof(post));
    } else {
        std::memcpy(params.Cpu, &uvParams, sizeof(uvParams));
    }
    UnbindPicaGeometryShaderIfActive(cmd);
    const DkShader* shaders[] = {mScanoutVertex, roundMask           ? mScanoutRoundFragment
                                                 : postShaderEnabled ? mScanoutPostFragment
                                                 : fxaaEnabled       ? mScanoutFxaaFragment
                                                                     : mScanoutFragment};
    dkCmdBufBindShaders(cmd, DkStageFlag_Vertex | DkStageFlag_Fragment, shaders, 2);
    dkCmdBufBindUniformBuffer(cmd, DkStage_Fragment, 0, params.Gpu,
                              postShaderEnabled ? kScanoutPostUboBytes : DK_UNIFORM_BUF_ALIGNMENT);
    const bool useNearestScanout = Deko3d::CanUseNearestDirectPicaScanout(
        postShaderEnabled, fxaaEnabled, roundMask, hasCrop,
        transfer.ScanoutSourceWidth, transfer.ScanoutSourceHeight,
        placement.Viewport.Width, placement.Viewport.Height,
        display.ContentWidth, display.ContentHeight);
    dkCmdBufBindTexture(
        cmd, DkStage_Fragment, 0,
        dkMakeTextureHandle(display.ImageSlot, useNearestScanout ? mNearestClampSampler : mLinearClampSampler));
    if (postShaderEnabled) {
        const uint32_t bloomSlot =
            (bloomEnabled && scanoutBloomRendered) ? mTargets.Bloom().ResultSlot() : display.ImageSlot;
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
            mEarlySubmitAdaptive.NoteRenderScaleChanged();
            mBoundTarget = nullptr;
            mBoundDepth = nullptr;
            mBoundTargetIsMsaa = false;
            mBoundDepthIsMsaa = false;
            mDrawState.MultisampleValid = false;
            mDrawState.ScissorValid = false;
        }
        PicaDepthTarget* depth = target.LastDepthKey.has_value() ? mTargets.FindDepth(*target.LastDepthKey) : nullptr;
        const bool msaaCapable = target.MsaaSamples > 1U && target.MsaaMemory != nullptr;
        if (msaaCapable) {
            Deko3d::RearmPicaTargetPostPass(target);
            target.MsaaActive = false;
            target.MsaaPendingActivation = true;
            target.MsaaColorDirty = false;
            target.MsaaPendingColorClear = true;
            target.MsaaPendingColorClearRgba = {0.0F, 0.0F, 0.0F, 0.0F};
            target.Pending1xColorClear = true;
            target.Pending1xColorClearRgba = {0.0F, 0.0F, 0.0F, 0.0F};
            target.MsaaHas1xBackdrop = false;
            target.MsaaDrawnBoundsValid = false;
            if (depth != nullptr) {
                depth->ActiveWidth = target.Extent.Width;
                depth->ActiveHeight = target.Extent.Height;
                const bool depthUseMsaa = depth->MsaaSamples > 1U && depth->MsaaMemory != nullptr;
                const Deko3d::PicaRect depthClearRect = Deko3d::PlanPicaDepthClearRect(
                    depth->Alloc.Width, depth->Alloc.Height, depth->ActiveWidth, depth->ActiveHeight,
                    depthUseMsaa ? depth->MsaaHwCompressed : depth->HwCompressed, mDevice.ZcullEnabled());
                if (depthUseMsaa) {
                    depth->PendingMsaaClear = true;
                    depth->PendingMsaaClearDepth = 1.0F;
                    depth->PendingMsaaClearStencilMask = 0xFFU;
                    depth->PendingMsaaClearStencil = 0U;
                    depth->Pending1xClear = true;
                    depth->Pending1xClearDepth = 1.0F;
                    depth->Pending1xClearStencilMask = 0xFFU;
                    depth->Pending1xClearStencil = 0U;
                } else {
                    BindPicaDepthOnly(*depth, false);
                    DkCmdBuf dCmd = mDevice.Cmd();
                    const DkScissor dScissor = {static_cast<uint32_t>(depthClearRect.X),
                                                static_cast<uint32_t>(depthClearRect.Y),
                                                static_cast<uint32_t>(depthClearRect.Width),
                                                static_cast<uint32_t>(depthClearRect.Height)};
                    dkCmdBufSetScissors(dCmd, 0, &dScissor, 1);
                    mDrawState.ScissorValid = false;
                    dkCmdBufClearDepthStencil(dCmd, true, 1.0F, 0xFF, 0);
                    const bool depthFullAlloc =
                        depthClearRect.X == 0 && depthClearRect.Y == 0 &&
                        static_cast<uint32_t>(depthClearRect.Width) == depth->Alloc.Width &&
                        static_cast<uint32_t>(depthClearRect.Height) == depth->Alloc.Height;
                    if (mZcullTracker.OnDepthClear(mDevice.ZcullEnabled(), depth->ImageId, false, depthFullAlloc,
                                                   1.0F)) {
                        dkCmdBufBarrier(dCmd, DkBarrier_None, DkInvalidateFlags_Zcull);
                        mCounters.PicaZcull.NoteClearBarrier();
                    }
                    mDevice.NoteRenderTargetWrite();
                    if (depth->HwCompressed) {
                        mDevice.NoteCompressedTargetWrite();
                    }
                    depth->PendingMsaaClear = false;
                    depth->Pending1xClear = false;
                }
                depth->MsaaAuthoritative = false;
                depth->DepthClearValid = true;
                depth->DepthClearDepth = 1.0F;
                depth->DepthClearStencilMask = 0xFF;
                depth->DepthClearStencil = 0;
                depth->DepthClearWidth = static_cast<uint32_t>(depthClearRect.Width);
                depth->DepthClearHeight = static_cast<uint32_t>(depthClearRect.Height);
            }
            mTargets.BumpTargetWrite(target);
            target.ColorClearValid = false;
            ++mCounters.PicaClears;
            mDevice.Checkpoint("clear.defer", key.ColorAddress,
                               target.LastDepthKey ? target.LastDepthKey->DepthAddress : 0U);
            return;
        }
        BindPicaTarget(target, depth);
        DkCmdBuf cmd = mDevice.Cmd();
        const Deko3d::PicaRect clearRect = Deko3d::PlanPicaColorClearRect(
            target.HwCompressed, target.Extent.Width, target.Extent.Height, target.Alloc.Width,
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
        Deko3d::RearmPicaTargetPostPass(target);
        if (depth != nullptr) {
            depth->ActiveWidth = target.Extent.Width;
            depth->ActiveHeight = target.Extent.Height;
            const Deko3d::PicaRect depthClearRect = Deko3d::PlanPicaDepthClearRect(
                depth->Alloc.Width, depth->Alloc.Height, depth->ActiveWidth, depth->ActiveHeight,
                depth->HwCompressed, mDevice.ZcullEnabled());
            if (depthClearRect != clearRect) {
                const DkScissor dScissor = {static_cast<uint32_t>(depthClearRect.X),
                                            static_cast<uint32_t>(depthClearRect.Y),
                                            static_cast<uint32_t>(depthClearRect.Width),
                                            static_cast<uint32_t>(depthClearRect.Height)};
                dkCmdBufSetScissors(cmd, 0, &dScissor, 1);
            }
            dkCmdBufClearDepthStencil(cmd, true, 1.0F, 0xFF, 0);
            const bool depthFullAlloc =
                depthClearRect.X == 0 && depthClearRect.Y == 0 &&
                static_cast<uint32_t>(depthClearRect.Width) == depth->Alloc.Width &&
                static_cast<uint32_t>(depthClearRect.Height) == depth->Alloc.Height;
            if (mZcullTracker.OnDepthClear(mDevice.ZcullEnabled(), depth->ImageId, false, depthFullAlloc, 1.0F)) {
                dkCmdBufBarrier(cmd, DkBarrier_None, DkInvalidateFlags_Zcull);
                mCounters.PicaZcull.NoteClearBarrier();
            }
            if (depth->HwCompressed) {
                mDevice.NoteCompressedTargetWrite();
            }
            depth->Pending1xClear = false;
            depth->MsaaAuthoritative = false;
            if (depth->MsaaSamples > 1U && depth->MsaaMemory != nullptr) {
                depth->PendingMsaaClear = true;
                depth->PendingMsaaClearDepth = 1.0F;
                depth->PendingMsaaClearStencilMask = 0xFFU;
                depth->PendingMsaaClearStencil = 0U;
            } else {
                depth->PendingMsaaClear = false;
            }
            depth->DepthClearValid = true;
            depth->DepthClearDepth = 1.0F;
            depth->DepthClearStencilMask = 0xFF;
            depth->DepthClearStencil = 0;
            depth->DepthClearWidth = static_cast<uint32_t>(depthClearRect.Width);
            depth->DepthClearHeight = static_cast<uint32_t>(depthClearRect.Height);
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
            ShouldDiscardPicaDirectSnapshotTarget(
                target.PendingDirectSnapshot->AfterPrimaryPresent,
                target.SecondaryLowerScreen,
                target.HasPrimaryTopTransfer,
                mTargets.ColorAddressShared(key.Namespace, key.ColorAddress))) {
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
    mLastDisplayReadback = {};
    mResources.ClearExternalUniformPointers();
    mResources.ClearGeometryCache();
    mPendingFills.clear();
    mNextFillSerial = 0U;
    mBoundTarget = nullptr;
    mBoundDepth = nullptr;
    mBoundTargetIsMsaa = false;
    mBoundDepthIsMsaa = false;
    mDrawState.Reset();
    mZcullTracker.ResetFrame();
    mDepthProbeRing.Reset();
    mDepthProbesRecordedFrame = ~uint64_t{0};
    {
        const std::lock_guard<std::mutex> lock(mDepthProbeMutex);
        mReadyDepthProbeCount = 0U;
        mHasReadyDepthProbesAtomic.store(false, std::memory_order_release);
    }
    return true;
}

void GfxRenderingAPIDeko3d::SetPendingPicaDepthProbes(std::span<const PicaDepthProbeRequest> probes) {
    const uint32_t count = static_cast<uint32_t>(std::min<size_t>(probes.size(), kMaxPicaDepthProbes));
    const std::lock_guard<std::mutex> lock(mDepthProbeMutex);
    for (uint32_t i = 0U; i < count; ++i) {
        mPendingDepthProbes[i] = probes[i];
    }
    mPendingDepthProbeCount = count;
    mPendingDepthProbeCountAtomic.store(count, std::memory_order_release);
}

size_t GfxRenderingAPIDeko3d::TakeReadyPicaDepthProbes(PicaDepthProbeResult* outResults, size_t capacity) {
    if (outResults == nullptr || capacity == 0U ||
        !mHasReadyDepthProbesAtomic.load(std::memory_order_acquire)) {
        return 0U;
    }
    const std::lock_guard<std::mutex> lock(mDepthProbeMutex);
    const size_t count = std::min<size_t>(mReadyDepthProbeCount, capacity);
    for (size_t i = 0U; i < count; ++i) {
        outResults[i] = mReadyDepthProbes[i];
    }
    mReadyDepthProbeCount = 0U;
    mHasReadyDepthProbesAtomic.store(false, std::memory_order_release);
    return count;
}

void GfxRenderingAPIDeko3d::DestroyPicaDepthProbes() noexcept {
    mDepthProbeRing.Reset();
    mDepthProbesRecordedFrame = ~uint64_t{0};
    if (mDepthProbeMem != nullptr) {
        Deko3d::Device::DestroyBlock(mDepthProbeMem);
        mDepthProbeMem = nullptr;
    }
    mDepthProbeCpu = nullptr;
    mDepthProbeGpu = DK_GPU_ADDR_INVALID;
    const std::lock_guard<std::mutex> lock(mDepthProbeMutex);
    mReadyDepthProbeCount = 0U;
    mHasReadyDepthProbesAtomic.store(false, std::memory_order_release);
}

void GfxRenderingAPIDeko3d::PollCompletedPicaDepthProbes() {
    if (!mDeviceReady || mDepthProbeCpu == nullptr || !mDepthProbeRing.HasInFlight()) {
        return;
    }
    const size_t newestSlot = mDepthProbeRing.PollCompleted(
        mDevice.Frame(), mDevice.Stats().Submits,
        [this](size_t idx) noexcept -> bool {
            return dkFenceWait(&mDepthProbeSlots[idx].Fence, 0) == DkResult_Success;
        });
    if (newestSlot >= kPicaDepthProbeRingSlots) {
        return;
    }
    const DepthProbeSlotState& slot = mDepthProbeSlots[newestSlot];
    const uint8_t* const slotCpu = mDepthProbeCpu + newestSlot * kDepthProbeSlotBytes;
    const auto readReport = [slotCpu](size_t reportIdx) noexcept -> uint64_t {
        uint64_t value = 0U;
        std::memcpy(&value, slotCpu + reportIdx * kDepthProbeReportStride, sizeof(value));
        return value;
    };
    const uint64_t calibSamples = readReport(kMaxPicaDepthProbes);
    const uint32_t samplesPerPixel = InferPicaDepthProbeSamplesPerPixel(
        calibSamples, slot.CalibPixelCount, slot.TargetMsaaSamples);
    if (samplesPerPixel == 0U) {
        ++mCounters.PicaDepthProbeCalibZero;
    }
    std::array<PicaDepthProbeResult, kMaxPicaDepthProbes> resolved{};
    const uint32_t count = std::min<uint32_t>(slot.ProbeCount, static_cast<uint32_t>(kMaxPicaDepthProbes));
    for (uint32_t i = 0U; i < count; ++i) {
        const uint64_t passed = slot.Plans[i].InBounds ? readReport(i) : 0ULL;
        resolved[i] = ResolvePicaDepthProbeResult(
            slot.Requests[i], slot.Plans[i], passed, samplesPerPixel, slot.DeviceFrame);
        if (resolved[i].Valid) {
            if (resolved[i].Visible) {
                ++mCounters.PicaDepthProbeVisible;
            } else {
                ++mCounters.PicaDepthProbeOccluded;
            }
        }
    }
    const std::lock_guard<std::mutex> lock(mDepthProbeMutex);
    for (uint32_t i = 0U; i < count; ++i) {
        mReadyDepthProbes[i] = resolved[i];
    }
    mReadyDepthProbeCount = count;
    mHasReadyDepthProbesAtomic.store(count > 0U, std::memory_order_release);
}

void GfxRenderingAPIDeko3d::RecordPicaDepthProbes(const PicaTarget& target, PicaDepthTarget* sceneDepth) {
    if (!mDeviceReady || mPendingDepthProbeCountAtomic.load(std::memory_order_acquire) == 0U) {
        return;
    }
    if (sceneDepth == nullptr || target.SecondaryLowerScreen || target.PostArmedByComposite ||
        mDepthProbesRecordedFrame == mDevice.Frame() ||
        mScanoutVertex == nullptr || mDepthOnlyFragment == nullptr) {
        return;
    }
    const uint32_t contentW = PicaPostPassContentWidth(target.Extent);
    const uint32_t contentH = target.Extent.Height;
    if (contentW == 0U || contentH == 0U || sceneDepth->Alloc.Width == 0U || sceneDepth->Alloc.Height == 0U ||
        (!target.Extent.Wide && contentH <= contentW)) {
        return;
    }
    PollCompletedPicaDepthProbes();

    std::array<PicaDepthProbeRequest, kMaxPicaDepthProbes> requests{};
    uint32_t count = 0U;
    {
        const std::lock_guard<std::mutex> lock(mDepthProbeMutex);
        count = std::min<uint32_t>(mPendingDepthProbeCount, static_cast<uint32_t>(kMaxPicaDepthProbes));
        for (uint32_t i = 0U; i < count; ++i) {
            requests[i] = mPendingDepthProbes[i];
        }
    }
    if (count == 0U) {
        return;
    }

    const bool useMsaa =
        sceneDepth->MsaaSamples > 1U && sceneDepth->MsaaMemory != nullptr &&
        (sceneDepth->MsaaAuthoritative || (target.MsaaActive && target.MsaaSamples > 1U));
    const bool pendingClear = useMsaa ? sceneDepth->PendingMsaaClear : sceneDepth->Pending1xClear;
    const float pendingClearDepth = useMsaa ? sceneDepth->PendingMsaaClearDepth : sceneDepth->Pending1xClearDepth;

    const Deko3d::PicaRect activeRect = Deko3d::PlanPicaPostPassScissor(
        contentW, contentH, target.PrimaryTransferRectValid, target.PrimaryTransferRect);
    PicaDepthProbeTargetDesc desc{};
    desc.AllocWidth = sceneDepth->Alloc.Width;
    desc.AllocHeight = sceneDepth->Alloc.Height;
    desc.ActiveX = static_cast<uint32_t>(std::max<int32_t>(0, activeRect.X));
    desc.ActiveY = static_cast<uint32_t>(std::max<int32_t>(0, activeRect.Y));
    desc.ActiveWidth = static_cast<uint32_t>(std::max<int32_t>(0, activeRect.Width));
    desc.ActiveHeight = static_cast<uint32_t>(std::max<int32_t>(0, activeRect.Height));
    desc.WideFactor = target.Extent.WideFactor;
    desc.FlipU = mLastPrimaryTopFlip;
    desc.MsaaSamples = useMsaa ? sceneDepth->MsaaSamples : uint8_t{1U};

    std::array<PicaDepthProbeScissorPlan, kMaxPicaDepthProbes> plans{};
    uint32_t firstInBounds = count;
    for (uint32_t i = 0U; i < count; ++i) {
        plans[i] = PlanPicaDepthProbeScissor(requests[i], desc);
        if (plans[i].InBounds && firstInBounds == count) {
            firstInBounds = i;
        }
    }

    if (firstInBounds == count || pendingClear) {
        std::array<PicaDepthProbeResult, kMaxPicaDepthProbes> resolved{};
        for (uint32_t i = 0U; i < count; ++i) {
            resolved[i] = ResolvePicaDepthProbeFromClearDepth(
                requests[i], plans[i], pendingClearDepth, mDevice.Frame());
        }
        {
            const std::lock_guard<std::mutex> lock(mDepthProbeMutex);
            for (uint32_t i = 0U; i < count; ++i) {
                mReadyDepthProbes[i] = resolved[i];
            }
            mReadyDepthProbeCount = count;
            mHasReadyDepthProbesAtomic.store(true, std::memory_order_release);
        }
        mDepthProbesRecordedFrame = mDevice.Frame();
        ++mCounters.PicaDepthProbeFrames;
        return;
    }

    if (mDevice.CheckQueueError("depth_probes")) {
        return;
    }
    if (mDepthProbeMem == nullptr) {
        mDepthProbeMem = mDevice.MakeBlock(
            DK_MEMBLOCK_ALIGNMENT, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached,
            "pica depth probes");
        if (mDepthProbeMem == nullptr) {
            return;
        }
        mDepthProbeCpu = static_cast<uint8_t*>(dkMemBlockGetCpuAddr(mDepthProbeMem));
        mDepthProbeGpu = dkMemBlockGetGpuAddr(mDepthProbeMem);
        if (mDepthProbeCpu == nullptr || mDepthProbeGpu == DK_GPU_ADDR_INVALID) {
            DestroyPicaDepthProbes();
            return;
        }
        std::memset(mDepthProbeCpu, 0, DK_MEMBLOCK_ALIGNMENT);
    }

    const size_t slotIdx = mDepthProbeRing.AcquireWriteSlot(mDevice.Frame(), mDevice.Stats().Submits);
    if (slotIdx >= kPicaDepthProbeRingSlots) {
        return;
    }
    DepthProbeSlotState& slot = mDepthProbeSlots[slotIdx];
    slot.DeviceFrame = mDevice.Frame();
    slot.ProbeCount = static_cast<uint8_t>(count);
    slot.TargetMsaaSamples = desc.MsaaSamples;
    slot.CalibPixelCount = plans[firstInBounds].PixelCount;
    for (uint32_t i = 0U; i < count; ++i) {
        slot.Requests[i] = requests[i];
        slot.Plans[i] = plans[i];
    }

    BindPicaDepthOnly(*sceneDepth, useMsaa);
    DkCmdBuf cmd = mDevice.Cmd();
    Deko3d::PicaZcullDrawInfo zcullInfo{};
    zcullInfo.ZcullEnabled = mDevice.ZcullEnabled();
    zcullInfo.HasBoundDepth = true;
    zcullInfo.DepthImageId = sceneDepth->ImageId;
    zcullInfo.DepthIsMsaa = useMsaa;
    zcullInfo.DepthTestEnabled = true;
    zcullInfo.DepthWriteEnabled = false;
    zcullInfo.DkDepthCompareOp = static_cast<uint8_t>(DkCompareOp_Lequal);
    zcullInfo.AllowReadOnlyFlipSkip = mZcullFlipRoSkip;
    const Deko3d::PicaZcullDrawActions zcullActions = mZcullTracker.PrepareDraw(zcullInfo);
    mCounters.PicaZcull.NoteDraw(zcullActions);
    // Drain prior 3D scene fragments so no earlier scene pixels leak into the
    // first hardware SamplesPassed counter reset (folding ZCULL invalidation
    // when the bound depth target or hazard state requires it).
    dkCmdBufBarrier(cmd, DkBarrier_Fragments,
                    zcullActions.InvalidateBefore ? DkInvalidateFlags_Zcull : 0U);

    DkRasterizerState rasterizer;
    dkRasterizerStateDefaults(&rasterizer);
    rasterizer.cullMode = DkFace_None;
    rasterizer.depthClampEnable = 0;
    rasterizer.depthBiasEnableMask = 0U;
    dkCmdBufBindRasterizerState(cmd, &rasterizer);
    DkColorState colorState;
    dkColorStateDefaults(&colorState);
    dkCmdBufBindColorState(cmd, &colorState);
    DkColorWriteState writeState;
    dkColorWriteStateDefaults(&writeState);
    dkColorWriteStateSetMask(&writeState, 0U, 0U);
    dkCmdBufBindColorWriteState(cmd, &writeState);
    dkCmdBufBindVtxAttribState(cmd, nullptr, 0U);
    dkCmdBufBindVtxBufferState(cmd, nullptr, 0U);
    UnbindPicaGeometryShaderIfActive(cmd);
    const DkShader* shaders[2] = {mScanoutVertex, mDepthOnlyFragment};
    dkCmdBufBindShaders(cmd, DkStageFlag_Vertex | DkStageFlag_Fragment, shaders, 2U);

    DkDepthStencilState probeDs;
    dkDepthStencilStateDefaults(&probeDs);
    probeDs.depthTestEnable = true;
    probeDs.depthWriteEnable = false;
    probeDs.depthCompareOp = DkCompareOp_Lequal;
    probeDs.stencilTestEnable = false;
    dkCmdBufBindDepthStencilState(cmd, &probeDs);

    const float depthW = static_cast<float>(sceneDepth->Alloc.Width);
    const float depthH = static_cast<float>(sceneDepth->Alloc.Height);
    const DkGpuAddr slotGpu = mDepthProbeGpu + static_cast<DkGpuAddr>(slotIdx) * kDepthProbeSlotBytes;

    for (uint32_t i = 0U; i < count; ++i) {
        if (!plans[i].InBounds) {
            continue;
        }
        const DkScissor sc = {plans[i].ScissorX, plans[i].ScissorY, plans[i].ScissorWidth, plans[i].ScissorHeight};
        dkCmdBufResetCounter(cmd, DkCounter_SamplesPassed);
        dkCmdBufSetScissors(cmd, 0U, &sc, 1U);
        ApplyDkViewport(cmd, 0.0F, 0.0F, depthW, depthH, plans[i].ProbeZ, plans[i].ProbeZ);
        dkCmdBufDraw(cmd, DkPrimitive_Triangles, 3U, 1U, 0U, 0U);
        dkCmdBufBarrier(cmd, DkBarrier_Fragments, 0U);
        dkCmdBufReportCounter(cmd, DkCounter_SamplesPassed,
                              slotGpu + static_cast<DkGpuAddr>(i) * kDepthProbeReportStride);
        ++mCounters.PicaDepthProbeDraws;
    }

    // Per-frame calibration draw (DkCompareOp_Always on the first in-bounds
    // scissor rect) measures exact hardware samples-per-pixel on both Tegra X1
    // (1x/2x/4x/8x MSAA) and desktop Vulkan emulators without hardcoding.
    DkDepthStencilState calibDs = probeDs;
    calibDs.depthCompareOp = DkCompareOp_Always;
    dkCmdBufBindDepthStencilState(cmd, &calibDs);
    const auto& calibPlan = plans[firstInBounds];
    const DkScissor calibSc = {calibPlan.ScissorX, calibPlan.ScissorY, calibPlan.ScissorWidth, calibPlan.ScissorHeight};
    dkCmdBufResetCounter(cmd, DkCounter_SamplesPassed);
    dkCmdBufSetScissors(cmd, 0U, &calibSc, 1U);
    ApplyDkViewport(cmd, 0.0F, 0.0F, depthW, depthH, 0.5F, 0.5F);
    dkCmdBufDraw(cmd, DkPrimitive_Triangles, 3U, 1U, 0U, 0U);
    dkCmdBufBarrier(cmd, DkBarrier_Fragments, 0U);
    dkCmdBufReportCounter(cmd, DkCounter_SamplesPassed,
                          slotGpu + static_cast<DkGpuAddr>(kMaxPicaDepthProbes) * kDepthProbeReportStride);

    slot.Fence = {};
    dkCmdBufSignalFence(cmd, &slot.Fence, true);
    mDepthProbesRecordedFrame = mDevice.Frame();
    ++mCounters.PicaDepthProbeFrames;

    const bool swizzleSet = mDrawState.ViewportSwizzleSet;
    mBoundTarget = nullptr;
    mBoundDepth = nullptr;
    mBoundTargetIsMsaa = false;
    mBoundDepthIsMsaa = false;
    mDrawState.Reset();
    mDrawState.ViewportSwizzleSet = swizzleSet;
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
    mZcullTracker.ResetFrame();
    return mTargets.SetNamespaceScale(targetNamespace, scale);
}

void GfxRenderingAPIDeko3d::RunDepthBiasCalibrationProbe() {
    if (mDevice.Handle() == nullptr || mDevice.Queue() == nullptr ||
        mScanoutVertex == nullptr || mDepthOnlyFragment == nullptr) {
        Deko3d::Log("depth_bias_calib: skipped (device or embedded shaders not ready)");
        return;
    }
    constexpr uint32_t kDim = 64U;
    constexpr uint32_t kReportStride = 16U;
    constexpr uint32_t kCmdBytes = 64U << 10;

    DkImageLayoutMaker colorMaker;
    dkImageLayoutMakerDefaults(&colorMaker, mDevice.Handle());
    colorMaker.flags = DkImageFlags_UsageRender;
    colorMaker.format = DkImageFormat_RGBA8_Unorm;
    colorMaker.dimensions[0] = kDim;
    colorMaker.dimensions[1] = kDim;
    DkImageLayout colorLayout;
    dkImageLayoutInitialize(&colorLayout, &colorMaker);

    DkImageLayoutMaker depthMaker;
    dkImageLayoutMakerDefaults(&depthMaker, mDevice.Handle());
    depthMaker.flags = DkImageFlags_UsageRender;
    depthMaker.format = DkImageFormat_Z24S8;
    depthMaker.dimensions[0] = kDim;
    depthMaker.dimensions[1] = kDim;
    DkImageLayout depthLayout;
    dkImageLayoutInitialize(&depthLayout, &depthMaker);

    const uint32_t colorBytes = AlignUp(static_cast<uint32_t>(dkImageLayoutGetSize(&colorLayout)),
                                        DK_MEMBLOCK_ALIGNMENT);
    const uint32_t depthBytes = AlignUp(static_cast<uint32_t>(dkImageLayoutGetSize(&depthLayout)),
                                        DK_MEMBLOCK_ALIGNMENT);
    DkMemBlock colorMem = mDevice.MakeBlock(colorBytes, DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image,
                                            "depth_bias_calib color");
    DkMemBlock depthMem = mDevice.MakeBlock(depthBytes, DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image,
                                            "depth_bias_calib depth");
    DkMemBlock reportMem = mDevice.MakeBlock(DK_MEMBLOCK_ALIGNMENT,
                                             DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached,
                                             "depth_bias_calib reports");
    DkMemBlock cmdMem = mDevice.MakeBlock(kCmdBytes, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached,
                                          "depth_bias_calib cmd");
    DkCmdBufMaker cmdMaker;
    dkCmdBufMakerDefaults(&cmdMaker, mDevice.Handle());
    DkCmdBuf cmd = dkCmdBufCreate(&cmdMaker);
    if (colorMem == nullptr || depthMem == nullptr || reportMem == nullptr ||
        cmdMem == nullptr || cmd == nullptr) {
        Deko3d::Log("depth_bias_calib: allocation failed");
        if (cmd != nullptr) dkCmdBufDestroy(cmd);
        Deko3d::Device::DestroyBlock(cmdMem);
        Deko3d::Device::DestroyBlock(reportMem);
        Deko3d::Device::DestroyBlock(depthMem);
        Deko3d::Device::DestroyBlock(colorMem);
        return;
    }

    DkImage colorImg{};
    dkImageInitialize(&colorImg, &colorLayout, colorMem, 0U);
    DkImageView colorView{};
    dkImageViewDefaults(&colorView, &colorImg);

    DkImage depthImg{};
    dkImageInitialize(&depthImg, &depthLayout, depthMem, 0U);
    DkImageView depthView{};
    dkImageViewDefaults(&depthView, &depthImg);

    auto* reportCpu = static_cast<uint8_t*>(dkMemBlockGetCpuAddr(reportMem));
    std::memset(reportCpu, 0, DK_MEMBLOCK_ALIGNMENT);
    const DkGpuAddr reportGpu = dkMemBlockGetGpuAddr(reportMem);

    dkCmdBufAddMemory(cmd, cmdMem, 0U, kCmdBytes);
    const DkImageView* colorTargets[1] = {&colorView};
    dkCmdBufBindRenderTargets(cmd, colorTargets, 1U, &depthView);
    const DkScissor scissor = {0U, 0U, kDim, kDim};
    dkCmdBufSetScissors(cmd, 0U, &scissor, 1U);
    const DkViewportSwizzle swizzle = {DkSwizzle_PositiveX, DkSwizzle_PositiveY,
                                       DkSwizzle_PositiveZ, DkSwizzle_PositiveW};
    dkCmdBufSetViewportSwizzles(cmd, 0U, &swizzle, 1U);
    DkMultisampleState ms{};
    dkMultisampleStateDefaults(&ms);
    dkCmdBufBindMultisampleState(cmd, &ms);
    DkColorState cs{};
    dkColorStateDefaults(&cs);
    dkCmdBufBindColorState(cmd, &cs);
    DkColorWriteState cws{};
    dkColorWriteStateDefaults(&cws);
    dkColorWriteStateSetMask(&cws, 0U, 0U);
    dkCmdBufBindColorWriteState(cmd, &cws);
    const DkShader* shaders[2] = {mScanoutVertex, mDepthOnlyFragment};
    dkCmdBufBindShaders(cmd, DkStageFlag_Vertex | DkStageFlag_Fragment, shaders, 2U);
    dkCmdBufBindVtxAttribState(cmd, nullptr, 0U);
    dkCmdBufBindVtxBufferState(cmd, nullptr, 0U);

    const auto recordProbe = [&](float refZ, float probeZ, float biasUnits, DkCompareOp cmpOp,
                                 uint32_t reportIdx) {
        dkCmdBufClearDepthStencil(cmd, true, 1.0F, 0xFFU, 0U);
        const DkViewport refVp = {0.0F, 0.0F, static_cast<float>(kDim), static_cast<float>(kDim), refZ, refZ};
        dkCmdBufSetViewports(cmd, 0U, &refVp, 1U);
        DkRasterizerState refRast{};
        dkRasterizerStateDefaults(&refRast);
        refRast.depthClampEnable = 0;
        refRast.cullMode = DkFace_None;
        refRast.frontFace = DkFrontFace_CCW;
        refRast.depthBiasEnableMask = 0U;
        dkCmdBufBindRasterizerState(cmd, &refRast);
        DkDepthStencilState refDs{};
        dkDepthStencilStateDefaults(&refDs);
        refDs.depthTestEnable = true;
        refDs.depthWriteEnable = true;
        refDs.depthCompareOp = DkCompareOp_Always;
        dkCmdBufBindDepthStencilState(cmd, &refDs);
        dkCmdBufDraw(cmd, DkPrimitive_Triangles, 3U, 1U, 0U, 0U);
        dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_Zcull | DkInvalidateFlags_Image);

        dkCmdBufResetCounter(cmd, DkCounter_SamplesPassed);
        const DkViewport probeVp = {0.0F, 0.0F, static_cast<float>(kDim), static_cast<float>(kDim), probeZ, probeZ};
        dkCmdBufSetViewports(cmd, 0U, &probeVp, 1U);
        DkRasterizerState probeRast = refRast;
        probeRast.depthBiasEnableMask = biasUnits != 0.0F ? DkPolygonFlag_All : 0U;
        dkCmdBufBindRasterizerState(cmd, &probeRast);
        if (biasUnits != 0.0F) {
            dkCmdBufSetDepthBias(cmd, biasUnits, 0.0F, 0.0F);
        }
        DkDepthStencilState probeDs{};
        dkDepthStencilStateDefaults(&probeDs);
        probeDs.depthTestEnable = true;
        probeDs.depthWriteEnable = false;
        probeDs.depthCompareOp = cmpOp;
        dkCmdBufBindDepthStencilState(cmd, &probeDs);
        dkCmdBufDraw(cmd, DkPrimitive_Triangles, 3U, 1U, 0U, 0U);
        dkCmdBufBarrier(cmd, DkBarrier_Fragments, 0U);
        dkCmdBufReportCounter(cmd, DkCounter_SamplesPassed, reportGpu + reportIdx * kReportStride);
    };

    constexpr std::array<int32_t, 6> kBases = {-2048, -1024, -512, 512, 1024, 2048};
    uint32_t slot = 0U;
    recordProbe(0.3F, 0.3F, 0.0F, DkCompareOp_Equal, slot++);
    for (int32_t base : kBases) {
        for (int32_t d = -1; d <= 1; ++d) {
            const int32_t n = base + d;
            const float refZ = 0.3F + static_cast<float>(n) / Renderer3ds::kPicaZ24DepthBiasUnitsPerUnit;
            recordProbe(refZ, 0.3F, 1024.0F, DkCompareOp_Equal, slot++);
        }
    }
    const uint32_t clampSlot = slot;
    recordProbe(0.0F, 0.0F, -1024.0F, DkCompareOp_Equal, slot++);
    recordProbe(0.0F, 0.0F, -1024.0F, DkCompareOp_Always, slot++);
    recordProbe(1.0F, 1.0F, +1024.0F, DkCompareOp_Equal, slot++);
    recordProbe(1.0F, 1.0F, +1024.0F, DkCompareOp_Always, slot++);

    const DkCmdList list = dkCmdBufFinishList(cmd);
    dkQueueSubmitCommands(mDevice.Queue(), list);
    dkQueueFlush(mDevice.Queue());
    dkQueueWaitIdle(mDevice.Queue());

    const auto readSamples = [&](uint32_t idx) noexcept -> uint64_t {
        uint64_t v = 0U;
        std::memcpy(&v, reportCpu + idx * kReportStride, sizeof(v));
        return v;
    };
    Deko3d::Log("depth_bias_calib: baseline_eq=%llu (expect 4096) qerr=%d",
                static_cast<unsigned long long>(readSamples(0U)),
                dkQueueIsInErrorState(mDevice.Queue()) ? 1 : 0);
    uint32_t idx = 1U;
    for (int32_t base : kBases) {
        const uint64_t sMinus = readSamples(idx++);
        const uint64_t sExact = readSamples(idx++);
        const uint64_t sPlus = readSamples(idx++);
        Deko3d::Log("depth_bias_calib: U=+1024 base=%+d samples[n-1=%llu n=%llu n+1=%llu]",
                    base,
                    static_cast<unsigned long long>(sMinus),
                    static_cast<unsigned long long>(sExact),
                    static_cast<unsigned long long>(sPlus));
    }
    Deko3d::Log("depth_bias_calib: clamp z0(U=-1024 eq=%llu always=%llu) z1(U=+1024 eq=%llu always=%llu)",
                static_cast<unsigned long long>(readSamples(clampSlot + 0U)),
                static_cast<unsigned long long>(readSamples(clampSlot + 1U)),
                static_cast<unsigned long long>(readSamples(clampSlot + 2U)),
                static_cast<unsigned long long>(readSamples(clampSlot + 3U)));

    dkCmdBufDestroy(cmd);
    Deko3d::Device::DestroyBlock(cmdMem);
    Deko3d::Device::DestroyBlock(reportMem);
    Deko3d::Device::DestroyBlock(depthMem);
    Deko3d::Device::DestroyBlock(colorMem);
    mDrawState.Reset();
    mBoundTarget = nullptr;
    mBoundDepth = nullptr;
    mZcullTracker.ResetFrame();
}

void GfxRenderingAPIDeko3d::RunZcullFlipCalibrationProbe() {
    if (mDevice.Handle() == nullptr || mDevice.Queue() == nullptr ||
        mScanoutVertex == nullptr || mDepthOnlyFragment == nullptr) {
        Deko3d::Log("zcull_flip_calib: INCONCLUSIVE (device or embedded shaders not ready)");
        return;
    }
    if (!mDevice.ZcullEnabled()) {
        Deko3d::Log("zcull_flip_calib: INCONCLUSIVE (deko3d_zcull is disabled on queue)");
        return;
    }
    constexpr uint32_t kDim = 256U;
    constexpr uint32_t kTotalPixels = kDim * kDim;
    constexpr uint32_t kStrips = 64U;
    constexpr uint32_t kStripW = kDim / kStrips;
    constexpr uint32_t kReportStride = 16U;
    constexpr uint32_t kCmdBytes = 512U << 10;

    DkImageLayoutMaker colorMaker;
    dkImageLayoutMakerDefaults(&colorMaker, mDevice.Handle());
    colorMaker.flags = DkImageFlags_UsageRender;
    colorMaker.format = DkImageFormat_RGBA8_Unorm;
    colorMaker.dimensions[0] = kDim;
    colorMaker.dimensions[1] = kDim;
    DkImageLayout colorLayout;
    dkImageLayoutInitialize(&colorLayout, &colorMaker);

    DkImageLayoutMaker depthMaker;
    dkImageLayoutMakerDefaults(&depthMaker, mDevice.Handle());
    depthMaker.flags = DkImageFlags_UsageRender;
    depthMaker.format = DkImageFormat_Z24S8;
    depthMaker.dimensions[0] = kDim;
    depthMaker.dimensions[1] = kDim;
    DkImageLayout depthLayout;
    dkImageLayoutInitialize(&depthLayout, &depthMaker);

    const uint32_t colorBytes = AlignUp(static_cast<uint32_t>(dkImageLayoutGetSize(&colorLayout)),
                                        DK_MEMBLOCK_ALIGNMENT);
    const uint32_t depthBytes = AlignUp(static_cast<uint32_t>(dkImageLayoutGetSize(&depthLayout)),
                                        DK_MEMBLOCK_ALIGNMENT);
    DkMemBlock colorMem = mDevice.MakeBlock(colorBytes, DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image,
                                            "zcull_flip_calib color");
    DkMemBlock depthMem = mDevice.MakeBlock(depthBytes, DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image,
                                            "zcull_flip_calib depth");
    DkMemBlock reportMem = mDevice.MakeBlock(DK_MEMBLOCK_ALIGNMENT,
                                             DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached,
                                             "zcull_flip_calib reports");
    DkMemBlock cmdMem = mDevice.MakeBlock(kCmdBytes, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached,
                                          "zcull_flip_calib cmd");
    DkCmdBufMaker cmdMaker;
    dkCmdBufMakerDefaults(&cmdMaker, mDevice.Handle());
    DkCmdBuf cmd = dkCmdBufCreate(&cmdMaker);
    if (colorMem == nullptr || depthMem == nullptr || reportMem == nullptr ||
        cmdMem == nullptr || cmd == nullptr) {
        Deko3d::Log("zcull_flip_calib: INCONCLUSIVE (allocation failed)");
        if (cmd != nullptr) dkCmdBufDestroy(cmd);
        Deko3d::Device::DestroyBlock(cmdMem);
        Deko3d::Device::DestroyBlock(reportMem);
        Deko3d::Device::DestroyBlock(depthMem);
        Deko3d::Device::DestroyBlock(colorMem);
        return;
    }

    DkImage colorImg{};
    dkImageInitialize(&colorImg, &colorLayout, colorMem, 0U);
    DkImageView colorView{};
    dkImageViewDefaults(&colorView, &colorImg);

    DkImage depthImg{};
    dkImageInitialize(&depthImg, &depthLayout, depthMem, 0U);
    DkImageView depthView{};
    dkImageViewDefaults(&depthView, &depthImg);

    auto* reportCpu = static_cast<uint8_t*>(dkMemBlockGetCpuAddr(reportMem));
    std::memset(reportCpu, 0, DK_MEMBLOCK_ALIGNMENT);
    const DkGpuAddr reportGpu = dkMemBlockGetGpuAddr(reportMem);

    dkCmdBufAddMemory(cmd, cmdMem, 0U, kCmdBytes);
    const DkImageView* colorTargets[1] = {&colorView};
    dkCmdBufBindRenderTargets(cmd, colorTargets, 1U, &depthView);
    const DkScissor fullScissor = {0U, 0U, kDim, kDim};
    dkCmdBufSetScissors(cmd, 0U, &fullScissor, 1U);
    const DkViewportSwizzle swizzle = {DkSwizzle_PositiveX, DkSwizzle_PositiveY,
                                       DkSwizzle_PositiveZ, DkSwizzle_PositiveW};
    dkCmdBufSetViewportSwizzles(cmd, 0U, &swizzle, 1U);
    DkMultisampleState ms{};
    dkMultisampleStateDefaults(&ms);
    dkCmdBufBindMultisampleState(cmd, &ms);
    DkColorState cs{};
    dkColorStateDefaults(&cs);
    dkCmdBufBindColorState(cmd, &cs);
    DkColorWriteState cws{};
    dkColorWriteStateDefaults(&cws);
    dkColorWriteStateSetMask(&cws, 0U, 0U);
    dkCmdBufBindColorWriteState(cmd, &cws);
    DkRasterizerState rast{};
    dkRasterizerStateDefaults(&rast);
    rast.depthClampEnable = 0;
    rast.cullMode = DkFace_None;
    rast.frontFace = DkFrontFace_CCW;
    rast.depthBiasEnableMask = 0U;
    dkCmdBufBindRasterizerState(cmd, &rast);
    const DkShader* shaders[2] = {mScanoutVertex, mDepthOnlyFragment};
    dkCmdBufBindShaders(cmd, DkStageFlag_Vertex | DkStageFlag_Fragment, shaders, 2U);
    dkCmdBufBindVtxAttribState(cmd, nullptr, 0U);
    dkCmdBufBindVtxBufferState(cmd, nullptr, 0U);

    // Populates 256x256 Z24S8 with sloped depth 0.2..0.8 using 64 vertical 4px
    // Less+write strips after a full-alloc clear to 1.0F so ZCULL has real
    // intra-tile and inter-tile depth structure.
    const auto populateSlopedDepth = [&]() {
        dkCmdBufSetScissors(cmd, 0U, &fullScissor, 1U);
        dkCmdBufClearDepthStencil(cmd, true, 1.0F, 0xFFU, 0U);
        DkDepthStencilState ds{};
        dkDepthStencilStateDefaults(&ds);
        ds.depthTestEnable = true;
        ds.depthWriteEnable = true;
        ds.depthCompareOp = DkCompareOp_Less;
        dkCmdBufBindDepthStencilState(cmd, &ds);
        for (uint32_t i = 0U; i < kStrips; ++i) {
            const float z = 0.2F + 0.6F * (static_cast<float>(i) + 0.5F) / static_cast<float>(kStrips);
            const DkScissor stripSc = {i * kStripW, 0U, kStripW, kDim};
            const DkViewport vp = {0.0F, 0.0F, static_cast<float>(kDim), static_cast<float>(kDim), z, z};
            dkCmdBufSetScissors(cmd, 0U, &stripSc, 1U);
            dkCmdBufSetViewports(cmd, 0U, &vp, 1U);
            dkCmdBufDraw(cmd, DkPrimitive_Triangles, 3U, 1U, 0U, 0U);
        }
        dkCmdBufSetScissors(cmd, 0U, &fullScissor, 1U);
    };

    const auto recordReadOnlyProbe = [&](float probeZ, DkCompareOp cmpOp, uint32_t reportIdx) {
        dkCmdBufResetCounter(cmd, DkCounter_SamplesPassed);
        const DkViewport vp = {0.0F, 0.0F, static_cast<float>(kDim), static_cast<float>(kDim), probeZ, probeZ};
        dkCmdBufSetViewports(cmd, 0U, &vp, 1U);
        DkDepthStencilState ds{};
        dkDepthStencilStateDefaults(&ds);
        ds.depthTestEnable = true;
        ds.depthWriteEnable = false;
        ds.depthCompareOp = cmpOp;
        dkCmdBufBindDepthStencilState(cmd, &ds);
        dkCmdBufDraw(cmd, DkPrimitive_Triangles, 3U, 1U, 0U, 0U);
        dkCmdBufBarrier(cmd, DkBarrier_Fragments, 0U);
        dkCmdBufReportCounter(cmd, DkCounter_SamplesPassed, reportGpu + reportIdx * kReportStride);
    };

    struct ProbeCase {
        DkCompareOp Op;
        const char* Name;
        float Z;
        uint64_t ExpectedFlip;
        uint64_t ExpectedBack;
    };
    constexpr std::array<ProbeCase, 6> kCases = {{
        {DkCompareOp_Greater, "Greater", 0.35F, 16384U, 49152U},
        {DkCompareOp_Greater, "Greater", 0.50F, 32768U, 32768U},
        {DkCompareOp_Greater, "Greater", 0.65F, 49152U, 16384U},
        {DkCompareOp_Gequal, "Gequal", 0.35F, 16384U, 49152U},
        {DkCompareOp_Gequal, "Gequal", 0.50F, 32768U, 32768U},
        {DkCompareOp_Gequal, "Gequal", 0.65F, 49152U, 16384U},
    }};

    uint32_t slot = 0U;
    std::array<uint32_t, 6> testFlipSlot{};
    std::array<uint32_t, 6> testBackSlot{};
    std::array<uint32_t, 6> ctrlFlipSlot{};
    std::array<uint32_t, 6> ctrlBackSlot{};
    for (size_t i = 0U; i < kCases.size(); ++i) {
        // Test sequence: NO ZCULL barrier between Less+write -> RO Greater/Gequal -> RO Less.
        populateSlopedDepth();
        dkCmdBufBarrier(cmd, DkBarrier_Fragments, 0U);
        testFlipSlot[i] = slot++;
        recordReadOnlyProbe(kCases[i].Z, kCases[i].Op, testFlipSlot[i]);
        testBackSlot[i] = slot++;
        recordReadOnlyProbe(kCases[i].Z, DkCompareOp_Less, testBackSlot[i]);

        // Control sequence: explicit Fragments|Zcull barrier before each flip.
        populateSlopedDepth();
        dkCmdBufBarrier(cmd, DkBarrier_Fragments, DkInvalidateFlags_Zcull);
        ctrlFlipSlot[i] = slot++;
        recordReadOnlyProbe(kCases[i].Z, kCases[i].Op, ctrlFlipSlot[i]);
        dkCmdBufBarrier(cmd, DkBarrier_Fragments, DkInvalidateFlags_Zcull);
        ctrlBackSlot[i] = slot++;
        recordReadOnlyProbe(kCases[i].Z, DkCompareOp_Less, ctrlBackSlot[i]);
    }

    // Liveness control: Less+write at 0.3F populates ZCULL, Always+write at 0.8F
    // breaks ZCULL coherence, then RO Less at 0.5F runs without vs with ZCULL
    // invalidation to prove hardware ZCULL is genuinely active.
    const auto recordLivenessRun = [&](bool invalidateZcull, uint32_t reportIdx) {
        dkCmdBufSetScissors(cmd, 0U, &fullScissor, 1U);
        dkCmdBufClearDepthStencil(cmd, true, 1.0F, 0xFFU, 0U);
        DkDepthStencilState ds{};
        dkDepthStencilStateDefaults(&ds);
        ds.depthTestEnable = true;
        ds.depthWriteEnable = true;
        ds.depthCompareOp = DkCompareOp_Less;
        dkCmdBufBindDepthStencilState(cmd, &ds);
        const DkViewport vp03 = {0.0F, 0.0F, static_cast<float>(kDim), static_cast<float>(kDim), 0.3F, 0.3F};
        dkCmdBufSetViewports(cmd, 0U, &vp03, 1U);
        dkCmdBufDraw(cmd, DkPrimitive_Triangles, 3U, 1U, 0U, 0U);

        ds.depthCompareOp = DkCompareOp_Always;
        dkCmdBufBindDepthStencilState(cmd, &ds);
        const DkViewport vp08 = {0.0F, 0.0F, static_cast<float>(kDim), static_cast<float>(kDim), 0.8F, 0.8F};
        dkCmdBufSetViewports(cmd, 0U, &vp08, 1U);
        dkCmdBufDraw(cmd, DkPrimitive_Triangles, 3U, 1U, 0U, 0U);

        dkCmdBufBarrier(cmd, DkBarrier_Fragments,
                        invalidateZcull ? static_cast<uint32_t>(DkInvalidateFlags_Zcull) : 0U);
        recordReadOnlyProbe(0.5F, DkCompareOp_Less, reportIdx);
    };
    const uint32_t liveNoInvSlot = slot++;
    recordLivenessRun(/*invalidateZcull=*/false, liveNoInvSlot);
    const uint32_t liveWithInvSlot = slot++;
    recordLivenessRun(/*invalidateZcull=*/true, liveWithInvSlot);

    const DkCmdList list = dkCmdBufFinishList(cmd);
    dkQueueSubmitCommands(mDevice.Queue(), list);
    dkQueueFlush(mDevice.Queue());
    dkQueueWaitIdle(mDevice.Queue());

    const auto readSamples = [&](uint32_t idx) noexcept -> uint64_t {
        uint64_t v = 0U;
        std::memcpy(&v, reportCpu + idx * kReportStride, sizeof(v));
        return v;
    };
    const bool qerr = dkQueueIsInErrorState(mDevice.Queue());
    const uint64_t liveNoInv = readSamples(liveNoInvSlot);
    const uint64_t liveWithInv = readSamples(liveWithInvSlot);
    const bool zcullProvenLive = !qerr && liveWithInv == kTotalPixels && liveNoInv < liveWithInv;

    bool allExact = true;
    for (size_t i = 0U; i < kCases.size(); ++i) {
        const uint64_t tf = readSamples(testFlipSlot[i]);
        const uint64_t cf = readSamples(ctrlFlipSlot[i]);
        const uint64_t tb = readSamples(testBackSlot[i]);
        const uint64_t cb = readSamples(ctrlBackSlot[i]);
        const bool ok = (tf == cf) && (tb == cb) &&
                        (cf == kCases[i].ExpectedFlip) && (cb == kCases[i].ExpectedBack);
        if (!ok) {
            allExact = false;
        }
        Deko3d::Log("zcull_flip_calib: %s z=%.2f flip(test=%llu ctrl=%llu exp=%llu) "
                    "back_less(test=%llu ctrl=%llu exp=%llu) %s",
                    kCases[i].Name, static_cast<double>(kCases[i].Z),
                    static_cast<unsigned long long>(tf), static_cast<unsigned long long>(cf),
                    static_cast<unsigned long long>(kCases[i].ExpectedFlip),
                    static_cast<unsigned long long>(tb), static_cast<unsigned long long>(cb),
                    static_cast<unsigned long long>(kCases[i].ExpectedBack),
                    ok ? "ok" : "MISMATCH");
    }
    const char* verdict = !zcullProvenLive ? "INCONCLUSIVE" : (allExact ? "PASS" : "FAIL");
    Deko3d::Log("zcull_flip_calib: %s (liveness no_inv=%llu with_inv=%llu expect=%u qerr=%d)",
                verdict,
                static_cast<unsigned long long>(liveNoInv),
                static_cast<unsigned long long>(liveWithInv),
                static_cast<unsigned>(kTotalPixels),
                qerr ? 1 : 0);

    dkCmdBufDestroy(cmd);
    Deko3d::Device::DestroyBlock(cmdMem);
    Deko3d::Device::DestroyBlock(reportMem);
    Deko3d::Device::DestroyBlock(depthMem);
    Deko3d::Device::DestroyBlock(colorMem);
    mDrawState.Reset();
    mBoundTarget = nullptr;
    mBoundDepth = nullptr;
    mZcullTracker.ResetFrame();
}

void GfxRenderingAPIDeko3d::RunStripCopyHardwareProbe() {
    if (mDevice.Handle() == nullptr || mDevice.Queue() == nullptr) {
        Deko3d::Log("strip_copy_probe: skipped (device not ready)");
        return;
    }
    constexpr uint32_t kCmdBytes = 64U << 10;
    const auto fnv1a64 = [](const uint8_t* data, size_t len) noexcept -> uint64_t {
        uint64_t h = 14695981039346656037ULL;
        for (size_t i = 0U; i < len; ++i) {
            h ^= static_cast<uint64_t>(data[i]);
            h *= 1099511628211ULL;
        }
        return h;
    };
    const auto runCase = [&](const char* name, DkImageFormat format, uint32_t width, uint32_t height,
                             uint32_t mipLevels, uint32_t baseStripH) {
        const bool isBc = Deko3d::IsBlockCompressed4x4DkFormat(static_cast<uint32_t>(format));
        DkImageLayoutMaker maker;
        dkImageLayoutMakerDefaults(&maker, mDevice.Handle());
        maker.format = format;
        maker.dimensions[0] = width;
        maker.dimensions[1] = height;
        maker.mipLevels = mipLevels;
        if (format == DkImageFormat_RGBA8_Unorm) {
            maker.flags |= DkImageFlags_Usage2DEngine;
        }
        const uint32_t tileRows = isBc ? (height + 3U) / 4U : height;
        if (Deko3d::PicaDekoTileHeightShift(tileRows) != Deko3d::PicaDekoDefaultTileHeightShift(tileRows)) {
            maker.flags |= DkImageFlags_CustomTileSize;
            maker.tileSize = static_cast<DkTileSize>(Deko3d::PicaDekoTileHeightShift(tileRows));
        }
        DkImageLayout layout;
        dkImageLayoutInitialize(&layout, &maker);
        const uint32_t imgBytes =
            AlignUp(static_cast<uint32_t>(dkImageLayoutGetSize(&layout)), DK_MEMBLOCK_ALIGNMENT);
        const uint32_t mip0RowStride = isBc ? (((width + 3U) / 4U) * 16U) : (width * 4U);
        const uint32_t mip0RowCount = isBc ? ((height + 3U) / 4U) : height;
        const uint32_t stageBytes = AlignUp(mip0RowStride * mip0RowCount, DK_MEMBLOCK_ALIGNMENT);

        DkMemBlock imgMem = mDevice.MakeBlock(imgBytes, DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image,
                                              "strip_copy_probe img");
        DkMemBlock srcMem = mDevice.MakeBlock(stageBytes, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached,
                                              "strip_copy_probe src");
        DkMemBlock dstMem = mDevice.MakeBlock(stageBytes, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached,
                                              "strip_copy_probe dst");
        DkMemBlock cmdMem = mDevice.MakeBlock(kCmdBytes, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached,
                                              "strip_copy_probe cmd");
        DkCmdBufMaker cmdMaker;
        dkCmdBufMakerDefaults(&cmdMaker, mDevice.Handle());
        DkCmdBuf cmd = dkCmdBufCreate(&cmdMaker);
        if (imgMem == nullptr || srcMem == nullptr || dstMem == nullptr ||
            cmdMem == nullptr || cmd == nullptr) {
            Deko3d::Log("strip_copy_probe: %s FAIL (allocation failed)", name);
            if (cmd != nullptr) dkCmdBufDestroy(cmd);
            Deko3d::Device::DestroyBlock(cmdMem);
            Deko3d::Device::DestroyBlock(dstMem);
            Deko3d::Device::DestroyBlock(srcMem);
            Deko3d::Device::DestroyBlock(imgMem);
            return;
        }
        DkImage img{};
        dkImageInitialize(&img, &layout, imgMem, 0U);
        auto* srcCpu = static_cast<uint8_t*>(dkMemBlockGetCpuAddr(srcMem));
        auto* dstCpu = static_cast<uint8_t*>(dkMemBlockGetCpuAddr(dstMem));
        const DkGpuAddr srcGpu = dkMemBlockGetGpuAddr(srcMem);
        const DkGpuAddr dstGpu = dkMemBlockGetGpuAddr(dstMem);

        for (uint32_t level = 0U; level < mipLevels; ++level) {
            const uint32_t mw = std::max(1U, width >> level);
            const uint32_t mh = std::max(1U, height >> level);
            const uint32_t rowStride = isBc ? (((mw + 3U) / 4U) * 16U) : (mw * 4U);
            const uint32_t rowCount = isBc ? ((mh + 3U) / 4U) : mh;
            const uint32_t mipBytes = rowStride * rowCount;
            for (uint32_t i = 0U; i < mipBytes; ++i) {
                const uint32_t v = (i * 2654435761U) ^ (level * 0x9E3779B9U) ^ (i >> 8U);
                srcCpu[i] = static_cast<uint8_t>(v & 0xFFU);
            }
            const uint64_t expectedHash = fnv1a64(srcCpu, mipBytes);

            DkImageView view{};
            dkImageViewDefaults(&view, &img);
            view.mipLevelOffset = static_cast<uint8_t>(level);
            view.mipLevelCount = 1U;
            const DkImageRect fullRect = {0U, 0U, 0U, mw, mh, 1U};
            const DkCopyBuf srcWhole = {srcGpu, 0U, 0U};
            const DkCopyBuf dstWhole = {dstGpu, 0U, 0U};

            // 1. Whole upload + readback.
            std::memset(dstCpu, 0, mipBytes);
            dkCmdBufClear(cmd);
            dkCmdBufAddMemory(cmd, cmdMem, 0U, kCmdBytes);
            dkCmdBufCopyBufferToImage(cmd, &srcWhole, &view, &fullRect, 0U);
            dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_Image | DkInvalidateFlags_L2Cache);
            dkCmdBufCopyImageToBuffer(cmd, &view, &fullRect, &dstWhole, 0U);
            dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_L2Cache);
            dkQueueSubmitCommands(mDevice.Queue(), dkCmdBufFinishList(cmd));
            dkQueueFlush(mDevice.Queue());
            dkQueueWaitIdle(mDevice.Queue());
            const uint64_t wholeHash = fnv1a64(dstCpu, mipBytes);
            const bool wholeOk = (std::memcmp(srcCpu, dstCpu, mipBytes) == 0);

            // 2. Poison image with 0x55, then upload in horizontal strips + readback.
            std::memset(dstCpu, 0x55, mipBytes);
            dkCmdBufClear(cmd);
            dkCmdBufAddMemory(cmd, cmdMem, 0U, kCmdBytes);
            dkCmdBufCopyBufferToImage(cmd, &dstWhole, &view, &fullRect, 0U);
            dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_Image | DkInvalidateFlags_L2Cache);
            uint32_t stripH = std::max(isBc ? 4U : 1U, baseStripH >> level);
            if (isBc) {
                stripH = (stripH + 3U) & ~3U;
            }
            for (uint32_t y0 = 0U; y0 < mh; y0 += stripH) {
                const uint32_t sh = std::min(stripH, mh - y0);
                const uint32_t byteOff = isBc ? ((y0 / 4U) * rowStride) : (y0 * rowStride);
                const DkCopyBuf stripSrc = {srcGpu + byteOff, 0U, 0U};
                const DkImageRect stripRect = {0U, y0, 0U, mw, sh, 1U};
                dkCmdBufCopyBufferToImage(cmd, &stripSrc, &view, &stripRect, 0U);
            }
            dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_Image | DkInvalidateFlags_L2Cache);
            dkCmdBufCopyImageToBuffer(cmd, &view, &fullRect, &dstWhole, 0U);
            dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_L2Cache);
            dkQueueSubmitCommands(mDevice.Queue(), dkCmdBufFinishList(cmd));
            dkQueueFlush(mDevice.Queue());
            dkQueueWaitIdle(mDevice.Queue());
            const uint64_t stripHash = fnv1a64(dstCpu, mipBytes);
            int64_t firstDiff = -1;
            for (uint32_t i = 0U; i < mipBytes; ++i) {
                if (srcCpu[i] != dstCpu[i]) {
                    firstDiff = static_cast<int64_t>(i);
                    break;
                }
            }
            const bool pass = wholeOk && firstDiff < 0 && !dkQueueIsInErrorState(mDevice.Queue());
            Deko3d::Log("strip_copy_probe: %s mip=%u (%ux%u strip=%u) %s exp=%016llx whole=%016llx strip=%016llx first_diff=%lld qerr=%d",
                        name, level, mw, mh, stripH, pass ? "PASS" : "FAIL",
                        static_cast<unsigned long long>(expectedHash),
                        static_cast<unsigned long long>(wholeHash),
                        static_cast<unsigned long long>(stripHash),
                        static_cast<long long>(firstDiff),
                        dkQueueIsInErrorState(mDevice.Queue()) ? 1 : 0);
        }

        dkCmdBufDestroy(cmd);
        Deko3d::Device::DestroyBlock(cmdMem);
        Deko3d::Device::DestroyBlock(dstMem);
        Deko3d::Device::DestroyBlock(srcMem);
        Deko3d::Device::DestroyBlock(imgMem);
    };

    runCase("rgba8_2048x2048", DkImageFormat_RGBA8_Unorm, 2048U, 2048U, 1U, 256U);
    runCase("rgba8_2048x1024_3mips", DkImageFormat_RGBA8_Unorm, 2048U, 1024U, 3U, 256U);
    runCase("bc7_2048x2048", DkImageFormat_RGBA_BC7_Unorm, 2048U, 2048U, 1U, 256U);
    runCase("bc7_2048x1000", DkImageFormat_RGBA_BC7_Unorm, 2048U, 1000U, 1U, 256U);
    runCase("bc7_1004x1004", DkImageFormat_RGBA_BC7_Unorm, 1004U, 1004U, 1U, 256U);
}

} // namespace Fast
#endif
