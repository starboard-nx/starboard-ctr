#pragma once

// Generic 16:9 widescreen PICA packet filter for 3DS titles that keep a
// separate lower-screen presentation (non-SM3DL dual-screen titles).
//
// Heavy vertex-measurement helpers live in ctr_widescreen_measure.h and
// out-of-line filter logic lives in ctr_widescreen_filter.cpp so layout edits
// recompile a single translation unit instead of all window TUs.

#if defined(CTR_WIDESCREEN_FILTER_DETAIL_ONLY)
#include "ctr_widescreen_measure.h"
#else
#include "ctr_single_screen.h"
#include "ctr_title_profile.h"
#include "ctr_ui_draw_dumper.h"
#include "ctr_widescreen_measure_types.h"
#include "sm3dl_native_pica_draw_state.h"
#include "sm3dl_native_pica_framebuffer_transfer.h"
#include "sm3dl_native_pica_frontend.h"
#include "sm3dl_native_pica_submission.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>
#endif

namespace Sm3dlNativeGame {

#if !defined(CTR_WIDESCREEN_FILTER_DETAIL_ONLY)

static_assert(static_cast<uint8_t>(Sm3dlPicaVertexFormat::SignedByte) ==
              CtrWidescreenMeasureDetail::kVertexFmtSignedByte);
static_assert(static_cast<uint8_t>(Sm3dlPicaVertexFormat::UnsignedByte) ==
              CtrWidescreenMeasureDetail::kVertexFmtUnsignedByte);
static_assert(static_cast<uint8_t>(Sm3dlPicaVertexFormat::SignedShort) ==
              CtrWidescreenMeasureDetail::kVertexFmtSignedShort);
static_assert(static_cast<uint8_t>(Sm3dlPicaVertexFormat::Float) ==
              CtrWidescreenMeasureDetail::kVertexFmtFloat);
static_assert(CtrWidescreenMeasureDetail::kDirtyViewportScissor ==
              Sm3dlPicaDrawStateDirtyGroup::kViewportScissor);
static_assert(CtrWidescreenMeasureDetail::kDirtyTextures ==
              Sm3dlPicaDrawStateDirtyGroup::kTextures);
static_assert(CtrWidescreenMeasureDetail::kDirtyFramebufferOutput ==
              Sm3dlPicaDrawStateDirtyGroup::kFramebufferOutput);
static_assert(CtrWidescreenMeasureDetail::kDirtyVertexPage16 ==
              Sm3dlPicaDrawStateDirtyGroup::kVertexPage16);
static_assert(CtrWidescreenMeasureDetail::kDirtyVertexPage17 ==
              Sm3dlPicaDrawStateDirtyGroup::kVertexPage17);
static_assert(CtrWidescreenMeasureDetail::kDirtyVertexInput ==
              Sm3dlPicaDrawStateDirtyGroup::kVertexInput);
static_assert(CtrWidescreenMeasureDetail::kDirtyTopology ==
              Sm3dlPicaDrawStateDirtyGroup::kTopology);
static_assert(CtrWidescreenMeasureDetail::kDirtyShaderInterface ==
              Sm3dlPicaDrawStateDirtyGroup::kShaderInterface);
static_assert(CtrWidescreenMeasureDetail::kDirtyAll ==
              Sm3dlPicaDrawStateDirtyGroup::kAll);

struct CtrWidescreenFilterStats {
    uint64_t UpperPerspectiveDraws = 0;
    uint64_t UpperOrthoStretchedDraws = 0;
    uint64_t UpperOrthoLeftDraws = 0;
    uint64_t UpperOrthoRightDraws = 0;
    uint64_t UpperOrthoCenteredDraws = 0;
    uint64_t LowerSharedTargetDraws = 0;
    uint64_t UnknownProjectionDraws = 0;
    uint64_t ComposedLowerHudFrames = 0;
    uint64_t LiftedLowerHudDraws = 0;
    uint64_t DroppedLowerHudDraws = 0;
    uint64_t RelocatedUpperHudDraws = 0;
    uint64_t SuppressedUpperHudDraws = 0;
    uint64_t HiddenUpperHudDraws = 0;
    uint64_t DroppedRightEyeDraws = 0;
    uint64_t LiftedSubtitleDraws = 0;
    uint64_t TransformedUpperDialogDraws = 0;
};

class CtrWidescreenFilter final : public Sm3dlPicaPacketSink {
  public:
    CtrWidescreenFilter(Sm3dlNativePicaSubmissionQueue& queue,
                        const Sm3dlPicaPhysicalMemoryView& memory,
                        float wideFactor) noexcept;

    ~CtrWidescreenFilter() override;
    [[nodiscard]] float WidescreenFactor() const noexcept { return mWideFactor; }
    [[nodiscard]] const CtrWidescreenFilterStats& Stats() const noexcept { return mStats; }
    [[nodiscard]] const CtrWidescreenMeasureDetail::MemoStats& MeasureMemoStats() const noexcept;

    void SetLowerHudRegions(const CtrTitleProfile::LowerHudRegion* regions, size_t count,
                            uint32_t minLowerDraws = 0U) noexcept {
        mLowerHudRegionCount = 0U;
        if (regions != nullptr) {
            for (size_t i = 0U; i < count && mLowerHudRegionCount < CtrTitleProfile::kMaxLowerHudRegions; ++i) {
                if (regions[i].Valid()) {
                    mLowerHudRegions[mLowerHudRegionCount++] = regions[i];
                }
            }
        }
        mLowerHudMinLowerDraws = minLowerDraws;
    }

    void SetWidenDepthTestedOrthoDraws(bool enabled) noexcept {
        mWidenDepthTestedOrthoDraws = enabled;
    }
    void SetAllowPassthroughUpper2d(bool enabled) noexcept {
        mAllowPassthroughUpper2d = enabled;
    }
    void SetStretchDepthTestedOrthoDraws(bool enabled) noexcept {
        mStretchDepthTestedOrthoDraws = enabled;
    }

    void SetLowerDrawProbes(const CtrTitleProfile::LowerDrawProbe* probes, size_t count) noexcept {
        mLowerDrawProbeCount = 0U;
        if (probes != nullptr) {
            for (size_t i = 0U; i < count && mLowerDrawProbeCount < CtrTitleProfile::kMaxLowerDrawProbes; ++i) {
                if (probes[i].Valid()) {
                    mLowerDrawProbes[mLowerDrawProbeCount++] = probes[i];
                }
            }
        }
    }

    // The sprites the draw probes found in the last finished lower-screen
    // pass, in draw order. Safe to call from the host thread.
    [[nodiscard]] size_t LowerProbeQuads(std::span<CtrTitleProfile::LowerProbeQuad> out) const noexcept {
        const size_t count = std::min<size_t>(
            {mLastLowerProbeQuadCount.load(std::memory_order_relaxed), out.size(), mLastLowerProbeQuads.size()});
        for (size_t i = 0U; i < count; ++i) {
            out[i] = CtrTitleProfile::UnpackLowerProbeQuad(mLastLowerProbeQuads[i].load(std::memory_order_relaxed));
        }
        return count;
    }

    // Safe to call from the host thread every frame; latched on the guest
    // thread at each upper display transfer so a frame is never half-composed.
    void SetLowerHudComposeEnabled(bool enabled) noexcept {
        mLowerHudComposeEnabled.store(enabled, std::memory_order_relaxed);
    }

    // When true alongside LowerHudCompose, non-HUD lower-screen draws are
    // redirected into a dedicated colour target and transferred silently ahead
    // of the withheld upper transfer so native overlays (e.g. a live minimap
    // or map page) always sample up-to-date lower-screen contents without
    // clobbering the shared primary target.
    void SetPreserveLowerScreenDuringCompose(bool enabled) noexcept {
        mPreserveLowerScreenDuringCompose.store(enabled, std::memory_order_relaxed);
    }

    void SetUpperHudRegions(const CtrTitleProfile::UpperHudRegion* regions, size_t count) noexcept {
        mUpperHudRegionCount = 0U;
        if (regions != nullptr) {
            for (size_t i = 0U; i < count && mUpperHudRegionCount < CtrTitleProfile::kMaxUpperHudRegions; ++i) {
                if (regions[i].Valid()) {
                    mUpperHudRegions[mUpperHudRegionCount++] = regions[i];
                }
            }
        }
    }

    void SetUpperDrawProbes(const CtrTitleProfile::UpperDrawProbe* probes, size_t count) noexcept {
        mUpperDrawProbeCount = 0U;
        if (probes != nullptr) {
            for (size_t i = 0U; i < count && mUpperDrawProbeCount < CtrTitleProfile::kMaxUpperDrawProbes; ++i) {
                if (probes[i].Valid()) {
                    mUpperDrawProbes[mUpperDrawProbeCount++] = probes[i];
                }
            }
        }
    }

    void SetLowerPopupTransform(const CtrTitleProfile::LowerPopupTransform& transform) noexcept {
        mLowerPopupTransform = transform;
    }

    void SetLowerPopupTransformSuppressed(bool suppressed) noexcept {
        mLowerPopupTransformSuppressed.store(suppressed, std::memory_order_relaxed);
    }

    void SetLowerHudSuppressed(bool suppressed) noexcept {
        const bool prev = mLowerHudSuppressed.exchange(suppressed, std::memory_order_relaxed);
        if (suppressed && !prev) {
            mLastMatchedLowerHudMask.store(0U, std::memory_order_relaxed);
            mLastLowerHudPresenceMask.store(0U, std::memory_order_relaxed);
            mLowerHudAbsentFrames.store(255U, std::memory_order_relaxed);
        }
    }

    void SetLowerHudRequiresUpper3dScene(bool required) noexcept {
        mLowerHudRequiresUpper3dScene = required;
    }
    void SetLowerHudSuppressOnFullscreenFade(bool enabled) noexcept {
        mLowerHudSuppressOnFullscreenFade = enabled;
    }
    void SetLowerHudSuppressOnLowerDimOverlay(bool enabled) noexcept {
        mLowerHudSuppressOnLowerDimOverlay = enabled;
    }

    void SetUpperDimModalScale(float scale) noexcept {
        mUpperDimModalScale = (scale > 0.1F && scale < 0.999F) ? scale : 0.0F;
    }

    struct LowerPopupBounds {
        bool Active = false;
        float SrcLeft = 0.0F;
        float SrcTop = 0.0F;
        float SrcRight = 0.0F;
        float SrcBottom = 0.0F;
        float DstLeft = 0.0F;
        float DstTop = 0.0F;
        float DstRight = 0.0F;
        float DstBottom = 0.0F;
    };

    [[nodiscard]] LowerPopupBounds LastLowerPopupBounds() const noexcept {
        const uint64_t packedSrc = mLastLowerPopupSrcPacked.load(std::memory_order_acquire);
        if ((packedSrc >> 60U) == 0U) {
            return {};
        }
        const uint64_t packedDst = mLastLowerPopupDstPacked.load(std::memory_order_relaxed);
        const auto src = CtrTitleProfile::UnpackLowerProbeQuad(packedSrc);
        const auto dst = CtrTitleProfile::UnpackLowerProbeQuad(packedDst);
        return {true, src.Left, src.Top, src.Right, src.Bottom, dst.Left, dst.Top, dst.Right, dst.Bottom};
    }

    void SetUpperHudRelocateEnabled(bool enabled) noexcept {
        mUpperHudRelocateEnabled.store(enabled, std::memory_order_relaxed);
    }

    void SetUpperDialogTransform(const CtrTitleProfile::UpperDialogTransform& transform) noexcept {
        mUpperDialogTransform = transform;
    }

    void SetUpperModalPanelTransform(
        const CtrTitleProfile::UpperModalPanelTransform& transform) noexcept {
        mUpperModalPanelTransform = transform;
    }

    void SetActiveModalTab(uint8_t tab) noexcept {
        const uint8_t prev = mActiveModalTab.exchange(tab, std::memory_order_relaxed);
        if (prev != tab || tab >= 8U || !mUpperModalPanelTransform.Valid() ||
            (mUpperModalPanelTransform.ActiveTabMask & static_cast<uint8_t>(1U << tab)) == 0U) {
            mUpperModalPanelActive.store(false, std::memory_order_relaxed);
        }
    }

    [[nodiscard]] bool UpperModalPanelActive() const noexcept {
        return mUpperModalPanelActive.load(std::memory_order_relaxed);
    }

    // A centred confirmation box or the pause scrim is on the upper screen.
    [[nodiscard]] bool UpperCenterModalActive() const noexcept {
        return mUpperCenterModalActive.load(std::memory_order_relaxed) ||
               mUpperPauseDimActive.load(std::memory_order_relaxed);
    }

    // A true pause/menu dim scrim (dim quad + pause UI, excluding active
    // dialogue bands unless a pause dim was drawn on top of them).
    [[nodiscard]] bool UpperPauseDimActive() const noexcept {
        return mUpperPauseDimActive.load(std::memory_order_relaxed);
    }

    // An alpha-blended full-screen dim/fade quad was drawn on the upper screen
    // in the most recent completed upper pass.
    [[nodiscard]] bool UpperDimScrimActive() const noexcept {
        return mUpperDimScrimActive.load(std::memory_order_relaxed);
    }

    [[nodiscard]] bool UpperCenterDialogActive() const noexcept {
        return mUpperCenterDialogActive.load(std::memory_order_relaxed);
    }

    void SetLowerSubtitleComposeEnabled(bool enabled) noexcept {
        mLowerSubtitleComposeExplicit.store(true, std::memory_order_relaxed);
        mLowerSubtitleComposeEnabled.store(enabled, std::memory_order_relaxed);
    }

    void SetHideHud(bool enabled) noexcept {
        mHideHud.store(enabled, std::memory_order_relaxed);
    }

    void SetHideUpperHudForModal(bool enabled) noexcept {
        mModalHideUpperHud.store(enabled, std::memory_order_relaxed);
    }

    [[nodiscard]] bool HideHud() const noexcept {
        return mHideHud.load(std::memory_order_relaxed);
    }

    void SetLowerAutoModeRules(const CtrTitleProfile::LowerScreenAutoModeRule* rules,
                               size_t count) noexcept {
        mLowerAutoModeRuleCount = 0U;
        if (rules != nullptr) {
            for (size_t i = 0U;
                 i < count && mLowerAutoModeRuleCount < CtrTitleProfile::kMaxLowerAutoModeRules;
                 ++i) {
                if (rules[i].Valid()) {
                    mLowerAutoModeRules[mLowerAutoModeRuleCount++] = rules[i];
                }
            }
        }
        mAutoModeEnterStreaks = {};
        mAutoModeExitStreaks = {};
        mCurrentAutoModeProbeHits = 0U;
        mCurrentSubtitleContentMask = 0U;
        mCurrentSubtitleRawMinTop.fill(kCtrLowerScreenHeight);
        mCurrentSubtitleRawMaxBottom.fill(0.0F);
        mSubtitleLastRawBottomY.fill(0.0F);
        mPendingAlignedSubtitleDraws.clear();
        mStagedAlignedSubtitleDraw.reset();
        mActiveAutoModeIndex.store(-1, std::memory_order_relaxed);
        mLowerAutoModalPending.store(false, std::memory_order_relaxed);
        mLowerSubtitleStripPending.store(false, std::memory_order_relaxed);
        mSubtitleStripHasContent.store(false, std::memory_order_relaxed);
        mSubtitleStripTopY.store(0.0F, std::memory_order_relaxed);
        mSubtitleStripBottomY.store(0.0F, std::memory_order_relaxed);
    }

    void SetLowerQuickTapRules(const CtrTitleProfile::LowerQuickTapRule* rules,
                               size_t count) noexcept {
        mLowerQuickTapRuleCount = 0U;
        if (rules != nullptr) {
            for (size_t i = 0U;
                 i < count && mLowerQuickTapRuleCount < CtrTitleProfile::kMaxLowerQuickTapRules;
                 ++i) {
                if (rules[i].Valid()) {
                    mLowerQuickTapRules[mLowerQuickTapRuleCount++] = rules[i];
                }
            }
        }
        mQuickTapEnterStreaks = {};
        mQuickTapExitStreaks = {};
        mCurrentQuickTapProbeHits = 0U;
        mActiveQuickTapIndex.store(-1, std::memory_order_relaxed);
    }

    void SetHudScale(float scale) noexcept {
        mHudScale.store(ClampCtrHudScale(scale), std::memory_order_relaxed);
    }

    // Records the most recent active lower-screen touch coordinate (320x240)
    // so shrunken lower-screen popups can scale around the exact clicked anchor
    // point and keep directional callout tails aligned in all four directions.
    void SetLastLowerTouch(bool pressed, float x, float y) noexcept {
        if (!pressed) {
            return;
        }
        const uint32_t qx = static_cast<uint32_t>(std::clamp(std::lround(x * 4.0F), 0L, 1280L));
        const uint32_t qy = static_cast<uint32_t>(std::clamp(std::lround(y * 4.0F), 0L, 960L));
        const uint64_t packed = (1ULL << 63U) | (static_cast<uint64_t>(qx) << 16U) | static_cast<uint64_t>(qy);
        mLastLowerTouchPacked.store(packed, std::memory_order_relaxed);
    }

    [[nodiscard]] float HudScale() const noexcept {
        return mHudScale.load(std::memory_order_relaxed);
    }

    void SetFilterSkipsRightEye(bool enabled) noexcept {
        mFilterSkipsRightEye.store(enabled, std::memory_order_relaxed);
    }

    void SetUpperTargetWidth(uint32_t width) noexcept {
        mUpperTargetWidth = (width == 480U || width == 512U) ? width : 240U;
        mLastUpperXScale = (mUpperTargetWidth >= 480U) ? 2.0F : 1.0F;
    }

    [[nodiscard]] bool UpperBottomDialogActive() const noexcept {
        return mUpperBottomDialogActive.load(std::memory_order_relaxed);
    }

    [[nodiscard]] bool UpperTopDialogActive() const noexcept {
        return mUpperTopDialogActive.load(std::memory_order_relaxed);
    }

    [[nodiscard]] uint32_t LastLowerNonBackdropDraws() const noexcept {
        return mLastLowerNonBackdropDraws.load(std::memory_order_relaxed);
    }

    [[nodiscard]] uint8_t LastMatchedLowerHudMask() const noexcept {
        return mLastMatchedLowerHudMask.load(std::memory_order_relaxed);
    }

    [[nodiscard]] int ActiveAutoModeIndex() const noexcept {
        return mActiveAutoModeIndex.load(std::memory_order_relaxed);
    }

    [[nodiscard]] int ActiveQuickTapIndex() const noexcept {
        return mActiveQuickTapIndex.load(std::memory_order_relaxed);
    }

    [[nodiscard]] bool LowerSubtitleStripActive() const noexcept {
        return ActiveSubtitleStripRule() != nullptr;
    }

    [[nodiscard]] bool LowerSubtitleHasContent() const noexcept {
        return mSubtitleStripHasContent.load(std::memory_order_relaxed);
    }

    [[nodiscard]] float LowerSubtitleTopY() const noexcept {
        return mSubtitleStripTopY.load(std::memory_order_relaxed);
    }

    [[nodiscard]] float LowerSubtitleBottomY() const noexcept {
        return mSubtitleStripBottomY.load(std::memory_order_relaxed);
    }

    [[nodiscard]] bool LowerAutoModalPending() const noexcept {
        return mLowerAutoModalPending.load(std::memory_order_relaxed);
    }

    [[nodiscard]] bool LowerSubtitleStripPending() const noexcept {
        return mLowerSubtitleStripPending.load(std::memory_order_relaxed);
    }

    [[nodiscard]] bool LowerHudPresent() const noexcept {
        return !mLowerHudSuppressed.load(std::memory_order_relaxed) &&
               mLastLowerHudPresenceMask.load(std::memory_order_relaxed) != 0U;
    }

    void SetDebugLog(bool enabled) noexcept { mDebugLog = enabled; }
    bool ConfigureUiDrawDump(std::string_view spec, const std::string& outputPath) {
        return mUiDrawDumper.Configure(spec, outputPath);
    }
    void ApplyProfileLayout(const CtrTitleProfile& profile) noexcept;

    // Clears transient per-frame and calibration state (e.g. on savestate load)
    // while keeping configured widescreen factor, LowerHudRegions,
    // UpperHudRegions, auto-mode rules, and HideHud intact.
    void Reset() noexcept;

    // Like Reset(), but preserves frame-cadence calibration across in-session
    // savestate loads so lifted HUD composition resumes on frame 1 without a
    // 1-frame uncomposed flash.
    void ResetForStateLoad() noexcept;

    [[nodiscard]] uint64_t HudTagEpoch() const noexcept {
        return mHudTagEpoch.load(std::memory_order_acquire);
    }
    void TakeHudViewportTags(std::deque<CtrHudViewportTag>& out) {
        std::lock_guard guard(mHudTagMutex);
        while (!mPendingHudTags.empty()) {
            out.push_back(mPendingHudTags.front());
            mPendingHudTags.pop_front();
        }
    }

    // True once the title has drawn visible content onto the lower screen in
    // the most recently transferred lower-screen frame.
    [[nodiscard]] bool LowerScreenHasContent() const noexcept {
        return mLowerHasContent.load(std::memory_order_relaxed);
    }
    // Consecutive lower-screen transfers that had zero textured draws (used to
    // detect cleanly when File Select transitions into gameplay / cutscenes).
    [[nodiscard]] uint32_t EmptyLowerTransferStreak() const noexcept {
        return mEmptyLowerTransferStreak.load(std::memory_order_relaxed);
    }
    [[nodiscard]] bool SawNonEmptyLowerTransfer() const noexcept {
        return mSawNonEmptyLowerTransfer.load(std::memory_order_relaxed);
    }
    [[nodiscard]] bool SawUpper3dSceneDraw() const noexcept {
        return mSawUpper3dSceneDraw.load(std::memory_order_relaxed);
    }
    [[nodiscard]] bool Upper3dSceneActive() const noexcept {
        return mUpper3dSceneActive.load(std::memory_order_relaxed);
    }
    [[nodiscard]] bool UpperFullscreenFadeActive() const noexcept {
        return mUpperFullscreenFadeActive.load(std::memory_order_relaxed);
    }
    [[nodiscard]] bool UpperOpaqueFullscreenFadeActive() const noexcept {
        return mUpperOpaqueFullscreenFadeActive.load(std::memory_order_relaxed);
    }
    [[nodiscard]] bool UpperSolidBlackoutActive() const noexcept {
        return mUpperSolidBlackoutActive.load(std::memory_order_relaxed);
    }
    [[nodiscard]] float UpperFadeAlpha() const noexcept {
        return mUpperFadeAlpha.load(std::memory_order_relaxed);
    }
    [[nodiscard]] bool HasWithheldUpperTransfer() const noexcept {
        return mWithheldUpperOutputRange.load(std::memory_order_acquire) != 0U;
    }
    [[nodiscard]] bool HasWithheldUpperTransferFor(uint32_t framebufferAddress) const noexcept {
        const uint64_t packed = mWithheldUpperOutputRange.load(std::memory_order_acquire);
        if (packed == 0U) return false;
        const uint32_t start = static_cast<uint32_t>(packed >> 32U);
        const uint32_t bytes = static_cast<uint32_t>(packed & 0xFFFFFFFFU);
        return framebufferAddress >= start && (framebufferAddress - start) < bytes;
    }
    // Number of textured draws submitted to the lower screen before the most
    // recent lower-screen display transfer (used to distinguish a minimal
    // title prompt from a full interactive menu such as File Select).
    [[nodiscard]] uint32_t LastLowerTexturedDraws() const noexcept {
        return mLastLowerTexturedDraws.load(std::memory_order_relaxed);
    }

    bool SubmitHardwareRegisterWrite(const Sm3dlPicaHardwareRegisterWrite& write,
                                     std::string* error = nullptr) override {
        return mQueue.SubmitHardwareRegisterWrite(write, error);
    }

    bool ShouldDropDrawEarly(const std::array<uint32_t, 0x300>& registers) noexcept override {
        if (mFilterSkipsRightEye.load(std::memory_order_relaxed) &&
            mInterleavedRightEyeColorPhys != 0U) {
            const uint32_t colorPhys = (registers[0x11DU] & 0x0FFFFFFFU) * 8U;
            if (colorPhys == mInterleavedRightEyeColorPhys) {
                const uint32_t fbDims = registers[0x11EU];
                const uint32_t fbW = fbDims & 0x7FFU;
                const uint32_t fbH = ((fbDims >> 12U) & 0x3FFU) + 1U;
                const float vpHalfW = Float24(registers[0x041U]);
                const float vpHeight = Float24(registers[0x043U]) * 2.0F;
                if (!IsLowerFramebufferDims(fbW, fbH, vpHeight, vpHalfW)) {
                    ++mStats.DroppedRightEyeDraws;
                    return true;
                }
            }
        }
        if (!mSkippingRightEye) {
            return false;
        }
        const bool skipRightEye =
            mWithheldUpperTransfer.has_value() ||
            (mFilterSkipsRightEye.load(std::memory_order_relaxed) &&
             mUpperTransfersThisFrame == 1U && mUpperTransfersPerFrame >= 2U);
        if (!skipRightEye) {
            return false;
        }
        const uint32_t fbDims = registers[0x11EU];
        const uint32_t fbW = fbDims & 0x7FFU;
        const uint32_t fbH = ((fbDims >> 12U) & 0x3FFU) + 1U;
        const float vpHalfW = Float24(registers[0x041U]);
        const float vpHeight = Float24(registers[0x043U]) * 2.0F;
        const bool isLowerDraw = IsLowerFramebufferDims(fbW, fbH, vpHeight, vpHalfW);
        if (isLowerDraw) {
            return false;
        }
        if (mHeldFillActive) {
            mQueue.DiscardHeldColorFill();
            mHeldFillActive = false;
        }
        ++mStats.DroppedRightEyeDraws;
        return true;
    }

    bool SubmitDrawPacket(const Sm3dlPicaDrawPacket& packet,
                          std::string* error = nullptr) override {
        mStagedHudViewportTag.reset();
        mStagedAlignedSubtitleDraw.reset();
        mDecodedTracker.BeginDraw();
        packet.Registers.CopyTo(mScratchRegisters);
        packet.VertexShader.FloatUniforms.CopyTo(mScratchFloatUniforms);
        if (!PrepareDraw(mScratchRegisters, packet.VertexShader, mScratchFloatUniforms,
                         packet.DefaultAttributes, packet.Indexed, &packet.Registers, error)) {
            mStagedHudViewportTag.reset();
            mStagedAlignedSubtitleDraw.reset();
            mDecodedTracker.CancelDraw(mQueue);
            return true;
        }
        if (mDecodedTracker.HasPartialDecode()) {
            (void)EnsureScratchDecoded(mScratchRegisters, packet.Indexed, &packet.Registers);
        }
        return ForwardDrawToQueue(
            [&](std::string* innerError) { return mQueue.SubmitDrawPacket(packet, innerError); }, error);
    }

    bool SubmitDrawPacketSource(const Sm3dlPicaDrawPacketSource& source,
                                std::string* error = nullptr) override {
        mStagedHudViewportTag.reset();
        mStagedAlignedSubtitleDraw.reset();
        mDecodedTracker.BeginDraw();
        if (source.Registers != nullptr && source.VertexShader != nullptr &&
            source.VertexFloatUniforms != nullptr && source.DefaultAttributes != nullptr) {
            if (!PrepareDraw(*source.Registers, *source.VertexShader, *source.VertexFloatUniforms,
                             *source.DefaultAttributes, source.Indexed, source.PagedRegisters, error)) {
                mStagedHudViewportTag.reset();
                mStagedAlignedSubtitleDraw.reset();
                mDecodedTracker.CancelDraw(mQueue);
                return true;
            }
            if (mDecodedTracker.HasPartialDecode()) {
                (void)EnsureScratchDecoded(*source.Registers, source.Indexed, source.PagedRegisters);
            }
        }
        return ForwardDrawToQueue(
            [&](std::string* innerError) { return mQueue.SubmitDrawPacketSource(source, innerError); }, error);
    }

    bool SubmitLazyDrawPacketSource(const Sm3dlPicaLazyDrawSource& lazy,
                                    std::string* error = nullptr) override {
        mStagedHudViewportTag.reset();
        mStagedAlignedSubtitleDraw.reset();
        mDecodedTracker.BeginDraw();
        if (lazy.Registers != nullptr && lazy.VertexShader != nullptr &&
            lazy.VertexFloatUniforms != nullptr && lazy.DefaultAttributes != nullptr) {
            if (!PrepareDraw(*lazy.Registers, *lazy.VertexShader, *lazy.VertexFloatUniforms,
                             *lazy.DefaultAttributes, lazy.Indexed, lazy.PagedRegisters, error)) {
                mStagedHudViewportTag.reset();
                mStagedAlignedSubtitleDraw.reset();
                mDecodedTracker.CancelDraw(mQueue);
                return true;
            }
            if (mDecodedTracker.HasPartialDecode()) {
                (void)EnsureScratchDecoded(*lazy.Registers, lazy.Indexed, lazy.PagedRegisters);
            }
        }
        return ForwardDrawToQueue(
            [&](std::string* innerError) {
                return mQueue.SubmitDrawPacketSource(lazy.MaterializeSource(), innerError);
            },
            error);
    }

    bool QueuesInterruptsAfterGpuWork() const noexcept override {
        return mQueue.QueuesInterruptsAfterGpuWork();
    }

    bool SubmitInterruptAfterGpuWork(Sm3dlPicaInterruptId interrupt,
                                     std::string* error = nullptr) override {
        return mQueue.SubmitInterruptAfterGpuWork(interrupt, error);
    }

    bool SubmitDisplayTransfer(const Sm3dlPicaDisplayTransfer& transfer, bool* deferredToGpu,
                               std::string* error = nullptr,
                               bool* cpuCopySuppressed = nullptr) override;

    bool SubmitMemoryFill(const Sm3dlPicaMemoryFillCommand& command, bool* deferredToGpu,
                          std::string* error = nullptr) override;

    void BeginCommandListBatch() override;
    void EndCommandListBatch() override {
        FinalizeAlignedSubtitleDraws();
        mQueue.EndCommandListBatch();
    }
    void SetNextRawCopyPreObserved(bool preObserved) noexcept override {
        mQueue.SetNextRawCopyPreObserved(preObserved);
    }

  private:
    struct CachedProjection {
        uint64_t ProgramIdentity = 0;
        uint64_t SwizzleIdentity = 0;
        uint32_t ProgramWordCount = 0;
        uint32_t SwizzleWordCount = 0;
        uint8_t PositionReg = 0;
        CtrProjectionRows Rows{};
    };

    using PositionRegInfo = CtrWidescreenMeasureDetail::PositionRegInfo;

    static inline float Float24(uint32_t raw) noexcept {
        const uint32_t body = raw & 0x7FFFFFU;
        if (body == 0U) return 0.0F;
        const uint32_t sign = (raw & 0x800000U) << 8U;
        return std::bit_cast<float>(sign | ((body << 7U) + 0x20000000U));
    }

    static inline bool IsFiniteBits(const float& v) noexcept {
        return CtrWidescreenMeasureDetail::IsFiniteBits(v);
    }

    static PositionRegInfo FindPositionOutput(const std::array<uint32_t, 0x300>& registers) noexcept {
        PositionRegInfo result;
        uint32_t mask = registers[0x2BDU] & 0xFFFFU;
        unsigned mapIndex = 0U;
        while (mask != 0U && mapIndex < 7U) {
            const unsigned reg = static_cast<unsigned>(std::countr_zero(mask));
            mask &= mask - 1U;
            const uint32_t map = registers[0x050U + mapIndex++];
            if ((map & 0x1F1F1F1FU) == 0x03020100U) {
                result.Register = static_cast<uint8_t>(reg);
                result.Found = true;
                return result;
            }
            bool any = false;
            for (unsigned c = 0U; c < 4U; ++c) {
                const uint32_t semantic = (map >> (c * 8U)) & 0x1FU;
                if (semantic < 4U) {
                    result.Component[semantic] = static_cast<uint8_t>(c);
                    any = true;
                }
            }
            if (any) {
                result.Register = static_cast<uint8_t>(reg);
                result.Found = true;
                return result;
            }
        }
        return result;
    }

    static PositionRegInfo FindColorOutput(const std::array<uint32_t, 0x300>& registers) noexcept {
        PositionRegInfo result;
        uint32_t mask = registers[0x2BDU] & 0xFFFFU;
        unsigned mapIndex = 0U;
        while (mask != 0U && mapIndex < 7U) {
            const unsigned reg = static_cast<unsigned>(std::countr_zero(mask));
            mask &= mask - 1U;
            const uint32_t map = registers[0x050U + mapIndex++];
            bool any = false;
            for (unsigned c = 0U; c < 4U; ++c) {
                const uint32_t semantic = (map >> (c * 8U)) & 0x1FU;
                if (semantic >= 8U && semantic < 12U) {
                    result.Component[semantic - 8U] = static_cast<uint8_t>(c);
                    any = true;
                }
            }
            if (any) {
                result.Register = static_cast<uint8_t>(reg);
                result.Found = true;
                return result;
            }
        }
        return result;
    }

    static uint64_t HashWords(const uint32_t* words, size_t count) noexcept {
        uint64_t h = 1469598103934665603ULL;
        for (size_t i = 0U; i < count; ++i) {
            h ^= words[i];
            h *= 1099511628211ULL;
        }
        return h | 1ULL;
    }

    const CtrProjectionRows& LookupProjectionRows(const Sm3dlPicaShaderState& shader,
                                                  uint8_t positionReg);

    void ReleaseWithheldUpperTransfer(std::string* error);

    bool EnsureScratchDecoded(const std::array<uint32_t, 0x300>& registers,
                              bool indexed,
                              const Sm3dlPicaRegisterFile* pagedRegisters);

    bool EnsureScratchGroupsDecoded(uint8_t requiredGroups,
                                    const std::array<uint32_t, 0x300>& registers,
                                    bool indexed,
                                    const Sm3dlPicaRegisterFile* pagedRegisters);

    // Measures clip-space NDC bounds [outMinX, outMaxX] and [outMinY, outMaxY]
    // for a draw (decoding only vertex input + shader interface groups so
    // dropped lower-screen draws skip fragment/texture/viewport/scissor decode).
    bool MeasureDrawNdcBounds(const std::array<uint32_t, 0x300>& registers,
                              const Sm3dlPicaShaderState& shader,
                              const std::array<std::array<float, 4>, 96>& floatUniforms,
                              const std::array<std::array<float, 4>, 16>& defaultAttrs,
                              bool indexed,
                              const Sm3dlPicaRegisterFile* pagedRegisters,
                              const PositionRegInfo& posInfo,
                              float& outMinX, float& outMaxX,
                              float& outMinY, float& outMaxY,
                              bool* outConstantW = nullptr,
                              bool requireConstantW = false);

    // The NDC position of each vertex of a small draw, in draw order.
    bool MeasureDrawNdcPoints(const std::array<uint32_t, 0x300>& registers,
                              const Sm3dlPicaShaderState& shader,
                              const std::array<std::array<float, 4>, 96>& floatUniforms,
                              const std::array<std::array<float, 4>, 16>& defaultAttrs,
                              bool indexed,
                              const Sm3dlPicaRegisterFile* pagedRegisters,
                              const PositionRegInfo& posInfo,
                              std::vector<std::array<float, 2>>& points);

    bool MeasureDrawVertexColor(const std::array<uint32_t, 0x300>& registers,
                                const Sm3dlPicaShaderState& shader,
                                const std::array<std::array<float, 4>, 96>& floatUniforms,
                                const std::array<std::array<float, 4>, 16>& defaultAttrs,
                                bool indexed,
                                const Sm3dlPicaRegisterFile* pagedRegisters,
                                std::array<float, 4>& outColor);

    [[nodiscard]] static std::array<float, 4> EvaluateDimOverlayTevColor(
        const std::array<uint32_t, 0x300>& registers,
        const std::array<float, 4>& vertexColor) noexcept;

    [[nodiscard]] float EstimateDimOverlayOpacity(
        const std::array<uint32_t, 0x300>& registers,
        const Sm3dlPicaShaderState& shader,
        const std::array<std::array<float, 4>, 96>& floatUniforms,
        const std::array<std::array<float, 4>, 16>& defaultAttrs,
        bool indexed,
        const Sm3dlPicaRegisterFile* pagedRegisters);

    [[nodiscard]] bool IsDarkBlackoutOverlayColor(
        const std::array<uint32_t, 0x300>& registers,
        const Sm3dlPicaShaderState& shader,
        const std::array<std::array<float, 4>, 96>& floatUniforms,
        const std::array<std::array<float, 4>, 16>& defaultAttrs,
        bool indexed,
        const Sm3dlPicaRegisterFile* pagedRegisters);

    static constexpr float kLowerDimOverlayMinAlpha = 0.20F;

    void PushLowerProbeQuad(uint8_t probe, float left, float top, float right, float bottom) noexcept {
        if (mCurrentLowerProbeQuadCount >= mCurrentLowerProbeQuads.size()) {
            return;
        }
        const uint64_t packed = CtrTitleProfile::PackLowerProbeQuad({probe, left, top, right, bottom});
        for (uint8_t i = 0U; i < mCurrentLowerProbeQuadCount; ++i) {
            if (mCurrentLowerProbeQuads[i] == packed) {
                return;
            }
        }
        mCurrentLowerProbeQuads[mCurrentLowerProbeQuadCount++] = packed;
    }

    // Notes the sprites of a measured, textured lower-screen draw that a
    // draw probe asks for. [left..right, top..bottom] are the draw's bounds
    // in lower-screen pixels.
    void RecordLowerDrawProbes(const std::array<uint32_t, 0x300>& registers,
                               const Sm3dlPicaShaderState& shader,
                               const std::array<std::array<float, 4>, 96>& floatUniforms,
                               const std::array<std::array<float, 4>, 16>& defaultAttrs,
                               bool indexed,
                               const Sm3dlPicaRegisterFile* pagedRegisters,
                               const PositionRegInfo& posInfo,
                               float left, float top, float right, float bottom,
                               float vpHalfW, float vpHalfH, int32_t vpCornerX, int32_t vpCornerY);

    // Measures presented screen bounds [outLeft, outRight] in 0..400 and
    // [outTop, outBottom] in 0..240 upper-screen pixels for a 2D draw.
    bool MeasureOrthoScreenBounds(const std::array<uint32_t, 0x300>& registers,
                                  const Sm3dlPicaShaderState& shader,
                                  const std::array<std::array<float, 4>, 96>& floatUniforms,
                                  const std::array<std::array<float, 4>, 16>& defaultAttrs,
                                  bool indexed,
                                  const Sm3dlPicaRegisterFile* pagedRegisters,
                                  const PositionRegInfo& posInfo,
                                  float& outLeft, float& outRight,
                                  float& outTop, float& outBottom,
                                  bool* outConstantW = nullptr,
                                  bool requireConstantW = false);

    // Returns true if the draw should be forwarded to mQueue, false if dropped.
    bool PrepareDraw(const std::array<uint32_t, 0x300>& registers,
                     const Sm3dlPicaShaderState& shader,
                     const std::array<std::array<float, 4>, 96>& floatUniforms,
                     const std::array<std::array<float, 4>, 16>& defaultAttrs,
                     bool indexed,
                     const Sm3dlPicaRegisterFile* pagedRegisters,
                     std::string* error);

    enum class UpperHudMatchOutcome : uint8_t {
        NoMatch = 0,
        Relocate = 1,
        Drop = 2,
        StretchWide = 3,
    };

    struct UpperHudMatch {
        UpperHudMatchOutcome Outcome = UpperHudMatchOutcome::NoMatch;
        const CtrTitleProfile::UpperHudRegion* Region = nullptr;
        float NudgeX = 0.0F;
        float NudgeY = 0.0F;
        bool FromHideHud = false;
    };

    static constexpr bool EvaluateDialogReaction(HudDialogReaction reaction,
                                                 float dialogNudgeX, float dialogNudgeY,
                                                 bool topDialog, bool bottomDialog,
                                                 float& outNudgeX, float& outNudgeY) noexcept {
        outNudgeX = 0.0F;
        outNudgeY = 0.0F;
        switch (reaction) {
        case HudDialogReaction::None:
            return true;
        case HudDialogReaction::HideOnTopDialog:
            return !topDialog;
        case HudDialogReaction::HideOnBottomDialog:
            return !bottomDialog;
        case HudDialogReaction::HideOnAnyDialog:
            return !topDialog && !bottomDialog;
        case HudDialogReaction::NudgeOnTopDialog:
            if (topDialog) {
                outNudgeX = dialogNudgeX;
                outNudgeY = dialogNudgeY;
            }
            return true;
        case HudDialogReaction::NudgeOnBottomDialog:
            if (bottomDialog) {
                outNudgeX = dialogNudgeX;
                outNudgeY = dialogNudgeY;
            }
            return true;
        }
        return true;
    }

    [[nodiscard]] static bool IsAdditiveBlendQuad(
        const std::array<uint32_t, 0x300>& registers) noexcept {
        // PICA 0x100 bit 8 = alpha blend enabled; 0x101 bits 20..23 = dst RGB
        // blend factor (1 = One = additive glow/bloom/sparkle VFX).
        const bool blendEnabled = (registers[0x100U] & 0x100U) != 0U;
        const uint32_t dstRgb = (registers[0x101U] >> 20U) & 0xFU;
        return blendEnabled && dstRgb == 1U;
    }

    [[nodiscard]] static bool IsAlphaBlendedDimQuad(
        const std::array<uint32_t, 0x300>& registers) noexcept {
        // PICA 0x100 bit 8 = alpha blend enabled (vs logic op);
        // 0x101 bits 20..23 = dst RGB blend factor (0 = Zero = opaque overwrite,
        // 1 = One = additive glow/bloom, 8/9 = DstAlpha/OneMinusDstAlpha post-FX,
        // never a dark dim scrim).
        const bool blendEnabled = (registers[0x100U] & 0x100U) != 0U;
        const uint32_t dstRgb = (registers[0x101U] >> 20U) & 0xFU;
        return blendEnabled && dstRgb != 0U && dstRgb != 1U && dstRgb != 8U && dstRgb != 9U;
    }

    [[nodiscard]] static bool WritesAllRgbChannels(
        const std::array<uint32_t, 0x300>& registers) noexcept {
        // PICA 0x107 bits 8..10 = R/G/B color write mask (bit 11 = Alpha only).
        // Alpha-only clears/masks (0x0800) and partial channel masks never cover RGB.
        return (registers[0x107U] & 0x0700U) == 0x0700U;
    }

    [[nodiscard]] static bool HasStencilTestEnabled(
        const std::array<uint32_t, 0x300>& registers) noexcept {
        // PICA 0x105 bit 0 = stencil test enabled (shadow volume, volumetric fog,
        // or stencil mask pass rather than a full-screen cover).
        return (registers[0x105U] & 0x0001U) != 0U;
    }

    [[nodiscard]] static bool IsStandardFragmentOperation(
        const std::array<uint32_t, 0x300>& registers) noexcept {
        // PICA 0x100 bits 0..1 = fragment operation mode (0 = Standard, 1 = Gas, 3 = Shadow).
        return (registers[0x100U] & 0x0003U) == 0U;
    }

    [[nodiscard]] static bool IsAlphaTestTrivial(
        const std::array<uint32_t, 0x300>& registers) noexcept {
        // PICA 0x104 bit 0 = alpha test enable; bits 4..6 = compare (1 = Always).
        const uint32_t alphaTest = registers[0x104U];
        return (alphaTest & 0x0001U) == 0U || ((alphaTest >> 4U) & 7U) == 1U;
    }

    [[nodiscard]] static bool IsAlphaTestNever(
        const std::array<uint32_t, 0x300>& registers) noexcept {
        const uint32_t alphaTest = registers[0x104U];
        return (alphaTest & 0x0001U) != 0U && ((alphaTest >> 4U) & 7U) == 0U;
    }

    [[nodiscard]] static bool IsNonBlendedOpaqueColorCover(
        const std::array<uint32_t, 0x300>& registers) noexcept {
        // Non-blended PICA output-merger draw (0x100 bit 8 = 0, mode = Standard)
        // that unconditionally overwrites all 3 RGB channels without stencil or
        // fragment-discarding alpha tests. LogicOp (0x102 bits 0..3) must be
        // Clear (0) or Copy (3); NoOp/Invert/And/Or/Xor/Set never form a solid cover.
        if (!IsStandardFragmentOperation(registers) ||
            (registers[0x100U] & 0x0100U) != 0U ||
            !WritesAllRgbChannels(registers) ||
            HasStencilTestEnabled(registers) ||
            !IsAlphaTestTrivial(registers)) {
            return false;
        }
        const uint32_t logicOp = registers[0x102U] & 0x0FU;
        return logicOp == 0U || logicOp == 3U;
    }

    [[nodiscard]] bool CoversFullUpperScissor(
        const std::array<uint32_t, 0x300>& registers) const noexcept {
        // PICA 0x065 bits 0..1: 0 = Disabled, 1 = Exclude, 3 = Include.
        // PICA 0x066: X1 (bits 0..9), Y1 (bits 16..25); 0x067: X2, Y2 (inclusive).
        const uint32_t mode = registers[0x065U] & 3U;
        if (mode == 0U) {
            return true;
        }
        const int32_t x1 = static_cast<int32_t>(registers[0x066U] & 0x3FFU);
        const int32_t y1 = static_cast<int32_t>((registers[0x066U] >> 16U) & 0x3FFU);
        const int32_t x2 = static_cast<int32_t>(registers[0x067U] & 0x3FFU);
        const int32_t y2 = static_cast<int32_t>((registers[0x067U] >> 16U) & 0x3FFU);
        const int32_t activeX = static_cast<int32_t>(std::lround(kCtrUpperScreenHeight * mCurrentUpperXScale));
        const int32_t activeY = static_cast<int32_t>(kCtrUpperScreenWidth);
        if (mode == 3U) { // Include
            return x1 <= mUpperBaseCornerX + 6 &&
                   y1 <= mUpperBaseCornerY + 6 &&
                   x2 + 1 >= mUpperBaseCornerX + activeX - 6 &&
                   y2 + 1 >= mUpperBaseCornerY + activeY - 6;
        }
        if (mode == 1U) { // Exclude
            return x2 < x1 || y2 < y1 ||
                   x2 < mUpperBaseCornerX || x1 >= mUpperBaseCornerX + activeX ||
                   y2 < mUpperBaseCornerY || y1 >= mUpperBaseCornerY + activeY;
        }
        return false;
    }

    struct Upper3dSceneProjection {
        uint8_t FirstRow = 0U;
        std::array<std::array<float, 4>, 4> Rows{};
    };

    [[nodiscard]] static bool MatchesUpper3dProjection(
        const Upper3dSceneProjection& entry, uint8_t firstRow,
        const std::array<std::array<float, 4>, 96>& floatUniforms) noexcept {
        if (entry.FirstRow != firstRow) {
            return false;
        }
        for (size_t r = 0U; r < 4U; ++r) {
            const auto& actual = floatUniforms[firstRow + r];
            const auto& expected = entry.Rows[r];
            for (size_t c = 0U; c < 4U; ++c) {
                const float tol = 1.0e-3F * std::max(1.0F, std::fabs(expected[c]));
                if (std::fabs(actual[c] - expected[c]) > tol) {
                    return false;
                }
            }
        }
        return true;
    }

    void RecordUpper3dSceneProjection(
        uint8_t firstRow,
        const std::array<std::array<float, 4>, 96>& floatUniforms) noexcept;

    [[nodiscard]] bool IsUpper3dSceneProjection(
        uint8_t firstRow,
        const std::array<std::array<float, 4>, 96>& floatUniforms) const noexcept {
        if (static_cast<size_t>(firstRow) + 3U >= floatUniforms.size()) {
            return false;
        }
        for (uint8_t i = 0U; i < mCurrentUpper3dProjectionCount; ++i) {
            if (MatchesUpper3dProjection(mCurrentUpper3dProjections[i], firstRow, floatUniforms)) {
                return true;
            }
        }
        for (uint8_t i = 0U; i < mPrevUpper3dProjectionCount; ++i) {
            if (MatchesUpper3dProjection(mPrevUpper3dProjections[i], firstRow, floatUniforms)) {
                return true;
            }
        }
        return false;
    }

    void NoteUpperPassOverlayBounds(const std::array<uint32_t, 0x300>& registers,
                                    float left, float right, float top, float bottom,
                                    bool isDepthlessColorOverlay) noexcept;

    void RecordUpperDrawProbes(const std::array<uint32_t, 0x300>& registers,
                               float left, float right, float top, float bottom,
                               bool isDepthlessColorOverlay) noexcept;

    void TryApplyLowerPopupTransform(const std::array<uint32_t, 0x300>& registers,
                                     bool indexed,
                                     const Sm3dlPicaRegisterFile* pagedRegisters,
                                     float left, float top, float right, float bottom,
                                     float vpHalfW, float vpHalfH,
                                     int32_t vpCornerX, int32_t vpCornerY,
                                     bool inCompose) noexcept;

    [[nodiscard]] UpperHudMatch MatchUpperHudRegion(
        const std::array<uint32_t, 0x300>& registers,
        float left, float right, float top, float bottom,
        bool isDepthlessColorOverlay) const noexcept;

    void ApplyUpperHudRelocation(const CtrTitleProfile::UpperHudRegion& r,
                                 uint8_t projWideRow,
                                 bool isPerspective,
                                 float nudgeX = 0.0F,
                                 float nudgeY = 0.0F) noexcept;

    [[nodiscard]] bool SubtitleComposeAllowed() const noexcept {
        return mLowerSubtitleComposeExplicit.load(std::memory_order_relaxed)
                   ? mLowerSubtitleComposeEnabled.load(std::memory_order_relaxed)
                   : (mLowerHudRegionCount == 0U ||
                      mLowerHudComposeEnabled.load(std::memory_order_relaxed));
    }

    [[nodiscard]] const CtrTitleProfile::LowerScreenAutoModeRule* ActiveSubtitleStripRule() const noexcept {
        const int active = mActiveAutoModeIndex.load(std::memory_order_relaxed);
        if (active < 0 || active >= static_cast<int>(mLowerAutoModeRuleCount)) {
            return nullptr;
        }
        const auto& rule = mLowerAutoModeRules[static_cast<size_t>(active)];
        if (rule.Action != LowerScreenAutoAction::SubtitleStrip || !rule.SubtitleSpec.Valid()) {
            return nullptr;
        }
        return &rule;
    }

    enum class UpperModalPanelOutcome : uint8_t {
        NoMatch = 0,
        Relocated = 1,
        Drop = 2,
    };

    UpperModalPanelOutcome TryApplyUpperModalPanelTransform(
        const std::array<uint32_t, 0x300>& registers,
        bool indexed,
        const Sm3dlPicaRegisterFile* pagedRegisters,
        float left, float right, float top, float bottom,
        uint8_t projWideRow, bool isPerspective) noexcept;

    bool TryApplyUpperDialogTransform(const std::array<uint32_t, 0x300>& registers,
                                      bool indexed,
                                      const Sm3dlPicaRegisterFile* pagedRegisters,
                                      float left, float right, float top, float bottom,
                                      uint8_t projWideRow, bool isPerspective) noexcept;

    [[nodiscard]] bool IsUpperDimModalActive() const noexcept {
        // Only scale gameplay centred confirmation modals over a live 3D scene
        // (never 2D menus such as File Select, or screens with an active
        // upper/lower dialogue banner unless a dim scrim was drawn on top of
        // an already-drawn dialogue, such as native Pause over dialogue).
        const bool hasUpper3d =
            mCurrentUpper3dSceneSeen || mUpper3dSceneActive.load(std::memory_order_relaxed);
        if (!hasUpper3d) {
            return false;
        }
        const bool postDialogDim = mUpperPostDialogDimScrimSeenThisPass;
        if (mUpperPostDialogDimScrimActive.load(std::memory_order_relaxed) &&
            !mUpperDimScrimSeenThisPass) {
            return false;
        }
        const bool upperBandDialog =
            mUpperBandDialogSeenThisPass || mUpperBandDialogActive.load(std::memory_order_relaxed);
        if (upperBandDialog && !postDialogDim) {
            return false;
        }
        const bool dimScrim =
            mUpperDimScrimSeenThisPass || mUpperPauseDimActive.load(std::memory_order_relaxed);
        const bool centerModal =
            mUpperCenterModalSeenThisPass ||
            mUpperCenterModalActive.load(std::memory_order_relaxed) ||
            postDialogDim;
        return dimScrim && centerModal;
    }

    bool TryApplyUpperDimModalTransform(const std::array<uint32_t, 0x300>& registers,
                                        bool indexed,
                                        const Sm3dlPicaRegisterFile* pagedRegisters,
                                        float left, float right, float top, float bottom,
                                        uint8_t projWideRow, bool isPerspective) noexcept;

    [[nodiscard]] float EffectiveLowerTargetX(const CtrTitleProfile::LowerHudRegion& r) const noexcept {
        if (r.FollowRegionLeftIndex >= 0 &&
            static_cast<uint8_t>(r.FollowRegionLeftIndex) < mLowerHudRegionCount) {
            const uint8_t fi = static_cast<uint8_t>(r.FollowRegionLeftIndex);
            const auto& followed = mLowerHudRegions[fi];
            if (&followed != &r && followed.FollowRegionLeftIndex < 0) {
                const uint8_t fbit = static_cast<uint8_t>(1U << fi);
                float srcLeft = 0.0F;
                bool hasLeft = false;
                if ((mCurrentLowerRegionLeftValid & fbit) != 0U) {
                    srcLeft = mCurrentLowerRegionLeft[fi];
                    hasLeft = true;
                } else if ((mLastLowerRegionLeftValid & fbit) != 0U) {
                    srcLeft = mLastLowerRegionLeft[fi];
                    hasLeft = true;
                }
                if (hasLeft) {
                    const float followedTargetX = EffectiveLowerTargetX(followed);
                    const float followedDstLeft =
                        followed.AnchorToMeasuredLeft
                            ? followedTargetX
                            : (followedTargetX + (srcLeft - followed.AnchorX) * followed.Scale);
                    return followedDstLeft - r.FollowRegionGap;
                }
            }
        }
        if (r.AlignXWhenRegionMask == 0U) {
            return r.TargetX;
        }
        const uint8_t activeMask =
            static_cast<uint8_t>(mCurrentLowerMatchedHudMask |
                                 mLastMatchedLowerHudMask.load(std::memory_order_relaxed));
        return (activeMask & r.AlignXWhenRegionMask) == 0U ? r.AbsentTargetX : r.TargetX;
    }

    [[nodiscard]] float EffectiveLowerTargetY(const CtrTitleProfile::LowerHudRegion& r) const noexcept {
        if (r.AlignWhenGroupAbsent == 0U) {
            return r.TargetY;
        }
        uint8_t groupMask = 0U;
        for (uint8_t i = 0U; i < mLowerHudRegionCount; ++i) {
            if (mLowerHudRegions[i].YieldGroup == r.AlignWhenGroupAbsent) {
                groupMask |= static_cast<uint8_t>(1U << i);
            }
        }
        if (groupMask == 0U) {
            return r.TargetY;
        }
        const uint8_t activeMask =
            static_cast<uint8_t>(mCurrentLowerMatchedHudMask |
                                 mLastMatchedLowerHudMask.load(std::memory_order_relaxed));
        return (activeMask & groupMask) == 0U ? r.AbsentTargetY : r.TargetY;
    }

    // Records overlap between a non-fullscreen upper-screen 2D UI draw and any
    // lifted LowerHudRegion configured with YieldToUpperUi (propagating across
    // non-zero YieldGroup peers atomically).
    void NoteUpperUiBounds(float left, float right, float top, float bottom,
                           float upperWideSide = 0.0F) noexcept;

    void UpdateLowerClassifiers(uint32_t draws, uint8_t matchedHudMask,
                                uint8_t autoProbeHits, uint8_t quickTapProbeHits) noexcept;

    void StageHudViewportLinear(const Sm3dlPicaViewportState& expectedViewport,
                                const std::array<float, 4>& vpAt1,
                                const std::array<float, 4>& vpAt075,
                                bool hideable) noexcept;

    struct PendingAlignedSubtitleDraw {
        uint64_t SubmissionId = 0U;
        uint8_t RuleIndex = 0U;
        int32_t LowerVpCornerX = 0;
        int32_t LowerBaseCornerX = 0;
        int32_t UpperBaseCornerX = 0;
        float UpperXScale = 1.0F;
        float Scale = 1.0F;
        float AnchorX = 0.0F;
        float TargetX = 0.0F;
        float TargetY = 0.0F;
        float AppliedAnchorY = 0.0F;
        Sm3dlPicaViewportState GuestViewport{};
        Sm3dlPicaScissorState GuestClip{};
    };

    void BackpatchAlignedSubtitleDraws(uint8_t ruleIndex, float finalAnchorY) noexcept;
    void FinalizeAlignedSubtitleDraws() noexcept;

    template <typename RawSubmitFn>
    bool ForwardDrawToQueue(RawSubmitFn&& rawSubmit, std::string* error) {
        bool pushedTag = false;
        const uint64_t ordinal = mSubmittedDrawOrdinal;
        if (mStagedHudViewportTag.has_value()) {
            std::lock_guard guard(mHudTagMutex);
            if (mPendingHudTags.size() >= 1024U) {
                mPendingHudTags.pop_front();
            }
            CtrHudViewportTag tag = *mStagedHudViewportTag;
            tag.Epoch = mHudTagEpoch.load(std::memory_order_relaxed);
            tag.DrawOrdinal = ordinal;
            mPendingHudTags.push_back(tag);
            pushedTag = true;
        }
        mStagedHudViewportTag.reset();
        const std::optional<PendingAlignedSubtitleDraw> stagedAlignedSub = mStagedAlignedSubtitleDraw;
        mStagedAlignedSubtitleDraw.reset();
        mDecodedTracker.ApplyForNextSubmit(mQueue);
        if (!rawSubmit(error)) {
            if (pushedTag) {
                std::lock_guard guard(mHudTagMutex);
                if (!mPendingHudTags.empty() && mPendingHudTags.back().DrawOrdinal == ordinal) {
                    mPendingHudTags.pop_back();
                }
            }
            return false;
        }
        if (stagedAlignedSub.has_value()) {
            PendingAlignedSubtitleDraw entry = *stagedAlignedSub;
            entry.SubmissionId = mQueue.LastSubmittedDrawId();
            mPendingAlignedSubtitleDraws.push_back(entry);
            if (entry.AppliedAnchorY > 0.0F) {
                BackpatchAlignedSubtitleDraws(entry.RuleIndex, entry.AppliedAnchorY);
            }
        }
        ++mSubmittedDrawOrdinal;
        return true;
    }

    void EmitUiDrawDump(const std::array<uint32_t, 0x300>& registers,
                        const char* pass, const char* action, int32_t ruleIdx,
                        float left, float top, float right, float bottom,
                        bool hasDst = false, float dstLeft = 0.0F, float dstTop = 0.0F,
                        float dstRight = 0.0F, float dstBottom = 0.0F,
                        float wideSide = 0.0F, bool wideStretch = false) noexcept;

    void ClearMeasureMemo() noexcept;

    Sm3dlNativePicaSubmissionQueue& mQueue;
    const Sm3dlPicaPhysicalMemoryView& mMemory;
    float mWideFactor = 1.0F;
    CtrWidescreenFilterStats mStats{};
    std::vector<CachedProjection> mProjectionCache;
    size_t mLastProjectionIndex = 0U;
    size_t mProjectionCacheNext = 0U;
    CtrWidescreenMeasureDetail::DecodedStateTracker<Sm3dlPicaDecodedDrawState> mDecodedTracker{};
    std::unique_ptr<CtrWidescreenMeasureDetail::NdcBoundsMemoCache> mMeasureMemo;
    uint64_t mMemoFrameCounter = 0U;
    std::array<uint32_t, 0x300> mScratchRegisters{};
    std::array<std::array<float, 4>, 96> mScratchFloatUniforms{};
    std::array<CtrTitleProfile::LowerHudRegion, CtrTitleProfile::kMaxLowerHudRegions> mLowerHudRegions{};
    uint8_t mLowerHudRegionCount = 0U;
    uint32_t mLowerHudMinLowerDraws = 0U;
    bool mLowerHudRequiresUpper3dScene = false;
    bool mLowerHudSuppressOnFullscreenFade = true;
    bool mLowerHudSuppressOnLowerDimOverlay = false;
    bool mCurrentLowerDimOverlaySeen = false;
    bool mLastLowerDimOverlaySeen = false;
    bool mWidenDepthTestedOrthoDraws = false;
    bool mAllowPassthroughUpper2d = false;
    bool mStretchDepthTestedOrthoDraws = false;
    uint16_t mLastUpperFramebufferHeight = static_cast<uint16_t>(kCtrUpperScreenWidth);
    float mUpperDimModalScale = 0.0F;
    std::atomic<bool> mLowerPopupTransformSuppressed{false};
    std::atomic<bool> mLowerHudSuppressed{false};
    std::array<CtrTitleProfile::LowerDrawProbe, CtrTitleProfile::kMaxLowerDrawProbes> mLowerDrawProbes{};
    uint8_t mLowerDrawProbeCount = 0U;
    std::array<uint64_t, CtrTitleProfile::kMaxLowerProbeQuads> mCurrentLowerProbeQuads{};
    uint8_t mCurrentLowerProbeQuadCount = 0U;
    std::array<std::atomic<uint64_t>, CtrTitleProfile::kMaxLowerProbeQuads> mLastLowerProbeQuads{};
    std::atomic<uint8_t> mLastLowerProbeQuadCount{0U};
    std::vector<std::array<float, 2>> mLowerProbePoints;
    static constexpr uint32_t kComposedLowerScratchColorPhys = 0x18600000U;
    std::atomic<bool> mLowerHudComposeEnabled{false};
    std::atomic<bool> mPreserveLowerScreenDuringCompose{false};
    std::array<CtrTitleProfile::UpperHudRegion, CtrTitleProfile::kMaxUpperHudRegions> mUpperHudRegions{};
    uint8_t mUpperHudRegionCount = 0U;
    std::array<CtrTitleProfile::UpperDrawProbe, CtrTitleProfile::kMaxUpperDrawProbes> mUpperDrawProbes{};
    uint8_t mUpperDrawProbeCount = 0U;
    uint8_t mCurrentUpperProbeMask = 0U;
    uint8_t mLastUpperProbeMask = 0U;
    CtrTitleProfile::LowerPopupTransform mLowerPopupTransform{};
    bool mCurrentLowerPopupActive = false;
    float mCurrentLowerPopupSrcLeft = 0.0F;
    float mCurrentLowerPopupSrcTop = 0.0F;
    float mCurrentLowerPopupSrcRight = 0.0F;
    float mCurrentLowerPopupSrcBottom = 0.0F;
    float mCurrentLowerPopupDstLeft = 0.0F;
    float mCurrentLowerPopupDstTop = 0.0F;
    float mCurrentLowerPopupDstRight = 0.0F;
    float mCurrentLowerPopupDstBottom = 0.0F;
    bool mLatchedLowerPopupAnchorValid = false;
    float mLatchedLowerPopupAnchorCx = 0.0F;
    float mLatchedLowerPopupAnchorCy = 0.0F;
    std::atomic<uint64_t> mLastLowerPopupSrcPacked{0U};
    std::atomic<uint64_t> mLastLowerPopupDstPacked{0U};
    std::atomic<uint8_t> mLowerHudAbsentFrames{255U};
    std::atomic<bool> mUpperHudRelocateEnabled{true};
    CtrTitleProfile::UpperDialogTransform mUpperDialogTransform{};
    CtrTitleProfile::UpperModalPanelTransform mUpperModalPanelTransform{};
    std::atomic<uint8_t> mActiveModalTab{0xFFU};
    std::atomic<bool> mLowerSubtitleComposeExplicit{false};
    std::atomic<bool> mLowerSubtitleComposeEnabled{true};
    std::atomic<bool> mHideHud{false};
    std::atomic<bool> mModalHideUpperHud{false};
    std::array<CtrTitleProfile::LowerScreenAutoModeRule, CtrTitleProfile::kMaxLowerAutoModeRules> mLowerAutoModeRules{};
    uint8_t mLowerAutoModeRuleCount = 0U;
    std::array<CtrTitleProfile::LowerQuickTapRule, CtrTitleProfile::kMaxLowerQuickTapRules> mLowerQuickTapRules{};
    uint8_t mLowerQuickTapRuleCount = 0U;
    std::atomic<float> mHudScale{1.0F};
    std::atomic<bool> mFilterSkipsRightEye{false};
    uint32_t mUpperTargetWidth = 240U;
    float mCurrentUpperXScale = 1.0F;
    float mLastUpperXScale = 1.0F;
    std::atomic<uint64_t> mWithheldUpperOutputRange{0U};
    void PublishWithheldUpperTransfer(
        const std::optional<Sm3dlPicaDisplayTransfer>& xfer) noexcept {
        if (!xfer.has_value()) {
            mWithheldUpperOutputRange.store(0U, std::memory_order_release);
            return;
        }
        const uint64_t rawBytes = Sm3dlPicaDisplayTransferOutputBytes(*xfer);
        const uint32_t clampedBytes =
            rawBytes > 0xFFFFFFFFULL ? 0xFFFFFFFFU : static_cast<uint32_t>(rawBytes);
        const uint64_t packed =
            (static_cast<uint64_t>(xfer->OutputAddress) << 32U) | static_cast<uint64_t>(clampedBytes);
        mWithheldUpperOutputRange.store(packed, std::memory_order_release);
    }
    bool mDebugLog = false;
    bool mDebugDumpThisPass = false;
    uint32_t mDebugDumpsRemaining = 6U;
    uint64_t mLowerTransferCount = 0U;
    uint32_t mUpperTransfersThisFrame = 0U;
    uint32_t mUpperTransfersPerFrame = 0U;
    [[nodiscard]] bool IsUpperFramebufferDims(uint32_t fbW, uint32_t fbH) const noexcept {
        const bool validW = (fbW == 240U || fbW == 256U) ||
                            (mUpperTargetWidth >= 480U && (fbW == 480U || fbW == 512U));
        return validW && (fbH == 400U || fbH == 416U);
    }

    [[nodiscard]] bool IsLowerFramebufferDims(uint32_t fbW, uint32_t fbH,
                                              float vpHeight, float vpHalfW) const noexcept {
        return ((fbW == 240U || fbW == 256U) && fbH == 320U) ||
               (IsUpperFramebufferDims(fbW, fbH) && vpHeight > 0.0F && vpHeight <= 322.0F &&
                (fbW < 480U || vpHalfW <= 122.0F));
    }

    int32_t mLowerBaseCornerX = 0;
    int32_t mLowerBaseCornerY = 0;
    int32_t mUpperBaseCornerX = 0;
    int32_t mUpperBaseCornerY = 0;
    std::optional<uint32_t> mLastUpperColorPhys;
    std::optional<uint32_t> mLowerPassColorPhys;
    bool mSawLowerPassToSameTarget = false;
    std::optional<Sm3dlPicaDisplayTransfer> mWithheldUpperTransfer;
    uint32_t mComposedColorPhys = 0U;
    bool mHeldFillActive = false;
    bool mComposingLowerPass = false;
    bool mComposedLowerScratchDrawn = false;
    bool mEmittedSubtitleScrimThisPass = false;
    float mSubtitleScrimFade = 0.0F;
    bool mSkippingRightEye = false;
    uint32_t mRightEyeSkipInputAddr = 0U;
    // Interleaved stereo right-eye detection: engines that draw both upper
    // eyes into separate colour targets before emitting either LCD transfer.
    struct TaintedRightEyeRange {
        uint32_t Begin = 0U;
        uint32_t End = 0U;
    };
    uint32_t mInterleavedRightEyeColorPhys = 0U;
    uint32_t mInterleavedRightEyeCandidatePhys = 0U;
    uint8_t mInterleavedRightEyeConfirmStreak = 0U;
    bool mInterleavedRightEyeUnsafe = false;
    std::array<TaintedRightEyeRange, 8> mTaintedRightEyeRanges{};
    uint8_t mTaintedRightEyeRangeCount = 0U;
    void AddTaintedRightEyeRange(uint32_t begin, uint32_t size) noexcept {
        if (begin == 0U || size == 0U) return;
        const uint64_t end64 = uint64_t{begin} + size;
        const uint32_t end = end64 > 0xFFFFFFFFULL ? 0xFFFFFFFFU : static_cast<uint32_t>(end64);
        for (uint8_t i = 0U; i < mTaintedRightEyeRangeCount; ++i) {
            if (mTaintedRightEyeRanges[i].Begin == begin && mTaintedRightEyeRanges[i].End == end) {
                return;
            }
        }
        if (mTaintedRightEyeRangeCount < mTaintedRightEyeRanges.size()) {
            mTaintedRightEyeRanges[mTaintedRightEyeRangeCount++] = {begin, end};
        }
    }
    void ClearTaintedRightEyeOverlapping(uint32_t begin, uint32_t size) noexcept {
        if (begin == 0U || size == 0U || mTaintedRightEyeRangeCount == 0U) return;
        const uint64_t end64 = uint64_t{begin} + size;
        const uint32_t end = end64 > 0xFFFFFFFFULL ? 0xFFFFFFFFU : static_cast<uint32_t>(end64);
        uint8_t kept = 0U;
        for (uint8_t i = 0U; i < mTaintedRightEyeRangeCount; ++i) {
            const auto& r = mTaintedRightEyeRanges[i];
            if (!(begin < r.End && r.Begin < end)) {
                mTaintedRightEyeRanges[kept++] = r;
            }
        }
        mTaintedRightEyeRangeCount = kept;
    }
    [[nodiscard]] bool OverlapsTaintedRightEye(uint32_t begin, uint32_t size) const noexcept {
        if (begin == 0U || size == 0U || mTaintedRightEyeRangeCount == 0U) return false;
        const uint64_t end64 = uint64_t{begin} + size;
        const uint32_t end = end64 > 0xFFFFFFFFULL ? 0xFFFFFFFFU : static_cast<uint32_t>(end64);
        for (uint8_t i = 0U; i < mTaintedRightEyeRangeCount; ++i) {
            const auto& r = mTaintedRightEyeRanges[i];
            if (begin < r.End && r.Begin < end) return true;
        }
        return false;
    }
    void DisarmInterleavedRightEyeSkip(bool markUnsafe) noexcept {
        mInterleavedRightEyeColorPhys = 0U;
        mInterleavedRightEyeCandidatePhys = 0U;
        mInterleavedRightEyeConfirmStreak = 0U;
        if (!markUnsafe) {
            mTaintedRightEyeRangeCount = 0U;
        } else {
            mInterleavedRightEyeUnsafe = true;
        }
    }
    bool mUpperWideOverlaySeenThisPass = false;
    bool mUpperBottomDialogSeenThisPass = false;
    bool mUpperTopDialogSeenThisPass = false;
    bool mUpperCenterDialogSeenThisPass = false;
    bool mUpperModalPanelSeenThisPass = false;
    uint8_t mUpperModalSuppressGracePasses = 0U;
    bool mUpperDimScrimSeenThisPass = false;
    bool mUpperPostDialogDimScrimSeenThisPass = false;
    bool mUpperFullscreenFadeCoverSeenThisPass = false;
    bool mUpperOpaqueFullscreenFadeSeenThisPass = false;
    bool mUpperSolidBlackoutSeenThisPass = false;
    float mUpperFadeAlphaThisPass = 0.0F;
    std::atomic<bool> mUpperFullscreenFadeActive{false};
    std::atomic<bool> mUpperOpaqueFullscreenFadeActive{false};
    std::atomic<bool> mUpperSolidBlackoutActive{false};
    std::atomic<float> mUpperFadeAlpha{0.0F};
    bool mUpperPauseMenuSeenThisPass = false;
    bool mUpperCenterModalSeenThisPass = false;
    bool mUpperBandDialogSeenThisPass = false;
    std::atomic<bool> mUpperBandDialogActive{false};
    bool mUpperDialogTransformHeldThisPass = false;
    bool mUpperDialogTransformHeldLastPass = false;
    uint8_t mUpperBottomDialogGracePasses = 0U;
    uint8_t mUpperTopDialogGracePasses = 0U;
    uint8_t mUpperCenterDialogGracePasses = 0U;
    // The lower screen fits (or is shown by) an AutoModal rule.
    std::atomic<bool> mLowerMenuShown{false};
    std::atomic<bool> mUpperWideOverlayActive{false};
    std::atomic<bool> mUpperBottomDialogActive{false};
    std::atomic<bool> mUpperTopDialogActive{false};
    std::atomic<bool> mUpperCenterDialogActive{false};
    std::atomic<bool> mUpperModalPanelActive{false};
    std::atomic<bool> mUpperDimScrimActive{false};
    std::atomic<bool> mUpperPostDialogDimScrimActive{false};
    std::atomic<bool> mUpperPauseDimActive{false};
    uint8_t mUpperPauseDimStreak = 0U;
    std::atomic<bool> mUpperCenterModalActive{false};
    void RecordOffscreenRttAddr(uint32_t phys) noexcept {
        if (phys == 0U) {
            return;
        }
        for (uint8_t i = 0U; i < mOffscreenRttAddrCount; ++i) {
            if (mOffscreenRttAddrsThisPass[i] == phys) {
                return;
            }
        }
        if (mOffscreenRttAddrCount < mOffscreenRttAddrsThisPass.size()) {
            mOffscreenRttAddrsThisPass[mOffscreenRttAddrCount++] = phys;
        }
    }

    [[nodiscard]] bool SamplesTrackedOffscreenRtt(
        const std::array<uint32_t, 0x300>& registers,
        uint32_t currentColorPhys) const noexcept {
        const uint32_t texEnable = registers[0x080U];
        constexpr std::array<uint16_t, 3> kTexAddrRegs{0x085U, 0x095U, 0x09DU};
        for (size_t u = 0U; u < kTexAddrRegs.size(); ++u) {
            if ((texEnable & (1U << u)) == 0U) {
                continue;
            }
            const uint32_t texPhys = (registers[kTexAddrRegs[u]] & 0x0FFFFFFFU) * 8U;
            if (texPhys == 0U) {
                continue;
            }
            if (currentColorPhys != 0U && texPhys == currentColorPhys) {
                return true;
            }
            for (uint8_t i = 0U; i < mOffscreenRttAddrCount; ++i) {
                if (mOffscreenRttAddrsThisPass[i] == texPhys) {
                    return true;
                }
            }
        }
        return false;
    }

    std::array<Upper3dSceneProjection, 8> mCurrentUpper3dProjections{};
    uint8_t mCurrentUpper3dProjectionCount = 0U;
    std::array<Upper3dSceneProjection, 8> mPrevUpper3dProjections{};
    uint8_t mPrevUpper3dProjectionCount = 0U;
    uint8_t mCurrentUpperUiOverlapMask = 0U;
    uint8_t mPrevUpperUiOverlapMask = 0U;
    uint8_t mComposedUpperUiOverlapMask = 0U;
    uint8_t mComposedUpperUiSustainedMask = 0U;
    std::atomic<uint64_t> mLastLowerTouchPacked{0U};
    uint32_t mCurrentLowerTexturedDraws = 0U;
    uint32_t mCurrentLowerNonBackdropDraws = 0U;
    uint8_t mCurrentLowerMatchedHudMask = 0U;
    uint8_t mCurrentLowerHudPresenceMask = 0U;
    std::array<float, CtrTitleProfile::kMaxLowerHudRegions> mCurrentLowerRegionLeft{};
    std::array<float, CtrTitleProfile::kMaxLowerHudRegions> mLastLowerRegionLeft{};
    uint8_t mCurrentLowerRegionLeftValid = 0U;
    uint8_t mLastLowerRegionLeftValid = 0U;
    uint8_t mCurrentAutoModeProbeHits = 0U;
    uint8_t mCurrentQuickTapProbeHits = 0U;
    uint8_t mCurrentSubtitleContentMask = 0U;
    std::array<float, CtrTitleProfile::kMaxLowerAutoModeRules> mCurrentSubtitleRawMinTop{};
    std::array<float, CtrTitleProfile::kMaxLowerAutoModeRules> mCurrentSubtitleRawMaxBottom{};
    std::array<float, CtrTitleProfile::kMaxLowerAutoModeRules> mSubtitleLastRawBottomY{};
    std::optional<PendingAlignedSubtitleDraw> mStagedAlignedSubtitleDraw;
    std::vector<PendingAlignedSubtitleDraw> mPendingAlignedSubtitleDraws;
    std::atomic<bool> mLowerAutoModalPending{false};
    std::atomic<bool> mLowerSubtitleStripPending{false};
    std::atomic<uint32_t> mLastLowerTexturedDraws{0U};
    std::atomic<uint32_t> mLastLowerNonBackdropDraws{0U};
    std::atomic<uint8_t> mLastMatchedLowerHudMask{0U};
    std::atomic<uint8_t> mLastLowerHudPresenceMask{0U};
    std::array<uint8_t, CtrTitleProfile::kMaxLowerAutoModeRules> mAutoModeEnterStreaks{};
    std::array<uint8_t, CtrTitleProfile::kMaxLowerAutoModeRules> mAutoModeExitStreaks{};
    std::array<uint8_t, CtrTitleProfile::kMaxLowerQuickTapRules> mQuickTapEnterStreaks{};
    std::array<uint8_t, CtrTitleProfile::kMaxLowerQuickTapRules> mQuickTapExitStreaks{};
    std::atomic<int> mActiveAutoModeIndex{-1};
    std::atomic<int> mActiveQuickTapIndex{-1};
    std::atomic<bool> mSubtitleStripHasContent{false};
    std::atomic<float> mSubtitleStripTopY{0.0F};
    std::atomic<float> mSubtitleStripBottomY{0.0F};
    std::atomic<bool> mLowerHasContent{false};
    std::atomic<bool> mSawNonEmptyLowerTransfer{false};
    std::atomic<bool> mSawUpper3dSceneDraw{false};
    std::atomic<bool> mUpper3dSceneActive{false};
    std::array<uint32_t, 16> mOffscreenRttAddrsThisPass{};
    uint8_t mOffscreenRttAddrCount = 0U;
    bool mCurrentUpper3dSceneSeen = false;
    bool mUpper3dSceneSeenThisPass = false;
    uint8_t mUpper3dSceneGracePasses = 0U;
    std::atomic<uint32_t> mEmptyLowerTransferStreak{0U};
    std::atomic<uint64_t> mHudTagEpoch{1U};
    uint64_t mSubmittedDrawOrdinal = 0U;
    std::optional<CtrHudViewportTag> mStagedHudViewportTag;
    mutable std::mutex mHudTagMutex;
    std::deque<CtrHudViewportTag> mPendingHudTags;
    UiDrawDumper mUiDrawDumper{};
    uint64_t mUiDumpFrame = 0U;
    uint32_t mUiDumpDrawIdx = 0U;
};

#endif // !defined(CTR_WIDESCREEN_FILTER_DETAIL_ONLY)

} // namespace Sm3dlNativeGame
