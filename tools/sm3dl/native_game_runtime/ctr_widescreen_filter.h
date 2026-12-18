#pragma once

// Generic 16:9 widescreen PICA packet filter for 3DS titles that keep a
// separate lower-screen presentation (non-SM3DL dual-screen titles).
//
// Sits between Sm3dlNativePicaFrontend and Sm3dlNativePicaSubmissionQueue:
//  - Upper-screen 3D perspective draws (240x400 viewport, perspective w row)
//    stretch over the widened 16:9 top target while shrinking the horizontal
//    clip axis (uniform row FirstRow + 1) by 1 / wideFactor so 3D geometry
//    keeps exact proportions and reveals more world on the left and right.
//  - Upper-screen 2D orthographic draws keep 1:1 native proportions on the
//    widened target: full-width fades/wipes stretch edge-to-edge, corner HUD
//    widgets anchor to the 16:9 left/right edge, and dialogue boxes / logos
//    stay centered.
//  - Lower-screen draws into a shared 240x400 target (viewport height <= 322)
//    scale linearly across the target so sub-rectangle display transfers blit
//    a clean 4:3 lower-screen display texture, while tracking whether the
//    lower screen currently has visible content (used to auto-hide boot menus).

#include "ctr_single_screen.h"
#include "ctr_title_profile.h"
#include "pica_vertex_program_cpu.h"
#include "sm3dl_native_pica_draw_state.h"
#include "sm3dl_native_pica_frontend.h"
#include "sm3dl_native_pica_submission.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

namespace Sm3dlNativeGame {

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
                        float wideFactor) noexcept
        : mQueue(queue), mMemory(memory), mWideFactor(wideFactor > 1.0F ? wideFactor : 1.0F) {
        mCurrentSubtitleMinTop.fill(kCtrUpperScreenHeight);
    }

    [[nodiscard]] float WidescreenFactor() const noexcept { return mWideFactor; }
    [[nodiscard]] const CtrWidescreenFilterStats& Stats() const noexcept { return mStats; }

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

    // Safe to call from the host thread every frame; latched on the guest
    // thread at each upper display transfer so a frame is never half-composed.
    void SetLowerHudComposeEnabled(bool enabled) noexcept {
        mLowerHudComposeEnabled.store(enabled, std::memory_order_relaxed);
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
        mCurrentSubtitleMinTop.fill(kCtrUpperScreenHeight);
        mCurrentSubtitleMaxBottom.fill(0.0F);
        mActiveAutoModeIndex.store(-1, std::memory_order_relaxed);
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

    [[nodiscard]] float HudScale() const noexcept {
        return mHudScale.load(std::memory_order_relaxed);
    }

    void SetFilterSkipsRightEye(bool enabled) noexcept {
        mFilterSkipsRightEye.store(enabled, std::memory_order_relaxed);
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

    void SetDebugLog(bool enabled) noexcept { mDebugLog = enabled; }

    // Clears transient per-frame and calibration state (e.g. on savestate load)
    // while keeping configured widescreen factor, LowerHudRegions,
    // UpperHudRegions, auto-mode rules, and HideHud intact.
    void Reset() noexcept {
        if (mHeldFillActive) {
            mQueue.DiscardHeldColorFill();
            mHeldFillActive = false;
        }
        mWithheldUpperTransfer.reset();
        mComposedColorPhys = 0U;
        mComposingLowerPass = false;
        mEmittedSubtitleScrimThisPass = false;
        mSubtitleScrimFade = 0.0F;
        mSkippingRightEye = false;
        mRightEyeSkipInputAddr = 0U;
        mUpperWideOverlaySeenThisPass = false;
        mUpperBottomDialogSeenThisPass = false;
        mUpperTopDialogSeenThisPass = false;
        mUpperModalPanelSeenThisPass = false;
        mUpperDimScrimSeenThisPass = false;
        mUpperPauseMenuSeenThisPass = false;
        mUpperBottomDialogActive.store(false, std::memory_order_relaxed);
        mUpperTopDialogActive.store(false, std::memory_order_relaxed);
        mUpperModalPanelActive.store(false, std::memory_order_relaxed);
        mUpperPauseDimActive.store(false, std::memory_order_relaxed);
        mCurrentUpperUiOverlapMask = 0U;
        mComposedUpperUiOverlapMask = 0U;
        mUpperTransfersThisFrame = 0U;
        mUpperTransfersPerFrame = 0U;
        mLowerBaseCornerX = 0;
        mLowerBaseCornerY = 0;
        mLastUpperColorPhys.reset();
        mLowerPassColorPhys.reset();
        mSawLowerPassToSameTarget = false;
        mCurrentLowerTexturedDraws = 0U;
        mCurrentLowerNonBackdropDraws = 0U;
        mCurrentLowerMatchedHudMask = 0U;
        mCurrentAutoModeProbeHits = 0U;
        mCurrentQuickTapProbeHits = 0U;
        mCurrentSubtitleContentMask = 0U;
        mCurrentSubtitleMinTop.fill(kCtrUpperScreenHeight);
        mCurrentSubtitleMaxBottom.fill(0.0F);
        mLastLowerTexturedDraws.store(0U, std::memory_order_relaxed);
        mLastLowerNonBackdropDraws.store(0U, std::memory_order_relaxed);
        mLastMatchedLowerHudMask.store(0U, std::memory_order_relaxed);
        mAutoModeEnterStreaks = {};
        mAutoModeExitStreaks = {};
        mQuickTapEnterStreaks = {};
        mQuickTapExitStreaks = {};
        mActiveAutoModeIndex.store(-1, std::memory_order_relaxed);
        mActiveQuickTapIndex.store(-1, std::memory_order_relaxed);
        mSubtitleStripHasContent.store(false, std::memory_order_relaxed);
        mSubtitleStripTopY.store(0.0F, std::memory_order_relaxed);
        mSubtitleStripBottomY.store(0.0F, std::memory_order_relaxed);
        mLowerHasContent.store(false, std::memory_order_relaxed);
        mSawNonEmptyLowerTransfer.store(false, std::memory_order_relaxed);
        mSawUpper3dSceneDraw.store(false, std::memory_order_relaxed);
        mUpper3dSceneActive.store(false, std::memory_order_relaxed);
        mCurrentUpper3dSceneSeen = false;
        mEmptyLowerTransferStreak.store(0U, std::memory_order_relaxed);
        {
            std::lock_guard guard(mHudTagMutex);
            mPendingHudTags.clear();
        }
        mStagedHudViewportTag.reset();
        mSubmittedDrawOrdinal = 0U;
        mHudTagEpoch.fetch_add(1U, std::memory_order_release);
    }

    // Like Reset(), but preserves frame-cadence calibration across in-session
    // savestate loads so lifted HUD composition resumes on frame 1 without a
    // 1-frame uncomposed flash.
    void ResetForStateLoad() noexcept {
        const uint32_t prevUpperTransfersPerFrame = mUpperTransfersPerFrame;
        const bool prevSameTarget = mSawLowerPassToSameTarget;
        const uint32_t prevLowerDraws = mLastLowerTexturedDraws.load(std::memory_order_relaxed);
        const uint8_t prevMatchedHud = mLastMatchedLowerHudMask.load(std::memory_order_relaxed);
        Reset();
        mUpperTransfersPerFrame = prevUpperTransfersPerFrame;
        mSawLowerPassToSameTarget = prevSameTarget;
        mLastLowerTexturedDraws.store(prevLowerDraws, std::memory_order_relaxed);
        mLastMatchedLowerHudMask.store(prevMatchedHud, std::memory_order_relaxed);
    }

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

    bool SubmitDrawPacket(const Sm3dlPicaDrawPacket& packet,
                          std::string* error = nullptr) override {
        mStagedHudViewportTag.reset();
        packet.Registers.CopyTo(mScratchRegisters);
        packet.VertexShader.FloatUniforms.CopyTo(mScratchFloatUniforms);
        if (!PrepareDraw(mScratchRegisters, packet.VertexShader, mScratchFloatUniforms,
                         packet.DefaultAttributes, packet.Indexed, &packet.Registers, error)) {
            mStagedHudViewportTag.reset();
            return true;
        }
        return ForwardDrawToQueue(
            [&](std::string* innerError) { return mQueue.SubmitDrawPacket(packet, innerError); }, error);
    }

    bool SubmitDrawPacketSource(const Sm3dlPicaDrawPacketSource& source,
                                std::string* error = nullptr) override {
        mStagedHudViewportTag.reset();
        if (source.Registers != nullptr && source.VertexShader != nullptr &&
            source.VertexFloatUniforms != nullptr && source.DefaultAttributes != nullptr) {
            if (!PrepareDraw(*source.Registers, *source.VertexShader, *source.VertexFloatUniforms,
                             *source.DefaultAttributes, source.Indexed, source.PagedRegisters, error)) {
                mStagedHudViewportTag.reset();
                return true;
            }
        }
        return ForwardDrawToQueue(
            [&](std::string* innerError) { return mQueue.SubmitDrawPacketSource(source, innerError); }, error);
    }

    bool SubmitInterruptAfterGpuWork(Sm3dlPicaInterruptId interrupt,
                                     std::string* error = nullptr) override {
        return mQueue.SubmitInterruptAfterGpuWork(interrupt, error);
    }

    bool SubmitDisplayTransfer(const Sm3dlPicaDisplayTransfer& transfer, bool* deferredToGpu,
                               std::string* error = nullptr,
                               bool* cpuCopySuppressed = nullptr) override {
        if (transfer.TextureCopyBytes != 0U) {
            return mQueue.SubmitDisplayTransfer(transfer, deferredToGpu, error, cpuCopySuppressed);
        }
        const uint32_t outHeight = transfer.OutputSize >> 16U;
        const bool isUpperTransfer = (outHeight == static_cast<uint32_t>(kCtrUpperScreenWidth));
        const bool isLowerTransfer = (outHeight > 0U && outHeight <= static_cast<uint32_t>(kCtrLowerScreenWidth));

        if (mDebugLog && mDebugDumpThisPass) {
            std::fprintf(stderr,
                         "SM3DL_LOWER_HUD_DEBUG xfer in=0x%08x out=0x%08x size=%ux%u flags=0x%08x "
                         "up_idx=%u/%u en=%d same=%d last_draws=%u\n",
                         transfer.InputAddress, transfer.OutputAddress,
                         transfer.OutputSize & 0xFFFFU, outHeight, transfer.Flags,
                         mUpperTransfersThisFrame, mUpperTransfersPerFrame,
                         mLowerHudComposeEnabled.load(std::memory_order_relaxed) ? 1 : 0,
                         mSawLowerPassToSameTarget ? 1 : 0,
                         mLastLowerTexturedDraws.load(std::memory_order_relaxed));
        }

        if (isUpperTransfer) {
            const bool skipRightEyeTransfer =
                mSkippingRightEye &&
                (mWithheldUpperTransfer.has_value() ||
                 (mFilterSkipsRightEye.load(std::memory_order_relaxed) &&
                  mUpperTransfersThisFrame == 1U && mUpperTransfersPerFrame >= 2U));
            if (skipRightEyeTransfer) {
                // Suppress redundant right-eye transfer while keeping any
                // withheld left-eye buffer intact for lower HUD composition.
                if (mHeldFillActive) {
                    mQueue.DiscardHeldColorFill();
                    mHeldFillActive = false;
                }
                ++mUpperTransfersThisFrame;
                mUpperWideOverlaySeenThisPass = false;
                if (mUpperTransfersThisFrame >= mUpperTransfersPerFrame) {
                    mSkippingRightEye = false;
                    mRightEyeSkipInputAddr = 0U;
                }
                if (deferredToGpu != nullptr) *deferredToGpu = false;
                if (cpuCopySuppressed != nullptr) *cpuCopySuppressed = true;
                return true;
            }
            if (mHeldFillActive) {
                ReleaseWithheldUpperTransfer(error);
                mQueue.RestoreHeldColorFill();
                mHeldFillActive = false;
            } else if (mWithheldUpperTransfer.has_value()) {
                ReleaseWithheldUpperTransfer(error);
            }
            mComposingLowerPass = false;
            mSkippingRightEye = false;
            mRightEyeSkipInputAddr = 0U;
            ++mUpperTransfersThisFrame;
            mLastUpperColorPhys = mMemory.TranslateGuest(transfer.InputAddress, 1U);
            const bool isFirstUpperPass = (mUpperTransfersThisFrame == 1U);
            if (isFirstUpperPass) {
                mComposedUpperUiOverlapMask = mCurrentUpperUiOverlapMask;
                mCurrentUpperUiOverlapMask = 0U;
                mUpperBottomDialogActive.store(mUpperBottomDialogSeenThisPass,
                                               std::memory_order_relaxed);
                mUpperBottomDialogSeenThisPass = false;
                mUpperTopDialogActive.store(mUpperTopDialogSeenThisPass,
                                            std::memory_order_relaxed);
                mUpperTopDialogSeenThisPass = false;
                mUpperModalPanelActive.store(mUpperModalPanelSeenThisPass,
                                             std::memory_order_relaxed);
                mUpperModalPanelSeenThisPass = false;
                mUpperPauseDimActive.store(
                    mUpperDimScrimSeenThisPass && mUpperPauseMenuSeenThisPass,
                    std::memory_order_relaxed);
                mUpperDimScrimSeenThisPass = false;
                mUpperPauseMenuSeenThisPass = false;
            }
            mUpperWideOverlaySeenThisPass = false;
            const bool hudComposeReady =
                mLowerHudComposeEnabled.load(std::memory_order_relaxed) &&
                !mUpperPauseDimActive.load(std::memory_order_relaxed) &&
                mLowerHudRegionCount > 0U &&
                (mLowerHudMinLowerDraws == 0U ||
                 mLastLowerTexturedDraws.load(std::memory_order_relaxed) >= mLowerHudMinLowerDraws);
            const bool subtitleComposeAllowed =
                mLowerSubtitleComposeExplicit.load(std::memory_order_relaxed)
                    ? mLowerSubtitleComposeEnabled.load(std::memory_order_relaxed)
                    : (mLowerHudRegionCount == 0U ||
                       mLowerHudComposeEnabled.load(std::memory_order_relaxed));
            const bool subtitleComposeReady =
                (ActiveSubtitleStripRule() != nullptr) && subtitleComposeAllowed;
            const bool wantCompose =
                isFirstUpperPass &&
                mUpperTransfersPerFrame > 0U &&
                (hudComposeReady || subtitleComposeReady) &&
                mSawLowerPassToSameTarget &&
                mLastUpperColorPhys.has_value();
            if (wantCompose) {
                mWithheldUpperTransfer = transfer;
                mComposedColorPhys = *mLastUpperColorPhys;
                mEmittedSubtitleScrimThisPass = false;
                mSkippingRightEye = (mUpperTransfersPerFrame >= 2U);
                if (deferredToGpu != nullptr) *deferredToGpu = false;
                if (cpuCopySuppressed != nullptr) *cpuCopySuppressed = true;
                return true;
            }
            if (!mQueue.SubmitDisplayTransfer(transfer, deferredToGpu, error, cpuCopySuppressed)) {
                return false;
            }
            if (isFirstUpperPass && mFilterSkipsRightEye.load(std::memory_order_relaxed) &&
                mUpperTransfersPerFrame >= 2U) {
                mSkippingRightEye = true;
                mRightEyeSkipInputAddr = transfer.InputAddress;
            }
            return true;
        }

        if (isLowerTransfer) {
            if (mUpperTransfersThisFrame > 0U) {
                mUpperTransfersPerFrame = mUpperTransfersThisFrame;
                mUpperTransfersThisFrame = 0U;
            }
            mSkippingRightEye = false;
            mRightEyeSkipInputAddr = 0U;
            mUpperWideOverlaySeenThisPass = false;
            mUpperBottomDialogSeenThisPass = false;
            mUpperTopDialogSeenThisPass = false;
            mUpperModalPanelSeenThisPass = false;
            mUpperDimScrimSeenThisPass = false;
            mUpperPauseMenuSeenThisPass = false;
            mUpper3dSceneActive.store(mCurrentUpper3dSceneSeen, std::memory_order_relaxed);
            mCurrentUpper3dSceneSeen = false;
            const uint32_t draws = mCurrentLowerTexturedDraws;
            const uint32_t nonBackdropDraws = mCurrentLowerNonBackdropDraws;
            const uint8_t matchedHudMask = mCurrentLowerMatchedHudMask;
            const uint8_t autoProbeHits = mCurrentAutoModeProbeHits;
            const uint8_t quickTapProbeHits = mCurrentQuickTapProbeHits;
            const uint8_t subtitleContentMask = mCurrentSubtitleContentMask;
            const auto subtitleMinTop = mCurrentSubtitleMinTop;
            const auto subtitleMaxBottom = mCurrentSubtitleMaxBottom;
            if (mDebugLog && mDebugDumpThisPass) {
                std::fprintf(stderr, "SM3DL_LOWER_HUD_DEBUG transfer frame=%llu draws=%u non_bg=%u hud_mask=0x%02x composed=%d lifted=%llu dropped=%llu color_phys=0x%08x upper_phys=0x%08x\n",
                             static_cast<unsigned long long>(mLowerTransferCount),
                             draws, nonBackdropDraws, static_cast<unsigned>(matchedHudMask),
                             mWithheldUpperTransfer.has_value() ? 1 : 0,
                             static_cast<unsigned long long>(mStats.LiftedLowerHudDraws),
                             static_cast<unsigned long long>(mStats.DroppedLowerHudDraws),
                             mLowerPassColorPhys.value_or(0U),
                             mLastUpperColorPhys.value_or(0U));
                mDebugDumpThisPass = false;
            }
            ++mLowerTransferCount;
            if (mDebugLog && mDebugDumpsRemaining > 0U &&
                (mLowerTransferCount == 20U || (mLowerTransferCount % 120U) == 0U)) {
                mDebugDumpThisPass = true;
                --mDebugDumpsRemaining;
            }
            mLastLowerTexturedDraws.store(draws, std::memory_order_relaxed);
            mLastLowerNonBackdropDraws.store(nonBackdropDraws, std::memory_order_relaxed);
            mLastMatchedLowerHudMask.store(matchedHudMask, std::memory_order_relaxed);
            UpdateLowerClassifiers(draws, matchedHudMask, autoProbeHits, quickTapProbeHits);
            {
                const int activeAuto = mActiveAutoModeIndex.load(std::memory_order_relaxed);
                const bool subtitleActiveNow =
                    activeAuto >= 0 && activeAuto < static_cast<int>(mLowerAutoModeRuleCount) &&
                    mLowerAutoModeRules[static_cast<size_t>(activeAuto)].Action ==
                        LowerScreenAutoAction::SubtitleStrip &&
                    mLowerAutoModeRules[static_cast<size_t>(activeAuto)].SubtitleSpec.Valid();
                const bool subtitleHasContent =
                    subtitleActiveNow &&
                    ((subtitleContentMask & static_cast<uint8_t>(1U << activeAuto)) != 0U);
                mSubtitleStripHasContent.store(subtitleHasContent, std::memory_order_relaxed);
                if (subtitleHasContent) {
                    mSubtitleScrimFade = std::min(1.0F, mSubtitleScrimFade + 0.14F);
                    const float topY = std::clamp(subtitleMinTop[static_cast<size_t>(activeAuto)],
                                                  0.0F, kCtrUpperScreenHeight);
                    const float botY = std::clamp(subtitleMaxBottom[static_cast<size_t>(activeAuto)],
                                                  0.0F, kCtrUpperScreenHeight);
                    mSubtitleStripTopY.store(topY, std::memory_order_relaxed);
                    mSubtitleStripBottomY.store(botY, std::memory_order_relaxed);
                } else {
                    mSubtitleScrimFade = 0.0F;
                    mSubtitleStripTopY.store(0.0F, std::memory_order_relaxed);
                    mSubtitleStripBottomY.store(0.0F, std::memory_order_relaxed);
                }
            }
            const bool hasContent = draws > 0U;
            mLowerHasContent.store(hasContent, std::memory_order_relaxed);
            if (hasContent) {
                mSawNonEmptyLowerTransfer.store(true, std::memory_order_relaxed);
                mEmptyLowerTransferStreak.store(0U, std::memory_order_relaxed);
            } else {
                const uint32_t prev = mEmptyLowerTransferStreak.load(std::memory_order_relaxed);
                mEmptyLowerTransferStreak.store(prev < 10000U ? prev + 1U : prev,
                                                std::memory_order_relaxed);
            }
            if (mLowerPassColorPhys.has_value() && mLastUpperColorPhys.has_value() &&
                *mLowerPassColorPhys == *mLastUpperColorPhys) {
                mSawLowerPassToSameTarget = true;
            }
            mCurrentLowerTexturedDraws = 0U;
            mCurrentLowerNonBackdropDraws = 0U;
            mCurrentLowerMatchedHudMask = 0U;
            mCurrentAutoModeProbeHits = 0U;
            mCurrentQuickTapProbeHits = 0U;
            mCurrentSubtitleContentMask = 0U;
            mCurrentSubtitleMinTop.fill(kCtrUpperScreenHeight);
            mCurrentSubtitleMaxBottom.fill(0.0F);
            mLowerPassColorPhys.reset();

            if (mHeldFillActive) {
                if (mWithheldUpperTransfer.has_value()) {
                    mQueue.DiscardHeldColorFill();
                    mComposingLowerPass = true;
                } else {
                    mQueue.RestoreHeldColorFill();
                }
                mHeldFillActive = false;
            }
            if (mWithheldUpperTransfer.has_value()) {
                const Sm3dlPicaDisplayTransfer upper = *mWithheldUpperTransfer;
                mWithheldUpperTransfer.reset();
                mComposingLowerPass = false;
                mEmittedSubtitleScrimThisPass = false;
                ++mStats.ComposedLowerHudFrames;
                return mQueue.SubmitDisplayTransfer(upper, deferredToGpu, error, cpuCopySuppressed);
            }
            mComposingLowerPass = false;
            mEmittedSubtitleScrimThisPass = false;
        }
        return mQueue.SubmitDisplayTransfer(transfer, deferredToGpu, error, cpuCopySuppressed);
    }

    bool SubmitMemoryFill(const Sm3dlPicaMemoryFillCommand& command, bool* deferredToGpu,
                          std::string* error = nullptr) override {
        const bool holdForRightEyeSkip =
            mSkippingRightEye &&
            mFilterSkipsRightEye.load(std::memory_order_relaxed) &&
            mUpperTransfersThisFrame == 1U && mUpperTransfersPerFrame >= 2U &&
            mRightEyeSkipInputAddr != 0U;
        if (!mHeldFillActive) {
            if (mWithheldUpperTransfer.has_value()) {
                mQueue.HoldNextColorFill(mWithheldUpperTransfer->InputAddress);
            } else if (holdForRightEyeSkip) {
                mQueue.HoldNextColorFill(mRightEyeSkipInputAddr);
            }
        }
        bool deferred = false;
        const bool submitted = mQueue.SubmitMemoryFill(command, &deferred, error);
        if (deferredToGpu != nullptr) *deferredToGpu = deferred;
        if (!mHeldFillActive && (mWithheldUpperTransfer.has_value() || holdForRightEyeSkip) &&
            mQueue.HasHeldColorFill()) {
            mHeldFillActive = true;
        }
        return submitted;
    }

    void BeginCommandListBatch() override { mQueue.BeginCommandListBatch(); }
    void EndCommandListBatch() override { mQueue.EndCommandListBatch(); }

  private:
    struct CachedProjection {
        uint64_t ProgramIdentity = 0;
        uint64_t SwizzleIdentity = 0;
        uint32_t ProgramWordCount = 0;
        uint32_t SwizzleWordCount = 0;
        uint8_t PositionReg = 0;
        CtrProjectionRows Rows{};
    };

    struct PositionRegInfo {
        uint8_t Register = 0;
        std::array<uint8_t, 4> Component{0, 1, 2, 3};
        bool Found = false;
    };

    static inline float Float24(uint32_t raw) noexcept {
        const uint32_t body = raw & 0x7FFFFFU;
        if (body == 0U) return 0.0F;
        const uint32_t sign = (raw & 0x800000U) << 8U;
        return std::bit_cast<float>(sign | ((body << 7U) + 0x20000000U));
    }

    static inline bool IsFiniteBits(float v) noexcept {
        return (std::bit_cast<uint32_t>(v) & 0x7F800000U) != 0x7F800000U;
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

    static uint64_t HashWords(const uint32_t* words, size_t count) noexcept {
        uint64_t h = 1469598103934665603ULL;
        for (size_t i = 0U; i < count; ++i) {
            h ^= words[i];
            h *= 1099511628211ULL;
        }
        return h | 1ULL;
    }

    const CtrProjectionRows& LookupProjectionRows(const Sm3dlPicaShaderState& shader,
                                                  uint8_t positionReg) {
        const size_t progCount = std::min<size_t>(shader.ProgramWordCount, shader.Program.size());
        const size_t swizCount = std::min<size_t>(shader.SwizzleWordCount, shader.Swizzles.size());
        uint64_t progId = shader.Program.MutationIdentity();
        if (progId == 0U) progId = HashWords(shader.Program.data(), progCount);
        uint64_t swizId = shader.Swizzles.MutationIdentity();
        if (swizId == 0U) swizId = HashWords(shader.Swizzles.data(), swizCount);
        for (const auto& entry : mProjectionCache) {
            if (entry.ProgramIdentity == progId && entry.SwizzleIdentity == swizId &&
                entry.ProgramWordCount == shader.ProgramWordCount &&
                entry.SwizzleWordCount == shader.SwizzleWordCount &&
                entry.PositionReg == positionReg) {
                return entry.Rows;
            }
        }
        CachedProjection entry;
        entry.ProgramIdentity = progId;
        entry.SwizzleIdentity = swizId;
        entry.ProgramWordCount = static_cast<uint32_t>(shader.ProgramWordCount);
        entry.SwizzleWordCount = static_cast<uint32_t>(shader.SwizzleWordCount);
        entry.PositionReg = positionReg;
        entry.Rows = FindCtrProjectionRows(
            std::span<const uint32_t>(shader.Program.data(), progCount),
            std::span<const uint32_t>(shader.Swizzles.data(), swizCount),
            positionReg);
        if (mProjectionCache.size() >= 64U) {
            mProjectionCache.erase(mProjectionCache.begin());
        }
        mProjectionCache.push_back(entry);
        return mProjectionCache.back().Rows;
    }

    void ReleaseWithheldUpperTransfer(std::string* error) {
        if (!mWithheldUpperTransfer.has_value()) return;
        const Sm3dlPicaDisplayTransfer transfer = *mWithheldUpperTransfer;
        mWithheldUpperTransfer.reset();
        mQueue.SetNextDisplayTransferSilent();
        bool ignoredDeferred = false;
        bool ignoredSuppressed = false;
        (void)mQueue.SubmitDisplayTransfer(transfer, &ignoredDeferred, error, &ignoredSuppressed);
    }

    // Measures clip-space NDC bounds [outMinX, outMaxX] and [outMinY, outMaxY]
    // for a 2D draw (decoding mScratchState in the process).
    bool MeasureDrawNdcBounds(const std::array<uint32_t, 0x300>& registers,
                              const Sm3dlPicaShaderState& shader,
                              const std::array<std::array<float, 4>, 96>& floatUniforms,
                              const std::array<std::array<float, 4>, 16>& defaultAttrs,
                              bool indexed,
                              const Sm3dlPicaRegisterFile* pagedRegisters,
                              const PositionRegInfo& posInfo,
                              float& outMinX, float& outMaxX,
                              float& outMinY, float& outMaxY) {
        if (pagedRegisters != nullptr) {
            DecodeSm3dlPicaDrawState(*pagedRegisters, indexed, mScratchState);
        } else {
            DecodeSm3dlPicaDrawState(registers, indexed, mScratchState);
        }
        const auto& input = mScratchState.VertexInput;
        const uint32_t vertexCount = input.VertexCount;
        if (vertexCount == 0U || vertexCount > 1536U) return false;

        PicaVertexProgramCpuInput cpuIn;
        cpuIn.Program = std::span<const uint32_t>(
            shader.Program.data(),
            std::min<size_t>(shader.ProgramWordCount, shader.Program.size()));
        cpuIn.Swizzles = std::span<const uint32_t>(
            shader.Swizzles.data(),
            std::min<size_t>(shader.SwizzleWordCount, shader.Swizzles.size()));
        cpuIn.FloatUniforms = &floatUniforms;
        cpuIn.IntegerUniforms = &shader.IntegerUniforms;
        cpuIn.BooleanUniforms = &shader.BooleanUniforms;
        cpuIn.EntryPoint = mScratchState.ShaderInterface.VertexMainOffset;
        cpuIn.ProgramIdentity = shader.Program.MutationIdentity();
        cpuIn.SwizzleIdentity = shader.Swizzles.MutationIdentity();

        float minX = 1e9F;
        float maxX = -1e9F;
        float minY = 1e9F;
        float maxY = -1e9F;
        uint32_t measured = 0U;

        auto evalVertexIndex = [&](uint32_t vtx) -> bool {
            std::array<std::array<float, 4>, 16> attrs{};
            for (auto& a : attrs) a = {0.0F, 0.0F, 0.0F, 1.0F};
            for (size_t idx = 0U; idx < input.AttributeCount && idx < 12U; ++idx) {
                if (input.Attributes[idx].Default) attrs[idx] = defaultAttrs[idx];
            }
            for (const auto& loader : input.Loaders) {
                if (loader.ComponentCount == 0U || loader.ByteStride == 0U) continue;
                const uint32_t base = loader.PhysicalAddress + loader.ByteStride * vtx;
                const auto view = mMemory.View(base, loader.ByteStride);
                if (!view.has_value() || view->size() != loader.ByteStride) return false;
                const uint8_t* bytes = view->data();
                uint32_t off = 0U;
                for (size_t c = 0U; c < loader.ComponentCount; ++c) {
                    const uint8_t id = loader.Components[c];
                    if (id >= 12U) {
                        off = (off + 3U) & ~3U;
                        off += (static_cast<uint32_t>(id) - 11U) * 4U;
                        continue;
                    }
                    const auto& attr = input.Attributes[id];
                    const uint32_t esz = attr.Format == Sm3dlPicaVertexFormat::Float ? 4U
                                       : (attr.Format == Sm3dlPicaVertexFormat::SignedShort ? 2U : 1U);
                    off = (off + esz - 1U) & ~(esz - 1U);
                    const uint32_t ec = std::min<uint32_t>(attr.ComponentCount, 4U);
                    if (off + ec * esz > loader.ByteStride) return false;
                    for (uint32_t e = 0U; e < ec; ++e) {
                        const uint8_t* p = bytes + off + e * esz;
                        float val = 0.0F;
                        if (attr.Format == Sm3dlPicaVertexFormat::Float) {
                            std::memcpy(&val, p, 4U);
                        } else if (attr.Format == Sm3dlPicaVertexFormat::SignedShort) {
                            int16_t raw = 0;
                            std::memcpy(&raw, p, 2U);
                            val = static_cast<float>(raw);
                        } else if (attr.Format == Sm3dlPicaVertexFormat::UnsignedByte) {
                            val = static_cast<float>(p[0]);
                        } else {
                            val = static_cast<float>(static_cast<int8_t>(p[0]));
                        }
                        attrs[id][e] = val;
                    }
                    off += esz * attr.ComponentCount;
                }
            }
            std::array<std::array<float, 4>, 16> inputs{};
            for (auto& in : inputs) in = {0.0F, 0.0F, 0.0F, 1.0F};
            for (size_t idx = 0U; idx < input.AttributeCount && idx < 16U; ++idx) {
                inputs[mScratchState.ShaderInterface.InputRegisterByAttribute[idx] & 0xFU] = attrs[idx];
            }
            std::array<float, 4> outPos{};
            if (!EvaluatePicaVertexProgramOutputOnCpu(cpuIn, inputs, posInfo.Register, outPos)) {
                return false;
            }
            const float w = outPos[posInfo.Component[3]];
            const float x = outPos[posInfo.Component[0]];
            const float y = outPos[posInfo.Component[1]];
            if (!IsFiniteBits(w) || !IsFiniteBits(x) || !IsFiniteBits(y) || std::fabs(w) < 1e-6F) {
                return false;
            }
            const float ndcX = x / w;
            const float ndcY = y / w;
            minX = std::min(minX, ndcX);
            maxX = std::max(maxX, ndcX);
            minY = std::min(minY, ndcY);
            maxY = std::max(maxY, ndcY);
            ++measured;
            return true;
        };

        auto evalAt = [&](uint32_t i) -> bool {
            uint32_t vtx = input.VertexOffset + i;
            if (indexed) {
                const uint32_t idxBytes = input.IndicesAre16Bit ? 2U : 1U;
                const auto iv = mMemory.View(input.IndexPhysicalAddress + i * idxBytes, idxBytes);
                if (!iv.has_value() || iv->size() != idxBytes) return false;
                if (input.IndicesAre16Bit) {
                    uint16_t raw = 0U;
                    std::memcpy(&raw, iv->data(), 2U);
                    vtx = raw;
                } else {
                    vtx = (*iv)[0];
                }
            }
            return evalVertexIndex(vtx);
        };

        if (vertexCount <= 96U) {
            for (uint32_t i = 0U; i < vertexCount; ++i) {
                if (!evalAt(i)) return false;
            }
        } else {
            for (uint32_t i = 0U; i < vertexCount; i += 6U) {
                if (!evalAt(i)) return false;
                if (i + 2U < vertexCount && !evalAt(i + 2U)) return false;
            }
            if (!evalAt(vertexCount - 1U)) return false;
        }
        if (measured == 0U) return false;
        outMinX = minX;
        outMaxX = maxX;
        outMinY = minY;
        outMaxY = maxY;
        return true;
    }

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
                                  float& outTop, float& outBottom) {
        float minX = 0.0F, maxX = 0.0F, minY = 0.0F, maxY = 0.0F;
        if (!MeasureDrawNdcBounds(registers, shader, floatUniforms, defaultAttrs, indexed,
                                  pagedRegisters, posInfo, minX, maxX, minY, maxY)) {
            return false;
        }
        outLeft = (1.0F - maxY) * 200.0F;
        outRight = (1.0F - minY) * 200.0F;
        outTop = (1.0F - maxX) * 120.0F;
        outBottom = (1.0F - minX) * 120.0F;
        return true;
    }

    // Returns true if the draw should be forwarded to mQueue, false if dropped.
    bool PrepareDraw(const std::array<uint32_t, 0x300>& registers,
                     const Sm3dlPicaShaderState& shader,
                     const std::array<std::array<float, 4>, 96>& floatUniforms,
                     const std::array<std::array<float, 4>, 16>& defaultAttrs,
                     bool indexed,
                     const Sm3dlPicaRegisterFile* pagedRegisters,
                     std::string* error) {
        const uint32_t fbDims = registers[0x11EU];
        const uint32_t fbW = fbDims & 0x7FFU;
        const uint32_t fbH = ((fbDims >> 12U) & 0x3FFU) + 1U;
        const float vpHalfW = Float24(registers[0x041U]);
        const float vpHalfH = Float24(registers[0x043U]);
        const float vpHeight = vpHalfH * 2.0F;
        const int32_t vpCornerX = static_cast<int32_t>(registers[0x068U] & 0x3FFU);
        const int32_t vpCornerY = static_cast<int32_t>((registers[0x068U] >> 16U) & 0x3FFU);
        const uint32_t colorPhys = (registers[0x11DU] & 0x0FFFFFFFU) * 8U;

        // Track lower-screen draws whether into a dedicated 240x320 target or
        // a shared 240x400 target (viewport height <= 322).
        const bool isLowerDraw = (fbW == 240U && fbH == 320U) ||
                                 (fbW == 240U && fbH == 400U && vpHeight > 0.0F && vpHeight <= 322.0F);
        if (isLowerDraw) {
            if (mHeldFillActive && !mWithheldUpperTransfer.has_value()) {
                mQueue.RestoreHeldColorFill();
                mHeldFillActive = false;
            }
            const bool textured = (registers[0x080U] & 0x7U) != 0U;
            if (textured) {
                ++mCurrentLowerTexturedDraws;
            }
            mLowerPassColorPhys = colorPhys;
            if (vpHalfW >= 118.0F && vpHalfW <= 122.0F && vpHalfH >= 158.0F && vpHalfH <= 162.0F) {
                mLowerBaseCornerX = vpCornerX;
                mLowerBaseCornerY = vpCornerY;
            }

            const bool composingThisDraw =
                mWithheldUpperTransfer.has_value() && colorPhys == mComposedColorPhys;
            if (composingThisDraw && mHeldFillActive) {
                mQueue.DiscardHeldColorFill();
                mHeldFillActive = false;
                mComposingLowerPass = true;
            }

            const bool needMeasure = composingThisDraw || textured || (mDebugLog && mDebugDumpThisPass);
            if (needMeasure) {
                const PositionRegInfo posInfo = FindPositionOutput(registers);
                float minX = 0.0F, maxX = 0.0F, minY = 0.0F, maxY = 0.0F;
                const bool measured = posInfo.Found &&
                                      MeasureDrawNdcBounds(registers, shader, floatUniforms, defaultAttrs,
                                                           indexed, pagedRegisters, posInfo,
                                                           minX, maxX, minY, maxY);
                float left = 0.0F, right = 0.0F, top = 0.0F, bottom = 0.0F;
                if (measured) {
                    top = kCtrLowerScreenHeight -
                          (static_cast<float>(vpCornerX - mLowerBaseCornerX) + (maxX + 1.0F) * vpHalfW);
                    bottom = kCtrLowerScreenHeight -
                             (static_cast<float>(vpCornerX - mLowerBaseCornerX) + (minX + 1.0F) * vpHalfW);
                    left = kCtrLowerScreenWidth -
                           (static_cast<float>(vpCornerY - mLowerBaseCornerY) + (maxY + 1.0F) * vpHalfH);
                    right = kCtrLowerScreenWidth -
                            (static_cast<float>(vpCornerY - mLowerBaseCornerY) + (minY + 1.0F) * vpHalfH);
                }
                const float drawW = right - left;
                const float drawH = bottom - top;

                if (textured) {
                    if (!measured) {
                        ++mCurrentLowerNonBackdropDraws;
                    } else if (drawW > 0.0F && drawH > 0.0F) {
                        const bool isFullscreenBackdrop =
                            (left <= 4.0F && right >= 316.0F && top <= 4.0F && bottom >= 236.0F);
                        if (!isFullscreenBackdrop) {
                            ++mCurrentLowerNonBackdropDraws;
                        }
                        if (mLowerAutoModeRuleCount > 0U || mLowerQuickTapRuleCount > 0U) {
                            const uint32_t tex0Dim = registers[0x082U];
                            const uint16_t tex0W = static_cast<uint16_t>((tex0Dim >> 16U) & 0x7FFU);
                            const uint16_t tex0H = static_cast<uint16_t>(tex0Dim & 0x7FFU);
                            constexpr float kProbeTol = 2.5F;
                            for (uint8_t i = 0U; i < mLowerAutoModeRuleCount; ++i) {
                                const uint8_t bit = static_cast<uint8_t>(1U << i);
                                const auto& rule = mLowerAutoModeRules[i];
                                if (!isFullscreenBackdrop &&
                                    rule.Action == LowerScreenAutoAction::SubtitleStrip &&
                                    rule.SubtitleSpec.Valid()) {
                                    const auto& sub = rule.SubtitleSpec;
                                    if (left >= sub.SrcLeft - kProbeTol && right <= sub.SrcRight + kProbeTol &&
                                        top >= sub.SrcTop - kProbeTol && bottom <= sub.SrcBottom + kProbeTol &&
                                        drawW <= sub.MaxDrawWidth && drawH <= sub.MaxDrawHeight) {
                                        mCurrentSubtitleContentMask |= bit;
                                        const float dstTop = sub.TargetBottomY + (top - sub.SrcBottom) * sub.Scale;
                                        const float dstBottom = sub.TargetBottomY + (bottom - sub.SrcBottom) * sub.Scale;
                                        mCurrentSubtitleMinTop[i] = std::min(mCurrentSubtitleMinTop[i], dstTop);
                                        mCurrentSubtitleMaxBottom[i] = std::max(mCurrentSubtitleMaxBottom[i], dstBottom);
                                    }
                                }
                                if ((mCurrentAutoModeProbeHits & bit) != 0U) {
                                    continue;
                                }
                                if (!rule.HasProbeRect() && rule.RequiredTextureWidth == 0U &&
                                    rule.RequiredTextureHeight == 0U) {
                                    continue;
                                }
                                if (rule.RequiredTextureWidth != 0U && tex0W != rule.RequiredTextureWidth) {
                                    continue;
                                }
                                if (rule.RequiredTextureHeight != 0U && tex0H != rule.RequiredTextureHeight) {
                                    continue;
                                }
                                if (rule.HasProbeRect()) {
                                    if (left < rule.ProbeLeft - kProbeTol || right > rule.ProbeRight + kProbeTol ||
                                        top < rule.ProbeTop - kProbeTol || bottom > rule.ProbeBottom + kProbeTol ||
                                        drawW > rule.MaxProbeDrawWidth || drawH > rule.MaxProbeDrawHeight) {
                                        continue;
                                    }
                                }
                                mCurrentAutoModeProbeHits |= bit;
                            }
                            for (uint8_t i = 0U; i < mLowerQuickTapRuleCount; ++i) {
                                const uint8_t bit = static_cast<uint8_t>(1U << i);
                                if ((mCurrentQuickTapProbeHits & bit) != 0U) {
                                    continue;
                                }
                                const auto& rule = mLowerQuickTapRules[i];
                                if (!rule.HasProbeRect()) {
                                    continue;
                                }
                                if (left >= rule.ProbeLeft - kProbeTol && right <= rule.ProbeRight + kProbeTol &&
                                    top >= rule.ProbeTop - kProbeTol && bottom <= rule.ProbeBottom + kProbeTol &&
                                    drawW <= rule.MaxDrawWidth && drawH <= rule.MaxDrawHeight) {
                                    mCurrentQuickTapProbeHits |= bit;
                                }
                            }
                        }
                    }
                }

                const CtrTitleProfile::LowerHudRegion* matched = nullptr;
                float lowerNudgeX = 0.0F;
                float lowerNudgeY = 0.0F;
                if (measured && drawW > 0.0F && drawH > 0.0F) {
                    const bool topDialog = mUpperTopDialogActive.load(std::memory_order_relaxed);
                    const bool bottomDialog = mUpperBottomDialogActive.load(std::memory_order_relaxed);
                    constexpr float kTol = 2.5F;
                    for (uint8_t ri = 0U; ri < mLowerHudRegionCount; ++ri) {
                        const auto& r = mLowerHudRegions[ri];
                        if (left >= r.SrcLeft - kTol && right <= r.SrcRight + kTol &&
                            top >= r.SrcTop - kTol && bottom <= r.SrcBottom + kTol &&
                            drawW <= r.MaxDrawWidth && drawH <= r.MaxDrawHeight &&
                            drawW >= r.MinDrawWidth && drawH >= r.MinDrawHeight) {
                            if (textured) {
                                mCurrentLowerMatchedHudMask |= static_cast<uint8_t>(1U << ri);
                            }
                            if ((r.YieldToUpperUi || r.YieldGroup != 0U) &&
                                ((mComposedUpperUiOverlapMask & static_cast<uint8_t>(1U << ri)) != 0U)) {
                                break;
                            }
                            if (!EvaluateDialogReaction(r.DialogReaction, r.DialogNudgeX, r.DialogNudgeY,
                                                        topDialog, bottomDialog, lowerNudgeX, lowerNudgeY)) {
                                break;
                            }
                            matched = &r;
                            break;
                        }
                    }
                }

                if (mDebugLog && mDebugDumpThisPass) {
                    const uint32_t tex0 = registers[0x085U];
                    const uint32_t tex0Dim = registers[0x082U];
                    const uint32_t tex0W = (tex0Dim >> 16U) & 0x7FFU;
                    const uint32_t tex0H = tex0Dim & 0x7FFU;
                    const uint32_t vtx = measured ? mScratchState.VertexInput.VertexCount : 0U;
                    std::fprintf(stderr,
                                 "SM3DL_LOWER_HUD_DEBUG draw#%u fb=%ux%u vp=(%d,%d,%.0fx%.0f) "
                                 "rect=[%.1f,%.1f..%.1f,%.1f] sz=%.1fx%.1f tex0=%08x(%ux%u) vtx=%u match=%d\n",
                                 mCurrentLowerTexturedDraws, fbW, fbH, vpCornerX, vpCornerY,
                                 static_cast<double>(vpHalfW * 2.0F), static_cast<double>(vpHalfH * 2.0F),
                                 static_cast<double>(left), static_cast<double>(top),
                                 static_cast<double>(right), static_cast<double>(bottom),
                                 static_cast<double>(drawW), static_cast<double>(drawH),
                                 tex0, tex0W, tex0H, vtx, matched != nullptr ? 1 : 0);
                }

                if (composingThisDraw) {
                    if (const auto* activeSubtitleRule = ActiveSubtitleStripRule()) {
                        const auto& sub = activeSubtitleRule->SubtitleSpec;
                        const bool isFullscreenBackdrop =
                            measured && (left <= 4.0F && right >= 316.0F && top <= 4.0F && bottom >= 236.0F);
                        constexpr float kSubTol = 2.5F;
                        const bool matchesSubtitle =
                            textured && measured && !isFullscreenBackdrop &&
                            drawW > 0.0F && drawH > 0.0F &&
                            left >= sub.SrcLeft - kSubTol && right <= sub.SrcRight + kSubTol &&
                            top >= sub.SrcTop - kSubTol && bottom <= sub.SrcBottom + kSubTol &&
                            drawW <= sub.MaxDrawWidth && drawH <= sub.MaxDrawHeight;
                        if (!matchesSubtitle) {
                            ++mStats.DroppedLowerHudDraws;
                            return false;
                        }
                        CtrSingleScreenPlacement placement{};
                        placement.Scale = sub.Scale;
                        placement.AnchorX = (sub.SrcLeft + sub.SrcRight) * 0.5F;
                        placement.AnchorY = sub.SrcBottom;
                        placement.TargetX = sub.TargetCenterX;
                        placement.TargetY = sub.TargetBottomY;
                        placement.WideSide = 0.0F;
                        const auto placed = CtrSingleScreenViewportFor(placement);
                        const float scale = placed.Scale;
                        Sm3dlPicaViewportState viewport = mScratchState.Viewport;
                        viewport.CornerX = static_cast<int16_t>(std::lround(
                            static_cast<float>(placed.CornerX) +
                            scale * static_cast<float>(vpCornerX - mLowerBaseCornerX)));
                        viewport.CornerY = static_cast<int16_t>(std::lround(
                            static_cast<float>(placed.CornerY) +
                            scale * static_cast<float>(vpCornerY - mLowerBaseCornerY)));
                        viewport.HalfWidth = vpHalfW * scale;
                        viewport.HalfHeight = vpHalfH * scale;
                        mQueue.SetNextDrawViewport(viewport);
                        if (mWideFactor > 1.0F) {
                            mQueue.SetNextDrawWidescreen(2U, 0.0F);
                        }
                        const bool upperOverlayBlockingScrim =
                            sub.BackdropSkipWhenUpperOverlay &&
                            (mUpperTopDialogActive.load(std::memory_order_relaxed) ||
                             mUpperBottomDialogActive.load(std::memory_order_relaxed));
                        if (sub.DrawBackdropBar && !mEmittedSubtitleScrimThisPass &&
                            sub.BackdropAlpha > 0.01F && sub.BackdropHeightFrac > 0.01F &&
                            (!sub.Backdrop2dOnly || !mUpper3dSceneActive.load(std::memory_order_relaxed)) &&
                            !upperOverlayBlockingScrim) {
                            const float scrimFade = std::clamp(
                                mSubtitleScrimFade > 0.0F ? mSubtitleScrimFade : 0.25F, 0.25F, 1.0F);
                            mQueue.SetNextDrawBottomScrim(
                                std::clamp(sub.BackdropAlpha, 0.0F, 1.0F) * scrimFade,
                                std::clamp(sub.BackdropHeightFrac, 0.05F, 0.70F));
                            mEmittedSubtitleScrimThisPass = true;
                        }
                        mQueue.SetNextDrawDecodedState(&mScratchState);
                        ++mStats.LiftedSubtitleDraws;
                        ++mStats.LiftedLowerHudDraws;
                        return true;
                    }
                    if (matched == nullptr) {
                        ++mStats.DroppedLowerHudDraws;
                        return false;
                    }
                    const float hudScale = HudScale();
                    const float baseTargetY = EffectiveLowerTargetY(*matched);
                    const CtrScreenPoint target = ScaleCtrHudCornerTarget(
                        matched->TargetX + lowerNudgeX, baseTargetY + lowerNudgeY,
                        matched->WideSide, hudScale);
                    CtrSingleScreenPlacement placement{};
                    placement.Scale = matched->Scale * hudScale;
                    placement.AnchorX = matched->AnchorX;
                    placement.AnchorY = matched->AnchorY;
                    placement.TargetX = target.X;
                    placement.TargetY = target.Y;
                    placement.WideSide = matched->WideSide;
                    const auto placed = CtrSingleScreenViewportFor(placement);
                    const float scale = placed.Scale;
                    Sm3dlPicaViewportState viewport = mScratchState.Viewport;
                    viewport.CornerX = static_cast<int16_t>(std::lround(
                        static_cast<float>(placed.CornerX) +
                        scale * static_cast<float>(vpCornerX - mLowerBaseCornerX)));
                    viewport.CornerY = static_cast<int16_t>(std::lround(
                        static_cast<float>(placed.CornerY) +
                        scale * static_cast<float>(vpCornerY - mLowerBaseCornerY)));
                    viewport.HalfWidth = vpHalfW * scale;
                    viewport.HalfHeight = vpHalfH * scale;
                    mQueue.SetNextDrawViewport(viewport);
                    {
                        const auto lowerFloatAt = [&](float s) noexcept {
                            const CtrScreenPoint t = ScaleCtrHudCornerTarget(
                                matched->TargetX + lowerNudgeX, baseTargetY + lowerNudgeY,
                                matched->WideSide, s);
                            const float sc = matched->Scale * s;
                            const float cx = kCtrUpperScreenHeight - kCtrLowerScreenHeight * sc - t.Y +
                                             sc * matched->AnchorY +
                                             sc * static_cast<float>(vpCornerX - mLowerBaseCornerX);
                            const float cy = kCtrUpperScreenWidth - kCtrLowerScreenWidth * sc - t.X +
                                             sc * matched->AnchorX +
                                             sc * static_cast<float>(vpCornerY - mLowerBaseCornerY);
                            return std::array<float, 4>{vpHalfW * sc, vpHalfH * sc, cx, cy};
                        };
                        StageHudViewportLinear(viewport, lowerFloatAt(1.0F), lowerFloatAt(0.75F), true);
                    }
                    if (matched->ClipToSourceRegion) {
                        const auto clampPx = [](float v, float limit) -> uint16_t {
                            return static_cast<uint16_t>(std::clamp(v, 0.0F, limit));
                        };
                        Sm3dlPicaScissorState clip{};
                        clip.Mode = Sm3dlPicaScissorMode::Include;
                        clip.X1 = clampPx(std::floor(kCtrLowerScreenHeight - matched->SrcBottom),
                                          kCtrLowerScreenHeight - 1.0F);
                        clip.X2 = clampPx(std::ceil(kCtrLowerScreenHeight - matched->SrcTop),
                                          kCtrLowerScreenHeight - 1.0F);
                        clip.Y1 = clampPx(std::floor(kCtrLowerScreenWidth - matched->SrcRight),
                                          kCtrLowerScreenWidth - 1.0F);
                        clip.Y2 = clampPx(std::ceil(kCtrLowerScreenWidth - matched->SrcLeft),
                                          kCtrLowerScreenWidth - 1.0F);
                        mQueue.SetNextDrawSourceClip(clip);
                    }
                    if (mWideFactor > 1.0F) {
                        mQueue.SetNextDrawWidescreen(2U, -matched->WideSide);
                    }
                    mQueue.SetNextDrawDecodedState(&mScratchState);
                    ++mStats.LiftedLowerHudDraws;
                    return true;
                }
            }

            if (mWideFactor > 1.0F && fbH == 400U) {
                // Keep lower-screen draws scaled proportionally across the widened
                // shared target so sub-rect display transfers blit exact 4:3.
                mQueue.SetNextDrawWidescreen(1U, 0.0F);
                ++mStats.LowerSharedTargetDraws;
            }
            return true;
        }

        // Non-lower draw: drop redundant right-eye draws when withholding the
        // left-eye image for lower-screen HUD composition or when
        // FilterSkipsRightEye is enabled.
        const bool skipRightEyeDraw =
            mSkippingRightEye &&
            (mWithheldUpperTransfer.has_value() ||
             (mFilterSkipsRightEye.load(std::memory_order_relaxed) &&
              mUpperTransfersThisFrame == 1U && mUpperTransfersPerFrame >= 2U));
        if (skipRightEyeDraw) {
            if (mHeldFillActive) {
                mQueue.DiscardHeldColorFill();
                mHeldFillActive = false;
            }
            ++mStats.DroppedRightEyeDraws;
            return false;
        }
        if (mHeldFillActive && !mWithheldUpperTransfer.has_value()) {
            mQueue.RestoreHeldColorFill();
            mHeldFillActive = false;
        }

        // If a non-lower draw targets mComposedColorPhys while an upper transfer
        // is still withheld (with or without a held colour clear), flush the
        // withheld upper transfer first so the upper frame is never overwritten
        // before capture.
        if (mWithheldUpperTransfer.has_value() && colorPhys == mComposedColorPhys) {
            ReleaseWithheldUpperTransfer(error);
            if (mHeldFillActive) {
                mQueue.RestoreHeldColorFill();
                mHeldFillActive = false;
            }
            mComposingLowerPass = false;
        }

        if (mWideFactor <= 1.0F || fbW != 240U || fbH != 400U) {
            return true;
        }

        const PositionRegInfo posInfo = FindPositionOutput(registers);
        if (!posInfo.Found) {
            mQueue.SetNextDrawWidescreen(1U, 0.0F);
            ++mStats.UnknownProjectionDraws;
            return true;
        }
        const CtrProjectionRows& rows = LookupProjectionRows(shader, posInfo.Register);
        if (!rows.Found || static_cast<size_t>(rows.FirstRow) + 3U >= floatUniforms.size()) {
            mQueue.SetNextDrawWidescreen(1U, 0.0F);
            ++mStats.UnknownProjectionDraws;
            return true;
        }

        const auto& wRow = floatUniforms[rows.FirstRow + 3U];
        const bool isPerspective =
            (wRow[0] != 0.0F) || (wRow[1] != 0.0F) || (wRow[2] != 0.0F);
        // Many 3DS titles (notably NW4F/FLYT) draw full-screen fades, wipes,
        // and pause dim scrims through a perspective projection matrix (for
        // stereo 3D UI depth) with depth test disabled (bit 0 = 0, which on
        // PICA200 also disables depth writes regardless of bit 12) and color
        // write enabled (bits 8..11 != 0). Stretch ONLY full-screen quads
        // (both width and height spanning the entire 400x240 target) edge to
        // edge in 16:9; non-full-screen stereo UI layers (multi-part 9-slice
        // dialogue boxes, per-glyph text draws, and menus) stay uniformly
        // centered via 1/mWideFactor so sub-quads never split apart or overlap.
        const uint32_t depthColorMask = registers[0x107U];
        const bool isDepthlessColorOverlay =
            ((depthColorMask & 0x0001U) == 0U) && ((depthColorMask & 0x0F00U) != 0U);
        if (isPerspective) {
            if (isDepthlessColorOverlay) {
                float left = 0.0F, right = 400.0F, top = 0.0F, bottom = 240.0F;
                if (MeasureOrthoScreenBounds(registers, shader, floatUniforms, defaultAttrs,
                                             indexed, pagedRegisters, posInfo,
                                             left, right, top, bottom)) {
                    if (left <= 6.0F && right >= 394.0F && top <= 6.0F && bottom >= 234.0F) {
                        if (mUpperTransfersThisFrame == 0U && IsAlphaBlendedDimQuad(registers)) {
                            mUpperDimScrimSeenThisPass = true;
                        }
                        mQueue.SetNextDrawWidescreen(1U, 0.0F);
                        ++mStats.UpperOrthoStretchedDraws;
                        return true;
                    }
                    const UpperHudMatch match = MatchUpperHudRegion(
                        registers, left, right, top, bottom, isDepthlessColorOverlay);
                    if (mDebugLog && mDebugDumpThisPass && mUpperTransfersThisFrame == 0U) {
                        const uint32_t tex0 = registers[0x085U];
                        const uint32_t tex0Dim = registers[0x082U];
                        const uint32_t tex0W = (tex0Dim >> 16U) & 0x7FFU;
                        const uint32_t tex0H = tex0Dim & 0x7FFU;
                        const bool textured = (registers[0x080U] & 0x07U) != 0U;
                        std::fprintf(stderr,
                                     "SM3DL_UPPER_HUD_DEBUG persp rect=[%.1f,%.1f..%.1f,%.1f] sz=%.1fx%.1f "
                                     "tex0=%08x(%ux%u) tex=%d wide_ov=%d top_dlg=%d bot_dlg=%d match=%u\n",
                                     static_cast<double>(left), static_cast<double>(top),
                                     static_cast<double>(right), static_cast<double>(bottom),
                                     static_cast<double>(right - left), static_cast<double>(bottom - top),
                                     tex0, tex0W, tex0H, textured ? 1 : 0,
                                     mUpperWideOverlaySeenThisPass ? 1 : 0,
                                     mUpperTopDialogActive.load(std::memory_order_relaxed) ? 1 : 0,
                                     mUpperBottomDialogActive.load(std::memory_order_relaxed) ? 1 : 0,
                                     static_cast<unsigned>(match.Outcome));
                    }
                    if (match.Outcome == UpperHudMatchOutcome::Drop) {
                        if (match.FromHideHud) {
                            ++mStats.HiddenUpperHudDraws;
                        } else {
                            ++mStats.SuppressedUpperHudDraws;
                        }
                        return false;
                    }
                    if (match.Outcome == UpperHudMatchOutcome::Relocate && match.Region != nullptr) {
                        ApplyUpperHudRelocation(*match.Region, static_cast<uint8_t>(rows.FirstRow + 1U),
                                                true, match.NudgeX, match.NudgeY);
                        return true;
                    }
                    if (TryApplyUpperModalPanelTransform(left, right, top, bottom,
                                                         static_cast<uint8_t>(rows.FirstRow + 1U), true)) {
                        return true;
                    }
                    NoteUpperPassOverlayBounds(left, right, top, bottom);
                    if (TryApplyUpperDialogTransform(left, right, top, bottom,
                                                     static_cast<uint8_t>(rows.FirstRow + 1U), true)) {
                        return true;
                    }
                    NoteUpperUiBounds(left, right, top, bottom, 0.0F);
                }
            }
            mQueue.SetNextDrawWidescreen(1U, 0.0F);
            mQueue.ScaleNextDrawVertexUniformRow(static_cast<uint8_t>(rows.FirstRow + 1U),
                                                 1.0F / mWideFactor);
            if (!isDepthlessColorOverlay) {
                mSawUpper3dSceneDraw.store(true, std::memory_order_relaxed);
                mCurrentUpper3dSceneSeen = true;
            }
            ++mStats.UpperPerspectiveDraws;
            return true;
        }

        // 2D orthographic upper-screen draw: full-screen fades/wipes stretch
        // edge-to-edge; corner HUD elements anchor to 16:9 sides; dialogue
        // boxes and centred UI keep native 1:1 proportions centred.
        float left = 0.0F, right = 400.0F, top = 0.0F, bottom = 240.0F;
        if (MeasureOrthoScreenBounds(registers, shader, floatUniforms, defaultAttrs,
                                     indexed, pagedRegisters, posInfo,
                                     left, right, top, bottom)) {
            if (left <= 6.0F && right >= 394.0F && top <= 6.0F && bottom >= 234.0F) {
                if (mUpperTransfersThisFrame == 0U && isDepthlessColorOverlay &&
                    IsAlphaBlendedDimQuad(registers)) {
                    mUpperDimScrimSeenThisPass = true;
                }
                mQueue.SetNextDrawWidescreen(1U, 0.0F);
                ++mStats.UpperOrthoStretchedDraws;
            } else {
                const UpperHudMatch match = MatchUpperHudRegion(
                    registers, left, right, top, bottom, isDepthlessColorOverlay);
                if (match.Outcome == UpperHudMatchOutcome::Drop) {
                    if (match.FromHideHud) {
                        ++mStats.HiddenUpperHudDraws;
                    } else {
                        ++mStats.SuppressedUpperHudDraws;
                    }
                    return false;
                }
                if (match.Outcome == UpperHudMatchOutcome::Relocate && match.Region != nullptr) {
                    ApplyUpperHudRelocation(*match.Region, 0U, false, match.NudgeX, match.NudgeY);
                    return true;
                }
                if (isDepthlessColorOverlay &&
                    TryApplyUpperModalPanelTransform(left, right, top, bottom, 0U, false)) {
                    return true;
                }
                NoteUpperPassOverlayBounds(left, right, top, bottom);
                if (isDepthlessColorOverlay &&
                    TryApplyUpperDialogTransform(left, right, top, bottom, 0U, false)) {
                    return true;
                }
                float upperWideSide = 0.0F;
                if (right <= 170.0F && left >= -20.0F) {
                    // High-Y end of rotated 240x400 target = presented left edge (+1).
                    upperWideSide = -1.0F;
                    mQueue.SetNextDrawWidescreen(2U, 1.0F);
                    ++mStats.UpperOrthoLeftDraws;
                } else if (left >= 230.0F && right <= 420.0F) {
                    // Low-Y end of rotated 240x400 target = presented right edge (-1).
                    upperWideSide = 1.0F;
                    mQueue.SetNextDrawWidescreen(2U, -1.0F);
                    ++mStats.UpperOrthoRightDraws;
                } else {
                    mQueue.SetNextDrawWidescreen(2U, 0.0F);
                    ++mStats.UpperOrthoCenteredDraws;
                }
                NoteUpperUiBounds(left, right, top, bottom, upperWideSide);
            }
        } else {
            mQueue.SetNextDrawWidescreen(2U, 0.0F);
            ++mStats.UpperOrthoCenteredDraws;
        }
        return true;
    }

    enum class UpperHudMatchOutcome : uint8_t {
        NoMatch = 0,
        Relocate = 1,
        Drop = 2,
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

    [[nodiscard]] static bool IsAlphaBlendedDimQuad(
        const std::array<uint32_t, 0x300>& registers) noexcept {
        // PICA 0x100 bit 8 = alpha blend enabled (vs logic op);
        // 0x101 bits 20..23 = dst RGB blend factor (0 = Zero = opaque overwrite).
        const bool blendEnabled = (registers[0x100U] & 0x100U) != 0U;
        const uint32_t dstRgb = (registers[0x101U] >> 20U) & 0xFU;
        return blendEnabled && dstRgb != 0U;
    }

    void NoteUpperPassOverlayBounds(float left, float right, float top, float bottom) noexcept {
        const float drawW = right - left;
        const float drawH = bottom - top;
        if (!(drawW > 0.0F && drawH > 0.0F)) {
            return;
        }
        if (mUpperTransfersThisFrame == 0U && mUpperDimScrimSeenThisPass &&
            drawW >= 120.0F && drawW < 380.0F && drawH >= 28.0F && drawH < 210.0F) {
            mUpperPauseMenuSeenThisPass = true;
        }
        if (drawW >= 200.0F && drawH >= 48.0F && drawH < 210.0F) {
            mUpperWideOverlaySeenThisPass = true;
        }
        if (mUpperTransfersThisFrame == 0U &&
            drawW >= 180.0F && drawH >= 42.0F && drawH < 210.0F) {
            if (top >= 40.0F && bottom >= 165.0F) {
                mUpperBottomDialogSeenThisPass = true;
            }
            if (top <= 75.0F && bottom <= 190.0F) {
                mUpperTopDialogSeenThisPass = true;
            }
        }
    }

    [[nodiscard]] UpperHudMatch MatchUpperHudRegion(
        const std::array<uint32_t, 0x300>& registers,
        float left, float right, float top, float bottom,
        bool isDepthlessColorOverlay) const noexcept {
        if (mUpperHudRegionCount == 0U) {
            return {};
        }
        const float drawW = right - left;
        const float drawH = bottom - top;
        if (!(drawW > 0.0F && drawH > 0.0F)) {
            return {};
        }
        const bool textured = (registers[0x080U] & 0x07U) != 0U;
        const uint32_t tex0Dim = registers[0x082U];
        const uint16_t tex0W = static_cast<uint16_t>((tex0Dim >> 16U) & 0x7FFU);
        const uint16_t tex0H = static_cast<uint16_t>(tex0Dim & 0x7FFU);
        const bool hideHud = mHideHud.load(std::memory_order_relaxed);
        const bool modalHideHud = mModalHideUpperHud.load(std::memory_order_relaxed);
        const bool relocateEnabled = mUpperHudRelocateEnabled.load(std::memory_order_relaxed);
        const bool lowerComposed = mLowerHudComposeEnabled.load(std::memory_order_relaxed);
        const bool topDialog = mUpperTopDialogSeenThisPass ||
                               mUpperTopDialogActive.load(std::memory_order_relaxed);
        const bool bottomDialog = mUpperBottomDialogSeenThisPass ||
                                  mUpperBottomDialogActive.load(std::memory_order_relaxed);
        constexpr float kTol = 2.5F;
        // Gameplay overlays on some titles shift upper HUD widgets upward to
        // clear a bottom description bar; allow extra vertical headroom while
        // hiding upper HUD behind an active centered gameplay modal.
        constexpr float kModalShiftUpTol = 38.0F;
        for (uint8_t ri = 0U; ri < mUpperHudRegionCount; ++ri) {
            const auto& r = mUpperHudRegions[ri];
            if (r.DepthlessOnly && !isDepthlessColorOverlay) {
                continue;
            }
            if (r.TexturedOnly && !textured) {
                continue;
            }
            if (r.RequiredTextureWidth != 0U && tex0W != r.RequiredTextureWidth) {
                continue;
            }
            if (r.RequiredTextureHeight != 0U && tex0H != r.RequiredTextureHeight) {
                continue;
            }
            const float topLimit =
                (modalHideHud && r.HideWithHud) ? (r.SrcTop - kModalShiftUpTol - kTol)
                                                : (r.SrcTop - kTol);
            if (left < r.SrcLeft - kTol || right > r.SrcRight + kTol ||
                top < topLimit || bottom > r.SrcBottom + kTol ||
                drawW > r.MaxDrawWidth || drawH > r.MaxDrawHeight ||
                drawW < r.MinDrawWidth || drawH < r.MinDrawHeight) {
                continue;
            }
            if (modalHideHud && r.HideWithHud) {
                return {UpperHudMatchOutcome::Drop, &r, 0.0F, 0.0F, true};
            }
            const bool wideOverlayActive =
                mUpperWideOverlaySeenThisPass || mUpperBottomDialogSeenThisPass || mUpperTopDialogSeenThisPass;
            if (hideHud && r.HideWithHud && !(r.SuppressDuringWideOverlay && wideOverlayActive)) {
                return {UpperHudMatchOutcome::Drop, &r, 0.0F, 0.0F, true};
            }
            if (r.Action == UpperHudAction::Suppress) {
                if (!r.RequiresLowerHudComposed || lowerComposed) {
                    return {UpperHudMatchOutcome::Drop, &r, 0.0F, 0.0F, false};
                }
                continue;
            }
            if (!relocateEnabled) {
                continue;
            }
            if (r.SuppressDuringWideOverlay && wideOverlayActive) {
                continue;
            }
            float nudgeX = 0.0F;
            float nudgeY = 0.0F;
            if (!EvaluateDialogReaction(r.DialogReaction, r.DialogNudgeX, r.DialogNudgeY,
                                        topDialog, bottomDialog, nudgeX, nudgeY)) {
                return {UpperHudMatchOutcome::Drop, &r, 0.0F, 0.0F, false};
            }
            return {UpperHudMatchOutcome::Relocate, &r, nudgeX, nudgeY, false};
        }
        return {};
    }

    void ApplyUpperHudRelocation(const CtrTitleProfile::UpperHudRegion& r,
                                 uint8_t projWideRow,
                                 bool isPerspective,
                                 float nudgeX = 0.0F,
                                 float nudgeY = 0.0F) noexcept {
        const float hudScale = HudScale();
        const CtrScreenPoint target = ScaleCtrHudCornerTarget(
            r.TargetX + nudgeX, r.TargetY + nudgeY, r.WideSide, hudScale);
        CtrUpperScreenPlacement placement{};
        placement.Moves = true;
        placement.Scale = r.Scale * hudScale;
        placement.AnchorX = r.AnchorX;
        placement.AnchorY = r.AnchorY;
        placement.TargetX = target.X;
        placement.TargetY = target.Y;
        placement.WideSide = r.WideSide;
        const auto placed = CtrUpperScreenViewportFor(
            placement, isPerspective ? mWideFactor : 1.0F);
        Sm3dlPicaViewportState viewport = mScratchState.Viewport;
        viewport.CornerX = placed.CornerX;
        viewport.CornerY = placed.CornerY;
        viewport.HalfWidth = placed.HalfWidth;
        viewport.HalfHeight = placed.HalfHeight;
        mQueue.SetNextDrawViewport(viewport);
        {
            const float factor = isPerspective ? mWideFactor : 1.0F;
            const float effFactor = factor > 1.0F ? factor : 1.0F;
            const float halfUpper = kCtrUpperScreenWidth * 0.5F;
            const auto upperFloatAt = [&](float s) noexcept {
                const CtrScreenPoint t = ScaleCtrHudCornerTarget(
                    r.TargetX + nudgeX, r.TargetY + nudgeY, r.WideSide, s);
                const float sc = r.Scale * s;
                const float effTx = t.X + r.WideSide * (effFactor - 1.0F) * halfUpper;
                const float cx = kCtrUpperScreenHeight - t.Y - sc * (kCtrUpperScreenHeight - r.AnchorY);
                const float cy = (halfUpper - effTx - sc * (halfUpper - r.AnchorX)) / effFactor +
                                 halfUpper * (1.0F - sc);
                return std::array<float, 4>{kCtrTargetHalfWidth * sc, kCtrUpperTargetHalfHeight * sc, cx, cy};
            };
            StageHudViewportLinear(viewport, upperFloatAt(1.0F), upperFloatAt(0.75F), true);
        }
        if (isPerspective) {
            mQueue.SetNextDrawWidescreen(1U, 0.0F);
            mQueue.ScaleNextDrawVertexUniformRow(projWideRow, 1.0F / mWideFactor);
        } else {
            mQueue.SetNextDrawWidescreen(2U, -r.WideSide);
        }
        if (r.ClipToSourceRegion) {
            const auto clampPx = [](float v, float limit) -> uint16_t {
                return static_cast<uint16_t>(std::clamp(v, 0.0F, limit));
            };
            Sm3dlPicaScissorState clip{};
            clip.Mode = Sm3dlPicaScissorMode::Include;
            clip.X1 = clampPx(std::floor(kCtrUpperScreenHeight - r.SrcBottom),
                              kCtrUpperScreenHeight - 1.0F);
            clip.X2 = clampPx(std::ceil(kCtrUpperScreenHeight - r.SrcTop),
                              kCtrUpperScreenHeight - 1.0F);
            clip.Y1 = clampPx(std::floor(kCtrUpperScreenWidth - r.SrcRight),
                              kCtrUpperScreenWidth - 1.0F);
            clip.Y2 = clampPx(std::ceil(kCtrUpperScreenWidth - r.SrcLeft),
                              kCtrUpperScreenWidth - 1.0F);
            mQueue.SetNextDrawSourceClip(clip);
        }
        mQueue.SetNextDrawDecodedState(&mScratchState);
        ++mStats.RelocatedUpperHudDraws;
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

    bool TryApplyUpperModalPanelTransform(float left, float right, float top, float bottom,
                                          uint8_t projWideRow, bool isPerspective) noexcept {
        if (!mUpperModalPanelTransform.Valid()) {
            return false;
        }
        const uint8_t tab = mActiveModalTab.load(std::memory_order_relaxed);
        if (tab >= 8U || (mUpperModalPanelTransform.ActiveTabMask & static_cast<uint8_t>(1U << tab)) == 0U) {
            return false;
        }
        const float drawW = right - left;
        const float drawH = bottom - top;
        if (!(drawW > 0.0F && drawH > 0.0F) || (drawW >= 390.0F && drawH >= 230.0F)) {
            return false;
        }
        const auto& cfg = mUpperModalPanelTransform;
        constexpr float kTol = 2.5F;
        if (left < cfg.SrcLeft - kTol || right > cfg.SrcRight + kTol ||
            top < cfg.SrcTop - kTol || bottom > cfg.SrcBottom + kTol) {
            return false;
        }
        if (mUpperTransfersThisFrame == 0U &&
            drawW >= cfg.MinProbeWidth && drawH >= cfg.MinProbeHeight) {
            mUpperModalPanelSeenThisPass = true;
        }
        CtrUpperScreenPlacement placement{};
        placement.Moves = true;
        placement.Scale = cfg.Scale;
        placement.AnchorX = cfg.AnchorX;
        placement.AnchorY = cfg.AnchorY;
        placement.TargetX = cfg.TargetX;
        placement.TargetY = cfg.TargetY;
        placement.WideSide = cfg.WideSide;
        const auto placed = CtrUpperScreenViewportFor(
            placement, isPerspective ? mWideFactor : 1.0F);
        Sm3dlPicaViewportState viewport = mScratchState.Viewport;
        viewport.CornerX = placed.CornerX;
        viewport.CornerY = placed.CornerY;
        viewport.HalfWidth = placed.HalfWidth;
        viewport.HalfHeight = placed.HalfHeight;
        mQueue.SetNextDrawViewport(viewport);
        if (isPerspective) {
            mQueue.SetNextDrawWidescreen(1U, 0.0F);
            mQueue.ScaleNextDrawVertexUniformRow(projWideRow, 1.0F / mWideFactor);
        } else {
            mQueue.SetNextDrawWidescreen(2U, -cfg.WideSide);
        }
        mQueue.SetNextDrawDecodedState(&mScratchState);
        ++mStats.TransformedUpperDialogDraws;
        return true;
    }

    bool TryApplyUpperDialogTransform(float left, float right, float top, float bottom,
                                      uint8_t projWideRow, bool isPerspective) noexcept {
        if (!mUpperDialogTransform.Valid()) {
            return false;
        }
        const float drawW = right - left;
        const float drawH = bottom - top;
        if (!(drawW > 0.0F && drawH > 0.0F) || (drawW >= 390.0F && drawH >= 230.0F)) {
            return false;
        }
        const auto& cfg = mUpperDialogTransform;
        constexpr float kTol = 2.5F;
        const bool bottomActive = mUpperBottomDialogSeenThisPass ||
                                  mUpperBottomDialogActive.load(std::memory_order_relaxed);
        const bool topActive = cfg.ApplyToTopDialog && cfg.TopSrcBottom > cfg.TopSrcTop &&
                               (mUpperTopDialogSeenThisPass ||
                                mUpperTopDialogActive.load(std::memory_order_relaxed));
        float anchorY = 0.0F;
        float targetY = 0.0F;
        bool matched = false;
        if (bottomActive &&
            left >= cfg.SrcLeft - kTol && right <= cfg.SrcRight + kTol &&
            top >= cfg.SrcTop - kTol && bottom <= cfg.SrcBottom + kTol) {
            anchorY = cfg.AnchorY;
            targetY = cfg.TargetY;
            matched = true;
        } else if (topActive &&
                   left >= cfg.SrcLeft - kTol && right <= cfg.SrcRight + kTol &&
                   top >= cfg.TopSrcTop - kTol && bottom <= cfg.TopSrcBottom + kTol) {
            anchorY = cfg.TopAnchorY;
            targetY = cfg.TopTargetY;
            matched = true;
        }
        if (!matched) {
            return false;
        }
        CtrUpperScreenPlacement placement{};
        placement.Moves = true;
        placement.Scale = cfg.Scale;
        placement.AnchorX = cfg.AnchorX;
        placement.AnchorY = anchorY;
        placement.TargetX = cfg.TargetX;
        placement.TargetY = targetY;
        placement.WideSide = 0.0F;
        const auto placed = CtrUpperScreenViewportFor(
            placement, isPerspective ? mWideFactor : 1.0F);
        Sm3dlPicaViewportState viewport = mScratchState.Viewport;
        viewport.CornerX = placed.CornerX;
        viewport.CornerY = placed.CornerY;
        viewport.HalfWidth = placed.HalfWidth;
        viewport.HalfHeight = placed.HalfHeight;
        mQueue.SetNextDrawViewport(viewport);
        if (isPerspective) {
            mQueue.SetNextDrawWidescreen(1U, 0.0F);
            mQueue.ScaleNextDrawVertexUniformRow(projWideRow, 1.0F / mWideFactor);
        } else {
            mQueue.SetNextDrawWidescreen(2U, 0.0F);
        }
        mQueue.SetNextDrawDecodedState(&mScratchState);
        const float tLeft = cfg.TargetX + (left - cfg.AnchorX) * cfg.Scale;
        const float tRight = cfg.TargetX + (right - cfg.AnchorX) * cfg.Scale;
        const float tTop = targetY + (top - anchorY) * cfg.Scale;
        const float tBottom = targetY + (bottom - anchorY) * cfg.Scale;
        NoteUpperUiBounds(tLeft, tRight, tTop, tBottom, 0.0F);
        ++mStats.TransformedUpperDialogDraws;
        return true;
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
                           float upperWideSide = 0.0F) noexcept {
        if (mLowerHudRegionCount == 0U || right <= left || bottom <= top) {
            return;
        }
        // Only record during the first upper-screen pass before composition.
        if (mUpperTransfersThisFrame != 0U) {
            return;
        }
        constexpr float kOverlapMargin = 2.0F;
        const float hudScale = HudScale();
        const float wideMargin = (mWideFactor - 1.0F) * 200.0F;
        const float uLeft = left + wideMargin * upperWideSide;
        const float uRight = right + wideMargin * upperWideSide;
        const bool topDialog = mUpperTopDialogActive.load(std::memory_order_relaxed);
        const bool bottomDialog = mUpperBottomDialogActive.load(std::memory_order_relaxed);
        for (uint8_t ri = 0U; ri < mLowerHudRegionCount; ++ri) {
            const auto& r = mLowerHudRegions[ri];
            if (!r.YieldToUpperUi) {
                continue;
            }
            float nudgeX = 0.0F;
            float nudgeY = 0.0F;
            if (!EvaluateDialogReaction(r.DialogReaction, r.DialogNudgeX, r.DialogNudgeY,
                                        topDialog, bottomDialog, nudgeX, nudgeY)) {
                continue;
            }
            const CtrScreenPoint target = ScaleCtrHudCornerTarget(
                r.TargetX + nudgeX, EffectiveLowerTargetY(r) + nudgeY, r.WideSide, hudScale);
            const float scale = r.Scale * hudScale;
            const float dstShift = wideMargin * r.WideSide;
            const float dstLeft = target.X + (r.SrcLeft - r.AnchorX) * scale + dstShift;
            const float dstRight = target.X + (r.SrcRight - r.AnchorX) * scale + dstShift;
            const float dstTop = target.Y + (r.SrcTop - r.AnchorY) * scale;
            const float dstBottom = target.Y + (r.SrcBottom - r.AnchorY) * scale;
            if (uRight > dstLeft - kOverlapMargin && uLeft < dstRight + kOverlapMargin &&
                bottom > dstTop - kOverlapMargin && top < dstBottom + kOverlapMargin) {
                mCurrentUpperUiOverlapMask |= static_cast<uint8_t>(1U << ri);
                if (r.YieldGroup != 0U) {
                    for (uint8_t rj = 0U; rj < mLowerHudRegionCount; ++rj) {
                        if (mLowerHudRegions[rj].YieldGroup == r.YieldGroup) {
                            mCurrentUpperUiOverlapMask |= static_cast<uint8_t>(1U << rj);
                        }
                    }
                }
            }
        }
    }

    void UpdateLowerClassifiers(uint32_t draws, uint8_t matchedHudMask,
                                uint8_t autoProbeHits, uint8_t quickTapProbeHits) noexcept {
        if (mLowerAutoModeRuleCount > 0U) {
            int rawWinner = -1;
            for (uint8_t i = 0U; i < mLowerAutoModeRuleCount; ++i) {
                const auto& rule = mLowerAutoModeRules[i];
                const bool needsProbe = rule.HasProbeRect() || rule.RequiredTextureWidth != 0U ||
                                        rule.RequiredTextureHeight != 0U;
                const bool probeOk = !needsProbe || ((autoProbeHits & static_cast<uint8_t>(1U << i)) != 0U);
                const bool hudOk = !rule.RequireNoLowerHudMatch || (matchedHudMask == 0U);
                const bool countOk = draws >= rule.MinTexturedDraws && draws <= rule.MaxTexturedDraws;
                if (rule.Valid() && probeOk && hudOk && countOk) {
                    rawWinner = static_cast<int>(i);
                    break;
                }
            }
            int active = mActiveAutoModeIndex.load(std::memory_order_relaxed);
            for (uint8_t i = 0U; i < mLowerAutoModeRuleCount; ++i) {
                if (static_cast<int>(i) == rawWinner) {
                    if (mAutoModeEnterStreaks[i] < 255U) ++mAutoModeEnterStreaks[i];
                    mAutoModeExitStreaks[i] = 0U;
                } else {
                    mAutoModeEnterStreaks[i] = 0U;
                    if (static_cast<int>(i) == active && mAutoModeExitStreaks[i] < 255U) {
                        ++mAutoModeExitStreaks[i];
                    }
                }
            }
            if (active >= 0 && active < static_cast<int>(mLowerAutoModeRuleCount)) {
                const auto& activeRule = mLowerAutoModeRules[active];
                const bool fastHudExit =
                    activeRule.RequireNoLowerHudMatch && matchedHudMask != 0U;
                const uint8_t exitNeed = fastHudExit ? 1U : std::max<uint8_t>(1U, activeRule.ExitStreak);
                if (mAutoModeExitStreaks[active] >= exitNeed) {
                    mAutoModeExitStreaks[active] = 0U;
                    active = -1;
                }
            }
            if (rawWinner >= 0 && rawWinner != active) {
                const bool blockedSubtitlePreempt =
                    active >= 0 &&
                    mLowerAutoModeRules[active].Action == LowerScreenAutoAction::AutoModal &&
                    mLowerAutoModeRules[rawWinner].Action == LowerScreenAutoAction::SubtitleStrip;
                if (!blockedSubtitlePreempt) {
                    const uint8_t enterNeed = std::max<uint8_t>(1U, mLowerAutoModeRules[rawWinner].EnterStreak);
                    if (mAutoModeEnterStreaks[rawWinner] >= enterNeed) {
                        if (active >= 0) {
                            mAutoModeExitStreaks[active] = 0U;
                        }
                        active = rawWinner;
                    }
                }
            }
            mActiveAutoModeIndex.store(active, std::memory_order_relaxed);
        }

        if (mLowerQuickTapRuleCount > 0U) {
            int rawWinner = -1;
            for (uint8_t i = 0U; i < mLowerQuickTapRuleCount; ++i) {
                const auto& rule = mLowerQuickTapRules[i];
                const bool probeOk = !rule.HasProbeRect() || ((quickTapProbeHits & static_cast<uint8_t>(1U << i)) != 0U);
                const bool hudOk = !rule.RequireNoLowerHudMatch || (matchedHudMask == 0U);
                const bool countOk = draws >= rule.MinTotalDraws && draws <= rule.MaxTotalDraws;
                if (rule.Valid() && probeOk && hudOk && countOk) {
                    rawWinner = static_cast<int>(i);
                    break;
                }
            }
            int active = mActiveQuickTapIndex.load(std::memory_order_relaxed);
            for (uint8_t i = 0U; i < mLowerQuickTapRuleCount; ++i) {
                if (static_cast<int>(i) == rawWinner) {
                    if (mQuickTapEnterStreaks[i] < 255U) ++mQuickTapEnterStreaks[i];
                    mQuickTapExitStreaks[i] = 0U;
                } else {
                    mQuickTapEnterStreaks[i] = 0U;
                    if (static_cast<int>(i) == active && mQuickTapExitStreaks[i] < 255U) {
                        ++mQuickTapExitStreaks[i];
                    }
                }
            }
            if (active >= 0 && active < static_cast<int>(mLowerQuickTapRuleCount)) {
                const uint8_t exitNeed = std::max<uint8_t>(1U, mLowerQuickTapRules[active].ExitStreak);
                if (mQuickTapExitStreaks[active] >= exitNeed) {
                    mQuickTapExitStreaks[active] = 0U;
                    active = -1;
                }
            }
            if (rawWinner >= 0 && rawWinner != active) {
                const uint8_t enterNeed = std::max<uint8_t>(1U, mLowerQuickTapRules[rawWinner].EnterStreak);
                if (mQuickTapEnterStreaks[rawWinner] >= enterNeed) {
                    if (active >= 0) {
                        mQuickTapExitStreaks[active] = 0U;
                    }
                    active = rawWinner;
                }
            }
            mActiveQuickTapIndex.store(active, std::memory_order_relaxed);
        }
    }

    void StageHudViewportLinear(const Sm3dlPicaViewportState& expectedViewport,
                                const std::array<float, 4>& vpAt1,
                                const std::array<float, 4>& vpAt075,
                                bool hideable) noexcept {
        constexpr float kInvDelta = 1.0F / (1.0F - 0.75F);
        const bool scales =
            std::fabs(vpAt1[0] - vpAt075[0]) > 1.0e-4F ||
            std::fabs(vpAt1[1] - vpAt075[1]) > 1.0e-4F ||
            std::fabs(vpAt1[2] - vpAt075[2]) > 1.0e-4F ||
            std::fabs(vpAt1[3] - vpAt075[3]) > 1.0e-4F;
        if (!scales && !hideable) return;
        CtrHudViewportTag tag{};
        tag.ExpectedViewport = expectedViewport;
        tag.Linear.Active = true;
        tag.Linear.Hideable = hideable;
        tag.Linear.MaxScale = kCtrHudMaxScale;
        tag.Linear.RefHalfWidth = vpAt1[0];
        tag.Linear.RefHalfHeight = vpAt1[1];
        tag.Linear.RefCornerX = vpAt1[2];
        tag.Linear.RefCornerY = vpAt1[3];
        if (scales) {
            tag.Linear.SlopeHalfWidth = (vpAt1[0] - vpAt075[0]) * kInvDelta;
            tag.Linear.SlopeHalfHeight = (vpAt1[1] - vpAt075[1]) * kInvDelta;
            tag.Linear.SlopeCornerX = (vpAt1[2] - vpAt075[2]) * kInvDelta;
            tag.Linear.SlopeCornerY = (vpAt1[3] - vpAt075[3]) * kInvDelta;
        }
        mStagedHudViewportTag = tag;
    }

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
        if (!rawSubmit(error)) {
            if (pushedTag) {
                std::lock_guard guard(mHudTagMutex);
                if (!mPendingHudTags.empty() && mPendingHudTags.back().DrawOrdinal == ordinal) {
                    mPendingHudTags.pop_back();
                }
            }
            return false;
        }
        ++mSubmittedDrawOrdinal;
        return true;
    }

    Sm3dlNativePicaSubmissionQueue& mQueue;
    const Sm3dlPicaPhysicalMemoryView& mMemory;
    float mWideFactor = 1.0F;
    CtrWidescreenFilterStats mStats{};
    std::vector<CachedProjection> mProjectionCache;
    Sm3dlPicaDecodedDrawState mScratchState{};
    std::array<uint32_t, 0x300> mScratchRegisters{};
    std::array<std::array<float, 4>, 96> mScratchFloatUniforms{};
    std::array<CtrTitleProfile::LowerHudRegion, CtrTitleProfile::kMaxLowerHudRegions> mLowerHudRegions{};
    uint8_t mLowerHudRegionCount = 0U;
    uint32_t mLowerHudMinLowerDraws = 0U;
    std::atomic<bool> mLowerHudComposeEnabled{false};
    std::array<CtrTitleProfile::UpperHudRegion, CtrTitleProfile::kMaxUpperHudRegions> mUpperHudRegions{};
    uint8_t mUpperHudRegionCount = 0U;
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
    bool mDebugLog = false;
    bool mDebugDumpThisPass = false;
    uint32_t mDebugDumpsRemaining = 6U;
    uint64_t mLowerTransferCount = 0U;
    uint32_t mUpperTransfersThisFrame = 0U;
    uint32_t mUpperTransfersPerFrame = 0U;
    int32_t mLowerBaseCornerX = 0;
    int32_t mLowerBaseCornerY = 0;
    std::optional<uint32_t> mLastUpperColorPhys;
    std::optional<uint32_t> mLowerPassColorPhys;
    bool mSawLowerPassToSameTarget = false;
    std::optional<Sm3dlPicaDisplayTransfer> mWithheldUpperTransfer;
    uint32_t mComposedColorPhys = 0U;
    bool mHeldFillActive = false;
    bool mComposingLowerPass = false;
    bool mEmittedSubtitleScrimThisPass = false;
    float mSubtitleScrimFade = 0.0F;
    bool mSkippingRightEye = false;
    uint32_t mRightEyeSkipInputAddr = 0U;
    bool mUpperWideOverlaySeenThisPass = false;
    bool mUpperBottomDialogSeenThisPass = false;
    bool mUpperTopDialogSeenThisPass = false;
    bool mUpperModalPanelSeenThisPass = false;
    bool mUpperDimScrimSeenThisPass = false;
    bool mUpperPauseMenuSeenThisPass = false;
    std::atomic<bool> mUpperBottomDialogActive{false};
    std::atomic<bool> mUpperTopDialogActive{false};
    std::atomic<bool> mUpperModalPanelActive{false};
    std::atomic<bool> mUpperPauseDimActive{false};
    uint8_t mCurrentUpperUiOverlapMask = 0U;
    uint8_t mComposedUpperUiOverlapMask = 0U;
    uint32_t mCurrentLowerTexturedDraws = 0U;
    uint32_t mCurrentLowerNonBackdropDraws = 0U;
    uint8_t mCurrentLowerMatchedHudMask = 0U;
    uint8_t mCurrentAutoModeProbeHits = 0U;
    uint8_t mCurrentQuickTapProbeHits = 0U;
    uint8_t mCurrentSubtitleContentMask = 0U;
    std::array<float, CtrTitleProfile::kMaxLowerAutoModeRules> mCurrentSubtitleMinTop{};
    std::array<float, CtrTitleProfile::kMaxLowerAutoModeRules> mCurrentSubtitleMaxBottom{};
    std::atomic<uint32_t> mLastLowerTexturedDraws{0U};
    std::atomic<uint32_t> mLastLowerNonBackdropDraws{0U};
    std::atomic<uint8_t> mLastMatchedLowerHudMask{0U};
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
    bool mCurrentUpper3dSceneSeen = false;
    std::atomic<uint32_t> mEmptyLowerTransferStreak{0U};
    std::atomic<uint64_t> mHudTagEpoch{1U};
    uint64_t mSubmittedDrawOrdinal = 0U;
    std::optional<CtrHudViewportTag> mStagedHudViewportTag;
    mutable std::mutex mHudTagMutex;
    std::deque<CtrHudViewportTag> mPendingHudTags;
};

} // namespace Sm3dlNativeGame
