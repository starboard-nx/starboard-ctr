#include "ctr_widescreen_filter.h"

namespace Sm3dlNativeGame {

void CtrWidescreenFilter::ApplyProfileLayout(const CtrTitleProfile& profile) noexcept {
    SetLowerHudRegions(profile.LowerHudRegions.data(), profile.LowerHudRegionCount,
                       profile.LowerHudMinLowerDraws);
    SetLowerHudRequiresUpper3dScene(profile.LowerHudRequiresUpper3dScene);
    SetLowerHudSuppressOnFullscreenFade(profile.LowerHudSuppressOnFullscreenFade);
    SetLowerHudSuppressOnLowerDimOverlay(profile.LowerHudSuppressOnLowerDimOverlay);
    SetAllowPassthroughUpper2d(profile.AllowPassthroughUpper2d);
    SetStretchDepthTestedOrthoDraws(profile.StretchDepthTestedOrthoDraws);
    SetUpperDimModalScale(profile.UpperDimModalScale);
    SetUpperHudRegions(profile.UpperHudRegions.data(), profile.UpperHudRegionCount);
    SetLowerPopupTransform(profile.PopupTransform);
    SetUpperDialogTransform(profile.DialogTransform);
    SetUpperModalPanelTransform(profile.ModalPanelTransform);
}

void CtrWidescreenFilter::EmitUiDrawDump(const std::array<uint32_t, 0x300>& registers,
                                         const char* pass, const char* action, int32_t ruleIdx,
                                         float left, float top, float right, float bottom,
                                         bool hasDst, float dstLeft, float dstTop,
                                         float dstRight, float dstBottom,
                                         float wideSide, bool wideStretch) noexcept {
    if (!mUiDrawDumper.FrameActive()) return;
    UiDrawDumpRecord rec{};
    rec.Frame = mUiDumpFrame;
    rec.Pass = pass;
    rec.DrawIdx = mUiDumpDrawIdx++;
    rec.Is3d = false;
    rec.Action = action;
    rec.RuleIdx = ruleIdx;
    rec.Src = {left, top, right, bottom};
    rec.HasDst = hasDst;
    rec.Dst = {dstLeft, dstTop, dstRight, dstBottom};
    rec.WideSide = wideSide;
    rec.WideStretch = wideStretch;
    const uint32_t tex0Dim = registers[0x082U];
    rec.Tex0Width = static_cast<uint16_t>((tex0Dim >> 16U) & 0x7FFU);
    rec.Tex0Height = static_cast<uint16_t>(tex0Dim & 0x7FFU);
    rec.Tex0Addr = registers[0x085U];
    rec.VertexCount = mDecodedTracker.State().VertexInput.VertexCount;
    rec.DepthTest = (registers[0x107U] & 0x0001U) != 0U;
    rec.AlphaBlend = (registers[0x100U] & 0x0100U) != 0U;
    rec.ProbesMask = mCurrentUpperProbeMask;
    mUiDrawDumper.Record(rec);
}

void CtrWidescreenFilter::Reset() noexcept {
    if (mHeldFillActive) {
        mQueue.DiscardHeldColorFill();
        mHeldFillActive = false;
    }
    mWithheldUpperTransfer.reset();
    PublishWithheldUpperTransfer(mWithheldUpperTransfer);
    mComposedColorPhys = 0U;
    mComposingLowerPass = false;
    mComposedLowerScratchDrawn = false;
    mEmittedSubtitleScrimThisPass = false;
    mSubtitleScrimFade = 0.0F;
    mSkippingRightEye = false;
    mRightEyeSkipInputAddr = 0U;
    DisarmInterleavedRightEyeSkip(false);
    mInterleavedRightEyeUnsafe = false;
    mUpperWideOverlaySeenThisPass = false;
    mUpperBottomDialogSeenThisPass = false;
    mUpperTopDialogSeenThisPass = false;
    mUpperCenterDialogSeenThisPass = false;
    mUpperModalPanelSeenThisPass = false;
    mUpperModalSuppressGracePasses = 0U;
    mUpperDimScrimSeenThisPass = false;
    mUpperPostDialogDimScrimSeenThisPass = false;
    mUpperFullscreenFadeCoverSeenThisPass = false;
    mUpperOpaqueFullscreenFadeSeenThisPass = false;
    mUpperSolidBlackoutSeenThisPass = false;
    mUpperFadeAlphaThisPass = 0.0F;
    mUpperFullscreenFadeActive.store(false, std::memory_order_relaxed);
    mUpperOpaqueFullscreenFadeActive.store(false, std::memory_order_relaxed);
    mUpperSolidBlackoutActive.store(false, std::memory_order_relaxed);
    mUpperFadeAlpha.store(0.0F, std::memory_order_relaxed);
    mUpperPauseMenuSeenThisPass = false;
    mUpperCenterModalSeenThisPass = false;
    mUpperBandDialogSeenThisPass = false;
    mUpperBandDialogActive.store(false, std::memory_order_relaxed);
    mUpperDialogTransformHeldThisPass = false;
    mUpperDialogTransformHeldLastPass = false;
    mUpperBottomDialogGracePasses = 0U;
    mUpperTopDialogGracePasses = 0U;
    mUpperCenterDialogGracePasses = 0U;
    mCurrentUpperProbeMask = 0U;
    mLastUpperProbeMask = 0U;
    mCurrentLowerPopupActive = false;
    mCurrentLowerDimOverlaySeen = false;
    mLastLowerDimOverlaySeen = false;
    mCurrentUpperXScale = 1.0F;
    mLastUpperXScale = (mUpperTargetWidth >= 480U) ? 2.0F : 1.0F;
    mLatchedLowerPopupAnchorValid = false;
    mLatchedLowerPopupAnchorCx = 0.0F;
    mLatchedLowerPopupAnchorCy = 0.0F;
    mLastLowerPopupSrcPacked.store(0U, std::memory_order_relaxed);
    mLastLowerPopupDstPacked.store(0U, std::memory_order_relaxed);
    mLowerHudAbsentFrames.store(255U, std::memory_order_relaxed);
    mLowerMenuShown.store(false, std::memory_order_relaxed);
    mUpperWideOverlayActive.store(false, std::memory_order_relaxed);
    mUpperBottomDialogActive.store(false, std::memory_order_relaxed);
    mUpperTopDialogActive.store(false, std::memory_order_relaxed);
    mUpperCenterDialogActive.store(false, std::memory_order_relaxed);
    mUpperModalPanelActive.store(false, std::memory_order_relaxed);
    mUpperDimScrimActive.store(false, std::memory_order_relaxed);
    mUpperPostDialogDimScrimActive.store(false, std::memory_order_relaxed);
    mUpperPauseDimActive.store(false, std::memory_order_relaxed);
    mUpperPauseDimStreak = 0U;
    mUpperCenterModalActive.store(false, std::memory_order_relaxed);
    mCurrentUpper3dProjectionCount = 0U;
    mPrevUpper3dProjectionCount = 0U;
    mCurrentUpperUiOverlapMask = 0U;
    mPrevUpperUiOverlapMask = 0U;
    mComposedUpperUiOverlapMask = 0U;
    mComposedUpperUiSustainedMask = 0U;
    mLastLowerTouchPacked.store(0U, std::memory_order_relaxed);
    mUpperTransfersThisFrame = 0U;
    mUpperTransfersPerFrame = 0U;
    mLowerBaseCornerX = 0;
    mLowerBaseCornerY = 0;
    mUpperBaseCornerX = 0;
    mUpperBaseCornerY = 0;
    mLastUpperFramebufferHeight = static_cast<uint16_t>(kCtrUpperScreenWidth);
    mLastUpperColorPhys.reset();
    mLowerPassColorPhys.reset();
    mSawLowerPassToSameTarget = false;
    mCurrentLowerTexturedDraws = 0U;
    mCurrentLowerNonBackdropDraws = 0U;
    mCurrentLowerMatchedHudMask = 0U;
    mCurrentLowerRegionLeft.fill(0.0F);
    mLastLowerRegionLeft.fill(0.0F);
    mCurrentLowerRegionLeftValid = 0U;
    mLastLowerRegionLeftValid = 0U;
    mCurrentLowerProbeQuadCount = 0U;
    mLastLowerProbeQuadCount.store(0U, std::memory_order_relaxed);
    mCurrentLowerHudPresenceMask = 0U;
    mCurrentAutoModeProbeHits = 0U;
    mCurrentQuickTapProbeHits = 0U;
    mCurrentSubtitleContentMask = 0U;
    mCurrentSubtitleRawMinTop.fill(kCtrLowerScreenHeight);
    mCurrentSubtitleRawMaxBottom.fill(0.0F);
    mSubtitleLastRawBottomY.fill(0.0F);
    mStagedAlignedSubtitleDraw.reset();
    mPendingAlignedSubtitleDraws.clear();
    mLastLowerTexturedDraws.store(0U, std::memory_order_relaxed);
    mLastLowerNonBackdropDraws.store(0U, std::memory_order_relaxed);
    mLastMatchedLowerHudMask.store(0U, std::memory_order_relaxed);
    mLastLowerHudPresenceMask.store(0U, std::memory_order_relaxed);
    mAutoModeEnterStreaks = {};
    mAutoModeExitStreaks = {};
    mQuickTapEnterStreaks = {};
    mQuickTapExitStreaks = {};
    mActiveAutoModeIndex.store(-1, std::memory_order_relaxed);
    mLowerAutoModalPending.store(false, std::memory_order_relaxed);
    mLowerSubtitleStripPending.store(false, std::memory_order_relaxed);
    mActiveQuickTapIndex.store(-1, std::memory_order_relaxed);
    mSubtitleStripHasContent.store(false, std::memory_order_relaxed);
    mSubtitleStripTopY.store(0.0F, std::memory_order_relaxed);
    mSubtitleStripBottomY.store(0.0F, std::memory_order_relaxed);
    mLowerHasContent.store(false, std::memory_order_relaxed);
    mSawNonEmptyLowerTransfer.store(false, std::memory_order_relaxed);
    mSawUpper3dSceneDraw.store(false, std::memory_order_relaxed);
    mUpper3dSceneActive.store(false, std::memory_order_relaxed);
    mCurrentUpper3dSceneSeen = false;
    mUpper3dSceneSeenThisPass = false;
    mOffscreenRttAddrCount = 0U;
    mUpper3dSceneGracePasses = 0U;
    mEmptyLowerTransferStreak.store(0U, std::memory_order_relaxed);
    {
        std::lock_guard guard(mHudTagMutex);
        mPendingHudTags.clear();
    }
    mStagedHudViewportTag.reset();
    mSubmittedDrawOrdinal = 0U;
    mHudTagEpoch.fetch_add(1U, std::memory_order_release);
    mDecodedTracker.Reset();
    ClearMeasureMemo();
    mMemoFrameCounter = 0U;
}

void CtrWidescreenFilter::ResetForStateLoad() noexcept {
    const uint32_t prevUpperTransfersPerFrame = mUpperTransfersPerFrame;
    const bool prevSameTarget = mSawLowerPassToSameTarget;
    const uint32_t prevLowerDraws = mLastLowerTexturedDraws.load(std::memory_order_relaxed);
    const uint8_t prevMatchedHud = mLastMatchedLowerHudMask.load(std::memory_order_relaxed);
    const uint8_t prevPresenceHud = mLastLowerHudPresenceMask.load(std::memory_order_relaxed);
    const uint8_t prevAbsentFrames = mLowerHudAbsentFrames.load(std::memory_order_relaxed);
    const uint8_t prevUpperProbeMask = mLastUpperProbeMask;
    const auto prevLowerRegionLeft = mLastLowerRegionLeft;
    const uint8_t prevLowerRegionLeftValid = mLastLowerRegionLeftValid;
    const float prevLastUpperXScale = mLastUpperXScale;
    const uint16_t prevLastUpperFbH = mLastUpperFramebufferHeight;
    Reset();
    mUpperTransfersPerFrame = prevUpperTransfersPerFrame;
    mSawLowerPassToSameTarget = prevSameTarget;
    mLastLowerTexturedDraws.store(prevLowerDraws, std::memory_order_relaxed);
    mLastMatchedLowerHudMask.store(prevMatchedHud, std::memory_order_relaxed);
    mLastLowerHudPresenceMask.store(prevPresenceHud, std::memory_order_relaxed);
    mLowerHudAbsentFrames.store(prevAbsentFrames, std::memory_order_relaxed);
    mLastUpperProbeMask = prevUpperProbeMask;
    mLastLowerRegionLeft = prevLowerRegionLeft;
    mLastLowerRegionLeftValid = prevLowerRegionLeftValid;
    mLastUpperXScale = prevLastUpperXScale;
    mLastUpperFramebufferHeight = prevLastUpperFbH;
}

bool CtrWidescreenFilter::SubmitDisplayTransfer(const Sm3dlPicaDisplayTransfer& transfer, bool* deferredToGpu,
                               std::string* error,
                               bool* cpuCopySuppressed) {
    const auto finishSuppressedTransfer = [&]() noexcept {
        if (cpuCopySuppressed != nullptr) *cpuCopySuppressed = true;
        // Queue PPF behind preceding P3D/PSC0 work in the submission queue so
        // async GX worker delivery never raises PPF ahead of P3D to the guest.
        if (mQueue.DefersGpuBackedDisplayTransfers() &&
            mQueue.SubmitInterruptAfterGpuWork(Sm3dlPicaInterruptId::Ppf, nullptr)) {
            if (deferredToGpu != nullptr) *deferredToGpu = true;
        } else if (deferredToGpu != nullptr) {
            *deferredToGpu = false;
        }
        return true;
    };
    if (transfer.TextureCopyBytes != 0U) {
        if (mFilterSkipsRightEye.load(std::memory_order_relaxed) &&
            mInterleavedRightEyeColorPhys != 0U) {
            const auto inPhys = mMemory.TranslateGuest(transfer.InputAddress, 1U);
            const auto outPhys = mMemory.TranslateGuest(transfer.OutputAddress, 1U);
            if (inPhys.has_value() && *inPhys == mInterleavedRightEyeColorPhys) {
                uint64_t dstExtent = transfer.TextureCopyBytes;
                const uint32_t outW = transfer.OutputSize & 0xFFFFU;
                const uint32_t outGap = transfer.OutputSize >> 16U;
                if (outW > 0U && outGap > 0U) {
                    const uint64_t rowBytes = uint64_t{outW} * 16U;
                    const uint64_t strideBytes = uint64_t{outW + outGap} * 16U;
                    const uint64_t rows = (uint64_t{transfer.TextureCopyBytes} + rowBytes - 1U) / rowBytes;
                    if (rows > 0U) {
                        dstExtent = std::max(dstExtent, (rows - 1U) * strideBytes + rowBytes);
                    }
                }
                if (outPhys.has_value()) {
                    const uint32_t clamped = dstExtent > 0xFFFFFFFFULL ? 0xFFFFFFFFU : static_cast<uint32_t>(dstExtent);
                    AddTaintedRightEyeRange(*outPhys, clamped);
                    mQueue.InvalidateRawCopyRange(*outPhys, clamped);
                }
                return finishSuppressedTransfer();
            }
            if (outPhys.has_value()) {
                ClearTaintedRightEyeOverlapping(*outPhys, transfer.TextureCopyBytes);
            }
        }
        const auto rawOutPhys = mMemory.TranslateGuest(transfer.OutputAddress, 1U);
        if (rawOutPhys.has_value()) {
            RecordOffscreenRttAddr(*rawOutPhys);
        }
        return mQueue.SubmitDisplayTransfer(transfer, deferredToGpu, error, cpuCopySuppressed);
    }
    const bool dontSwizzle = (transfer.Flags & 0x20U) != 0U;
    const uint32_t scaling = (transfer.Flags >> 24U) & 3U;
    const uint32_t horizShift = (scaling != 0U) ? 1U : 0U;
    const uint32_t vertShift = (scaling == 2U) ? 1U : 0U;
    const uint32_t outWidth = (transfer.OutputSize & 0xFFFFU) >> horizShift;
    const uint32_t outHeight = (transfer.OutputSize >> 16U) >> vertShift;
    const bool isLcdScanoutTransfer =
        !dontSwizzle && scaling <= 1U && (outWidth == 240U || outWidth == 256U);
    const bool isUpperTransfer =
        isLcdScanoutTransfer &&
        (outHeight == static_cast<uint32_t>(kCtrUpperScreenWidth) || outHeight == 416U);
    const bool isLowerTransfer =
        isLcdScanoutTransfer &&
        outHeight > 0U && outHeight <= static_cast<uint32_t>(kCtrLowerScreenWidth);
    if (dontSwizzle && scaling > 0U &&
        mFilterSkipsRightEye.load(std::memory_order_relaxed) &&
        (mInterleavedRightEyeColorPhys != 0U || mTaintedRightEyeRangeCount > 0U)) {
        const uint32_t inW = transfer.InputSize & 0xFFFFU;
        const uint32_t inH = transfer.InputSize >> 16U;
        const uint32_t fmt = (transfer.Flags >> 8U) & 7U;
        const uint32_t bpp = fmt == 0U ? 4U : (fmt == 1U ? 3U : 2U);
        const uint32_t inBytes = inW * inH * bpp;
        const uint32_t outBytes = outWidth * outHeight * bpp;
        const auto inPhys = mMemory.TranslateGuest(transfer.InputAddress, 1U);
        const auto outPhys = mMemory.TranslateGuest(transfer.OutputAddress, 1U);
        if (inPhys.has_value() && inBytes > 0U &&
            OverlapsTaintedRightEye(*inPhys, inBytes)) {
            if (outPhys.has_value() && outBytes > 0U) {
                AddTaintedRightEyeRange(*outPhys, outBytes);
                mQueue.InvalidateRawCopyRange(*outPhys, outBytes);
            }
            return finishSuppressedTransfer();
        }
        if (outPhys.has_value() && outBytes > 0U) {
            ClearTaintedRightEyeOverlapping(*outPhys, outBytes);
        }
    }
    if (!isLcdScanoutTransfer) {
        if (const auto nonLcdOutPhys = mMemory.TranslateGuest(transfer.OutputAddress, 1U);
            nonLcdOutPhys.has_value()) {
            RecordOffscreenRttAddr(*nonLcdOutPhys);
        }
    }

    if (mDebugLog && mDebugDumpThisPass) {
        std::fprintf(stderr,
                     "SM3DL_LOWER_HUD_DEBUG xfer in=0x%08x out=0x%08x size=%ux%u flags=0x%08x "
                     "up_idx=%u/%u en=%d same=%d fade=%d dim=%u last_draws=%u\n",
                     transfer.InputAddress, transfer.OutputAddress,
                     transfer.OutputSize & 0xFFFFU, transfer.OutputSize >> 16U, transfer.Flags,
                     mUpperTransfersThisFrame, mUpperTransfersPerFrame,
                     mLowerHudComposeEnabled.load(std::memory_order_relaxed) ? 1 : 0,
                     mSawLowerPassToSameTarget ? 1 : 0,
                     mUpperFullscreenFadeCoverSeenThisPass ? 1 : 0,
                     static_cast<unsigned>(mUpperPauseDimStreak),
                     mLastLowerTexturedDraws.load(std::memory_order_relaxed));
    }

    if (isUpperTransfer) {
        const auto upperInPhys = mMemory.TranslateGuest(transfer.InputAddress, 1U);
        if (mFilterSkipsRightEye.load(std::memory_order_relaxed) &&
            !mInterleavedRightEyeUnsafe && upperInPhys.has_value()) {
            if (mInterleavedRightEyeColorPhys != 0U &&
                *upperInPhys == mInterleavedRightEyeColorPhys) {
                ++mUpperTransfersThisFrame;
                return finishSuppressedTransfer();
            }
            if (mUpperTransfersThisFrame >= 1U && mLastUpperColorPhys.has_value() &&
                *upperInPhys != *mLastUpperColorPhys &&
                (!mLowerPassColorPhys.has_value() || *upperInPhys != *mLowerPassColorPhys)) {
                if (mInterleavedRightEyeCandidatePhys == *upperInPhys) {
                    if (++mInterleavedRightEyeConfirmStreak >= 2U) {
                        mInterleavedRightEyeColorPhys = *upperInPhys;
                    }
                } else {
                    mInterleavedRightEyeCandidatePhys = *upperInPhys;
                    mInterleavedRightEyeConfirmStreak = 1U;
                }
            }
        }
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
            return finishSuppressedTransfer();
        }
        if (mHeldFillActive) {
            ReleaseWithheldUpperTransfer(error);
            mQueue.RestoreHeldColorFill();
            mHeldFillActive = false;
            if (mUpperTransfersPerFrame > 0U && mUpperTransfersThisFrame >= mUpperTransfersPerFrame) {
                mUpperTransfersThisFrame = 0U;
            }
        } else if (mWithheldUpperTransfer.has_value()) {
            ReleaseWithheldUpperTransfer(error);
            if (mUpperTransfersPerFrame > 0U && mUpperTransfersThisFrame >= mUpperTransfersPerFrame) {
                mUpperTransfersThisFrame = 0U;
            }
        } else if (mUpperTransfersPerFrame >= 2U && mUpperTransfersThisFrame >= mUpperTransfersPerFrame) {
            // Reset once a full stereo upper pair completed without an
            // intervening lower transfer (e.g. boot/title/menu passes with no
            // withheld upper transfer), without blocking 1 -> 2 stereo learning.
            mUpperTransfersThisFrame = 0U;
        }
        mComposingLowerPass = false;
        mComposedLowerScratchDrawn = false;
        mSkippingRightEye = false;
        mRightEyeSkipInputAddr = 0U;
        ++mUpperTransfersThisFrame;
        const bool isFirstUpperPass = (mUpperTransfersThisFrame == 1U);
        if (isFirstUpperPass) {
            mLastUpperColorPhys = mMemory.TranslateGuest(transfer.InputAddress, 1U);
        }
        if (isFirstUpperPass) {
            ++mMemoFrameCounter;
            mPrevUpper3dProjections = mCurrentUpper3dProjections;
            mPrevUpper3dProjectionCount = mCurrentUpper3dProjectionCount;
            mCurrentUpper3dProjectionCount = 0U;
            mComposedUpperUiOverlapMask = mCurrentUpperUiOverlapMask;
            mComposedUpperUiSustainedMask =
                static_cast<uint8_t>(mCurrentUpperUiOverlapMask & mPrevUpperUiOverlapMask);
            mPrevUpperUiOverlapMask = mCurrentUpperUiOverlapMask;
            mCurrentUpperUiOverlapMask = 0U;
            mUpperBottomDialogActive.store(mUpperBottomDialogSeenThisPass,
                                           std::memory_order_relaxed);
            if (mUpperBottomDialogSeenThisPass && !mUpperDialogTransformHeldThisPass) {
                mUpperBottomDialogGracePasses = 6U;
            } else if (mUpperDialogTransformHeldThisPass) {
                mUpperBottomDialogGracePasses = 0U;
            } else if (mUpperBottomDialogGracePasses > 0U) {
                --mUpperBottomDialogGracePasses;
            }
            mUpperBottomDialogSeenThisPass = false;
            mUpperTopDialogActive.store(mUpperTopDialogSeenThisPass,
                                        std::memory_order_relaxed);
            if (mUpperTopDialogSeenThisPass && !mUpperDialogTransformHeldThisPass) {
                mUpperTopDialogGracePasses = 6U;
            } else if (mUpperDialogTransformHeldThisPass) {
                mUpperTopDialogGracePasses = 0U;
            } else if (mUpperTopDialogGracePasses > 0U) {
                --mUpperTopDialogGracePasses;
            }
            mUpperTopDialogSeenThisPass = false;
            mUpperCenterDialogActive.store(mUpperCenterDialogSeenThisPass,
                                           std::memory_order_relaxed);
            if (mUpperCenterDialogSeenThisPass && !mUpperDialogTransformHeldThisPass) {
                mUpperCenterDialogGracePasses = 6U;
            } else if (mUpperDialogTransformHeldThisPass) {
                mUpperCenterDialogGracePasses = 0U;
            } else if (mUpperCenterDialogGracePasses > 0U) {
                --mUpperCenterDialogGracePasses;
            }
            mUpperCenterDialogSeenThisPass = false;
            mUpperModalPanelActive.store(mUpperModalPanelSeenThisPass,
                                         std::memory_order_relaxed);
            mUpperModalPanelSeenThisPass = false;
            const uint8_t activeTab = mActiveModalTab.load(std::memory_order_relaxed);
            const bool inModalPanelTab =
                mUpperModalPanelTransform.Valid() && activeTab < 8U &&
                (mUpperModalPanelTransform.ActiveTabMask & static_cast<uint8_t>(1U << activeTab)) != 0U;
            if (inModalPanelTab) {
                mUpperModalSuppressGracePasses = mUpperModalPanelTransform.SuppressExitGracePasses;
            } else if (mUpperModalSuppressGracePasses > 0U) {
                --mUpperModalSuppressGracePasses;
            }
            // A box as wide as the screen along its bottom or top is a
            // dialogue, also over a blended full-screen quad (a title
            // may draw one behind every dialogue): not the pause scrim,
            // unless the dim scrim was drawn on top of an already-drawn
            // dialogue box (e.g. native Pause opened over active dialogue).
            const bool pauseDimNow =
                mUpperDimScrimSeenThisPass && mUpperPauseMenuSeenThisPass &&
                (!mUpperBandDialogSeenThisPass || mUpperPostDialogDimScrimSeenThisPass);
            mUpperPauseDimActive.store(pauseDimNow, std::memory_order_relaxed);
            mUpperPauseDimStreak = pauseDimNow
                ? static_cast<uint8_t>(std::min<unsigned>(mUpperPauseDimStreak + 1U, 255U))
                : 0U;
            mUpperBandDialogActive.store(mUpperBandDialogSeenThisPass, std::memory_order_relaxed);
            const bool suppressFadeAlphaForUiScrim =
                (mUpperPauseMenuSeenThisPass || mUpperBandDialogSeenThisPass) &&
                !mUpperOpaqueFullscreenFadeSeenThisPass;
            const float publishedUpperFadeAlpha =
                suppressFadeAlphaForUiScrim ? 0.0F : std::clamp(mUpperFadeAlphaThisPass, 0.0F, 1.0F);
            mUpperFadeAlpha.store(publishedUpperFadeAlpha, std::memory_order_relaxed);
            mUpperFadeAlphaThisPass = 0.0F;
            mUpperBandDialogSeenThisPass = false;
            mUpperDialogTransformHeldLastPass = mUpperDialogTransformHeldThisPass;
            mUpperDialogTransformHeldThisPass = false;
            mLastUpperProbeMask = mCurrentUpperProbeMask;
            mCurrentUpperProbeMask = 0U;
            mUpperWideOverlayActive.store(mUpperWideOverlaySeenThisPass,
                                          std::memory_order_relaxed);
            mUpperCenterModalActive.store(mUpperCenterModalSeenThisPass,
                                          std::memory_order_relaxed);
            mUpperDimScrimActive.store(mUpperDimScrimSeenThisPass,
                                       std::memory_order_relaxed);
            mUpperPostDialogDimScrimActive.store(mUpperPostDialogDimScrimSeenThisPass,
                                                 std::memory_order_relaxed);
            mUpperDimScrimSeenThisPass = false;
            mUpperPostDialogDimScrimSeenThisPass = false;
            mUpperPauseMenuSeenThisPass = false;
            mUpperCenterModalSeenThisPass = false;
            if (mUiDrawDumper.Enabled()) {
                if (mUiDrawDumper.FrameActive()) {
                    mUiDrawDumper.EndFrame();
                }
                ++mUiDumpFrame;
                mUiDumpDrawIdx = 0U;
                mUiDrawDumper.BeginFrame(mUiDumpFrame);
            }
        }
        mUpperWideOverlaySeenThisPass = false;
        const bool upperFullscreenFadeCover = mUpperFullscreenFadeCoverSeenThisPass;
        const bool upperOpaqueFullscreenFade = mUpperOpaqueFullscreenFadeSeenThisPass;
        const bool upperSolidBlackout = mUpperSolidBlackoutSeenThisPass;
        mUpperFullscreenFadeCoverSeenThisPass = false;
        mUpperOpaqueFullscreenFadeSeenThisPass = false;
        mUpperSolidBlackoutSeenThisPass = false;
        mUpper3dSceneSeenThisPass = false;
        mOffscreenRttAddrCount = 0U;
        mUpperFullscreenFadeActive.store(
            mLowerHudSuppressOnFullscreenFade && upperFullscreenFadeCover,
            std::memory_order_relaxed);
        mUpperOpaqueFullscreenFadeActive.store(
            upperOpaqueFullscreenFade,
            std::memory_order_relaxed);
        mUpperSolidBlackoutActive.store(
            upperSolidBlackout,
            std::memory_order_relaxed);
        const bool hudComposeReady =
            mLowerHudComposeEnabled.load(std::memory_order_relaxed) &&
            !mLowerHudSuppressed.load(std::memory_order_relaxed) &&
            (!mLowerHudSuppressOnFullscreenFade || !upperFullscreenFadeCover) &&
            (!mLowerHudSuppressOnLowerDimOverlay || !mLastLowerDimOverlaySeen) &&
            mUpperPauseDimStreak < 2U &&
            mLowerHudRegionCount > 0U &&
            (!mLowerHudRequiresUpper3dScene || mCurrentUpper3dSceneSeen) &&
            (mLowerHudMinLowerDraws == 0U ||
             mLastLowerTexturedDraws.load(std::memory_order_relaxed) >= mLowerHudMinLowerDraws);
        const bool subtitleComposeReady =
            (ActiveSubtitleStripRule() != nullptr) && SubtitleComposeAllowed();
        const bool wantCompose =
            isFirstUpperPass &&
            mUpperTransfersPerFrame > 0U &&
            (hudComposeReady || subtitleComposeReady) &&
            mSawLowerPassToSameTarget &&
            mLastUpperColorPhys.has_value();
        if (wantCompose) {
            mWithheldUpperTransfer = transfer;
            PublishWithheldUpperTransfer(mWithheldUpperTransfer);
            mComposedColorPhys = *mLastUpperColorPhys;
            mEmittedSubtitleScrimThisPass = false;
            mSkippingRightEye = (mUpperTransfersPerFrame >= 2U);
            return finishSuppressedTransfer();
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
            // A 3DS upper screen submits at most two eye passes per frame
            // (left, optional right). Clamping prevents an orphaned frame
            // without a lower transfer from poisoning mUpperTransfersPerFrame.
            mUpperTransfersPerFrame = std::min<uint32_t>(mUpperTransfersThisFrame, 2U);
            mUpperTransfersThisFrame = 0U;
        }
        mSkippingRightEye = false;
        mRightEyeSkipInputAddr = 0U;
        mUpperWideOverlaySeenThisPass = false;
        mUpperBottomDialogSeenThisPass = false;
        mUpperTopDialogSeenThisPass = false;
        mUpperCenterDialogSeenThisPass = false;
        mUpperModalPanelSeenThisPass = false;
        mUpperDimScrimSeenThisPass = false;
        mUpperPostDialogDimScrimSeenThisPass = false;
        mUpperFullscreenFadeCoverSeenThisPass = false;
        mUpperOpaqueFullscreenFadeSeenThisPass = false;
        mUpperSolidBlackoutSeenThisPass = false;
        mUpperFadeAlphaThisPass = 0.0F;
        mUpperPauseMenuSeenThisPass = false;
        mUpperCenterModalSeenThisPass = false;
        if (mCurrentUpper3dSceneSeen) {
            const bool lowerModalUp =
                mLowerMenuShown.load(std::memory_order_relaxed) ||
                mLowerAutoModalPending.load(std::memory_order_relaxed);
            mUpper3dSceneGracePasses = lowerModalUp ? 120U : 16U;
        } else if (mUpper3dSceneGracePasses > 0U) {
            --mUpper3dSceneGracePasses;
        }
        mUpper3dSceneActive.store(mCurrentUpper3dSceneSeen, std::memory_order_relaxed);
        mCurrentUpper3dSceneSeen = false;
        mUpper3dSceneSeenThisPass = false;
        mOffscreenRttAddrCount = 0U;
        const uint32_t draws = mCurrentLowerTexturedDraws;
        const uint32_t nonBackdropDraws = mCurrentLowerNonBackdropDraws;
        const uint8_t matchedHudMask = mCurrentLowerMatchedHudMask;
        const uint8_t presenceHudMask = mCurrentLowerHudPresenceMask;
        const uint8_t autoProbeHits = mCurrentAutoModeProbeHits;
        const uint8_t quickTapProbeHits = mCurrentQuickTapProbeHits;
        FinalizeAlignedSubtitleDraws();
        mPendingAlignedSubtitleDraws.clear();
        const uint8_t subtitleContentMask = mCurrentSubtitleContentMask;
        const auto subtitleRawMinTop = mCurrentSubtitleRawMinTop;
        const auto subtitleRawMaxBottom = mCurrentSubtitleRawMaxBottom;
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
        mLastLowerHudPresenceMask.store(presenceHudMask, std::memory_order_relaxed);
        mLastLowerRegionLeft = mCurrentLowerRegionLeft;
        mLastLowerRegionLeftValid = mCurrentLowerRegionLeftValid;
        mCurrentLowerRegionLeft.fill(0.0F);
        mCurrentLowerRegionLeftValid = 0U;
        mLastLowerDimOverlaySeen = mCurrentLowerDimOverlaySeen;
        mCurrentLowerDimOverlaySeen = false;
        if (presenceHudMask != 0U) {
            mLowerHudAbsentFrames.store(0U, std::memory_order_relaxed);
        } else {
            const uint8_t curAbsent = mLowerHudAbsentFrames.load(std::memory_order_relaxed);
            if (curAbsent < 255U) {
                mLowerHudAbsentFrames.store(static_cast<uint8_t>(curAbsent + 1U),
                                            std::memory_order_relaxed);
            }
        }
        if (mCurrentLowerPopupActive) {
            const uint64_t packedDst = CtrTitleProfile::PackLowerProbeQuad(
                {1U, mCurrentLowerPopupDstLeft, mCurrentLowerPopupDstTop,
                 mCurrentLowerPopupDstRight, mCurrentLowerPopupDstBottom});
            const uint64_t packedSrc = CtrTitleProfile::PackLowerProbeQuad(
                {1U, mCurrentLowerPopupSrcLeft, mCurrentLowerPopupSrcTop,
                 mCurrentLowerPopupSrcRight, mCurrentLowerPopupSrcBottom});
            mLastLowerPopupDstPacked.store(packedDst, std::memory_order_relaxed);
            mLastLowerPopupSrcPacked.store(packedSrc, std::memory_order_release);
        } else {
            mLastLowerPopupSrcPacked.store(0U, std::memory_order_release);
        }
        mCurrentLowerPopupActive = false;
        for (uint8_t i = 0U; i < mCurrentLowerProbeQuadCount; ++i) {
            mLastLowerProbeQuads[i].store(mCurrentLowerProbeQuads[i], std::memory_order_relaxed);
        }
        mLastLowerProbeQuadCount.store(mCurrentLowerProbeQuadCount, std::memory_order_relaxed);
        mCurrentLowerProbeQuadCount = 0U;
        UpdateLowerClassifiers(draws, presenceHudMask, autoProbeHits, quickTapProbeHits);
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
                const auto& sub = mLowerAutoModeRules[static_cast<size_t>(activeAuto)].SubtitleSpec;
                const float baseAnchor = sub.AnchorBottomY > 0.0F ? sub.AnchorBottomY : sub.SrcBottom;
                const float rawMinTop = subtitleRawMinTop[static_cast<size_t>(activeAuto)];
                const float rawMaxBottom = subtitleRawMaxBottom[static_cast<size_t>(activeAuto)];
                const float finalAnchor =
                    (sub.AlignBottomToContent && rawMaxBottom > sub.SrcTop) ? rawMaxBottom : baseAnchor;
                const float topY = std::clamp(sub.TargetBottomY + (rawMinTop - finalAnchor) * sub.Scale,
                                              0.0F, kCtrUpperScreenHeight);
                const float botY = std::clamp(sub.TargetBottomY + (rawMaxBottom - finalAnchor) * sub.Scale,
                                              0.0F, kCtrUpperScreenHeight);
                mSubtitleStripTopY.store(topY, std::memory_order_relaxed);
                mSubtitleStripBottomY.store(botY, std::memory_order_relaxed);
                mSubtitleLastRawBottomY[static_cast<size_t>(activeAuto)] = rawMaxBottom;
            } else {
                mSubtitleScrimFade = 0.0F;
                mSubtitleStripTopY.store(0.0F, std::memory_order_relaxed);
                mSubtitleStripBottomY.store(0.0F, std::memory_order_relaxed);
                if (activeAuto >= 0 && activeAuto < static_cast<int>(mLowerAutoModeRuleCount)) {
                    mSubtitleLastRawBottomY[static_cast<size_t>(activeAuto)] = 0.0F;
                }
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
        if (mLowerPassColorPhys.has_value() && mInterleavedRightEyeColorPhys != 0U &&
            *mLowerPassColorPhys == mInterleavedRightEyeColorPhys) {
            DisarmInterleavedRightEyeSkip(true);
        }
        mTaintedRightEyeRangeCount = 0U;
        if (mLowerPassColorPhys.has_value() && mLastUpperColorPhys.has_value() &&
            *mLowerPassColorPhys == *mLastUpperColorPhys) {
            mSawLowerPassToSameTarget = true;
        }
        mCurrentLowerTexturedDraws = 0U;
        mCurrentLowerNonBackdropDraws = 0U;
        mCurrentLowerMatchedHudMask = 0U;
        mCurrentLowerHudPresenceMask = 0U;
        mCurrentAutoModeProbeHits = 0U;
        mCurrentQuickTapProbeHits = 0U;
        mCurrentSubtitleContentMask = 0U;
        mCurrentSubtitleRawMinTop.fill(kCtrLowerScreenHeight);
        mCurrentSubtitleRawMaxBottom.fill(0.0F);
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
            if (mComposedLowerScratchDrawn) {
                mComposedLowerScratchDrawn = false;
                const auto guestInputPhys = mMemory.TranslateGuest(transfer.InputAddress, 1U);
                const uint32_t inputOffset =
                    (guestInputPhys.has_value() && *guestInputPhys >= mComposedColorPhys)
                        ? (*guestInputPhys - mComposedColorPhys)
                        : 0U;
                mQueue.SetNextDisplayTransferSilent();
                mQueue.SetNextDisplayTransferInputPhysical(
                    kComposedLowerScratchColorPhys + inputOffset);
                bool ignoredLowerDeferred = false;
                bool ignoredLowerSuppressed = false;
                (void)mQueue.SubmitDisplayTransfer(transfer, &ignoredLowerDeferred, error,
                                                   &ignoredLowerSuppressed);
            }
            const Sm3dlPicaDisplayTransfer upper = *mWithheldUpperTransfer;
            mWithheldUpperTransfer.reset();
            PublishWithheldUpperTransfer(mWithheldUpperTransfer);
            mComposingLowerPass = false;
            mEmittedSubtitleScrimThisPass = false;
            ++mStats.ComposedLowerHudFrames;
            return mQueue.SubmitDisplayTransfer(upper, deferredToGpu, error, cpuCopySuppressed);
        }
        mComposingLowerPass = false;
        mComposedLowerScratchDrawn = false;
        mEmittedSubtitleScrimThisPass = false;
    }
    return mQueue.SubmitDisplayTransfer(transfer, deferredToGpu, error, cpuCopySuppressed);
}

bool CtrWidescreenFilter::SubmitMemoryFill(const Sm3dlPicaMemoryFillCommand& command, bool* deferredToGpu,
                          std::string* error) {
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

const CtrProjectionRows& CtrWidescreenFilter::LookupProjectionRows(const Sm3dlPicaShaderState& shader,
                                                  uint8_t positionReg) {
    const size_t progCount = std::min<size_t>(shader.ProgramWordCount, shader.Program.size());
    const size_t swizCount = std::min<size_t>(shader.SwizzleWordCount, shader.Swizzles.size());
    uint64_t progId = shader.Program.MutationIdentity();
    if (progId == 0U) progId = HashWords(shader.Program.data(), progCount);
    uint64_t swizId = shader.Swizzles.MutationIdentity();
    if (swizId == 0U) swizId = HashWords(shader.Swizzles.data(), swizCount);
    const auto matches = [&](const CachedProjection& entry) noexcept {
        return entry.ProgramIdentity == progId && entry.SwizzleIdentity == swizId &&
               entry.ProgramWordCount == shader.ProgramWordCount &&
               entry.SwizzleWordCount == shader.SwizzleWordCount &&
               entry.PositionReg == positionReg;
    };
    if (mLastProjectionIndex < mProjectionCache.size() &&
        matches(mProjectionCache[mLastProjectionIndex])) {
        return mProjectionCache[mLastProjectionIndex].Rows;
    }
    for (size_t i = 0U; i < mProjectionCache.size(); ++i) {
        if (i == mLastProjectionIndex) continue;
        if (matches(mProjectionCache[i])) {
            mLastProjectionIndex = i;
            return mProjectionCache[i].Rows;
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
    if (mProjectionCache.size() < 64U) {
        mLastProjectionIndex = mProjectionCache.size();
        mProjectionCache.push_back(entry);
        return mProjectionCache.back().Rows;
    }
    const size_t slot = mProjectionCacheNext;
    mProjectionCacheNext = (mProjectionCacheNext + 1U) & 63U;
    mProjectionCache[slot] = entry;
    mLastProjectionIndex = slot;
    return mProjectionCache[slot].Rows;
}

void CtrWidescreenFilter::BackpatchAlignedSubtitleDraws(uint8_t ruleIndex, float finalAnchorY) noexcept {
    if (mPendingAlignedSubtitleDraws.empty() || !(finalAnchorY > 0.0F)) {
        return;
    }
    for (auto& entry : mPendingAlignedSubtitleDraws) {
        if (entry.RuleIndex != ruleIndex || std::fabs(entry.AppliedAnchorY - finalAnchorY) <= 1.0e-4F) {
            continue;
        }
        CtrSingleScreenPlacement placement{};
        placement.Scale = entry.Scale;
        placement.AnchorX = entry.AnchorX;
        placement.AnchorY = finalAnchorY;
        placement.TargetX = entry.TargetX;
        placement.TargetY = entry.TargetY;
        placement.WideSide = 0.0F;
        const auto placed = CtrSingleScreenViewportFor(placement);
        const int16_t newCornerX = static_cast<int16_t>(std::lround(
            static_cast<float>(entry.UpperBaseCornerX) +
            (static_cast<float>(placed.CornerX) +
             placed.Scale * static_cast<float>(entry.LowerVpCornerX - entry.LowerBaseCornerX)) *
                entry.UpperXScale));
        (void)mQueue.PatchQueuedDrawViewportCornerX(
            entry.SubmissionId, newCornerX, entry.GuestViewport, entry.GuestClip);
        entry.AppliedAnchorY = finalAnchorY;
    }
}

void CtrWidescreenFilter::FinalizeAlignedSubtitleDraws() noexcept {
    if (mPendingAlignedSubtitleDraws.empty()) {
        return;
    }
    const int activeIdx = mActiveAutoModeIndex.load(std::memory_order_relaxed);
    if (activeIdx < 0 || activeIdx >= static_cast<int>(mLowerAutoModeRuleCount)) {
        return;
    }
    const auto& rule = mLowerAutoModeRules[static_cast<size_t>(activeIdx)];
    if (rule.Action != LowerScreenAutoAction::SubtitleStrip || !rule.SubtitleSpec.Valid() ||
        !rule.SubtitleSpec.AlignBottomToContent) {
        return;
    }
    const float rawMaxBottom = mCurrentSubtitleRawMaxBottom[static_cast<size_t>(activeIdx)];
    if (rawMaxBottom > rule.SubtitleSpec.SrcTop) {
        BackpatchAlignedSubtitleDraws(static_cast<uint8_t>(activeIdx), rawMaxBottom);
    }
}

void CtrWidescreenFilter::ReleaseWithheldUpperTransfer(std::string* error) {
    mPendingAlignedSubtitleDraws.clear();
    mStagedAlignedSubtitleDraw.reset();
    if (!mWithheldUpperTransfer.has_value()) return;
    const Sm3dlPicaDisplayTransfer transfer = *mWithheldUpperTransfer;
    mWithheldUpperTransfer.reset();
    PublishWithheldUpperTransfer(mWithheldUpperTransfer);
    mQueue.SetNextDisplayTransferSilent();
    bool ignoredDeferred = false;
    bool ignoredSuppressed = false;
    (void)mQueue.SubmitDisplayTransfer(transfer, &ignoredDeferred, error, &ignoredSuppressed);
}

bool CtrWidescreenFilter::EnsureScratchDecoded(const std::array<uint32_t, 0x300>& registers,
                              bool indexed,
                              const Sm3dlPicaRegisterFile* pagedRegisters) {
    return mDecodedTracker.EnsureDecoded(
        pagedRegisters, indexed,
        [&](Sm3dlPicaDecodedDrawState& state) {
            return DecodeSm3dlPicaDrawState(registers, indexed, state, nullptr);
        },
        [&](uint8_t dirtyGroups, Sm3dlPicaDecodedDrawState& state) {
            return DecodeSm3dlPicaDrawStatePartial(registers, indexed, dirtyGroups, state,
                                                   nullptr);
        });
}

bool CtrWidescreenFilter::EnsureScratchGroupsDecoded(uint8_t requiredGroups,
                                    const std::array<uint32_t, 0x300>& registers,
                                    bool indexed,
                                    const Sm3dlPicaRegisterFile* pagedRegisters) {
    return mDecodedTracker.EnsureGroupsDecoded(
        requiredGroups, pagedRegisters, indexed,
        [&](Sm3dlPicaDecodedDrawState& state) {
            return DecodeSm3dlPicaDrawState(registers, indexed, state, nullptr);
        },
        [&](uint8_t dirtyGroups, Sm3dlPicaDecodedDrawState& state) {
            return DecodeSm3dlPicaDrawStatePartial(registers, indexed, dirtyGroups, state,
                                                   nullptr);
        });
}

void CtrWidescreenFilter::RecordLowerDrawProbes(const std::array<uint32_t, 0x300>& registers,
                               const Sm3dlPicaShaderState& shader,
                               const std::array<std::array<float, 4>, 96>& floatUniforms,
                               const std::array<std::array<float, 4>, 16>& defaultAttrs,
                               bool indexed,
                               const Sm3dlPicaRegisterFile* pagedRegisters,
                               const PositionRegInfo& posInfo,
                               float left, float top, float right, float bottom,
                               float vpHalfW, float vpHalfH, int32_t vpCornerX, int32_t vpCornerY) {
    const uint32_t tex0Dim = registers[0x082U];
    const uint32_t tex0W = (tex0Dim >> 16U) & 0x7FFU;
    const uint32_t tex0H = tex0Dim & 0x7FFU;
    const uint32_t vertexCount = mDecodedTracker.State().VertexInput.VertexCount;
    constexpr uint32_t kSpriteVertices = CtrTitleProfile::kLowerProbeSpriteVertices;
    if (vertexCount < kSpriteVertices || (vertexCount % kSpriteVertices) != 0U) {
        return;
    }
    const uint32_t sprites = vertexCount / kSpriteVertices;
    bool pointsTried = false;
    bool pointsOk = false;
    for (uint8_t i = 0U; i < mLowerDrawProbeCount; ++i) {
        const auto& probe = mLowerDrawProbes[i];
        if (!probe.AcceptsTexture(tex0W, tex0H)) {
            continue;
        }
        if (sprites == 1U) {
            if (probe.AcceptsSize(right - left, bottom - top)) {
                PushLowerProbeQuad(i, left, top, right, bottom);
            }
            continue;
        }
        if (sprites > CtrTitleProfile::kMaxLowerProbeQuads || (right - left) < probe.MinWidth ||
            (bottom - top) < probe.MinHeight) {
            continue;
        }
        if (!pointsTried) {
            pointsTried = true;
            pointsOk = MeasureDrawNdcPoints(registers, shader, floatUniforms, defaultAttrs, indexed,
                                            pagedRegisters, posInfo, mLowerProbePoints);
            if (pointsOk) {
                for (auto& point : mLowerProbePoints) {
                    const float ndcX = point[0];
                    const float ndcY = point[1];
                    point[0] = kCtrLowerScreenWidth -
                               (static_cast<float>(vpCornerY - mLowerBaseCornerY) + (ndcY + 1.0F) * vpHalfH);
                    point[1] = kCtrLowerScreenHeight -
                               (static_cast<float>(vpCornerX - mLowerBaseCornerX) + (ndcX + 1.0F) * vpHalfW);
                }
            }
        }
        if (!pointsOk) {
            continue;
        }
        for (uint32_t sprite = 0U; sprite < sprites; ++sprite) {
            const auto quad = CtrTitleProfile::LowerProbeSpriteBounds(mLowerProbePoints, sprite);
            if (probe.AcceptsSize(quad.Right - quad.Left, quad.Bottom - quad.Top)) {
                PushLowerProbeQuad(i, quad.Left, quad.Top, quad.Right, quad.Bottom);
            }
        }
    }
}

bool CtrWidescreenFilter::MeasureOrthoScreenBounds(const std::array<uint32_t, 0x300>& registers,
                                  const Sm3dlPicaShaderState& shader,
                                  const std::array<std::array<float, 4>, 96>& floatUniforms,
                                  const std::array<std::array<float, 4>, 16>& defaultAttrs,
                                  bool indexed,
                                  const Sm3dlPicaRegisterFile* pagedRegisters,
                                  const PositionRegInfo& posInfo,
                                  float& outLeft, float& outRight,
                                  float& outTop, float& outBottom,
                                  bool* outConstantW,
                                  bool requireConstantW) {
    float minX = 0.0F, maxX = 0.0F, minY = 0.0F, maxY = 0.0F;
    if (!MeasureDrawNdcBounds(registers, shader, floatUniforms, defaultAttrs, indexed,
                              pagedRegisters, posInfo, minX, maxX, minY, maxY, outConstantW,
                              requireConstantW)) {
        return false;
    }
    const float vpHalfW = Float24(registers[0x041U]);
    const float vpHalfH = Float24(registers[0x043U]);
    const float invXScale = (mCurrentUpperXScale > 0.0F) ? (1.0F / mCurrentUpperXScale) : 1.0F;
    if (vpHalfW > 0.0F && vpHalfH > 0.0F) {
        const int32_t vpCornerX = static_cast<int32_t>(registers[0x068U] & 0x3FFU);
        const int32_t vpCornerY = static_cast<int32_t>((registers[0x068U] >> 16U) & 0x3FFU);
        outTop = kCtrUpperScreenHeight -
                 (static_cast<float>(vpCornerX - mUpperBaseCornerX) + (maxX + 1.0F) * vpHalfW) * invXScale;
        outBottom = kCtrUpperScreenHeight -
                    (static_cast<float>(vpCornerX - mUpperBaseCornerX) + (minX + 1.0F) * vpHalfW) * invXScale;
        outLeft = kCtrUpperScreenWidth -
                  (static_cast<float>(vpCornerY - mUpperBaseCornerY) + (maxY + 1.0F) * vpHalfH);
        outRight = kCtrUpperScreenWidth -
                   (static_cast<float>(vpCornerY - mUpperBaseCornerY) + (minY + 1.0F) * vpHalfH);
    } else {
        outLeft = (1.0F - maxY) * 200.0F;
        outRight = (1.0F - minY) * 200.0F;
        outTop = (1.0F - maxX) * 120.0F;
        outBottom = (1.0F - minX) * 120.0F;
    }
    return true;
}

bool CtrWidescreenFilter::PrepareDraw(const std::array<uint32_t, 0x300>& registers,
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

    // Track lower-screen draws whether into a dedicated 240x320 / 256x320
    // target or a shared 240x400 / 256x416 / 512x400 target (viewport height <= 322).
    const bool isLowerDraw = IsLowerFramebufferDims(fbW, fbH, vpHeight, vpHalfW);
    if (mInterleavedRightEyeColorPhys != 0U) {
        if (!isLowerDraw && colorPhys == mInterleavedRightEyeColorPhys) {
            ++mStats.DroppedRightEyeDraws;
            return false;
        }
        // Safety tripwire: if any live draw samples the skipped eye target or
        // a tainted raw copy from it, disarm immediately.
        const uint32_t texEnable = registers[0x080U];
        constexpr std::array<uint16_t, 3> kTexAddrRegs{0x085U, 0x095U, 0x09DU};
        for (size_t u = 0U; u < kTexAddrRegs.size(); ++u) {
            if ((texEnable & (1U << u)) == 0U) continue;
            const uint32_t texPhys = (registers[kTexAddrRegs[u]] & 0x0FFFFFFFU) * 8U;
            if (texPhys == mInterleavedRightEyeColorPhys ||
                OverlapsTaintedRightEye(texPhys, 16U)) {
                DisarmInterleavedRightEyeSkip(true);
                break;
            }
        }
    }
    if (mDebugLog && mDebugDumpThisPass && mUiDumpDrawIdx < 8U) {
        std::fprintf(stderr,
                     "SM3DL_LOWER_HUD_DEBUG draw fb=%ux%u vp_half=%.1fx%.1f vp_corner=%d,%d color=0x%08x lower=%d\n",
                     fbW, fbH, static_cast<double>(vpHalfW), static_cast<double>(vpHalfH),
                     vpCornerX, vpCornerY, colorPhys, isLowerDraw ? 1 : 0);
    }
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

        const bool composeStillActive =
            (mLowerHudComposeEnabled.load(std::memory_order_relaxed) &&
             !mLowerHudSuppressed.load(std::memory_order_relaxed)) ||
            ((ActiveSubtitleStripRule() != nullptr) && SubtitleComposeAllowed());
        if (mWithheldUpperTransfer.has_value() && colorPhys == mComposedColorPhys && !composeStillActive) {
            // Host disabled or suppressed lower HUD composition mid-frame after
            // withholding the upper transfer (e.g. pause transition on a shared
            // color buffer). Flush the upper transfer and restore any held lower
            // clear before lower draws touch the shared color target.
            ReleaseWithheldUpperTransfer(error);
            if (mHeldFillActive) {
                mQueue.RestoreHeldColorFill();
                mHeldFillActive = false;
            }
            mComposingLowerPass = false;
        }
        const bool composingThisDraw =
            mWithheldUpperTransfer.has_value() && colorPhys == mComposedColorPhys;
        if (composingThisDraw && mHeldFillActive) {
            if (mPreserveLowerScreenDuringCompose.load(std::memory_order_relaxed) &&
                (!SubtitleComposeAllowed() || ActiveSubtitleStripRule() == nullptr)) {
                mQueue.RedirectHeldColorFill(kComposedLowerScratchColorPhys);
                mComposedLowerScratchDrawn = true;
            } else {
                mQueue.DiscardHeldColorFill();
            }
            mHeldFillActive = false;
            mComposingLowerPass = true;
        }

        const bool needMeasure = composingThisDraw || textured ||
                                 (mLowerHudSuppressOnLowerDimOverlay && IsAlphaBlendedDimQuad(registers)) ||
                                 (mDebugLog && mDebugDumpThisPass) || mUiDrawDumper.FrameActive();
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

            if (mUiDrawDumper.FrameActive() && measured) {
                const auto& vi = mDecodedTracker.State().VertexInput;
                const auto topology = static_cast<Sm3dlPicaPrimitiveTopology>((registers[0x25EU] >> 8U) & 3U);
                constexpr uint32_t kQuadVtx = CtrTitleProfile::kLowerProbeSpriteVertices;
                if (topology == Sm3dlPicaPrimitiveTopology::TriangleList &&
                    vi.VertexCount >= kQuadVtx && (vi.VertexCount % kQuadVtx) == 0U &&
                    vi.VertexCount <= 192U) {
                    std::vector<std::array<float, 2>> qpts;
                    if (MeasureDrawNdcPoints(registers, shader, floatUniforms, defaultAttrs, indexed,
                                             pagedRegisters, posInfo, qpts) &&
                        qpts.size() >= vi.VertexCount) {
                        const uint32_t nQuads = vi.VertexCount / kQuadVtx;
                        for (auto& pt : qpts) {
                            const float nx = pt[0];
                            const float ny = pt[1];
                            pt[0] = kCtrLowerScreenWidth -
                                    (static_cast<float>(vpCornerY - mLowerBaseCornerY) + (ny + 1.0F) * vpHalfH);
                            pt[1] = kCtrLowerScreenHeight -
                                    (static_cast<float>(vpCornerX - mLowerBaseCornerX) + (nx + 1.0F) * vpHalfW);
                        }
                        std::fprintf(stderr,
                                     "UI_DRAW_QUADS frame=%llu draw=%u tex=%ux%u@0x%08x indexed=%d idx16=%d vtx_off=%u vtx=%u quads=%u:",
                                     static_cast<unsigned long long>(mUiDumpFrame),
                                     mUiDumpDrawIdx,
                                     (registers[0x082U] >> 16U) & 0x7FFU,
                                     registers[0x082U] & 0x7FFU,
                                     registers[0x085U],
                                     vi.Indexed ? 1 : 0,
                                     vi.IndicesAre16Bit ? 1 : 0,
                                     vi.VertexOffset,
                                     vi.VertexCount,
                                     nQuads);
                        for (uint32_t qi = 0U; qi < nQuads; ++qi) {
                            const auto q = CtrTitleProfile::LowerProbeSpriteBounds(qpts, qi);
                            std::fprintf(stderr, " q%u=[%.1f,%.1f,%.1f,%.1f](%.0fx%.0f)",
                                         qi, q.Left, q.Top, q.Right, q.Bottom,
                                         q.Right - q.Left, q.Bottom - q.Top);
                        }
                        std::fprintf(stderr, "\n");
                    }
                }
            }

            if (textured && measured && mLowerDrawProbeCount > 0U) {
                RecordLowerDrawProbes(registers, shader, floatUniforms, defaultAttrs, indexed,
                                      pagedRegisters, posInfo, left, top, right, bottom,
                                      vpHalfW, vpHalfH, vpCornerX, vpCornerY);
            }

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
                                const bool subTexOk =
                                    (sub.RequiredTextureWidth == 0U || tex0W == sub.RequiredTextureWidth) &&
                                    (sub.RequiredTextureHeight == 0U || tex0H == sub.RequiredTextureHeight);
                                if (subTexOk &&
                                    left >= sub.SrcLeft - kProbeTol && right <= sub.SrcRight + kProbeTol &&
                                    top >= sub.SrcTop - kProbeTol && bottom <= sub.SrcBottom + kProbeTol &&
                                    drawW <= sub.MaxDrawWidth && drawH <= sub.MaxDrawHeight) {
                                    mCurrentSubtitleContentMask |= bit;
                                    mCurrentSubtitleRawMinTop[i] =
                                        std::min(mCurrentSubtitleRawMinTop[i], top);
                                    mCurrentSubtitleRawMaxBottom[i] =
                                        std::max(mCurrentSubtitleRawMaxBottom[i], bottom);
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

            if (mLowerHudSuppressOnLowerDimOverlay && measured &&
                drawW >= 316.0F && drawH >= 236.0F &&
                mCurrentLowerMatchedHudMask != 0U &&
                IsAlphaBlendedDimQuad(registers) &&
                EstimateDimOverlayOpacity(registers, shader, floatUniforms, defaultAttrs,
                                          indexed, pagedRegisters) >= kLowerDimOverlayMinAlpha) {
                mCurrentLowerDimOverlaySeen = true;
            }
            const CtrTitleProfile::LowerHudRegion* matched = nullptr;
            float lowerNudgeX = 0.0F;
            float lowerNudgeY = 0.0F;
            if (!mLowerHudSuppressed.load(std::memory_order_relaxed) &&
                measured && drawW > 0.0F && drawH > 0.0F) {
                const bool topDialog = mUpperTopDialogActive.load(std::memory_order_relaxed);
                const bool bottomDialog = mUpperBottomDialogActive.load(std::memory_order_relaxed);
                const uint32_t lowerTex0Dim = registers[0x082U];
                const uint16_t lowerTex0W = static_cast<uint16_t>((lowerTex0Dim >> 16U) & 0x7FFU);
                const uint16_t lowerTex0H = static_cast<uint16_t>(lowerTex0Dim & 0x7FFU);
                constexpr float kTol = 2.5F;
                for (uint8_t ri = 0U; ri < mLowerHudRegionCount; ++ri) {
                    const auto& r = mLowerHudRegions[ri];
                    if (r.RequireHudPresence && mCurrentLowerHudPresenceMask == 0U &&
                        mLastLowerHudPresenceMask.load(std::memory_order_relaxed) == 0U) {
                        continue;
                    }
                    if (r.RequireMatchedRegionMask != 0U &&
                        (mCurrentLowerMatchedHudMask & r.RequireMatchedRegionMask) != r.RequireMatchedRegionMask &&
                        (mLastMatchedLowerHudMask.load(std::memory_order_relaxed) & r.RequireMatchedRegionMask) !=
                            r.RequireMatchedRegionMask) {
                        continue;
                    }
                    if ((r.RequiredTextureWidth != 0U && (!textured || lowerTex0W != r.RequiredTextureWidth)) ||
                        (r.RequiredTextureHeight != 0U && (!textured || lowerTex0H != r.RequiredTextureHeight))) {
                        continue;
                    }
                    const float padL = (r.OffscreenSlideMargin > 0.0F && left < 0.0F)
                                           ? r.OffscreenSlideMargin : 0.0F;
                    const float padT = (r.OffscreenSlideMargin > 0.0F && top < 0.0F)
                                           ? r.OffscreenSlideMargin : 0.0F;
                    const float padR = (r.OffscreenSlideMargin > 0.0F && right > kCtrLowerScreenWidth)
                                           ? r.OffscreenSlideMargin : 0.0F;
                    const float padB = (r.OffscreenSlideMargin > 0.0F && bottom > kCtrLowerScreenHeight)
                                           ? r.OffscreenSlideMargin : 0.0F;
                    if (left >= r.SrcLeft - kTol - padL &&
                        right <= r.SrcRight + kTol + padR &&
                        top >= r.SrcTop - kTol - padT &&
                        bottom <= r.SrcBottom + kTol + padB &&
                        (r.MinRight <= 0.0F || right >= r.MinRight) &&
                        drawW <= r.MaxDrawWidth && drawH <= r.MaxDrawHeight &&
                        drawW >= r.MinDrawWidth && drawH >= r.MinDrawHeight) {
                        if (textured) {
                            const uint8_t bit = static_cast<uint8_t>(1U << ri);
                            mCurrentLowerMatchedHudMask |= bit;
                            if (!r.FilterQuadsByBounds) {
                                if ((mCurrentLowerRegionLeftValid & bit) != 0U) {
                                    mCurrentLowerRegionLeft[ri] = std::min(mCurrentLowerRegionLeft[ri], left);
                                } else {
                                    mCurrentLowerRegionLeft[ri] = left;
                                    mCurrentLowerRegionLeftValid |= bit;
                                }
                            }
                            if (r.CountsForHudPresence) {
                                mCurrentLowerHudPresenceMask |= bit;
                            }
                        }
                        if ((r.YieldToUpperUi || r.YieldGroup != 0U) &&
                            (((r.YieldDebouncePasses > 0U ? mComposedUpperUiSustainedMask
                                                          : mComposedUpperUiOverlapMask) &
                              static_cast<uint8_t>(1U << ri)) != 0U)) {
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
                const uint32_t vtx =
                    measured ? mDecodedTracker.State().VertexInput.VertexCount : 0U;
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
                if (const auto* activeSubtitleRule =
                        SubtitleComposeAllowed() ? ActiveSubtitleStripRule() : nullptr) {
                    const auto& sub = activeSubtitleRule->SubtitleSpec;
                    const bool isFullscreenBackdrop =
                        measured && (left <= 4.0F && right >= 316.0F && top <= 4.0F && bottom >= 236.0F);
                    constexpr float kSubTol = 2.5F;
                    const uint32_t subTex0Dim = registers[0x082U];
                    const uint16_t subTex0W = static_cast<uint16_t>((subTex0Dim >> 16U) & 0x7FFU);
                    const uint16_t subTex0H = static_cast<uint16_t>(subTex0Dim & 0x7FFU);
                    const bool subTexOk =
                        (sub.RequiredTextureWidth == 0U || subTex0W == sub.RequiredTextureWidth) &&
                        (sub.RequiredTextureHeight == 0U || subTex0H == sub.RequiredTextureHeight);
                    const bool matchesSubtitle =
                        textured && measured && !isFullscreenBackdrop && subTexOk &&
                        drawW > 0.0F && drawH > 0.0F &&
                        left >= sub.SrcLeft - kSubTol && right <= sub.SrcRight + kSubTol &&
                        top >= sub.SrcTop - kSubTol && bottom <= sub.SrcBottom + kSubTol &&
                        drawW <= sub.MaxDrawWidth && drawH <= sub.MaxDrawHeight;
                    if (!matchesSubtitle) {
                        ++mStats.DroppedLowerHudDraws;
                        return false;
                    }
                    const int activeIdx = mActiveAutoModeIndex.load(std::memory_order_relaxed);
                    const float baseAnchor = sub.AnchorBottomY > 0.0F ? sub.AnchorBottomY : sub.SrcBottom;
                    const float prevRawAnchor =
                        (activeIdx >= 0 && activeIdx < static_cast<int>(mSubtitleLastRawBottomY.size()))
                            ? mSubtitleLastRawBottomY[static_cast<size_t>(activeIdx)]
                            : 0.0F;
                    const float currentRawAnchor =
                        (activeIdx >= 0 && activeIdx < static_cast<int>(mCurrentSubtitleRawMaxBottom.size()))
                            ? mCurrentSubtitleRawMaxBottom[static_cast<size_t>(activeIdx)]
                            : bottom;
                    // Same-pass content-bottom alignment: grow immediately to the
                    // deepest subtitle draw seen so far in this pass (and backpatch
                    // earlier subtitle draws in the pass on growth or end-of-pass
                    // shrink) so Frame 0 of every new block or typewriter line wrap
                    // lands immediately at TargetBottomY with zero 1-frame jump.
                    float effectiveAnchor = baseAnchor;
                    if (sub.AlignBottomToContent) {
                        const float samePassBottom = std::max(currentRawAnchor, bottom);
                        if (samePassBottom > sub.SrcTop) {
                            effectiveAnchor = (prevRawAnchor > sub.SrcTop)
                                                  ? std::max(prevRawAnchor, samePassBottom)
                                                  : samePassBottom;
                        }
                    }
                    CtrSingleScreenPlacement placement{};
                    placement.Scale = sub.Scale;
                    placement.AnchorX = (sub.SrcLeft + sub.SrcRight) * 0.5F;
                    placement.AnchorY = effectiveAnchor;
                    placement.TargetX = sub.TargetCenterX;
                    placement.TargetY = sub.TargetBottomY;
                    placement.WideSide = 0.0F;
                    const auto placed = CtrSingleScreenViewportFor(placement);
                    const float scale = placed.Scale;
                    (void)EnsureScratchGroupsDecoded(
                        CtrWidescreenMeasureDetail::kDirtyViewportScissor,
                        registers, indexed, pagedRegisters);
                    const Sm3dlPicaViewportState guestViewport = mDecodedTracker.State().Viewport;
                    Sm3dlPicaViewportState viewport = guestViewport;
                    const float subXScale = mLastUpperXScale;
                    viewport.CornerX = static_cast<int16_t>(std::lround(
                        static_cast<float>(mUpperBaseCornerX) +
                        (static_cast<float>(placed.CornerX) +
                         scale * static_cast<float>(vpCornerX - mLowerBaseCornerX)) *
                            subXScale));
                    viewport.CornerY = static_cast<int16_t>(std::lround(
                        static_cast<float>(mUpperBaseCornerY + placed.CornerY) +
                        scale * static_cast<float>(vpCornerY - mLowerBaseCornerY)));
                    viewport.HalfWidth = vpHalfW * scale * subXScale;
                    viewport.HalfHeight = vpHalfH * scale;
                    // Bottom-aligned multi-line subtitle blocks grow or shrink atomically
                    // when a line wraps or completes; skip in-between viewport corner glide
                    // so existing upper lines never half-step into newly added lower lines.
                    viewport.NoPlacementGlide = sub.AlignBottomToContent;
                    mQueue.SetNextDrawViewport(viewport);
                    if (sub.AlignBottomToContent && activeIdx >= 0 &&
                        activeIdx < static_cast<int>(mLowerAutoModeRuleCount)) {
                        PendingAlignedSubtitleDraw pending{};
                        pending.RuleIndex = static_cast<uint8_t>(activeIdx);
                        pending.LowerVpCornerX = vpCornerX;
                        pending.LowerBaseCornerX = mLowerBaseCornerX;
                        pending.UpperBaseCornerX = mUpperBaseCornerX;
                        pending.UpperXScale = subXScale;
                        pending.Scale = sub.Scale;
                        pending.AnchorX = placement.AnchorX;
                        pending.TargetX = placement.TargetX;
                        pending.TargetY = placement.TargetY;
                        pending.AppliedAnchorY = effectiveAnchor;
                        pending.GuestViewport = guestViewport;
                        Sm3dlPicaScissorState guestClip = mDecodedTracker.State().Scissor;
                        if (guestClip.Mode == Sm3dlPicaScissorMode::Disabled && fbW != 0U && fbH != 0U) {
                            guestClip.Mode = Sm3dlPicaScissorMode::Include;
                            guestClip.X1 = 0U;
                            guestClip.Y1 = 0U;
                            guestClip.X2 = static_cast<uint16_t>(fbW - 1U);
                            guestClip.Y2 = static_cast<uint16_t>(fbH - 1U);
                        }
                        pending.GuestClip = guestClip;
                        mStagedAlignedSubtitleDraw = pending;
                    }
                    if (fbH == static_cast<uint32_t>(kCtrLowerScreenWidth)) {
                        mQueue.SetNextDrawFramebufferHeight(mLastUpperFramebufferHeight);
                    }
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
                    if (sub.OutlinePixels > 0.0F) {
                        mQueue.SetNextDrawGlyphOutline(sub.OutlinePixels * scale);
                    }
                    if (mUiDrawDumper.FrameActive()) {
                        EmitUiDrawDump(registers, "lower", "subtitle", mActiveAutoModeIndex.load(std::memory_order_relaxed),
                                       left, top, right, bottom, false);
                    }
                    ++mStats.LiftedSubtitleDraws;
                    ++mStats.LiftedLowerHudDraws;
                    return true;
                }
                if (matched == nullptr) {
                    if (mUiDrawDumper.FrameActive() && measured) {
                        EmitUiDrawDump(registers, "lower", "lower_keep", -1, left, top, right, bottom, false);
                    }
                    if (mPreserveLowerScreenDuringCompose.load(std::memory_order_relaxed)) {
                        mQueue.SetNextDrawColorTarget(kComposedLowerScratchColorPhys);
                        if (measured && drawW > 0.0F && drawH > 0.0F) {
                            TryApplyLowerPopupTransform(registers, indexed, pagedRegisters,
                                                        left, top, right, bottom,
                                                        vpHalfW, vpHalfH, vpCornerX, vpCornerY, true);
                        }
                        if (mWideFactor > 1.0F && (fbH == 400U || fbH == 416U)) {
                            mQueue.SetNextDrawWidescreen(1U, 0.0F);
                        }
                        mComposedLowerScratchDrawn = true;
                        return true;
                    }
                    ++mStats.DroppedLowerHudDraws;
                    return false;
                }
                float dumpLeft = left;
                float dumpTop = top;
                float dumpRight = right;
                float dumpBottom = bottom;
                bool applyVertexSlice = false;
                uint32_t sliceOffset = 0U;
                uint32_t sliceCount = 0U;
                if (matched->FilterQuadsByBounds && !indexed) {
                    const auto& vi = mDecodedTracker.State().VertexInput;
                    const auto topology = static_cast<Sm3dlPicaPrimitiveTopology>((registers[0x25EU] >> 8U) & 3U);
                    const uint32_t vtxCount = vi.VertexCount;
                    constexpr uint32_t kQuadVtx = CtrTitleProfile::kLowerProbeSpriteVertices;
                    if (topology == Sm3dlPicaPrimitiveTopology::TriangleList &&
                        vtxCount >= kQuadVtx && (vtxCount % kQuadVtx) == 0U && vtxCount <= 192U) {
                        if (MeasureDrawNdcPoints(registers, shader, floatUniforms, defaultAttrs, indexed,
                                                 pagedRegisters, posInfo, mLowerProbePoints) &&
                            mLowerProbePoints.size() >= vtxCount) {
                            const uint32_t nQuads = vtxCount / kQuadVtx;
                            for (auto& pt : mLowerProbePoints) {
                                const float nx = pt[0];
                                const float ny = pt[1];
                                pt[0] = kCtrLowerScreenWidth -
                                        (static_cast<float>(vpCornerY - mLowerBaseCornerY) + (ny + 1.0F) * vpHalfH);
                                pt[1] = kCtrLowerScreenHeight -
                                        (static_cast<float>(vpCornerX - mLowerBaseCornerX) + (nx + 1.0F) * vpHalfW);
                            }
                            constexpr float kQuadTol = 1.5F;
                            uint32_t firstKept = nQuads;
                            uint32_t lastKept = 0U;
                            uint32_t keptCount = 0U;
                            float kMinL = kCtrLowerScreenWidth;
                            float kMinT = kCtrLowerScreenHeight;
                            float kMaxR = 0.0F;
                            float kMaxB = 0.0F;
                            for (uint32_t qi = 0U; qi < nQuads; ++qi) {
                                const auto q = CtrTitleProfile::LowerProbeSpriteBounds(mLowerProbePoints, qi);
                                const float qw = q.Right - q.Left;
                                const float qh = q.Bottom - q.Top;
                                const bool keep =
                                    q.Left >= matched->QuadKeepLeft - kQuadTol &&
                                    q.Right <= matched->QuadKeepRight + kQuadTol &&
                                    q.Top >= matched->QuadKeepTop - kQuadTol &&
                                    q.Bottom <= matched->QuadKeepBottom + kQuadTol &&
                                    qw <= matched->QuadKeepMaxWidth + kQuadTol &&
                                    qh <= matched->QuadKeepMaxHeight + kQuadTol;
                                if (keep) {
                                    if (firstKept == nQuads) firstKept = qi;
                                    lastKept = qi;
                                    ++keptCount;
                                    kMinL = std::min(kMinL, q.Left);
                                    kMinT = std::min(kMinT, q.Top);
                                    kMaxR = std::max(kMaxR, q.Right);
                                    kMaxB = std::max(kMaxB, q.Bottom);
                                }
                            }
                            if (keptCount == 0U) {
                                if (mUiDrawDumper.FrameActive() && measured) {
                                    EmitUiDrawDump(registers, "lower", "lower_keep", -1, left, top, right, bottom, false);
                                }
                                if (mPreserveLowerScreenDuringCompose.load(std::memory_order_relaxed)) {
                                    mQueue.SetNextDrawColorTarget(kComposedLowerScratchColorPhys);
                                    if (mWideFactor > 1.0F && (fbH == 400U || fbH == 416U)) {
                                        mQueue.SetNextDrawWidescreen(1U, 0.0F);
                                    }
                                    mComposedLowerScratchDrawn = true;
                                    return true;
                                }
                                ++mStats.DroppedLowerHudDraws;
                                return false;
                            }
                            if (keptCount < nQuads && keptCount == (lastKept - firstKept + 1U)) {
                                applyVertexSlice = true;
                                sliceOffset = firstKept * kQuadVtx;
                                sliceCount = keptCount * kQuadVtx;
                                dumpLeft = kMinL;
                                dumpTop = kMinT;
                                dumpRight = kMaxR;
                                dumpBottom = kMaxB;
                            }
                        }
                    }
                    if (textured) {
                        const uint8_t mIdx = static_cast<uint8_t>(matched - mLowerHudRegions.data());
                        const uint8_t mBit = static_cast<uint8_t>(1U << mIdx);
                        if ((mCurrentLowerRegionLeftValid & mBit) != 0U) {
                            mCurrentLowerRegionLeft[mIdx] = std::min(mCurrentLowerRegionLeft[mIdx], dumpLeft);
                        } else {
                            mCurrentLowerRegionLeft[mIdx] = dumpLeft;
                            mCurrentLowerRegionLeftValid |= mBit;
                        }
                    }
                }
                const float hudScale = HudScale();
                const float baseTargetX = EffectiveLowerTargetX(*matched);
                const float baseTargetY = EffectiveLowerTargetY(*matched);
                const float effectiveAnchorX = matched->AnchorToMeasuredLeft ? dumpLeft : matched->AnchorX;
                const CtrScreenPoint target = ScaleCtrHudCornerTarget(
                    baseTargetX + lowerNudgeX, baseTargetY + lowerNudgeY,
                    matched->WideSide, hudScale);
                CtrSingleScreenPlacement placement{};
                placement.Scale = matched->Scale * hudScale;
                placement.AnchorX = effectiveAnchorX;
                placement.AnchorY = matched->AnchorY;
                placement.TargetX = target.X;
                placement.TargetY = target.Y;
                placement.WideSide = matched->WideSide;
                const auto placed = CtrSingleScreenViewportFor(placement);
                const float scale = placed.Scale;
                (void)EnsureScratchGroupsDecoded(
                    CtrWidescreenMeasureDetail::kDirtyViewportScissor,
                    registers, indexed, pagedRegisters);
                Sm3dlPicaViewportState viewport = mDecodedTracker.State().Viewport;
                const float xScale = mLastUpperXScale;
                viewport.CornerX = static_cast<int16_t>(std::lround(
                    static_cast<float>(mUpperBaseCornerX) +
                    (static_cast<float>(placed.CornerX) +
                     scale * static_cast<float>(vpCornerX - mLowerBaseCornerX)) *
                        xScale));
                viewport.CornerY = static_cast<int16_t>(std::lround(
                    static_cast<float>(mUpperBaseCornerY + placed.CornerY) +
                    scale * static_cast<float>(vpCornerY - mLowerBaseCornerY)));
                viewport.HalfWidth = vpHalfW * scale * xScale;
                viewport.HalfHeight = vpHalfH * scale;
                mQueue.SetNextDrawViewport(viewport);
                if (fbH == static_cast<uint32_t>(kCtrLowerScreenWidth)) {
                    mQueue.SetNextDrawFramebufferHeight(mLastUpperFramebufferHeight);
                }
                {
                    const auto lowerFloatAt = [&](float s) noexcept {
                        const CtrScreenPoint t = ScaleCtrHudCornerTarget(
                            baseTargetX + lowerNudgeX, baseTargetY + lowerNudgeY,
                            matched->WideSide, s);
                        const float sc = matched->Scale * s;
                        const float cx = static_cast<float>(mUpperBaseCornerX) +
                                         (kCtrUpperScreenHeight - kCtrLowerScreenHeight * sc - t.Y +
                                          sc * matched->AnchorY +
                                          sc * static_cast<float>(vpCornerX - mLowerBaseCornerX)) *
                                             xScale;
                        const float cy = static_cast<float>(mUpperBaseCornerY) +
                                         kCtrUpperScreenWidth - kCtrLowerScreenWidth * sc - t.X +
                                         sc * effectiveAnchorX +
                                         sc * static_cast<float>(vpCornerY - mLowerBaseCornerY);
                        return std::array<float, 4>{vpHalfW * sc * xScale, vpHalfH * sc, cx, cy};
                    };
                    StageHudViewportLinear(viewport, lowerFloatAt(1.0F), lowerFloatAt(0.75F), true);
                }
                if (applyVertexSlice) {
                    mQueue.SetNextDrawVertexSlice(sliceOffset, sliceCount);
                }
                if (matched->ClipToSourceRegion) {
                    const auto clampPx = [](float v, float limit) -> uint16_t {
                        return static_cast<uint16_t>(std::clamp(v, 0.0F, limit));
                    };
                    const float clipL = matched->HasClipRect() ? matched->ClipLeft : matched->SrcLeft;
                    const float clipT = matched->HasClipRect() ? matched->ClipTop : matched->SrcTop;
                    const float clipR = matched->HasClipRect() ? matched->ClipRight : matched->SrcRight;
                    const float clipB = matched->HasClipRect() ? matched->ClipBottom : matched->SrcBottom;
                    const float maxX = static_cast<float>(fbW > 0U ? fbW - 1U : 239U);
                    const float maxY = static_cast<float>(fbH > 0U ? fbH - 1U : 319U);
                    Sm3dlPicaScissorState clip{};
                    clip.Mode = Sm3dlPicaScissorMode::Include;
                    clip.X1 = clampPx(static_cast<float>(mLowerBaseCornerX) +
                                          std::floor(kCtrLowerScreenHeight - clipB),
                                      maxX);
                    clip.X2 = clampPx(static_cast<float>(mLowerBaseCornerX) +
                                          std::ceil(kCtrLowerScreenHeight - clipT),
                                      maxX);
                    clip.Y1 = clampPx(static_cast<float>(mLowerBaseCornerY) +
                                          std::floor(kCtrLowerScreenWidth - clipR),
                                      maxY);
                    clip.Y2 = clampPx(static_cast<float>(mLowerBaseCornerY) +
                                          std::ceil(kCtrLowerScreenWidth - clipL),
                                      maxY);
                    mQueue.SetNextDrawSourceClip(clip, matched->HasClipRect());
                }
                if (mWideFactor > 1.0F) {
                    mQueue.SetNextDrawWidescreen(2U, -matched->WideSide);
                }
                if (matched->OutlinePixels > 0.0F) {
                    mQueue.SetNextDrawGlyphOutline(matched->OutlinePixels * scale, matched->OutlineGain);
                }
                if (mUiDrawDumper.FrameActive()) {
                    const int32_t rIdx = static_cast<int32_t>(matched - mLowerHudRegions.data());
                    const float dL = target.X + (dumpLeft - effectiveAnchorX) * scale;
                    const float dT = target.Y + (dumpTop - matched->AnchorY) * scale;
                    const float dR = target.X + (dumpRight - effectiveAnchorX) * scale;
                    const float dB = target.Y + (dumpBottom - matched->AnchorY) * scale;
                    EmitUiDrawDump(registers, "lower", "lift", rIdx, dumpLeft, dumpTop, dumpRight, dumpBottom,
                                   true, dL, dT, dR, dB, matched->WideSide, false);
                }
                ++mStats.LiftedLowerHudDraws;
                return true;
            }
            if (!composingThisDraw && mUiDrawDumper.FrameActive() && measured) {
                EmitUiDrawDump(registers, "lower", "lower_keep", -1, left, top, right, bottom, false);
            }
            if (!composingThisDraw && matched == nullptr && measured && drawW > 0.0F && drawH > 0.0F) {
                TryApplyLowerPopupTransform(registers, indexed, pagedRegisters,
                                            left, top, right, bottom,
                                            vpHalfW, vpHalfH, vpCornerX, vpCornerY, false);
            }
        }

        if (mWideFactor > 1.0F && (fbH == 400U || fbH == 416U)) {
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
        // A new upper-screen frame has begun after the previous frame ended
        // without a lower display transfer; reset the per-frame upper pass
        // counter so the new frame's first upper pass still composes cleanly.
        mUpperTransfersThisFrame = 0U;
    }

    if (!IsUpperFramebufferDims(fbW, fbH)) {
        RecordOffscreenRttAddr(colorPhys);
        return true;
    }
    mLastUpperFramebufferHeight = static_cast<uint16_t>(fbH);
    // 2x-SSAA upper targets (480x400 active viewport inside 480x400 or 512x400)
    // double the PICA X axis relative to logical 240px screen height.
    mCurrentUpperXScale = (fbW >= 480U && vpHalfW >= 200.0F) ? 2.0F : 1.0F;
    mLastUpperXScale = mCurrentUpperXScale;
    if (vpHalfW >= 118.0F * mCurrentUpperXScale && vpHalfW <= 122.0F * mCurrentUpperXScale &&
        vpHalfH >= 198.0F && vpHalfH <= 202.0F) {
        mUpperBaseCornerX = vpCornerX;
        mUpperBaseCornerY = vpCornerY;
    }

    const PositionRegInfo posInfo = FindPositionOutput(registers);
    if (!posInfo.Found) {
        if (mWideFactor > 1.0F) {
            mQueue.SetNextDrawWidescreen(1U, 0.0F);
        }
        ++mStats.UnknownProjectionDraws;
        return true;
    }
    const CtrProjectionRows& rows = LookupProjectionRows(shader, posInfo.Register);
    const bool hasProjectionRows =
        rows.Found && static_cast<size_t>(rows.FirstRow) + 3U < floatUniforms.size();
    bool isPerspective = false;
    bool passthroughMeasured = false;
    float passthroughLeft = 0.0F, passthroughRight = 400.0F;
    float passthroughTop = 0.0F, passthroughBottom = 240.0F;
    if (hasProjectionRows) {
        const auto& wRow = floatUniforms[rows.FirstRow + 3U];
        isPerspective = (wRow[0] != 0.0F) || (wRow[1] != 0.0F) || (wRow[2] != 0.0F);
    } else {
        // Pass-through 2D NDC shaders on 2x-SSAA titles have no uniform
        // projection matrix: treat constant-W depthless draws as 2D
        // orthographic so text and dialogue prompts stay aligned and unstretched.
        const uint32_t dcm = registers[0x107U];
        const bool depthlessColor = ((dcm & 0x0001U) == 0U) && ((dcm & 0x0F00U) != 0U);
        bool constW = false;
        const bool allowDepthTestedSmallPassthrough =
            mAllowPassthroughUpper2d && (depthlessColor || registers[0x228U] <= 64U);
        if ((mUpperTargetWidth >= 480U || mAllowPassthroughUpper2d) &&
            (allowDepthTestedSmallPassthrough || depthlessColor) &&
            MeasureOrthoScreenBounds(registers, shader, floatUniforms, defaultAttrs,
                                     indexed, pagedRegisters, posInfo,
                                     passthroughLeft, passthroughRight,
                                     passthroughTop, passthroughBottom, &constW,
                                     /*requireConstantW=*/true) &&
            constW) {
            passthroughMeasured = true;
        } else {
            if (mWideFactor > 1.0F) {
                mQueue.SetNextDrawWidescreen(1U, 0.0F);
            }
            ++mStats.UnknownProjectionDraws;
            return true;
        }
    }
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
        if (!isDepthlessColorOverlay) {
            RecordUpper3dSceneProjection(rows.FirstRow, floatUniforms);
        } else if (!IsUpper3dSceneProjection(rows.FirstRow, floatUniforms)) {
            float left = 0.0F, right = 400.0F, top = 0.0F, bottom = 240.0F;
            bool constantW = false;
            if (MeasureOrthoScreenBounds(registers, shader, floatUniforms, defaultAttrs,
                                         indexed, pagedRegisters, posInfo,
                                         left, right, top, bottom, &constantW,
                                         /*requireConstantW=*/true) &&
                constantW) {
                if ((!mWidenDepthTestedOrthoDraws || isDepthlessColorOverlay) &&
                    left <= 6.0F && right >= 394.0F && top <= 6.0F && bottom >= 234.0F) {
                    const bool texEnabled = (registers[0x080U] & 0x07U) != 0U;
                    const bool isAdditivePost = IsAdditiveBlendQuad(registers);
                    const bool samplesLiveRtt =
                        texEnabled && SamplesTrackedOffscreenRtt(registers, colorPhys);
                    const bool canCoverFullRgb =
                        WritesAllRgbChannels(registers) &&
                        !HasStencilTestEnabled(registers) &&
                        IsStandardFragmentOperation(registers) &&
                        !IsAlphaTestNever(registers) &&
                        CoversFullUpperScissor(registers);
                    // Textured fullscreen post-process quads (live offscreen RTT
                    // composites, or engine bloom composites on titles with
                    // LowerHudSuppressOnFullscreenFade=false) are never dim scrims.
                    if (mUpperTransfersThisFrame == 0U && canCoverFullRgb &&
                        IsAlphaBlendedDimQuad(registers) &&
                        (!texEnabled || (mLowerHudSuppressOnFullscreenFade && !samplesLiveRtt))) {
                        mUpperDimScrimSeenThisPass = true;
                        if (mUpperBandDialogSeenThisPass || mUpperBottomDialogSeenThisPass ||
                            mUpperCenterDialogSeenThisPass) {
                            mUpperPostDialogDimScrimSeenThisPass = true;
                        }
                    }
                    bool isRealOpaqueFadeOrBlackout = false;
                    if (canCoverFullRgb && !isAdditivePost) {
                        const uint32_t tex0Dim = registers[0x082U];
                        const uint32_t tex0W = (tex0Dim >> 16U) & 0x7FFU;
                        const uint32_t tex0H = tex0Dim & 0x7FFU;
                        const bool isTinyFadeTexture =
                            texEnabled && tex0W > 0U && tex0W <= 16U && tex0H > 0U && tex0H <= 16U;
                        const bool isCaptureFadeQuad =
                            mLowerHudSuppressOnFullscreenFade &&
                            texEnabled &&
                            ((tex0W == 256U && tex0H == 512U) || (tex0W == 512U && tex0H == 256U));
                        const bool isOpaquePost3dFade =
                            mUpper3dSceneSeenThisPass && !texEnabled &&
                            IsNonBlendedOpaqueColorCover(registers) &&
                            IsDarkBlackoutOverlayColor(registers, shader, floatUniforms,
                                                       defaultAttrs, indexed, pagedRegisters);
                        const bool isAlphaFadeQuad =
                            (!texEnabled || isTinyFadeTexture) &&
                            !mUpperPauseMenuSeenThisPass &&
                            !mUpperBandDialogSeenThisPass &&
                            IsAlphaBlendedDimQuad(registers);
                        constexpr float kUpperFadeCoverMinAlpha = 0.06F;
                        constexpr float kUpperOpaqueFadeMinAlpha = 0.85F;
                        const float fadeOpacity =
                            isAlphaFadeQuad
                                ? std::clamp(
                                      EstimateDimOverlayOpacity(registers, shader, floatUniforms,
                                                                defaultAttrs, indexed, pagedRegisters),
                                      0.0F, 1.0F)
                                : 0.0F;
                        isRealOpaqueFadeOrBlackout =
                            isCaptureFadeQuad || isOpaquePost3dFade ||
                            (isAlphaFadeQuad && fadeOpacity >= kUpperOpaqueFadeMinAlpha);
                        if (mUpperTransfersThisFrame == 0U) {
                            if (isCaptureFadeQuad || isOpaquePost3dFade) {
                                mUpperFullscreenFadeCoverSeenThisPass = true;
                                mUpperOpaqueFullscreenFadeSeenThisPass = true;
                                mUpperFadeAlphaThisPass = 1.0F;
                                if (isOpaquePost3dFade) {
                                    mUpperSolidBlackoutSeenThisPass = true;
                                }
                            } else if (isAlphaFadeQuad && fadeOpacity > kUpperFadeCoverMinAlpha) {
                                mUpperFadeAlphaThisPass = std::max(mUpperFadeAlphaThisPass, fadeOpacity);
                            }
                        }
                    }
                    const bool isPauseDimScrim =
                        mUpperPauseDimActive.load(std::memory_order_relaxed) ||
                        mUpperPostDialogDimScrimSeenThisPass;
                    const bool isFullscreenWorldPostProcess =
                        mUpper3dSceneSeenThisPass &&
                        (isAdditivePost || samplesLiveRtt || !canCoverFullRgb ||
                         (!texEnabled && !isPauseDimScrim && !isRealOpaqueFadeOrBlackout));
                    if (mWideFactor > 1.0F) {
                        mQueue.SetNextDrawWidescreen(1U, 0.0F);
                    }
                    if (isFullscreenWorldPostProcess) {
                        mQueue.SetNextDrawCompositionLayer(Sm3dlPicaCompositionLayer::Atmosphere);
                    } else {
                        mQueue.SetNextDrawCompositionDomain(Sm3dlPicaCompositionDomain::Ui);
                    }
                    ++mStats.UpperOrthoStretchedDraws;
                    return true;
                }
                RecordUpperDrawProbes(registers, left, right, top, bottom, isDepthlessColorOverlay);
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
                                 "tex0=%08x(%ux%u) tex=%d wide_ov=%d top_dlg=%d bot_dlg=%d match=%u "
                                 "scrim=%d pause=%d centre=%d dlg_cfg=%d\n",
                                 static_cast<double>(left), static_cast<double>(top),
                                 static_cast<double>(right), static_cast<double>(bottom),
                                 static_cast<double>(right - left), static_cast<double>(bottom - top),
                                 tex0, tex0W, tex0H, textured ? 1 : 0,
                                 mUpperWideOverlaySeenThisPass ? 1 : 0,
                                 mUpperTopDialogActive.load(std::memory_order_relaxed) ? 1 : 0,
                                 mUpperBottomDialogActive.load(std::memory_order_relaxed) ? 1 : 0,
                                 static_cast<unsigned>(match.Outcome),
                                 mUpperDimScrimSeenThisPass ? 1 : 0,
                                 mUpperPauseDimActive.load(std::memory_order_relaxed) ? 1 : 0,
                                 (mUpperCenterModalSeenThisPass ||
                                  mUpperCenterModalActive.load(std::memory_order_relaxed))
                                     ? 1
                                     : 0,
                                 mUpperDialogTransform.Valid() ? 1 : 0);
                }
                if (match.Outcome == UpperHudMatchOutcome::Drop) {
                    if (mUiDrawDumper.FrameActive() && mUpperTransfersThisFrame == 0U) {
                        const int32_t rIdx = match.Region != nullptr
                                                 ? static_cast<int32_t>(match.Region - mUpperHudRegions.data())
                                                 : -1;
                        EmitUiDrawDump(registers, "upper", "suppress", rIdx, left, top, right, bottom);
                    }
                    if (match.FromHideHud) {
                        ++mStats.HiddenUpperHudDraws;
                    } else {
                        ++mStats.SuppressedUpperHudDraws;
                    }
                    return false;
                }
                if (match.Outcome == UpperHudMatchOutcome::StretchWide && match.Region != nullptr) {
                    if (mWideFactor > 1.0F) {
                        mQueue.SetNextDrawWidescreen(1U, 0.0F);
                    }
                    mQueue.SetNextDrawCompositionDomain(Sm3dlPicaCompositionDomain::Ui);
                    ++mStats.UpperOrthoStretchedDraws;
                    if (mUiDrawDumper.FrameActive() && mUpperTransfersThisFrame == 0U) {
                        const int32_t rIdx = static_cast<int32_t>(match.Region - mUpperHudRegions.data());
                        EmitUiDrawDump(registers, "upper", "stretch", rIdx, left, top, right, bottom,
                                       true, left, top, right, bottom, 0.0F, true);
                    }
                    return true;
                }
                if (match.Outcome == UpperHudMatchOutcome::Relocate && match.Region != nullptr) {
                    (void)EnsureScratchGroupsDecoded(
                        CtrWidescreenMeasureDetail::kDirtyViewportScissor,
                        registers, indexed, pagedRegisters);
                    ApplyUpperHudRelocation(*match.Region, static_cast<uint8_t>(rows.FirstRow + 1U),
                                            true, match.NudgeX, match.NudgeY);
                    if (mUiDrawDumper.FrameActive() && mUpperTransfersThisFrame == 0U) {
                        const int32_t rIdx = static_cast<int32_t>(match.Region - mUpperHudRegions.data());
                        const float sc = match.Region->Scale * HudScale();
                        const CtrScreenPoint t = ScaleCtrHudCornerTarget(
                            match.Region->TargetX + match.NudgeX, match.Region->TargetY + match.NudgeY,
                            match.Region->WideSide, HudScale());
                        EmitUiDrawDump(registers, "upper", "relocate", rIdx, left, top, right, bottom,
                                       true,
                                       t.X + (left - match.Region->AnchorX) * sc,
                                       t.Y + (top - match.Region->AnchorY) * sc,
                                       t.X + (right - match.Region->AnchorX) * sc,
                                       t.Y + (bottom - match.Region->AnchorY) * sc,
                                       match.Region->WideSide, false);
                    }
                    return true;
                }
                const UpperModalPanelOutcome panelOutcome = TryApplyUpperModalPanelTransform(
                    registers, indexed, pagedRegisters,
                    left, right, top, bottom, static_cast<uint8_t>(rows.FirstRow + 1U), true);
                if (panelOutcome == UpperModalPanelOutcome::Drop) {
                    if (mUiDrawDumper.FrameActive() && mUpperTransfersThisFrame == 0U) {
                        EmitUiDrawDump(registers, "upper", "suppress", -2, left, top, right, bottom);
                    }
                    ++mStats.SuppressedUpperHudDraws;
                    return false;
                }
                if (panelOutcome == UpperModalPanelOutcome::Relocated) {
                    if (mUiDrawDumper.FrameActive() && mUpperTransfersThisFrame == 0U) {
                        EmitUiDrawDump(registers, "upper", "modal_panel", -2, left, top, right, bottom);
                    }
                    return true;
                }
                const bool isEdgeLetterboxBar =
                    mCurrentUpper3dSceneSeen && (registers[0x080U] & 0x07U) == 0U &&
                    !IsAdditiveBlendQuad(registers) &&
                    left <= 6.0F && right >= 394.0F &&
                    ((top <= 6.0F && bottom > top && bottom <= 80.0F) ||
                     (bottom >= 234.0F && top < bottom && top >= 160.0F));
                if (isEdgeLetterboxBar) {
                    if (mWideFactor > 1.0F) {
                        mQueue.SetNextDrawWidescreen(1U, 0.0F);
                    }
                    mQueue.SetNextDrawCompositionDomain(Sm3dlPicaCompositionDomain::Ui);
                    ++mStats.UpperOrthoStretchedDraws;
                    if (mUiDrawDumper.FrameActive() && mUpperTransfersThisFrame == 0U) {
                        EmitUiDrawDump(registers, "upper", "stretch", -5, left, top, right, bottom,
                                       true, left, top, right, bottom, 0.0F, true);
                    }
                    return true;
                }
                NoteUpperPassOverlayBounds(registers, left, right, top, bottom, true);
                if (TryApplyUpperDialogTransform(registers, indexed, pagedRegisters,
                                                 left, right, top, bottom,
                                                 static_cast<uint8_t>(rows.FirstRow + 1U), true)) {
                    if (mUiDrawDumper.FrameActive() && mUpperTransfersThisFrame == 0U) {
                        EmitUiDrawDump(registers, "upper", "dialog", -3, left, top, right, bottom);
                    }
                    return true;
                }
                if (TryApplyUpperDimModalTransform(registers, indexed, pagedRegisters,
                                                   left, right, top, bottom,
                                                   static_cast<uint8_t>(rows.FirstRow + 1U), true)) {
                    if (mUiDrawDumper.FrameActive() && mUpperTransfersThisFrame == 0U) {
                        EmitUiDrawDump(registers, "upper", "dialog", -4, left, top, right, bottom);
                    }
                    return true;
                }
                if (mUiDrawDumper.FrameActive() && mUpperTransfersThisFrame == 0U) {
                    EmitUiDrawDump(registers, "upper", "keep", -1, left, top, right, bottom,
                                   true, left, top, right, bottom, 0.0F, false);
                }
                if (!IsAdditiveBlendQuad(registers)) {
                    mQueue.SetNextDrawCompositionDomain(Sm3dlPicaCompositionDomain::Ui);
                    NoteUpperUiBounds(left, right, top, bottom, 0.0F);
                }
            }
        }
        if (mWideFactor > 1.0F) {
            mQueue.SetNextDrawWidescreen(1U, 0.0F);
            mQueue.ScaleNextDrawVertexUniformRow(static_cast<uint8_t>(rows.FirstRow + 1U),
                                                 1.0F / mWideFactor);
        }
        if (!isDepthlessColorOverlay) {
            mSawUpper3dSceneDraw.store(true, std::memory_order_relaxed);
            mCurrentUpper3dSceneSeen = true;
            mUpper3dSceneSeenThisPass = true;
        }
        ++mStats.UpperPerspectiveDraws;
        return true;
    }

    // Orthographic upper-screen world draws (depth-tested 2.5D sidescrollers
    // such as NSMB2): widen horizontally via 1/mWideFactor on the projection's
    // presented-X row (portrait row 1) over the full 16:9 viewport so 2.5D tiles,
    // parallax backdrops, and actors fill 16:9 edge-to-edge at exact 1:1 square
    // proportions without stretching or clipping at the 5:3 edges.
    if (hasProjectionRows && mWidenDepthTestedOrthoDraws && !isDepthlessColorOverlay) {
        if (mWideFactor > 1.0F) {
            mQueue.SetNextDrawWidescreen(1U, 0.0F);
            mQueue.ScaleNextDrawVertexUniformRow(static_cast<uint8_t>(rows.FirstRow + 1U),
                                                 1.0F / mWideFactor);
        }
        mSawUpper3dSceneDraw.store(true, std::memory_order_relaxed);
        mCurrentUpper3dSceneSeen = true;
        mUpper3dSceneSeenThisPass = true;
        ++mStats.UpperPerspectiveDraws;
        return true;
    }

    // 2D orthographic upper-screen draw: full-screen fades/wipes stretch
    // edge-to-edge; corner HUD elements anchor to 16:9 sides; dialogue
    // boxes and centred UI keep native 1:1 proportions centred.
    float left = passthroughLeft, right = passthroughRight;
    float top = passthroughTop, bottom = passthroughBottom;
    if (passthroughMeasured ||
        MeasureOrthoScreenBounds(registers, shader, floatUniforms, defaultAttrs,
                                 indexed, pagedRegisters, posInfo,
                                 left, right, top, bottom)) {
        if ((!mWidenDepthTestedOrthoDraws || isDepthlessColorOverlay) &&
            left <= 6.0F && right >= 394.0F && top <= 6.0F && bottom >= 234.0F) {
            const bool texEnabled = (registers[0x080U] & 0x07U) != 0U;
            const bool isAdditivePost = IsAdditiveBlendQuad(registers);
            const bool samplesLiveRtt =
                texEnabled && SamplesTrackedOffscreenRtt(registers, colorPhys);
            const bool canCoverFullRgb =
                isDepthlessColorOverlay &&
                WritesAllRgbChannels(registers) &&
                !HasStencilTestEnabled(registers) &&
                IsStandardFragmentOperation(registers) &&
                !IsAlphaTestNever(registers) &&
                CoversFullUpperScissor(registers);
            // Textured fullscreen post-process quads (live offscreen RTT
            // composites, or engine bloom composites on titles with
            // LowerHudSuppressOnFullscreenFade=false) are never dim scrims.
            if (mUpperTransfersThisFrame == 0U && canCoverFullRgb &&
                IsAlphaBlendedDimQuad(registers) &&
                (!texEnabled || (mLowerHudSuppressOnFullscreenFade && !samplesLiveRtt))) {
                mUpperDimScrimSeenThisPass = true;
                if (mUpperBandDialogSeenThisPass || mUpperBottomDialogSeenThisPass ||
                    mUpperCenterDialogSeenThisPass) {
                    mUpperPostDialogDimScrimSeenThisPass = true;
                }
            }
            bool isRealOpaqueFadeOrBlackout = false;
            if (canCoverFullRgb && !isAdditivePost) {
                const uint32_t tex0Dim = registers[0x082U];
                const uint32_t tex0W = (tex0Dim >> 16U) & 0x7FFU;
                const uint32_t tex0H = tex0Dim & 0x7FFU;
                const bool isTinyFadeTexture =
                    texEnabled && tex0W > 0U && tex0W <= 16U && tex0H > 0U && tex0H <= 16U;
                const bool isCaptureFadeQuad =
                    mLowerHudSuppressOnFullscreenFade &&
                    texEnabled &&
                    ((tex0W == 256U && tex0H == 512U) || (tex0W == 512U && tex0H == 256U));
                const bool isNonBlendedOpaquePost3dFade =
                    !texEnabled && !mUpperPauseMenuSeenThisPass &&
                    !mUpperBandDialogSeenThisPass &&
                    mUpper3dSceneSeenThisPass &&
                    IsNonBlendedOpaqueColorCover(registers) &&
                    IsDarkBlackoutOverlayColor(registers, shader, floatUniforms,
                                               defaultAttrs, indexed, pagedRegisters);
                const bool isAlphaDimCandidate =
                    !texEnabled && !mUpperPauseMenuSeenThisPass &&
                    !mUpperBandDialogSeenThisPass &&
                    IsAlphaBlendedDimQuad(registers);
                const bool isAlphaFadeForAlphaPublish =
                    isAlphaDimCandidate ||
                    (isTinyFadeTexture && !mUpperPauseMenuSeenThisPass &&
                     !mUpperBandDialogSeenThisPass && IsAlphaBlendedDimQuad(registers));
                // Only treat genuinely visible alpha-blended covers (opacity > 0.06)
                // as fade covers, and only genuinely opaque fullscreen covers (dark
                // non-blended, capture fade, or alpha >= 0.85) as transition blackouts
                // so subtle <= 5% atmospheric tints, zero-alpha/post-process quads,
                // and semi-transparent cutscene tints never falsely trip fade=1 or
                // SceneTransitionSyncTracker waits.
                constexpr float kUpperFadeCoverMinAlpha = 0.06F;
                constexpr float kUpperOpaqueFadeMinAlpha = 0.85F;
                constexpr float kUpperSolidBlackoutMinAlpha = 0.99F;
                const float fadeOpacity = isAlphaFadeForAlphaPublish
                                              ? std::clamp(
                                                    EstimateDimOverlayOpacity(registers, shader, floatUniforms,
                                                                              defaultAttrs, indexed, pagedRegisters),
                                                    0.0F, 1.0F)
                                              : 0.0F;
                const bool isAlphaDimPost3dFade =
                    isAlphaDimCandidate && fadeOpacity > kUpperFadeCoverMinAlpha;
                isRealOpaqueFadeOrBlackout =
                    isCaptureFadeQuad || isNonBlendedOpaquePost3dFade ||
                    (isAlphaDimPost3dFade && fadeOpacity >= kUpperOpaqueFadeMinAlpha) ||
                    (isTinyFadeTexture && isAlphaFadeForAlphaPublish &&
                     fadeOpacity >= kUpperOpaqueFadeMinAlpha);
                if (mUpperTransfersThisFrame == 0U) {
                    if (isCaptureFadeQuad || isNonBlendedOpaquePost3dFade || isAlphaDimPost3dFade) {
                        mUpperFullscreenFadeCoverSeenThisPass = true;
                    }
                    if (isCaptureFadeQuad || isNonBlendedOpaquePost3dFade) {
                        mUpperFadeAlphaThisPass = 1.0F;
                    } else if (isAlphaFadeForAlphaPublish && fadeOpacity > kUpperFadeCoverMinAlpha) {
                        mUpperFadeAlphaThisPass = std::max(mUpperFadeAlphaThisPass, fadeOpacity);
                    }
                    if (isCaptureFadeQuad || isNonBlendedOpaquePost3dFade ||
                        (isAlphaDimPost3dFade && fadeOpacity >= kUpperOpaqueFadeMinAlpha)) {
                        mUpperOpaqueFullscreenFadeSeenThisPass = true;
                    }
                    if (isNonBlendedOpaquePost3dFade ||
                        (isAlphaDimPost3dFade && fadeOpacity >= kUpperSolidBlackoutMinAlpha &&
                         IsDarkBlackoutOverlayColor(registers, shader, floatUniforms,
                                                    defaultAttrs, indexed, pagedRegisters))) {
                        mUpperSolidBlackoutSeenThisPass = true;
                    }
                }
            }
            const bool isPauseDimScrim =
                mUpperPauseDimActive.load(std::memory_order_relaxed) ||
                mUpperPostDialogDimScrimSeenThisPass;
            const bool isFullscreenWorldPostProcess =
                mUpper3dSceneSeenThisPass && isDepthlessColorOverlay &&
                (isAdditivePost || samplesLiveRtt || !canCoverFullRgb ||
                 (!texEnabled && !isPauseDimScrim && !isRealOpaqueFadeOrBlackout));
            if (mWideFactor > 1.0F) {
                mQueue.SetNextDrawWidescreen(1U, 0.0F);
            }
            if (isFullscreenWorldPostProcess) {
                mQueue.SetNextDrawCompositionLayer(Sm3dlPicaCompositionLayer::Atmosphere);
            }
            // Some engines pre-offset fullscreen 2D unit quads by ~0.125-0.25
            // native pixels for 1x PICA rasterization. At high internal scales
            // (>=3x), that subpixel nudge crosses 0.5 output pixels and leaves
            // uncovered 1-3 px edge strips on post-process passes and dim quads.
            // Recenter exact fullscreen 400x240 quads back onto [0..240] x [0..400].
            if (isDepthlessColorOverlay && vpCornerX == 0 && vpCornerY == 0 &&
                std::abs(vpHalfW - 120.0F) <= 0.5F && std::abs(vpHalfH - 200.0F) <= 0.5F) {
                const float spanW = right - left;
                const float spanH = bottom - top;
                if (std::abs(spanW - 400.0F) <= 0.5F && std::abs(spanH - 240.0F) <= 0.5F) {
                    const float shiftX = 0.5F * (top + bottom) - 120.0F;
                    const float shiftY = 0.5F * (left + right) - 200.0F;
                    if (std::abs(shiftX) <= 0.5F && std::abs(shiftY) <= 0.5F &&
                        (std::abs(shiftX) > 1.0e-3F || std::abs(shiftY) > 1.0e-3F)) {
                        mQueue.SetNextDrawViewportSubpixelShift(shiftX, shiftY);
                    }
                }
            }
            ++mStats.UpperOrthoStretchedDraws;
        } else {
            RecordUpperDrawProbes(registers, left, right, top, bottom, isDepthlessColorOverlay);
            const UpperHudMatch match = MatchUpperHudRegion(
                registers, left, right, top, bottom, isDepthlessColorOverlay);
            if (match.Outcome == UpperHudMatchOutcome::Drop) {
                if (mUiDrawDumper.FrameActive() && mUpperTransfersThisFrame == 0U) {
                    const int32_t rIdx = match.Region != nullptr
                                             ? static_cast<int32_t>(match.Region - mUpperHudRegions.data())
                                             : -1;
                    EmitUiDrawDump(registers, "upper", "suppress", rIdx, left, top, right, bottom);
                }
                if (match.FromHideHud) {
                    ++mStats.HiddenUpperHudDraws;
                } else {
                    ++mStats.SuppressedUpperHudDraws;
                }
                return false;
            }
            if (match.Outcome == UpperHudMatchOutcome::StretchWide && match.Region != nullptr) {
                if (mWideFactor > 1.0F) {
                    mQueue.SetNextDrawWidescreen(1U, 0.0F);
                }
                ++mStats.UpperOrthoStretchedDraws;
                if (mUiDrawDumper.FrameActive() && mUpperTransfersThisFrame == 0U) {
                    const int32_t rIdx = static_cast<int32_t>(match.Region - mUpperHudRegions.data());
                    EmitUiDrawDump(registers, "upper", "stretch", rIdx, left, top, right, bottom,
                                   true, left, top, right, bottom, 0.0F, true);
                }
                return true;
            }
            if (match.Outcome == UpperHudMatchOutcome::Relocate && match.Region != nullptr) {
                (void)EnsureScratchGroupsDecoded(
                    CtrWidescreenMeasureDetail::kDirtyViewportScissor,
                    registers, indexed, pagedRegisters);
                ApplyUpperHudRelocation(*match.Region, 0U, false, match.NudgeX, match.NudgeY);
                if (mUiDrawDumper.FrameActive() && mUpperTransfersThisFrame == 0U) {
                    const int32_t rIdx = static_cast<int32_t>(match.Region - mUpperHudRegions.data());
                    const float sc = match.Region->Scale * HudScale();
                    const CtrScreenPoint t = ScaleCtrHudCornerTarget(
                        match.Region->TargetX + match.NudgeX, match.Region->TargetY + match.NudgeY,
                        match.Region->WideSide, HudScale());
                    EmitUiDrawDump(registers, "upper", "relocate", rIdx, left, top, right, bottom,
                                   true,
                                   t.X + (left - match.Region->AnchorX) * sc,
                                   t.Y + (top - match.Region->AnchorY) * sc,
                                   t.X + (right - match.Region->AnchorX) * sc,
                                   t.Y + (bottom - match.Region->AnchorY) * sc,
                                   match.Region->WideSide, false);
                }
                return true;
            }
            if (isDepthlessColorOverlay) {
                const UpperModalPanelOutcome panelOutcome =
                    TryApplyUpperModalPanelTransform(registers, indexed, pagedRegisters,
                                                     left, right, top, bottom, 0U, false);
                if (panelOutcome == UpperModalPanelOutcome::Drop) {
                    if (mUiDrawDumper.FrameActive() && mUpperTransfersThisFrame == 0U) {
                        EmitUiDrawDump(registers, "upper", "suppress", -2, left, top, right, bottom);
                    }
                    ++mStats.SuppressedUpperHudDraws;
                    return false;
                }
                if (panelOutcome == UpperModalPanelOutcome::Relocated) {
                    if (mUiDrawDumper.FrameActive() && mUpperTransfersThisFrame == 0U) {
                        EmitUiDrawDump(registers, "upper", "modal_panel", -2, left, top, right, bottom);
                    }
                    return true;
                }
            }
            if (isDepthlessColorOverlay && mCurrentUpper3dSceneSeen &&
                (registers[0x080U] & 0x07U) == 0U && !IsAdditiveBlendQuad(registers) &&
                left <= 6.0F && right >= 394.0F &&
                ((top <= 6.0F && bottom > top && bottom <= 80.0F) ||
                 (bottom >= 234.0F && top < bottom && top >= 160.0F))) {
                if (mWideFactor > 1.0F) {
                    mQueue.SetNextDrawWidescreen(1U, 0.0F);
                }
                mQueue.SetNextDrawCompositionDomain(Sm3dlPicaCompositionDomain::Ui);
                ++mStats.UpperOrthoStretchedDraws;
                if (mUiDrawDumper.FrameActive() && mUpperTransfersThisFrame == 0U) {
                    EmitUiDrawDump(registers, "upper", "stretch", -5, left, top, right, bottom,
                                   true, left, top, right, bottom, 0.0F, true);
                }
                return true;
            }
            NoteUpperPassOverlayBounds(registers, left, right, top, bottom, isDepthlessColorOverlay);
            if (isDepthlessColorOverlay &&
                TryApplyUpperDialogTransform(registers, indexed, pagedRegisters,
                                             left, right, top, bottom, 0U, false)) {
                if (mUiDrawDumper.FrameActive() && mUpperTransfersThisFrame == 0U) {
                    EmitUiDrawDump(registers, "upper", "dialog", -3, left, top, right, bottom);
                }
                return true;
            }
            if (isDepthlessColorOverlay &&
                TryApplyUpperDimModalTransform(registers, indexed, pagedRegisters,
                                               left, right, top, bottom, 0U, false)) {
                if (mUiDrawDumper.FrameActive() && mUpperTransfersThisFrame == 0U) {
                    EmitUiDrawDump(registers, "upper", "dialog", -4, left, top, right, bottom);
                }
                return true;
            }
            if (mStretchDepthTestedOrthoDraws && !isDepthlessColorOverlay) {
                // Depth-tested world/skybox/cloud planes with ortho or constant-W
                // shaders belong to the 3D scene and must stretch edge-to-edge in
                // 16:9 rather than anchoring or clipping at 5:3 edges.
                if (mWideFactor > 1.0F) {
                    mQueue.SetNextDrawWidescreen(1U, 0.0F);
                }
                ++mStats.UpperOrthoStretchedDraws;
                if (mUiDrawDumper.FrameActive() && mUpperTransfersThisFrame == 0U) {
                    EmitUiDrawDump(registers, "upper", "keep", -1, left, top, right, bottom,
                                   true, left, top, right, bottom, 0.0F, true);
                }
                return true;
            }
            const bool allowEdgeAnchor = !mWidenDepthTestedOrthoDraws || isDepthlessColorOverlay;
            const bool inUpperDimModal = isDepthlessColorOverlay && IsUpperDimModalActive();
            const bool inDialogueBand =
                isDepthlessColorOverlay && mUpperTargetWidth >= 480U &&
                ((mUpperTopDialogSeenThisPass && bottom <= 130.0F) ||
                 (mUpperBottomDialogSeenThisPass && top >= 110.0F));
            float upperWideSide = 0.0F;
            if (allowEdgeAnchor && !inUpperDimModal && !inDialogueBand && right <= 170.0F && left >= -20.0F) {
                // High-Y end of rotated 240x400 target = presented left edge (+1).
                upperWideSide = -1.0F;
                if (mWideFactor > 1.0F) {
                    mQueue.SetNextDrawWidescreen(2U, 1.0F);
                }
                ++mStats.UpperOrthoLeftDraws;
            } else if (allowEdgeAnchor && !inUpperDimModal && !inDialogueBand && left >= 230.0F && right <= 420.0F) {
                // Low-Y end of rotated 240x400 target = presented right edge (-1).
                upperWideSide = 1.0F;
                if (mWideFactor > 1.0F) {
                    mQueue.SetNextDrawWidescreen(2U, -1.0F);
                }
                ++mStats.UpperOrthoRightDraws;
            } else {
                if (mWideFactor > 1.0F) {
                    mQueue.SetNextDrawWidescreen(2U, 0.0F);
                }
                ++mStats.UpperOrthoCenteredDraws;
            }
            if (mUiDrawDumper.FrameActive() && mUpperTransfersThisFrame == 0U) {
                EmitUiDrawDump(registers, "upper", "keep", -1, left, top, right, bottom,
                               true, left, top, right, bottom, upperWideSide, false);
            }
            if (isDepthlessColorOverlay && !IsAdditiveBlendQuad(registers)) {
                mQueue.SetNextDrawCompositionDomain(Sm3dlPicaCompositionDomain::Ui);
                NoteUpperUiBounds(left, right, top, bottom, upperWideSide);
            }
        }
    } else {
        if (mWideFactor > 1.0F) {
            mQueue.SetNextDrawWidescreen(2U, 0.0F);
        }
        ++mStats.UpperOrthoCenteredDraws;
    }
    return true;
}

void CtrWidescreenFilter::RecordUpper3dSceneProjection(
        uint8_t firstRow,
        const std::array<std::array<float, 4>, 96>& floatUniforms) noexcept {
    if (mUpperTransfersThisFrame != 0U || static_cast<size_t>(firstRow) + 3U >= floatUniforms.size()) {
        return;
    }
    for (uint8_t i = 0U; i < mCurrentUpper3dProjectionCount; ++i) {
        if (MatchesUpper3dProjection(mCurrentUpper3dProjections[i], firstRow, floatUniforms)) {
            return;
        }
    }
    if (mCurrentUpper3dProjectionCount >= mCurrentUpper3dProjections.size()) {
        return;
    }
    auto& dst = mCurrentUpper3dProjections[mCurrentUpper3dProjectionCount++];
    dst.FirstRow = firstRow;
    for (size_t r = 0U; r < 4U; ++r) {
        dst.Rows[r] = floatUniforms[firstRow + r];
    }
}

void CtrWidescreenFilter::NoteUpperPassOverlayBounds(const std::array<uint32_t, 0x300>& registers,
                                    float left, float right, float top, float bottom,
                                    bool isDepthlessColorOverlay) noexcept {
    const float drawW = right - left;
    const float drawH = bottom - top;
    if (!(drawW > 0.0F && drawH > 0.0F)) {
        return;
    }
    // Depth-tested draws and additive glow/ring VFX (dstRgb == One) are
    // never UI modals, wide overlays, or dialogue banners.
    if (!isDepthlessColorOverlay || IsAdditiveBlendQuad(registers)) {
        return;
    }
    if (mUpperTransfersThisFrame == 0U && mUpperDimScrimSeenThisPass &&
        drawW >= 120.0F && drawW < 380.0F && drawH >= 28.0F && drawH < 210.0F) {
        mUpperPauseMenuSeenThisPass = true;
    }
    if (drawW >= 200.0F && drawH >= 48.0F && drawH < 210.0F) {
        mUpperWideOverlaySeenThisPass = true;
    }
    if (mUpperTransfersThisFrame == 0U && mUpperDimScrimSeenThisPass &&
        drawW >= 165.0F && drawH >= 32.0F && drawH < 180.0F &&
        drawW >= drawH * 1.4F &&
        top >= 18.0F && top < 112.0F && bottom > 116.0F && bottom < 220.0F) {
        mUpperCenterModalSeenThisPass = true;
    }
    // Standard dialogue boxes (>= 42 px tall) plus wide bottom-band stacked
    // planks (such as wooden signpost boards whose individual rows are ~34 px).
    // Require a depthless, textured, horizontally centred draw so off-centre
    // or untextured gameplay effects never mimic a dialogue banner.
    const bool isTextured = (registers[0x080U] & 0x07U) != 0U;
    const bool dialogCentered = std::fabs((left + right) * 0.5F - 200.0F) <= 44.0F;
    const bool gameplayLowerHudActive =
        mLastLowerHudPresenceMask.load(std::memory_order_relaxed) != 0U;
    const bool isWideBottomBandPlank =
        drawW >= (gameplayLowerHudActive ? 240.0F : 300.0F) &&
        drawH >= 24.0F && drawH < 42.0F && top >= 108.0F && bottom >= 165.0F;
    if (mUpperTransfersThisFrame == 0U && !mUpperPostDialogDimScrimSeenThisPass &&
        isDepthlessColorOverlay && isTextured && dialogCentered &&
        ((drawW >= 180.0F && drawH >= 42.0F && drawH < 210.0F) || isWideBottomBandPlank)) {
        if (top >= 40.0F && bottom >= 165.0F) {
            mUpperBottomDialogSeenThisPass = true;
        }
        if (!isWideBottomBandPlank && drawW >= 220.0F && drawW >= drawH * 1.4F &&
            top <= 75.0F && bottom <= 155.0F) {
            mUpperTopDialogSeenThisPass = true;
        }
        // Center-screen dialogue boxes (e.g. mid-screen shout/callout bubbles
        // sitting in the vertical band between top and bottom dialog zones,
        // without a preceding dim scrim) scale consistently via UpperDialogTransform
        // so they never render oversized unpaused or jump when Pause opens.
        if (!isWideBottomBandPlank && !mUpperDimScrimSeenThisPass &&
            drawW >= 220.0F && drawW >= drawH * 1.4F && drawH < 110.0F &&
            top >= 60.0F && top <= 112.0F && bottom >= 136.0F && bottom <= 170.0F) {
            mUpperCenterDialogSeenThisPass = true;
        }
        const bool inBottomBand = (top >= 108.0F && bottom >= 165.0F);
        const bool inDialogBand = (top >= 108.0F || bottom <= 136.0F);
        const bool allowNarrowBand =
            (gameplayLowerHudActive || mUpperBandDialogActive.load(std::memory_order_relaxed)) &&
            !mLowerMenuShown.load(std::memory_order_relaxed) &&
            (inBottomBand || (!mUpperCenterModalSeenThisPass &&
                              !mUpperCenterModalActive.load(std::memory_order_relaxed)));
        const float bandMinWidth = allowNarrowBand ? 240.0F : 320.0F;
        if (inDialogBand && (drawW >= bandMinWidth || isWideBottomBandPlank)) {
            mUpperBandDialogSeenThisPass = true;
        }
    }
}

void CtrWidescreenFilter::RecordUpperDrawProbes(const std::array<uint32_t, 0x300>& registers,
                               float left, float right, float top, float bottom,
                               bool isDepthlessColorOverlay) noexcept {
    if (mUpperDrawProbeCount == 0U || mUpperTransfersThisFrame != 0U) {
        return;
    }
    const float drawW = right - left;
    const float drawH = bottom - top;
    if (!(drawW > 0.0F && drawH > 0.0F)) {
        return;
    }
    const bool textured = (registers[0x080U] & 0x07U) != 0U;
    const uint32_t tex0Dim = registers[0x082U];
    const uint16_t tex0W = static_cast<uint16_t>((tex0Dim >> 16U) & 0x7FFU);
    const uint16_t tex0H = static_cast<uint16_t>(tex0Dim & 0x7FFU);
    constexpr float kTol = 2.5F;
    for (uint8_t i = 0U; i < mUpperDrawProbeCount; ++i) {
        const uint8_t bit = static_cast<uint8_t>(1U << i);
        if ((mCurrentUpperProbeMask & bit) != 0U) {
            continue;
        }
        const auto& p = mUpperDrawProbes[i];
        if (p.DepthlessOnly && !isDepthlessColorOverlay) {
            continue;
        }
        if (p.TexturedOnly && !textured) {
            continue;
        }
        if (p.RequiredTextureWidth != 0U && tex0W != p.RequiredTextureWidth) {
            continue;
        }
        if (p.RequiredTextureHeight != 0U && tex0H != p.RequiredTextureHeight) {
            continue;
        }
        if (left >= p.SrcLeft - kTol && right <= p.SrcRight + kTol &&
            top >= p.SrcTop - kTol && bottom <= p.SrcBottom + kTol &&
            drawW <= p.MaxDrawWidth && drawH <= p.MaxDrawHeight &&
            drawW >= p.MinDrawWidth && drawH >= p.MinDrawHeight) {
            mCurrentUpperProbeMask |= bit;
        }
    }
}

void CtrWidescreenFilter::TryApplyLowerPopupTransform(const std::array<uint32_t, 0x300>& registers,
                                     bool indexed,
                                     const Sm3dlPicaRegisterFile* pagedRegisters,
                                     float left, float top, float right, float bottom,
                                     float vpHalfW, float vpHalfH,
                                     int32_t vpCornerX, int32_t vpCornerY,
                                     bool inCompose) noexcept {
    if (!mLowerPopupTransform.Valid() ||
        mLowerPopupTransformSuppressed.load(std::memory_order_relaxed)) {
        mLatchedLowerPopupAnchorValid = false;
        return;
    }
    const auto& cfg = mLowerPopupTransform;
    if (cfg.ActiveOnlyDuringCompose && !inCompose) {
        return;
    }
    const float drawW = right - left;
    const float drawH = bottom - top;
    const bool isFullscreen =
        (left <= 4.0F && right >= 316.0F && top <= 4.0F && bottom >= 236.0F);
    if (isFullscreen || !(drawW > 0.0F && drawH > 0.0F)) {
        return;
    }
    bool apply = false;
    float refSrcLeft = mCurrentLowerPopupSrcLeft;
    float refSrcTop = mCurrentLowerPopupSrcTop;
    float refDstLeft = mCurrentLowerPopupDstLeft;
    float refDstTop = mCurrentLowerPopupDstTop;
    if (!mCurrentLowerPopupActive) {
        const uint32_t tex0Dim = registers[0x082U];
        const uint16_t tex0W = static_cast<uint16_t>((tex0Dim >> 16U) & 0x7FFU);
        const uint16_t tex0H = static_cast<uint16_t>(tex0Dim & 0x7FFU);
        const bool texOk =
            (cfg.ProbeTextureWidth == 0U || tex0W == cfg.ProbeTextureWidth) &&
            (cfg.ProbeTextureHeight == 0U || tex0H == cfg.ProbeTextureHeight);
        bool vtxOk = true;
        if (texOk && cfg.ProbeMinVertexCount > 0U &&
            drawW >= cfg.ProbeMinWidth && drawW <= cfg.ProbeMaxWidth &&
            drawH >= cfg.ProbeMinHeight && drawH <= cfg.ProbeMaxHeight) {
            (void)EnsureScratchGroupsDecoded(
                CtrWidescreenMeasureDetail::kDirtyVertexInput,
                registers, indexed, pagedRegisters);
            vtxOk = mDecodedTracker.State().VertexInput.VertexCount >= cfg.ProbeMinVertexCount;
        }
        if (texOk && vtxOk &&
            drawW >= cfg.ProbeMinWidth && drawW <= cfg.ProbeMaxWidth &&
            drawH >= cfg.ProbeMinHeight && drawH <= cfg.ProbeMaxHeight &&
            left >= cfg.ProbeMinLeft && right <= cfg.ProbeMaxRight &&
            top >= cfg.ProbeMinTop && bottom <= cfg.ProbeMaxBottom) {
            mCurrentLowerPopupActive = true;
            mCurrentLowerPopupSrcLeft = left;
            mCurrentLowerPopupSrcTop = top;
            mCurrentLowerPopupSrcRight = right;
            mCurrentLowerPopupSrcBottom = bottom;
            const float dstW = drawW * cfg.Scale;
            const float dstH = drawH * cfg.Scale;
            const float cx = (left + right) * 0.5F;
            const float maxDstLeft = std::max(cfg.ClampLeft, cfg.ClampRight - dstW);
            const float maxDstTop = std::max(cfg.ClampTop, cfg.ClampBottom - dstH);
            float targetLeft = cx - dstW * 0.5F;
            float anchorY = std::clamp(cfg.AnchorY, 0.0F, 1.0F);
            if (cfg.AnchorProbeIndex >= 0) {
                const float balloonCy = (top + bottom) * 0.5F;
                float bestDistSq = 1.0e18F;
                bool foundAnchor = false;
                float anchorCx = cx;
                float anchorCy = balloonCy;
                for (size_t pi = 0U; pi < mCurrentLowerProbeQuadCount; ++pi) {
                    const auto q = CtrTitleProfile::UnpackLowerProbeQuad(mCurrentLowerProbeQuads[pi]);
                    if (static_cast<int>(q.Probe) != static_cast<int>(cfg.AnchorProbeIndex)) {
                        continue;
                    }
                    const float qx = (q.Left + q.Right) * 0.5F;
                    const float qy = (q.Top + q.Bottom) * 0.5F;
                    const float dx = qx - cx;
                    const float dy = qy - balloonCy;
                    const float d2 = dx * dx + dy * dy;
                    if (d2 < bestDistSq) {
                        bestDistSq = d2;
                        anchorCx = qx;
                        anchorCy = qy;
                        foundAnchor = true;
                    }
                }
                if (foundAnchor) {
                    mLatchedLowerPopupAnchorValid = true;
                    mLatchedLowerPopupAnchorCx = anchorCx;
                    mLatchedLowerPopupAnchorCy = anchorCy;
                } else if (mLatchedLowerPopupAnchorValid) {
                    // Reuse the active popup's latched anchor if the selected-element
                    // probe briefly changes size or fades during open/close animations.
                    anchorCx = mLatchedLowerPopupAnchorCx;
                    anchorCy = mLatchedLowerPopupAnchorCy;
                    foundAnchor = true;
                }
                if (foundAnchor) {
                    const float fixedX = std::clamp(anchorCx, left, right);
                    targetLeft = fixedX - (fixedX - left) * cfg.Scale;
                    anchorY = (balloonCy < anchorCy) ? 1.0F : 0.0F;
                }
            }
            const float targetTop = top + (drawH - dstH) * anchorY + cfg.OffsetY;
            mCurrentLowerPopupDstLeft = std::clamp(targetLeft, cfg.ClampLeft, maxDstLeft);
            mCurrentLowerPopupDstTop = std::clamp(targetTop, cfg.ClampTop, maxDstTop);
            mCurrentLowerPopupDstRight = mCurrentLowerPopupDstLeft + dstW;
            mCurrentLowerPopupDstBottom = mCurrentLowerPopupDstTop + dstH;
            refSrcLeft = mCurrentLowerPopupSrcLeft;
            refSrcTop = mCurrentLowerPopupSrcTop;
            refDstLeft = mCurrentLowerPopupDstLeft;
            refDstTop = mCurrentLowerPopupDstTop;
            apply = true;
        }
    } else {
        if (left >= mCurrentLowerPopupSrcLeft - cfg.ChildPadLeft &&
            right <= mCurrentLowerPopupSrcRight + cfg.ChildPadRight &&
            top >= mCurrentLowerPopupSrcTop - cfg.ChildPadTop &&
            bottom <= mCurrentLowerPopupSrcBottom + cfg.ChildPadBottom &&
            drawW <= cfg.ProbeMaxWidth + 16.0F &&
            drawH <= cfg.ProbeMaxHeight + 80.0F) {
            apply = true;
        }
    }
    if (!apply) {
        return;
    }
    const float s = cfg.Scale;
    const float relX = static_cast<float>(vpCornerX - mLowerBaseCornerX);
    const float relY = static_cast<float>(vpCornerY - mLowerBaseCornerY);
    const float newRelX = (kCtrLowerScreenHeight - refDstTop) -
                          s * (kCtrLowerScreenHeight - refSrcTop) + s * relX;
    const float newRelY = (kCtrLowerScreenWidth - refDstLeft) -
                          s * (kCtrLowerScreenWidth - refSrcLeft) + s * relY;
    (void)EnsureScratchGroupsDecoded(
        CtrWidescreenMeasureDetail::kDirtyViewportScissor,
        registers, indexed, pagedRegisters);
    Sm3dlPicaViewportState viewport = mDecodedTracker.State().Viewport;
    viewport.CornerX = static_cast<int16_t>(mLowerBaseCornerX + std::lround(newRelX));
    viewport.CornerY = static_cast<int16_t>(mLowerBaseCornerY + std::lround(newRelY));
    viewport.HalfWidth = vpHalfW * s;
    viewport.HalfHeight = vpHalfH * s;
    mQueue.SetNextDrawViewport(viewport);
}

CtrWidescreenFilter::UpperHudMatch CtrWidescreenFilter::MatchUpperHudRegion(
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
    const uint8_t upperProbeMask =
        static_cast<uint8_t>(mCurrentUpperProbeMask | mLastUpperProbeMask);
    const uint8_t lowerAbsentFrames = mLowerHudAbsentFrames.load(std::memory_order_relaxed);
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
        if (r.RequireUpperProbeMask != 0U &&
            (upperProbeMask & r.RequireUpperProbeMask) != r.RequireUpperProbeMask) {
            continue;
        }
        if (r.ExcludeUpperProbeMask != 0U &&
            (upperProbeMask & r.ExcludeUpperProbeMask) != 0U) {
            continue;
        }
        const bool lowerHudSuppressed = mLowerHudSuppressed.load(std::memory_order_relaxed);
        const bool lowerHudAbsent =
            mLastLowerHudPresenceMask.load(std::memory_order_relaxed) == 0U &&
            lowerAbsentFrames > r.LowerHudGraceFrames;
        const bool lowerHudGateFailed =
            r.RequireLowerHudPresent && (lowerHudSuppressed || lowerHudAbsent);
        const bool allowHideWithHudDespiteLowerSuppressed =
            lowerHudSuppressed && r.HideWithHud && (hideHud || modalHideHud);
        if (lowerHudGateFailed && !allowHideWithHudDespiteLowerSuppressed) {
            continue;
        }
        const float padL = (r.OffscreenSlideMargin > 0.0F && left < 0.0F)
                               ? r.OffscreenSlideMargin : 0.0F;
        const float padT = (r.OffscreenSlideMargin > 0.0F && top < 0.0F)
                               ? r.OffscreenSlideMargin : 0.0F;
        const float padR = (r.OffscreenSlideMargin > 0.0F && right > kCtrUpperScreenWidth)
                               ? r.OffscreenSlideMargin : 0.0F;
        const float padB = (r.OffscreenSlideMargin > 0.0F && bottom > kCtrUpperScreenHeight)
                               ? r.OffscreenSlideMargin : 0.0F;
        const float topLimit =
            (modalHideHud && r.HideWithHud) ? (r.SrcTop - kModalShiftUpTol - kTol - padT)
                                            : (r.SrcTop - kTol - padT);
        if (left < r.SrcLeft - kTol - padL || right > r.SrcRight + kTol + padR ||
            top < topLimit || bottom > r.SrcBottom + kTol + padB ||
            drawW > r.MaxDrawWidth || drawH > r.MaxDrawHeight ||
            drawW < r.MinDrawWidth || drawH < r.MinDrawHeight ||
            (r.MinRight > 0.0F && right < r.MinRight)) {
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
        if (lowerHudGateFailed) {
            continue;
        }
        if (r.SuppressDuringWideOverlay && wideOverlayActive) {
            continue;
        }
        if (r.Action == UpperHudAction::Suppress) {
            if (!r.RequiresLowerHudComposed || lowerComposed) {
                return {UpperHudMatchOutcome::Drop, &r, 0.0F, 0.0F, false};
            }
            continue;
        }
        if (r.Action == UpperHudAction::StretchWide) {
            return {UpperHudMatchOutcome::StretchWide, &r, 0.0F, 0.0F, false};
        }
        if (!relocateEnabled) {
            continue;
        }
        if (r.SuppressBelowTop > 0.0F && top > r.SuppressBelowTop) {
            return {UpperHudMatchOutcome::Drop, &r, 0.0F, 0.0F, false};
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

void CtrWidescreenFilter::ApplyUpperHudRelocation(const CtrTitleProfile::UpperHudRegion& r,
                                 uint8_t projWideRow,
                                 bool isPerspective,
                                 float nudgeX,
                                 float nudgeY) noexcept {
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
    Sm3dlPicaViewportState viewport = mDecodedTracker.State().Viewport;
    const float xScale = mCurrentUpperXScale;
    viewport.CornerX = static_cast<int16_t>(std::lround(
        static_cast<float>(mUpperBaseCornerX) + static_cast<float>(placed.CornerX) * xScale));
    viewport.CornerY = static_cast<int16_t>(mUpperBaseCornerY + placed.CornerY);
    viewport.HalfWidth = placed.HalfWidth * xScale;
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
            const float cx = static_cast<float>(mUpperBaseCornerX) +
                             (kCtrUpperScreenHeight - t.Y - sc * (kCtrUpperScreenHeight - r.AnchorY)) * xScale;
            const float cy = static_cast<float>(mUpperBaseCornerY) +
                             (halfUpper - effTx - sc * (halfUpper - r.AnchorX)) / effFactor +
                             halfUpper * (1.0F - sc);
            return std::array<float, 4>{kCtrTargetHalfWidth * sc * xScale, kCtrUpperTargetHalfHeight * sc, cx, cy};
        };
        StageHudViewportLinear(viewport, upperFloatAt(1.0F), upperFloatAt(0.75F), true);
    }
    if (mWideFactor > 1.0F) {
        if (isPerspective) {
            mQueue.SetNextDrawWidescreen(1U, 0.0F);
            mQueue.ScaleNextDrawVertexUniformRow(projWideRow, 1.0F / mWideFactor);
        } else {
            mQueue.SetNextDrawWidescreen(2U, -r.WideSide);
        }
    }
    mQueue.SetNextDrawCompositionDomain(Sm3dlPicaCompositionDomain::Ui);
    if (r.ClipToSourceRegion) {
        const auto clampPx = [](float v, float limit) -> uint16_t {
            return static_cast<uint16_t>(std::clamp(v, 0.0F, limit));
        };
        const float maxX = static_cast<float>(mUpperBaseCornerX) + kCtrUpperScreenHeight * xScale - 1.0F;
        const float maxY = static_cast<float>(mUpperBaseCornerY) + kCtrUpperScreenWidth - 1.0F;
        Sm3dlPicaScissorState clip{};
        clip.Mode = Sm3dlPicaScissorMode::Include;
        clip.X1 = clampPx(static_cast<float>(mUpperBaseCornerX) +
                              std::floor((kCtrUpperScreenHeight - r.SrcBottom) * xScale),
                          maxX);
        clip.X2 = clampPx(static_cast<float>(mUpperBaseCornerX) +
                              std::ceil((kCtrUpperScreenHeight - r.SrcTop) * xScale),
                          maxX);
        clip.Y1 = clampPx(static_cast<float>(mUpperBaseCornerY) +
                              std::floor(kCtrUpperScreenWidth - r.SrcRight),
                          maxY);
        clip.Y2 = clampPx(static_cast<float>(mUpperBaseCornerY) +
                              std::ceil(kCtrUpperScreenWidth - r.SrcLeft),
                          maxY);
        mQueue.SetNextDrawSourceClip(clip, false);
    }
    ++mStats.RelocatedUpperHudDraws;
}

CtrWidescreenFilter::UpperModalPanelOutcome CtrWidescreenFilter::TryApplyUpperModalPanelTransform(
        const std::array<uint32_t, 0x300>& registers,
        bool indexed,
        const Sm3dlPicaRegisterFile* pagedRegisters,
        float left, float right, float top, float bottom,
        uint8_t projWideRow, bool isPerspective) noexcept {
    if (!mUpperModalPanelTransform.Valid()) {
        return UpperModalPanelOutcome::NoMatch;
    }
    const uint8_t tab = mActiveModalTab.load(std::memory_order_relaxed);
    const bool tabMatches =
        tab < 8U && (mUpperModalPanelTransform.ActiveTabMask & static_cast<uint8_t>(1U << tab)) != 0U;
    const float drawW = right - left;
    const float drawH = bottom - top;
    if (!(drawW > 0.0F && drawH > 0.0F) || (drawW >= 390.0F && drawH >= 230.0F)) {
        return UpperModalPanelOutcome::NoMatch;
    }
    const auto& cfg = mUpperModalPanelTransform;
    constexpr float kTol = 2.5F;
    if (cfg.HasSuppressRect() &&
        (tabMatches ||
         (mUpperModalSuppressGracePasses > 0U && !mUpperBottomDialogSeenThisPass &&
          !mUpperBottomDialogActive.load(std::memory_order_relaxed)))) {
        if (left >= cfg.SuppressLeft - kTol && right <= cfg.SuppressRight + kTol &&
            top >= cfg.SuppressTop - kTol && bottom <= cfg.SuppressBottom + kTol) {
            if (tabMatches) {
                mUpperModalSuppressGracePasses = cfg.SuppressExitGracePasses;
            }
            return UpperModalPanelOutcome::Drop;
        }
    }
    if (!tabMatches) {
        return UpperModalPanelOutcome::NoMatch;
    }
    if (left < cfg.SrcLeft - kTol || right > cfg.SrcRight + kTol ||
        top < cfg.SrcTop - kTol || bottom > cfg.SrcBottom + kTol) {
        return UpperModalPanelOutcome::NoMatch;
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
    (void)EnsureScratchGroupsDecoded(
        CtrWidescreenMeasureDetail::kDirtyViewportScissor,
        registers, indexed, pagedRegisters);
    Sm3dlPicaViewportState viewport = mDecodedTracker.State().Viewport;
    viewport.CornerX = static_cast<int16_t>(std::lround(
        static_cast<float>(mUpperBaseCornerX) + static_cast<float>(placed.CornerX) * mCurrentUpperXScale));
    viewport.CornerY = static_cast<int16_t>(mUpperBaseCornerY + placed.CornerY);
    viewport.HalfWidth = placed.HalfWidth * mCurrentUpperXScale;
    viewport.HalfHeight = placed.HalfHeight;
    mQueue.SetNextDrawViewport(viewport);
    if (mWideFactor > 1.0F) {
        if (isPerspective) {
            mQueue.SetNextDrawWidescreen(1U, 0.0F);
            mQueue.ScaleNextDrawVertexUniformRow(projWideRow, 1.0F / mWideFactor);
        } else {
            mQueue.SetNextDrawWidescreen(2U, -cfg.WideSide);
        }
    }
    mQueue.SetNextDrawCompositionDomain(Sm3dlPicaCompositionDomain::Ui);
    ++mStats.TransformedUpperDialogDraws;
    return UpperModalPanelOutcome::Relocated;
}

bool CtrWidescreenFilter::TryApplyUpperDialogTransform(const std::array<uint32_t, 0x300>& registers,
                                      bool indexed,
                                      const Sm3dlPicaRegisterFile* pagedRegisters,
                                      float left, float right, float top, float bottom,
                                      uint8_t projWideRow, bool isPerspective) noexcept {
    if (!mUpperDialogTransform.Valid()) {
        return false;
    }
    if (mUpperPostDialogDimScrimSeenThisPass) {
        // Nothing drawn on top of a post-dialogue dim scrim (e.g. native Pause
        // opened over an active dialogue box) belongs to the dialogue beneath.
        return false;
    }
    // Never slice centered confirmation / pause modals sitting over a dim
    // scrim or straddling the middle gap between top and bottom dialog bands.
    // A dialogue box as wide as the screen stays a dialogue over a
    // blended full-screen quad.
    // While the lower screen is a menu of its own (a file list, a
    // save prompt), a bar along the bottom belongs to that menu.
    const bool lowerModalActive =
        mLowerMenuShown.load(std::memory_order_relaxed) ||
        mLowerAutoModalPending.load(std::memory_order_relaxed);
    const bool lowerMenuOrBootActive =
        lowerModalActive ||
        mLastLowerTexturedDraws.load(std::memory_order_relaxed) >= 10U;
    const bool upper3dSceneRecent =
        mCurrentUpper3dSceneSeen ||
        mUpper3dSceneActive.load(std::memory_order_relaxed) ||
        mUpper3dSceneGracePasses > 0U;
    const bool preScrimOfPostDialogModal =
        mUpperPostDialogDimScrimActive.load(std::memory_order_relaxed) &&
        !mUpperDimScrimSeenThisPass;
    const bool bandDialog = (mUpperBandDialogSeenThisPass ||
                             mUpperBandDialogActive.load(std::memory_order_relaxed)) &&
                            !mLowerMenuShown.load(std::memory_order_relaxed);
    const bool centerModal = mUpperCenterModalSeenThisPass ||
                             (!preScrimOfPostDialogModal &&
                              mUpperCenterModalActive.load(std::memory_order_relaxed));
    // Keep bottom-band preview/status bars (top >= 120) compactly scaled
    // through full-screen 3D flyover crossfades, fade-in/out gaps, and
    // centered confirmation banners while a lower-screen menu with a live 3D
    // backdrop (such as File Select) is active or warming up.
    const bool keepLowerMenuBottomBar =
        lowerMenuOrBootActive && upper3dSceneRecent && top >= 120.0F;
    // When a centre popup (such as a map-unlock card) opens above an active
    // bottom dialogue banner, leave the centre card untransformed while
    // keeping the bottom dialogue band (top >= 108) compactly scaled.
    if (centerModal && !(bandDialog && top >= 108.0F) &&
        !(lowerModalActive && upper3dSceneRecent && top >= 150.0F)) {
        if (!bandDialog && !(lowerModalActive && upper3dSceneRecent)) {
            mUpperDialogTransformHeldThisPass = true;
        }
        return false;
    }
    if (!bandDialog && !keepLowerMenuBottomBar &&
        (mUpperDimScrimSeenThisPass ||
         (!preScrimOfPostDialogModal &&
          mUpperPauseDimActive.load(std::memory_order_relaxed)))) {
        if (!(lowerModalActive && upper3dSceneRecent)) {
            mUpperDialogTransformHeldThisPass = true;
        }
        return false;
    }
    const float drawW = right - left;
    const float drawH = bottom - top;
    if (!(drawW > 0.0F && drawH > 0.0F) || (drawW >= 390.0F && drawH >= 230.0F)) {
        return false;
    }
    const auto& cfg = mUpperDialogTransform;
    constexpr float kTol = 2.5F;
    // A box of the pass before counts only when that pass was free to
    // move it: a bar that was held in place (under a menu's scrim) must
    // not shrink whatever is drawn in its area the frame after it goes.
    const bool carried =
        !mUpperDialogTransformHeldLastPass || (lowerModalActive && upper3dSceneRecent && top >= 150.0F);
    const bool isAdditiveDialogGlow =
        IsAdditiveBlendQuad(registers) && ((registers[0x080U] & 0x07U) != 0U) &&
        std::fabs((left + right) * 0.5F - 200.0F) <= 12.0F &&
        drawW >= 300.0F && drawH >= 52.0F && drawH <= 115.0F;
    const bool bottomActive =
        mUpperBottomDialogSeenThisPass ||
        (carried && (mUpperBottomDialogActive.load(std::memory_order_relaxed) ||
                     mUpperBottomDialogGracePasses > 0U)) ||
        (isAdditiveDialogGlow && top >= 120.0F && bottom <= cfg.SrcBottom + kTol);
    const bool topActive =
        cfg.ApplyToTopDialog && cfg.TopSrcBottom > cfg.TopSrcTop &&
        (mUpperTopDialogSeenThisPass ||
         (carried && (mUpperTopDialogActive.load(std::memory_order_relaxed) ||
                      mUpperTopDialogGracePasses > 0U)) ||
         (isAdditiveDialogGlow && top >= cfg.TopSrcTop - kTol && bottom <= 110.0F));
    const bool centerActive =
        mUpperCenterDialogSeenThisPass ||
        (carried && (mUpperCenterDialogActive.load(std::memory_order_relaxed) ||
                     mUpperCenterDialogGracePasses > 0U));
    float anchorY = 0.0F;
    float targetY = 0.0F;
    bool matched = false;
    const bool inChoiceBand =
        cfg.ChoiceSrcRight > cfg.ChoiceSrcLeft && cfg.ChoiceSrcBottom > cfg.ChoiceSrcTop &&
        left >= cfg.ChoiceSrcLeft - kTol && right <= cfg.ChoiceSrcRight + kTol &&
        top >= cfg.ChoiceSrcTop - kTol && bottom <= cfg.ChoiceSrcBottom + kTol &&
        (cfg.ChoiceMaxDrawHeight <= 0.0F || drawH <= cfg.ChoiceMaxDrawHeight);
    if (bottomActive &&
        ((left >= cfg.SrcLeft - kTol && right <= cfg.SrcRight + kTol &&
          top >= cfg.SrcTop - kTol && bottom <= cfg.SrcBottom + kTol) ||
         inChoiceBand)) {
        anchorY = cfg.AnchorY;
        targetY = cfg.TargetY;
        matched = true;
    } else if (topActive &&
               ((left >= cfg.SrcLeft - kTol && right <= cfg.SrcRight + kTol &&
                 top >= cfg.TopSrcTop - kTol && bottom <= cfg.TopSrcBottom + kTol) ||
                inChoiceBand)) {
        anchorY = cfg.TopAnchorY;
        targetY = cfg.TopTargetY;
        matched = true;
    } else if (centerActive &&
               ((left >= cfg.SrcLeft - kTol && right <= cfg.SrcRight + kTol &&
                 top >= 50.0F - kTol && bottom <= 180.0F + kTol) ||
                inChoiceBand)) {
        anchorY = 120.0F;
        targetY = 120.0F;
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
    (void)EnsureScratchGroupsDecoded(
        CtrWidescreenMeasureDetail::kDirtyViewportScissor,
        registers, indexed, pagedRegisters);
    Sm3dlPicaViewportState viewport = mDecodedTracker.State().Viewport;
    viewport.CornerX = static_cast<int16_t>(std::lround(
        static_cast<float>(mUpperBaseCornerX) + static_cast<float>(placed.CornerX) * mCurrentUpperXScale));
    viewport.CornerY = static_cast<int16_t>(mUpperBaseCornerY + placed.CornerY);
    viewport.HalfWidth = placed.HalfWidth * mCurrentUpperXScale;
    viewport.HalfHeight = placed.HalfHeight;
    mQueue.SetNextDrawViewport(viewport);
    if (mWideFactor > 1.0F) {
        if (isPerspective) {
            mQueue.SetNextDrawWidescreen(1U, 0.0F);
            mQueue.ScaleNextDrawVertexUniformRow(projWideRow, 1.0F / mWideFactor);
        } else {
            mQueue.SetNextDrawWidescreen(2U, 0.0F);
        }
    }
    mQueue.SetNextDrawCompositionDomain(Sm3dlPicaCompositionDomain::Ui);
    const float tLeft = cfg.TargetX + (left - cfg.AnchorX) * cfg.Scale;
    const float tRight = cfg.TargetX + (right - cfg.AnchorX) * cfg.Scale;
    const float tTop = targetY + (top - anchorY) * cfg.Scale;
    const float tBottom = targetY + (bottom - anchorY) * cfg.Scale;
    NoteUpperUiBounds(tLeft, tRight, tTop, tBottom, 0.0F);
    ++mStats.TransformedUpperDialogDraws;
    return true;
}

bool CtrWidescreenFilter::TryApplyUpperDimModalTransform(const std::array<uint32_t, 0x300>& registers,
                                        bool indexed,
                                        const Sm3dlPicaRegisterFile* pagedRegisters,
                                        float left, float right, float top, float bottom,
                                        uint8_t projWideRow, bool isPerspective) noexcept {
    if (mUpperDimModalScale <= 0.0F || !IsUpperDimModalActive()) {
        return false;
    }
    const float drawW = right - left;
    const float drawH = bottom - top;
    if (!(drawW > 0.0F && drawH > 0.0F) || (drawW >= 390.0F && drawH >= 230.0F)) {
        return false;
    }
    // Keep narrow top-edge minigame timers and status counters pinned in
    // their steady top position during start-countdown banners.
    if (bottom <= 58.0F && drawW < 180.0F) {
        return false;
    }
    const float s = mUpperDimModalScale;
    const float cx = kCtrUpperScreenWidth * 0.5F;
    const float cy = kCtrUpperScreenHeight * 0.5F;
    CtrUpperScreenPlacement placement{};
    placement.Moves = true;
    placement.Scale = s;
    placement.AnchorX = cx;
    placement.AnchorY = cy;
    placement.TargetX = cx;
    placement.TargetY = cy;
    placement.WideSide = 0.0F;
    const auto placed = CtrUpperScreenViewportFor(
        placement, isPerspective ? mWideFactor : 1.0F);
    (void)EnsureScratchGroupsDecoded(
        CtrWidescreenMeasureDetail::kDirtyViewportScissor,
        registers, indexed, pagedRegisters);
    Sm3dlPicaViewportState viewport = mDecodedTracker.State().Viewport;
    viewport.CornerX = static_cast<int16_t>(std::lround(
        static_cast<float>(mUpperBaseCornerX) + static_cast<float>(placed.CornerX) * mCurrentUpperXScale));
    viewport.CornerY = static_cast<int16_t>(mUpperBaseCornerY + placed.CornerY);
    viewport.HalfWidth = placed.HalfWidth * mCurrentUpperXScale;
    viewport.HalfHeight = placed.HalfHeight;
    mQueue.SetNextDrawViewport(viewport);
    if (isPerspective) {
        if (mWideFactor > 1.0F) {
            mQueue.SetNextDrawWidescreen(1U, 0.0F);
            mQueue.ScaleNextDrawVertexUniformRow(projWideRow, 1.0F / mWideFactor);
        }
        ++mStats.UpperPerspectiveDraws;
    } else {
        if (mWideFactor > 1.0F) {
            mQueue.SetNextDrawWidescreen(2U, 0.0F);
        }
        ++mStats.UpperOrthoCenteredDraws;
    }
    mQueue.SetNextDrawCompositionDomain(Sm3dlPicaCompositionDomain::Ui);
    NoteUpperUiBounds(cx + (left - cx) * s, cx + (right - cx) * s,
                      cy + (top - cy) * s, cy + (bottom - cy) * s, 0.0F);
    return true;
}

void CtrWidescreenFilter::NoteUpperUiBounds(float left, float right, float top, float bottom,
                           float upperWideSide) noexcept {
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
            EffectiveLowerTargetX(r) + nudgeX, EffectiveLowerTargetY(r) + nudgeY, r.WideSide, hudScale);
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

void CtrWidescreenFilter::UpdateLowerClassifiers(uint32_t draws, uint8_t matchedHudMask,
                                uint8_t autoProbeHits, uint8_t quickTapProbeHits) noexcept {
    if (mLowerAutoModeRuleCount > 0U) {
        int rawWinner = -1;
        for (uint8_t i = 0U; i < mLowerAutoModeRuleCount; ++i) {
            const auto& rule = mLowerAutoModeRules[i];
            const bool needsProbe = rule.HasProbeRect() || rule.RequiredTextureWidth != 0U ||
                                    rule.RequiredTextureHeight != 0U;
            const bool probeOk = !needsProbe || ((autoProbeHits & static_cast<uint8_t>(1U << i)) != 0U);
            const bool hudOk = (!rule.RequireNoLowerHudMatch || (matchedHudMask == 0U)) &&
                               (!rule.RequireLowerHudMatch || (matchedHudMask != 0U));
            const bool upperOverlayOk =
                !rule.RequireNoUpperOverlay ||
                (!mUpperWideOverlayActive.load(std::memory_order_relaxed) &&
                 !mUpperBottomDialogActive.load(std::memory_order_relaxed) &&
                 !mUpperTopDialogActive.load(std::memory_order_relaxed));
            const bool countOk = draws >= rule.MinTexturedDraws && draws <= rule.MaxTexturedDraws;
            const bool upperOverlayPresentOk =
                !rule.RequireUpperOverlay || mUpperWideOverlayActive.load(std::memory_order_relaxed);
            if (rule.Valid() && probeOk && hudOk && upperOverlayOk && upperOverlayPresentOk && countOk) {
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
                (activeRule.RequireNoLowerHudMatch && matchedHudMask != 0U) ||
                (activeRule.RequireLowerHudMatch && matchedHudMask == 0U && draws > 0U);
            const bool fastFullMenuExit =
                activeRule.Action == LowerScreenAutoAction::SubtitleStrip &&
                !activeRule.HoldsOffAutoModal &&
                draws > activeRule.MaxTexturedDraws;
            const uint8_t exitNeed =
                (fastHudExit || fastFullMenuExit) ? 1U : std::max<uint8_t>(1U, activeRule.ExitStreak);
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
            const bool blockedModalPreempt =
                active >= 0 && mLowerAutoModeRules[active].HoldsOffAutoModal &&
                mLowerAutoModeRules[active].Action == LowerScreenAutoAction::SubtitleStrip &&
                mLowerAutoModeRules[rawWinner].Action == LowerScreenAutoAction::AutoModal;
            if (!blockedSubtitlePreempt && !blockedModalPreempt) {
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
        const auto isModalRule = [&](int index) noexcept {
            return index >= 0 && index < static_cast<int>(mLowerAutoModeRuleCount) &&
                   mLowerAutoModeRules[index].Action == LowerScreenAutoAction::AutoModal;
        };
        bool autoModalPending = false;
        bool subtitleStripPending = false;
        for (uint8_t i = 0U; i < mLowerAutoModeRuleCount; ++i) {
            if (mAutoModeEnterStreaks[i] == 0U) {
                continue;
            }
            if (mLowerAutoModeRules[i].Action == LowerScreenAutoAction::AutoModal) {
                autoModalPending = true;
            } else if (mLowerAutoModeRules[i].Action == LowerScreenAutoAction::SubtitleStrip) {
                subtitleStripPending = true;
            }
        }
        mLowerAutoModalPending.store(autoModalPending, std::memory_order_relaxed);
        mLowerSubtitleStripPending.store(subtitleStripPending, std::memory_order_relaxed);
        mLowerMenuShown.store(isModalRule(rawWinner) || isModalRule(active), std::memory_order_relaxed);
    }

    if (mLowerQuickTapRuleCount > 0U) {
        int rawWinner = -1;
        for (uint8_t i = 0U; i < mLowerQuickTapRuleCount; ++i) {
            const auto& rule = mLowerQuickTapRules[i];
            const bool probeOk = !rule.HasProbeRect() || ((quickTapProbeHits & static_cast<uint8_t>(1U << i)) != 0U);
            const bool hudOk = (!rule.RequireNoLowerHudMatch || (matchedHudMask == 0U)) &&
                               (!rule.RequireLowerHudMatch || (matchedHudMask != 0U));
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

void CtrWidescreenFilter::StageHudViewportLinear(const Sm3dlPicaViewportState& expectedViewport,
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

std::array<float, 4> CtrWidescreenFilter::EvaluateDimOverlayTevColor(
    const std::array<uint32_t, 0x300>& registers,
    const std::array<float, 4>& vertexColor) noexcept {
    constexpr std::array<uint16_t, 6> kStageRegs{
        0x0C0U, 0x0C8U, 0x0D0U, 0x0D8U, 0x0F0U, 0x0F8U};
    bool anyProgrammed = false;
    for (const uint16_t base : kStageRegs) {
        if (registers[base] != 0U || registers[base + 1U] != 0U ||
            registers[base + 2U] != 0U || registers[base + 3U] != 0U) {
            anyProgrammed = true;
            break;
        }
    }
    if (!anyProgrammed) {
        return vertexColor;
    }
    const auto decodeRgba8 = [](uint32_t raw) noexcept -> std::array<float, 4> {
        return {
            static_cast<float>(raw & 0xFFU) / 255.0F,
            static_cast<float>((raw >> 8U) & 0xFFU) / 255.0F,
            static_cast<float>((raw >> 16U) & 0xFFU) / 255.0F,
            static_cast<float>((raw >> 24U) & 0xFFU) / 255.0F,
        };
    };
    const auto clamp01 = [](float v) noexcept -> float {
        return std::clamp(v, 0.0F, 1.0F);
    };
    constexpr std::array<float, 4> kWhite{1.0F, 1.0F, 1.0F, 1.0F};
    std::array<float, 4> combinerBuffer{0.0F, 0.0F, 0.0F, 0.0F};
    std::array<float, 4> nextBuffer = decodeRgba8(registers[0x0FDU]);
    std::array<float, 4> previous{0.0F, 0.0F, 0.0F, 0.0F};
    const uint32_t bufferUpdate = registers[0x0E0U];

    const auto selectSource = [&](uint32_t selector, const std::array<float, 4>& stageConst) noexcept
        -> std::array<float, 4> {
        switch (selector) {
            case 0U: return vertexColor;
            case 1U: return kWhite;
            case 2U: return {0.0F, 0.0F, 0.0F, 0.0F};
            case 3U:
            case 4U:
            case 5U:
            case 6U: return kWhite;
            case 13U: return combinerBuffer;
            case 14U: return stageConst;
            case 15U: return previous;
            default: return {0.0F, 0.0F, 0.0F, 0.0F};
        }
    };
    const auto colorOp = [](const std::array<float, 4>& v, uint32_t op) noexcept -> std::array<float, 3> {
        std::array<float, 3> out{v[0], v[1], v[2]};
        switch (op & 14U) {
            case 2U: out = {v[3], v[3], v[3]}; break;
            case 4U: out = {v[0], v[0], v[0]}; break;
            case 8U: out = {v[1], v[1], v[1]}; break;
            case 12U: out = {v[2], v[2], v[2]}; break;
            default: break;
        }
        if ((op & 1U) != 0U) {
            out = {1.0F - out[0], 1.0F - out[1], 1.0F - out[2]};
        }
        return out;
    };
    const auto alphaOp = [](const std::array<float, 4>& v, uint32_t op) noexcept -> float {
        const float raw = op < 2U ? v[3] : (op < 4U ? v[0] : (op < 6U ? v[1] : v[2]));
        return (op & 1U) != 0U ? (1.0F - raw) : raw;
    };
    const auto combineScalar = [](uint32_t op, float a, float b, float c) noexcept -> float {
        switch (op) {
            case 0U: return a;
            case 1U: return a * b;
            case 2U: return a + b;
            case 3U: return a + b - 0.5F;
            case 4U: return a * c + b * (1.0F - c);
            case 5U: return a - b;
            case 8U: return a * b + c;
            case 9U: return std::min(a + b, 1.0F) * c;
            default: return 0.0F;
        }
    };

    for (size_t stage = 0U; stage < kStageRegs.size(); ++stage) {
        const uint16_t base = kStageRegs[stage];
        const uint32_t srcWord = registers[base + 0U];
        const uint32_t opWord = registers[base + 1U];
        const uint32_t combWord = registers[base + 2U];
        const uint32_t constWord = registers[base + 3U];
        const uint32_t scaleWord = registers[base + 4U];
        if (stage > 0U && srcWord == 0U && opWord == 0U &&
            combWord == 0U && constWord == 0U && scaleWord == 0U) {
            continue;
        }
        const auto stageConst = decodeRgba8(constWord);

        std::array<std::array<float, 3>, 3> cIn{};
        std::array<float, 3> aIn{};
        for (uint32_t i = 0U; i < 3U; ++i) {
            uint32_t rgbSel = (srcWord >> (i * 4U)) & 15U;
            uint32_t alphaSel = (srcWord >> (16U + i * 4U)) & 15U;
            if (stage == 0U && i < 2U) {
                if (rgbSel == 15U) rgbSel = (srcWord >> 8U) & 15U;
                if (alphaSel == 15U) alphaSel = (srcWord >> 24U) & 15U;
            }
            cIn[i] = colorOp(selectSource(rgbSel, stageConst), (opWord >> (i * 4U)) & 15U);
            aIn[i] = alphaOp(selectSource(alphaSel, stageConst), (opWord >> (12U + i * 4U)) & 7U);
        }

        const uint32_t rgbCombine = combWord & 15U;
        const uint32_t alphaCombine = (combWord >> 16U) & 15U;
        std::array<float, 3> rgbOut{};
        if (rgbCombine == 6U || rgbCombine == 7U) {
            const float dot = ((cIn[0][0] - 0.5F) * (cIn[1][0] - 0.5F) +
                               (cIn[0][1] - 0.5F) * (cIn[1][1] - 0.5F) +
                               (cIn[0][2] - 0.5F) * (cIn[1][2] - 0.5F)) * 4.0F;
            const float clamped = clamp01(dot);
            rgbOut = {clamped, clamped, clamped};
        } else {
            for (size_t k = 0U; k < 3U; ++k) {
                rgbOut[k] = clamp01(combineScalar(rgbCombine, cIn[0][k], cIn[1][k], cIn[2][k]));
            }
        }
        const float alphaOut =
            (rgbCombine == 7U) ? rgbOut[0] : clamp01(combineScalar(alphaCombine, aIn[0], aIn[1], aIn[2]));
        const uint32_t rgbScaleBits = scaleWord & 3U;
        const uint32_t alphaScaleBits = (scaleWord >> 16U) & 3U;
        const float rgbScale = static_cast<float>(rgbScaleBits < 3U ? (1U << rgbScaleBits) : 1U);
        const float alphaScale = static_cast<float>(alphaScaleBits < 3U ? (1U << alphaScaleBits) : 1U);
        previous = {
            clamp01(rgbOut[0] * rgbScale),
            clamp01(rgbOut[1] * rgbScale),
            clamp01(rgbOut[2] * rgbScale),
            clamp01(alphaOut * alphaScale),
        };
        combinerBuffer = nextBuffer;
        if (stage < 4U) {
            if ((bufferUpdate & (1U << (8U + stage))) != 0U) {
                nextBuffer[0] = previous[0];
                nextBuffer[1] = previous[1];
                nextBuffer[2] = previous[2];
            }
            if ((bufferUpdate & (1U << (12U + stage))) != 0U) {
                nextBuffer[3] = previous[3];
            }
        }
    }
    return previous;
}

float CtrWidescreenFilter::EstimateDimOverlayOpacity(
    const std::array<uint32_t, 0x300>& registers,
    const Sm3dlPicaShaderState& shader,
    const std::array<std::array<float, 4>, 96>& floatUniforms,
    const std::array<std::array<float, 4>, 16>& defaultAttrs,
    bool indexed,
    const Sm3dlPicaRegisterFile* pagedRegisters) {
    const uint32_t dstRgb = (registers[0x101U] >> 20U) & 0xFU;
    const uint32_t blendConst = registers[0x103U];
    const float constR = static_cast<float>(blendConst & 0xFFU) / 255.0F;
    const float constG = static_cast<float>((blendConst >> 8U) & 0xFFU) / 255.0F;
    const float constB = static_cast<float>((blendConst >> 16U) & 0xFFU) / 255.0F;
    const float constA = static_cast<float>((blendConst >> 24U) & 0xFFU) / 255.0F;
    if (dstRgb == 13U) { // OneMinusConstantAlpha
        return constA;
    }
    if (dstRgb == 12U) { // ConstantAlpha
        return 1.0F - constA;
    }
    if (dstRgb == 11U) { // OneMinusConstantColor
        return std::max({constR, constG, constB});
    }
    if (dstRgb == 10U) { // ConstantColor (dst * C dimming)
        return 1.0F - std::min({constR, constG, constB});
    }
    if (dstRgb == 8U || dstRgb == 9U) { // DestinationAlpha / OneMinusDestinationAlpha
        return 0.0F;
    }
    std::array<float, 4> vertexColor{1.0F, 1.0F, 1.0F, 1.0F};
    (void)MeasureDrawVertexColor(registers, shader, floatUniforms, defaultAttrs,
                                 indexed, pagedRegisters, vertexColor);
    const auto tevColor = EvaluateDimOverlayTevColor(registers, vertexColor);
    if (dstRgb == 6U) { // SourceAlpha
        return 1.0F - tevColor[3];
    }
    if (dstRgb == 3U) { // OneMinusSourceColor
        return std::max({tevColor[0], tevColor[1], tevColor[2]});
    }
    if (dstRgb == 2U) { // SourceColor
        return 1.0F - std::min({tevColor[0], tevColor[1], tevColor[2]});
    }
    return tevColor[3];
}

bool CtrWidescreenFilter::IsDarkBlackoutOverlayColor(
    const std::array<uint32_t, 0x300>& registers,
    const Sm3dlPicaShaderState& shader,
    const std::array<std::array<float, 4>, 96>& floatUniforms,
    const std::array<std::array<float, 4>, 16>& defaultAttrs,
    bool indexed,
    const Sm3dlPicaRegisterFile* pagedRegisters) {
    constexpr float kMaxBlackoutRgb = 0.08F;
    const bool blendEnabled = (registers[0x100U] & 0x0100U) != 0U;
    if (!blendEnabled) {
        const uint32_t logicOp = registers[0x102U] & 0x0FU;
        if (logicOp == 0U) { // LogicOp::Clear -> hardware writes (0, 0, 0)
            return true;
        }
        if (logicOp != 3U) { // Only LogicOp::Copy writes TEV RGB
            return false;
        }
    } else {
        const uint32_t colorEq = registers[0x101U] & 7U;
        if (colorEq == 4U) { // BlendEquation::Max never darkens
            return false;
        }
        const uint32_t srcRgb = (registers[0x101U] >> 16U) & 0x0FU;
        if (srcRgb == 0U) { // BlendFactor::Zero -> src contributes (0, 0, 0)
            return true;
        }
        if (srcRgb == 10U) { // BlendFactor::ConstantColor
            const uint32_t blendConst = registers[0x103U];
            const float cR = static_cast<float>(blendConst & 0xFFU) / 255.0F;
            const float cG = static_cast<float>((blendConst >> 8U) & 0xFFU) / 255.0F;
            const float cB = static_cast<float>((blendConst >> 16U) & 0xFFU) / 255.0F;
            if (std::max({cR, cG, cB}) <= kMaxBlackoutRgb) {
                return true;
            }
        }
    }

    constexpr std::array<uint16_t, 6> kStageRegs{
        0x0C0U, 0x0C8U, 0x0D0U, 0x0D8U, 0x0F0U, 0x0F8U};
    bool anyTevProgrammed = false;
    for (const uint16_t base : kStageRegs) {
        if (registers[base] != 0U || registers[base + 1U] != 0U ||
            registers[base + 2U] != 0U || registers[base + 3U] != 0U) {
            anyTevProgrammed = true;
            break;
        }
    }

    std::array<float, 4> vertexColor{0.0F, 0.0F, 0.0F, 1.0F};
    const bool hasVertexColor = MeasureDrawVertexColor(
        registers, shader, floatUniforms, defaultAttrs,
        indexed, pagedRegisters, vertexColor);
    if (!hasVertexColor && !anyTevProgrammed) {
        return true;
    }
    const auto tevColor = EvaluateDimOverlayTevColor(
        registers,
        hasVertexColor ? vertexColor : std::array<float, 4>{0.0F, 0.0F, 0.0F, 1.0F});
    return std::max({tevColor[0], tevColor[1], tevColor[2]}) <= kMaxBlackoutRgb;
}

} // namespace Sm3dlNativeGame
