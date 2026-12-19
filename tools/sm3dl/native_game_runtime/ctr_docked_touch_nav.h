#pragma once

// Controller-driven navigation for touch-only lower-screen menus when presented
// on one screen (for example, docked play without a touchscreen).
//
// Header-only with zero ImGui or PICA dependencies: reads only the scene and
// placed lower-screen rectangles from CtrSingleScreenComposer and translates
// D-pad/stick/face/shoulder edges into 3-refresh synthetic touch taps on
// ThreeDsRecomp::Input::InputFrame (which NativeA32InputFrame inherits from).

#include "ctr_single_screen_layout.h"
#include "three_ds_input.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <span>

namespace Sm3dlNativeGame {

// Maps a placed lower-screen element into presented upper-screen coordinates
// ([0 .. 400 * max(wideFactor, 1)] x [0 .. 240]), matching
// CtrSingleScreenComposer's widescreen presentation math.
[[nodiscard]] inline CtrLowerScreenRect CtrPlacedElementPresentedRect(
    const CtrSingleScreenPlacedElement& placed, float wideFactor) noexcept {
    const float centred =
        (std::max(wideFactor, 1.0F) - 1.0F) * (kCtrUpperScreenWidth * 0.5F);
    const auto upper = CtrLowerToUpper(placed.Viewport, placed.Bounds);
    const float shiftX = centred + placed.PresentedShift;
    return {upper.Left + shiftX, upper.Top, upper.Right + shiftX, upper.Bottom};
}

class CtrDockedTouchNav {
  public:
    enum class Target : uint8_t {
        None = 0,
        FileSlot0,
        FileSlot1,
        FileSlot2,
        FileRow0,
        FileRow1,
        FileRow2,
        FileInfoCopy,
        FileInfoErase,
        FileInfoMii,
        FileInfoBack,
        AlbumPrev,
        AlbumNext,
        AlbumBack,
        AlbumSave,
    };

    static constexpr uint8_t kTapHoldRefreshes = 3U;
    static constexpr uint8_t kOpenGuardRefreshes = 20U;
    static constexpr uint8_t kDirStepHoldRefreshes = 3U;
    static constexpr uint8_t kDirStepGapRefreshes = 3U;
    static constexpr int16_t kStickThreshold = 48;
    static constexpr int16_t kStickReleaseDeadzone = 40;

    // Hardware-calibrated lower-screen focus indicator offsets/clips:
    // - FileSelect [i] buttons are centered (0, 0 px).
    // - FileInfo Copy / Erase / Back nudge up (-2.4 / -2.5 px) off drop shadow.
    // - FileInfo Mii portrait nudges down (+2.5 px) to hug the yellow frame.
    static constexpr float kFileSlotFocusOffsetX = 0.0F;
    static constexpr float kFileSlotFocusOffsetY = 0.0F;
    static constexpr CtrLowerScreenRect kFileInfoCopyClipLower{5.0F, 2.6F, 155.0F, 42.6F};
    static constexpr CtrLowerScreenRect kFileInfoEraseClipLower{165.0F, 2.6F, 315.0F, 42.6F};
    static constexpr CtrLowerScreenRect kFileInfoMiiClipLower{32.0F, 65.5F, 113.0F, 146.5F};
    static constexpr CtrLowerScreenRect kFileInfoBackClipLower{2.0F, 190.5F, 49.0F, 235.5F};

    void Reset() noexcept {
        mScene = CtrSingleScreenScene::Unknown;
        mTarget = Target::None;
        mFileInfoLastTop = Target::FileInfoCopy;
        mFileInfoHadTopButtons = false;
        mFileSelectActive = false;
        mDismissedByTouch = false;
        mSwallowBUntilRelease = false;
        mSwallowDirUntilRelease = false;
        mOpenGuardRefreshes = 0U;
        mLastKnownFileSelectSlot = -1;
        mFileSelectNativeSlot = -1;
        mDesiredNativeSlot = -1;
        mReturnFileSelectSlot = -1;
        mReturningFromFileInfo = false;
        mTouchOriginTarget = Target::None;
        mPrevTouchPressed = false;
        mPrevLeft = false;
        mPrevRight = false;
        mPrevUp = false;
        mPrevDown = false;
        mPrevA = false;
        mPrevB = false;
        mPrevL = false;
        mPrevR = false;
        mTapRemaining = 0U;
        mTapX = 0U;
        mTapY = 0U;
        mFocusRect.reset();
        mPulseSeconds = 0.0F;
    }

    // Syncs focus immediately on a physical touchscreen tap rising edge when it
    // lands inside a FileSelect or FileInfo target hit rectangle (dismissing
    // focus if the tap lands outside interactive targets). Returns true while a
    // target focus rect remains active after observing the touch sample.
    bool SyncPhysicalTouch(CtrSingleScreenScene scene,
                           std::span<const CtrSingleScreenPlacedElement> placed,
                           float wideFactor,
                           bool touchPressed,
                           uint16_t touchX,
                           uint16_t touchY) noexcept {
        HandleSceneTransition(scene);
        if (!touchPressed) {
            mPrevTouchPressed = false;
            mTouchOriginTarget = Target::None;
            return false;
        }
        const bool risingEdge = !mPrevTouchPressed;
        mPrevTouchPressed = true;

        // Real physical touch always overrides pending synthetic taps.
        mTapRemaining = 0U;
        mOpenGuardRefreshes = 0U;
        mReturnFileSelectSlot = -1;

        const float tx = static_cast<float>(touchX);
        const float ty = static_cast<float>(touchY);
        if (scene == CtrSingleScreenScene::FileSelect) {
            FileSelectLayout layout{};
            ExtractFileSelectLayout(placed, wideFactor, layout);
            if (!mFileSelectActive && layout.HighlightedSlot >= 0) {
                mLastKnownFileSelectSlot = layout.HighlightedSlot;
            }
            int hitSlot = -1;
            for (int s = 0; s < 3; ++s) {
                const auto& info = layout.Slots[static_cast<size_t>(s)];
                if (!info.Present) continue;
                const CtrLowerScreenRect hitRect{
                    info.LowerBounds.Left - 4.0F,
                    info.LowerBounds.Top - 4.0F,
                    std::min(info.LowerBounds.Right + 2.0F, 44.0F),
                    info.LowerBounds.Bottom + 4.0F,
                };
                if (PointInRect(tx, ty, hitRect)) {
                    hitSlot = s;
                    break;
                }
            }
            if (risingEdge) {
                if (hitSlot >= 0) {
                    if (!mFileSelectActive) {
                        mFileSelectNativeSlot = (layout.HighlightedSlot >= 0)
                                                    ? layout.HighlightedSlot
                                                    : mLastKnownFileSelectSlot;
                    }
                    mFileSelectActive = true;
                    mDismissedByTouch = false;
                    mSwallowBUntilRelease = false;
                    mSwallowDirUntilRelease = false;
                    mTarget = FileSlotTarget(hitSlot);
                    mTouchOriginTarget = mTarget;
                    mFocusRect = layout.Slots[static_cast<size_t>(hitSlot)].PresentedRect;
                    mPulseSeconds = 0.0F;
                    return true;
                }
                if (touchX >= 36U && touchY < 208U) {
                    mLastKnownFileSelectSlot = SlotForFileSelectY(ty);
                }
                mFileSelectActive = false;
                mTarget = Target::None;
                mTouchOriginTarget = Target::None;
                mDismissedByTouch = true;
                mSwallowBUntilRelease = false;
                mSwallowDirUntilRelease = false;
                mFocusRect.reset();
                mPulseSeconds = 0.0F;
                return false;
            }
            // Continuous held drag: keep focus only while the finger stays on
            // the originally pressed [i] icon; dragging off cancels focus immediately.
            if (mTouchOriginTarget != Target::None) {
                const int originSlot = TargetToFileSlot(mTouchOriginTarget);
                if (hitSlot == originSlot && originSlot >= 0 &&
                    layout.Slots[static_cast<size_t>(originSlot)].Present) {
                    mFileSelectActive = true;
                    mTarget = mTouchOriginTarget;
                    mFocusRect = layout.Slots[static_cast<size_t>(originSlot)].PresentedRect;
                    return true;
                }
                mFileSelectActive = false;
                mTarget = Target::None;
                mDismissedByTouch = true;
                mFocusRect.reset();
                mPulseSeconds = 0.0F;
                return false;
            }
            return false;
        }
        if (scene == CtrSingleScreenScene::FileInfo) {
            FileInfoLayout layout{};
            ExtractFileInfoLayout(placed, wideFactor, layout);
            Target hit = Target::None;
            if (layout.HasCopy && touchX < 160U && PointInRect(tx, ty, layout.CopyLower, 4.0F)) {
                hit = Target::FileInfoCopy;
            } else if (layout.HasErase && touchX >= 160U && PointInRect(tx, ty, layout.EraseLower, 4.0F)) {
                hit = Target::FileInfoErase;
            } else if (layout.HasMii && PointInRect(tx, ty, layout.MiiLower, 4.0F)) {
                hit = Target::FileInfoMii;
            } else if (layout.HasBack && PointInRect(tx, ty, kFileInfoBackClipLower, 4.0F)) {
                hit = Target::FileInfoBack;
            }
            if (risingEdge) {
                if (hit != Target::None) {
                    mTarget = hit;
                    mTouchOriginTarget = hit;
                    if (hit == Target::FileInfoCopy || hit == Target::FileInfoErase) {
                        mFileInfoLastTop = hit;
                    }
                    if (layout.HasCopy || layout.HasErase) {
                        mFileInfoHadTopButtons = true;
                    }
                    mDismissedByTouch = false;
                    mSwallowBUntilRelease = false;
                    mSwallowDirUntilRelease = false;
                    mFocusRect = layout.RectFor(hit);
                    mPulseSeconds = 0.0F;
                    return true;
                }
                mTarget = Target::None;
                mTouchOriginTarget = Target::None;
                mDismissedByTouch = true;
                mSwallowBUntilRelease = false;
                mSwallowDirUntilRelease = false;
                mFocusRect.reset();
                mPulseSeconds = 0.0F;
                return false;
            }
            if (mTouchOriginTarget != Target::None) {
                if (hit == mTouchOriginTarget) {
                    mTarget = mTouchOriginTarget;
                    mFocusRect = layout.RectFor(mTarget);
                    return mFocusRect.has_value();
                }
                mTarget = Target::None;
                mDismissedByTouch = true;
                mFocusRect.reset();
                mPulseSeconds = 0.0F;
                return false;
            }
            return false;
        }

        mFileSelectActive = false;
        mTarget = Target::None;
        mTouchOriginTarget = Target::None;
        mDismissedByTouch = true;
        mSwallowBUntilRelease = false;
        mSwallowDirUntilRelease = false;
        mFocusRect.reset();
        mPulseSeconds = 0.0F;
        return false;
    }

    // Updates docked touch-UI navigation for one input sample.
    // Returns true when a synthetic touch is injected into `input`.
    bool Update(CtrSingleScreenScene scene,
                std::span<const CtrSingleScreenPlacedElement> placed,
                float wideFactor,
                ThreeDsRecomp::Input::InputFrame& input,
                float dtSeconds = 1.0F / 60.0F,
                bool guestRefreshWillConsume = true) noexcept {
        using Button = ThreeDsRecomp::Input::Button;
        constexpr uint32_t kMaskA = ThreeDsRecomp::Input::ButtonMask(Button::A);
        constexpr uint32_t kMaskB = ThreeDsRecomp::Input::ButtonMask(Button::B);
        constexpr uint32_t kMaskL = ThreeDsRecomp::Input::ButtonMask(Button::L);
        constexpr uint32_t kMaskR = ThreeDsRecomp::Input::ButtonMask(Button::R);
        constexpr uint32_t kMaskUp = ThreeDsRecomp::Input::ButtonMask(Button::DpadUp);
        constexpr uint32_t kMaskDown = ThreeDsRecomp::Input::ButtonMask(Button::DpadDown);
        constexpr uint32_t kMaskLeft = ThreeDsRecomp::Input::ButtonMask(Button::DpadLeft);
        constexpr uint32_t kMaskRight = ThreeDsRecomp::Input::ButtonMask(Button::DpadRight);
        constexpr uint32_t kMaskDirections = kMaskUp | kMaskDown | kMaskLeft | kMaskRight;

        const uint32_t buttons = input.Hid.Buttons;
        const bool leftHeld =
            ((buttons & kMaskLeft) != 0U) || (input.Hid.CirclePadX < -kStickThreshold);
        const bool rightHeld =
            ((buttons & kMaskRight) != 0U) || (input.Hid.CirclePadX > kStickThreshold);
        const bool upHeld =
            ((buttons & kMaskUp) != 0U) || (input.Hid.CirclePadY > kStickThreshold);
        const bool downHeld =
            ((buttons & kMaskDown) != 0U) || (input.Hid.CirclePadY < -kStickThreshold);
        const bool aHeld = (buttons & kMaskA) != 0U;
        const bool bHeld = (buttons & kMaskB) != 0U;
        const bool lHeld = (buttons & kMaskL) != 0U;
        const bool rHeld = (buttons & kMaskR) != 0U;

        const bool leftEdge = leftHeld && !mPrevLeft;
        const bool rightEdge = rightHeld && !mPrevRight;
        const bool upEdge = upHeld && !mPrevUp;
        const bool downEdge = downHeld && !mPrevDown;
        const bool aEdge = aHeld && !mPrevA;
        const bool bEdge = bHeld && !mPrevB;
        const bool lEdge = lHeld && !mPrevL;
        const bool rEdge = rHeld && !mPrevR;

        mPrevLeft = leftHeld;
        mPrevRight = rightHeld;
        mPrevUp = upHeld;
        mPrevDown = downHeld;
        mPrevA = aHeld;
        mPrevB = bHeld;
        mPrevL = lHeld;
        mPrevR = rHeld;

        const bool rawStickActive =
            std::abs(static_cast<int>(input.Hid.CirclePadX)) > kStickReleaseDeadzone ||
            std::abs(static_cast<int>(input.Hid.CirclePadY)) > kStickReleaseDeadzone;

        if (!bHeld) {
            mSwallowBUntilRelease = false;
        }
        if (!leftHeld && !rightHeld && !upHeld && !downHeld && !rawStickActive) {
            mSwallowDirUntilRelease = false;
        }

        const bool openGuardActive = mOpenGuardRefreshes > 0U;
        if (mOpenGuardRefreshes > 0U && guestRefreshWillConsume) {
            --mOpenGuardRefreshes;
        }

        HandleSceneTransition(scene);

        const bool supportedScene =
            scene == CtrSingleScreenScene::FileSelect ||
            scene == CtrSingleScreenScene::FileInfo ||
            scene == CtrSingleScreenScene::PhotoAlbumMenu;
        if (!supportedScene) {
            mTarget = Target::None;
            mFileSelectActive = false;
            mOpenGuardRefreshes = 0U;
            mTapRemaining = 0U;
            mFocusRect.reset();
            mPulseSeconds = 0.0F;
        if (!input.Hid.TouchPressed) {
            mPrevTouchPressed = false;
            mTouchOriginTarget = Target::None;
        }
        return false;
        }

        // Real physical touchscreen input always wins over synthetic taps and
        // immediately syncs focus onto any tapped FileSelect / FileInfo target.
        if (input.Hid.TouchPressed) {
            (void)SyncPhysicalTouch(scene, placed, wideFactor, true,
                                    input.Hid.TouchX, input.Hid.TouchY);
            return false;
        }
        mPrevTouchPressed = false;
        mTouchOriginTarget = Target::None;

        const auto consumeNav = [&](uint32_t extraMask) noexcept {
            input.Hid.Buttons &= ~(kMaskDirections | kMaskA | kMaskB | extraMask);
            input.Hid.CirclePadX = 0;
            input.Hid.CirclePadY = 0;
        };

        if (scene == CtrSingleScreenScene::FileSelect) {
            return UpdateFileSelect(placed, wideFactor, input, dtSeconds, guestRefreshWillConsume,
                                    leftEdge, rightEdge, upEdge, downEdge, aEdge, bEdge, bHeld,
                                    kMaskB, kMaskUp, kMaskDown, kMaskDirections, openGuardActive,
                                    consumeNav);
        }
        if (scene == CtrSingleScreenScene::FileInfo) {
            return UpdateFileInfo(placed, wideFactor, input, dtSeconds, guestRefreshWillConsume,
                                  leftEdge, rightEdge, upEdge, downEdge, aEdge, bEdge,
                                  consumeNav);
        }
        return UpdatePhotoAlbum(placed, wideFactor, input, dtSeconds, guestRefreshWillConsume,
                                leftEdge, rightEdge, upEdge, downEdge, aEdge, bEdge, lEdge, rEdge,
                                kMaskL | kMaskR, consumeNav);
    }

    struct FocusVisual {
        CtrLowerScreenRect Rect{};
        Target FocusTarget = Target::None;
        bool InsetBrackets = false;
    };

    [[nodiscard]] static constexpr bool TargetUsesInsetBrackets(Target target) noexcept {
        return target == Target::FileRow0 || target == Target::FileRow1 ||
               target == Target::FileRow2 || target == Target::FileInfoCopy ||
               target == Target::FileInfoErase || target == Target::FileInfoMii;
    }

    [[nodiscard]] std::optional<CtrLowerScreenRect> ActiveFocusRect() const noexcept {
        return mFocusRect;
    }

    [[nodiscard]] std::optional<FocusVisual> ActiveFocusVisual() const noexcept {
        if (!mFocusRect.has_value()) return std::nullopt;
        return FocusVisual{*mFocusRect, mTarget, TargetUsesInsetBrackets(mTarget)};
    }

    [[nodiscard]] bool FocusInsetBrackets() const noexcept {
        return mFocusRect.has_value() && TargetUsesInsetBrackets(mTarget);
    }

    [[nodiscard]] float PulseSeconds() const noexcept { return mPulseSeconds; }
    [[nodiscard]] bool Active() const noexcept { return mFocusRect.has_value(); }

    // True whenever SM3DL's native FileSelect cursor brackets should stay hidden:
    // while focused on a save edit [i] icon, AND while FileInfo is open or
    // closing back into a save edit [i] icon (so pressing B out of Copy/Delete
    // never flashes the maroon highlight on the save row for a split second).
    [[nodiscard]] bool ShouldSuppressFileSelectCursor() const noexcept {
        return mFileSelectActive ||
               (mReturnFileSelectSlot >= 0 &&
                (mScene == CtrSingleScreenScene::FileInfo || mReturningFromFileInfo));
    }
    [[nodiscard]] Target FocusedTarget() const noexcept { return mTarget; }
    [[nodiscard]] int DesiredNativeFileSlot() const noexcept { return mDesiredNativeSlot; }

  private:
    struct FileSelectSlotInfo {
        bool Present = false;
        CtrLowerScreenRect LowerBounds{};
        CtrLowerScreenRect PresentedRect{};
    };

    struct FileSelectLayout {
        std::array<FileSelectSlotInfo, 3> Slots{};
        std::array<FileSelectSlotInfo, 3> Rows{};
        int FirstPopulated = -1;
        int HighlightedSlot = -1;
    };

    struct FileInfoLayout {
        bool HasCopy = false;
        bool HasErase = false;
        bool HasMii = false;
        bool HasBack = false;
        CtrLowerScreenRect CopyLower{};
        CtrLowerScreenRect EraseLower{};
        CtrLowerScreenRect MiiLower{};
        CtrLowerScreenRect CopyRect{};
        CtrLowerScreenRect EraseRect{};
        CtrLowerScreenRect MiiRect{};
        CtrLowerScreenRect BackRect{};

        [[nodiscard]] std::optional<CtrLowerScreenRect> RectFor(Target t) const noexcept {
            switch (t) {
            case Target::FileInfoCopy: return HasCopy ? std::optional<CtrLowerScreenRect>(CopyRect) : std::nullopt;
            case Target::FileInfoErase: return HasErase ? std::optional<CtrLowerScreenRect>(EraseRect) : std::nullopt;
            case Target::FileInfoMii: return HasMii ? std::optional<CtrLowerScreenRect>(MiiRect) : std::nullopt;
            case Target::FileInfoBack: return HasBack ? std::optional<CtrLowerScreenRect>(BackRect) : std::nullopt;
            default: return std::nullopt;
            }
        }
    };

    [[nodiscard]] static constexpr bool PointInRect(float x, float y,
                                                    const CtrLowerScreenRect& r,
                                                    float pad = 0.0F) noexcept {
        return r.Valid() && x >= (r.Left - pad) && x <= (r.Right + pad) &&
               y >= (r.Top - pad) && y <= (r.Bottom + pad);
    }

    [[nodiscard]] static constexpr int SlotForFileSelectY(float cy) noexcept {
        if (cy < 72.0F) return 0;
        if (cy < 136.0F) return 1;
        return 2;
    }

    void HandleSceneTransition(CtrSingleScreenScene scene) noexcept {
        if (scene == mScene) return;
        const bool fileMenuTransition =
            (mScene == CtrSingleScreenScene::FileSelect && scene == CtrSingleScreenScene::FileInfo) ||
            (mScene == CtrSingleScreenScene::FileInfo && scene == CtrSingleScreenScene::FileSelect);
        const bool returningFromFileInfo =
            (mScene == CtrSingleScreenScene::FileInfo && scene == CtrSingleScreenScene::FileSelect);
        mScene = scene;
        mTarget = Target::None;
        mFileInfoLastTop = Target::FileInfoCopy;
        mFileInfoHadTopButtons = false;
        mFileSelectActive = false;
        mDismissedByTouch = false;
        mSwallowBUntilRelease = false;
        mSwallowDirUntilRelease = false;
        mLastKnownFileSelectSlot = -1;
        mFileSelectNativeSlot = -1;
        mDesiredNativeSlot = -1;
        mTouchOriginTarget = Target::None;
        mReturningFromFileInfo = returningFromFileInfo && (mReturnFileSelectSlot >= 0);
        if (!fileMenuTransition) {
            mOpenGuardRefreshes = 0U;
            mReturnFileSelectSlot = -1;
            mReturningFromFileInfo = false;
        }
        mTouchOriginTarget = Target::None;
        mTapRemaining = 0U;
        mFocusRect.reset();
        mPulseSeconds = 0.0F;
    }

    static void ExtractFileSelectLayout(std::span<const CtrSingleScreenPlacedElement> placed,
                                        float wideFactor,
                                        FileSelectLayout& out) noexcept {
        out = {};
        std::array<int, 3> rightBracketCounts{};
        std::array<int, 3> leftBracketCounts{};
        bool hasFileRowsViewport = false;
        CtrSingleScreenViewport fileRowsViewport{};
        float fileRowsPresentedShift = 0.0F;

        for (const auto& elem : placed) {
            if (elem.Rule != "file_rows" || !elem.Bounds.Valid()) continue;
            if (!hasFileRowsViewport) {
                hasFileRowsViewport = true;
                fileRowsViewport = elem.Viewport;
                fileRowsPresentedShift = elem.PresentedShift;
            }
            const auto& b = elem.Bounds;
            const float w = b.Width();
            const float h = b.Height();
            const float cy = b.CenterY();
            if (cy < 0.0F || cy > 208.0F) continue;
            const int slot = SlotForFileSelectY(cy);

            if (b.Left < 20.0F && b.Right <= 46.0F &&
                w >= 24.0F && w <= 42.0F && h >= 24.0F && h <= 42.0F) {
                auto& info = out.Slots[static_cast<size_t>(slot)];
                info.Present = true;
                IncludeRect(info.LowerBounds, b);
                const CtrLowerScreenRect shiftedBounds{
                    b.Left + kFileSlotFocusOffsetX,
                    b.Top + kFileSlotFocusOffsetY,
                    b.Right + kFileSlotFocusOffsetX,
                    b.Bottom + kFileSlotFocusOffsetY,
                };
                const CtrSingleScreenPlacedElement projectedSlot{
                    shiftedBounds, elem.Viewport, elem.Rule, elem.PresentedShift};
                IncludeRect(info.PresentedRect, CtrPlacedElementPresentedRect(projectedSlot, wideFactor));
                continue;
            }

            if (w >= 10.0F && w <= 24.0F && h >= 10.0F && h <= 24.0F) {
                const float slotTop = 8.0F + static_cast<float>(slot) * 64.0F;
                const float slotBottom = slotTop + 64.0F;
                const bool nearVertEdge =
                    (b.Top <= slotTop + 20.0F) || (b.Bottom >= slotBottom - 20.0F);
                if (nearVertEdge) {
                    if (b.Left >= 290.0F && b.Right <= 326.0F) {
                        ++rightBracketCounts[static_cast<size_t>(slot)];
                    } else if (b.Left >= 34.0F && b.Right <= 62.0F) {
                        ++leftBracketCounts[static_cast<size_t>(slot)];
                    }
                }
            }
        }

        if (hasFileRowsViewport) {
            for (int s = 0; s < 3; ++s) {
                const float rowTop = 8.0F + static_cast<float>(s) * 64.0F;
                auto& rowInfo = out.Rows[static_cast<size_t>(s)];
                rowInfo.Present = true;
                rowInfo.LowerBounds = {48.0F, rowTop + 3.0F, 312.0F, rowTop + 56.0F};
                // Hardware-measured inset bracket bounds matching SM3DL's native
                // Layer-2 maroon cursor on each yellow File Select save pill.
                const CtrLowerScreenRect bracketBounds{
                    52.8F, rowTop + 5.2F, 308.0F, rowTop + 53.5F};
                const CtrSingleScreenPlacedElement projectedRow{
                    bracketBounds, fileRowsViewport, "file_rows", fileRowsPresentedShift};
                rowInfo.PresentedRect = CtrPlacedElementPresentedRect(projectedRow, wideFactor);
            }
        }

        for (int s = 0; s < 3; ++s) {
            if (out.Slots[static_cast<size_t>(s)].Present) {
                out.FirstPopulated = s;
                break;
            }
        }
        int bestCount = 0;
        for (int s = 0; s < 3; ++s) {
            if (rightBracketCounts[static_cast<size_t>(s)] > bestCount) {
                bestCount = rightBracketCounts[static_cast<size_t>(s)];
                out.HighlightedSlot = s;
            }
        }
        if (out.HighlightedSlot < 0) {
            for (int s = 0; s < 3; ++s) {
                if (leftBracketCounts[static_cast<size_t>(s)] > bestCount) {
                    bestCount = leftBracketCounts[static_cast<size_t>(s)];
                    out.HighlightedSlot = s;
                }
            }
        }
    }

    static void ExtractFileInfoLayout(std::span<const CtrSingleScreenPlacedElement> placed,
                                      float wideFactor,
                                      FileInfoLayout& out) noexcept {
        out = {};
        bool hasCardViewport = false;
        CtrSingleScreenViewport cardViewport{};
        float cardPresentedShift = 0.0F;

        for (const auto& elem : placed) {
            if (!elem.Bounds.Valid()) continue;
            const auto& b = elem.Bounds;
            if (elem.Rule == "file_info_card") {
                hasCardViewport = true;
                cardViewport = elem.Viewport;
                cardPresentedShift = elem.PresentedShift;
                if (b.Bottom <= 54.0F &&
                    b.Width() >= 150.0F && b.Width() <= 200.0F &&
                    b.Height() >= 36.0F && b.Height() <= 54.0F) {
                    const bool isCopy = b.CenterX() < 160.0F;
                    const CtrLowerScreenRect clipped =
                        ClipLowerRect(b, isCopy ? kFileInfoCopyClipLower : kFileInfoEraseClipLower);
                    const CtrSingleScreenPlacedElement projectedElem{
                        clipped, elem.Viewport, elem.Rule, elem.PresentedShift};
                    const CtrLowerScreenRect presented =
                        CtrPlacedElementPresentedRect(projectedElem, wideFactor);
                    if (isCopy) {
                        out.HasCopy = true;
                        IncludeRect(out.CopyLower, clipped);
                        IncludeRect(out.CopyRect, presented);
                    } else {
                        out.HasErase = true;
                        IncludeRect(out.EraseLower, clipped);
                        IncludeRect(out.EraseRect, presented);
                    }
                } else if (b.Width() >= 115.0F && b.Width() <= 140.0F &&
                           b.Height() >= 115.0F && b.Height() <= 140.0F &&
                           std::fabs(b.CenterX() - 74.0F) <= 16.0F &&
                           std::fabs(b.CenterY() - 94.0F) <= 16.0F) {
                    const CtrLowerScreenRect clipped = ClipLowerRect(b, kFileInfoMiiClipLower);
                    const CtrSingleScreenPlacedElement projectedMii{
                        clipped, elem.Viewport, elem.Rule, elem.PresentedShift};
                    out.HasMii = true;
                    IncludeRect(out.MiiLower, clipped);
                    IncludeRect(out.MiiRect, CtrPlacedElementPresentedRect(projectedMii, wideFactor));
                }
            } else if (elem.Rule == "file_back") {
                const CtrLowerScreenRect clipped = ClipLowerRect(b, kFileInfoBackClipLower);
                const CtrSingleScreenPlacedElement projectedBack{
                    clipped, elem.Viewport, elem.Rule, elem.PresentedShift};
                out.HasBack = true;
                IncludeRect(out.BackRect, CtrPlacedElementPresentedRect(projectedBack, wideFactor));
            }
        }

        if (hasCardViewport) {
            if (!out.HasCopy) {
                out.HasCopy = true;
                out.CopyLower = kFileInfoCopyClipLower;
                out.CopyRect = CtrPlacedElementPresentedRect(
                    {kFileInfoCopyClipLower, cardViewport, "file_info_card", cardPresentedShift},
                    wideFactor);
            }
            if (!out.HasErase) {
                out.HasErase = true;
                out.EraseLower = kFileInfoEraseClipLower;
                out.EraseRect = CtrPlacedElementPresentedRect(
                    {kFileInfoEraseClipLower, cardViewport, "file_info_card", cardPresentedShift},
                    wideFactor);
            }
        }
    }

    static void IncludeRect(CtrLowerScreenRect& dst, const CtrLowerScreenRect& src) noexcept {
        if (!src.Valid()) return;
        if (!dst.Valid()) {
            dst = src;
            return;
        }
        dst.Left = std::min(dst.Left, src.Left);
        dst.Top = std::min(dst.Top, src.Top);
        dst.Right = std::max(dst.Right, src.Right);
        dst.Bottom = std::max(dst.Bottom, src.Bottom);
    }

    [[nodiscard]] static CtrLowerScreenRect ClipLowerRect(const CtrLowerScreenRect& rect,
                                                          const CtrLowerScreenRect& clip) noexcept {
        const CtrLowerScreenRect clipped{
            std::max(rect.Left, clip.Left),
            std::max(rect.Top, clip.Top),
            std::min(rect.Right, clip.Right),
            std::min(rect.Bottom, clip.Bottom),
        };
        return clipped.Valid() ? clipped : clip;
    }

    static uint16_t ClampTouchX(float x) noexcept {
        const long rounded = std::lround(x);
        return static_cast<uint16_t>(
            std::clamp<long>(rounded, 0L, static_cast<long>(ThreeDsRecomp::Input::kTouchWidth - 1U)));
    }

    static uint16_t ClampTouchY(float y) noexcept {
        const long rounded = std::lround(y);
        return static_cast<uint16_t>(
            std::clamp<long>(rounded, 0L, static_cast<long>(ThreeDsRecomp::Input::kTouchHeight - 1U)));
    }

    static Target FileSlotTarget(int slot) noexcept {
        switch (slot) {
        case 0: return Target::FileSlot0;
        case 1: return Target::FileSlot1;
        case 2: return Target::FileSlot2;
        default: return Target::None;
        }
    }

    static Target FileRowTarget(int row) noexcept {
        switch (row) {
        case 0: return Target::FileRow0;
        case 1: return Target::FileRow1;
        case 2: return Target::FileRow2;
        default: return Target::None;
        }
    }

    static int TargetToFileSlot(Target target) noexcept {
        switch (target) {
        case Target::FileSlot0: return 0;
        case Target::FileSlot1: return 1;
        case Target::FileSlot2: return 2;
        default: return -1;
        }
    }

    static int TargetToFileRow(Target target) noexcept {
        switch (target) {
        case Target::FileRow0: return 0;
        case Target::FileRow1: return 1;
        case Target::FileRow2: return 2;
        default: return -1;
        }
    }

    void StartTap(uint16_t x, uint16_t y) noexcept {
        mTapX = x;
        mTapY = y;
        mTapRemaining = kTapHoldRefreshes;
    }

    bool EmitPendingTap(ThreeDsRecomp::Input::InputFrame& input,
                        bool guestRefreshWillConsume) noexcept {
        if (mTapRemaining == 0U) return false;
        if (guestRefreshWillConsume) {
            --mTapRemaining;
        }
        if (input.Hid.TouchPressed) return false;
        input.Hid.TouchX = mTapX;
        input.Hid.TouchY = mTapY;
        input.Hid.TouchPressed = true;
        return true;
    }

    void AdvancePulse(float dtSeconds) noexcept {
        if (!mFocusRect.has_value()) {
            mPulseSeconds = 0.0F;
            return;
        }
        if (dtSeconds > 0.0F && dtSeconds < 10.0F) {
            mPulseSeconds += dtSeconds;
            if (mPulseSeconds >= 3600.0F) {
                mPulseSeconds = std::fmod(mPulseSeconds, 60.0F);
            }
        }
    }

    template <typename ConsumeFn>
    bool UpdateFileSelect(std::span<const CtrSingleScreenPlacedElement> placed,
                          float wideFactor,
                          ThreeDsRecomp::Input::InputFrame& input,
                          float dtSeconds,
                          bool guestRefreshWillConsume,
                          bool leftEdge, bool rightEdge, bool upEdge, bool downEdge,
                          bool aEdge, bool bEdge, bool bHeld,
                          uint32_t maskB,
                          uint32_t maskUp,
                          uint32_t maskDown,
                          uint32_t maskDirections,
                          bool openGuardActive,
                          ConsumeFn&& consumeNav) noexcept {
        FileSelectLayout layout{};
        ExtractFileSelectLayout(placed, wideFactor, layout);
        const auto& slots = layout.Slots;
        const auto& rows = layout.Rows;
        const int firstPopulated = layout.FirstPopulated;
        const int highlightedSlot = layout.HighlightedSlot;

        if (firstPopulated < 0) {
            // Brand-new 0-save File Select or Copy-destination mode (no [i] icons):
            // yield completely to SM3DL's native list.
            mFileSelectActive = false;
            mTarget = Target::None;
            mFocusRect.reset();
            mPulseSeconds = 0.0F;
            if (openGuardActive) {
                consumeNav(0U);
                return EmitPendingTap(input, guestRefreshWillConsume);
            }
            mTapRemaining = 0U;
            if (mSwallowBUntilRelease && bHeld) {
                input.Hid.Buttons &= ~maskB;
            }
            if (mSwallowDirUntilRelease) {
                input.Hid.Buttons &= ~maskDirections;
                input.Hid.CirclePadX = 0;
                input.Hid.CirclePadY = 0;
            }
            return false;
        }

        const auto rectForGrid = [&](int row, int col) noexcept -> std::optional<CtrLowerScreenRect> {
            const size_t r = static_cast<size_t>(std::clamp(row, 0, 2));
            if (col == 0 && slots[r].Present) {
                return slots[r].PresentedRect;
            }
            if (rows[r].Present) {
                return rows[r].PresentedRect;
            }
            return std::nullopt;
        };

        // Strict 3x2 grid ownership for normal File Select:
        //   Column 0 = populated Save Edit [i] icons (rows 0..2)
        //   Column 1 = Save Bars A / B / C (rows 0..2)
        // Golden rule: 1 directional input produces at most 1 single-axis movement
        // (never diagonal, never delayed synthetic D-pad injection).
        if (mDismissedByTouch && !mFileSelectActive) {
            const bool anyEdge = leftEdge || rightEdge || upEdge || downEdge || aEdge || bEdge;
            if (!anyEdge) {
                mTarget = Target::None;
                mFocusRect.reset();
                mPulseSeconds = 0.0F;
                return EmitPendingTap(input, guestRefreshWillConsume);
            }
            mDismissedByTouch = false;
        }

        if (!mFileSelectActive) {
            if (highlightedSlot >= 0) {
                mLastKnownFileSelectSlot = highlightedSlot;
            }
            if (mReturningFromFileInfo && mReturnFileSelectSlot >= 0) {
                const int returnSlot = std::clamp(mReturnFileSelectSlot, 0, 2);
                if (slots[static_cast<size_t>(returnSlot)].Present) {
                    mFileSelectActive = true;
                    mDismissedByTouch = false;
                    mTarget = FileSlotTarget(returnSlot);
                    mDesiredNativeSlot = returnSlot;
                    mLastKnownFileSelectSlot = returnSlot;
                    mFileSelectNativeSlot = (highlightedSlot >= 0) ? highlightedSlot : returnSlot;
                    mFocusRect = rectForGrid(returnSlot, 0);
                    mPulseSeconds = 0.0F;
                    mReturnFileSelectSlot = -1;
                    mReturningFromFileInfo = false;
                    AdvancePulse(dtSeconds);
                    consumeNav(0U);
                    return EmitPendingTap(input, guestRefreshWillConsume);
                }
                if (openGuardActive) {
                    consumeNav(0U);
                    mTarget = Target::None;
                    mFocusRect.reset();
                    mPulseSeconds = 0.0F;
                    return EmitPendingTap(input, guestRefreshWillConsume);
                }
                // Save slot was erased in FileInfo: keep focus on the SAME row
                // in Column 1 (now an empty NEW GAME bar) rather than jumping rows.
                mFileSelectActive = true;
                mDismissedByTouch = false;
                mTarget = FileRowTarget(returnSlot);
                mDesiredNativeSlot = returnSlot;
                mLastKnownFileSelectSlot = returnSlot;
                mFileSelectNativeSlot = (highlightedSlot >= 0) ? highlightedSlot : returnSlot;
                mFocusRect = rectForGrid(returnSlot, 1);
                mPulseSeconds = 0.0F;
                mReturnFileSelectSlot = -1;
                mReturningFromFileInfo = false;
                AdvancePulse(dtSeconds);
                consumeNav(0U);
                return EmitPendingTap(input, guestRefreshWillConsume);
            }

            if (openGuardActive) {
                consumeNav(0U);
                mTarget = Target::None;
                mFocusRect.reset();
                mPulseSeconds = 0.0F;
                return EmitPendingTap(input, guestRefreshWillConsume);
            }

            const int startRow =
                (highlightedSlot >= 0)
                    ? highlightedSlot
                    : ((mLastKnownFileSelectSlot >= 0) ? mLastKnownFileSelectSlot : 0);
            mFileSelectActive = true;
            mDismissedByTouch = false;
            mTarget = FileRowTarget(startRow);
            mDesiredNativeSlot = startRow;
            mLastKnownFileSelectSlot = startRow;
            mFileSelectNativeSlot = startRow;
            mFocusRect = rectForGrid(startRow, 1);
            mPulseSeconds = 0.0F;
            // Fall through so an input pressed on the very first frame (e.g. Left
            // onto [i] or Down onto Save B) responds immediately with zero lag.
        }

        int currentCol = 1;
        int currentRow = TargetToFileRow(mTarget);
        if (currentRow < 0) {
            currentRow = TargetToFileSlot(mTarget);
            if (currentRow >= 0) {
                currentCol = 0;
            }
        }
        if (currentRow < 0) {
            currentRow = (mLastKnownFileSelectSlot >= 0) ? mLastKnownFileSelectSlot : 0;
            currentCol = 1;
            mTarget = FileRowTarget(currentRow);
        }
        if (currentCol == 0 && !slots[static_cast<size_t>(currentRow)].Present) {
            currentCol = 1;
            mTarget = FileRowTarget(currentRow);
        }
        if (mFileSelectNativeSlot < 0) {
            mFileSelectNativeSlot = (highlightedSlot >= 0) ? highlightedSlot : currentRow;
        }

        if (openGuardActive) {
            consumeNav(0U);
            mFocusRect = rectForGrid(currentRow, currentCol);
            AdvancePulse(dtSeconds);
            return EmitPendingTap(input, guestRefreshWillConsume);
        }

        // B on Column 0 ([i] edit icon): step strictly horizontally right to the
        // same row's Save Bar and swallow B until released so it never exits to Title.
        // B on Column 1 (Save Bar): pass B straight through to SM3DL (back to Title).
        if (currentCol == 0 && bEdge) {
            currentCol = 1;
            mTarget = FileRowTarget(currentRow);
            mSwallowBUntilRelease = true;
            mFocusRect = rectForGrid(currentRow, currentCol);
            mPulseSeconds = 0.0F;
            consumeNav(0U);
            AdvancePulse(dtSeconds);
            return EmitPendingTap(input, guestRefreshWillConsume);
        }
        if (currentCol == 1 && !mSwallowBUntilRelease && (bEdge || bHeld)) {
            const uint32_t keepB = input.Hid.Buttons & maskB;
            consumeNav(0U);
            input.Hid.Buttons |= keepB;
            mFocusRect = rectForGrid(currentRow, currentCol);
            AdvancePulse(dtSeconds);
            return EmitPendingTap(input, guestRefreshWillConsume);
        }

        // Single-axis 3x2 grid movement (vertical takes precedence on diagonal
        // edges so 1 user input never produces 2 movements).
        int nextRow = currentRow;
        int nextCol = currentCol;
        if (!mSwallowDirUntilRelease) {
            if (upEdge && !downEdge) {
                if (currentCol == 0) {
                    for (int r = currentRow - 1; r >= 0; --r) {
                        if (slots[static_cast<size_t>(r)].Present) {
                            nextRow = r;
                            break;
                        }
                    }
                } else if (currentRow > 0) {
                    nextRow = currentRow - 1;
                }
            } else if (downEdge && !upEdge) {
                if (currentCol == 0) {
                    for (int r = currentRow + 1; r <= 2; ++r) {
                        if (slots[static_cast<size_t>(r)].Present) {
                            nextRow = r;
                            break;
                        }
                    }
                } else if (currentRow < 2) {
                    nextRow = currentRow + 1;
                }
            } else if (leftEdge && !rightEdge) {
                if (currentCol == 1 && slots[static_cast<size_t>(currentRow)].Present) {
                    nextCol = 0;
                }
            } else if (rightEdge && !leftEdge) {
                if (currentCol == 0) {
                    nextCol = 1;
                }
            }
        }

        const bool moved = (nextRow != currentRow) || (nextCol != currentCol);
        uint32_t sfxMask = 0U;
        if (moved) {
            currentRow = nextRow;
            currentCol = nextCol;
            mTarget = (currentCol == 0) ? FileSlotTarget(currentRow) : FileRowTarget(currentRow);
            mLastKnownFileSelectSlot = currentRow;
            mDesiredNativeSlot = currentRow;
            // Forward one native Up/Down pulse while SM3DL's native brackets stay
            // hidden so every valid grid step plays one crisp native menu-tick SFX.
            if (mFileSelectNativeSlot < currentRow && mFileSelectNativeSlot < 2) {
                sfxMask = maskDown;
                ++mFileSelectNativeSlot;
            } else if (mFileSelectNativeSlot > currentRow && mFileSelectNativeSlot > 0) {
                sfxMask = maskUp;
                --mFileSelectNativeSlot;
            } else if (mFileSelectNativeSlot < 2) {
                sfxMask = maskDown;
                ++mFileSelectNativeSlot;
            } else if (mFileSelectNativeSlot > 0) {
                sfxMask = maskUp;
                --mFileSelectNativeSlot;
            }
        }

        if (aEdge) {
            if (currentCol == 0) {
                const auto& info = slots[static_cast<size_t>(currentRow)];
                mReturnFileSelectSlot = currentRow;
                StartTap(24U, ClampTouchY(info.LowerBounds.CenterY()));
                mOpenGuardRefreshes = kOpenGuardRefreshes;
            } else {
                const auto& rowInfo = rows[static_cast<size_t>(currentRow)];
                const float tapY = rowInfo.Present
                                       ? rowInfo.LowerBounds.CenterY()
                                       : (37.5F + static_cast<float>(currentRow) * 64.0F);
                StartTap(180U, ClampTouchY(tapY));
                mOpenGuardRefreshes = kOpenGuardRefreshes;
            }
        }

        consumeNav(0U);
        if (sfxMask != 0U) {
            input.Hid.Buttons |= sfxMask;
        }
        mFocusRect = rectForGrid(currentRow, currentCol);
        AdvancePulse(dtSeconds);
        return EmitPendingTap(input, guestRefreshWillConsume);
    }

    template <typename ConsumeFn>
    bool UpdateFileInfo(std::span<const CtrSingleScreenPlacedElement> placed,
                        float wideFactor,
                        ThreeDsRecomp::Input::InputFrame& input,
                        float dtSeconds,
                        bool guestRefreshWillConsume,
                        bool leftEdge, bool rightEdge, bool upEdge, bool downEdge,
                        bool aEdge, bool bEdge,
                        ConsumeFn&& consumeNav) noexcept {
        // FileInfo is strictly touch-driven on 3DS: always consume D-pad/stick/
        // A/B on every return path so inputs never leak to FileSelect underneath.
        FileInfoLayout layout{};
        ExtractFileInfoLayout(placed, wideFactor, layout);
        const bool hasCopy = layout.HasCopy;
        const bool hasErase = layout.HasErase;
        const bool hasMii = layout.HasMii;
        const bool hasBack = layout.HasBack;
        const auto& copyLower = layout.CopyLower;
        const auto& eraseLower = layout.EraseLower;
        const auto& miiLower = layout.MiiLower;

        const bool hasTopButtons = hasCopy || hasErase;
        // Never auto-focus Back before the FileInfo card / top buttons arrive:
        // prevents a 1-frame highlight flash on Back when entering FileInfo.
        if (!mFileInfoHadTopButtons && !hasTopButtons) {
            mTarget = Target::None;
            mFocusRect.reset();
            mPulseSeconds = 0.0F;
            consumeNav(0U);
            return EmitPendingTap(input, guestRefreshWillConsume);
        }

        if (!hasCopy && !hasErase && !hasMii && !hasBack) {
            mTarget = Target::None;
            mFocusRect.reset();
            mPulseSeconds = 0.0F;
            consumeNav(0U);
            return EmitPendingTap(input, guestRefreshWillConsume);
        }

        const auto defaultTarget = [&]() noexcept -> Target {
            if (hasCopy) return Target::FileInfoCopy;
            if (hasErase) return Target::FileInfoErase;
            if (hasMii) return Target::FileInfoMii;
            return Target::FileInfoBack;
        };

        const auto rectFor = [&](Target t) noexcept -> std::optional<CtrLowerScreenRect> {
            return layout.RectFor(t);
        };

        if (mDismissedByTouch) {
            const bool anyEdge = leftEdge || rightEdge || upEdge || downEdge || aEdge || bEdge;
            if (!anyEdge) {
                mTarget = Target::None;
                mFocusRect.reset();
                mPulseSeconds = 0.0F;
                consumeNav(0U);
                return EmitPendingTap(input, guestRefreshWillConsume);
            }
            mDismissedByTouch = false;
            mTarget = defaultTarget();
            if (mTarget == Target::FileInfoCopy || mTarget == Target::FileInfoErase) {
                mFileInfoLastTop = mTarget;
            }
            if (bEdge && hasBack) {
                StartTap(25U, 217U);
                mOpenGuardRefreshes = kOpenGuardRefreshes;
            }
            consumeNav(0U);
            mFocusRect = rectFor(mTarget);
            mPulseSeconds = 0.0F;
            AdvancePulse(dtSeconds);
            return EmitPendingTap(input, guestRefreshWillConsume);
        }

        const bool topButtonsJustAppeared = hasTopButtons && !mFileInfoHadTopButtons;
        if (hasTopButtons) {
            mFileInfoHadTopButtons = true;
        }
        const bool validTarget =
            !topButtonsJustAppeared &&
            ((mTarget == Target::FileInfoCopy && hasCopy) ||
             (mTarget == Target::FileInfoErase && hasErase) ||
             (mTarget == Target::FileInfoMii && hasMii) ||
             (mTarget == Target::FileInfoBack && hasBack));
        if (!validTarget) {
            mTarget = defaultTarget();
            if (mTarget == Target::FileInfoCopy || mTarget == Target::FileInfoErase) {
                mFileInfoLastTop = mTarget;
            }
        }

        if ((leftEdge || rightEdge) &&
            (mTarget == Target::FileInfoCopy || mTarget == Target::FileInfoErase)) {
            if (mTarget == Target::FileInfoCopy && hasErase) {
                mTarget = Target::FileInfoErase;
                mFileInfoLastTop = mTarget;
            } else if (mTarget == Target::FileInfoErase && hasCopy) {
                mTarget = Target::FileInfoCopy;
                mFileInfoLastTop = mTarget;
            }
        } else if (downEdge && !upEdge) {
            if (mTarget == Target::FileInfoCopy || mTarget == Target::FileInfoErase) {
                mFileInfoLastTop = mTarget;
                if (hasMii) {
                    mTarget = Target::FileInfoMii;
                } else if (hasBack) {
                    mTarget = Target::FileInfoBack;
                }
            } else if (mTarget == Target::FileInfoMii && hasBack) {
                mTarget = Target::FileInfoBack;
            }
        } else if (upEdge && !downEdge) {
            if (mTarget == Target::FileInfoMii) {
                if (hasCopy) {
                    mTarget = Target::FileInfoCopy;
                    mFileInfoLastTop = mTarget;
                } else if (hasErase) {
                    mTarget = Target::FileInfoErase;
                    mFileInfoLastTop = mTarget;
                }
            } else if (mTarget == Target::FileInfoBack) {
                if (hasMii) {
                    mTarget = Target::FileInfoMii;
                } else if (mFileInfoLastTop == Target::FileInfoErase && hasErase) {
                    mTarget = Target::FileInfoErase;
                } else if (hasCopy) {
                    mTarget = Target::FileInfoCopy;
                } else if (hasErase) {
                    mTarget = Target::FileInfoErase;
                }
            }
        } else if (rightEdge && !leftEdge && mTarget == Target::FileInfoBack) {
            if (hasMii) {
                mTarget = Target::FileInfoMii;
            } else if (mFileInfoLastTop == Target::FileInfoErase && hasErase) {
                mTarget = Target::FileInfoErase;
            } else if (hasCopy) {
                mTarget = Target::FileInfoCopy;
            } else if (hasErase) {
                mTarget = Target::FileInfoErase;
            }
        }

        if (bEdge) {
            if (hasBack) {
                StartTap(25U, 217U);
                mOpenGuardRefreshes = kOpenGuardRefreshes;
            }
        } else if (aEdge) {
            if (mTarget == Target::FileInfoCopy && hasCopy) {
                StartTap(ClampTouchX(copyLower.CenterX()), ClampTouchY(copyLower.CenterY()));
                mOpenGuardRefreshes = kOpenGuardRefreshes;
            } else if (mTarget == Target::FileInfoErase && hasErase) {
                StartTap(ClampTouchX(eraseLower.CenterX()), ClampTouchY(eraseLower.CenterY()));
                mOpenGuardRefreshes = kOpenGuardRefreshes;
            } else if (mTarget == Target::FileInfoMii && hasMii) {
                StartTap(ClampTouchX(miiLower.CenterX()), ClampTouchY(miiLower.CenterY()));
            } else if (mTarget == Target::FileInfoBack && hasBack) {
                StartTap(25U, 217U);
                mOpenGuardRefreshes = kOpenGuardRefreshes;
            }
        }

        consumeNav(0U);
        mFocusRect = rectFor(mTarget);
        AdvancePulse(dtSeconds);
        return EmitPendingTap(input, guestRefreshWillConsume);
    }

    template <typename ConsumeFn>
    bool UpdatePhotoAlbum(std::span<const CtrSingleScreenPlacedElement> placed,
                          float wideFactor,
                          ThreeDsRecomp::Input::InputFrame& input,
                          float dtSeconds,
                          bool guestRefreshWillConsume,
                          bool leftEdge, bool rightEdge, bool upEdge, bool downEdge,
                          bool aEdge, bool bEdge, bool lEdge, bool rEdge,
                          uint32_t maskShoulders,
                          ConsumeFn&& consumeNav) noexcept {
        bool hasPrev = false;
        bool hasNext = false;
        bool hasBack = false;
        bool hasSave = false;
        CtrLowerScreenRect prevRect{};
        CtrLowerScreenRect nextRect{};
        CtrLowerScreenRect backRect{};
        CtrLowerScreenRect saveRect{};

        for (const auto& elem : placed) {
            if (!elem.Bounds.Valid()) continue;
            if (elem.Rule == "album_prev") {
                hasPrev = true;
                IncludeRect(prevRect, CtrPlacedElementPresentedRect(elem, wideFactor));
            } else if (elem.Rule == "album_next") {
                hasNext = true;
                IncludeRect(nextRect, CtrPlacedElementPresentedRect(elem, wideFactor));
            } else if (elem.Rule == "album_back") {
                hasBack = true;
                IncludeRect(backRect, CtrPlacedElementPresentedRect(elem, wideFactor));
            } else if (elem.Rule == "album_save") {
                hasSave = true;
                IncludeRect(saveRect, CtrPlacedElementPresentedRect(elem, wideFactor));
            }
        }

        if (!hasPrev && !hasNext && !hasBack && !hasSave) {
            mTarget = Target::None;
            mFocusRect.reset();
            mPulseSeconds = 0.0F;
            return EmitPendingTap(input, guestRefreshWillConsume);
        }

        const auto defaultTarget = [&]() noexcept -> Target {
            if (hasNext) return Target::AlbumNext;
            if (hasSave) return Target::AlbumSave;
            if (hasPrev) return Target::AlbumPrev;
            return Target::AlbumBack;
        };

        const auto rectFor = [&](Target t) noexcept -> std::optional<CtrLowerScreenRect> {
            switch (t) {
            case Target::AlbumPrev: return prevRect;
            case Target::AlbumNext: return nextRect;
            case Target::AlbumBack: return backRect;
            case Target::AlbumSave: return saveRect;
            default: return std::nullopt;
            }
        };

        if (mDismissedByTouch) {
            const bool anyEdge =
                leftEdge || rightEdge || upEdge || downEdge || aEdge || bEdge || lEdge || rEdge;
            if (!anyEdge) {
                mTarget = Target::None;
                mFocusRect.reset();
                mPulseSeconds = 0.0F;
                return EmitPendingTap(input, guestRefreshWillConsume);
            }
            mDismissedByTouch = false;
            mTarget = defaultTarget();
            if (lEdge && hasPrev) {
                StartTap(86U, 110U);
            } else if (rEdge && hasNext) {
                StartTap(234U, 110U);
            } else if (bEdge && hasBack) {
                StartTap(25U, 217U);
            }
            consumeNav(maskShoulders);
            mFocusRect = rectFor(mTarget);
            mPulseSeconds = 0.0F;
            AdvancePulse(dtSeconds);
            return EmitPendingTap(input, guestRefreshWillConsume);
        }

        const bool validTarget =
            (mTarget == Target::AlbumPrev && hasPrev) ||
            (mTarget == Target::AlbumNext && hasNext) ||
            (mTarget == Target::AlbumBack && hasBack) ||
            (mTarget == Target::AlbumSave && hasSave);
        if (!validTarget) {
            if (mTarget == Target::AlbumNext && hasPrev) {
                mTarget = Target::AlbumPrev;
            } else if (mTarget == Target::AlbumPrev && hasNext) {
                mTarget = Target::AlbumNext;
            } else {
                mTarget = defaultTarget();
            }
        }

        // 2D spatial layout:
        //   [Prev] (top-left)       [Next] (top-right)
        //   [Back] (bottom-left)    [Save] (bottom-right)
        if (leftEdge && !rightEdge) {
            if (mTarget == Target::AlbumNext) {
                if (hasPrev) mTarget = Target::AlbumPrev;
                else if (hasBack) mTarget = Target::AlbumBack;
            } else if (mTarget == Target::AlbumSave) {
                if (hasBack) mTarget = Target::AlbumBack;
                else if (hasPrev) mTarget = Target::AlbumPrev;
            }
        } else if (rightEdge && !leftEdge) {
            if (mTarget == Target::AlbumPrev) {
                if (hasNext) mTarget = Target::AlbumNext;
                else if (hasSave) mTarget = Target::AlbumSave;
            } else if (mTarget == Target::AlbumBack) {
                if (hasSave) mTarget = Target::AlbumSave;
                else if (hasNext) mTarget = Target::AlbumNext;
            }
        } else if (downEdge && !upEdge) {
            if (mTarget == Target::AlbumPrev) {
                if (hasBack) mTarget = Target::AlbumBack;
                else if (hasSave) mTarget = Target::AlbumSave;
            } else if (mTarget == Target::AlbumNext) {
                if (hasSave) mTarget = Target::AlbumSave;
                else if (hasBack) mTarget = Target::AlbumBack;
            }
        } else if (upEdge && !downEdge) {
            if (mTarget == Target::AlbumBack) {
                if (hasPrev) mTarget = Target::AlbumPrev;
                else if (hasNext) mTarget = Target::AlbumNext;
            } else if (mTarget == Target::AlbumSave) {
                if (hasNext) mTarget = Target::AlbumNext;
                else if (hasPrev) mTarget = Target::AlbumPrev;
            }
        }

        if (lEdge && hasPrev) {
            StartTap(86U, 110U);
        } else if (rEdge && hasNext) {
            StartTap(234U, 110U);
        } else if (bEdge && hasBack) {
            StartTap(25U, 217U);
        } else if (aEdge) {
            switch (mTarget) {
            case Target::AlbumPrev: StartTap(86U, 110U); break;
            case Target::AlbumNext: StartTap(234U, 110U); break;
            case Target::AlbumBack: StartTap(25U, 217U); break;
            case Target::AlbumSave: StartTap(185U, 216U); break;
            default: break;
            }
        }

        consumeNav(maskShoulders);
        mFocusRect = rectFor(mTarget);
        AdvancePulse(dtSeconds);
        return EmitPendingTap(input, guestRefreshWillConsume);
    }

    CtrSingleScreenScene mScene = CtrSingleScreenScene::Unknown;
    Target mTarget = Target::None;
    Target mFileInfoLastTop = Target::FileInfoCopy;
    bool mFileInfoHadTopButtons = false;
    bool mFileSelectActive = false;
    bool mDismissedByTouch = false;
    bool mSwallowBUntilRelease = false;
    bool mSwallowDirUntilRelease = false;
    uint8_t mOpenGuardRefreshes = 0U;
    int mLastKnownFileSelectSlot = -1;
    int mFileSelectNativeSlot = -1;
    int mDesiredNativeSlot = -1;
    int mReturnFileSelectSlot = -1;
    bool mReturningFromFileInfo = false;
    Target mTouchOriginTarget = Target::None;
    bool mPrevTouchPressed = false;
    bool mPrevLeft = false;
    bool mPrevRight = false;
    bool mPrevUp = false;
    bool mPrevDown = false;
    bool mPrevA = false;
    bool mPrevB = false;
    bool mPrevL = false;
    bool mPrevR = false;
    uint8_t mTapRemaining = 0U;
    uint16_t mTapX = 0U;
    uint16_t mTapY = 0U;
    std::optional<CtrLowerScreenRect> mFocusRect;
    float mPulseSeconds = 0.0F;
};

} // namespace Sm3dlNativeGame
