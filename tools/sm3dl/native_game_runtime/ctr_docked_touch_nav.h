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
    static constexpr int16_t kStickThreshold = 48;
    static constexpr int16_t kStickReleaseDeadzone = 40;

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

        if (scene != mScene) {
            const bool fileMenuTransition =
                (mScene == CtrSingleScreenScene::FileSelect && scene == CtrSingleScreenScene::FileInfo) ||
                (mScene == CtrSingleScreenScene::FileInfo && scene == CtrSingleScreenScene::FileSelect);
            mScene = scene;
            mTarget = Target::None;
            mFileInfoLastTop = Target::FileInfoCopy;
            mFileInfoHadTopButtons = false;
            mFileSelectActive = false;
            mDismissedByTouch = false;
            mSwallowBUntilRelease = false;
            mSwallowDirUntilRelease = false;
            if (!fileMenuTransition) {
                mOpenGuardRefreshes = 0U;
            }
            mTapRemaining = 0U;
            mFocusRect.reset();
            mPulseSeconds = 0.0F;
        }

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
            return false;
        }

        // Real physical touchscreen input always wins and dismisses controller focus.
        if (input.Hid.TouchPressed) {
            mTapRemaining = 0U;
            mFileSelectActive = false;
            mTarget = Target::None;
            mDismissedByTouch = true;
            mSwallowBUntilRelease = false;
            mSwallowDirUntilRelease = false;
            mOpenGuardRefreshes = 0U;
            mFocusRect.reset();
            mPulseSeconds = 0.0F;
            return false;
        }

        const auto consumeNav = [&](uint32_t extraMask) noexcept {
            input.Hid.Buttons &= ~(kMaskDirections | kMaskA | kMaskB | extraMask);
            input.Hid.CirclePadX = 0;
            input.Hid.CirclePadY = 0;
        };

        if (scene == CtrSingleScreenScene::FileSelect) {
            return UpdateFileSelect(placed, wideFactor, input, dtSeconds, guestRefreshWillConsume,
                                    leftEdge, rightEdge, upEdge, downEdge, aEdge, bEdge, bHeld,
                                    kMaskB, kMaskDirections, openGuardActive, consumeNav);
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
        return target == Target::FileInfoCopy || target == Target::FileInfoErase ||
               target == Target::FileInfoMii;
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
    [[nodiscard]] Target FocusedTarget() const noexcept { return mTarget; }

  private:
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

    static int TargetToFileSlot(Target target) noexcept {
        switch (target) {
        case Target::FileSlot0: return 0;
        case Target::FileSlot1: return 1;
        case Target::FileSlot2: return 2;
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
                          uint32_t maskDirections,
                          bool openGuardActive,
                          ConsumeFn&& consumeNav) noexcept {
        struct SlotInfo {
            bool Present = false;
            CtrLowerScreenRect LowerBounds{};
            CtrLowerScreenRect PresentedRect{};
        };
        std::array<SlotInfo, 3> slots{};
        std::array<int, 3> rightBracketCounts{};
        std::array<int, 3> leftBracketCounts{};

        const auto slotForY = [](float cy) noexcept -> int {
            if (cy < 72.0F) return 0;
            if (cy < 136.0F) return 1;
            return 2;
        };

        for (const auto& elem : placed) {
            if (elem.Rule != "file_rows" || !elem.Bounds.Valid()) continue;
            const auto& b = elem.Bounds;
            const float w = b.Width();
            const float h = b.Height();
            const float cy = b.CenterY();
            if (cy < 0.0F || cy > 208.0F) continue;
            const int slot = slotForY(cy);

            if (b.Left < 20.0F && b.Right <= 46.0F &&
                w >= 24.0F && w <= 42.0F && h >= 24.0F && h <= 42.0F) {
                auto& info = slots[static_cast<size_t>(slot)];
                info.Present = true;
                IncludeRect(info.LowerBounds, b);
                IncludeRect(info.PresentedRect, CtrPlacedElementPresentedRect(elem, wideFactor));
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

        int firstPopulated = -1;
        for (int s = 0; s < 3; ++s) {
            if (slots[static_cast<size_t>(s)].Present) {
                firstPopulated = s;
                break;
            }
        }

        if (firstPopulated < 0) {
            mFileSelectActive = false;
            mTarget = Target::None;
            mFocusRect.reset();
            mPulseSeconds = 0.0F;
            if (openGuardActive) {
                // During the post-tap open-guard (e.g. Details [i] slide-in or
                // FileInfo Copy -> Copy-destination transition), swallow nav
                // inputs so residual stick/D-pad motion cannot shift the list.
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

        int highlightedSlot = -1;
        int bestCount = 0;
        for (int s = 0; s < 3; ++s) {
            if (rightBracketCounts[static_cast<size_t>(s)] > bestCount) {
                bestCount = rightBracketCounts[static_cast<size_t>(s)];
                highlightedSlot = s;
            }
        }
        if (highlightedSlot < 0) {
            for (int s = 0; s < 3; ++s) {
                if (leftBracketCounts[static_cast<size_t>(s)] > bestCount) {
                    bestCount = leftBracketCounts[static_cast<size_t>(s)];
                    highlightedSlot = s;
                }
            }
        }

        if (!mFileSelectActive) {
            if (openGuardActive) {
                consumeNav(0U);
                mTarget = Target::None;
                mFocusRect.reset();
                mPulseSeconds = 0.0F;
                return EmitPendingTap(input, guestRefreshWillConsume);
            }
            if (mSwallowBUntilRelease && bHeld) {
                input.Hid.Buttons &= ~maskB;
            }
            if (mSwallowDirUntilRelease) {
                input.Hid.Buttons &= ~maskDirections;
                input.Hid.CirclePadX = 0;
                input.Hid.CirclePadY = 0;
            }
            if (leftEdge && !rightEdge && !mSwallowDirUntilRelease) {
                const int chosen =
                    (highlightedSlot >= 0 && slots[static_cast<size_t>(highlightedSlot)].Present)
                        ? highlightedSlot
                        : firstPopulated;
                mFileSelectActive = true;
                mDismissedByTouch = false;
                mTarget = FileSlotTarget(chosen);
                mFocusRect = slots[static_cast<size_t>(chosen)].PresentedRect;
                mPulseSeconds = 0.0F;
                AdvancePulse(dtSeconds);
                consumeNav(0U);
                return EmitPendingTap(input, guestRefreshWillConsume);
            }
            mTarget = Target::None;
            mFocusRect.reset();
            mPulseSeconds = 0.0F;
            return EmitPendingTap(input, guestRefreshWillConsume);
        }

        int currentSlot = TargetToFileSlot(mTarget);
        if (currentSlot < 0 || !slots[static_cast<size_t>(currentSlot)].Present) {
            currentSlot = firstPopulated;
            mTarget = FileSlotTarget(currentSlot);
        }

        if (rightEdge || bEdge) {
            mFileSelectActive = false;
            mTarget = Target::None;
            mFocusRect.reset();
            mPulseSeconds = 0.0F;
            if (bEdge) {
                mSwallowBUntilRelease = true;
            }
            if (rightEdge) {
                mSwallowDirUntilRelease = true;
            }
            if (mTapRemaining == 0U) {
                mOpenGuardRefreshes = 0U;
            }
            consumeNav(0U);
            return EmitPendingTap(input, guestRefreshWillConsume);
        }

        if (upEdge && !downEdge) {
            for (int s = currentSlot - 1; s >= 0; --s) {
                if (slots[static_cast<size_t>(s)].Present) {
                    currentSlot = s;
                    mTarget = FileSlotTarget(currentSlot);
                    break;
                }
            }
        } else if (downEdge && !upEdge) {
            for (int s = currentSlot + 1; s < 3; ++s) {
                if (slots[static_cast<size_t>(s)].Present) {
                    currentSlot = s;
                    mTarget = FileSlotTarget(currentSlot);
                    break;
                }
            }
        }

        if (aEdge) {
            const auto& info = slots[static_cast<size_t>(currentSlot)];
            StartTap(24U, ClampTouchY(info.LowerBounds.CenterY()));
            mOpenGuardRefreshes = kOpenGuardRefreshes;
        }

        consumeNav(0U);
        mFocusRect = slots[static_cast<size_t>(currentSlot)].PresentedRect;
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
        constexpr CtrLowerScreenRect kCopyClipLower{5.0F, 5.0F, 155.0F, 45.0F};
        constexpr CtrLowerScreenRect kEraseClipLower{165.0F, 5.0F, 315.0F, 45.0F};
        constexpr CtrLowerScreenRect kMiiClipLower{32.0F, 63.0F, 113.0F, 144.0F};
        constexpr CtrLowerScreenRect kBackClipLower{2.0F, 193.0F, 49.0F, 238.0F};

        bool hasCopy = false;
        bool hasErase = false;
        bool hasMii = false;
        bool hasBack = false;
        bool hasCardViewport = false;
        CtrSingleScreenViewport cardViewport{};
        float cardPresentedShift = 0.0F;
        CtrLowerScreenRect copyLower{};
        CtrLowerScreenRect eraseLower{};
        CtrLowerScreenRect miiLower{};
        CtrLowerScreenRect copyRect{};
        CtrLowerScreenRect eraseRect{};
        CtrLowerScreenRect miiRect{};
        CtrLowerScreenRect backRect{};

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
                        ClipLowerRect(b, isCopy ? kCopyClipLower : kEraseClipLower);
                    const CtrSingleScreenPlacedElement projectedElem{
                        clipped, elem.Viewport, elem.Rule, elem.PresentedShift};
                    const CtrLowerScreenRect presented =
                        CtrPlacedElementPresentedRect(projectedElem, wideFactor);
                    if (isCopy) {
                        hasCopy = true;
                        IncludeRect(copyLower, clipped);
                        IncludeRect(copyRect, presented);
                    } else {
                        hasErase = true;
                        IncludeRect(eraseLower, clipped);
                        IncludeRect(eraseRect, presented);
                    }
                } else if (b.Width() >= 115.0F && b.Width() <= 140.0F &&
                           b.Height() >= 115.0F && b.Height() <= 140.0F &&
                           std::fabs(b.CenterX() - 74.0F) <= 16.0F &&
                           std::fabs(b.CenterY() - 94.0F) <= 16.0F) {
                    const CtrLowerScreenRect clipped = ClipLowerRect(b, kMiiClipLower);
                    const CtrSingleScreenPlacedElement projectedMii{
                        clipped, elem.Viewport, elem.Rule, elem.PresentedShift};
                    hasMii = true;
                    IncludeRect(miiLower, clipped);
                    IncludeRect(miiRect, CtrPlacedElementPresentedRect(projectedMii, wideFactor));
                }
            } else if (elem.Rule == "file_back") {
                const CtrLowerScreenRect clipped = ClipLowerRect(b, kBackClipLower);
                const CtrSingleScreenPlacedElement projectedBack{
                    clipped, elem.Viewport, elem.Rule, elem.PresentedShift};
                hasBack = true;
                IncludeRect(backRect, CtrPlacedElementPresentedRect(projectedBack, wideFactor));
            }
        }

        if (hasCardViewport) {
            if (!hasCopy) {
                hasCopy = true;
                copyLower = kCopyClipLower;
                copyRect = CtrPlacedElementPresentedRect(
                    {kCopyClipLower, cardViewport, "file_info_card", cardPresentedShift},
                    wideFactor);
            }
            if (!hasErase) {
                hasErase = true;
                eraseLower = kEraseClipLower;
                eraseRect = CtrPlacedElementPresentedRect(
                    {kEraseClipLower, cardViewport, "file_info_card", cardPresentedShift},
                    wideFactor);
            }
        }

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
            switch (t) {
            case Target::FileInfoCopy: return copyRect;
            case Target::FileInfoErase: return eraseRect;
            case Target::FileInfoMii: return miiRect;
            case Target::FileInfoBack: return backRect;
            default: return std::nullopt;
            }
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
