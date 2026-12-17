// Host test of CtrDockedTouchNav (ctr_docked_touch_nav.h): controller-driven
// navigation for touch-only lower-screen menus (FileSelect notebook icons,
// FileInfo Copy/Erase/Back, PhotoAlbumMenu prev/next/back/save).

#include "ctr_docked_touch_nav.h"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace Sm3dlNativeGame;
using Button = ThreeDsRecomp::Input::Button;
using InputFrame = ThreeDsRecomp::Input::InputFrame;

std::string gSection;

[[noreturn]] void Fail(std::string_view message) {
    std::cerr << "ctr_docked_touch_nav_tests: [" << gSection << "] " << message << '\n';
    std::exit(1);
}

void Require(bool condition, std::string_view message) {
    if (!condition) Fail(message);
}

bool Near(float a, float b, float tolerance = 0.05F) {
    return std::fabs(a - b) <= tolerance;
}

uint32_t Mask(Button b) noexcept { return ThreeDsRecomp::Input::ButtonMask(b); }

CtrSingleScreenPlacedElement MakePlaced(CtrSingleScreenScene scene,
                                        CtrLowerScreenRect lowerBounds,
                                        float wideFactor = 1.0F,
                                        uint8_t layer = 1U) {
    CtrLowerScreenElement elem;
    elem.Bounds = lowerBounds;
    elem.BoundsKnown = true;
    elem.VertexCount = 6U;
    elem.Layer = layer;
    const auto* rule = FindCtrSingleScreenRegionRule(scene, elem);
    const auto placement = PlaceCtrLowerScreenElement(scene, elem);
    Require(!placement.Hidden, "test element must be visible in its scene");
    const auto vp = CtrSingleScreenViewportFor(placement);
    const float wide = std::max(wideFactor, 1.0F);
    const float presentedShift =
        wide > 1.0F && !placement.WideStretch
            ? placement.WideSide * (wide - 1.0F) * kCtrUpperScreenWidth * 0.5F
            : 0.0F;
    return {lowerBounds, vp, rule != nullptr ? rule->Name : std::string_view{}, presentedShift};
}

// Builds synthetic FileSelect placed elements for any subset of populated slots
// (with notebook info icons) and optional highlighted-row corner brackets.
std::vector<CtrSingleScreenPlacedElement> MakeFileSelectPlaced(
    std::array<bool, 3> populated,
    int highlightedSlot = -1,
    float wideFactor = 1.0F) {
    std::vector<CtrSingleScreenPlacedElement> placed;
    constexpr std::array<float, 3> kRowTops{8.0F, 72.0F, 136.0F};
    constexpr std::array<float, 3> kIconTops{22.2F, 86.2F, 150.2F};
    for (int s = 0; s < 3; ++s) {
        const float rowTop = kRowTops[static_cast<size_t>(s)];
        placed.push_back(MakePlaced(CtrSingleScreenScene::FileSelect,
                                    {36.0F, rowTop, 324.0F, rowTop + 64.0F}, wideFactor));
        if (populated[static_cast<size_t>(s)]) {
            const float iconTop = kIconTops[static_cast<size_t>(s)];
            placed.push_back(MakePlaced(CtrSingleScreenScene::FileSelect,
                                        {7.4F, iconTop, 40.6F, iconTop + 33.3F}, wideFactor));
            placed.push_back(MakePlaced(CtrSingleScreenScene::FileSelect,
                                        {254.2F, rowTop + 2.2F, 311.8F, rowTop + 59.8F}, wideFactor));
        }
        if (highlightedSlot == s) {
            placed.push_back(MakePlaced(CtrSingleScreenScene::FileSelect,
                                        {297.0F, rowTop + 43.0F, 313.0F, rowTop + 59.0F}, wideFactor, 2U));
            placed.push_back(MakePlaced(CtrSingleScreenScene::FileSelect,
                                        {297.0F, rowTop + 5.0F, 313.0F, rowTop + 21.0F}, wideFactor, 2U));
        }
    }
    placed.push_back(MakePlaced(CtrSingleScreenScene::FileSelect,
                                {-3.0F, 189.0F, 53.0F, 245.0F}, wideFactor, 2U));
    return placed;
}

std::vector<CtrSingleScreenPlacedElement> MakeFileInfoPlaced(bool withCopy = true,
                                                             bool withErase = true,
                                                             bool withBack = true,
                                                             float wideFactor = 1.0F) {
    std::vector<CtrSingleScreenPlacedElement> placed;
    // Paper card & Mii portrait should be ignored by button extraction.
    placed.push_back(MakePlaced(CtrSingleScreenScene::FileInfo,
                                {9.0F, 47.0F, 311.0F, 233.0F}, wideFactor));
    placed.push_back(MakePlaced(CtrSingleScreenScene::FileInfo,
                                {10.0F, 30.0F, 138.0F, 158.0F}, wideFactor));
    if (withCopy) {
        placed.push_back(MakePlaced(CtrSingleScreenScene::FileInfo,
                                    {-8.6F, 2.6F, 170.6F, 47.4F}, wideFactor));
    }
    if (withErase) {
        placed.push_back(MakePlaced(CtrSingleScreenScene::FileInfo,
                                    {149.4F, 2.6F, 328.6F, 47.4F}, wideFactor));
    }
    if (withBack) {
        placed.push_back(MakePlaced(CtrSingleScreenScene::FileInfo,
                                    {-3.0F, 189.0F, 53.0F, 245.0F}, wideFactor, 2U));
    }
    return placed;
}

std::vector<CtrSingleScreenPlacedElement> MakePhotoAlbumPlaced(bool hasPrev,
                                                               bool hasNext,
                                                               bool hasBack = true,
                                                               bool hasSave = true,
                                                               float wideFactor = 1.0F) {
    std::vector<CtrSingleScreenPlacedElement> placed;
    if (hasPrev) {
        placed.push_back(MakePlaced(CtrSingleScreenScene::PhotoAlbumMenu,
                                    {50.8F, 74.8F, 121.2F, 145.2F}, wideFactor));
    }
    if (hasNext) {
        placed.push_back(MakePlaced(CtrSingleScreenScene::PhotoAlbumMenu,
                                    {198.8F, 74.8F, 269.2F, 145.2F}, wideFactor));
    }
    // Non-interactive page badge must never become a focus target.
    placed.push_back(MakePlaced(CtrSingleScreenScene::PhotoAlbumMenu,
                                {130.0F, 86.5F, 190.0F, 126.0F}, wideFactor));
    if (hasBack) {
        placed.push_back(MakePlaced(CtrSingleScreenScene::PhotoAlbumMenu,
                                    {-3.0F, 189.0F, 53.0F, 245.0F}, wideFactor));
    }
    if (hasSave) {
        placed.push_back(MakePlaced(CtrSingleScreenScene::PhotoAlbumMenu,
                                    {44.2F, 190.4F, 325.8F, 241.6F}, wideFactor));
    }
    return placed;
}

void TestPresentedRectMath() {
    gSection = "CtrPlacedElementPresentedRect";
    const float wide = 16.0F / 15.0F;
    const float centred = (wide - 1.0F) * 200.0F;

    // Centered element (FileSelect notebook icon has WideSide = 0).
    const auto elem53 = MakePlaced(CtrSingleScreenScene::FileSelect, {7.4F, 22.2F, 40.6F, 55.5F}, 1.0F);
    const auto elem169 = MakePlaced(CtrSingleScreenScene::FileSelect, {7.4F, 22.2F, 40.6F, 55.5F}, wide);
    const auto rect53 = CtrPlacedElementPresentedRect(elem53, 1.0F);
    const auto rect169 = CtrPlacedElementPresentedRect(elem169, wide);
    Require(Near(rect169.Left, rect53.Left + centred) && Near(rect169.Right, rect53.Right + centred) &&
                Near(rect169.Top, rect53.Top) && Near(rect169.Bottom, rect53.Bottom),
            "centered element did not shift by (wide - 1) * 200 in 16:9");

    // Left-anchored element (album_prev has WideSide = -1): stays at same X from left edge.
    const auto prev53 = MakePlaced(CtrSingleScreenScene::PhotoAlbumMenu, {50.8F, 74.8F, 121.2F, 145.2F}, 1.0F);
    const auto prev169 = MakePlaced(CtrSingleScreenScene::PhotoAlbumMenu, {50.8F, 74.8F, 121.2F, 145.2F}, wide);
    const auto prevRect53 = CtrPlacedElementPresentedRect(prev53, 1.0F);
    const auto prevRect169 = CtrPlacedElementPresentedRect(prev169, wide);
    Require(Near(prevRect169.Left, prevRect53.Left) && Near(prevRect169.Right, prevRect53.Right),
            "left-anchored element drifted away from left edge in 16:9");

    // Right-anchored element (album_next has WideSide = +1): shifts by 2 * centred.
    const auto next53 = MakePlaced(CtrSingleScreenScene::PhotoAlbumMenu, {198.8F, 74.8F, 269.2F, 145.2F}, 1.0F);
    const auto next169 = MakePlaced(CtrSingleScreenScene::PhotoAlbumMenu, {198.8F, 74.8F, 269.2F, 145.2F}, wide);
    const auto nextRect53 = CtrPlacedElementPresentedRect(next53, 1.0F);
    const auto nextRect169 = CtrPlacedElementPresentedRect(next169, wide);
    Require(Near(nextRect169.Left, nextRect53.Left + 2.0F * centred) &&
                Near(nextRect169.Right, nextRect53.Right + 2.0F * centred),
            "right-anchored element did not track right edge in 16:9");
}

void TestFileSelectNavigation() {
    gSection = "FileSelect navigation";
    CtrDockedTouchNav nav;
    const auto placed = MakeFileSelectPlaced({true, false, true}, /*highlightedSlot=*/2);

    // 1. Starts inactive: Up/Down/A/B pass through completely untouched.
    {
        InputFrame input;
        input.Hid.Buttons = Mask(Button::DpadDown) | Mask(Button::A) | Mask(Button::B);
        input.Hid.CirclePadY = -120;
        Require(!nav.Update(CtrSingleScreenScene::FileSelect, placed, 1.0F, input),
                "inactive FileSelect should not inject touch");
        Require(!nav.ActiveFocusRect().has_value() && nav.PulseSeconds() == 0.0F,
                "FileSelect must start inactive with no focus rect");
        Require((input.Hid.Buttons & (Mask(Button::DpadDown) | Mask(Button::A) | Mask(Button::B))) ==
                    (Mask(Button::DpadDown) | Mask(Button::A) | Mask(Button::B)) &&
                    input.Hid.CirclePadY == -120,
                "inactive FileSelect must leave native Up/Down/A/B and stick untouched");
    }

    // Release buttons, check CirclePadX == -80 threshold does NOT activate.
    {
        InputFrame input;
        input.Hid.CirclePadX = -80;
        Require(!nav.Update(CtrSingleScreenScene::FileSelect, placed, 1.0F, input), "threshold -80 injected touch");
        Require(!nav.ActiveFocusRect().has_value(), "CirclePadX == -80 must not activate (strictly < -80)");
    }

    // 2. CirclePadX < -80 activates focus on the highlighted slot (slot 2).
    {
        InputFrame input;
        input.Hid.CirclePadX = -100;
        Require(!nav.Update(CtrSingleScreenScene::FileSelect, placed, 1.0F, input, 1.0F / 60.0F),
                "Left activation should not immediately tap");
        Require(nav.ActiveFocusRect().has_value() &&
                    nav.FocusedTarget() == CtrDockedTouchNav::Target::FileSlot2,
                "Left should focus notebook icon matching highlighted bracket slot 2");
        Require(input.Hid.CirclePadX == 0 && nav.PulseSeconds() > 0.0F,
                "activation should consume stick and advance pulse");
    }

    // 3. Up moves across empty slot 1 directly to populated slot 0 (edge-triggered).
    {
        InputFrame input;
        input.Hid.Buttons = Mask(Button::DpadUp);
        Require(!nav.Update(CtrSingleScreenScene::FileSelect, placed, 1.0F, input), "Up should not tap");
        Require(nav.FocusedTarget() == CtrDockedTouchNav::Target::FileSlot0,
                "Up from slot 2 should skip empty slot 1 and land on slot 0");
        Require((input.Hid.Buttons & Mask(Button::DpadUp)) == 0U, "Up must be consumed while active");

        // Holding Up stays on slot 0; releasing and pressing Down moves back to slot 2.
        InputFrame heldUp;
        heldUp.Hid.Buttons = Mask(Button::DpadUp);
        (void)nav.Update(CtrSingleScreenScene::FileSelect, placed, 1.0F, heldUp);
        Require(nav.FocusedTarget() == CtrDockedTouchNav::Target::FileSlot0, "Up must clamp at first populated slot");

        InputFrame pressDown;
        pressDown.Hid.CirclePadY = -120;
        (void)nav.Update(CtrSingleScreenScene::FileSelect, placed, 1.0F, pressDown);
        Require(nav.FocusedTarget() == CtrDockedTouchNav::Target::FileSlot2 && pressDown.Hid.CirclePadY == 0,
                "stick Down should move to slot 2 and consume stick");
    }

    // 4. A triggers a 3-refresh synthetic touch at (24, slot2CenterY) and consumes A.
    {
        const uint16_t expectedY = static_cast<uint16_t>(std::lround((150.2F + 183.5F) * 0.5F));
        InputFrame pressA;
        pressA.Hid.Buttons = Mask(Button::A);
        Require(nav.Update(CtrSingleScreenScene::FileSelect, placed, 1.0F, pressA),
                "A press must start synthetic touch on refresh 1");
        Require(pressA.Hid.TouchPressed && pressA.Hid.TouchX == 24U && pressA.Hid.TouchY == expectedY,
                "synthetic touch coordinates for slot 2 notebook icon are wrong");
        Require((pressA.Hid.Buttons & Mask(Button::A)) == 0U, "A must be consumed while active");

        // Refresh 2 & 3 keep touch active while A is held (no re-trigger).
        for (int r = 2; r <= 3; ++r) {
            InputFrame heldA;
            heldA.Hid.Buttons = Mask(Button::A);
            Require(nav.Update(CtrSingleScreenScene::FileSelect, placed, 1.0F, heldA),
                    "synthetic touch must hold across 3 refreshes");
            Require(heldA.Hid.TouchPressed && heldA.Hid.TouchX == 24U && heldA.Hid.TouchY == expectedY &&
                        (heldA.Hid.Buttons & Mask(Button::A)) == 0U,
                    "held refresh touch or A consumption mismatch");
        }
        // Refresh 4 releases synthetic touch (holding A must NOT repeat).
        InputFrame afterA;
        afterA.Hid.Buttons = Mask(Button::A);
        Require(!nav.Update(CtrSingleScreenScene::FileSelect, placed, 1.0F, afterA),
                "synthetic touch must finish after 3 refreshes without repeating on held A");
        Require(!afterA.Hid.TouchPressed && (afterA.Hid.Buttons & Mask(Button::A)) == 0U,
                "touch should be up after 3 refreshes while A stays consumed");
    }

    // 5. B exits focus cleanly AND consumes B on exit edge and until released,
    //    then next B press passes through to exit to Title.
    {
        InputFrame pressB;
        pressB.Hid.Buttons = Mask(Button::B);
        Require(!nav.Update(CtrSingleScreenScene::FileSelect, placed, 1.0F, pressB), "B exit should not tap");
        Require(!nav.ActiveFocusRect().has_value() && nav.PulseSeconds() == 0.0F,
                "B must exit FileSelect notebook focus");
        Require((pressB.Hid.Buttons & Mask(Button::B)) == 0U,
                "B must be consumed on the FileSelect exit edge so it does not exit to Title");

        // Still holding B on next frame: still consumed!
        InputFrame heldB;
        heldB.Hid.Buttons = Mask(Button::B);
        (void)nav.Update(CtrSingleScreenScene::FileSelect, placed, 1.0F, heldB);
        Require((heldB.Hid.Buttons & Mask(Button::B)) == 0U,
                "B held after exiting FileSelect focus must remain consumed until released");

        // Release B.
        InputFrame idle;
        (void)nav.Update(CtrSingleScreenScene::FileSelect, placed, 1.0F, idle);

        // Press B again while inactive: passes straight through to game!
        InputFrame titleB;
        titleB.Hid.Buttons = Mask(Button::B);
        (void)nav.Update(CtrSingleScreenScene::FileSelect, placed, 1.0F, titleB);
        Require((titleB.Hid.Buttons & Mask(Button::B)) != 0U,
                "subsequent B press while inactive must reach the game");
    }

    // 6. Bracket on empty slot falls back to first populated slot; Right also exits cleanly.
    {
        const auto placedEmptyCursor = MakeFileSelectPlaced({false, true, true}, /*highlightedSlot=*/0);
        InputFrame idle;
        (void)nav.Update(CtrSingleScreenScene::FileSelect, placedEmptyCursor, 1.0F, idle);
        InputFrame pressLeft;
        pressLeft.Hid.Buttons = Mask(Button::DpadLeft);
        (void)nav.Update(CtrSingleScreenScene::FileSelect, placedEmptyCursor, 1.0F, pressLeft);
        Require(nav.FocusedTarget() == CtrDockedTouchNav::Target::FileSlot1,
                "empty highlighted slot must fall back to first populated slot (slot 1)");

        InputFrame pressRight;
        pressRight.Hid.Buttons = Mask(Button::DpadRight);
        (void)nav.Update(CtrSingleScreenScene::FileSelect, placedEmptyCursor, 1.0F, pressRight);
        Require(!nav.ActiveFocusRect().has_value() && (pressRight.Hid.Buttons & Mask(Button::DpadRight)) == 0U,
                "Right must exit FileSelect focus cleanly");
    }
}

void TestFileSelectEmptyAndCopyDestination() {
    gSection = "FileSelect empty / Copy destination";
    CtrDockedTouchNav nav;
    const auto populated = MakeFileSelectPlaced({true, true, false}, /*highlightedSlot=*/0);
    const auto copyDest = MakeFileSelectPlaced({false, false, false}, /*highlightedSlot=*/1);

    // Activate on populated FileSelect.
    InputFrame pressLeft;
    pressLeft.Hid.Buttons = Mask(Button::DpadLeft);
    (void)nav.Update(CtrSingleScreenScene::FileSelect, populated, 1.0F, pressLeft);
    Require(nav.ActiveFocusRect().has_value(), "expected active focus on populated FileSelect");

    // Notebook icons disappear (Copy destination mode): auto-disengages.
    InputFrame idle;
    (void)nav.Update(CtrSingleScreenScene::FileSelect, copyDest, 1.0F, idle);
    Require(!nav.ActiveFocusRect().has_value(),
            "FileSelect focus must auto-disengage when no notebook icons are present");

    // Pressing Left in Copy-destination mode does not activate or consume Left.
    InputFrame leftInCopy;
    leftInCopy.Hid.Buttons = Mask(Button::DpadLeft);
    (void)nav.Update(CtrSingleScreenScene::FileSelect, copyDest, 1.0F, leftInCopy);
    Require(!nav.ActiveFocusRect().has_value() && (leftInCopy.Hid.Buttons & Mask(Button::DpadLeft)) != 0U,
            "Copy-destination FileSelect must not activate or consume Left");
}

void TestFileInfoNavigation() {
    gSection = "FileInfo navigation";
    CtrDockedTouchNav nav;
    const auto placed = MakeFileInfoPlaced();

    // Holding A during FileSelect -> FileInfo transition must not misfire Copy.
    {
        const auto fileSelect = MakeFileSelectPlaced({true, false, false}, 0);
        InputFrame heldA;
        heldA.Hid.Buttons = Mask(Button::A);
        (void)nav.Update(CtrSingleScreenScene::FileSelect, fileSelect, 1.0F, heldA);

        InputFrame enterInfo;
        enterInfo.Hid.Buttons = Mask(Button::A);
        Require(!nav.Update(CtrSingleScreenScene::FileInfo, placed, 1.0F, enterInfo),
                "holding A across transition into FileInfo must not trigger Copy");
        Require(nav.FocusedTarget() == CtrDockedTouchNav::Target::FileInfoCopy &&
                    nav.ActiveFocusRect().has_value() && (enterInfo.Hid.Buttons & Mask(Button::A)) == 0U,
                "FileInfo must auto-focus Copy and consume A while active");

        // Explicit top-button focus rects must clamp inside lower [0, 320] x [0, 240]
        // before projecting so Copy's Left = -8.6 never overhangs off-card.
        const auto& cardElem = placed.front();
        const auto expectedCopyRect = CtrPlacedElementPresentedRect(
            {{0.0F, 2.6F, 170.6F, 47.4F}, cardElem.Viewport, "file_info_card", cardElem.PresentedShift},
            1.0F);
        const auto unclampedCopyRect = CtrPlacedElementPresentedRect(placed[2], 1.0F);
        const auto copyFocus = *nav.ActiveFocusRect();
        Require(Near(copyFocus.Left, expectedCopyRect.Left) &&
                    Near(copyFocus.Right, expectedCopyRect.Right) &&
                    Near(copyFocus.Top, expectedCopyRect.Top) &&
                    Near(copyFocus.Bottom, expectedCopyRect.Bottom) &&
                    copyFocus.Left > unclampedCopyRect.Left + 4.0F,
                "explicit Copy focus rect must be clamped to lower x >= 0 before projecting");
    }

    // Release A.
    {
        InputFrame idle;
        (void)nav.Update(CtrSingleScreenScene::FileInfo, placed, 1.0F, idle);
    }

    // Right toggles Copy -> Erase; holding Right does not bounce back; Left toggles Erase -> Copy.
    {
        InputFrame right;
        right.Hid.Buttons = Mask(Button::DpadRight);
        (void)nav.Update(CtrSingleScreenScene::FileInfo, placed, 1.0F, right);
        Require(nav.FocusedTarget() == CtrDockedTouchNav::Target::FileInfoErase &&
                    (right.Hid.Buttons & Mask(Button::DpadRight)) == 0U,
                "Right should move Copy -> Erase and consume DpadRight");

        // Explicit Erase focus rect must clamp to lower x <= 320 and stay symmetrical with Copy.
        const auto& cardElem = placed.front();
        const auto expectedEraseRect = CtrPlacedElementPresentedRect(
            {{149.4F, 2.6F, 320.0F, 47.4F}, cardElem.Viewport, "file_info_card", cardElem.PresentedShift},
            1.0F);
        const auto unclampedEraseRect = CtrPlacedElementPresentedRect(placed[3], 1.0F);
        const auto eraseFocus = *nav.ActiveFocusRect();
        Require(Near(eraseFocus.Left, expectedEraseRect.Left) &&
                    Near(eraseFocus.Right, expectedEraseRect.Right) &&
                    Near(eraseFocus.Top, expectedEraseRect.Top) &&
                    Near(eraseFocus.Bottom, expectedEraseRect.Bottom) &&
                    eraseFocus.Right < unclampedEraseRect.Right - 4.0F,
                "explicit Erase focus rect must be clamped to lower x <= 320 before projecting");

        InputFrame heldRight;
        heldRight.Hid.Buttons = Mask(Button::DpadRight);
        (void)nav.Update(CtrSingleScreenScene::FileInfo, placed, 1.0F, heldRight);
        Require(nav.FocusedTarget() == CtrDockedTouchNav::Target::FileInfoErase,
                "held Right must not re-toggle Erase -> Copy");

        // Down moves to Back, Up returns to Erase (last top button).
        InputFrame down;
        down.Hid.Buttons = Mask(Button::DpadDown);
        (void)nav.Update(CtrSingleScreenScene::FileInfo, placed, 1.0F, down);
        Require(nav.FocusedTarget() == CtrDockedTouchNav::Target::FileInfoBack,
                "Down should move to Back");

        InputFrame up;
        up.Hid.Buttons = Mask(Button::DpadUp);
        (void)nav.Update(CtrSingleScreenScene::FileInfo, placed, 1.0F, up);
        Require(nav.FocusedTarget() == CtrDockedTouchNav::Target::FileInfoErase,
                "Up from Back should return to last top button (Erase)");

        // A taps Erase at ~(239, 25) for 3 refreshes.
        InputFrame tapErase;
        tapErase.Hid.Buttons = Mask(Button::A);
        Require(nav.Update(CtrSingleScreenScene::FileInfo, placed, 1.0F, tapErase),
                "A on Erase must inject touch");
        Require(tapErase.Hid.TouchPressed && tapErase.Hid.TouchX == 239U && tapErase.Hid.TouchY == 25U,
                "Erase tap coordinates mismatch");
        for (int i = 0; i < 2; ++i) {
            InputFrame f;
            Require(nav.Update(CtrSingleScreenScene::FileInfo, placed, 1.0F, f) && f.Hid.TouchPressed,
                    "Erase tap should hold for 3 refreshes");
        }
        InputFrame done;
        Require(!nav.Update(CtrSingleScreenScene::FileInfo, placed, 1.0F, done),
                "Erase tap should end after 3 refreshes");

        // Left toggles Erase -> Copy; A taps Copy at ~(81, 25).
        InputFrame left;
        left.Hid.Buttons = Mask(Button::DpadLeft);
        (void)nav.Update(CtrSingleScreenScene::FileInfo, placed, 1.0F, left);
        Require(nav.FocusedTarget() == CtrDockedTouchNav::Target::FileInfoCopy,
                "Left should toggle Erase -> Copy");

        InputFrame tapCopy;
        tapCopy.Hid.Buttons = Mask(Button::A);
        Require(nav.Update(CtrSingleScreenScene::FileInfo, placed, 1.0F, tapCopy) &&
                    tapCopy.Hid.TouchX == 81U && tapCopy.Hid.TouchY == 25U,
                "Copy tap coordinates mismatch");
        for (int i = 0; i < 3; ++i) {
            InputFrame f;
            (void)nav.Update(CtrSingleScreenScene::FileInfo, placed, 1.0F, f);
        }

        // B taps Back at (25, 217) even while focused on Copy.
        InputFrame pressB;
        pressB.Hid.Buttons = Mask(Button::B);
        Require(nav.Update(CtrSingleScreenScene::FileInfo, placed, 1.0F, pressB) &&
                    pressB.Hid.TouchPressed && pressB.Hid.TouchX == 25U && pressB.Hid.TouchY == 217U &&
                    (pressB.Hid.Buttons & Mask(Button::B)) == 0U,
                "B in FileInfo must tap Back (25, 217) and consume B");
    }
}

void TestFileInfoCardOnlyFallback() {
    gSection = "FileInfo card-only fallback";

    for (const float wideFactor : {1.0F, 16.0F / 15.0F}) {
        CtrDockedTouchNav nav;
        // Simulate real hardware draws where file_info_card reports the paper card,
        // Mii portrait, and smaller multi-part button sub-quads without a single 179x45 pill.
        auto placed = MakeFileInfoPlaced(/*withCopy=*/false, /*withErase=*/false,
                                         /*withBack=*/true, wideFactor);
        placed.push_back(MakePlaced(CtrSingleScreenScene::FileInfo,
                                    {8.0F, 6.0F, 72.0F, 44.0F}, wideFactor));
        placed.push_back(MakePlaced(CtrSingleScreenScene::FileInfo,
                                    {172.0F, 6.0F, 236.0F, 44.0F}, wideFactor));

        const auto& cardElem = placed.front();
        const auto expectedCopyRect = CtrPlacedElementPresentedRect(
            {{4.0F, 4.0F, 156.0F, 46.0F}, cardElem.Viewport, "file_info_card", cardElem.PresentedShift},
            wideFactor);
        const auto expectedEraseRect = CtrPlacedElementPresentedRect(
            {{164.0F, 4.0F, 316.0F, 46.0F}, cardElem.Viewport, "file_info_card", cardElem.PresentedShift},
            wideFactor);

        // 1. Default focus lands on synthesized Copy (not Back) with symmetrical presented rect.
        {
            InputFrame idle;
            Require(!nav.Update(CtrSingleScreenScene::FileInfo, placed, wideFactor, idle),
                    "idle frame in card-only FileInfo must not tap");
            Require(nav.FocusedTarget() == CtrDockedTouchNav::Target::FileInfoCopy &&
                        nav.ActiveFocusRect().has_value(),
                    "card-only FileInfo must default-focus Copy");
            const auto focus = *nav.ActiveFocusRect();
            Require(Near(focus.Left, expectedCopyRect.Left) &&
                        Near(focus.Right, expectedCopyRect.Right) &&
                        Near(focus.Top, expectedCopyRect.Top) &&
                        Near(focus.Bottom, expectedCopyRect.Bottom),
                    "synthesized Copy focus rect mismatch");
        }

        // 2. A on Copy taps (80, 25) for 3 refreshes.
        {
            InputFrame pressA;
            pressA.Hid.Buttons = Mask(Button::A);
            Require(nav.Update(CtrSingleScreenScene::FileInfo, placed, wideFactor, pressA) &&
                        pressA.Hid.TouchPressed &&
                        pressA.Hid.TouchX == 80U && pressA.Hid.TouchY == 25U,
                    "card-only Copy tap must hit (80, 25)");
            for (int i = 0; i < 2; ++i) {
                InputFrame f;
                Require(nav.Update(CtrSingleScreenScene::FileInfo, placed, wideFactor, f) &&
                            f.Hid.TouchPressed && f.Hid.TouchX == 80U && f.Hid.TouchY == 25U,
                        "card-only Copy tap must hold for 3 refreshes");
            }
            InputFrame done;
            Require(!nav.Update(CtrSingleScreenScene::FileInfo, placed, wideFactor, done),
                    "card-only Copy tap must finish after 3 refreshes");
        }

        // 3. Right moves cleanly to synthesized Erase; focus rect is symmetrical with Copy.
        {
            InputFrame right;
            right.Hid.Buttons = Mask(Button::DpadRight);
            (void)nav.Update(CtrSingleScreenScene::FileInfo, placed, wideFactor, right);
            Require(nav.FocusedTarget() == CtrDockedTouchNav::Target::FileInfoErase &&
                        nav.ActiveFocusRect().has_value(),
                    "Right in card-only FileInfo must move Copy -> Erase");
            const auto focus = *nav.ActiveFocusRect();
            Require(Near(focus.Left, expectedEraseRect.Left) &&
                        Near(focus.Right, expectedEraseRect.Right) &&
                        Near(focus.Top, expectedEraseRect.Top) &&
                        Near(focus.Bottom, expectedEraseRect.Bottom) &&
                        Near(focus.Width(), expectedCopyRect.Width()) &&
                        focus.Left > expectedCopyRect.Right,
                    "synthesized Erase focus rect must match layout and stay symmetrical with Copy");
        }

        // 4. A on Erase taps (240, 25) for 3 refreshes.
        {
            InputFrame pressA;
            pressA.Hid.Buttons = Mask(Button::A);
            Require(nav.Update(CtrSingleScreenScene::FileInfo, placed, wideFactor, pressA) &&
                        pressA.Hid.TouchPressed &&
                        pressA.Hid.TouchX == 240U && pressA.Hid.TouchY == 25U,
                    "card-only Erase tap must hit (240, 25)");
            for (int i = 0; i < 2; ++i) {
                InputFrame f;
                Require(nav.Update(CtrSingleScreenScene::FileInfo, placed, wideFactor, f) &&
                            f.Hid.TouchPressed && f.Hid.TouchX == 240U && f.Hid.TouchY == 25U,
                        "card-only Erase tap must hold for 3 refreshes");
            }
            InputFrame done;
            Require(!nav.Update(CtrSingleScreenScene::FileInfo, placed, wideFactor, done),
                    "card-only Erase tap must finish after 3 refreshes");
        }

        // 5. Down moves cleanly to Back; Up returns to Erase; B taps Back (25, 217).
        {
            InputFrame down;
            down.Hid.Buttons = Mask(Button::DpadDown);
            (void)nav.Update(CtrSingleScreenScene::FileInfo, placed, wideFactor, down);
            Require(nav.FocusedTarget() == CtrDockedTouchNav::Target::FileInfoBack,
                    "Down in card-only FileInfo must move to Back");

            InputFrame up;
            up.Hid.Buttons = Mask(Button::DpadUp);
            (void)nav.Update(CtrSingleScreenScene::FileInfo, placed, wideFactor, up);
            Require(nav.FocusedTarget() == CtrDockedTouchNav::Target::FileInfoErase,
                    "Up from Back in card-only FileInfo must return to Erase");

            InputFrame pressB;
            pressB.Hid.Buttons = Mask(Button::B);
            Require(nav.Update(CtrSingleScreenScene::FileInfo, placed, wideFactor, pressB) &&
                        pressB.Hid.TouchPressed &&
                        pressB.Hid.TouchX == 25U && pressB.Hid.TouchY == 217U,
                    "B in card-only FileInfo must tap Back (25, 217)");
        }
    }

    // Partial fallback: explicit Copy present, Erase drawn only via card fallback.
    {
        CtrDockedTouchNav nav;
        const auto partial = MakeFileInfoPlaced(/*withCopy=*/true, /*withErase=*/false,
                                                /*withBack=*/true, 1.0F);
        InputFrame idle;
        (void)nav.Update(CtrSingleScreenScene::FileInfo, partial, 1.0F, idle);
        Require(nav.FocusedTarget() == CtrDockedTouchNav::Target::FileInfoCopy,
                "partial FileInfo must default-focus explicit Copy");

        InputFrame right;
        right.Hid.Buttons = Mask(Button::DpadRight);
        (void)nav.Update(CtrSingleScreenScene::FileInfo, partial, 1.0F, right);
        Require(nav.FocusedTarget() == CtrDockedTouchNav::Target::FileInfoErase,
                "partial FileInfo Right must reach synthesized Erase");

        InputFrame pressA;
        pressA.Hid.Buttons = Mask(Button::A);
        Require(nav.Update(CtrSingleScreenScene::FileInfo, partial, 1.0F, pressA) &&
                    pressA.Hid.TouchPressed && pressA.Hid.TouchX == 240U && pressA.Hid.TouchY == 25U,
                "partial FileInfo synthesized Erase must tap (240, 25)");
    }
}

void TestPhotoAlbumNavigation() {
    gSection = "PhotoAlbumMenu navigation";
    CtrDockedTouchNav nav;
    const auto fullAlbum = MakePhotoAlbumPlaced(true, true);

    // 1. Auto-focuses Next on entry.
    {
        InputFrame idle;
        Require(!nav.Update(CtrSingleScreenScene::PhotoAlbumMenu, fullAlbum, 1.0F, idle),
                "idle frame should not tap");
        Require(nav.FocusedTarget() == CtrDockedTouchNav::Target::AlbumNext && nav.ActiveFocusRect().has_value(),
                "full photo album must auto-focus Next");
    }

    // 2. 2D navigation: Next -> Left(Prev) -> Down(Back) -> Right(Save) -> Up(Next).
    {
        InputFrame left;
        left.Hid.Buttons = Mask(Button::DpadLeft);
        (void)nav.Update(CtrSingleScreenScene::PhotoAlbumMenu, fullAlbum, 1.0F, left);
        Require(nav.FocusedTarget() == CtrDockedTouchNav::Target::AlbumPrev, "Next -> Left should go to Prev");

        InputFrame down;
        down.Hid.CirclePadY = -120;
        (void)nav.Update(CtrSingleScreenScene::PhotoAlbumMenu, fullAlbum, 1.0F, down);
        Require(nav.FocusedTarget() == CtrDockedTouchNav::Target::AlbumBack && down.Hid.CirclePadY == 0,
                "Prev -> Down should go to Back");

        InputFrame right;
        right.Hid.CirclePadX = 120;
        (void)nav.Update(CtrSingleScreenScene::PhotoAlbumMenu, fullAlbum, 1.0F, right);
        Require(nav.FocusedTarget() == CtrDockedTouchNav::Target::AlbumSave && right.Hid.CirclePadX == 0,
                "Back -> Right should go to Save");

        // A on Save taps (185, 216).
        InputFrame saveA;
        saveA.Hid.Buttons = Mask(Button::A);
        Require(nav.Update(CtrSingleScreenScene::PhotoAlbumMenu, fullAlbum, 1.0F, saveA) &&
                    saveA.Hid.TouchX == 185U && saveA.Hid.TouchY == 216U,
                "A on Save must tap (185, 216)");

        // Transition to Window (SD confirm dialog) mid-tap suspends cleanly and
        // cancels remaining synthetic taps so OK is not accidentally clicked!
        InputFrame windowInput;
        windowInput.Hid.Buttons = Mask(Button::DpadLeft) | Mask(Button::A);
        Require(!nav.Update(CtrSingleScreenScene::Window, {}, 1.0F, windowInput),
                "Window scene must suspend album nav and cancel pending synthetic tap");
        Require(!nav.ActiveFocusRect().has_value() && !windowInput.Hid.TouchPressed &&
                    (windowInput.Hid.Buttons & (Mask(Button::DpadLeft) | Mask(Button::A))) ==
                        (Mask(Button::DpadLeft) | Mask(Button::A)),
                "Window scene must leave native dialog buttons untouched");
    }

    // 3. L/R directly trigger Prev (86, 110) and Next (234, 110); B taps Back (25, 217).
    {
        InputFrame idle;
        (void)nav.Update(CtrSingleScreenScene::PhotoAlbumMenu, fullAlbum, 1.0F, idle);

        InputFrame pressL;
        pressL.Hid.Buttons = Mask(Button::L);
        Require(nav.Update(CtrSingleScreenScene::PhotoAlbumMenu, fullAlbum, 1.0F, pressL) &&
                    pressL.Hid.TouchX == 86U && pressL.Hid.TouchY == 110U &&
                    (pressL.Hid.Buttons & Mask(Button::L)) == 0U,
                "L must directly trigger Prev (86, 110) and consume L");
        for (int i = 0; i < 3; ++i) {
            InputFrame f;
            (void)nav.Update(CtrSingleScreenScene::PhotoAlbumMenu, fullAlbum, 1.0F, f);
        }

        InputFrame pressR;
        pressR.Hid.Buttons = Mask(Button::R);
        Require(nav.Update(CtrSingleScreenScene::PhotoAlbumMenu, fullAlbum, 1.0F, pressR) &&
                    pressR.Hid.TouchX == 234U && pressR.Hid.TouchY == 110U &&
                    (pressR.Hid.Buttons & Mask(Button::R)) == 0U,
                "R must directly trigger Next (234, 110) and consume R");
        for (int i = 0; i < 3; ++i) {
            InputFrame f;
            (void)nav.Update(CtrSingleScreenScene::PhotoAlbumMenu, fullAlbum, 1.0F, f);
        }

        InputFrame pressB;
        pressB.Hid.Buttons = Mask(Button::B);
        Require(nav.Update(CtrSingleScreenScene::PhotoAlbumMenu, fullAlbum, 1.0F, pressB) &&
                    pressB.Hid.TouchX == 25U && pressB.Hid.TouchY == 217U &&
                    (pressB.Hid.Buttons & Mask(Button::B)) == 0U,
                "B must tap Back (25, 217) and consume B");
    }

    // 4. Single-photo album (no Prev / Next arrows): auto-focuses Save,
    //    Left/Right navigates Save <-> Back, L/R do not inject taps.
    {
        nav.Reset();
        const auto singlePhoto = MakePhotoAlbumPlaced(false, false);
        InputFrame idle;
        (void)nav.Update(CtrSingleScreenScene::PhotoAlbumMenu, singlePhoto, 1.0F, idle);
        Require(nav.FocusedTarget() == CtrDockedTouchNav::Target::AlbumSave,
                "single-photo album must auto-focus Save");

        InputFrame pressLR;
        pressLR.Hid.Buttons = Mask(Button::L) | Mask(Button::R);
        Require(!nav.Update(CtrSingleScreenScene::PhotoAlbumMenu, singlePhoto, 1.0F, pressLR) &&
                    !pressLR.Hid.TouchPressed,
                "L/R must not tap when Prev/Next arrows are absent");

        InputFrame left;
        left.Hid.Buttons = Mask(Button::DpadLeft);
        (void)nav.Update(CtrSingleScreenScene::PhotoAlbumMenu, singlePhoto, 1.0F, left);
        Require(nav.FocusedTarget() == CtrDockedTouchNav::Target::AlbumBack,
                "single-photo Left should move Save -> Back");

        InputFrame right;
        right.Hid.Buttons = Mask(Button::DpadRight);
        (void)nav.Update(CtrSingleScreenScene::PhotoAlbumMenu, singlePhoto, 1.0F, right);
        Require(nav.FocusedTarget() == CtrDockedTouchNav::Target::AlbumSave,
                "single-photo Right should move Back -> Save");
    }
}

void TestRealTouchDismissal() {
    gSection = "Real touchscreen dismissal";
    CtrDockedTouchNav nav;

    // 1. FileSelect: real touch dismisses active focus, cancels pending tap, preserves touch coords.
    {
        const auto placed = MakeFileSelectPlaced({true, true, false}, 0);
        InputFrame left;
        left.Hid.Buttons = Mask(Button::DpadLeft);
        (void)nav.Update(CtrSingleScreenScene::FileSelect, placed, 1.0F, left);
        Require(nav.ActiveFocusRect().has_value(), "expected FileSelect focus active");

        InputFrame pressA;
        pressA.Hid.Buttons = Mask(Button::A);
        Require(nav.Update(CtrSingleScreenScene::FileSelect, placed, 1.0F, pressA),
                "expected synthetic tap on refresh 1");

        InputFrame realTouch;
        realTouch.Hid.TouchPressed = true;
        realTouch.Hid.TouchX = 160U;
        realTouch.Hid.TouchY = 100U;
        Require(!nav.Update(CtrSingleScreenScene::FileSelect, placed, 1.0F, realTouch),
                "real touch must override docked nav");
        Require(!nav.ActiveFocusRect().has_value() && realTouch.Hid.TouchPressed &&
                    realTouch.Hid.TouchX == 160U && realTouch.Hid.TouchY == 100U,
                "real touch must dismiss focus and keep physical coordinates intact");

        InputFrame afterTouch;
        Require(!nav.Update(CtrSingleScreenScene::FileSelect, placed, 1.0F, afterTouch) &&
                    !afterTouch.Hid.TouchPressed && !nav.ActiveFocusRect().has_value(),
                "cancelled synthetic tap must not resume after real touch");
    }

    // 2. PhotoAlbumMenu: real touch dismisses focus and keeps it hidden while idle
    //    until controller nav input is pressed again.
    {
        nav.Reset();
        const auto album = MakePhotoAlbumPlaced(true, true);
        InputFrame idle;
        (void)nav.Update(CtrSingleScreenScene::PhotoAlbumMenu, album, 1.0F, idle);
        Require(nav.ActiveFocusRect().has_value(), "expected PhotoAlbum focus active");

        InputFrame realTouch;
        realTouch.Hid.TouchPressed = true;
        realTouch.Hid.TouchX = 234U;
        realTouch.Hid.TouchY = 110U;
        Require(!nav.Update(CtrSingleScreenScene::PhotoAlbumMenu, album, 1.0F, realTouch),
                "real touch must dismiss PhotoAlbum focus");
        Require(!nav.ActiveFocusRect().has_value(), "focus rect must clear on real touch");

        InputFrame idleAfter;
        (void)nav.Update(CtrSingleScreenScene::PhotoAlbumMenu, album, 1.0F, idleAfter);
        Require(!nav.ActiveFocusRect().has_value(),
                "focus rect must stay dismissed after real touch while idle");

        InputFrame wakeUp;
        wakeUp.Hid.Buttons = Mask(Button::DpadLeft);
        (void)nav.Update(CtrSingleScreenScene::PhotoAlbumMenu, album, 1.0F, wakeUp);
        Require(nav.ActiveFocusRect().has_value() && (wakeUp.Hid.Buttons & Mask(Button::DpadLeft)) == 0U,
                "controller nav press should restore PhotoAlbum focus cleanly");
    }
}

} // namespace

int main() {
    TestPresentedRectMath();
    TestFileSelectNavigation();
    TestFileSelectEmptyAndCopyDestination();
    TestFileInfoNavigation();
    TestFileInfoCardOnlyFallback();
    TestPhotoAlbumNavigation();
    TestRealTouchDismissal();
    std::cout << "ctr_docked_touch_nav_tests: ok\n";
    return 0;
}
