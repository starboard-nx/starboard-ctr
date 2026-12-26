// Host test of the single-screen layout rules and placement math
// (ctr_single_screen_layout.h). Synthetic rectangles only, no game data.
//
// The rectangles are the lower-screen positions measured on the European game
// with SM3DL_SINGLE_SCREEN_DEBUG=1 (2026-11-26), rounded: in a level, paused,
// on the file select and on the world map. They are screen positions of
// interface elements, not game files.

#include "ctr_single_screen_layout.h"
#include "sm3dl_native_gui_frame_policy.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace Sm3dlNativeGame;

[[noreturn]] void Fail(std::string_view message) {
    std::cerr << "ctr_single_screen_layout_tests: " << message << '\n';
    std::exit(1);
}

void Require(bool condition, std::string_view message) {
    if (!condition) Fail(message);
}

bool Near(float a, float b, float tolerance = 0.001F) { return std::fabs(a - b) <= tolerance; }

CtrLowerScreenElement Element(float left, float top, float right, float bottom, uint8_t layer = 1) {
    CtrLowerScreenElement element;
    element.Bounds = {left, top, right, bottom};
    element.BoundsKnown = true;
    element.VertexCount = 6U;
    element.Layer = layer;
    return element;
}

CtrLowerScreenElement Layered(CtrLowerScreenElement element, uint8_t layer) {
    element.Layer = layer;
    return element;
}

CtrLowerScreenElement UnknownElement() {
    CtrLowerScreenElement element;
    element.VertexCount = 6U;
    return element;
}

const CtrLowerScreenElement kBackdrop = Element(0.0F, 0.0F, 320.0F, 240.0F);
// In a level.
const CtrLowerScreenElement kStripBackground = Element(0.0F, 0.0F, 320.0F, 43.0F);
const CtrLowerScreenElement kLevelLabel = Element(8.0F, 5.0F, 87.0F, 38.0F);
const CtrLowerScreenElement kStarMedals = Element(116.0F, 7.0F, 206.0F, 38.0F);
const CtrLowerScreenElement kLives = Element(247.0F, 7.0F, 315.0F, 38.0F);
const CtrLowerScreenElement kReserveRing = Element(83.0F, 54.0F, 237.0F, 208.0F);
const CtrLowerScreenElement kReserveCaption = Element(115.0F, 116.0F, 206.0F, 140.0F);
const CtrLowerScreenElement kCameraUpper = Element(259.0F, 137.0F, 317.0F, 195.0F);
const CtrLowerScreenElement kCameraLower = Element(211.0F, 181.0F, 269.0F, 239.0F);
// The pause panel (drawn over the in-level screen, after a backdrop of its own).
const CtrLowerScreenElement kPauseRowTop = Element(16.0F, 42.0F, 304.0F, 106.0F, 2);
const CtrLowerScreenElement kPauseRowMiddle = Element(16.0F, 104.0F, 304.0F, 168.0F, 2);
const CtrLowerScreenElement kPauseRowBottom = Element(16.0F, 166.0F, 304.0F, 230.0F, 2);
const CtrLowerScreenElement kPauseLabel = Element(132.0F, 64.0F, 191.0F, 83.0F, 2);
const CtrLowerScreenElement kPauseBracket = Element(22.0F, 44.0F, 38.0F, 60.0F, 2);
// File select.
const CtrLowerScreenElement kFileRowA = Element(36.0F, 8.0F, 324.0F, 72.0F);
const CtrLowerScreenElement kFileRowB = Element(36.0F, 72.0F, 324.0F, 136.0F);
const CtrLowerScreenElement kFileRowC = Element(36.0F, 136.0F, 324.0F, 200.0F);
const CtrLowerScreenElement kFileBackButton = Element(9.0F, 211.0F, 41.0F, 243.0F);
// World map.
// World map (measured on the European game, 2026-11-27).
const CtrLowerScreenElement kMapTabs = Element(0.0F, 0.0F, 320.0F, 40.0F);        // the tab bar's background
const CtrLowerScreenElement kMapTabBar = Element(20.0F, 11.0F, 300.0F, 41.0F);
const CtrLowerScreenElement kMapTabLine = Element(0.0F, 38.0F, 320.0F, 46.0F);
const CtrLowerScreenElement kMapSelectedTab = Element(0.0F, 0.0F, 40.0F, 40.0F);  // its coloured base
const CtrLowerScreenElement kMapTabName = Element(5.0F, 16.0F, 35.0F, 40.0F);     // the first tab's name
const CtrLowerScreenElement kMapTabGlyph = Element(286.5F, 17.7F, 302.7F, 36.6F);
const CtrLowerScreenElement kMapTabBadge = Element(21.0F, 2.0F, 37.0F, 18.0F);
const CtrLowerScreenElement kMapTabPointer = Element(5.6F, 40.0F, 34.4F, 56.8F);
const CtrLowerScreenElement kMapPanel = Element(12.0F, 58.0F, 308.0F, 206.0F);
const CtrLowerScreenElement kMapPanelFrame = Element(-4.0F, 42.0F, 324.0F, 222.0F);
const CtrLowerScreenElement kMapTrack = Element(8.0F, 127.0F, 312.0F, 165.0F);
const CtrLowerScreenElement kMapStartMarker = Element(-5.0F, 114.0F, 59.0F, 178.0F);
const CtrLowerScreenElement kMapStopMarker = Element(33.0F, 114.0F, 97.0F, 178.0F);
const CtrLowerScreenElement kMapStopLabel = Element(52.9F, 82.2F, 73.8F, 120.7F);
const CtrLowerScreenElement kMapCastleLabel = Element(277.6F, 82.2F, 310.6F, 120.7F);
const CtrLowerScreenElement kMapMarioMarker = Element(40.0F, 96.0F, 70.0F, 126.0F);
const CtrLowerScreenElement kMapMarioShadow = Element(45.0F, 104.0F, 69.0F, 128.0F);
const CtrLowerScreenElement kMapHomeLine = Element(61.0F, 220.0F, 257.0F, 237.0F);
// Upper-screen pieces (upper pixels).
constexpr CtrLowerScreenRect kUpperPauseTitle{137.0F, 105.0F, 265.0F, 135.0F};
constexpr CtrLowerScreenRect kUpperCoins{5.5F, 2.0F, 66.0F, 31.0F};
constexpr CtrLowerScreenRect kUpperTimer{315.0F, 2.0F, 397.2F, 31.0F};
constexpr CtrLowerScreenRect kUpperMapWorldLabel{9.3F, 4.8F, 87.3F, 33.1F};
constexpr CtrLowerScreenRect kUpperMapLives{340.0F, 7.1F, 394.6F, 32.3F};
constexpr CtrLowerScreenRect kUpperMapSlot{330.8F, 31.7F, 394.3F, 94.6F};
constexpr CtrLowerScreenRect kUpperMapSlotShadow{333.3F, 38.3F, 395.6F, 100.5F};
constexpr CtrLowerScreenRect kUpperMapStrip{-8.0F, 220.0F, 408.0F, 244.0F};
constexpr CtrLowerScreenRect kUpperMapMedalTotal{179.8F, 220.6F, 222.2F, 240.2F};
// With three digits (304 medals, measured in the emulator's 16:9 picture: 815
// to 1105 of 1920 pixels, centred): 64.4 wide.
constexpr CtrLowerScreenRect kUpperMapMedalTotalThreeDigits{167.8F, 220.6F, 232.2F, 240.2F};

std::vector<CtrLowerScreenElement> CourseElements() {
    return {kBackdrop, kCameraUpper,  kCameraLower,    kStripBackground, kReserveCaption,
            kReserveRing, kStarMedals, kLives,         kLevelLabel};
}

std::vector<CtrLowerScreenElement> PauseElements() {
    auto elements = CourseElements();
    elements.push_back(Layered(kBackdrop, 2));
    for (const auto& row : {kPauseRowTop, kPauseLabel, kPauseRowMiddle, kPauseRowBottom, kPauseBracket})
        elements.push_back(row);
    for (const auto& status : {kStarMedals, kLives, kLevelLabel}) elements.push_back(Layered(status, 2));
    return elements;
}

std::vector<CtrLowerScreenElement> FileSelectElements() {
    return {kBackdrop, kFileRowC, kFileRowB, kFileRowA, kFileBackButton, Layered(kBackdrop, 2)};
}

std::vector<CtrLowerScreenElement> MapElements() {
    return {kBackdrop, kMapHomeLine, kMapPanel, kMapTabs};
}

// The two-button panel (the map's pause menu, the game-over menu) and a
// message window, measured on the European game (2026-11-27).
const CtrLowerScreenElement kTwoRowTop = Element(16.0F, 57.0F, 304.0F, 121.0F, 2);
const CtrLowerScreenElement kTwoRowBottom = Element(16.0F, 119.0F, 304.0F, 183.0F, 2);
const CtrLowerScreenElement kTwoRowLabel = Element(117.0F, 79.0F, 204.0F, 98.0F, 2);
const CtrLowerScreenElement kTwoRowBracket = Element(284.0F, 100.0F, 300.0F, 116.0F, 2);
const CtrLowerScreenElement kWindowShadow = Element(-6.4F, 4.3F, 326.4F, 241.7F, 4);
const CtrLowerScreenElement kWindowFrame = Element(0.0F, 8.0F, 320.0F, 232.0F, 5);
const CtrLowerScreenElement kWindowMessage = Element(59.0F, 88.0F, 261.0F, 105.0F, 5);
const CtrLowerScreenElement kWindowButtonRight = Element(155.2F, 170.4F, 308.8F, 221.6F, 5);
const CtrLowerScreenElement kWindowButtonLeft = Element(11.2F, 170.4F, 164.8F, 221.6F, 5);

CtrLowerScreenElement InWindow(CtrLowerScreenElement element) {
    element.InWindow = true;
    return element;
}

std::vector<CtrLowerScreenElement> MapPauseElements() {
    auto elements = MapElements();
    elements.push_back(Layered(kBackdrop, 2));
    for (const auto& piece : {kTwoRowTop, kTwoRowLabel, kTwoRowBottom, kTwoRowBracket}) elements.push_back(piece);
    return elements;
}

// The pause menu with the window of its Quit entry in front.
std::vector<CtrLowerScreenElement> WindowOverPauseElements() {
    auto elements = PauseElements();
    elements.push_back(Layered(kBackdrop, 3));
    for (const auto& piece : {kWindowShadow, kWindowFrame, kWindowMessage, kWindowButtonRight, kWindowButtonLeft})
        elements.push_back(InWindow(piece));
    return elements;
}

void TestUpperPanelScale() {
    CtrUpperPanelScaleConfig cfg{};
    // Defaults change nothing.
    auto r = CtrUpperPanelScaleFor(cfg, CtrSingleScreenScene::Title, 256U, 128U, 9U, false, 60.9F, 48.7F, 342.5F,
                                   189.5F, false, false);
    Require(r.Kind == CtrUpperPanelKind::TitleLogo && r.Scale == 1.0F, "logo found, default scale 1");
    cfg.TitleLogo = 0.75F;
    cfg.Banner = 0.7F;
    cfg.IntroCounter = 0.8F;
    r = CtrUpperPanelScaleFor(cfg, CtrSingleScreenScene::Title, 256U, 16U, 13U, false, 60.5F, 218.3F, 342.1F,
                              235.9F, false, false);
    Require(r.Kind == CtrUpperPanelKind::TitleLogo && r.Scale == 0.75F, "PicDepth1 scales with the logo");
    Require(r.PivotX > 209.0F && r.PivotX < 210.0F && r.PivotY > 124.0F && r.PivotY < 125.0F,
            "logo pivot is the centre of the .bclyt logo union");
    // The same textures outside the title, and the curtain wipe (32x32), are not the logo.
    Require(CtrUpperPanelScaleFor(cfg, CtrSingleScreenScene::Course, 256U, 128U, 9U, false, 60.9F, 48.7F, 342.5F,
                                  189.5F, false, false).Kind == CtrUpperPanelKind::None,
            "logo textures in a course are left alone");
    Require(CtrUpperPanelScaleFor(cfg, CtrSingleScreenScene::Title, 32U, 32U, 13U, false, -810.0F, -16.0F,
                                  -10.0F, 256.0F, false, false).Kind == CtrUpperPanelKind::None,
            "title curtain wipe is not the logo");
    // "Game saved" window quads and shadow, "take a break" window.
    r = CtrUpperPanelScaleFor(cfg, CtrSingleScreenScene::Map, 16U, 16U, 2U, false, -11.2F, 14.4F, 200.0F, 120.0F,
                              false, false);
    Require(r.Kind == CtrUpperPanelKind::None, "one quarter of the window alone is off-centre: not a banner");
    r = CtrUpperPanelScaleFor(cfg, CtrSingleScreenScene::Map, 16U, 16U, 2U, false, -11.2F, 14.4F, 411.2F, 225.6F,
                              false, false);
    Require(r.Kind == CtrUpperPanelKind::Banner && r.Scale == 0.7F && r.PivotX == 200.0F && r.PivotY == 120.0F,
            "WindowSave frame scales around (200,120)");
    r = CtrUpperPanelScaleFor(cfg, CtrSingleScreenScene::Course, 16U, 16U, 13U, false, -19.65F, 7.84F, 419.65F,
                              240.16F, false, false);
    Require(r.Kind == CtrUpperPanelKind::Banner, "WindowSave shadow scales with the frame");
    r = CtrUpperPanelScaleFor(cfg, CtrSingleScreenScene::Course, 16U, 16U, 2U, false, 8.0F, 24.0F, 392.0F, 216.0F,
                              false, false);
    Require(r.Kind == CtrUpperPanelKind::Banner, "WindowInterval frame is a banner");
    Require(CtrUpperPanelScaleFor(cfg, CtrSingleScreenScene::Course, 256U, 512U, 8U, true, 53.7F, 95.0F, 346.3F,
                                  145.0F, true, false).Kind == CtrUpperPanelKind::Banner,
            "banner text follows a frame seen this frame");
    Require(CtrUpperPanelScaleFor(cfg, CtrSingleScreenScene::Course, 256U, 512U, 8U, true, 53.7F, 95.0F, 346.3F,
                                  145.0F, false, false).Kind == CtrUpperPanelKind::None,
            "the same text without a frame stays at 1");
    // Intro/result lives counter only while the caller says the intro is up.
    r = CtrUpperPanelScaleFor(cfg, CtrSingleScreenScene::Unknown, 32U, 256U, 0U, true, 148.0F, 105.5F, 252.0F,
                              134.5F, false, true);
    Require(r.Kind == CtrUpperPanelKind::IntroCounter && r.Scale == 0.8F, "intro counter scales");
    Require(CtrUpperPanelScaleFor(cfg, CtrSingleScreenScene::Unknown, 32U, 256U, 0U, true, 148.0F, 105.5F, 252.0F,
                                  134.5F, false, false).Kind == CtrUpperPanelKind::None,
            "counter-sized text elsewhere stays at 1");
    Require(CtrUpperPanelScaleFor(cfg, CtrSingleScreenScene::Unknown, 256U, 512U, 0U, true, 60.0F, 60.0F, 340.0F,
                                  100.0F, false, true).Kind == CtrUpperPanelKind::None,
            "the bold 'World ?-?' title of the intro keeps its size");
    cfg.TitleLogo = 0.1F;
    Require(CtrUpperPanelScaleFor(cfg, CtrSingleScreenScene::Title, 64U, 64U, 8U, false, 292.5F, 110.0F, 363.6F,
                                  181.1F, false, false).Scale == 0.5F, "scales are kept within 0.5..1");

    // ParseCtrUpperPanelScale clamping and percent parsing.
    Require(Near(ParseCtrUpperPanelScale("0.75", 1.0F), 0.75F, 1e-4F) &&
                Near(ParseCtrUpperPanelScale("80%", 1.0F), 0.80F, 1e-4F) &&
                Near(ParseCtrUpperPanelScale("0.20", 1.0F), 0.50F, 1e-4F) &&
                Near(ParseCtrUpperPanelScale("1.50", 1.0F), 1.00F, 1e-4F) &&
                Near(ParseCtrUpperPanelScale("bad", 0.75F), 0.75F, 1e-4F),
            "ParseCtrUpperPanelScale failed to parse/clamp overrides");

    // Live PlaceCtrUpperScreenElement wiring for Switch-proportioned Title logo (0.75x),
    // WipeCurtain Level Intro counters (0.80x keeping MONDE ?-? bold at 1.0x), respawn
    // CounterMarioInfo, and PlaceCtrUpperScreenModalElement bannerScale override.
    CtrUpperPanelScaleConfig liveCfg{0.75F, 0.70F, 0.80F};
    // Centered TitleLogo + ShaTitle scale to 0.75x; TxtNintendo & shrunk demo corner logo stay untouched.
    const CtrLowerScreenRect shaTitle{-34.31F, 13.28F, 411.11F, 236.0F};
    const CtrLowerScreenRect logoPiece{53.71F, 21.25F, 339.68F, 164.9F};
    const CtrLowerScreenRect tailPiece{291.21F, 109.7F, 363.56F, 181.89F};
    const CtrLowerScreenRect txtNintendo{264.43F, 215.62F, 387.75F, 233.04F};
    const CtrLowerScreenRect demoCornerLogo{253.0F, 140.0F, 393.0F, 235.0F};
    const auto pSha = PlaceCtrUpperScreenElement(CtrSingleScreenScene::Title, shaTitle, 256U, 128U,
                                                 false, false, false, 1.0F, false, 6U, &liveCfg, true);
    const auto pLogo = PlaceCtrUpperScreenElement(CtrSingleScreenScene::Title, logoPiece, 256U, 128U,
                                                  false, false, false, 1.0F, false, 6U, &liveCfg, true);
    const auto pTail = PlaceCtrUpperScreenElement(CtrSingleScreenScene::Title, tailPiece, 64U, 64U,
                                                  false, false, false, 1.0F, false, 6U, &liveCfg, true);
    const auto pCopy = PlaceCtrUpperScreenElement(CtrSingleScreenScene::Title, txtNintendo, 64U, 128U,
                                                  false, false, false, 1.0F, false, 36U, &liveCfg, true);
    const auto pDemo = PlaceCtrUpperScreenElement(CtrSingleScreenScene::Title, demoCornerLogo, 256U, 128U,
                                                  false, false, false, 1.0F, false, 6U, &liveCfg, false);
    Require(pSha.Moves && Near(pSha.Scale, 0.75F, 1e-4F) &&
                pLogo.Moves && Near(pLogo.Scale, 0.75F, 1e-4F) &&
                pTail.Moves && Near(pTail.Scale, 0.75F, 1e-4F),
            "TitleLogo pieces and ShaTitle must scale together to 0.75x when centered");
    Require(!pCopy.Moves && !pCopy.Hidden && !pDemo.Moves && !pDemo.Hidden,
            "TxtNintendo copyright and demo corner logo must stay untouched at 1.0x");

    // Boot splash (Unknown scene before "Press A" arrives) + tail-first draw order:
    // IsCtrCenteredTitleLogoTail detects the 64x64 raccoon tail drawn BEFORE the
    // 256x128 logo so it never renders unscaled as a floating second tail, and
    // CtrUpperPanelScaleFor scales TitleLogo textures in Unknown as well as Title
    // so there is zero sudden 1.0x -> 0.75x shrink snap when "Press A" appears.
    Require(IsCtrCenteredTitleLogoTail(tailPiece, 64U, 64U),
            "centered 64x64 raccoon tail must be recognized before main logo draw");
    Require(!IsCtrCenteredTitleLogoTail({295.0F, 165.0F, 335.0F, 205.0F}, 64U, 64U),
            "shrunk demo corner tail must not trigger centered TitleLogo detection");
    Require(IsCtrTitleLogoPicaTexture(64U, 64U, 4U) && IsCtrTitleLogoPicaTexture(64U, 64U, 0U) &&
                IsCtrTitleLogoPicaTexture(256U, 128U, 0U) && IsCtrTitleLogoPicaTexture(256U, 128U, 4U) &&
                IsCtrTitleLogoPicaTexture(256U, 128U, 11U) && IsCtrTitleLogoPicaTexture(256U, 64U, 4U) &&
                IsCtrTitleLogoPicaTexture(256U, 32U, 0U) && IsCtrTitleLogoPicaTexture(128U, 64U, 0U) &&
                IsCtrTitleLogoPicaTexture(256U, 16U, 11U) && IsCtrTitleLogoPicaTexture(16U, 8U, 11U) &&
                !IsCtrTitleLogoPicaTexture(64U, 128U, 11U) && !IsCtrTitleLogoPicaTexture(32U, 32U, 11U) &&
                !IsCtrTitleLogoPicaTexture(8U, 8U, 10U),
            "IsCtrTitleLogoPicaTexture matches PICA 0x08E formats for all TitleLogo pieces only");
    Require(CtrUpperPanelScaleFor(liveCfg, CtrSingleScreenScene::Unknown, 64U, 64U, 8U, false,
                                  tailPiece.Left, tailPiece.Top, tailPiece.Right, tailPiece.Bottom,
                                  false, false).Kind == CtrUpperPanelKind::TitleLogo &&
                Near(CtrUpperPanelScaleFor(liveCfg, CtrSingleScreenScene::Unknown, 256U, 128U, 9U, false,
                                           logoPiece.Left, logoPiece.Top, logoPiece.Right, logoPiece.Bottom,
                                           false, false).Scale, 0.75F, 1e-4F),
            "boot splash Unknown scene must scale TitleLogo at 0.75x from frame 1");
    Require(CtrUpperPanelScaleFor(liveCfg, CtrSingleScreenScene::Unknown, 64U, 128U, 9U, false,
                                  txtNintendo.Left, txtNintendo.Top, txtNintendo.Right, txtNintendo.Bottom,
                                  false, false).Kind == CtrUpperPanelKind::None,
            "TxtNintendo 64x128 must remain untouched during Unknown splash");

    // TitleLogo_Appear.bclan shrink animation (pan1 Title scaling 1.0 -> 0.5
    // toward bottom-right pivot (435, 260)): PicDepth5B ("3D LAND", bottom 210.3
    // at 1.0x) crosses kFileLogoUpperRegion.Bottom (214.0) on the very first
    // animation frame, and PicDepth4A/4B (tail) crosses Width < 55 / Right > 375
    // mid-shrink. EstimateCtrTitleLogoNativeScale + ComputeCtrTitleLogoScaleBlend
    // must keep every TitleLogo piece locked to the exact same Scale and TargetY
    // across the entire shrink while keeping combined on-screen scale strictly
    // monotonic (0.75 -> 0.50) with zero split and TxtNintendo untouched.
    {
        auto scaleFromPivot = [](const CtrLowerScreenRect& r, float s) {
            constexpr float kPivotX = 435.0F;
            constexpr float kPivotY = 260.0F;
            return CtrLowerScreenRect{
                kPivotX - s * (kPivotX - r.Left),
                kPivotY - s * (kPivotY - r.Top),
                kPivotX - s * (kPivotX - r.Right),
                kPivotY - s * (kPivotY - r.Bottom),
            };
        };
        const CtrLowerScreenRect staticTail{292.5F, 110.0F, 363.6F, 181.1F};
        const CtrLowerScreenRect staticDepth5A{55.5F, 22.5F, 339.9F, 164.7F};
        const CtrLowerScreenRect staticDepth5B{55.5F, 139.2F, 339.9F, 210.3F};
        const CtrLowerScreenRect staticDepth2B{59.8F, 175.2F, 341.4F, 210.4F};
        const CtrLowerScreenRect staticDepth1{59.3F, 188.0F, 340.6F, 244.6F};
        const CtrLowerScreenRect staticTm{303.1F, 117.0F, 321.7F, 128.2F};
        float prevTotalSize = 1.0F;
        for (float s : {1.00F, 0.90F, 0.80F, 0.70F, 0.60F, 0.50F}) {
            const auto rTail = scaleFromPivot(staticTail, s);
            const auto r5A = scaleFromPivot(staticDepth5A, s);
            const auto r5B = scaleFromPivot(staticDepth5B, s);
            const auto r2B = scaleFromPivot(staticDepth2B, s);
            const auto r1 = scaleFromPivot(staticDepth1, s);
            const auto rTm = scaleFromPivot(staticTm, s);
            const float estTail = EstimateCtrTitleLogoNativeScale(rTail, 64U, 64U);
            const float est5A = EstimateCtrTitleLogoNativeScale(r5A, 256U, 128U);
            const float est5B = EstimateCtrTitleLogoNativeScale(r5B, 256U, 64U);
            const float est2B = EstimateCtrTitleLogoNativeScale(r2B, 256U, 32U);
            const float est1 = EstimateCtrTitleLogoNativeScale(r1, 256U, 16U);
            const float estTm = EstimateCtrTitleLogoNativeScale(rTm, 16U, 8U);
            Require(Near(estTail, s, 0.02F) && Near(est5A, s, 0.02F) && Near(est5B, s, 0.02F) &&
                        Near(est2B, s, 0.02F) && Near(est1, s, 0.02F) && Near(estTm, s, 0.02F),
                    "EstimateCtrTitleLogoNativeScale must match pan1 Title scale for all TitleLogo pieces");
            const float blend = ComputeCtrTitleLogoScaleBlend(estTail);
            const bool active = blend > 0.001F;
            const auto pT = PlaceCtrUpperScreenElement(CtrSingleScreenScene::Title, rTail, 64U, 64U,
                                                       false, false, false, 1.0F, false, 6U, &liveCfg,
                                                       active, false, 200.0F, blend, true);
            const auto p5A = PlaceCtrUpperScreenElement(CtrSingleScreenScene::Title, r5A, 256U, 128U,
                                                        false, false, false, 1.0F, false, 6U, &liveCfg,
                                                        active, false, 200.0F, blend, true);
            const auto p5B = PlaceCtrUpperScreenElement(CtrSingleScreenScene::Title, r5B, 256U, 64U,
                                                        false, false, false, 1.0F, false, 6U, &liveCfg,
                                                        active, false, 200.0F, blend, true);
            const auto p2B = PlaceCtrUpperScreenElement(CtrSingleScreenScene::Title, r2B, 256U, 32U,
                                                        false, false, false, 1.0F, false, 6U, &liveCfg,
                                                        active, false, 200.0F, blend, true);
            const auto pCopyMid = PlaceCtrUpperScreenElement(CtrSingleScreenScene::Title, txtNintendo, 64U, 128U,
                                                             false, false, false, 1.0F, false, 36U, &liveCfg,
                                                             false, false, 200.0F, blend, false);
            Require(pT.Moves == active && p5A.Moves == active && p5B.Moves == active && p2B.Moves == active,
                    "all TitleLogo pieces must move together without mid-shrink horizontal split");
            Require(Near(pT.Scale, p5A.Scale, 1e-4F) && Near(p5A.Scale, p5B.Scale, 1e-4F) &&
                        Near(p5B.Scale, p2B.Scale, 1e-4F) && Near(p5A.TargetY, p5B.TargetY, 1e-4F),
                    "all TitleLogo pieces must share exact Scale and TargetY at every shrink frame");
            Require(!pCopyMid.Moves && !pCopyMid.Hidden,
                    "TxtNintendo must stay untouched during TitleLogo shrink");
            const float totalSize = s * (p5A.Moves ? p5A.Scale : 1.0F);
            Require(totalSize <= prevTotalSize + 1e-4F,
                    "TitleLogo combined on-screen size must shrink monotonically with zero scale pop");
            prevTotalSize = totalSize;
        }
        // Unrelated top-left 64x64 gyro icon must not match EstimateCtrTitleLogoNativeScale.
        Require(EstimateCtrTitleLogoNativeScale({12.0F, 12.0F, 68.0F, 68.0F}, 64U, 64U) == 0.0F,
                "unrelated 64x64 top-left icon must not match TitleLogo tail estimator");
    }

    // WipeCurtain Level Intro (Akokoo mockup): MONDE 2-1 stays bold 1.0x, while Lives,
    // Star Medals, and Best Time pill scale to 0.80x around the curtain's moving centre.
    const CtrLowerScreenRect introWorld{83.54F, 57.60F, 317.21F, 103.07F};
    const CtrLowerScreenRect introLives{167.67F, 104.84F, 236.38F, 136.17F};
    const CtrLowerScreenRect introMedals{145.43F, 140.01F, 255.78F, 177.60F};
    const CtrLowerScreenRect introBestTime{120.0F, 187.2F, 280.0F, 212.8F};
    const auto pWorld = PlaceCtrUpperScreenElement(CtrSingleScreenScene::Unknown, introWorld, 128U, 128U,
                                                   false, false, false, 1.0F, false, 24U, &liveCfg, false, true, 200.0F);
    const auto pLives = PlaceCtrUpperScreenElement(CtrSingleScreenScene::Unknown, introLives, 32U, 256U,
                                                   false, false, false, 1.0F, false, 12U, &liveCfg, false, true, 200.0F);
    const auto pMedals = PlaceCtrUpperScreenElement(CtrSingleScreenScene::Unknown, introMedals, 32U, 256U,
                                                    false, false, false, 1.0F, false, 18U, &liveCfg, false, true, 200.0F);
    const auto pBest = PlaceCtrUpperScreenElement(CtrSingleScreenScene::Unknown, introBestTime, 64U, 128U,
                                                  false, false, false, 1.0F, false, 36U, &liveCfg, false, true, 200.0F);
    Require(!pWorld.Moves && !pWorld.Hidden, "WipeCurtain bold MONDE/WORLD title must stay 1.0x");
    Require(pLives.Moves && Near(pLives.Scale, 0.80F, 1e-4F) &&
                pMedals.Moves && Near(pMedals.Scale, 0.80F, 1e-4F) &&
                pBest.Moves && Near(pBest.Scale, 0.80F, 1e-4F),
            "WipeCurtain lives, Star Medals, and Best Time pill must scale compactly to 0.80x");
    // Sliding curtain tracks its horizontal centre smoothly.
    const CtrLowerScreenRect slidingLives{480.0F, 104.84F, 548.0F, 136.17F};
    const auto pSlide = PlaceCtrUpperScreenElement(CtrSingleScreenScene::Unknown, slidingLives, 32U, 256U,
                                                   false, false, false, 1.0F, false, 12U, &liveCfg, false, true, 320.0F);
    Require(pSlide.Moves && Near(pSlide.AnchorX, 320.0F, 1e-3F) && Near(pSlide.Scale, 0.80F, 1e-4F),
            "sliding WipeCurtain counter must track curtain centre cleanly");
    // Respawn CounterMarioInfo (without curtain) also scales to 0.80x.
    const CtrLowerScreenRect respawnLives{148.0F, 105.5F, 252.0F, 134.5F};
    const auto pRespawn = PlaceCtrUpperScreenElement(CtrSingleScreenScene::Unknown, respawnLives, 32U, 256U,
                                                     false, false, false, 1.0F, false, 12U, &liveCfg, false, false, 200.0F);
    Require(pRespawn.Moves && Near(pRespawn.Scale, 0.80F, 1e-4F),
            "respawn CounterMarioInfo must scale to IntroCounter");
    // PlaceCtrUpperScreenModalElement honours bannerScale override when in [0.5, 1.0).
    const CtrLowerScreenRect saveFrame{-11.2F, 14.4F, 411.2F, 225.6F};
    const auto pSaveOverride = PlaceCtrUpperScreenModalElement(saveFrame, saveFrame, 16U, 16U, true, 24U, 0.72F);
    const auto pSaveDefault = PlaceCtrUpperScreenModalElement(saveFrame, saveFrame, 16U, 16U, true, 24U, 1.0F);
    Require(pSaveOverride.Moves && Near(pSaveOverride.Scale, 0.72F, 1e-4F) &&
                pSaveDefault.Moves && Near(pSaveDefault.Scale, 0.60F, 1e-4F),
            "modal bannerScale override failed");
}

void TestSceneNames() {
    for (const auto scene : {CtrSingleScreenScene::Unknown, CtrSingleScreenScene::Menu, CtrSingleScreenScene::Course,
                             CtrSingleScreenScene::Pause, CtrSingleScreenScene::Map, CtrSingleScreenScene::Dialog,
                             CtrSingleScreenScene::MapPause, CtrSingleScreenScene::TitleMenu,
                             CtrSingleScreenScene::Window, CtrSingleScreenScene::Title,
                             CtrSingleScreenScene::FileSelect, CtrSingleScreenScene::FileInfo,
                             CtrSingleScreenScene::PhotoAlbumMenu}) {
        CtrSingleScreenScene parsed = CtrSingleScreenScene::Unknown;
        Require(ParseCtrSingleScreenScene(CtrSingleScreenSceneName(scene), parsed) && parsed == scene,
                "scene name does not round-trip");
        Require(CtrSingleScreenLayoutFor(scene).Scene == scene, "layout table is not indexed by scene");
    }
    CtrSingleScreenScene parsed = CtrSingleScreenScene::Pause;
    Require(!ParseCtrSingleScreenScene("level", parsed) && parsed == CtrSingleScreenScene::Pause,
            "an unknown scene name must be rejected");
}

void TestClassification() {
    Require(ClassifyCtrSingleScreenScene({}) == CtrSingleScreenScene::Unknown, "no elements is not Unknown");
    {
        const std::vector<CtrLowerScreenElement> elements{kBackdrop, UnknownElement()};
        Require(ClassifyCtrSingleScreenScene(elements) == CtrSingleScreenScene::Unknown,
                "a backdrop and an unmeasured draw alone is not Unknown");
    }
    Require(ClassifyCtrSingleScreenScene(CourseElements()) == CtrSingleScreenScene::Course,
            "the in-level screen is not Course");
    {
        // The reserve ring and two of the three status regions are enough.
        const std::vector<CtrLowerScreenElement> elements{kBackdrop, kReserveRing, kStarMedals, kLives};
        Require(ClassifyCtrSingleScreenScene(elements) == CtrSingleScreenScene::Course,
                "the ring and two status regions are not Course");
    }
    {
        // Without the ring the status regions are not a level.
        const std::vector<CtrLowerScreenElement> elements{kBackdrop, kLevelLabel, kStarMedals, kLives};
        Require(ClassifyCtrSingleScreenScene(elements) == CtrSingleScreenScene::Unknown,
                "status regions without the reserve ring must not be Course");
    }
    {
        const std::vector<CtrLowerScreenElement> elements{kBackdrop, kLives, kReserveRing, kReserveCaption};
        Require(ClassifyCtrSingleScreenScene(elements) == CtrSingleScreenScene::Unknown,
                "the ring and one status region must not be Course");
    }
    {
        // A ring of the right size away from the reserve item's place.
        const std::vector<CtrLowerScreenElement> elements{kBackdrop, Element(0.0F, 0.0F, 154.0F, 154.0F), kStarMedals,
                                                          kLives};
        Require(ClassifyCtrSingleScreenScene(elements) == CtrSingleScreenScene::Unknown,
                "a ring away from (160, 131) was taken for the reserve item");
    }
    {
        // The strip's background spans all three regions and is in none.
        const std::vector<CtrLowerScreenElement> elements{kBackdrop, kReserveRing, kStripBackground};
        Require(ClassifyCtrSingleScreenScene(elements) == CtrSingleScreenScene::Unknown,
                "the ring and a full-width strip must not be Course");
    }
    Require(ClassifyCtrSingleScreenScene(PauseElements()) == CtrSingleScreenScene::Pause, "the pause menu is not Pause");
    {
        const std::vector<CtrLowerScreenElement> elements{kBackdrop, kReserveRing, kPauseRowTop, kPauseRowBottom};
        Require(ClassifyCtrSingleScreenScene(elements) == CtrSingleScreenScene::Pause,
                "two button rows over the ring are not Pause");
    }
    {
        const std::vector<CtrLowerScreenElement> elements{kBackdrop, kReserveRing, kStarMedals, kLives, kPauseRowMiddle};
        Require(ClassifyCtrSingleScreenScene(elements) == CtrSingleScreenScene::Course,
                "one button row over the in-level screen must stay Course");
    }
    Require(ClassifyCtrSingleScreenScene(FileSelectElements()) == CtrSingleScreenScene::FileSelect,
            "the file select is not FileSelect");
    {
        // Rows too short or too tall to be buttons.
        const std::vector<CtrLowerScreenElement> elements{kBackdrop, Element(16.0F, 42.0F, 304.0F, 82.0F),
                                                          Element(16.0F, 100.0F, 304.0F, 190.0F)};
        Require(ClassifyCtrSingleScreenScene(elements) == CtrSingleScreenScene::Unknown,
                "rows outside the button height were counted");
    }
    {
        // Narrow rows.
        const std::vector<CtrLowerScreenElement> elements{kBackdrop, Element(100.0F, 42.0F, 300.0F, 106.0F),
                                                          Element(100.0F, 104.0F, 300.0F, 168.0F)};
        Require(ClassifyCtrSingleScreenScene(elements) == CtrSingleScreenScene::Unknown,
                "rows narrower than a button were counted");
    }
    Require(ClassifyCtrSingleScreenScene(MapElements()) == CtrSingleScreenScene::Map, "the world map is not Map");
    {
        // Touch-selecting a course node on the World Map draws a temporary
        // ring-sized highlight (~154x154) over the map panel; the panel must
        // keep the scene classified as Map instead of flipping to Course.
        auto mapWithTouchRing = MapElements();
        mapWithTouchRing.push_back(kReserveRing);
        mapWithTouchRing.push_back(kStarMedals);
        mapWithTouchRing.push_back(kLives);
        Require(ClassifyCtrSingleScreenScene(mapWithTouchRing) == CtrSingleScreenScene::Map,
                "a touch highlight ring over the map panel must stay classified as Map");
    }
    {
        // The panel alone, and a panel-sized element placed too high.
        const std::vector<CtrLowerScreenElement> alone{kMapPanel};
        Require(ClassifyCtrSingleScreenScene(alone) == CtrSingleScreenScene::Map, "the map panel alone is not Map");
        const std::vector<CtrLowerScreenElement> high{kBackdrop, Element(12.0F, 0.0F, 308.0F, 148.0F)};
        Require(ClassifyCtrSingleScreenScene(high) == CtrSingleScreenScene::Unknown,
                "a panel-sized element at the top was taken for the map panel");
    }
}

void TestBackdropAndUnknown() {
    Require(IsCtrLowerScreenBackdrop(kBackdrop), "the full screen is not a backdrop");
    Require(IsCtrLowerScreenBackdrop(Element(10.0F, 8.0F, 310.0F, 232.0F)), "a nearly full screen is not a backdrop");
    Require(!IsCtrLowerScreenBackdrop(kStripBackground), "a strip is a backdrop");
    Require(!IsCtrLowerScreenBackdrop(kReserveRing), "the reserve ring is a backdrop");
    Require(!IsCtrLowerScreenBackdrop(kMapPanel), "the map panel is a backdrop");
    Require(!IsCtrLowerScreenBackdrop(UnknownElement()), "an unmeasured draw is a backdrop");
    for (const auto scene : {CtrSingleScreenScene::Unknown, CtrSingleScreenScene::Menu, CtrSingleScreenScene::Course,
                             CtrSingleScreenScene::Pause, CtrSingleScreenScene::Map}) {
        Require(PlaceCtrLowerScreenElement(scene, kBackdrop).Hidden, "the backdrop is not hidden");
        Require(PlaceCtrLowerScreenElement(scene, Layered(kBackdrop, 2)).Hidden, "a second backdrop is not hidden");
        Require(PlaceCtrLowerScreenElement(scene, UnknownElement()).Hidden, "an unmeasured draw is not hidden");
        Require(FindCtrSingleScreenRegionRule(scene, kBackdrop) == nullptr, "the backdrop matched a region");
    }
    // A lower screen with no known signature (the title's controls guide,
    // transitions) draws nothing on the upper image.
    for (const auto& element : {kFileRowA, kMapPanel, kReserveRing, kStarMedals, kPauseRowTop}) {
        Require(PlaceCtrLowerScreenElement(CtrSingleScreenScene::Unknown, element).Hidden,
                "an element of an unrecognized screen is drawn");
    }
}

// The fade of the lower screen after a file is chosen (measured): a copy of
// the frame, then a white layer. Off by default: hidden like any element of
// an unrecognized screen; on: placed over the upper picture.
// Fade layers measured on Linux (2026-11-30): the title's layer after A and a
// level's start (rectangle (0,0)-(320,240), 8x8, white, alpha rising or
// falling); the wipe curtain's layers (32x32, x from -850) and the world map's
// 8x64 layer are not fade layers.
void TestFadeLayer() {
    const auto layer = [](float left, float right, uint16_t width, uint16_t height, std::array<float, 4> color) {
        CtrLowerScreenElement element = Element(left, 0.0F, right, 240.0F);
        element.TextureWidth = width;
        element.TextureHeight = height;
        element.Color = color;
        element.ColorKnown = true;
        return element;
    };
    Require(IsCtrLowerScreenFadeLayer(layer(0.0F, 320.0F, 8U, 8U, {1.0F, 1.0F, 1.0F, 0.494F})),
            "the title's white layer after A is not a fade layer");
    Require(IsCtrLowerScreenFadeLayer(layer(0.0F, 320.0F, 8U, 8U, {0.0F, 0.0F, 0.0F, 1.0F})),
            "a black layer over the whole lower screen is not a fade layer");
    Require(!IsCtrLowerScreenFadeLayer(layer(-850.0F, 0.0F, 32U, 32U, {1.0F, 1.0F, 1.0F, 1.0F})),
            "the wipe curtain is a fade layer");
    Require(!IsCtrLowerScreenFadeLayer(layer(0.0F, 320.0F, 8U, 64U, {1.0F, 1.0F, 1.0F, 1.0F})),
            "the world map's 8x64 layer is a fade layer");
    Require(!IsCtrLowerScreenFadeLayer(layer(0.0F, 320.0F, 8U, 8U, {0.4F, 0.6F, 1.0F, 0.5F})),
            "a coloured layer is a fade layer");
    auto unknown = layer(0.0F, 320.0F, 8U, 8U, {1.0F, 1.0F, 1.0F, 1.0F});
    unknown.ColorKnown = false;
    Require(!IsCtrLowerScreenFadeLayer(unknown), "a layer of unknown colour is a fade layer");
    Require(!IsCtrLowerScreenFadeLayer(layer(0.0F, 320.0F, 8U, 8U, {1.0F, 1.0F, 1.0F, std::numeric_limits<float>::quiet_NaN()})),
            "a layer with a NaN alpha is a fade layer");
}

void TestFadeCapture() {
    auto capture = Element(-80.0F, 0.0F, 400.0F, 240.0F);
    capture.TextureWidth = 256U;
    capture.TextureHeight = 512U;
    capture.VertexCount = 6U;
    auto white = Element(0.0F, 0.0F, 320.0F, 240.0F, 2);
    white.TextureWidth = 8U;
    white.TextureHeight = 64U;
    white.VertexCount = 6U;
    white.AfterDimOverlay = true;
    white.AfterFrameCapture = true;
    Require(IsCtrLowerScreenFrameCapture(capture), "the frame copy is not recognized");
    auto other = capture;
    other.TextureWidth = 8U;
    other.TextureHeight = 8U;
    Require(!IsCtrLowerScreenFrameCapture(other), "a dark layer is taken for the frame copy");
    Require(!CtrSingleScreenFadeCapture(), "fade capture is on by default");
    Require(PlaceCtrLowerScreenElement(CtrSingleScreenScene::Unknown, capture).Hidden &&
                PlaceCtrLowerScreenElement(CtrSingleScreenScene::Unknown, white).Hidden,
            "the fade is drawn with the switch off");
    SetCtrSingleScreenFadeCapture(true);
    const auto copy = PlaceCtrLowerScreenElement(CtrSingleScreenScene::Unknown, capture);
    const auto layer = PlaceCtrLowerScreenElement(CtrSingleScreenScene::Unknown, white);
    // The first picture of the fade still has the previous screen's scene.
    const auto dialogCopy = PlaceCtrLowerScreenElement(CtrSingleScreenScene::Dialog, capture);
    // A copy drawn over the screen's own pieces (the frames of the choice).
    const auto lateCopy = PlaceCtrLowerScreenElement(CtrSingleScreenScene::FileSelect, Layered(capture, 3));
    auto plainLayer = white;
    plainLayer.AfterFrameCapture = false;
    const auto unrelatedLayer = PlaceCtrLowerScreenElement(CtrSingleScreenScene::Unknown, plainLayer);
    SetCtrSingleScreenFadeCapture(false);
    Require(!copy.Hidden && copy.Scale == 1.0F && copy.AnchorX == -80.0F && copy.TargetX == 0.0F,
            "the frame copy is not placed pixel for pixel over the upper picture");
    Require(!layer.Hidden && std::fabs(layer.Scale - 1.25F) < 1e-6F && layer.AnchorX == 0.0F,
            "the fade layer does not cover the upper picture");
    Require(!dialogCopy.Hidden && dialogCopy.AnchorX == -80.0F,
            "the frame copy is not placed in the first picture of the fade");
    Require(!lateCopy.Hidden && lateCopy.WideStretch,
            "a frame copy drawn over the screen's pieces is not placed (stretched)");
    Require(unrelatedLayer.Hidden, "a full-screen layer without a frame copy is placed");
}

// The stored item's 3D model is placed with the item box of the level's
// layout and nowhere else (2026-11-29: it was drawn at the lower screen's full
// size over the picture).
void TestReserveItemPlacement() {
    const auto* course = CtrSingleScreenReserveItemPlacement(CtrSingleScreenScene::Course);
    Require(course != nullptr && !course->Hidden && course->Scale < 0.35F && course->WideSide < 0.0F,
            "the level has no compact item-box placement on the bottom-left");
    const auto* ring = FindCtrSingleScreenRegionRule(CtrSingleScreenScene::Course, Element(83.2F, 54.2F, 236.8F, 207.8F));
    Require(ring != nullptr && ring->Name == "reserve_item" && &ring->Placement == course,
            "the item model and the ring are not placed alike");
    for (const auto scene : {CtrSingleScreenScene::Pause, CtrSingleScreenScene::Map, CtrSingleScreenScene::Title,
                             CtrSingleScreenScene::FileSelect, CtrSingleScreenScene::Unknown}) {
        Require(CtrSingleScreenReserveItemPlacement(scene) == nullptr,
                "a scene without an item box places the item model");
    }
}

void TestMenuOverlay() {
    for (const auto& element : FileSelectElements()) {
        if (IsCtrLowerScreenBackdrop(element)) continue;
        const auto placement = PlaceCtrLowerScreenElement(CtrSingleScreenScene::Menu, element);
        Require(!placement.Hidden, "a file select element is hidden");
        const auto viewport = CtrSingleScreenViewportFor(placement);
        Require(viewport.HalfWidth == 120.0F && viewport.HalfHeight == 160.0F && viewport.CornerX == 0 &&
                    viewport.CornerY == 40 && viewport.Scale == 1.0F,
                "the overlay viewport is not the lower pass moved 40 target lines");
        const auto center = CtrLowerToUpper(viewport, CtrScreenPoint{160.0F, 120.0F});
        Require(Near(center.X, 200.0F) && Near(center.Y, 120.0F), "the overlay is not centred");
        const auto topLeft = CtrLowerToUpper(viewport, CtrScreenPoint{0.0F, 0.0F});
        const auto bottomRight = CtrLowerToUpper(viewport, CtrScreenPoint{320.0F, 240.0F});
        Require(Near(topLeft.X, 40.0F) && Near(topLeft.Y, 0.0F) && Near(bottomRight.X, 360.0F) &&
                    Near(bottomRight.Y, 240.0F),
                "the overlay does not span x 40-360 of the upper screen");
    }
}

std::string_view RuleName(CtrSingleScreenScene scene, const CtrLowerScreenElement& element) {
    const auto* rule = FindCtrSingleScreenRegionRule(scene, element);
    return rule != nullptr ? rule->Name : std::string_view{};
}

CtrLowerScreenRect UpperRect(CtrSingleScreenScene scene, const CtrLowerScreenElement& element) {
    const auto placement = PlaceCtrLowerScreenElement(scene, element);
    Require(!placement.Hidden, "element is hidden");
    return CtrLowerToUpper(CtrSingleScreenViewportFor(placement), element.Bounds);
}

// Where a piece of the upper screen lands under the scene's rule for it.
CtrLowerScreenRect MovedUpperRect(CtrSingleScreenScene scene, const CtrLowerScreenRect& piece) {
    const auto placement = PlaceCtrUpperScreenElement(scene, piece);
    Require(placement.Moves, "upper piece does not move");
    const auto viewport = CtrUpperScreenViewportFor(placement);
    const auto topLeft = CtrUpperToMovedUpper(viewport, {piece.Left, piece.Top});
    const auto bottomRight = CtrUpperToMovedUpper(viewport, {piece.Right, piece.Bottom});
    return {topLeft.X, topLeft.Y, bottomRight.X, bottomRight.Y};
}

void TestCourseLayout() {
    const auto scene = CtrSingleScreenScene::Course;
    Require(RuleName(scene, kStarMedals) == "star_medals", "Star Medals rule");
    Require(RuleName(scene, kLives) == "lives", "lives rule");
    Require(RuleName(scene, kLevelLabel) == "level_label", "level label rule");
    Require(RuleName(scene, kReserveRing) == "reserve_item", "reserve item rule");
    Require(PlaceCtrLowerScreenElement(scene, kReserveCaption).Hidden, "the reserve box's touch caption is not hidden");
    // Hidden: the camera buttons, the strip's own background, an element
    // across two regions.
    Require(PlaceCtrLowerScreenElement(scene, kCameraUpper).Hidden, "upper camera button is not hidden");
    Require(PlaceCtrLowerScreenElement(scene, kCameraLower).Hidden, "lower camera button is not hidden");
    Require(PlaceCtrLowerScreenElement(scene, kStripBackground).Hidden, "strip background is not hidden");
    Require(PlaceCtrLowerScreenElement(scene, Element(60.0F, 6.0F, 160.0F, 38.0F)).Hidden,
            "an element across two regions is not hidden");

    // 3D World-style compact HUD layout:
    //   top-left    vertical stack flush left: Lives -> Coins -> 3 Star Medals
    //   top-right   Timer only (compact)
    //   bottom-left compact reserve item ring
    // Level label ("W1-2") is hidden during gameplay and shown on Pause instead.
    Require(PlaceCtrLowerScreenElement(scene, kLevelLabel).Hidden,
            "the level label must be hidden during course gameplay");
    const auto medals = UpperRect(scene, kStarMedals);
    const auto lives = UpperRect(scene, kLives);
    const auto coinsPlacement = PlaceCtrUpperScreenElement(scene, kUpperCoins, 32U, 256U);
    const auto timerPlacement = PlaceCtrUpperScreenElement(scene, kUpperTimer, 32U, 256U);
    Require(coinsPlacement.Moves && coinsPlacement.Scale < 0.8F && coinsPlacement.WideSide < 0.0F,
            "Coins counter does not move/scale to the left edge");
    // Individual Coin glyphs across all 4 PictureFont20 sheets (resting y=2..31
    // and Flash animation y=6..35, Left=5.5, 20, 36, 52) must all relocate
    // identically to Row 2 alongside the Coin icon.
    for (const auto& piece : {CtrLowerScreenRect{5.5F, 2.0F, 29.5F, 31.0F},
                              CtrLowerScreenRect{20.0F, 2.0F, 36.0F, 31.0F},
                              CtrLowerScreenRect{36.0F, 2.0F, 66.0F, 31.0F},
                              CtrLowerScreenRect{52.0F, 2.0F, 84.0F, 31.0F},
                              CtrLowerScreenRect{5.5F, 6.0F, 29.5F, 35.0F},
                              CtrLowerScreenRect{20.0F, 6.0F, 36.0F, 35.0F},
                              CtrLowerScreenRect{36.0F, 6.0F, 66.0F, 35.0F},
                              CtrLowerScreenRect{52.0F, 6.0F, 84.0F, 35.0F}}) {
        const auto p = PlaceCtrUpperScreenElement(scene, piece, 32U, 256U);
        Require(p.Moves && Near(p.Scale, coinsPlacement.Scale, 1e-4F) &&
                    Near(p.AnchorX, coinsPlacement.AnchorX, 1e-4F) &&
                    Near(p.AnchorY, coinsPlacement.AnchorY, 1e-4F) &&
                    Near(p.TargetX, coinsPlacement.TargetX, 1e-4F) &&
                    Near(p.TargetY, coinsPlacement.TargetY, 1e-4F) &&
                    Near(p.WideSide, coinsPlacement.WideSide, 1e-4F),
                "Separate Coin digit or glyph draw failed to relocate to Row 2 with Coin icon");
        const auto hidden = PlaceCtrUpperScreenElement(scene, piece, 32U, 256U, false, false, false, 1.0F, true);
        Require(hidden.Hidden && !hidden.Moves, "Separate Coin digit draw was not hidden by HideHud");
    }
    // GameCountUp popups (exiting clock bonus at x<=0 and Star Medal coin
    // popup at y=32..55) must NOT match CounterCoin bounds.
    Require(!PlaceCtrUpperScreenElement(scene, CtrLowerScreenRect{-10.0F, 8.0F, 42.0F, 28.0F}, 32U, 256U).Moves &&
                !PlaceCtrUpperScreenElement(scene, CtrLowerScreenRect{22.0F, 32.0F, 77.0F, 55.0F}, 32U, 256U).Moves,
            "GameCountUp popup draw was falsely relocated as CounterCoin");
    {
        CtrLowerScreenElement faceIcon{};
        faceIcon.Bounds = {220.0F, 6.5F, 248.0F, 35.5F};
        faceIcon.BoundsKnown = true;
        CtrLowerScreenElement crossGlyph{};
        crossGlyph.Bounds = {244.0F, 6.5F, 272.0F, 35.5F};
        crossGlyph.BoundsKnown = true;
        CtrLowerScreenElement digits{};
        digits.Bounds = {268.0F, 6.5F, 310.0F, 35.5F};
        digits.BoundsKnown = true;
        Require(!IsCtrCourseLivesValueElement(faceIcon, 220.0F) &&
                    IsCtrCourseLivesValueElement(crossGlyph, 220.0F) &&
                    IsCtrCourseLivesValueElement(digits, 220.0F),
                "IsCtrCourseLivesValueElement failed to separate primary face icon from value glyphs");
    }
    Require(timerPlacement.Moves && timerPlacement.Scale < 0.85F && timerPlacement.WideSide > 0.0F,
            "Timer counter does not move/scale to the right edge");
    const auto coins = MovedUpperRect(scene, kUpperCoins);
    const auto timer = MovedUpperRect(scene, kUpperTimer);
    Require(lives.Top >= 0.0F && lives.Bottom <= 32.0F && lives.Left >= 12.0F && lives.Right <= 86.0F,
            "lives are not on Row 1 top-left");
    Require(coins.Top >= lives.Bottom - 2.0F && coins.Bottom <= 49.0F && Near(coins.Left, 17.45F, 2.0F),
            "Coins are not on Row 2 aligned beneath lives");
    Require(timer.Top >= 0.0F && timer.Bottom <= 32.0F && Near(timer.Right, 384.0F, 2.5F),
            "Timer is not compact at top-right");
    Require(medals.Top >= timer.Bottom - 1.0F && medals.Bottom <= 50.0F && Near(medals.Right, 384.0F, 2.5F),
            "Star Medals are not on Row 2 flush-right beneath Timer");
    Require(Near(medals.Height(), coins.Height(), 2.0F),
            "Star Medals and Coins should share a symmetrical Row 2 optical height");
    Require(medals.Width() < kStarMedals.Bounds.Width() && lives.Width() < kLives.Bounds.Width(),
            "the status elements were not made smaller");
    // Widescreen (16:9) edge anchoring: Coins icon centre (x=17.5) aligns directly
    // underneath Mario's head icon centre (+14.5 px from Lives left at x=16), and
    // Timer hugs true right safe margin (400*f - 16).
    {
        const float f = 16.0F / 15.0F;
        const auto wideCoinsVp = CtrUpperScreenViewportFor(coinsPlacement, f);
        const float coinIconNdcY = 1.0F - 17.5F / 200.0F;
        const float coinIconTargetY = f * static_cast<float>(wideCoinsVp.CornerY) +
                                      coinsPlacement.Scale * 200.0F * coinIconNdcY +
                                      f * coinsPlacement.Scale * 200.0F;
        const float coinIconPresentedX = 400.0F * f - coinIconTargetY;
        const float expectedLivesIconX = 16.0F + 14.5F * 0.58F;
        Require(Near(coinIconPresentedX, expectedLivesIconX, 0.75F),
                "Coins icon centre does not align beneath Mario head icon in 16:9 widescreen");
        const auto wideTimerVp = CtrUpperScreenViewportFor(timerPlacement, f);
        const float timerNdcY = 1.0F - kUpperTimer.Right / 200.0F;
        const float timerTargetY = f * static_cast<float>(wideTimerVp.CornerY) +
                                   timerPlacement.Scale * 200.0F * timerNdcY + f * timerPlacement.Scale * 200.0F;
        const float timerPresentedRight = 400.0F * f - timerTargetY;
        Require(Near(400.0F * f - timerPresentedRight, 16.0F, 1.5F),
                "Timer does not stay anchored to the right edge in 16:9 widescreen");
    }
    const auto reserve = UpperRect(scene, kReserveRing);
    Require(reserve.Height() <= 38.0F && reserve.Left >= 12.0F && reserve.Right <= 58.0F &&
                reserve.Bottom <= 232.0F && reserve.Top >= 186.0F,
            "the reserve item box is not sleek and compact in the bottom-left corner");

    // Telescope / Cannon Scope overlay detection and GuideGyro suppression.
    const CtrLowerScreenRect telescopeMask{-6.0F, -33.0F, 306.0F, 274.0F};
    Require(IsCtrUpperScreenScopeOverlay(telescopeMask, 64U, 64U),
            "Telescope PicFilterL/R 64x64 mask was not detected");
    Require(!IsCtrUpperScreenScopeOverlay(CtrLowerScreenRect{12.0F, 12.0F, 68.0F, 68.0F}, 64U, 64U),
            "small 64x64 icon must not trigger fullscreen scope detection");
    Require(PlaceCtrUpperScreenElement(scene, CtrLowerScreenRect{12.0F, 12.0F, 68.0F, 68.0F}, 64U, 64U, false, true)
                .Hidden,
            "GuideGyro 3DS icon was not hidden while scope is active");
    Require(PlaceCtrUpperScreenElement(scene, CtrLowerScreenRect{12.0F, -66.0F, 68.0F, -10.0F}, 64U, 64U, false, false)
                .Hidden,
            "GuideGyro 3DS icon was not hidden during slide-in animation");
    Require(PlaceCtrUpperScreenElement(scene, CtrLowerScreenRect{32.0F, 0.0F, 48.0F, 16.0F}, 8U, 16U, false, true)
                .Hidden,
            "GuideGyro arrow was not hidden while scope is active");
    Require(!PlaceCtrUpperScreenElement(scene, kUpperCoins, 32U, 256U, false, true).Moves,
            "Coins rule should not trigger while scope overlay is active");
    Require(PlaceCtrUpperScreenElement(scene, kUpperTimer, 32U, 256U, false, true).Moves,
            "Timer must stay compact during Cannon Scope instead of popping to native 1.0x");
    // Telescope [L] Zoom Out and Zoom In [R] bottom prompts stay at native 1.0x
    // without independent scaling/shifting so icon and text remain pixel-locked.
    {
        const auto leftIcon =
            PlaceCtrUpperScreenElement(scene, CtrLowerScreenRect{2.0F, 207.0F, 34.0F, 239.0F}, 32U, 32U, false, true);
        const auto leftText =
            PlaceCtrUpperScreenElement(scene, CtrLowerScreenRect{32.0F, 214.0F, 172.0F, 232.0F}, 128U, 128U, false, true);
        const auto rightIcon =
            PlaceCtrUpperScreenElement(scene, CtrLowerScreenRect{366.0F, 207.0F, 398.0F, 239.0F}, 32U, 32U, false, true);
        const auto rightText =
            PlaceCtrUpperScreenElement(scene, CtrLowerScreenRect{228.0F, 214.0F, 368.0F, 232.0F}, 128U, 128U, false, true);
        Require(!leftIcon.Moves && !leftIcon.Hidden && !leftText.Moves && !leftText.Hidden &&
                    !rightIcon.Moves && !rightIcon.Hidden && !rightText.Moves && !rightText.Hidden,
                "Telescope L/R zoom prompts must remain natively aligned without per-piece scaling");
    }
    // CounterTimeLimit_Appear scales to 1.3x (~x 286..405, y -2..42): must stay compact in top-right,
    // while ResultWait centres Timer around x 151..235, y 90..119 and must NOT move.
    Require(PlaceCtrUpperScreenElement(scene, CtrLowerScreenRect{286.0F, -2.0F, 405.0F, 42.0F}, 32U, 256U, false, false)
                .Moves,
            "Timer 1.3x Appear pulse was missed by kCourseTimerUpperRegion");
    Require(!PlaceCtrUpperScreenElement(scene, CtrLowerScreenRect{151.0F, 90.0F, 235.0F, 119.0F}, 32U, 256U, false, false)
                 .Moves,
            "Centred ResultWait Timer should not be relocated");

    // The reserve item's touch point belongs to the reserve item.
    const auto touch = CtrCourseReserveItemTouchPoint();
    Require(touch.X == 160.0F && touch.Y == 131.0F, "the reserve item touch point is not (160, 131)");
    const auto* ringRule = FindCtrSingleScreenRegionRule(scene, kReserveRing);
    Require(ringRule != nullptr && ringRule->Region.Contains(CtrLowerScreenRect{touch.X, touch.Y, touch.X, touch.Y}, 0.0F),
            "the reserve item touch point is outside the reserve item region");
    Require(reserve.Contains(CtrLowerToUpper(CtrSingleScreenViewportFor(ringRule->Placement), kReserveRing.Bounds), 0.5F),
            "the reserve item box is not where its rule puts it");
}

void TestPauseLayout() {
    const auto scene = CtrSingleScreenScene::Pause;
    // The panel: elements drawn after the panel's own backdrop.
    for (const auto& element : {kPauseRowTop, kPauseRowMiddle, kPauseRowBottom, kPauseLabel, kPauseBracket}) {
        Require(RuleName(scene, element) == "pause_panel", "a pause panel element is not on the panel rule");
    }
    // The in-level screen underneath (layer 1): hidden, also where it lies
    // inside the panel's region.
    for (const auto& element : {kReserveRing, kReserveCaption, kCameraUpper, kCameraLower, kStripBackground}) {
        Require(PlaceCtrLowerScreenElement(scene, element).Hidden, "the in-level screen shows through the pause panel");
    }
    Require(PlaceCtrLowerScreenElement(scene, Layered(kPauseRowTop, 1)).Hidden,
            "a row under the panel's backdrop took the panel rule");
    // The status elements keep their in-level places, before and after the
    // panel's backdrop.
    for (const uint8_t layer : {uint8_t{1}, uint8_t{2}}) {
        Require(RuleName(scene, Layered(kStarMedals, layer)) == "star_medals", "Star Medals lost their rule in pause");
        Require(RuleName(scene, Layered(kLives, layer)) == "lives", "lives lost their rule in pause");
        Require(RuleName(scene, Layered(kLevelLabel, layer)) == "level_label", "the level label lost its rule in pause");
        const auto course = UpperRect(CtrSingleScreenScene::Course, kStarMedals);
        const auto pause = UpperRect(scene, Layered(kStarMedals, layer));
        Require(Near(course.Left, pause.Left) && Near(course.Top, pause.Top), "Star Medals move when pausing");
        const auto pauseLabel = UpperRect(scene, Layered(kLevelLabel, layer));
        Require(Near(pauseLabel.CenterX(), 200.0F, 4.0F) && pauseLabel.Bottom <= 32.0F,
                "level label is not centred at the top of the pause screen");
    }
    // The upper screen's PAUSE title scales cleanly (0.68) and moves above the
    // separated button stack; Coins and Timer keep their compact Course positions.
    Require(CtrSingleScreenSceneMovesUpperElements(scene), "the pause scene does not look at upper pieces");
    const auto titlePlacement = PlaceCtrUpperScreenElement(scene, kUpperPauseTitle);
    Require(titlePlacement.Moves && Near(titlePlacement.Scale, 0.68F, 0.01F),
            "the PAUSE title did not scale down cleanly");
    const auto pauseCoins = PlaceCtrUpperScreenElement(scene, kUpperCoins);
    const auto pauseTimer = PlaceCtrUpperScreenElement(scene, kUpperTimer);
    const auto courseCoins = PlaceCtrUpperScreenElement(CtrSingleScreenScene::Course, kUpperCoins);
    const auto courseTimer = PlaceCtrUpperScreenElement(CtrSingleScreenScene::Course, kUpperTimer);
    Require(pauseCoins.Moves && Near(pauseCoins.TargetY, courseCoins.TargetY) &&
                pauseTimer.Moves && Near(pauseTimer.TargetY, courseTimer.TargetY),
            "Coins or Timer jump when opening the pause menu");
    Require(!PlaceCtrUpperScreenElement(CtrSingleScreenScene::Course, kUpperPauseTitle).Moves,
            "a piece in the middle of the screen moves in a level");
    Require(!PlaceCtrUpperScreenElement(scene, CtrLowerScreenRect{}).Moves, "a piece without bounds moves");
    // A confirmation window or dialog over Pause / MapPause hides the PAUSE
    // header so it cannot bleed through while the modal fades in or out.
    const auto pauseCovered = PlaceCtrUpperScreenElement(scene, kUpperPauseTitle, 0U, 0U, true);
    Require(pauseCovered.Hidden && !pauseCovered.Moves,
            "the PAUSE title stays visible behind a confirmation window");
    const auto mapPauseCovered =
        PlaceCtrUpperScreenElement(CtrSingleScreenScene::MapPause, kUpperPauseTitle, 0U, 0U, true);
    Require(mapPauseCovered.Hidden && !mapPauseCovered.Moves,
            "the map PAUSE title stays visible behind a confirmation window");
    Require(!PlaceCtrUpperScreenElement(scene, kUpperCoins, 0U, 0U, true).Hidden &&
                !PlaceCtrUpperScreenElement(scene, kUpperTimer, 0U, 0U, true).Hidden,
            "a confirmation window hides the top-edge HUD");
    const auto title = MovedUpperRect(scene, kUpperPauseTitle);
    Require(Near(title.CenterX(), kUpperPauseTitle.CenterX(), 1.0F) && title.Width() < kUpperPauseTitle.Width() &&
                title.Top < kUpperPauseTitle.Top - 30.0F,
            "the PAUSE title did not scale and move cleanly up");
    // The buttons: smaller, centred, cleanly separated under the moved title;
    // title and buttons together are centred in the picture, clear of the HUD.
    const auto top = UpperRect(scene, kPauseRowTop);
    const auto middle = UpperRect(scene, kPauseRowMiddle);
    const auto bottom = UpperRect(scene, kPauseRowBottom);
    Require(top.Width() < kPauseRowTop.Bounds.Width(), "the pause buttons were not made smaller");
    Require(Near(top.CenterX(), 200.0F, 1.0F), "the pause buttons are not centred");
    Require(top.Top >= title.Bottom + 4.0F && top.Top <= title.Bottom + 16.0F,
            "the pause buttons are not cleanly spaced under the PAUSE title");
    Require(title.Top >= kUpperCoins.Bottom + 8.0F, "the PAUSE title reaches the HUD");
    Require(bottom.Bottom <= kCtrUpperScreenHeight - 30.0F, "the last pause button is at the bottom edge");
    Require(Near((title.Top + bottom.Bottom) * 0.5F, kCtrUpperScreenHeight * 0.5F, 5.0F),
            "the pause title and buttons are not centred as a group");
    Require(top.Bottom + 2.0F < middle.Top && middle.Bottom + 2.0F < bottom.Top,
            "the pause buttons do not have clean air gaps between rows");
}

void TestMapLayout() {
    const auto scene = CtrSingleScreenScene::Map;
    // The card's own chrome is dropped: the panel and its frame, the bar the
    // tabs sit on, the pointer from the selected tab, the HOME line.
    for (const auto& element : {kMapHomeLine, kMapPanel, kMapPanelFrame, kMapTabs, kMapTabBar, kMapTabLine}) {
        Require(PlaceCtrLowerScreenElement(scene, element).Hidden, "a piece of the map card's frame is shown");
    }
    Require(RuleName(scene, kMapTabs) == "map_tab_bar", "the tab bar is hidden by the wrong rule");
    // The selected tab's arrow (and its shadow): just above the strip,
    // pointing down at the tab, in the tab's column.
    {
        Require(RuleName(scene, kMapTabPointer) == "map_tab_pointer", "the tab arrow is not on its rule");
        const auto arrow = UpperRect(scene, kMapTabPointer);
        const auto tab = UpperRect(scene, kMapTabName);
        Require(arrow.Bottom <= 220.0F + 0.6F && arrow.Bottom >= 219.0F && arrow.Top >= 210.0F,
                "the tab arrow is not just above the strip");
        const float arrowMiddle = (arrow.Left + arrow.Right) * 0.5F;
        Require(arrowMiddle > tab.Left && arrowMiddle < tab.Right, "the tab arrow is not over its tab");
        // While a new map's tab bar slides down into place, the arrow (two
        // 16x16-texture quads) passes through the tabs' rows and starts above
        // the lower screen: it keeps the arrow's rule, 30 lower pixels higher
        // = 13.5 upper pixels higher, still above the names.
        for (const float shift : {30.0F, 50.0F}) {
            CtrLowerScreenElement sliding = kMapTabPointer;
            sliding.TextureWidth = 16U;
            sliding.TextureHeight = 16U;
            sliding.Bounds.Top -= shift;
            sliding.Bounds.Bottom -= shift;
            Require(RuleName(scene, sliding) == "map_tab_pointer", "the sliding tab arrow is not on the arrow's rule");
            const auto moved = UpperRect(scene, sliding);
            Require(Near(moved.Bottom, arrow.Bottom - shift * 0.45F, 0.6F), "the sliding tab arrow is not where its rule puts it");
        }
        // The wide tab bar background (PicBase 320x40, PicLine 280x30) stays
        // hidden even with a 16x16 texture, while batched 16x16 world
        // completion stars (PicMedalW1..W8, 296x16 at y=2..18) stay visible on
        // the map_tabs rule!
        CtrLowerScreenElement bar = Element(0.0F, 0.0F, 320.0F, 40.0F);
        bar.TextureWidth = 16U;
        bar.TextureHeight = 16U;
        Require(RuleName(scene, bar) == "map_tab_bar", "the tab bar was taken for the arrow");
        CtrLowerScreenElement slidingShadow = Element(0.0F, 10.0F, 320.0F, 18.0F);
        slidingShadow.TextureWidth = 32U;
        slidingShadow.TextureHeight = 8U;
        Require(RuleName(scene, slidingShadow) == "map_tab_bar" &&
                    PlaceCtrLowerScreenElement(scene, slidingShadow).Hidden,
                "sliding ShaBase tab-bar shadow must remain hidden by map_tab_bar");
        CtrLowerScreenElement worldStars = Element(21.0F, 2.0F, 317.0F, 18.0F);
        worldStars.TextureWidth = 16U;
        worldStars.TextureHeight = 16U;
        Require(RuleName(scene, worldStars) == "map_tabs" && !PlaceCtrLowerScreenElement(scene, worldStars).Hidden,
                "batched world completion stars (PicMedalW1..W8) were hidden by map_tab_bar");
        // A tab's "new" badge (a 16x16 texture, 16 by 16 at the tab's corner)
        // stays with the tabs.
        CtrLowerScreenElement badge = kMapTabBadge;
        badge.TextureWidth = 16U;
        badge.TextureHeight = 16U;
        Require(RuleName(scene, badge) == "map_tabs", "a tab's badge was taken for the arrow");
    }
    // The tabs: centred in the upper screen's white strip along the bottom edge,
    // in the order of the lower screen.
    for (const auto& element : {kMapSelectedTab, kMapTabName, kMapTabGlyph, kMapTabBadge}) {
        Require(RuleName(scene, element) == "map_tabs", "a tab piece is not on the tabs rule");
        const auto upper = UpperRect(scene, element);
        Require(upper.Top >= 220.0F - 0.6F && upper.Bottom <= kCtrUpperScreenHeight + 0.6F,
                "a tab piece is outside the bottom strip");
        Require(upper.Left >= 120.0F && upper.Right <= 280.0F,
                "a tab piece is not centred in the bottom strip");
    }
    Require(UpperRect(scene, kMapTabName).Right <= UpperRect(scene, kMapTabGlyph).Left,
            "the tabs changed order");
    // The level track: compact rail flush-left beneath the scaled world label,
    // staying clear of the 3D course diorama in the middle of the picture.
    for (const auto& element : {kMapTrack, kMapStartMarker, kMapStopMarker, kMapStopLabel, kMapCastleLabel,
                                kMapMarioMarker, kMapMarioShadow}) {
        Require(RuleName(scene, element) == "map_track", "a track piece is not on the track rule");
    }
    const auto track = UpperRect(scene, kMapTrack);
    const auto label = UpperRect(scene, kMapStopLabel);
    const auto castle = UpperRect(scene, kMapCastleLabel);
    const auto mario = UpperRect(scene, kMapMarioMarker);
    const auto stop = UpperRect(scene, kMapStopMarker);
    const auto worldLabel = MovedUpperRect(scene, kUpperMapWorldLabel);
    Require(label.Top >= worldLabel.Bottom, "the track's labels reach the world label");
    Require(label.Top <= worldLabel.Bottom + 9.0F, "the track is not directly under the world label");
    Require(Near(UpperRect(scene, kMapStartMarker).Left + 13.0F * 0.36F, worldLabel.Left, 3.0F),
            "the track does not start under the world label's left edge");
    Require(stop.Bottom <= 80.0F && castle.Right <= 160.0F, "the track reaches the middle of the picture");
    // The lower screen's own arrangement: a label directly above its stop, at
    // the track's size.
    Require(Near(label.Width() / kMapStopLabel.Bounds.Width(), track.Width() / kMapTrack.Bounds.Width(), 0.01F),
            "the labels and the track have different sizes");
    Require(Near(label.CenterX(), stop.CenterX(), 1.5F), "a stop's label is not above its stop");
    Require(Near(track.Top - label.Bottom, (kMapTrack.Bounds.Top - kMapStopLabel.Bounds.Bottom) * 0.36F, 0.6F),
            "the labels are not directly above the track");
    // The small Mario stands in front of his stop's label, on the stop, as
    // on the lower screen.
    Require(Near(mario.Bottom, stop.Top + (126.0F - 114.0F) * 0.36F, 0.6F) && mario.Top >= label.Top,
            "the Mario marker is not where the lower screen has it");

    // Unified 3D World upper HUD on the map: world label, course Star Medals,
    // lives, total Star Medals, and bottom-left reserve-item slot all share the
    // course safe-area grid while the full-width white bottom strip stays put.
    Require(CtrSingleScreenSceneMovesUpperElements(scene), "the map scene does not look at upper pieces");
    Require(!PlaceCtrUpperScreenElement(scene, kUpperMapStrip).Moves,
            "the full-width white bottom strip must not move");
    const auto mapLives = MovedUpperRect(scene, kUpperMapLives);
    const auto mapTotal = MovedUpperRect(scene, kUpperMapMedalTotal);
    Require(worldLabel.Bottom <= 30.0F && Near(worldLabel.Left, 16.0F, 3.5F),
            "map world label is not compact at top-left");
    Require(mapLives.Bottom <= 30.0F && Near(mapLives.Right, 384.0F, 2.5F),
            "map lives are not compact at top-right");
    Require(mapTotal.Top >= mapLives.Bottom - 2.0F && mapTotal.Bottom <= 50.0F &&
                Near(mapTotal.Right, 384.0F, 3.5F),
            "map total Star Medals are not flush-right under Lives at top-right");
    const auto slot = MovedUpperRect(scene, kUpperMapSlot);
    const auto shadow = MovedUpperRect(scene, kUpperMapSlotShadow);
    Require(Near(slot.Width(), kUpperMapSlot.Width() * 0.51F, 0.8F), "the map's reserve-item slot is not compact");
    Require(Near(slot.Left, 16.0F, 1.5F) && slot.Bottom <= 216.0F && slot.Top >= 174.0F,
            "the map's reserve-item slot is not aligned in bottom-left above the strip");
    Require(Near(shadow.Left - slot.Left, (kUpperMapSlotShadow.Left - kUpperMapSlot.Left) * 0.51F, 1.1F),
            "the slot's shadow did not move with it");
    Require(!PlaceCtrUpperScreenElement(CtrSingleScreenScene::Course, kUpperMapSlot).Moves,
            "the map's slot rule applies in a level");
}

// Whatever the numbers are tuned to, a region must stay on the screen and
// keep a usable size.
// Measured on the file select of a new save (deko3d in Ryujinx, 2026-11-26):
// the "no usable Mii" notice is drawn on the upper screen; the lower screen
// draws a dark layer x -40..360 over its buttons and a strip after it.
// The map's pause menu and the game-over menu: the two-button panel.
void TestTwoRowMenus() {
    Require(ClassifyCtrSingleScreenScene(MapPauseElements()) == CtrSingleScreenScene::MapPause,
            "the map's pause menu is not MapPause");
    {
        // Game over as the game draws it (2026-11-27): the two rows after
        // two backdrops, over the level's lower screen with its ring.
        auto gameOver = CourseElements();
        gameOver.push_back(Layered(kBackdrop, 2));
        gameOver.push_back(Layered(kBackdrop, 3));
        for (const auto& piece : {kTwoRowTop, kTwoRowLabel, kTwoRowBottom}) gameOver.push_back(Layered(piece, 3));
        Require(ClassifyCtrSingleScreenScene(gameOver) == CtrSingleScreenScene::TitleMenu,
                "the game-over menu over the level's screen is not TitleMenu");
        const std::vector<CtrLowerScreenElement> alone{kBackdrop, kTwoRowTop, kTwoRowLabel, kTwoRowBottom};
        Require(ClassifyCtrSingleScreenScene(alone) == CtrSingleScreenScene::TitleMenu,
                "two rows of the two-button panel on their own are not TitleMenu");
        // Two rows somewhere else stay a menu of their own.
        const std::vector<CtrLowerScreenElement> other{kBackdrop, kFileRowA, kFileRowB};
        Require(ClassifyCtrSingleScreenScene(other) == CtrSingleScreenScene::Menu, "two file rows are not Menu");
    }
    Require(ClassifyCtrSingleScreenScene(FileSelectElements()) == CtrSingleScreenScene::FileSelect,
            "the file select is no longer FileSelect");
    Require(ClassifyCtrSingleScreenScene(PauseElements()) == CtrSingleScreenScene::Pause,
            "the in-level pause menu is no longer Pause");

    // Paused on the map: the PAUSE title (in the middle of the upper screen)
    // moves up, the rows go directly under it and the group is centred.
    {
        const auto scene = CtrSingleScreenScene::MapPause;
        const auto top = UpperRect(scene, kTwoRowTop);
        const auto bottom = UpperRect(scene, kTwoRowBottom);
        Require(Near(top.CenterX(), 200.0F, 1.0F) && top.Width() < kTwoRowTop.Bounds.Width(),
                "the two rows are not centred and smaller");
        Require(top.Bottom <= bottom.Top + 2.0F, "the two rows changed order");
        Require(!PlaceCtrLowerScreenElement(scene, kTwoRowLabel).Hidden &&
                    !PlaceCtrLowerScreenElement(scene, kTwoRowBracket).Hidden,
                "a row's text or its selection bracket is hidden");
        const auto title = MovedUpperRect(scene, kUpperPauseTitle);
        Require(top.Top >= title.Bottom && top.Top <= title.Bottom + 12.0F, "the rows are not directly under the title");
        Require(Near((title.Top + bottom.Bottom) * 0.5F, kCtrUpperScreenHeight * 0.5F, 4.0F),
                "the title and the two rows are not centred as a group");
        // The map's own pieces stay where they are, and the rows' text (it
        // lies inside the track's region) belongs to the rows.
        Require(RuleName(scene, kTwoRowLabel) == "pause_panel", "a row's text took a map rule");
        for (const auto& element : {kMapTrack, kMapStopLabel, kMapTabName, kMapTabGlyph}) {
            const auto map = UpperRect(CtrSingleScreenScene::Map, element);
            const auto paused = UpperRect(scene, element);
            Require(Near(map.Left, paused.Left) && Near(map.Top, paused.Top), "a map piece moves when pausing");
        }
        for (const auto& element : {kMapPanel, kMapPanelFrame, kMapTabs, kMapHomeLine}) {
            Require(PlaceCtrLowerScreenElement(scene, element).Hidden, "the map card's frame shows while paused");
        }
        Require(Near(MovedUpperRect(scene, kUpperMapSlot).Width(),
                     MovedUpperRect(CtrSingleScreenScene::Map, kUpperMapSlot).Width(), 0.6F),
                "the map's reserve-item slot changes size when pausing");
    }
    // Game over: GAME OVER (upper y 50-95) and the sitting Mario under it
    // (about y 120-160) stay as they are; the rows are on the bottom edge
    // under the figure; the level's status elements keep their places and the
    // rest of the level's lower screen is hidden.
    {
        const auto scene = CtrSingleScreenScene::TitleMenu;
        const auto top = UpperRect(scene, Layered(kTwoRowTop, 3));
        const auto bottom = UpperRect(scene, Layered(kTwoRowBottom, 3));
        Require(Near(top.CenterX(), 200.0F, 1.0F) && top.Width() < kTwoRowTop.Bounds.Width(),
                "the game-over rows are not centred and smaller");
        Require(top.Top >= 162.0F, "the game-over rows cover the figure under the title");
        Require(bottom.Bottom <= kCtrUpperScreenHeight - 4.0F, "the game-over rows leave the picture");
        Require(top.Bottom <= bottom.Top + 2.0F, "the game-over rows changed order");
        Require(!PlaceCtrUpperScreenElement(scene, CtrLowerScreenRect{81.8F, 49.7F, 320.2F, 95.4F}).Moves &&
                    !PlaceCtrUpperScreenElement(scene, kUpperPauseTitle).Moves,
                "the game-over scene moves a piece of the upper screen");
        for (const uint8_t layer : {uint8_t{1}, uint8_t{3}}) {
            const auto course = UpperRect(CtrSingleScreenScene::Course, kLives);
            const auto over = UpperRect(scene, Layered(kLives, layer));
            Require(Near(course.Left, over.Left) && Near(course.Top, over.Top), "lives move at game over");
        }
        for (const auto& element : {kReserveRing, kReserveCaption, kCameraUpper, kStripBackground}) {
            Require(PlaceCtrLowerScreenElement(scene, element).Hidden, "the level's screen shows through at game over");
        }
        // A row drawn before the panel's backdrop (layer 1) is not the panel.
        Require(PlaceCtrLowerScreenElement(scene, Layered(kTwoRowTop, 1)).Hidden,
                "a row under the game-over panel's backdrop took the panel rule");
    }
}

// A message window ("Return to the title screen?", Cancel / OK): a dialog box
// in the middle of the picture, with nothing of the screen under it.
void TestWindowLayout() {
    Require(IsCtrLowerScreenWindowPiece(kWindowFrame) && IsCtrLowerScreenWindowPiece(kWindowShadow),
            "the window's frame or shadow is not recognized");
    Require(!IsCtrLowerScreenWindowPiece(kBackdrop) && !IsCtrLowerScreenWindowPiece(kMapPanel) &&
                !IsCtrLowerScreenWindowPiece(kReserveRing) && !IsCtrLowerScreenWindowPiece(UnknownElement()),
            "something else is taken for a window");
    {
        // The window bouncing in (measured with the game, 2026-11-27): frame
        // and shadow above their place, a little larger, 24 vertices each.
        const auto withVertices = [](CtrLowerScreenElement element, uint32_t vertices) {
            element.VertexCount = vertices;
            return element;
        };
        for (const auto& bounds : {Element(-0.5F, -10.3F, 320.1F, 214.5F), Element(-0.1F, 0.3F, 320.9F, 225.8F),
                                   Element(-0.2F, -5.0F, 321.3F, 221.0F), Element(-0.1F, -1.0F, 320.4F, 223.7F),
                                   Element(-6.9F, -14.0F, 326.5F, 224.3F), Element(-6.6F, -8.8F, 327.7F, 230.8F),
                                   // dropping in from above the screen
                                   Element(-2.7F, -213.8F, 320.4F, 14.7F), Element(-9.1F, -217.6F, 326.9F, 24.5F),
                                   Element(-2.7F, -117.5F, 320.4F, 110.9F), Element(-1.2F, -38.6F, 320.2F, 187.5F)}) {
            Require(IsCtrLowerScreenWindowPiece(withVertices(bounds, 24U)),
                    "the window's frame or shadow is not recognized while it bounces in");
            Require(!IsCtrLowerScreenWindowPiece(withVertices(bounds, 6U)),
                    "a plain quad at the bouncing frame's place is taken for the window");
        }
        // The window sliding down while it closes (StreetPass notices & Break
        // reminder modal): frame and shadow below their place up to +48 px.
        for (const auto& bounds : {Element(0.0F, 9.5F, 320.0F, 233.5F), Element(0.0F, 11.7F, 320.0F, 235.8F),
                                   Element(0.0F, 14.4F, 320.0F, 238.4F), Element(0.0F, 16.9F, 320.0F, 240.9F),
                                   Element(0.0F, 18.0F, 320.0F, 242.0F), Element(0.0F, 40.0F, 320.0F, 264.0F),
                                   Element(-6.4F, 8.0F, 326.4F, 245.5F),
                                   Element(-6.4F, 13.2F, 326.4F, 250.6F), Element(-6.4F, 14.3F, 326.4F, 251.7F)}) {
            Require(IsCtrLowerScreenWindowPiece(withVertices(bounds, 24U)),
                    "the window's frame or shadow is not recognized while it closes");
        }
        // Not the frame: a full-screen layer, the map's panel and a piece
        // far below the frame's place, all with 24 vertices.
        Require(!IsCtrLowerScreenWindowPiece(withVertices(Element(0.0F, 0.0F, 320.0F, 240.0F), 24U)) &&
                    !IsCtrLowerScreenWindowPiece(withVertices(kMapPanel, 24U)) &&
                    !IsCtrLowerScreenWindowPiece(withVertices(Element(0.0F, 72.0F, 320.0F, 296.0F), 24U)),
                "something with 24 vertices is taken for a bouncing window");
    }
    Require(ClassifyCtrSingleScreenScene(WindowOverPauseElements()) == CtrSingleScreenScene::Window,
            "a window over the pause menu is not Window");
    {
        auto overMap = MapPauseElements();
        overMap.push_back(InWindow(kWindowFrame));
        Require(ClassifyCtrSingleScreenScene(overMap) == CtrSingleScreenScene::Window,
                "a window over the map's pause menu is not Window");
    }
    const auto scene = CtrSingleScreenScene::Window;
    // The window's pieces: shown at one size around the centre, in their
    // own arrangement.
    const auto frame = UpperRect(scene, InWindow(kWindowFrame));
    Require(Near(frame.CenterX(), 200.0F, 1.0F) && Near(frame.CenterY(), 120.0F, 1.0F), "the window is not centred");
    Require(frame.Width() < kWindowFrame.Bounds.Width() && frame.Width() >= 180.0F && frame.Width() <= 210.0F,
            "the window is not scaled to compact HUD-matched size (~0.60x)");
    // Upper-screen modal pop-ups (WindowSave, WindowInterval, WindowMessage):
    // recognized across their full appear/end slide & scale animations, scaled
    // uniformly to 0.60x around (200, 120), while leaving fullscreen scrims,
    // bottom-right (A) prompts, exact 400x240 photo borders, and WindowSaving
    // untouched.
    {
        const CtrLowerScreenRect winSaveFrame{-11.2F, 14.4F, 411.2F, 225.6F};
        const CtrLowerScreenRect winSaveAppearFrame{-11.2F, 224.4F, 411.2F, 435.6F};
        const CtrLowerScreenRect winIntervalFrame{8.0F, 24.0F, 392.0F, 216.0F};
        const CtrLowerScreenRect winMessageFrame{8.0F, -8.0F, 392.0F, 152.0F};
        const CtrLowerScreenRect photoBorder{0.0F, 0.0F, 400.0F, 240.0F};
        Require(IsCtrUpperScreenModalWindowFrame(winSaveFrame, 16U, 16U, true, 24U) &&
                    IsCtrUpperScreenModalWindowFrame(winSaveAppearFrame, 16U, 16U, true, 24U) &&
                    IsCtrUpperScreenModalWindowFrame(winIntervalFrame, 16U, 16U, true, 24U) &&
                    IsCtrUpperScreenModalWindowFrame(winMessageFrame, 16U, 16U, true, 24U),
                "upper-screen WindowSave/Interval/Message frames must be recognized across animations");
        Require(!IsCtrUpperScreenModalWindowFrame(photoBorder, 16U, 16U, true, 24U) &&
                    !IsCtrUpperScreenModalWindowFrame(winSaveFrame, 16U, 16U, true, 6U) &&
                    !IsCtrUpperScreenModalWindowFrame(winSaveFrame, 32U, 32U, true, 24U),
                "exact 400x240 photo borders and non-window draws must not match modal window frames");
        const auto savePlace = PlaceCtrUpperScreenModalElement(winSaveFrame, winSaveFrame, 16U, 16U, true, 24U);
        const CtrLowerScreenRect saveText{53.7F, 95.0F, 346.3F, 145.0F};
        const auto saveTextPlace = PlaceCtrUpperScreenModalElement(saveText, winSaveFrame, 256U, 32U, true, 60U);
        const CtrLowerScreenRect miiBalloon{164.8F, 146.8F, 235.2F, 217.2F};
        const auto miiPlace = PlaceCtrUpperScreenModalElement(miiBalloon, winMessageFrame, 64U, 64U, true, 6U);
        const CtrLowerScreenRect scrim{-86.0F, -51.6F, 486.0F, 291.6F};
        const CtrLowerScreenRect aPrompt{349.0F, 191.0F, 393.0F, 235.0F};
        const CtrLowerScreenRect savingText{110.0F, 220.0F, 290.0F, 238.0F};
        Require(savePlace.Moves && Near(savePlace.Scale, 0.60F, 1e-4F) &&
                    Near(savePlace.TargetX, 200.0F, 1e-4F) && Near(savePlace.TargetY, 120.0F, 1e-4F) &&
                    saveTextPlace.Moves && Near(saveTextPlace.Scale, 0.60F, 1e-4F) &&
                    miiPlace.Moves && Near(miiPlace.Scale, 0.60F, 1e-4F),
                "upper-screen modal frame, text, and Mii balloon must scale uniformly to 0.60x centered");
        Require(!PlaceCtrUpperScreenModalElement(scrim, winSaveFrame, 8U, 8U, true, 6U).Moves &&
                    !PlaceCtrUpperScreenModalElement(aPrompt, winIntervalFrame, 32U, 32U, true, 6U).Moves &&
                    !PlaceCtrUpperScreenModalElement(savingText, winSaveFrame, 256U, 64U, true, 60U).Moves,
                "fullscreen scrim, bottom-right (A) prompt, and WindowSaving text must stay unscaled");
    }
    Require(frame.Top >= 0.0F && frame.Bottom <= kCtrUpperScreenHeight, "the window leaves the picture");
    for (const auto& piece : {kWindowMessage, kWindowButtonLeft, kWindowButtonRight}) {
        const auto upper = UpperRect(scene, InWindow(piece));
        Require(frame.Contains(upper, 0.5F), "a piece of the window is outside its frame");
        Require(RuleName(scene, InWindow(piece)) == "window", "a piece of the window is not on the window rule");
    }
    Require(UpperRect(scene, InWindow(kWindowButtonLeft)).Right <= UpperRect(scene, InWindow(kWindowButtonRight)).Left + 8.0F,
            "the window's buttons changed order");
    Require(!PlaceCtrLowerScreenElement(scene, InWindow(kWindowShadow)).Hidden, "the window's shadow is hidden");
    // Everything drawn before the window (the pause menu, the level's status
    // strip, backdrops) is hidden.
    for (const auto& element : {kPauseRowTop, kPauseLabel, kStarMedals, kLives, kReserveRing, kBackdrop,
                                Layered(kBackdrop, 3)}) {
        Require(PlaceCtrLowerScreenElement(scene, element).Hidden, "the screen under a window shows through");
    }
    // Outside the Window scene the frame is a backdrop like any other.
    Require(PlaceCtrLowerScreenElement(CtrSingleScreenScene::Pause, InWindow(kWindowFrame)).Hidden,
            "a window frame is shown by another scene's rules");
}

// In a level the 3DS's "3D" hint icons are not drawn; the rest of the upper
// HUD is not even measured.
void TestCourseHintIcons() {
    for (const auto scene : {CtrSingleScreenScene::Course, CtrSingleScreenScene::Pause}) {
        Require(CtrSingleScreenSceneMovesUpperElements(scene), "a level's upper pieces are never looked at");
        // Guide3D's two halves and GuideView3D's frames, icons and plates.
        for (const auto& piece : {CtrLowerScreenRect{356.0F, 188.0F, 390.0F, 220.0F},
                                  CtrLowerScreenRect{322.0F, 188.0F, 356.0F, 220.0F},
                                  CtrLowerScreenRect{2.0F, 158.0F, 66.0F, 190.0F},
                                  CtrLowerScreenRect{17.0F, 194.0F, 49.0F, 226.0F},
                                  CtrLowerScreenRect{15.0F, 201.0F, 53.0F, 225.0F}}) {
            const auto placement = PlaceCtrUpperScreenElement(scene, piece);
            Require(placement.Hidden && !placement.Moves, "a 3D hint icon is drawn in a level");
        }
        // The coin counter, the timer, and the A-button hint next to the
        // right-hand icon's place (it reaches lower) stay.
        for (const auto& piece : {kUpperCoins, kUpperTimer, CtrLowerScreenRect{349.0F, 191.0F, 393.0F, 235.0F}}) {
            Require(!PlaceCtrUpperScreenElement(scene, piece).Hidden, "a piece of the level's HUD is hidden");
        }
        // The icons slide in from their side (measured: the left frame at
        // x -16 while it arrives): hidden on the way too.
        Require(PlaceCtrUpperScreenElement(scene, CtrLowerScreenRect{-16.2F, 158.4F, 50.8F, 191.3F}, 64U, 32U).Hidden &&
                    PlaceCtrUpperScreenElement(scene, CtrLowerScreenRect{-60.0F, 162.5F, -20.0F, 187.2F}, 8U, 8U).Hidden &&
                    PlaceCtrUpperScreenElement(scene, CtrLowerScreenRect{400.0F, 188.0F, 434.0F, 220.0F}, 64U, 32U).Hidden,
                "a 3D hint icon is drawn while it slides in");
        // By texture: the A-button hint's pieces (32 x 32, 16 x 16) are not
        // hint icons even where they lie inside the right-hand icon's place,
        // and a piece with another texture on the left is not one either.
        Require(!PlaceCtrUpperScreenElement(scene, CtrLowerScreenRect{355.0F, 191.0F, 387.0F, 223.0F}, 32U, 32U).Hidden &&
                    !PlaceCtrUpperScreenElement(scene, CtrLowerScreenRect{355.0F, 191.0F, 387.0F, 223.0F}, 16U, 16U).Hidden &&
                    !PlaceCtrUpperScreenElement(scene, CtrLowerScreenRect{2.0F, 158.0F, 66.0F, 190.0F}, 128U, 128U).Hidden,
                "a piece with another texture is hidden as a 3D hint icon");
    }
    // Hint icons, PictureFont20 HUD counters (32x256), scope masks (64x64) and
    // GuideGyro arrows (8x16) are measured in a level; unrelated textures stay skipped.
    const auto course = CtrSingleScreenScene::Course;
    Require(CtrSingleScreenUpperRuleMayApply(course, 64U, 32U) && CtrSingleScreenUpperRuleMayApply(course, 32U, 32U) &&
                CtrSingleScreenUpperRuleMayApply(course, 8U, 8U) &&
                CtrSingleScreenUpperRuleMayApply(course, 32U, 256U) &&
                CtrSingleScreenUpperRuleMayApply(course, 64U, 64U) &&
                CtrSingleScreenUpperRuleMayApply(course, 8U, 16U),
            "a level hint, HUD counter, or scope texture is not looked at in a level");
    Require(!CtrSingleScreenUpperRuleMayApply(course, 128U, 128U) &&
                !CtrSingleScreenUpperRuleMayApply(course, 256U, 256U) &&
                !CtrSingleScreenUpperRuleMayApply(course, 0U, 0U),
            "unrelated large textures are measured draw by draw in a level");
    Require(CtrSingleScreenUpperRuleMayApply(CtrSingleScreenScene::Pause, 128U, 128U) &&
                CtrSingleScreenUpperRuleMayApply(CtrSingleScreenScene::Map, 32U, 256U),
            "a scene that moves pieces does not look at every texture");
    Require(!CtrSingleScreenUpperRuleMayApply(CtrSingleScreenScene::Menu, 64U, 32U) &&
                !CtrSingleScreenUpperRuleMayApply(CtrSingleScreenScene::Unknown, 8U, 8U),
            "a scene without a rule looks at upper pieces");
    // The map does not hide what lies in those places (its Star Medal total
    // and clear marks are in the bottom strip).
    Require(!PlaceCtrUpperScreenElement(CtrSingleScreenScene::Map, CtrLowerScreenRect{322.0F, 188.0F, 356.0F, 220.0F}).Hidden,
            "the hint icon rule applies on the map");
}

// The cutscene frame's top bar, and which scenes hide their lower-screen
// pieces under it.
void TestCutsceneBars() {
    // Measured on the map (Mario arriving after the intro, 2026-11-27): one
    // 12-vertex draw with the bounds of the whole screen.
    Require(IsCtrUpperScreenCutsceneFrame(CtrLowerScreenRect{0.0F, 0.0F, 400.0F, 240.0F}, 12U) &&
                IsCtrUpperScreenCutsceneFrame(CtrLowerScreenRect{0.0F, -12.0F, 400.0F, 252.0F}, 12U) &&
                IsCtrUpperScreenCutsceneFrame(CtrLowerScreenRect{0.0F, -19.0F, 400.0F, 259.0F}, 12U) &&
                IsCtrUpperScreenCutsceneFrame(CtrLowerScreenRect{-8.0F, 0.0F, 408.0F, 240.0F}, 12U),
            "the cutscene frame is not recognized (also while retracting to the final visible line)");
    // A full-screen layer of one quad (a fade); the bars not yet on the
    // screen; one bar alone; the map's white strip; the world label.
    Require(!IsCtrUpperScreenCutsceneFrame(CtrLowerScreenRect{0.0F, 0.0F, 400.0F, 240.0F}, 6U) &&
                !IsCtrUpperScreenCutsceneFrame(CtrLowerScreenRect{0.0F, -20.0F, 400.0F, 260.0F}, 12U) &&
                !IsCtrUpperScreenCutsceneFrame(CtrLowerScreenRect{0.0F, 0.0F, 400.0F, 20.0F}, 12U) &&
                !IsCtrUpperScreenCutsceneFrame(CtrLowerScreenRect{0.0F, 220.0F, 400.0F, 240.0F}, 12U) &&
                !IsCtrUpperScreenCutsceneFrame(kUpperMapStrip, 6U) && !IsCtrUpperScreenCutsceneFrame(kUpperMapWorldLabel, 12U) &&
                !IsCtrUpperScreenCutsceneFrame(CtrLowerScreenRect{}, 12U),
            "something else is taken for the cutscene frame");
    Require(CtrSingleScreenSceneHidesUnderCutsceneBars(CtrSingleScreenScene::Map),
            "the map shows its lower-screen pieces over the cutscene bars");
    Require(CtrSingleScreenSceneHidesUnderCutsceneBars(CtrSingleScreenScene::Course),
            "course boss letterbox cutscenes must hide lower-screen HUD and reserve item");
    for (const auto scene : {CtrSingleScreenScene::Pause, CtrSingleScreenScene::MapPause,
                             CtrSingleScreenScene::Window, CtrSingleScreenScene::FileSelect}) {
        Require(!CtrSingleScreenSceneHidesUnderCutsceneBars(scene), "another scene hides its pieces under cutscene bars");
    }
}

// Title screen: only the start prompt, next to the logo.
void TestTitleLayout() {
    // Measured on the European game (2026-11-27): the controls guide (layer
    // 1), then after a backdrop the prompt, the StreetPass button, the HOME
    // line, and the wipe curtain waiting beside the screen.
    const CtrLowerScreenElement moveFrame = Element(27.2F, 55.2F, 100.8F, 128.8F);
    const CtrLowerScreenElement jumpFrame = Element(229.2F, 73.2F, 302.8F, 146.8F);
    const CtrLowerScreenElement dashFrame = Element(149.2F, 27.2F, 222.8F, 100.8F);
    const CtrLowerScreenElement guideText = Element(52.0F, 159.9F, 264.4F, 175.2F);
    const CtrLowerScreenElement prompt = Element(89.0F, 102.0F, 230.0F, 138.0F, 2);
    const CtrLowerScreenElement streetPass = Element(260.0F, -5.0F, 324.0F, 59.0F, 2);
    const CtrLowerScreenElement homeLine = Element(61.0F, 220.0F, 257.0F, 237.0F, 2);
    const CtrLowerScreenElement curtain = Element(-850.0F, 0.0F, 0.0F, 240.0F, 4);
    const std::vector<CtrLowerScreenElement> title{kBackdrop, moveFrame, jumpFrame, dashFrame, guideText,
                                                   Layered(kBackdrop, 2), homeLine, prompt, streetPass, curtain};
    // The curtain beside the screen is as large as a dimming layer and dims
    // nothing: the screen is the title, not a notice.
    Require(!IsCtrLowerScreenDimOverlay(curtain), "a curtain beside the screen counts as a dimming layer");
    Require(ClassifyCtrSingleScreenScene(title) == CtrSingleScreenScene::Title, "the title screen is not Title");
    {
        const std::vector<CtrLowerScreenElement> two{kBackdrop, moveFrame, jumpFrame};
        Require(ClassifyCtrSingleScreenScene(two) == CtrSingleScreenScene::Unknown,
                "two pad pictures are enough for the title scene");
    }
    const auto scene = CtrSingleScreenScene::Title;
    for (const auto& element : {moveFrame, jumpFrame, dashFrame, guideText, streetPass, homeLine, curtain}) {
        Require(PlaceCtrLowerScreenElement(scene, element).Hidden, "something else than the prompt is shown on the title");
    }
    Require(RuleName(scene, prompt) == "title_prompt", "the start prompt is not on its rule");
    const auto upper = UpperRect(scene, prompt);
    // On the bottom edge, left of the logo (upper x 253-393, y 140-235).
    Require(upper.Right <= 250.0F && upper.Left >= 8.0F, "the prompt is not left of the logo");
    Require(upper.Bottom <= kCtrUpperScreenHeight - 4.0F && upper.Top >= 190.0F, "the prompt is not on the bottom edge");
    Require(upper.Width() < prompt.Bounds.Width(), "the prompt was not made smaller");
    // A piece of the guide that happens to lie where the prompt is (layer 1)
    // stays hidden.
    Require(PlaceCtrLowerScreenElement(scene, Element(100.0F, 104.0F, 200.0F, 136.0F)).Hidden,
            "a guide piece in the prompt's place is shown");
    // Wide localized start prompts (e.g. French "Appuyez sur A", spanning
    // lower x=31..287 across multiple glyph draws on layer 2) must all match
    // title_prompt and land cleanly between the settings hint and the logo.
    for (const auto& glyph : {Element(31.0F, 102.0F, 56.0F, 138.0F, 2),
                              Element(53.0F, 102.0F, 247.0F, 138.0F, 2),
                              Element(156.0F, 102.0F, 177.0F, 138.0F, 2),
                              Element(185.0F, 102.0F, 287.0F, 138.0F, 2)}) {
        Require(RuleName(scene, glyph) == "title_prompt",
                "wide localized title prompt glyph was dropped by narrow title_prompt region");
        const auto placed = UpperRect(scene, glyph);
        Require(placed.Left >= 60.0F && placed.Right <= 250.0F,
                "wide localized title prompt glyph overlaps settings hint or logo");
    }
}

// File select: the logo on the left, the three files on the right.
void TestFileSelectLayout() {
    const auto scene = CtrSingleScreenScene::FileSelect;
    const CtrLowerScreenElement infoButton = Element(7.4F, 22.2F, 40.6F, 55.5F);
    const CtrLowerScreenElement mii = Element(254.2F, 10.2F, 311.8F, 67.8F);
    const CtrLowerScreenElement stripBar = Element(0.0F, 203.0F, 320.0F, 240.0F);
    const CtrLowerScreenElement promptText = Element(219.0F, 213.0F, 314.0F, 230.0F);
    const CtrLowerScreenElement backButton = Element(-3.0F, 189.0F, 53.0F, 245.0F, 2);
    const CtrLowerScreenElement bracket = Element(297.0F, 51.0F, 313.0F, 67.0F, 2);
    for (const auto& element : {kFileRowA, kFileRowB, kFileRowC, infoButton, mii, bracket}) {
        Require(RuleName(scene, element) == "file_rows", "a piece of the file rows is not on the rows rule");
    }
    Require(PlaceCtrLowerScreenElement(scene, stripBar).Hidden, "the strip's bar is shown");
    Require(RuleName(scene, promptText) == "file_prompt" && RuleName(scene, backButton) == "file_back" &&
                RuleName(scene, kFileBackButton) == "file_back",
            "the prompt or the back button is not on its rule");
    // The logo: smaller, on the left half; its shadow with it; the white
    // layer, the backdrop and the copyright line stay.
    const CtrLowerScreenRect logo{53.7F, 11.3F, 362.7F, 211.5F};
    const CtrLowerScreenRect logoShadow{-34.3F, 13.3F, 411.1F, 236.0F};
    Require(!PlaceCtrUpperScreenElement(scene, CtrLowerScreenRect{0.0F, 0.0F, 400.0F, 240.0F}).Moves &&
                !PlaceCtrUpperScreenElement(scene, CtrLowerScreenRect{-32.0F, -19.2F, 432.0F, 259.2F}).Moves &&
                !PlaceCtrUpperScreenElement(scene, CtrLowerScreenRect{264.4F, 215.6F, 387.7F, 233.0F}).Moves,
            "a layer of the whole screen or the copyright line moves with the logo");
    const auto movedLogo = MovedUpperRect(scene, logo);
    const auto movedShadow = MovedUpperRect(scene, logoShadow);
    Require(movedLogo.Width() < logo.Width() * 0.7F && movedLogo.Left >= 8.0F, "the logo is not smaller and on screen");
    Require(Near(movedShadow.CenterX() - movedLogo.CenterX(), (logoShadow.CenterX() - logo.CenterX()) * 0.56F, 1.5F),
            "the logo's shadow did not move with it");
    // Side by side: the rows start right of the logo, both around the same
    // height, and the rows end inside the picture.
    const auto rowA = UpperRect(scene, kFileRowA);
    const auto rowC = UpperRect(scene, kFileRowC);
    const auto info = UpperRect(scene, infoButton);
    Require(info.Left >= movedLogo.Right, "the file rows overlap the logo");
    Require(rowA.Right <= kCtrUpperScreenWidth - 8.0F, "the file rows leave the picture");
    Require(Near((rowA.Top + rowC.Bottom) * 0.5F, movedLogo.CenterY(), 6.0F), "the rows and the logo are not level");
    Require(rowA.Bottom <= UpperRect(scene, kFileRowB).Top + 1.0F, "the file rows changed order");
    // The prompt under the rows, clear of the copyright line; the back
    // button in the bottom-left corner.
    const auto prompt = UpperRect(scene, promptText);
    Require(prompt.Top >= rowC.Bottom && prompt.Bottom <= 212.0F && prompt.Right <= kCtrUpperScreenWidth - 8.0F,
            "the prompt is not under the rows above the copyright line");
    const auto back = UpperRect(scene, backButton);
    Require(back.Right <= 60.0F && back.Bottom <= kCtrUpperScreenHeight + 4.0F && back.Top >= 180.0F,
            "the back button is not in the bottom-left corner");
    // The copy question is longer than "Select a file." (from x 170).
    const CtrLowerScreenElement copyQuestion = Element(170.0F, 213.0F, 315.0F, 230.0F);
    Require(RuleName(scene, copyQuestion) == "file_prompt", "the copy question is not on file_prompt");
    const auto question = UpperRect(scene, copyQuestion);
    Require(question.Left >= rowA.Left - 4.0F && question.Right <= kCtrUpperScreenWidth - 8.0F,
            "the copy question is not under the rows");
}

// File info: opened from a file's info button on FileSelect; keeps the logo on
// the left half and the back button in the bottom-left corner while placing the
// paper card and Copy/Erase buttons on the right half (never misclassifying the
// 302x186 paper card as the world map's panel).
void TestFileInfoLayout() {
    const CtrLowerScreenElement paperShadow = Element(9.0F, 47.0F, 311.0F, 233.0F);
    const CtrLowerScreenElement paper = Element(11.0F, 49.0F, 309.0F, 231.0F);
    const CtrLowerScreenElement miiCard = Element(10.0F, 30.0F, 138.0F, 158.0F);
    const CtrLowerScreenElement copyButton = Element(-8.6F, 2.6F, 170.6F, 47.4F);
    const CtrLowerScreenElement eraseButton = Element(149.4F, 2.6F, 328.6F, 47.4F);
    const CtrLowerScreenElement stars = Element(24.0F, 152.0F, 124.0F, 180.0F);
    const CtrLowerScreenElement medals = Element(166.0F, 115.0F, 289.0F, 147.0F);
    const CtrLowerScreenElement effort = Element(62.8F, 195.2F, 293.2F, 220.8F);
    const CtrLowerScreenElement backButton = Element(-3.0F, 189.0F, 53.0F, 245.0F, 2);
    const std::vector<CtrLowerScreenElement> elements{
        kBackdrop, paperShadow, paper, miiCard, stars, medals, effort, copyButton, eraseButton,
        Layered(kBackdrop, 2), backButton};
    Require(ClassifyCtrSingleScreenScene(elements) == CtrSingleScreenScene::FileInfo,
            "the file info screen is not FileInfo");
    // Even if the top Copy/Erase buttons are hidden, the paper + Mii card is FileInfo, not Map.
    const std::vector<CtrLowerScreenElement> withoutTopButtons{kBackdrop, paperShadow, paper, miiCard, stars};
    Require(ClassifyCtrSingleScreenScene(withoutTopButtons) == CtrSingleScreenScene::FileInfo,
            "file info without top buttons was misclassified (e.g. as Map)");

    // The game keeps drawing the three file rows behind the card (seen on
    // Linux): still FileInfo, and the rows lie under the card's rule.
    auto overRows = FileSelectElements();
    overRows.insert(overRows.end(), {paperShadow, paper, copyButton, eraseButton, stars, medals, effort});
    Require(ClassifyCtrSingleScreenScene(overRows) == CtrSingleScreenScene::FileInfo,
            "the info card over the file rows is not FileInfo");
    Require(RuleName(CtrSingleScreenScene::FileInfo, kFileRowA) == "file_info_card",
            "the file rows behind the card are not placed with it");

    const auto scene = CtrSingleScreenScene::FileInfo;
    Require(CtrSingleScreenSceneMovesUpperElements(scene), "file info does not keep the logo moved");
    const CtrLowerScreenRect logo{53.7F, 11.3F, 362.7F, 211.5F};
    const auto movedLogo = MovedUpperRect(scene, logo);
    const auto selectLogo = MovedUpperRect(CtrSingleScreenScene::FileSelect, logo);
    Require(Near(movedLogo.Left, selectLogo.Left) && Near(movedLogo.Top, selectLogo.Top),
            "the logo jumps when opening file info from file select");

    for (const auto& piece : {paperShadow, paper, miiCard, copyButton, eraseButton, stars, medals, effort}) {
        Require(RuleName(scene, piece) == "file_info_card", "a file info piece is not on file_info_card");
    }
    Require(RuleName(scene, backButton) == "file_back", "file info back button is not on file_back");

    const auto cardUpper = UpperRect(scene, paperShadow);
    const auto copyUpper = UpperRect(scene, copyButton);
    const auto eraseUpper = UpperRect(scene, eraseButton);
    Require(copyUpper.Left >= movedLogo.Right && cardUpper.Left >= movedLogo.Right,
            "file info overlaps the moved logo");
    Require(eraseUpper.Right <= kCtrUpperScreenWidth - 4.0F, "file info leaves the right edge");
    Require(cardUpper.Bottom <= 212.0F, "file info covers the copyright line");
    Require(copyUpper.Right <= eraseUpper.Left + 16.0F && copyUpper.Bottom <= cardUpper.Top + 4.0F,
            "copy/erase buttons lost their relative arrangement above the card");
}

// Photo album viewer: prev/next arrows on the screen sides, page pill at bottom
// centre, back bottom-left, SD save compact bottom-right, leaving the photo clear.
void TestPhotoAlbumLayout() {
    const CtrLowerScreenElement prevButton = Element(50.8F, 74.8F, 121.2F, 145.2F);
    const CtrLowerScreenElement nextButton = Element(198.8F, 74.8F, 269.2F, 145.2F);
    const CtrLowerScreenElement pageBadge = Element(130.0F, 86.5F, 190.0F, 126.0F);
    const CtrLowerScreenElement saveButton = Element(44.2F, 190.4F, 325.8F, 241.6F);
    const CtrLowerScreenElement backButton = Element(-3.0F, 189.0F, 53.0F, 245.0F);
    const std::vector<CtrLowerScreenElement> full{kBackdrop, prevButton, nextButton, saveButton, backButton, pageBadge};
    Require(ClassifyCtrSingleScreenScene(full) == CtrSingleScreenScene::PhotoAlbumMenu,
            "the photo album menu is not PhotoAlbumMenu");
    const std::vector<CtrLowerScreenElement> singlePhoto{kBackdrop, saveButton, backButton, pageBadge};
    Require(ClassifyCtrSingleScreenScene(singlePhoto) == CtrSingleScreenScene::PhotoAlbumMenu,
            "a single-photo album without arrows is not PhotoAlbumMenu");

    const auto scene = CtrSingleScreenScene::PhotoAlbumMenu;
    Require(!CtrSingleScreenSceneMovesUpperElements(scene), "photo album moves pieces of the photograph");
    Require(RuleName(scene, backButton) == "album_back" && RuleName(scene, prevButton) == "album_prev" &&
                RuleName(scene, nextButton) == "album_next" && RuleName(scene, pageBadge) == "album_page" &&
                RuleName(scene, saveButton) == "album_save",
            "a photo album control is not on its rule");

    const auto prevUpper = UpperRect(scene, prevButton);
    const auto nextUpper = UpperRect(scene, nextButton);
    const auto pageUpper = UpperRect(scene, pageBadge);
    const auto backUpper = UpperRect(scene, backButton);
    const auto saveUpper = UpperRect(scene, saveButton);
    // Centre of the photograph (x 50..350, y 0..205) stays unobstructed.
    Require(prevUpper.Right <= 48.0F && nextUpper.Left >= 352.0F, "arrow buttons intrude on the photograph");
    Require(pageUpper.Top >= 206.0F && Near(pageUpper.CenterX(), 200.0F, 1.5F),
            "page indicator is not at the bottom-centre margin");
    Require(backUpper.Right < pageUpper.Left && pageUpper.Right < saveUpper.Left,
            "bottom-row album controls overlap each other");
    Require(PlaceCtrLowerScreenElement(scene, prevButton).WideSide == -1.0F &&
                PlaceCtrLowerScreenElement(scene, backButton).WideSide == -1.0F &&
                PlaceCtrLowerScreenElement(scene, nextButton).WideSide == 1.0F &&
                PlaceCtrLowerScreenElement(scene, saveButton).WideSide == 1.0F &&
                PlaceCtrLowerScreenElement(scene, pageBadge).WideSide == 0.0F,
            "photo album widescreen side anchors are wrong");
}

void TestDialogLayout() {
    const auto dim = Layered(Element(-40.0F, 0.0F, 360.0F, 240.0F), 3);
    auto strip = Layered(Element(-40.0F, 220.0F, 360.0F, 240.0F), 3);
    strip.AfterDimOverlay = true;
    Require(IsCtrLowerScreenDimOverlay(dim), "the 400-pixel dark layer is not a dim overlay");
    Require(!IsCtrLowerScreenDimOverlay(kBackdrop), "the lower screen's own backdrop is a dim overlay");
    const std::vector<CtrLowerScreenElement> elements{
        kBackdrop, kFileRowA, kFileRowB, kFileRowC, Layered(kBackdrop, 2), kFileBackButton, dim, strip};
    Require(ClassifyCtrSingleScreenScene(elements) == CtrSingleScreenScene::Dialog,
            "a dimmed file select is not the dialog scene");
    const auto scene = CtrSingleScreenScene::Dialog;
    for (const auto& element : {kFileRowA, kFileRowB, kFileRowC, kFileBackButton, dim}) {
        Require(PlaceCtrLowerScreenElement(scene, element).Hidden, "the dimmed menu covers the notice");
    }
    const auto placed = PlaceCtrLowerScreenElement(scene, strip);
    Require(!placed.Hidden && placed.Scale == 1.0F, "what is drawn in front of the dark layer is not shown 1:1");
    const auto upper = CtrLowerToUpper(CtrSingleScreenViewportFor(placed), strip.Bounds);
    Require(Near(upper.Left, 0.0F, 1.0F) && Near(upper.Right, 400.0F, 1.0F) && Near(upper.Bottom, 240.0F, 1.0F),
            "the strip in front of the dark layer is not centred like the menu overlay");
    // In a level the dark layer does not turn the screen into a dialog.
    const std::vector<CtrLowerScreenElement> course{kBackdrop, kReserveRing, kStarMedals, kLives, dim};
    Require(ClassifyCtrSingleScreenScene(course) != CtrSingleScreenScene::Dialog,
            "a dark layer in a level became the dialog scene");
    // Without the dark layer the file select is still the menu.
    const std::vector<CtrLowerScreenElement> menu{
        kBackdrop, kFileRowA, kFileRowB, kFileRowC, Layered(kBackdrop, 2), kFileBackButton};
    Require(ClassifyCtrSingleScreenScene(menu) == CtrSingleScreenScene::FileSelect,
            "the plain file select is not the file select scene");
    // A 256x512 frame capture ([-80..400, 0..240]) is NOT a dark dim overlay
    // and must not classify a transition frame with a stray non-reserve HUD
    // element as Dialog (which would arm mFileSelectFade across Unknown).
    auto capture = Element(-80.0F, 0.0F, 400.0F, 240.0F);
    capture.TextureWidth = 256U;
    capture.TextureHeight = 512U;
    capture.VertexCount = 6U;
    Require(!IsCtrLowerScreenDimOverlay(capture), "frame capture was mistaken for a dim overlay");
    auto yellowWide = Layered(Element(-40.0F, 0.0F, 360.0F, 240.0F), 2);
    yellowWide.ColorKnown = true;
    yellowWide.Color = {1.0F, 0.90F, 0.0F, 1.0F};
    Require(!IsCtrLowerScreenDimOverlay(yellowWide), "bright yellow wide layer was mistaken for a dim overlay");
    const std::vector<CtrLowerScreenElement> transitionWithCapture{capture, kLives};
    Require(ClassifyCtrSingleScreenScene(transitionWithCapture) != CtrSingleScreenScene::Dialog,
            "frame capture plus a stray HUD element was misclassified as Dialog");
    // WipeBookD's PicBookCover ([-15.2..464.8, -30..270], 16x16) drawn after a
    // frame capture OR on its own handoff frame must NEVER classify as a Dialog
    // dim overlay (which would latch mFileSelectFade and slap the frozen frame
    // capture over the sliding Photo Album book cover).
    auto wipeBookCoverAfterCapture = Layered(Element(-15.2F, -30.0F, 464.8F, 270.0F), 2);
    wipeBookCoverAfterCapture.TextureWidth = 16U;
    wipeBookCoverAfterCapture.TextureHeight = 16U;
    wipeBookCoverAfterCapture.AfterFrameCapture = true;
    Require(!IsCtrLowerScreenDimOverlay(wipeBookCoverAfterCapture),
            "WipeBookD cover after frame capture was mistaken for a dim overlay");
    auto wipeBookCoverStandalone = Layered(Element(-78.6F, -30.0F, 401.4F, 270.0F), 2);
    wipeBookCoverStandalone.TextureWidth = 16U;
    wipeBookCoverStandalone.TextureHeight = 16U;
    Require(!IsCtrLowerScreenDimOverlay(wipeBookCoverStandalone),
            "vertically oversized WipeBookD cover was mistaken for a dim overlay");
    auto wipeBookEdge = Element(-20.0F, 180.8F, 464.0F, 264.0F);
    const std::vector<CtrLowerScreenElement> wipeBookTransition{capture, wipeBookCoverAfterCapture, wipeBookEdge};
    Require(ClassifyCtrSingleScreenScene(wipeBookTransition) != CtrSingleScreenScene::Dialog,
            "WipeBookD opening transition was misclassified as Dialog");
}

void TestEveryRuleStaysOnScreen() {
    for (const auto scene : {CtrSingleScreenScene::Unknown, CtrSingleScreenScene::Menu, CtrSingleScreenScene::Course,
                             CtrSingleScreenScene::Pause, CtrSingleScreenScene::Map, CtrSingleScreenScene::MapPause,
                             CtrSingleScreenScene::TitleMenu, CtrSingleScreenScene::Window,
                             CtrSingleScreenScene::Title, CtrSingleScreenScene::FileSelect,
                             CtrSingleScreenScene::FileInfo, CtrSingleScreenScene::PhotoAlbumMenu}) {
        const auto& layout = CtrSingleScreenLayoutFor(scene);
        for (const auto& rule : layout.Regions) {
            const std::string name(rule.Name);
            // A region may reach a few pixels past the screen (a marker at
            // the track's end is drawn partly outside it).
            constexpr float kOutside = 12.0F;
            // The message window drops in from above the screen: its region
            // reaches up as far as the drop.
            // and slides down while it closes, so it reaches below as well.
            // The tab arrow slides in with a new map's tab bar from above.
            const float above = name == "window" ? 262.0F + kOutside : (name == "map_tab_pointer" || name == "map_tabs" || name == "map_tab_bar") ? 40.0F : kOutside;
            const float below = name == "window" ? 52.0F + kOutside : kOutside;
            Require(rule.Region.Valid() && rule.Region.Left >= -kOutside && rule.Region.Top >= -above &&
                        rule.Region.Right <= kCtrLowerScreenWidth + kOutside &&
                        rule.Region.Bottom <= kCtrLowerScreenHeight + below,
                    "region outside the lower screen: " + name);
            if (rule.Placement.Hidden) continue;
            Require(rule.Placement.Scale > 0.1F && rule.Placement.Scale <= 2.0F, "unusable scale: " + name);
            CtrLowerScreenRect onScreen = rule.Region;
            onScreen.Left = std::max(onScreen.Left, 0.0F);
            onScreen.Right = std::min(onScreen.Right, kCtrLowerScreenWidth);
            onScreen.Top = std::max(onScreen.Top, 0.0F);
            onScreen.Bottom = std::min(onScreen.Bottom, kCtrLowerScreenHeight);
            const auto upper = CtrLowerToUpper(CtrSingleScreenViewportFor(rule.Placement), onScreen);
            // A sprite's transparent border may end up past the edge (the
            // map's stop markers are 64-pixel boxes around a 40-pixel disc).
            constexpr float kBorder = 6.0F;
            Require(upper.Left >= -kBorder && upper.Top >= -kBorder && upper.Right <= kCtrUpperScreenWidth + kBorder &&
                        upper.Bottom <= kCtrUpperScreenHeight + kBorder,
                    "region lands outside the upper screen: " + name);
        }
        if (!layout.Default.Hidden) {
            const auto upper = CtrLowerToUpper(CtrSingleScreenViewportFor(layout.Default),
                                               CtrLowerScreenRect{0.0F, 0.0F, 320.0F, 240.0F});
            Require(upper.Left >= 0.0F && upper.Top >= 0.0F && upper.Right <= kCtrUpperScreenWidth &&
                        upper.Bottom <= kCtrUpperScreenHeight,
                    "the default placement puts the lower screen outside the upper one");
        }
    }
}

CtrSingleScreenPlacement Placement(float scale, float anchorX, float anchorY, float targetX, float targetY) {
    CtrSingleScreenPlacement placement;
    placement.Scale = scale;
    placement.AnchorX = anchorX;
    placement.AnchorY = anchorY;
    placement.TargetX = targetX;
    placement.TargetY = targetY;
    return placement;
}

void TestPlacementMath() {
    {
        // The placement that leaves the lower pass where the title draws it:
        // lower pixel (0, 0) is upper pixel (80, 0) in the shared target.
        const auto viewport = CtrSingleScreenViewportFor(Placement(1.0F, 0.0F, 0.0F, 80.0F, 0.0F));
        Require(viewport.HalfWidth == kCtrTargetHalfWidth && viewport.HalfHeight == kCtrLowerTargetHalfHeight &&
                    viewport.CornerX == 0 && viewport.CornerY == 0,
                "the identity placement is not the lower pass's own viewport");
    }
    {
        // Orientation helpers at the corners of the lower viewport.
        const auto topLeft = CtrLowerScreenPointFromNdc(1.0F, 1.0F);
        const auto bottomRight = CtrLowerScreenPointFromNdc(-1.0F, -1.0F);
        Require(topLeft.X == 0.0F && topLeft.Y == 0.0F && bottomRight.X == 320.0F && bottomRight.Y == 240.0F,
                "clip (1, 1) is not the lower screen's top-left corner");
        const auto upper = CtrUpperScreenPointFromTarget(240.0F, 400.0F);
        Require(upper.X == 0.0F && upper.Y == 0.0F, "target (240, 400) is not the upper screen's top-left corner");
    }
    const std::array<CtrSingleScreenPlacement, 6> placements{
        Placement(1.0F, 160.0F, 120.0F, 200.0F, 120.0F), Placement(0.75F, 159.0F, 0.0F, 160.0F, 4.0F),
        Placement(0.4F, 160.0F, 215.0F, 200.0F, 236.0F), Placement(0.6F, 0.0F, 43.0F, 4.0F, 236.0F),
        Placement(1.5F, 160.0F, 120.0F, 200.0F, 120.0F), Placement(0.5F, 320.0F, 240.0F, 400.0F, 240.0F)};
    const std::array<float, 5> samples{-1.0F, -0.4F, 0.0F, 0.3F, 1.0F};
    for (const auto& placement : placements) {
        const auto viewport = CtrSingleScreenViewportFor(placement);
        Require(Near(viewport.HalfWidth, 120.0F * placement.Scale) && Near(viewport.HalfHeight, 160.0F * placement.Scale),
                "viewport half size is not the lower viewport scaled");
        for (const float ndcX : samples) {
            for (const float ndcY : samples) {
                // The pixel the title meant on its lower screen...
                const auto lower = CtrLowerScreenPointFromNdc(ndcX, ndcY);
                // ...is rasterized here with the override viewport...
                const auto target = CtrTargetPointFromNdc(viewport, ndcX, ndcY);
                const auto drawn = CtrUpperScreenPointFromTarget(target.X, target.Y);
                // ...which is what the layout says, exactly,
                const auto mapped = CtrLowerToUpper(viewport, lower);
                Require(Near(drawn.X, mapped.X, 0.01F) && Near(drawn.Y, mapped.Y, 0.01F),
                        "CtrLowerToUpper disagrees with the viewport");
                // and what the placement asked for, to within the rounding of
                // the viewport corner to whole pixels,
                const float wantedX = placement.TargetX + placement.Scale * (lower.X - placement.AnchorX);
                const float wantedY = placement.TargetY + placement.Scale * (lower.Y - placement.AnchorY);
                Require(Near(drawn.X, wantedX, 0.51F) && Near(drawn.Y, wantedY, 0.51F),
                        "the viewport does not honour the placement");
                // and the touch mapping inverts it.
                const auto back = CtrUpperToLower(viewport, mapped);
                Require(Near(back.X, lower.X, 0.01F) && Near(back.Y, lower.Y, 0.01F),
                        "CtrUpperToLower does not invert CtrLowerToUpper");
            }
        }
    }
}

// The upper pass's viewport for a moved piece: what it draws is what the
// placement asks for, also on a widened target.
void TestUpperPlacementMath() {
    struct Case {
        float Scale, AnchorX, AnchorY, TargetX, TargetY;
    };
    for (const Case& c : {Case{1.0F, 0.0F, 0.0F, 0.0F, -56.0F}, Case{0.5F, 394.0F, 32.0F, 394.0F, 36.0F},
                          Case{0.75F, 120.0F, 200.0F, 40.0F, 60.0F}}) {
        CtrUpperScreenPlacement placement;
        placement.Moves = true;
        placement.Scale = c.Scale;
        placement.AnchorX = c.AnchorX;
        placement.AnchorY = c.AnchorY;
        placement.TargetX = c.TargetX;
        placement.TargetY = c.TargetY;
        const auto viewport = CtrUpperScreenViewportFor(placement);
        Require(Near(viewport.HalfWidth, kCtrTargetHalfWidth * c.Scale, 0.001F) &&
                    Near(viewport.HalfHeight, kCtrUpperTargetHalfHeight * c.Scale, 0.001F),
                "the upper viewport is not scaled");
        for (const CtrScreenPoint upper : {CtrScreenPoint{c.AnchorX, c.AnchorY}, CtrScreenPoint{10.0F, 230.0F},
                                           CtrScreenPoint{390.0F, 5.0F}}) {
            // The clip-space point the upper pass draws at `upper`...
            const float ndcX = 1.0F - upper.Y / kCtrTargetHalfWidth;
            const float ndcY = 1.0F - upper.X / kCtrUpperTargetHalfHeight;
            // ...is rasterized here with the moved viewport,
            const auto target = CtrTargetPointFromNdc(viewport, ndcX, ndcY);
            const auto drawn = CtrUpperScreenPointFromTarget(target.X, target.Y);
            const auto mapped = CtrUpperToMovedUpper(viewport, upper);
            Require(Near(drawn.X, mapped.X, 0.01F) && Near(drawn.Y, mapped.Y, 0.01F),
                    "CtrUpperToMovedUpper disagrees with the viewport");
            // which is what the placement asked for, to within the rounding
            // of the corner.
            Require(Near(drawn.X, c.TargetX + c.Scale * (upper.X - c.AnchorX), 0.51F) &&
                        Near(drawn.Y, c.TargetY + c.Scale * (upper.Y - c.AnchorY), 0.51F),
                    "the upper viewport does not honour the placement");
        }
        // Widened target (factor f): the draw's projection row for clip y is
        // multiplied by 1/f and the target's Y axis by f. The anchor must
        // land where an unmoved piece at the target lands.
        for (const float factor : {16.0F / 15.0F, 1.2F}) {
            const auto wide = CtrUpperScreenViewportFor(placement, factor);
            Require(wide.CornerX == viewport.CornerX, "the widened viewport moved along the other axis");
            const auto widenedTargetY = [&](const CtrSingleScreenViewport& v, float upperX) {
                const float ndcY = (1.0F - upperX / kCtrUpperTargetHalfHeight) / factor;
                return factor * (static_cast<float>(v.CornerY) + (ndcY + 1.0F) * v.HalfHeight);
            };
            const CtrSingleScreenViewport unmoved;
            CtrSingleScreenViewport upperPass = unmoved;
            upperPass.HalfHeight = kCtrUpperTargetHalfHeight;
            Require(Near(widenedTargetY(wide, c.AnchorX), widenedTargetY(upperPass, c.TargetX), 0.51F * factor),
                    "on a widened target the anchor does not land on the target");
        }
    }
}

// Akokoo rc.9 item 7: the 3D slider (and with it the game's 3D indicator)
// goes down for good once any post-title scene is seen, even without a Title.
void TestTitleSliderLatch() {
    {
        CtrTitleSliderLatch latch;
        Require(latch.Update(CtrSingleScreenScene::Unknown, true, false), "slider up at boot (parallax on)");
        Require(latch.Update(CtrSingleScreenScene::Dialog, true, false), "boot notice keeps the slider up");
        Require(latch.Update(CtrSingleScreenScene::Title, true, true), "slider up while the title sways");
        Require(!latch.Update(CtrSingleScreenScene::FileSelect, true, false), "slider down after the title");
        Require(!latch.Update(CtrSingleScreenScene::Unknown, true, false), "slider stays down on transitions");
        Require(latch.Update(CtrSingleScreenScene::Title, true, true), "title shown again sways again");
    }
    {
        // A session that never shows a recognised Title (quick resume / save state).
        CtrTitleSliderLatch latch;
        Require(latch.Update(CtrSingleScreenScene::Unknown, true, false), "boot window open");
        Require(!latch.Update(CtrSingleScreenScene::Course, true, false),
                "a course without a recognised title ends the boot window (no 3D indicator)");
        Require(!latch.Update(CtrSingleScreenScene::Unknown, true, false), "and it stays down");
        Require(!latch.Update(CtrSingleScreenScene::Pause, true, false), "pause keeps it down");
    }
    {
        CtrTitleSliderLatch latch;
        Require(!latch.Update(CtrSingleScreenScene::Map, true, false), "world map ends the boot window");
        CtrTitleSliderLatch off;
        Require(!off.Update(CtrSingleScreenScene::Unknown, false, false), "parallax off: slider never up");
    }
    for (const auto scene : {CtrSingleScreenScene::Unknown, CtrSingleScreenScene::Menu,
                             CtrSingleScreenScene::Dialog, CtrSingleScreenScene::Window}) {
        Require(!CtrSceneEndsTitleSliderBootWindow(scene), "pre-title scenes keep the boot window open");
    }
}

} // namespace

void TestWidescreenPlacement() {
    // Reaches both edges: stretched with the picture.
    Require(PlaceCtrWidescreenElement(true, 0.0F, 400.0F) == CtrWidescreenPlacement{true, 0.0F},
            "a full-width layer must stretch");
    // The coin counter and the timer keep their distance from their edge.
    Require(PlaceCtrWidescreenElement(true, 8.0F, 62.0F) == CtrWidescreenPlacement{false, -1.0F},
            "a left HUD piece must follow the left edge");
    Require(PlaceCtrWidescreenElement(true, 318.0F, 393.0F) == CtrWidescreenPlacement{false, 1.0F},
            "a right HUD piece must follow the right edge");
    // The middle, a wide panel and anything unmeasured stay centred.
    Require(PlaceCtrWidescreenElement(true, 160.0F, 240.0F) == CtrWidescreenPlacement{},
            "a centred piece must stay centred");
    Require(PlaceCtrWidescreenElement(true, 20.0F, 300.0F) == CtrWidescreenPlacement{},
            "a wide panel must stay centred");
    Require(PlaceCtrWidescreenElement(false, 8.0F, 62.0F) == CtrWidescreenPlacement{},
            "an unmeasured element must stay centred");
    // In a level the lives and the reserve item follow the right edge, the
    // level label the left one, the Star Medals stay in the middle; menus
    // and the pause panel stay in the middle as one piece.
    const auto side = [](CtrSingleScreenScene scene, float x, float y) {
        CtrLowerScreenElement element;
        element.BoundsKnown = true;
        element.Bounds = {x - 2.0F, y - 2.0F, x + 2.0F, y + 2.0F};
        return PlaceCtrLowerScreenElement(scene, element).WideSide;
    };
    Require(side(CtrSingleScreenScene::Course, 265.0F, 21.0F) == -1.0F, "lives must follow the left edge");
    Require(side(CtrSingleScreenScene::Pause, 52.0F, 21.0F) == 0.0F, "the pause level label must stay centred");
    Require(side(CtrSingleScreenScene::Course, 159.0F, 21.0F) == 1.0F, "Star Medals must follow the right edge");
    Require(side(CtrSingleScreenScene::Course, 130.0F, 70.0F) == -1.0F,
            "the reserve item must follow the left edge");
    Require(side(CtrSingleScreenScene::Menu, 30.0F, 30.0F) == 0.0F, "menu pieces must stay centred");
}

void TestButtonHints() {
    // Map, world 3 selected, Mario/Luigi button shown: L left of the tabs, R
    // right of them and left of the Star Medal total, minus right of the
    // button; all on the picture.
    const auto map = CtrSingleScreenButtonHints(CtrSingleScreenScene::Map, 2, true, 1.0F);
    Require(map.size() == 3U && map[0].Kind == CtrButtonHintKind::L && map[1].Kind == CtrButtonHintKind::R &&
                map[2].Kind == CtrButtonHintKind::Minus,
            "the map's button hints are not L, R and minus");
    // The tab bar's ends on the picture: the first tab's name starts 5 lower
    // pixels into the bar, the bar is 320 wide.
    const auto firstName = UpperRect(CtrSingleScreenScene::Map, kMapTabName);
    const float scale = firstName.Width() / kMapTabName.Bounds.Width();
    const float barLeft = firstName.Left - 5.0F * scale;
    const float barRight = barLeft + 320.0F * scale;
    // L and R flank the centred bottom tab strip cleanly at 5:3 and 16:9.
    Require(map[0].Center.X + map[0].Height * 0.6F <= barLeft + 0.1F &&
                map[0].Center.X - map[0].Height * 0.6F > 100.0F,
            "the L hint overlaps the first tab or is not beside the centred strip");
    Require(map[1].Center.X - map[1].Height * 0.6F >= barRight - 0.1F &&
                map[1].Center.X + map[1].Height * 0.6F < 300.0F,
            "the R hint overlaps the last tab or is not beside the centred strip");
    {
        const float wideFactor = 16.0F / 15.0F;
        const float centred = (wideFactor - 1.0F) * 400.0F * 0.5F;
        const auto wideMap = CtrSingleScreenButtonHints(CtrSingleScreenScene::Map, 2, true, wideFactor);
        Require(wideMap.size() == 3U && Near(wideMap[0].Center.X, centred + map[0].Center.X, 0.05F) &&
                    Near(wideMap[1].Center.X, centred + map[1].Center.X, 0.05F),
                "centred map L/R hints did not stay centred in 16:9");
    }
    const auto firstTab = firstName;
    (void)firstTab;
    Require(std::fabs(map[0].Center.Y - 230.5F) < 1.0F && std::fabs(map[1].Center.Y - 230.5F) < 1.0F,
            "the L/R hints are not on the strip's middle line");
    // At the first world no L, at the last no R, unknown: neither.
    Require(CtrSingleScreenButtonHints(CtrSingleScreenScene::Map, 0, false, 1.0F).size() == 1U &&
                CtrSingleScreenButtonHints(CtrSingleScreenScene::Map, 7, false, 1.0F).size() == 1U &&
                CtrSingleScreenButtonHints(CtrSingleScreenScene::Map, -1, false, 1.0F).empty(),
            "the map's L/R hints ignore the first, the last or an unknown world");
    // Only worlds 1 and 2 unlocked: on world 2 only L is shown (R hides),
    // on world 1 only R is shown; with only world 1 unlocked neither shows.
    {
        const auto w2 = CtrSingleScreenButtonHints(CtrSingleScreenScene::Map, 1, false, 1.0F, 0x03U);
        Require(w2.size() == 1U && w2[0].Kind == CtrButtonHintKind::L,
                "R hint stayed visible on the last unlocked world");
        const auto w1 = CtrSingleScreenButtonHints(CtrSingleScreenScene::Map, 0, false, 1.0F, 0x03U);
        Require(w1.size() == 1U && w1[0].Kind == CtrButtonHintKind::R,
                "R hint missing when world 2 is unlocked");
        Require(CtrSingleScreenButtonHints(CtrSingleScreenScene::Map, 0, false, 1.0F, 0x01U).empty(),
                "L or R hint shown when only one world is unlocked");
        Require(CtrSingleScreenButtonHints(CtrSingleScreenScene::Map, 1, false, 1.0F, 0x00U).empty(),
                "L or R hint shown before the tab bar settled");
    }
    // Unlocked-tab detection from layout text draws (TEV stage 0 foreground
    // tint dark when unlocked, 200/200/200 when locked; stage 1 outline white).
    {
        std::vector<CtrLowerScreenElement> tabDraws;
        for (int tab = 0; tab < 8; ++tab) {
            auto label = Element(static_cast<float>(tab * 40 + 6), 18.0F, static_cast<float>(tab * 40 + 34), 38.0F);
            label.TevStage1Constant = 0x00FFFFFFU;
            if (tab == 1) {
                label.TevStage0Constant = 0xFF000000U; // Decide (selected)
            } else if (tab == 0) {
                label.TevStage0Constant = 0xFF140A00U; // Wait (unlocked)
            } else {
                label.TevStage0Constant = 0xFFC8C8C8U; // Disable (locked)
            }
            tabDraws.push_back(label);
        }
        // Badges and cursor squares must not corrupt the mask.
        auto cursor = Element(40.0F, 0.0F, 80.0F, 40.0F);
        cursor.TevStage1Constant = 0x003CC8EBU;
        cursor.TevStage0Constant = 0xFF50DCFFU;
        tabDraws.push_back(cursor);
        auto badge = Element(11.0F, 2.0F, 27.0F, 18.0F);
        badge.TevStage1Constant = 0x00325A90U;
        badge.TevStage0Constant = 0xFF00E1FFU;
        tabDraws.push_back(badge);
        Require(DetectCtrUnlockedWorldTabMask(tabDraws, 1) == 0x03U,
                "unlocked world tab mask did not match W1+W2 unlocked");
        // While sliding in from above (incomplete 8-tab row), returns 0.
        tabDraws[0].Bounds.Top = -5.0F;
        tabDraws[0].Bounds.Bottom = 15.0F;
        Require(DetectCtrUnlockedWorldTabMask(tabDraws, 1) == 0U,
                "partial sliding tab row should return mask 0");
    }
    // Level: D-pad Up tucked on the bottom-right rim of the bottom-left ring;
    // with 16:9 it keeps its exact distance from the left edge.
    const auto course = CtrSingleScreenButtonHints(CtrSingleScreenScene::Course, -1, false, 1.0F);
    const auto wide = CtrSingleScreenButtonHints(CtrSingleScreenScene::Course, -1, false, 16.0F / 15.0F);
    Require(course.size() == 1U && course[0].Kind == CtrButtonHintKind::DpadUp, "no D-pad hint in a level");
    Require(course[0].Center.X > 30.0F && course[0].Center.X < 65.0F && course[0].Center.Y > 210.0F &&
                course[0].Center.Y < 236.0F,
            "the D-pad hint is not on the bottom-right rim of the bottom-left ring");
    Require(std::fabs(wide[0].Center.X - course[0].Center.X) < 0.01F,
            "the D-pad hint does not keep its distance from the left edge in 16:9");
    Require(CtrSingleScreenButtonHints(CtrSingleScreenScene::Pause, 2, true, 1.0F).empty(),
            "button hints in the pause menu");
}

void TestRc5HudPolish() {
    // 1. Hiding the course timer shifts the 3 Star Medals cleanly up to top-right Row 1
    //    (same TargetY as Lives on the top-left) so no awkward gap remains.
    const CtrLowerScreenElement lives = Element(247.0F, 3.0F, 315.0F, 38.0F);
    const CtrLowerScreenElement medals = Element(116.0F, 3.0F, 206.0F, 38.0F);
    const auto livesPlace = PlaceCtrLowerScreenElement(CtrSingleScreenScene::Course, lives, false);
    const auto medalsNormal = PlaceCtrLowerScreenElement(CtrSingleScreenScene::Course, medals, false);
    const auto medalsHiddenTimer = PlaceCtrLowerScreenElement(CtrSingleScreenScene::Course, medals, true);
    const auto pauseMedalsHiddenTimer = PlaceCtrLowerScreenElement(CtrSingleScreenScene::Pause, medals, true);
    Require(medalsNormal.TargetY > livesPlace.TargetY + 10.0F,
            "with timer visible, Star Medals sit in Row 2 below Timer");
    Require(std::fabs(medalsHiddenTimer.TargetY - livesPlace.TargetY) < 0.01F,
            "with timer hidden, Star Medals lift cleanly to Row 1 level with Lives");
    Require(std::fabs(pauseMedalsHiddenTimer.TargetY - livesPlace.TargetY) < 0.01F,
            "with timer hidden, Pause keeps Star Medals anchored in Row 1");

    // 2. Coin pickup starburst glow (-16.4,-21.4)-(51.4,46.4) is inside kCourseCoinsUpperRegion
    //    and moves identically to the coin counter glyphs.
    const auto coinGlyph = PlaceCtrUpperScreenElement(
        CtrSingleScreenScene::Course, CtrLowerScreenRect{5.5F, 2.0F, 66.0F, 31.0F}, 32U, 32U);
    const auto coinShine = PlaceCtrUpperScreenElement(
        CtrSingleScreenScene::Course, CtrLowerScreenRect{-16.4F, -21.4F, 51.4F, 46.4F}, 32U, 32U);
    Require(coinGlyph.Moves && coinShine.Moves &&
                std::fabs(coinShine.Scale - coinGlyph.Scale) < 0.001F &&
                std::fabs(coinShine.TargetX - coinGlyph.TargetX) < 0.01F &&
                std::fabs(coinShine.TargetY - coinGlyph.TargetY) < 0.01F,
            "coin pickup starburst moves and scales identically to the coin counter");

    // 3. Course Clear -> yellow wipe (Unknown right after Course): HUD stays pinned at compact
    //    Course size at the top of the screen, glides smoothly to 1.0x towards the result tally,
    //    and never perturbs respawn Mario xN centred at y ~ 120.
    const auto clearStart = PlaceCtrUpperScreenElement(
        CtrSingleScreenScene::Unknown, CtrLowerScreenRect{5.5F, 2.0F, 66.0F, 31.0F}, 32U, 256U, false, false, true);
    const auto clearMid = PlaceCtrUpperScreenElement(
        CtrSingleScreenScene::Unknown, CtrLowerScreenRect{5.5F, 44.0F, 66.0F, 73.0F}, 32U, 256U, false, false, true);
    const auto clearEnd = PlaceCtrUpperScreenElement(
        CtrSingleScreenScene::Unknown, CtrLowerScreenRect{5.5F, 90.0F, 66.0F, 119.0F}, 32U, 256U, false, false, true);
    Require(clearStart.Moves && std::fabs(clearStart.Scale - coinGlyph.Scale) < 0.001F,
            "Course Clear yellow wipe keeps Coins pinned at compact HUD scale at the top");
    Require(clearMid.Moves && clearMid.Scale > coinGlyph.Scale && clearMid.Scale < 1.0F,
            "Course Clear Coins smoothly scales up during centre tally glide");
    Require(!clearEnd.Moves, "Course Clear Coins reaches native 1.0x at tally position");
}

void TestHudScale() {
    // 1. Clamping, preset lookup, and config token parsing.
    Require(Near(ClampCtrHudScale(0.10F), kCtrHudMinScale) && Near(ClampCtrHudScale(0.75F), 0.75F) &&
                Near(ClampCtrHudScale(1.00F), 1.00F) && Near(ClampCtrHudScale(1.35F), 1.35F) &&
                Near(ClampCtrHudScale(2.50F), kCtrHudMaxScale) &&
                Near(ClampCtrHudScale(std::bit_cast<float>(0x7FC00000U)), 1.00F) &&
                Near(ClampCtrHudScale(std::bit_cast<float>(0xFF800000U)), kCtrHudMinScale) &&
                Near(ClampCtrHudScale(std::bit_cast<float>(0x7F800000U)), kCtrHudMaxScale),
            "ClampCtrHudScale did not clamp finite and non-finite inputs cleanly");

    Require(Near(CtrHudScaleForIndex(0U), 0.85F) && Near(CtrHudScaleForIndex(1U), 1.00F) &&
                Near(CtrHudScaleForIndex(2U), 1.15F) && Near(CtrHudScaleForIndex(3U), 1.25F) &&
                Near(CtrHudScaleForIndex(4U), 1.00F) && Near(CtrHudScaleForIndex(99U), 1.00F),
            "CtrHudScaleForIndex returned unexpected preset values");

    Require(ParseCtrHudScaleIndex("compact") == 0U && ParseCtrHudScaleIndex("  SMALL \n") == 0U &&
                ParseCtrHudScaleIndex("0") == 0U && ParseCtrHudScaleIndex("0.85") == 0U &&
                ParseCtrHudScaleIndex("85") == 0U && ParseCtrHudScaleIndex("85%") == 0U &&
                ParseCtrHudScaleIndex("0.5") == 0U,
            "ParseCtrHudScaleIndex failed on Compact inputs");
    Require(ParseCtrHudScaleIndex("normal") == 1U && ParseCtrHudScaleIndex("DEFAULT") == 1U &&
                ParseCtrHudScaleIndex("1") == 1U && ParseCtrHudScaleIndex("1.0") == 1U &&
                ParseCtrHudScaleIndex("100") == 1U && ParseCtrHudScaleIndex("100%") == 1U &&
                ParseCtrHudScaleIndex("") == 1U && ParseCtrHudScaleIndex("   ") == 1U &&
                ParseCtrHudScaleIndex("invalid") == 1U && ParseCtrHudScaleIndex("-1") == 1U &&
                ParseCtrHudScaleIndex("0.0") == 1U && ParseCtrHudScaleIndex("1.2abc") == 1U,
            "ParseCtrHudScaleIndex failed on Normal or default-fallback inputs");
    Require(ParseCtrHudScaleIndex("large") == 2U && ParseCtrHudScaleIndex("Big") == 2U &&
                ParseCtrHudScaleIndex("2") == 2U && ParseCtrHudScaleIndex("1.15") == 2U &&
                ParseCtrHudScaleIndex("115") == 2U && ParseCtrHudScaleIndex("115%") == 2U,
            "ParseCtrHudScaleIndex failed on Large inputs");
    Require(ParseCtrHudScaleIndex("xlarge") == 3U && ParseCtrHudScaleIndex("extra_large") == 3U &&
                ParseCtrHudScaleIndex(" Extra Large\t") == 3U && ParseCtrHudScaleIndex("extra-large") == 3U &&
                ParseCtrHudScaleIndex("3") == 3U && ParseCtrHudScaleIndex("1.25") == 3U &&
                ParseCtrHudScaleIndex("125") == 3U && ParseCtrHudScaleIndex("125%") == 3U &&
                ParseCtrHudScaleIndex("2.0") == 3U,
            "ParseCtrHudScaleIndex failed on Extra large inputs");

    // 2. Corner-anchored target scaling helper (inside safe margin scales; outside stays fixed).
    {
        for (const float s : {0.85F, 1.00F, 1.15F, 1.25F}) {
            const auto tlCorner = ScaleCtrHudCornerTarget(16.0F, 9.0F, -1.0F, s);
            const auto trCorner = ScaleCtrHudCornerTarget(384.0F, 9.0F, 1.0F, s);
            const auto tcCorner = ScaleCtrHudCornerTarget(200.0F, 9.0F, 0.0F, s);
            const auto blCorner = ScaleCtrHudCornerTarget(16.0F, 231.0F, -1.0F, s);
            const auto brCorner = ScaleCtrHudCornerTarget(384.0F, 231.0F, 1.0F, s);
            Require(Near(tlCorner.X, 16.0F) && Near(tlCorner.Y, 9.0F) && Near(trCorner.X, 384.0F) &&
                        Near(trCorner.Y, 9.0F) && Near(tcCorner.X, 200.0F) && Near(tcCorner.Y, 9.0F) &&
                        Near(blCorner.X, 16.0F) && Near(blCorner.Y, 231.0F) && Near(brCorner.X, 384.0F) &&
                        Near(brCorner.Y, 231.0F),
                    "safe-margin corners must stay pinned under ScaleCtrHudCornerTarget");
        }
        const auto tlIn = ScaleCtrHudCornerTarget(26.0F, 18.0F, -1.0F, 1.25F);
        Require(Near(tlIn.X, 28.5F) && Near(tlIn.Y, 20.25F), "top-left interior target did not scale away from (16,9)");
        const auto trIn = ScaleCtrHudCornerTarget(374.0F, 36.5F, 1.0F, 1.25F);
        Require(Near(trIn.X, 371.5F) && Near(trIn.Y, 43.375F),
                "top-right interior target did not scale away from (384,9)");
        const auto brIn = ScaleCtrHudCornerTarget(364.0F, 211.0F, 1.0F, 1.25F);
        Require(Near(brIn.X, 359.0F) && Near(brIn.Y, 206.0F),
                "bottom-right interior target did not scale away from (384,231)");
        const auto tightLeft = ScaleCtrHudCornerTarget(4.0F, 4.0F, -1.0F, 1.25F);
        const auto tightRight = ScaleCtrHudCornerTarget(396.0F, 6.0F, 1.0F, 1.25F);
        const auto tightBottom = ScaleCtrHudCornerTarget(10.0F, 236.0F, -1.0F, 1.25F);
        Require(Near(tightLeft.X, 4.0F) && Near(tightLeft.Y, 4.0F) && Near(tightRight.X, 396.0F) &&
                    Near(tightRight.Y, 6.0F) && Near(tightBottom.X, 10.0F) && Near(tightBottom.Y, 236.0F),
                "tight-margin points outside the safe area must stay untouched");
        const auto clampedHi = ScaleCtrHudCornerTarget(26.0F, 18.0F, -1.0F, 5.0F);
        const auto maxHi = ScaleCtrHudCornerTarget(26.0F, 18.0F, -1.0F, kCtrHudMaxScale);
        Require(Near(clampedHi.X, maxHi.X) && Near(clampedHi.Y, maxHi.Y),
                "ScaleCtrHudCornerTarget must clamp hudScale to kCtrHudMaxScale");
    }

    const auto upperRectAt = [](CtrSingleScreenScene scene, const CtrLowerScreenElement& element, float hudScale,
                                bool courseTimerHidden = false) {
        const auto p = PlaceCtrLowerScreenElement(scene, element, courseTimerHidden, hudScale);
        Require(!p.Hidden, "expected scaled lower element to be visible");
        return CtrLowerToUpper(CtrSingleScreenViewportFor(p), element.Bounds);
    };
    const auto movedUpperRectAt = [](CtrSingleScreenScene scene, const CtrLowerScreenRect& piece, float hudScale,
                                     uint16_t texW = 0U, uint16_t texH = 0U) {
        const auto p = PlaceCtrUpperScreenElement(scene, piece, texW, texH, false, false, false, hudScale);
        Require(p.Moves, "expected scaled upper element to move");
        const auto vp = CtrUpperScreenViewportFor(p);
        const auto tl = CtrUpperToMovedUpper(vp, {piece.Left, piece.Top});
        const auto br = CtrUpperToMovedUpper(vp, {piece.Right, piece.Bottom});
        return CtrLowerScreenRect{tl.X, tl.Y, br.X, br.Y};
    };

    // 3. Course, Pause, World Map, MapPause, and Button Hints across all presets + clamped extremes.
    for (const float rawScale : {0.50F, 0.85F, 1.00F, 1.15F, 1.25F, 2.00F}) {
        const float s = ClampCtrHudScale(rawScale);
        const float row1Y = 9.0F + 9.0F * s;
        const float row2Y = 9.0F + 28.5F * s;

        // Course: zero Row 1 / Row 2 overlap and flush margins.
        const auto livesPlace = PlaceCtrLowerScreenElement(CtrSingleScreenScene::Course, kLives, false, rawScale);
        const auto medalsPlace = PlaceCtrLowerScreenElement(CtrSingleScreenScene::Course, kStarMedals, false, rawScale);
        const auto medalsNoTimer = PlaceCtrLowerScreenElement(CtrSingleScreenScene::Course, kStarMedals, true, rawScale);
        const auto coinsPlace = PlaceCtrUpperScreenElement(CtrSingleScreenScene::Course, kUpperCoins, 32U, 256U, false,
                                                           false, false, rawScale);
        const auto shinePlace = PlaceCtrUpperScreenElement(CtrSingleScreenScene::Course,
                                                           CtrLowerScreenRect{-16.4F, -21.4F, 51.4F, 46.4F}, 32U, 32U,
                                                           false, false, false, rawScale);
        const auto timerPlace = PlaceCtrUpperScreenElement(CtrSingleScreenScene::Course, kUpperTimer, 32U, 256U, false,
                                                           false, false, rawScale);
        Require(Near(livesPlace.Scale, 0.58F * s, 1e-4F) && Near(livesPlace.TargetX, 16.0F) &&
                    Near(livesPlace.TargetY, row1Y),
                "Course Lives did not scale cleanly on Row 1 left");
        Require(Near(coinsPlace.Scale, 0.58F * s, 1e-4F) && Near(coinsPlace.TargetX, 16.0F) &&
                    Near(coinsPlace.TargetY, row2Y) && Near(shinePlace.Scale, coinsPlace.Scale, 1e-4F) &&
                    Near(shinePlace.TargetY, coinsPlace.TargetY),
                "Course Coins or coin starburst did not scale cleanly on Row 2 left");
        Require(Near(timerPlace.Scale, 0.62F * s, 1e-4F) && Near(timerPlace.TargetX, 384.0F) &&
                    Near(timerPlace.TargetY, row1Y),
                "Course Timer did not scale cleanly on Row 1 right");
        Require(Near(medalsPlace.Scale, 0.58F * s, 1e-4F) && Near(medalsPlace.TargetX, 384.0F) &&
                    Near(medalsPlace.TargetY, row2Y) && Near(medalsNoTimer.TargetY, row1Y),
                "Course Star Medals did not scale cleanly or lift to Row 1 when timer is hidden");

        const auto lives = upperRectAt(CtrSingleScreenScene::Course, kLives, rawScale);
        const auto coins = movedUpperRectAt(CtrSingleScreenScene::Course, kUpperCoins, rawScale, 32U, 256U);
        const auto timer = movedUpperRectAt(CtrSingleScreenScene::Course, kUpperTimer, rawScale, 32U, 256U);
        const auto medals = upperRectAt(CtrSingleScreenScene::Course, kStarMedals, rawScale);
        const float expectedCoinsLeft = 16.0F + (kUpperCoins.Left - 3.0F) * (0.58F * s);
        Require(coins.Top > lives.Bottom && Near(coins.Left, expectedCoinsLeft, 0.75F),
                "Course Lives and Coins overlap or lost icon-centre alignment under HUD scale");
        Require(medals.Top > timer.Bottom && Near(timer.Right, 384.0F, 0.75F) && Near(medals.Right, 384.0F, 0.75F),
                "Course Timer and Star Medals overlap or lost flush-right alignment under HUD scale");

        // Reserve item 2D ring & PlaceCtrReserveItem match and clear bottom FPS pill (y <= 226).
        const auto reserveOpt = PlaceCtrReserveItem(CtrSingleScreenScene::Course, rawScale);
        const auto reserveRulePlace =
            PlaceCtrLowerScreenElement(CtrSingleScreenScene::Course, kReserveRing, false, rawScale);
        Require(reserveOpt.has_value() && Near(reserveOpt->Scale, reserveRulePlace.Scale, 1e-5F) &&
                    Near(reserveOpt->TargetX, reserveRulePlace.TargetX, 1e-4F) &&
                    Near(reserveOpt->TargetY, reserveRulePlace.TargetY, 1e-4F),
                "PlaceCtrReserveItem disagrees with Course reserve_item rule");
        const float expectedReserveScale = 0.21F * s;
        const float expectedReserveRadius = 77.0F * expectedReserveScale;
        Require(Near(reserveOpt->Scale, expectedReserveScale, 1e-5F) &&
                    Near(reserveOpt->TargetX - expectedReserveRadius, 16.0F, 1e-3F) &&
                    Near(reserveOpt->TargetY + expectedReserveRadius, 226.0F, 1e-3F),
                "Reserve Item left edge (16) or bottom clearance (226) drifted under HUD scale");
        const auto reserveRect = upperRectAt(CtrSingleScreenScene::Course, kReserveRing, rawScale);
        Require(Near(reserveRect.Left, 16.0F, 0.6F) && Near(reserveRect.Bottom, 226.0F, 0.6F),
                "Reserve Item rendered bounds drifted from (16, 226)");
        Require(!PlaceCtrReserveItem(CtrSingleScreenScene::Pause, rawScale).has_value() &&
                    !PlaceCtrReserveItem(CtrSingleScreenScene::Map, rawScale).has_value(),
                "non-Course scenes must not return a reserve item placement");

        // Course D-pad Up hint scales with ring (~30% larger handheld badge) and
        // strictly clears bottom <= 226.0F without overlapping the reserve item center.
        const auto courseHints =
            CtrSingleScreenButtonHints(CtrSingleScreenScene::Course, -1, false, 1.0F, 0xFFU, rawScale);
        const float hintDx = courseHints[0].Center.X - reserveOpt->TargetX;
        const float hintDy = courseHints[0].Center.Y - reserveOpt->TargetY;
        const float hintDistFromCenter = std::hypot(hintDx, hintDy);
        Require(courseHints.size() == 1U && courseHints[0].Kind == CtrButtonHintKind::DpadUp &&
                    Near(courseHints[0].Height, 9.6F * s, 1e-3F) &&
                    courseHints[0].Center.Y + courseHints[0].Height * 0.5F <= 226.0F &&
                    hintDistFromCenter >= expectedReserveRadius,
                "Course D-pad Up hint did not scale cleanly, overlapped item interior, or crossed y = 226");

        // Course Clear smoothstep eases from scaled HUD to native 1.0x.
        const auto clearTopCoins = PlaceCtrUpperScreenElement(CtrSingleScreenScene::Unknown, kUpperCoins, 32U, 256U,
                                                              false, false, true, rawScale);
        const auto clearMidCoins = PlaceCtrUpperScreenElement(
            CtrSingleScreenScene::Unknown, CtrLowerScreenRect{5.5F, 44.0F, 66.0F, 73.0F}, 32U, 256U, false, false, true,
            rawScale);
        const auto clearTopTimer = PlaceCtrUpperScreenElement(CtrSingleScreenScene::Unknown, kUpperTimer, 32U, 256U,
                                                              false, false, true, rawScale);
        Require(clearTopCoins.Moves && Near(clearTopCoins.Scale, 0.58F * s, 1e-4F) &&
                    Near(clearTopCoins.TargetY, row2Y) && clearMidCoins.Moves &&
                    clearMidCoins.Scale > clearTopCoins.Scale && clearMidCoins.Scale < 1.0F,
                "Course Clear Coins smoothstep did not start from scaled HUD");
        Require(clearTopTimer.Moves && Near(clearTopTimer.Scale, 0.62F * s, 1e-4F) &&
                    Near(clearTopTimer.TargetY, row1Y),
                "Course Clear Timer smoothstep did not start from scaled HUD");

        // Pause level label scales, while pause panel & PAUSE title stay unscaled.
        const auto pauseLabelPlace =
            PlaceCtrLowerScreenElement(CtrSingleScreenScene::Pause, Layered(kLevelLabel, 2), false, rawScale);
        Require(Near(pauseLabelPlace.Scale, 0.60F * s, 1e-4F) && Near(pauseLabelPlace.TargetX, 200.0F) &&
                    Near(pauseLabelPlace.TargetY, row1Y),
                "Pause level label did not scale cleanly");

        // World Map: upper counters, track, reserve slot, and capped tabs.
        const auto mapWorld = movedUpperRectAt(CtrSingleScreenScene::Map, kUpperMapWorldLabel, rawScale);
        const auto mapMedalsCourse = PlaceCtrUpperScreenElement(
            CtrSingleScreenScene::Map, CtrLowerScreenRect{150.0F, 4.0F, 250.0F, 38.0F}, 0U, 0U, false, false, false,
            rawScale);
        const auto mapLives = movedUpperRectAt(CtrSingleScreenScene::Map, kUpperMapLives, rawScale);
        const auto mapTotal = movedUpperRectAt(CtrSingleScreenScene::Map, kUpperMapMedalTotal, rawScale);
        const auto mapSlot = movedUpperRectAt(CtrSingleScreenScene::Map, kUpperMapSlot, rawScale);
        const auto mapSlotShadow = movedUpperRectAt(CtrSingleScreenScene::Map, kUpperMapSlotShadow, rawScale);
        const auto mapStopLabel = upperRectAt(CtrSingleScreenScene::Map, kMapStopLabel, rawScale);
        Require(mapMedalsCourse.Moves && Near(mapMedalsCourse.Scale, 0.56F * s, 1e-4F) &&
                    Near(mapMedalsCourse.TargetX, 200.0F) && Near(mapMedalsCourse.TargetY, row1Y),
                "Map course medals did not scale on Row 1 centre");
        Require(mapTotal.Top > mapLives.Bottom,
                "Map Total Medals overlaps Map Lives under HUD scale");
        Require(mapStopLabel.Top >= mapWorld.Bottom - (s < 0.85F ? 1.0F : 0.0F),
                "Map Track overlaps World Label under HUD scale");
        Require(Near(mapSlot.Left, 16.0F, 0.8F) && Near(mapSlot.Bottom, 212.0F, 0.8F) &&
                    mapSlotShadow.Bottom < 220.0F,
                "Map Reserve Slot drifted from fixed bottom-left (16, 212) or intruded into bottom strip");

        // Map Tabs capped at 0.50F so tabs stay strictly inside y = [220, 240] and centred.
        const float expectedTabsScale = std::min(0.45F * s, 0.50F);
        const auto tabPlace = PlaceCtrLowerScreenElement(CtrSingleScreenScene::Map, kMapSelectedTab, false, rawScale);
        const auto ptrPlace = PlaceCtrLowerScreenElement(CtrSingleScreenScene::Map, kMapTabPointer, false, rawScale);
        Require(Near(tabPlace.Scale, expectedTabsScale, 1e-4F) && Near(ptrPlace.Scale, expectedTabsScale, 1e-4F) &&
                    Near(tabPlace.TargetX, (400.0F - 320.0F * expectedTabsScale) * 0.5F, 1e-3F) &&
                    Near(ptrPlace.TargetX, tabPlace.TargetX, 1e-3F),
                "Map Tabs or pointer did not cap at 0.50F or stay centred");
        for (const auto& piece : {kMapSelectedTab, kMapTabName, kMapTabGlyph, kMapTabBadge}) {
            const auto tabRect = upperRectAt(CtrSingleScreenScene::Map, piece, rawScale);
            Require(tabRect.Top >= 220.0F - 0.1F && tabRect.Bottom <= 240.0F + 0.1F,
                    "Map Tab piece left y = [220, 240] white strip under HUD scale");
        }
        const auto mapHints =
            CtrSingleScreenButtonHints(CtrSingleScreenScene::Map, 2, true, 1.0F, 0xFFU, rawScale);
        Require(mapHints.size() == 3U && mapHints[0].Kind == CtrButtonHintKind::L &&
                    mapHints[1].Kind == CtrButtonHintKind::R && mapHints[2].Kind == CtrButtonHintKind::Minus,
                "Map hints missing L/R/Minus under HUD scale");
        const float tabsLeft = (400.0F - 320.0F * expectedTabsScale) * 0.5F;
        const float tabsRight = tabsLeft + 320.0F * expectedTabsScale;
        Require(mapHints[0].Center.X + mapHints[0].Height * 0.6F <= tabsLeft + 0.05F &&
                    mapHints[1].Center.X - mapHints[1].Height * 0.6F >= tabsRight - 0.05F &&
                    mapHints[0].Center.Y - mapHints[0].Height * 0.5F >= 220.0F &&
                    mapHints[0].Center.Y + mapHints[0].Height * 0.5F <= 240.0F,
                "Map L/R hints overlapped scaled tabs or left y = [220, 240]");
        const float expectedButtonRight = 16.0F + 0.36F * s * (318.0F - 8.0F);
        Require(mapHints[2].Center.X - mapHints[2].Height * 0.5F >= expectedButtonRight &&
                    Near(mapHints[2].Height, 9.0F * s, 1e-3F),
                "Map Minus hint did not follow scaled map_track");
    }

    // 4. Pause/MapPause panels, PAUSE titles, FileSelect, PhotoAlbum, Window, and Dialog stay UNSCALED.
    const auto sameLower = [](const CtrSingleScreenPlacement& a, const CtrSingleScreenPlacement& b) {
        return a.Hidden == b.Hidden && Near(a.Scale, b.Scale) && Near(a.TargetX, b.TargetX) &&
               Near(a.TargetY, b.TargetY);
    };
    const auto sameUpper = [](const CtrUpperScreenPlacement& a, const CtrUpperScreenPlacement& b) {
        return a.Moves == b.Moves && a.Hidden == b.Hidden && Near(a.Scale, b.Scale) &&
               Near(a.TargetX, b.TargetX) && Near(a.TargetY, b.TargetY);
    };
    for (const float s : {0.85F, 1.25F}) {
        Require(sameLower(PlaceCtrLowerScreenElement(CtrSingleScreenScene::Pause, kPauseRowTop, false, s),
                          PlaceCtrLowerScreenElement(CtrSingleScreenScene::Pause, kPauseRowTop, false, 1.0F)) &&
                    sameLower(PlaceCtrLowerScreenElement(CtrSingleScreenScene::MapPause, kTwoRowTop, false, s),
                              PlaceCtrLowerScreenElement(CtrSingleScreenScene::MapPause, kTwoRowTop, false, 1.0F)) &&
                    sameLower(PlaceCtrLowerScreenElement(CtrSingleScreenScene::FileSelect, kFileRowA, false, s),
                              PlaceCtrLowerScreenElement(CtrSingleScreenScene::FileSelect, kFileRowA, false, 1.0F)) &&
                    sameLower(PlaceCtrLowerScreenElement(CtrSingleScreenScene::PhotoAlbumMenu, kFileBackButton, false, s),
                              PlaceCtrLowerScreenElement(CtrSingleScreenScene::PhotoAlbumMenu, kFileBackButton, false, 1.0F)) &&
                    sameLower(PlaceCtrLowerScreenElement(CtrSingleScreenScene::Window, InWindow(kWindowFrame), false, s),
                              PlaceCtrLowerScreenElement(CtrSingleScreenScene::Window, InWindow(kWindowFrame), false, 1.0F)),
                "Pause panels or non-HUD overlays scaled unexpectedly");
        auto dialogStrip = Layered(Element(-40.0F, 220.0F, 360.0F, 240.0F), 3);
        dialogStrip.AfterDimOverlay = true;
        Require(sameLower(PlaceCtrLowerScreenElement(CtrSingleScreenScene::Dialog, dialogStrip, false, s),
                          PlaceCtrLowerScreenElement(CtrSingleScreenScene::Dialog, dialogStrip, false, 1.0F)),
                "Dialog overlay scaled unexpectedly");
        Require(sameUpper(PlaceCtrUpperScreenElement(CtrSingleScreenScene::Pause, kUpperPauseTitle, 0U, 0U, false, false,
                                                     false, s),
                          PlaceCtrUpperScreenElement(CtrSingleScreenScene::Pause, kUpperPauseTitle, 0U, 0U, false, false,
                                                     false, 1.0F)) &&
                    sameUpper(PlaceCtrUpperScreenElement(CtrSingleScreenScene::MapPause, kUpperPauseTitle, 0U, 0U, false,
                                                         false, false, s),
                              PlaceCtrUpperScreenElement(CtrSingleScreenScene::MapPause, kUpperPauseTitle, 0U, 0U, false,
                                                         false, false, 1.0F)) &&
                    sameUpper(PlaceCtrUpperScreenElement(CtrSingleScreenScene::FileSelect,
                                                         CtrLowerScreenRect{53.7F, 11.3F, 362.7F, 211.5F}, 0U, 0U, false,
                                                         false, false, s),
                              PlaceCtrUpperScreenElement(CtrSingleScreenScene::FileSelect,
                                                         CtrLowerScreenRect{53.7F, 11.3F, 362.7F, 211.5F}, 0U, 0U, false,
                                                         false, false, 1.0F)),
                "PAUSE title or FileSelect logo scaled unexpectedly");
    }
}

void TestHideHudLayout() {
    // 1. Course with hideHud=true hides Coins (and coin shine) and Timer,
    //    while Pause and Course Clear tally stay visible.
    const auto courseCoins =
        PlaceCtrUpperScreenElement(CtrSingleScreenScene::Course, kUpperCoins, 32U, 256U, false, false, false, 1.0F, true);
    const auto courseCoinShine = PlaceCtrUpperScreenElement(
        CtrSingleScreenScene::Course, CtrLowerScreenRect{-12.0F, -18.0F, 48.0F, 44.0F}, 32U, 32U, false, false, false,
        1.0F, true);
    const auto courseTimer =
        PlaceCtrUpperScreenElement(CtrSingleScreenScene::Course, kUpperTimer, 32U, 256U, false, false, false, 1.0F, true);
    Require(courseCoins.Hidden && !courseCoins.Moves, "HideHud did not hide Course Coins");
    Require(courseCoinShine.Hidden && !courseCoinShine.Moves, "HideHud did not hide Course coin shine");
    Require(courseTimer.Hidden && !courseTimer.Moves, "HideHud did not hide Course Timer");

    const auto pauseCoins =
        PlaceCtrUpperScreenElement(CtrSingleScreenScene::Pause, kUpperCoins, 32U, 256U, false, false, false, 1.0F, true);
    const auto pauseTimer =
        PlaceCtrUpperScreenElement(CtrSingleScreenScene::Pause, kUpperTimer, 32U, 256U, false, false, false, 1.0F, true);
    const auto pauseTitle =
        PlaceCtrUpperScreenElement(CtrSingleScreenScene::Pause, kUpperPauseTitle, 0U, 0U, false, false, false, 1.0F, true);
    Require(!pauseCoins.Hidden && pauseCoins.Moves && !pauseTimer.Hidden && pauseTimer.Moves &&
                !pauseTitle.Hidden && pauseTitle.Moves,
            "HideHud must never hide Pause HUD or PAUSE title");

    // Course Clear result transition (Unknown + courseResultTransition=true) stays visible.
    const auto clearCoins = PlaceCtrUpperScreenElement(CtrSingleScreenScene::Unknown, kUpperCoins, 32U, 256U, false,
                                                       false, true, 1.0F, true);
    const auto clearTimer = PlaceCtrUpperScreenElement(CtrSingleScreenScene::Unknown, kUpperTimer, 32U, 256U, false,
                                                       false, true, 1.0F, true);
    Require(!clearCoins.Hidden && clearCoins.Moves && !clearTimer.Hidden && clearTimer.Moves,
            "HideHud must never hide Course Clear tally counters");

    // Window/Dialog over Course (coveredByWindow=true) does not hide HUD either.
    const auto coveredCoins =
        PlaceCtrUpperScreenElement(CtrSingleScreenScene::Course, kUpperCoins, 32U, 256U, true, false, false, 1.0F, true);
    Require(!coveredCoins.Hidden && coveredCoins.Moves,
            "HideHud must not apply while covered by a confirmation window or dialog");

    // 2. Map with hideHud=true hides World Label, Course Medals, Lives, Reserve Slot,
    //    Medal Total, and bottom white strip, while leaving fullscreen backdrop and MapPause visible.
    const CtrLowerScreenRect mapCourseMedals{150.0F, 4.0F, 250.0F, 38.0F};
    for (const auto& rect :
         {kUpperMapWorldLabel, mapCourseMedals, kUpperMapLives, kUpperMapSlot, kUpperMapMedalTotal, kUpperMapStrip}) {
        const auto placed =
            PlaceCtrUpperScreenElement(CtrSingleScreenScene::Map, rect, 0U, 0U, false, false, false, 1.0F, true);
        Require(placed.Hidden && !placed.Moves, "HideHud did not hide a Map upper HUD piece");
    }
    const auto fullBackdrop = PlaceCtrUpperScreenElement(
        CtrSingleScreenScene::Map, CtrLowerScreenRect{0.0F, 0.0F, 400.0F, 240.0F}, 0U, 0U, false, false, false, 1.0F,
        true);
    Require(!fullBackdrop.Hidden && !fullBackdrop.Moves, "HideHud must not hide a fullscreen Map backdrop");

    for (const auto& rect : {kUpperMapWorldLabel, mapCourseMedals, kUpperMapLives, kUpperMapSlot, kUpperMapMedalTotal}) {
        const auto placed =
            PlaceCtrUpperScreenElement(CtrSingleScreenScene::MapPause, rect, 0U, 0U, false, false, false, 1.0F, true);
        Require(!placed.Hidden && placed.Moves, "HideHud must never hide MapPause HUD");
    }
    const auto mapPauseStrip = PlaceCtrUpperScreenElement(
        CtrSingleScreenScene::MapPause, kUpperMapStrip, 0U, 0U, false, false, false, 1.0F, true);
    const auto mapPauseTitle = PlaceCtrUpperScreenElement(
        CtrSingleScreenScene::MapPause, kUpperPauseTitle, 0U, 0U, false, false, false, 1.0F, true);
    Require(!mapPauseStrip.Hidden && !mapPauseTitle.Hidden && mapPauseTitle.Moves,
            "HideHud must never hide MapPause strip or PAUSE title");

    // 3. FileSelect / FileInfo logos stay visible.
    const CtrLowerScreenRect logo{53.7F, 11.3F, 362.7F, 211.5F};
    Require(!PlaceCtrUpperScreenElement(CtrSingleScreenScene::FileSelect, logo, 0U, 0U, false, false, false, 1.0F, true)
                 .Hidden &&
                !PlaceCtrUpperScreenElement(CtrSingleScreenScene::FileInfo, logo, 0U, 0U, false, false, false, 1.0F, true)
                     .Hidden,
            "HideHud must never hide FileSelect or FileInfo logo");
}

void TestHardwarePolishLayout() {
    // 1. #16 Ringless Course continuation on flagpole grab (only when previousScene == Course).
    {
        const std::vector<CtrLowerScreenElement> ringless{kBackdrop, kLevelLabel, kStarMedals, kLives};
        Require(ClassifyCtrSingleScreenScene(ringless) == CtrSingleScreenScene::Unknown,
                "ringless status strip without prior Course must remain Unknown");
        Require(ClassifyCtrSingleScreenScene(ringless, CtrSingleScreenScene::Course) == CtrSingleScreenScene::Course,
                "ringless status strip must continue Course on flagpole grab");

        const CtrLowerScreenElement shrinkingRing = Element(128.0F, 99.0F, 192.0F, 163.0F);
        const std::vector<CtrLowerScreenElement> shrinking{kBackdrop, kLives, shrinkingRing};
        Require(ClassifyCtrSingleScreenScene(shrinking, CtrSingleScreenScene::Course) == CtrSingleScreenScene::Course,
                "shrinking reserve ring with status strip must continue Course");

        auto capture = Element(-80.0F, 0.0F, 400.0F, 240.0F);
        capture.TextureWidth = 256U;
        capture.TextureHeight = 512U;
        capture.VertexCount = 6U;
        const std::vector<CtrLowerScreenElement> withCapture{capture, kLevelLabel, kStarMedals, kLives};
        Require(ClassifyCtrSingleScreenScene(withCapture, CtrSingleScreenScene::Course) ==
                    CtrSingleScreenScene::Unknown,
                "wipe frame capture must exit ringless Course immediately");

        const std::vector<CtrLowerScreenElement> onlyBackdrop{kBackdrop};
        Require(ClassifyCtrSingleScreenScene(onlyBackdrop, CtrSingleScreenScene::Course) ==
                    CtrSingleScreenScene::Unknown,
                "empty wipe backdrop must exit Course");
        Require(ClassifyCtrSingleScreenScene(MapElements(), CtrSingleScreenScene::Course) == CtrSingleScreenScene::Map,
                "Map must never stay stuck in Course");
    }

    // 2. #19 Strict scope overlay detection: requires enabled 64x64 texture AND oversized full-height bounds.
    {
        const CtrLowerScreenRect telescopeL{-6.0F, -33.0F, 306.0F, 274.0F};
        const CtrLowerScreenRect telescopeR{94.0F, -33.0F, 406.0F, 274.0F};
        const CtrLowerScreenRect cannon{-30.0F, -110.0F, 430.0F, 350.0F};
        Require(IsCtrUpperScreenScopeOverlay(telescopeL, 64U, 64U, true) &&
                    IsCtrUpperScreenScopeOverlay(telescopeR, 64U, 64U, true) &&
                    IsCtrUpperScreenScopeOverlay(cannon, 64U, 64U, true),
                "real telescope and cannon scope masks must be detected");
        Require(!IsCtrUpperScreenScopeOverlay(telescopeL, 64U, 64U, false) &&
                    !IsCtrUpperScreenScopeOverlay(cannon, 64U, 64U, false),
                "untextured 2D draw with stale 64x64 regs must not trigger scope overlay");
        Require(!IsCtrUpperScreenScopeOverlay(CtrLowerScreenRect{0.0F, 0.0F, 400.0F, 240.0F}, 64U, 64U, true) &&
                    !IsCtrUpperScreenScopeOverlay(CtrLowerScreenRect{10.0F, 0.0F, 210.0F, 230.0F}, 64U, 64U, true) &&
                    !IsCtrUpperScreenScopeOverlay(CtrLowerScreenRect{-8.0F, -8.0F, 408.0F, 248.0F}, 64U, 64U, true),
                "normal fullscreen or smaller 64x64 draws must not trigger scope overlay");
    }

    // 3. #10 "Saving..." / "Save complete" MessageFont text stays centered and is never stolen by Medal Total.
    //    Includes 64x64/64x128 (EN/IT/NL/RU), 256x32 (FR MessageFont18), and 256x64 (FR/DE/ES/PT MessageFont14/18).
    {
        const CtrLowerScreenRect savingRect{148.0F, 220.0F, 252.0F, 238.0F};
        for (const auto [tw, th] : {std::pair<uint16_t, uint16_t>{64U, 64U}, {64U, 128U}, {128U, 64U},
                                    {256U, 32U}, {256U, 64U}, {64U, 256U},
                                    {128U, 128U}, {256U, 256U}, {512U, 256U}}) {
            const auto normal = PlaceCtrUpperScreenElement(CtrSingleScreenScene::Map, savingRect, tw, th);
            const auto hiddenHud = PlaceCtrUpperScreenElement(CtrSingleScreenScene::Map, savingRect, tw, th,
                                                              false, false, false, 1.0F, true);
            Require(!normal.Moves && !normal.Hidden && !hiddenHud.Moves && !hiddenHud.Hidden,
                    "MessageFont Saving.../Save complete text must stay untouched at bottom-centre");
        }
        Require(PlaceCtrUpperScreenElement(CtrSingleScreenScene::Map, kUpperMapMedalTotal, 32U, 256U).Moves &&
                    !PlaceCtrUpperScreenElement(CtrSingleScreenScene::Map, kUpperMapMedalTotal, 256U, 32U).Moves &&
                    !PlaceCtrUpperScreenElement(CtrSingleScreenScene::Map, kUpperMapMedalTotal, 256U, 64U).Moves &&
                    PlaceCtrUpperScreenElement(CtrSingleScreenScene::Map, kUpperMapMedalTotal, 32U, 32U).Moves &&
                    PlaceCtrUpperScreenElement(CtrSingleScreenScene::Map, kUpperMapMedalTotal, 16U, 16U).Moves &&
                    !PlaceCtrUpperScreenElement(CtrSingleScreenScene::Map, kUpperMapMedalTotal, 64U, 64U).Moves &&
                    !PlaceCtrUpperScreenElement(CtrSingleScreenScene::Map, kUpperMapMedalTotal, 64U, 128U).Moves,
                "PictureFont20 (32x256) and <=32x32 Star Medal Total draws must relocate while localized MessageFont sheets stay out");
    }

    // 4. #21 Enlarged & lifted Star Medal Total on locked stages stays normalized in top-right Row 2.
    {
        const CtrLowerScreenRect lockedTotal{160.0F, 182.0F, 240.0F, 211.4F}; // 1.5x tall (29.4 px) and lifted (< 206)
        const auto normalPlace =
            PlaceCtrUpperScreenElement(CtrSingleScreenScene::Map, kUpperMapMedalTotal, 32U, 256U);
        const auto lockedPlace =
            PlaceCtrUpperScreenElement(CtrSingleScreenScene::Map, lockedTotal, 32U, 256U);
        Require(lockedPlace.Moves && Near(lockedPlace.Scale, normalPlace.Scale * (19.6F / 29.4F), 0.01F),
                "enlarged locked-stage Star Medal Total was not caught or scale-normalized");
        const auto vpNormal = CtrUpperScreenViewportFor(normalPlace);
        const auto vpLocked = CtrUpperScreenViewportFor(lockedPlace);
        const float normalTop = CtrUpperToMovedUpper(vpNormal, {kUpperMapMedalTotal.Left, kUpperMapMedalTotal.Top}).Y;
        const float normalBottom =
            CtrUpperToMovedUpper(vpNormal, {kUpperMapMedalTotal.Right, kUpperMapMedalTotal.Bottom}).Y;
        const float lockedTop = CtrUpperToMovedUpper(vpLocked, {lockedTotal.Left, lockedTotal.Top}).Y;
        const float lockedBottom = CtrUpperToMovedUpper(vpLocked, {lockedTotal.Right, lockedTotal.Bottom}).Y;
        Require(Near(lockedTop, normalTop, 1.0F) && Near(lockedBottom, normalBottom, 1.0F),
                "enlarged locked-stage Star Medal Total drifted vertically away from top-right Row 2");
    }

    // 5. #14 2-button in-level Pause (uncleared course / Toad House) classifies as Pause, not TitleMenu.
    {
        auto twoButtonPause = CourseElements();
        twoButtonPause.push_back(Layered(kBackdrop, 2));
        for (const auto& piece : {kTwoRowTop, kTwoRowLabel, kTwoRowBottom, kTwoRowBracket}) {
            twoButtonPause.push_back(piece); // Layer 2 over Course
        }
        Require(ClassifyCtrSingleScreenScene(twoButtonPause) == CtrSingleScreenScene::Pause,
                "2-button in-level Pause on Layer 2 must classify as Pause (not TitleMenu)");
        // Game Over (Layer 3 after two backdrops) still classifies as TitleMenu.
        auto gameOver = CourseElements();
        gameOver.push_back(Layered(kBackdrop, 2));
        gameOver.push_back(Layered(kBackdrop, 3));
        for (const auto& piece : {kTwoRowTop, kTwoRowLabel, kTwoRowBottom}) {
            gameOver.push_back(Layered(piece, 3));
        }
        Require(ClassifyCtrSingleScreenScene(gameOver) == CtrSingleScreenScene::TitleMenu,
                "Game Over on Layer 3 must remain TitleMenu");
    }

    // 6. #5 COPY / DELETE banner separates from game logo, hides behind Window, and clears File A.
    {
        const CtrLowerScreenRect logo{53.7F, 11.3F, 362.7F, 211.5F};
        const CtrLowerScreenRect copyBanner{130.0F, 18.0F, 270.0F, 56.0F};
        const CtrLowerScreenRect wideTextBanner{60.0F, 100.0F, 340.0F, 144.0F};
        const auto movedLogo = MovedUpperRect(CtrSingleScreenScene::FileSelect, logo);
        const auto rowA = UpperRect(CtrSingleScreenScene::FileSelect, kFileRowA);

        const auto bannerPlace = PlaceCtrUpperScreenElement(
            CtrSingleScreenScene::FileSelect, copyBanner, 128U, 128U, false, false, false, 1.0F, false, 24U);
        Require(bannerPlace.Moves && Near(bannerPlace.Scale, 0.65F, 0.01F) &&
                    Near(bannerPlace.TargetX, 304.0F, 0.5F) && Near(bannerPlace.TargetY, 26.0F, 0.5F),
                "COPY/DELETE banner did not relocate above right-hand file cards");
        const auto bannerVp = CtrUpperScreenViewportFor(bannerPlace);
        const auto bannerTL = CtrUpperToMovedUpper(bannerVp, {copyBanner.Left, copyBanner.Top});
        const auto bannerBR = CtrUpperToMovedUpper(bannerVp, {copyBanner.Right, copyBanner.Bottom});
        Require(bannerTL.X > movedLogo.Right + 4.0F && bannerBR.Y < rowA.Top - 2.0F && bannerTL.Y >= 4.0F,
                "COPY/DELETE banner overlaps moved logo, File A, or top screen edge");

        const auto wideBannerPlace = PlaceCtrUpperScreenElement(
            CtrSingleScreenScene::FileSelect, wideTextBanner, 256U, 256U, false, false, false, 1.0F, false, 36U);
        Require(wideBannerPlace.Moves && Near(wideBannerPlace.TargetX, 304.0F, 0.5F),
                "multi-glyph COPY/DELETE banner text was not distinguished from game logo");

        const auto coveredBanner = PlaceCtrUpperScreenElement(
            CtrSingleScreenScene::FileSelect, copyBanner, 128U, 128U, true, false, false, 1.0F, false, 24U);
        const auto coveredLogo = PlaceCtrUpperScreenElement(
            CtrSingleScreenScene::FileSelect, logo, 256U, 256U, true, false, false, 1.0F, false, 6U);
        Require(coveredBanner.Hidden && !coveredBanner.Moves && !coveredLogo.Hidden && coveredLogo.Moves,
                "coveredByWindow must hide COPY/DELETE banner while keeping game logo visible");

        // Individual per-letter COPY glyphs (C at x~138, O, P, Y at x~262) must ALL relocate
        // together above the right-hand file cards instead of splitting C/Y onto the logo.
        const std::array<CtrLowerScreenRect, 4> copyLetters{{
            {124.0F, 92.0F, 152.0F, 128.0F}, // C (width 28, |cx-200|=62)
            {160.0F, 92.0F, 192.0F, 128.0F}, // O
            {202.0F, 92.0F, 232.0F, 128.0F}, // P
            {242.0F, 92.0F, 272.0F, 128.0F}, // Y (width 30, |cx-200|=57)
        }};
        for (const auto& glyph : copyLetters) {
            const auto gp = PlaceCtrUpperScreenElement(
                CtrSingleScreenScene::FileSelect, glyph, 128U, 128U, false, false, false, 1.0F, false, 6U);
            Require(gp.Moves && Near(gp.Scale, 0.65F, 0.01F) &&
                        Near(gp.TargetX, 304.0F, 0.5F) && Near(gp.TargetY, 26.0F, 0.5F),
                    "per-letter COPY/DELETE glyph split onto logo instead of moving to right header");
        }
    }

    // 7. #3a Hoisted FileInfo classification beats 2-row fallback during slide-in.
    {
        const CtrLowerScreenElement paper = Element(11.0F, 49.0F, 309.0F, 231.0F);
        const CtrLowerScreenElement miiCard = Element(10.0F, 30.0F, 138.0F, 158.0F);
        const std::vector<CtrLowerScreenElement> slidingOverTwoRows{kBackdrop, kFileRowA, kFileRowB, paper, miiCard};
        Require(ClassifyCtrSingleScreenScene(slidingOverTwoRows) == CtrSingleScreenScene::FileInfo,
                "FileInfo sliding over 2 file rows was misclassified instead of FileInfo");
    }

    // 8. #7b Title prompt sits cleanly at y=224.5, scale 0.58; #11 Map track gap >= 3.0 px below W1-1.
    {
        const CtrLowerScreenElement prompt = Element(89.0F, 102.0F, 230.0F, 138.0F, 2);
        const auto promptPlace = PlaceCtrLowerScreenElement(CtrSingleScreenScene::Title, prompt);
        Require(Near(promptPlace.Scale, 0.58F, 1e-4F) && Near(promptPlace.TargetY, 224.5F, 1e-3F),
                "Title Press A prompt placement did not match updated target");
        const auto worldLabel = MovedUpperRect(CtrSingleScreenScene::Map, kUpperMapWorldLabel);
        const auto stopLabel = UpperRect(CtrSingleScreenScene::Map, kMapStopLabel);
        Require(stopLabel.Top - worldLabel.Bottom >= 3.0F,
                "World Map track gap beneath W1-1 is still too tight");
    }

    // 9. RC5 3-digit Lives, 3-digit enlarged Map Medal Total, unified FileSelect/FileInfo anchors,
    //    file_info_zoom catch-all, US TM logo attachment, and IsCtrFileSelectCursorBracket.
    {
        // 3-digit Lives (Left = 204.0..207.16, and down to 196.0) matches lives while Star Medals stays separate.
        const CtrLowerScreenElement threeDigitLives = Element(204.0F, 3.0F, 315.0F, 38.0F);
        const CtrLowerScreenElement fourDigitLives = Element(196.0F, 3.0F, 315.0F, 38.0F);
        Require(RuleName(CtrSingleScreenScene::Course, threeDigitLives) == "lives" &&
                    RuleName(CtrSingleScreenScene::Course, fourDigitLives) == "lives" &&
                    RuleName(CtrSingleScreenScene::Course, kStarMedals) == "star_medals",
                "3-digit Lives did not match kCourseLivesRegion or collided with Star Medals");

        // 3-digit enlarged Map Medal Total spanning x = 95..305 stays inside kMapMedalTotalUpperRegion.
        const CtrLowerScreenRect wideLockedTotal{95.0F, 180.0F, 305.0F, 218.0F};
        const auto wideLockedPlace =
            PlaceCtrUpperScreenElement(CtrSingleScreenScene::Map, wideLockedTotal, 32U, 256U);
        Require(wideLockedPlace.Moves && Near(wideLockedPlace.TargetX, 384.0F, 0.5F),
                "3-digit enlarged Map Medal Total (x=95..305) missed kMapMedalTotalUpperRegion");

        // FileSelect and FileInfo share bit-identical affine anchors (zero top-right jump on open/close).
        const auto selectRowPlace = PlaceCtrLowerScreenElement(CtrSingleScreenScene::FileSelect, kFileRowA);
        const auto infoRowPlace = PlaceCtrLowerScreenElement(CtrSingleScreenScene::FileInfo, kFileRowA);
        const auto selectVp = CtrSingleScreenViewportFor(selectRowPlace);
        const auto infoVp = CtrSingleScreenViewportFor(infoRowPlace);
        Require(selectRowPlace.Scale == infoRowPlace.Scale &&
                    selectRowPlace.AnchorX == infoRowPlace.AnchorX &&
                    selectRowPlace.AnchorY == infoRowPlace.AnchorY &&
                    selectRowPlace.TargetX == infoRowPlace.TargetX &&
                    selectRowPlace.TargetY == infoRowPlace.TargetY &&
                    selectVp.CornerX == infoVp.CornerX && selectVp.CornerY == infoVp.CornerY,
                "FileSelect and FileInfo affine placements must be bit-identical");

        // Mid-open FileInfo card pieces drawn during FileSelect take file_info_zoom with identical viewport.
        const CtrLowerScreenElement midOpenPaper = Element(9.0F, 47.0F, 311.0F, 233.0F);
        const CtrLowerScreenElement midOpenCopy = Element(-8.6F, 2.6F, 170.6F, 47.4F);
        Require(RuleName(CtrSingleScreenScene::FileSelect, midOpenPaper) == "file_info_zoom" &&
                    RuleName(CtrSingleScreenScene::FileSelect, midOpenCopy) == "file_info_zoom",
                "mid-open FileInfo card pieces must hit file_info_zoom instead of vanishing in FileSelect");
        const auto zoomVp = CtrSingleScreenViewportFor(
            PlaceCtrLowerScreenElement(CtrSingleScreenScene::FileSelect, midOpenPaper));
        Require(zoomVp.CornerX == infoVp.CornerX && zoomVp.CornerY == infoVp.CornerY &&
                    zoomVp.Scale == infoVp.Scale,
                "file_info_zoom viewport must match file_info_card identically");

        // US-ROM TM mark (11.3 x 5.6 near logo bottom-right) falls through to the logo rule, not COPY/DELETE banner.
        const CtrLowerScreenRect usTm{346.0F, 198.0F, 357.3F, 203.6F};
        const CtrLowerScreenRect logo{53.7F, 11.3F, 362.7F, 211.5F};
        for (const auto s : {CtrSingleScreenScene::FileSelect, CtrSingleScreenScene::FileInfo}) {
            const auto tmPlace = PlaceCtrUpperScreenElement(s, usTm, 64U, 32U, false, false, false, 1.0F, false, 6U);
            const auto logoPlace = PlaceCtrUpperScreenElement(s, logo, 256U, 256U, false, false, false, 1.0F, false, 6U);
            Require(tmPlace.Moves && !tmPlace.Hidden && Near(tmPlace.Scale, logoPlace.Scale, 1e-4F) &&
                        Near(tmPlace.TargetX, logoPlace.TargetX, 1e-3F) &&
                        Near(tmPlace.TargetY, logoPlace.TargetY, 1e-3F),
                    "US-ROM TM mark was detached from logo by COPY/DELETE banner rule");
        }

        // Shared FileSelect cursor bracket predicate matches Layer >= 2 slot-edge brackets only.
        Require(IsCtrFileSelectCursorBracket(Element(36.0F, 13.0F, 52.0F, 29.0F, 2U)) &&
                    IsCtrFileSelectCursorBracket(Element(297.0F, 51.0F, 313.0F, 67.0F, 2U)) &&
                    IsCtrFileSelectCursorBracket(Element(297.0F, 115.0F, 313.0F, 131.0F, 2U)),
                "Layer >= 2 FileSelect cursor brackets must match IsCtrFileSelectCursorBracket");
        Require(!IsCtrFileSelectCursorBracket(Element(297.0F, 51.0F, 313.0F, 67.0F, 1U)) &&
                    !IsCtrFileSelectCursorBracket(Element(7.4F, 22.2F, 40.6F, 55.5F, 2U)) &&
                    !IsCtrFileSelectCursorBracket(Element(-3.0F, 189.0F, 53.0F, 245.0F, 2U)) &&
                    !IsCtrFileSelectCursorBracket(Element(150.0F, 13.0F, 166.0F, 29.0F, 2U)),
                "non-bracket FileSelect elements matched IsCtrFileSelectCursorBracket");

        // WipeCurtain "WORLD 1-3" sliding letters (y=55..107, 128x128 MarioFont) passing
        // through kMapReserveSlotUpperRegion [318..404, 26..108] must NEVER be shrunk/teleported
        // to the bottom-left map reserve slot when upperCurtainActive is true (or for 128x128 font).
        const CtrLowerScreenRect wipeLetter{330.0F, 55.0F, 372.0F, 107.0F};
        const auto wipeDuringCurtain = PlaceCtrUpperScreenElement(
            CtrSingleScreenScene::Map, wipeLetter, 64U, 64U, false, false, false, 1.0F, false, 6U,
            nullptr, false, /*upperCurtainActive=*/true, 200.0F);
        Require(!wipeDuringCurtain.Moves && !wipeDuringCurtain.Hidden,
                "kMapReserveSlotUpperRegion relocated a draw while upperCurtainActive was true");
        const auto wipeFontAtlas = PlaceCtrUpperScreenElement(
            CtrSingleScreenScene::Map, wipeLetter, 128U, 128U, false, false, false, 1.0F, false, 6U,
            nullptr, false, /*upperCurtainActive=*/false, 200.0F);
        Require(!wipeFontAtlas.Moves && !wipeFontAtlas.Hidden,
                "kMapReserveSlotUpperRegion relocated a 128x128 font atlas glyph");
        const auto realReserveDisc = PlaceCtrUpperScreenElement(
            CtrSingleScreenScene::Map, CtrLowerScreenRect{331.0F, 32.0F, 394.0F, 95.0F}, 64U, 64U,
            false, false, false, 1.0F, false, 6U, nullptr, false, /*upperCurtainActive=*/false, 200.0F);
        Require(realReserveDisc.Moves && !realReserveDisc.Hidden,
                "real Map reserve item disc (64x64, no curtain) stopped moving to bottom-left");
    }
}

int main() {
    TestTitleSliderLatch();
    TestButtonHints();
    TestRc5HudPolish();
    TestHudScale();
    TestHideHudLayout();
    TestHardwarePolishLayout();
    TestWidescreenPlacement();
    TestSceneNames();
    TestUpperPanelScale();
    TestClassification();
    TestBackdropAndUnknown();
    TestFadeCapture();
    TestFadeLayer();
    TestReserveItemPlacement();
    TestMenuOverlay();
    TestCourseLayout();
    TestPauseLayout();
    TestMapLayout();
    TestTwoRowMenus();
    TestWindowLayout();
    TestCourseHintIcons();
    TestCutsceneBars();
    TestTitleLayout();
    TestFileSelectLayout();
    TestFileInfoLayout();
    TestPhotoAlbumLayout();
    TestDialogLayout();
    TestEveryRuleStaysOnScreen();
    TestPlacementMath();
    TestUpperPlacementMath();
    // Switch GUI-frame late-wakeup policy (0-frame-lag overlays when FPS counter is off).
    {
        // 1. Quiet frame: no pre-frame GUI, no late overlay -> stays inactive, zero StartDraw.
        SwitchGuiFrameState quiet{.GuiFrameActive = false, .ReuseDeferredButtonHints = true, .LateActivated = false};
        const auto dQuiet = PlanSwitchGuiLateWakeup(quiet, false);
        Require(!dQuiet.ActivateNow && !dQuiet.ResetDeferredReplay && !dQuiet.InvalidateStaticHintCache &&
                    !quiet.GuiFrameActive && quiet.ReuseDeferredButtonHints && !quiet.LateActivated,
                "quiet Switch frame must remain inactive and preserve deferred static button hints");

        // 2. Pre-frame active (e.g. FPS counter on): late wakeup is a no-op (no double StartDraw).
        SwitchGuiFrameState alreadyActive{.GuiFrameActive = true, .ReuseDeferredButtonHints = false, .LateActivated = false};
        const auto dActive = PlanSwitchGuiLateWakeup(alreadyActive, true);
        Require(!dActive.ActivateNow && !dActive.ResetDeferredReplay && !dActive.InvalidateStaticHintCache &&
                    alreadyActive.GuiFrameActive && !alreadyActive.LateActivated,
                "already-active GUI frame must never issue a second StartDraw");

        // 3. Inactive frame without static button hints: title overlay flips false -> true during UpdateTitleCheats.
        SwitchGuiFrameState latePlain{.GuiFrameActive = false, .ReuseDeferredButtonHints = false, .LateActivated = false};
        const auto dPlain = PlanSwitchGuiLateWakeup(latePlain, true);
        Require(dPlain.ActivateNow && !dPlain.ResetDeferredReplay && dPlain.InvalidateStaticHintCache &&
                    latePlain.GuiFrameActive && !latePlain.ReuseDeferredButtonHints && latePlain.LateActivated,
                "late overlay wakeup on plain inactive frame must start GUI once without unnecessary replay reset");

        // 4. Inactive frame reusing cached static button hints: overlay wakes up -> starts GUI once,
        //    resets deferred replay, invalidates hint cache, refuses to re-cache frame as static hints,
        //    and ignores subsequent late triggers in the same frame (balanced StartDraw/EndDraw).
        SwitchGuiFrameState lateWithReplay{.GuiFrameActive = false, .ReuseDeferredButtonHints = true, .LateActivated = false};
        int startDraws = 0;
        int replayResets = 0;
        const auto step = [&](bool needNow) {
            const auto d = PlanSwitchGuiLateWakeup(lateWithReplay, needNow);
            if (d.ActivateNow) ++startDraws;
            if (d.ResetDeferredReplay) ++replayResets;
        };
        step(true);  // title overlay wakes up after UpdateTitleCheats()
        step(true);  // cutscene skip / notification also visible before drawSettingsOverlay()
        Require(startDraws == 1 && replayResets == 1 &&
                    lateWithReplay.GuiFrameActive && !lateWithReplay.ReuseDeferredButtonHints &&
                    lateWithReplay.LateActivated,
                "late wakeup with cached button hints must start GUI once, reset deferred replay once, and stay paired");
        Require(!ShouldCacheSwitchStaticButtonHints(
                    /*staticHintsCandidate=*/true, lateWithReplay.LateActivated,
                    /*postHintsTransition=*/false, /*drawTransitionCurtain=*/false,
                    /*postButtonHintsVisible=*/true, /*buttonHintsAnimating=*/false),
                "late-activated overlay frame must never be cached as static-button-hints-only");
        Require(ShouldCacheSwitchStaticButtonHints(
                    /*staticHintsCandidate=*/true, /*lateActivated=*/false,
                    /*postHintsTransition=*/false, /*drawTransitionCurtain=*/false,
                    /*postButtonHintsVisible=*/true, /*buttonHintsAnimating=*/false),
                "normal static-hints-only frame must remain cacheable");
    }
    std::cout << "ctr_single_screen_layout_tests: ok\n";
    return 0;
}
