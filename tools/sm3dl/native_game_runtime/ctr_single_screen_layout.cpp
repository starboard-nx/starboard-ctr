#include "ctr_single_screen_layout.h"

#include <algorithm>
#include <atomic>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>

namespace Sm3dlNativeGame {
namespace {

// =============================================================================
// Layout data. Everything that decides where a lower-screen element goes is in
// this block. Lower-screen numbers are pixels of the 320x240 lower screen,
// upper-screen numbers are pixels of the 400x240 upper screen, both with the
// origin at the top-left.
//
// The lower-screen regions of the in-level and pause screens come from another
// project's published constants (single-screen layout design). The
// upper-screen targets and scales are first guesses made without a screenshot
// and are meant to be adjusted against one.
// =============================================================================

// --- recognizing elements ----------------------------------------------------
// A draw that covers at least this fraction of the lower screen in both
// directions is the screen's backdrop.
constexpr float kBackdropCoverage = 0.9F;
// An element belongs to a region when its rectangle lies inside the region
// grown by this many pixels.
constexpr float kRegionTolerance = 4.0F;

// --- in a level: known lower-screen regions -----------------------------------
constexpr CtrLowerScreenRect kCourseLevelLabelRegion{0.0F, 0.0F, 105.0F, 43.0F};
constexpr CtrLowerScreenRect kCourseStarMedalsRegion{105.0F, 0.0F, 213.0F, 43.0F};
constexpr CtrLowerScreenRect kCourseLivesRegion{196.0F, 0.0F, 320.0F, 43.0F};
// Reserve item box. Its caption (105-215 x 110-144) lies inside it and moves
// with it.
constexpr CtrLowerScreenRect kCourseReserveItemRegion{78.0F, 49.0F, 242.0F, 215.0F};
// Where the game expects the tap that takes the reserve item out.
constexpr CtrScreenPoint kCourseReserveItemTouchPoint{160.0F, 131.0F};

// The caption inside the reserve item box (a touch prompt). On one screen the
// box is taken out with a button, and at the box's size the caption is too
// small to read, so it is hidden.
constexpr CtrLowerScreenRect kCourseReserveCaptionRegion{105.0F, 110.0F, 215.0F, 144.0F};

// --- in a level: where those regions go ----------------------------------------
// Super Mario 3D World Switch-style compact, symmetrical HUD layout:
//   3.75% safe-area inset (16 px horizontal / 9 px top) matching 3D World on 16:9:
//   Row 1 (y = 18.0, ~18.0 px tall):
//     top-left    Lives (lower screen, dynamically left-aligned to x = 16)
//     top-right   Timer (upper screen, right-aligned to x = 384)
//   Row 2 (y = 36.5, ~15.5 px tall, matching optical weight & baseline on both sides):
//     top-left    Coins (upper screen, native auto-show or opt-in "Always show coins")
//     top-right   3 Star Medals (lower screen, flush-right beneath Timer)
//   bottom-left   Compact Reserve item ring (~32 px, aligned to x = 16) + D-pad Up badge
// The level label ("W1-2") is hidden during normal gameplay and shown centred at
// the top on the Pause and Game Over screens instead.
constexpr float kHudMarginX = 16.0F;              // 3.75% safe-area inset from left / right 16:9 edges
constexpr float kHudFirstRowCenterY = 18.0F;      // Row 1: Lives (left) and Timer (right)
constexpr float kHudSecondRowCenterY = 37.5F;     // Row 2: Coins (left) and 3 Star Medals (right)
// The status elements' drawn glyphs, measured inside their regions (lower
// pixels): Star Medals x 116-206, lives x 247-315 (for 2 digits; dynamically
// anchored to min left in ctr_single_screen.cpp), level label x 8-87, all
// y 3-38 (centre y 21.5 with the 2-pixel drop shadow).
constexpr float kCourseStatusGlyphCenterY = 21.5F;
constexpr float kCourseStarMedalsGlyphRightX = 206.0F;
constexpr float kCourseLivesGlyphLeftX = 220.0F;
constexpr float kCourseLevelLabelGlyphCenterX = 48.0F;
// Optical HUD scales (native glyph heights: Lives/Star Medals 31 px, Coins/Timer
// 29 px): Row 1 renders at ~18.0 px (7.5% screen height); Row 2 renders at
// ~15.5 px (6.5%) on both left and right for clean visual symmetry.
constexpr float kCourseLivesScale = 0.58F;
constexpr float kCourseStarMedalsScale = 0.58F;
constexpr float kCourseCoinsScale = 0.58F;
constexpr float kCourseTimerScale = 0.62F;
constexpr bool kCourseLevelLabelHidden = true;
constexpr float kPauseLevelLabelScale = 0.60F;
// Native upper-screen CounterCoin (x 5.5-66, y 2-31, centre y 16.5; coin icon
// centre x = 17.5; coin-pickup starburst glow reaches x -16.4..51.4,
// y -21.4..46.4). AnchorX = 3.0 aligns the Coin icon centre (17.5 - 3.0 = 14.5)
// directly underneath Mario's head icon centre (+14.5 px in Lives) at the same
// 0.58x optical scale across all HUD scale presets.
constexpr CtrLowerScreenRect kCourseCoinsShineUpperRegion{-28.0F, -32.0F, 72.0F, 62.0F};
constexpr CtrScreenPoint kCourseCoinsAnchor{3.0F, 16.5F};
constexpr CtrLowerScreenRect kCourseTimerUpperRegion{264.0F, -32.0F, 416.0F, 64.0F};
constexpr CtrScreenPoint kCourseTimerAnchor{397.2F, 16.5F};
// Course Clear -> yellow wipe & tally glide (Unknown right after Course):
// keep Coins and Timer pinned to their compact Course HUD spots while resting
// at the top during the yellow zigzag wipe (cy <= 20 covers both main glyphs
// and their +2 px drop shadows), then smoothstep cleanly to native 1.0x scale
// as they glide inward to the yellow result tally (stopping well before
// respawn's Mario xN counter at cy ~ 120). Both counters converge to exact
// 1.0x identity by cy = 88.0F where Coins rightmost glyph (cx <= ~165) and
// Timer leftmost icon (cx >= ~192) remain strictly separated around x = 178.5.
constexpr float kCourseResultStartY = 20.0F;
constexpr float kCourseResultCoinsEndY = 88.0F;
constexpr float kCourseResultTimerEndY = 88.0F;
// GuideGyro (3DS clamshell tilt prompt shown during Telescope/Cannon Scope):
// PicDS (64x64, 56x56 at (12..68, 12..68)) and four PicArrow (8x16) around it.
// Slides in from ty = +158 (upper y = -66) during GuideGyro_Appear.
// Note: GameTelescope's bottom [L] Zoom Out / Zoom In [R] prompts already sit
// unclipped at native 1.0x inside y = 207..239 and corner-dock via widescreen
// placement, so they are left untouched to stay pixel-locked together.
constexpr CtrLowerScreenRect kCourseGyroGuideUpperRegion{-10.0F, -90.0F, 92.0F, 92.0F};
// Reserve item box: sleek ~32 px ring (lower 83-237 x 54-208) in the bottom-left
// corner aligned flush with Lives at x = 16, matching Super Mario 3D World.
constexpr float kCourseReserveItemScale = 0.21F;
constexpr float kCourseReserveRingRadius = 77.0F; // lower pixels
constexpr float kCourseReserveItemBottomMargin = 14.0F;
constexpr float kCourseReserveItemCenterX =
    kHudMarginX + kCourseReserveRingRadius * kCourseReserveItemScale;
constexpr float kCourseReserveItemCenterY =
    kCtrUpperScreenHeight - kCourseReserveItemBottomMargin - kCourseReserveRingRadius * kCourseReserveItemScale;
// Everything else on the in-level lower screen (the camera buttons, the strip's
// own background) is hidden.
constexpr bool kCourseHidesOtherElements = true;

// --- the upper screen's own 2D layer ----------------------------------------------
// The game's 2D layer programs (HUD, titles, the map's labels) keep their
// projection matrix in float uniforms c0-c3 or c4-c7; its model programs keep
// it in c86-c89.
constexpr uint32_t kLayoutProjectionRowLimit = 8U;

// --- in a level: the 3DS's "3D" hint icons ------------------------------------------
// At a level's start and at places made for the 3D effect the upper screen
// shows hint icons: Guide3D (two halves at upper (322, 188)-(390, 220),
// texture 64 x 32) and GuideView3D (two framed icons at (2, 154)-(66, 229):
// frame 64 x 32, icon 32 x 32, plate 8 x 8). The console has no 3D picture:
// they are not drawn. Only draws with one of these texture sizes are measured.
// They slide in from the side they sit on (measured on the left: x from -16
// to -2 over eight frames), so each region reaches out past that edge. The
// right-hand region also holds the A-button hint (GuideAButton, textures
// 32 x 32 and 16 x 16, upper (349, 191)-(393, 235)), which stays: there only
// a 64 x 32 texture is a hint icon.
constexpr CtrLowerScreenRect kCourse3dHintRightRegion{316.0F, 182.0F, 500.0F, 226.0F};
constexpr CtrLowerScreenRect kCourse3dHintLeftRegion{-100.0F, 150.0F, 70.0F, 234.0F};

// --- recognizing scenes (measured on the European game, 2026-11-26) ---------------
// A button row: the wide yellow buttons of the pause menu, the file select and
// the confirmation dialogs (288 x 64 pixels).
constexpr float kButtonRowMinimumWidth = 240.0F;
constexpr float kButtonRowMinimumHeight = 48.0F;
constexpr float kButtonRowMaximumHeight = 72.0F;
constexpr unsigned kMenuMinimumButtonRows = 2U;
// The reserve item ring of the in-level screen: 154 pixels square around
// (160, 131). It is still drawn underneath the pause panel.
constexpr float kReserveRingMinimumSize = 120.0F;
constexpr float kReserveRingMaximumSize = 175.0F;
constexpr float kReserveRingCenterTolerance = 20.0F;
// In a level: the ring plus at least this many of the three status regions
// (level label, Star Medals, lives) holding an element.
constexpr unsigned kCourseMinimumStatusRegions = 2U;
// The world map's level-progress panel: (12, 58)-(308, 206).
constexpr float kMapPanelMinimumWidth = 280.0F;
constexpr float kMapPanelMinimumHeight = 120.0F;
constexpr float kMapPanelMaximumHeight = 190.0F;
constexpr float kMapPanelCenterTop = 105.0F;
constexpr float kMapPanelCenterBottom = 160.0F;

// A notice over a menu (measured on the file select of a new save: "no usable
// Mii", drawn on the upper screen): the lower screen draws a dark layer
// x -40..360, wider than itself, over its now inactive buttons.
constexpr float kDimOverlayMinimumWidth = 340.0F;

// --- message windows (WindowConfirm, WindowConfirmSingle in the layout data) -------
// Measured on the game ("Return to the title screen?" after Quit in the pause
// menu): a backdrop, the window's shadow as one draw (-6.4, 4.3)-(326.4, 241.7),
// its frame as one draw (0, 8)-(320, 232), the message, and one or two buttons
// along the bottom (y 170-222). The game draws it over whatever the lower
// screen showed (the pause menu) and nothing of that shows through. It
// becomes a dialog box in the middle of the picture at three quarters of its
// size (240 x 168, upper (80, 36)-(320, 204)); everything under it is hidden.
// The frame is told from a screen's backdrop (0, 0)-(320, 240) by its top and
// bottom edges, the shadow by reaching past the sides.
constexpr CtrLowerScreenRect kWindowFrame{0.0F, 8.0F, 320.0F, 232.0F};
constexpr CtrLowerScreenRect kWindowShadow{-6.4F, 4.3F, 326.4F, 241.7F};
constexpr float kWindowEdgeTolerance = 3.0F;
constexpr float kWindowScale = 0.60F;
constexpr CtrScreenPoint kWindowLowerCenter{160.0F, 120.0F};
constexpr CtrScreenPoint kWindowUpperCenter{200.0F, 120.0F};
// The window drops in from above the lower screen and bounces (its frame's
// top goes from about -220, when its lower edge enters, to 8): the region
// reaches that far up, and what is above the upper screen's edge is cut off
// there, so the window drops in on the single screen as well.
constexpr float kWindowDrop = 250.0F;
// How far the window slides down while it closes (IsCtrLowerScreenWindowPiece).
constexpr float kWindowCloseSlide = 48.0F;
constexpr CtrLowerScreenRect kWindowRegion{-12.0F, -kWindowDrop - 12.0F, 332.0F, 244.0F + kWindowCloseSlide};

// --- title screen (TitleStart in the layout data) -----------------------------------
// The lower screen shows a controls guide: three pad pictures in frames of
// 73.6 pixels square (move, jump, dash) and a fourth, smaller one (crouch),
// each with a caption, and a line of text under them; then, after a backdrop
// of its own, the start prompt (89, 102)-(230, 138), a StreetPass settings
// button in the top-right corner and the HOME line. The upper screen is the
// playable demo with the logo in its bottom-right corner (upper x 253-393,
// y 140-235). Only the start prompt is shown, on the bottom edge left of the
// logo; the guide and the StreetPass button (the console has no StreetPass)
// are dropped.
constexpr float kTitleGuideFrameMinimumSize = 70.0F;
constexpr float kTitleGuideFrameMaximumSize = 78.0F;
constexpr unsigned kTitleMinimumGuideFrames = 3U;
constexpr CtrLowerScreenRect kTitlePromptRegion{0.0F, 96.0F, 320.0F, 144.0F};
constexpr float kTitlePromptScale = 0.58F;
constexpr CtrScreenPoint kTitlePromptLowerCenter{160.0F, 120.0F};
constexpr CtrScreenPoint kTitlePromptUpperCenter{148.0F, 224.5F};

// --- file select (FileSelect in the layout data) --------------------------------------
// Lower screen: three file rows of 288 x 64 at (36, 8), (36, 72) and
// (36, 136), each with an information button to its left (10-38) once the
// file has data; a strip (0, 203)-(320, 240) with "Select a file." at its
// right end; a back button (-3, 189)-(53, 245). Upper screen: the game's logo
// in the middle (upper (53, 11)-(363, 212)) under a white layer, and the
// copyright line in the bottom-right corner (y 215-233).
// The logo goes to the left half and the rows to the right half, the same
// height, side by side; the strip's bar is dropped, its text goes under the
// rows and the back button into the bottom-left corner.
constexpr CtrLowerScreenRect kFileRowsRegion{4.0F, 4.0F, 328.0F, 204.0F};
constexpr unsigned kFileSelectRows = 3U;
constexpr float kFileRowsScale = 0.58F;
constexpr CtrScreenPoint kFileRowsLowerCenter{165.5F, 104.0F};
constexpr CtrScreenPoint kFileRowsUpperCenter{296.0F, 104.0F};
constexpr CtrLowerScreenRect kFileStripRegion{-4.0F, 196.0F, 324.0F, 244.0F};
constexpr float kFileStripBarMinimumWidth = 300.0F;
// The strip's text, right-aligned: "Select a file." starts at x 202, the
// copy question ("Copy to which file?") at x 170 (seen on Linux,
// 2026-11-29); the back button ends at x 53.
constexpr CtrLowerScreenRect kFilePromptRegion{60.0F, 208.0F, 320.0F, 236.0F};
constexpr float kFilePromptScale = 0.8F;
constexpr CtrScreenPoint kFilePromptLowerRight{314.0F, 221.5F};
constexpr CtrScreenPoint kFilePromptUpperRight{387.0F, 178.0F};
constexpr CtrLowerScreenRect kFileBackButtonRegion{-8.0F, 185.0F, 58.0F, 248.0F};
constexpr float kFileBackButtonScale = 0.6F;
constexpr CtrScreenPoint kFileBackButtonLowerCenter{25.0F, 217.0F};
constexpr CtrScreenPoint kFileBackButtonUpperCenter{30.0F, 214.0F};
// The upper screen's logo: every piece inside this region (the copyright line
// below it is not) becomes smaller around the logo's centre and moves left.
constexpr CtrLowerScreenRect kFileLogoUpperRegion{40.0F, 5.0F, 375.0F, 214.0F};
// The logo's soft shadow is one piece wider than the screen,
// (-34, 13)-(411, 236); the white layer (0, 0)-(400, 240) and the backdrop
// behind it start above this region and stay.
constexpr CtrLowerScreenRect kFileLogoShadowUpperRegion{-40.0F, 5.0F, 416.0F, 238.0F};
constexpr float kFileLogoShadowMinimumWidth = 380.0F;
constexpr float kFileLogoScale = 0.56F;
constexpr CtrScreenPoint kFileLogoAnchor{208.0F, 111.5F};
constexpr CtrScreenPoint kFileLogoTarget{105.0F, 104.0F};
// COPY / DELETE mode header banner on FileSelect / FileInfo upper screen:
// distinct from the 309x200 game logo and placed above the right-hand file
// cards so it never overlaps the moved logo or File A.
constexpr float kFileModeBannerMaxWidth = 260.0F;
constexpr float kFileModeBannerMaxHeight = 60.0F;
constexpr float kFileModeBannerScale = 0.65F;
constexpr CtrScreenPoint kFileModeBannerTarget{304.0F, 26.0F};

// --- file info (FileInfo in the layout data) ----------------------------------------
// Lower screen when a file's info button is opened from FileSelect: two top
// action buttons (Copy at (-8.6, 2.6)-(170.6, 47.4) and Erase at
// (149.4, 2.6)-(328.6, 47.4)), a paper card (9, 47)-(311, 233) holding a
// 128 x 128 Mii frame (10, 30)-(138, 158), stars, date, world, Star Medals,
// lives and Assist block totals, plus the shared back button in the
// bottom-left corner (-3, 189)-(53, 245). Upper screen is still FileSelect's
// logo and copyright line: the logo stays on the left half, the back button
// stays in the bottom-left corner, and the card with its Copy/Erase buttons
// sits on the right half above the copyright line.
constexpr CtrLowerScreenRect kFileInfoCardRegion{-9.0F, 0.0F, 329.0F, 236.0F};
constexpr CtrLowerScreenRect kFileInfoZoomRegion{-12.0F, 0.0F, 332.0F, 236.0F};
constexpr float kFileInfoCardScale = kFileRowsScale;
constexpr CtrScreenPoint kFileInfoCardLowerCenter = kFileRowsLowerCenter;
constexpr CtrScreenPoint kFileInfoCardUpperCenter = kFileRowsUpperCenter;
constexpr float kFileInfoPaperMinimumWidth = 285.0F;
constexpr float kFileInfoPaperMinimumHeight = 175.0F;
constexpr float kFileInfoPaperMaximumHeight = 195.0F;
constexpr float kFileInfoPaperMinimumBottom = 225.0F;
constexpr float kFileInfoMiiCardMinimumSize = 115.0F;
constexpr float kFileInfoMiiCardMaximumSize = 140.0F;
constexpr CtrScreenPoint kFileInfoMiiCardCenter{74.0F, 94.0F};
constexpr float kFileInfoMiiCardCenterTolerance = 16.0F;
constexpr float kFileInfoTopButtonMinimumWidth = 150.0F;
constexpr float kFileInfoTopButtonMaximumWidth = 200.0F;
constexpr float kFileInfoTopButtonMinimumHeight = 36.0F;
constexpr float kFileInfoTopButtonMaximumHeight = 54.0F;
constexpr float kFileInfoTopButtonMaximumBottom = 54.0F;

// --- photo album viewer (PhotoAlbumMenu in the layout data) -------------------------
// Upper screen shows the 3D photograph full-screen; lower screen has previous
// and next square arrow buttons at (50.8, 74.8)-(121.2, 145.2) and
// (198.8, 74.8)-(269.2, 145.2), a page badge between them at
// (130, 86.5)-(190, 126), a back button at (-3, 189)-(53, 245), and a wide
// "Save to SD Card" button at (44.2, 190.4)-(325.8, 241.6). Placed compactly
// along the edges and bottom margin so the photograph stays clear.
constexpr CtrLowerScreenRect kAlbumPrevRegion{46.0F, 70.0F, 126.0F, 150.0F};
constexpr CtrLowerScreenRect kAlbumNextRegion{194.0F, 70.0F, 274.0F, 150.0F};
constexpr CtrLowerScreenRect kAlbumPageRegion{126.0F, 82.0F, 194.0F, 130.0F};
constexpr CtrLowerScreenRect kAlbumSaveRegion{42.0F, 188.0F, 328.0F, 244.0F};
constexpr float kAlbumArrowScale = 0.5F;
constexpr CtrScreenPoint kAlbumPrevLowerCenter{86.0F, 110.0F};
constexpr CtrScreenPoint kAlbumPrevUpperCenter{30.0F, 120.0F};
constexpr CtrScreenPoint kAlbumNextLowerCenter{234.0F, 110.0F};
constexpr CtrScreenPoint kAlbumNextUpperCenter{370.0F, 120.0F};
constexpr float kAlbumPageScale = 0.55F;
constexpr CtrScreenPoint kAlbumPageLowerCenter{160.0F, 106.0F};
constexpr CtrScreenPoint kAlbumPageUpperCenter{200.0F, 222.0F};
constexpr float kAlbumBackScale = 0.55F;
constexpr CtrScreenPoint kAlbumBackUpperCenter{24.0F, 216.0F};
constexpr float kAlbumSaveScale = 0.45F;
constexpr CtrScreenPoint kAlbumSaveLowerCenter{185.0F, 216.0F};
constexpr CtrScreenPoint kAlbumSaveUpperCenter{326.0F, 222.0F};
constexpr float kAlbumArrowMinimumSize = 60.0F;
constexpr float kAlbumArrowMaximumSize = 78.0F;
constexpr float kAlbumPageMinimumWidth = 48.0F;
constexpr float kAlbumPageMaximumWidth = 68.0F;
constexpr float kAlbumPageMinimumHeight = 30.0F;
constexpr float kAlbumPageMaximumHeight = 46.0F;

// --- menu (file select, dialogs): the lower screen centred on the upper one -------
// The lower screen is 320x240 and the upper 400x240, so at scale 1 it fits with
// 40 pixels free on each side.
constexpr float kOverlayScale = 1.0F;
constexpr float kOverlayCenterX = kCtrUpperScreenWidth * 0.5F;
constexpr float kOverlayCenterY = kCtrUpperScreenHeight * 0.5F;

// --- pause: 3D World-style PAUSE title and separated Switch-proportioned buttons ---
// The game draws its PAUSE title in the middle of the upper screen (measured
// x 137-265, y 105-135) and the three buttons on the lower screen, lower
// (16, 42)-(304, 230). Scaling PAUSE down to 0.68 and the buttons to 0.46 with
// clean inter-row spacing gives crisp typography and distinct floating pills
// over the dimmed 3D world (title y 58-78, buttons y 89-187).
constexpr float kPausePanelScale = 0.46F;
constexpr CtrScreenPoint kPausePanelLowerCenter{160.0F, 136.0F};
constexpr CtrScreenPoint kPausePanelUpperCenter{200.0F, 138.0F};
constexpr float kPauseRowExtraGap = 5.5F;
constexpr uint8_t kPausePanelLayer = 2;
// The panel's buttons span lower (16, 42)-(304, 230); its selection brackets sit
// a few pixels outside them.
constexpr CtrLowerScreenRect kPausePanelRegion{12.0F, 38.0F, 308.0F, 234.0F};
// The title: any piece of the upper screen's 2D layer that lies inside this
// region (upper pixels; the HUD on the top edge ends above it) scales cleanly
// and moves above the button stack.
constexpr CtrLowerScreenRect kPauseTitleUpperRegion{60.0F, 90.0F, 340.0F, 176.0F};
constexpr float kPauseTitleScale = 0.68F;
constexpr CtrScreenPoint kPauseTitleAnchor{200.0F, 120.0F};
constexpr float kPauseTitleTargetY = 68.0F;

// --- two-button menus under an upper-screen title: map pause, game over -------------
// The world map's pause menu and the game-over menu are two button rows at
// lower (16, 57)-(304, 121) and (16, 119)-(304, 183) (PauseMenuMap and
// GameOverMenu in the game's layout data), with a title on the upper screen.
// On MapPause the scaled PAUSE title sits at y 72-92 and the two separated
// buttons at y 103-167, cleanly above the bottom world-tab strip.
constexpr float kTwoRowPanelScale = kPausePanelScale;
constexpr CtrScreenPoint kTwoRowPanelLowerCenter{160.0F, 120.0F};
constexpr CtrScreenPoint kTwoRowPanelUpperCenter{200.0F, 135.0F};
constexpr CtrLowerScreenRect kTwoRowPanelRegion{12.0F, 53.0F, 308.0F, 187.0F};
constexpr float kTwoRowTitleTargetY = 82.0F;
// Game over (seen with the game, 2026-11-27): the two rows are drawn over the
// level's lower screen (the reserve item ring is still there), GAME OVER is at
// upper y 50-95 and a sitting Mario below it at about y 120-160. The rows go
// to the bottom edge at half size (y 171-235), so the figure stays visible;
// the level's status elements keep their places.
constexpr float kGameOverPanelScale = 0.5F;
constexpr CtrScreenPoint kGameOverPanelUpperCenter{200.0F, 203.0F};

// --- world map: the lower screen's pieces as HUD elements -------------------------
// The lower screen is a card: a bar of world tabs (y 0-46), a pointer from
// the selected tab to a green panel (58-206), and on the panel the world's
// level track: one stop every 38 pixels (y 127-165), with each stop's label
// above it (y 82-121: the level number, the Toad house, the castle) and the
// markers on it (y 114-178). The panel, its frame, the pointer and the
// "Return to HOME Menu" line are dropped; the track and the tabs are placed
// on their own, so the middle of the picture (Mario, the level's model) stays
// free.
constexpr CtrLowerScreenRect kMapHomeLineRegion{0.0F, 214.0F, 320.0F, 240.0F};
// From 40 above the lower screen: a new map's tab bar slides down into place
// from there (its pieces are cut at the screen's edge, as on a 3DS).
constexpr CtrLowerScreenRect kMapTabsRegion{0.0F, -40.0F, 320.0F, 42.0F};
constexpr CtrLowerScreenRect kMapTabPointerRegion{0.0F, 36.0F, 320.0F, 60.0F};
// The arrow while a new map's tab bar slides down into place (it passes
// through the tabs' rows, and starts above the lower screen): known by its
// shape (two 16x16-texture quads, 20 to 32 wide and at most 18 tall; the
// tab bar is about 300 wide, a tab's "new" badge 16) and placed with the
// arrow's rule, so it keeps its place above the world names (the owner's
// video of 2026-12-02 23:11:24: below the names while they came down).
constexpr CtrLowerScreenRect kMapTabPointerSlideRegion{0.0F, -40.0F, 320.0F, 60.0F};
// The arrow's two quads are 24 and 28.8 wide; the "new" badge on a tab (also
// a 16x16 texture, 16 by 16 at the tab's corner) is narrower.
constexpr float kMapTabPointerMinimumWidth = 20.0F;
constexpr float kMapTabPointerMaximumWidth = 32.0F;
constexpr float kMapTabPointerMaximumHeight = 18.0F;
// The track's region also holds what the lower screen shows under the track:
// the best-time row of the selected level (a Mii, the time; lower y 167-217,
// BestTime in CourseSelectBG) and the Mario/Luigi button at its right end
// (lower (266, 169)-(318, 215), ButtonLuigi). They keep their places under
// the track.
constexpr CtrLowerScreenRect kMapTrackRegion{-12.0F, 70.0F, 332.0F, 218.0F};
// Where a tap switches between Mario and Luigi (the button's centre).
constexpr CtrScreenPoint kMapCharacterButtonTouchPoint{292.0F, 192.0F};
// Unified 3D World scale family on the world map (CourseSelectFrame.bclyt):
// all corners share the exact 16 px horizontal / 18 px Row-1 / 36.5 px Row-2
// grid used in courses, and the Reserve Item sits in bottom-left at the same
// ~32 px size as in gameplay so every HUD element stays spatially consistent.
constexpr CtrLowerScreenRect kMapWorldLabelUpperRegion{-4.0F, -4.0F, 122.0F, 44.0F};
constexpr float kMapWorldLabelScale = 0.60F;
constexpr CtrScreenPoint kMapWorldLabelAnchor{11.0F, 18.0F};
constexpr CtrLowerScreenRect kMapCourseMedalsUpperRegion{132.0F, -4.0F, 268.0F, 46.0F};
constexpr float kMapCourseMedalsScale = 0.56F;
constexpr CtrScreenPoint kMapCourseMedalsAnchor{200.2F, 22.0F};
constexpr CtrLowerScreenRect kMapLivesUpperRegion{276.0F, -4.0F, 406.0F, 38.0F};
constexpr float kMapLivesScale = 0.70F;
constexpr CtrScreenPoint kMapLivesAnchor{394.0F, 18.0F};
// The upper screen's reserve-item slot on the map: a white disc 63 pixels
// across at upper (331, 32)-(394, 95) with its shadow down to (396, 100).
// Placed in bottom-left at ~32 px (matching the in-course Reserve Item corner
// and diameter), resting cleanly 8 px above the bottom white world-tab strip.
constexpr CtrLowerScreenRect kMapReserveSlotUpperRegion{318.0F, 26.0F, 404.0F, 108.0F};
constexpr float kMapReserveSlotScale = 0.51F;
constexpr CtrScreenPoint kMapReserveSlotAnchor{331.0F, 95.0F};
constexpr CtrScreenPoint kMapReserveSlotTarget{kHudMarginX, 212.0F};
// Total Star Medal count moved from the bottom strip up beneath Lives at
// top-right, matched to Lives' icon/digit scale (0.80) and dynamically
// left-aligned to a shared right-docked stat rail in ctr_single_screen.cpp so
// Mario sits directly above the Star Medal and x sits directly above x.
// Expanded vertically (y 170..256) and horizontally (x 90..310) to catch
// 3-digit enlarged/lifted counters shown on Star-Medal-locked stages;
// texture filtering rejects MessageFont notices.
constexpr CtrLowerScreenRect kMapMedalTotalUpperRegion{90.0F, 170.0F, 310.0F, 256.0F};
constexpr float kMapMedalTotalScale = 0.80F;
constexpr float kMapMedalTotalNormalHeight = 19.6F;
constexpr float kMapMedalTotalMinHeightNorm = 0.45F;
constexpr float kMapMedalTotalMaxHeightNorm = 1.15F;
constexpr CtrScreenPoint kMapMedalTotalAnchor{220.0F, 229.0F};
constexpr CtrScreenPoint kMapMedalTotalTarget{kCtrUpperScreenWidth - kHudMarginX, 37.5F};
// World tabs: centred cleanly in the bottom white strip once the total Star
// Medal count moves to the top-right HUD column.
constexpr float kMapTabBarMinimumWidth = 200.0F;
constexpr float kMapTabBadgeStripMaximumHeight = 18.0F;
constexpr float kMapTabsScale = 0.45F;
constexpr float kMapTabsMaxScale = 0.50F;
constexpr float kMapTabsLowerLeftX = 0.0F;
constexpr float kMapTabsLowerCenterY = 21.0F;
constexpr float kMapTabsLeftX = (kCtrUpperScreenWidth - kCtrLowerScreenWidth * kMapTabsScale) * 0.5F;
constexpr float kMapTabsCenterY = 230.5F;
// Level track: compact rail flush-left beneath the world label (W3-2), staying
// clear of the 3D course diorama in the middle of the screen.
constexpr float kMapTrackScale = 0.36F;
// The start marker's drawn left edge (its rectangle starts at -5).
constexpr float kMapTrackLowerLeftX = 8.0F;
constexpr float kMapTrackLowerBottomY = 178.0F;
constexpr float kMapTrackLeftX = kHudMarginX;
constexpr float kMapTrackBottomY = 65.25F;
// The selected tab's arrow with its shadow (PicArrowWn, ShaArrowWn: under
// the tab at lower y 40-57, pointing down into the panel this layout leaves
// out) goes just above the strip, still pointing down: at the selected
// world (the owner, 2026-11-29: without it the selected tab was only its
// coloured base). Same scale and columns as the tabs. The bar's shadow in
// the same rows (ShaBase, 320 wide) stays hidden.
constexpr float kMapTabArrowLowerBottomY = 57.0F;
constexpr float kMapTabArrowBottomY = 220.5F;
constexpr float kMapTabLineMinimumWidth = 100.0F;

// =============================================================================
// End of layout data.
// =============================================================================

constexpr CtrSingleScreenPlacement Hidden() {
    CtrSingleScreenPlacement placement;
    placement.Hidden = true;
    return placement;
}

// The lower-screen point (anchorX, anchorY) lands on (targetX, targetY).
constexpr CtrSingleScreenPlacement Place(float scale, float anchorX, float anchorY, float targetX, float targetY) {
    CtrSingleScreenPlacement placement;
    placement.Scale = scale;
    placement.AnchorX = anchorX;
    placement.AnchorY = anchorY;
    placement.TargetX = targetX;
    placement.TargetY = targetY;
    return placement;
}

constexpr CtrSingleScreenPlacement OnSide(CtrSingleScreenPlacement placement, float side) {
    placement.WideSide = side;
    return placement;
}

constexpr float HudRow1Y(float hudScale) noexcept {
    return kCtrHudSafeMarginTop + (kHudFirstRowCenterY - kCtrHudSafeMarginTop) * hudScale;
}

constexpr float HudRow2Y(float hudScale) noexcept {
    return kCtrHudSafeMarginTop + (kHudSecondRowCenterY - kCtrHudSafeMarginTop) * hudScale;
}

constexpr float MapMedalTotalY(float hudScale) noexcept {
    return kCtrHudSafeMarginTop + (kMapMedalTotalTarget.Y - kCtrHudSafeMarginTop) * hudScale;
}

constexpr float MapTrackBottomYFor(float hudScale) noexcept {
    return kCtrHudSafeMarginTop + (kMapTrackBottomY - kCtrHudSafeMarginTop) * hudScale;
}

constexpr float MapTabsScaleFor(float hudScale) noexcept {
    return std::min(kMapTabsScale * hudScale, kMapTabsMaxScale);
}

constexpr float MapTabsLeftXFor(float tabsScale) noexcept {
    return (kCtrUpperScreenWidth - kCtrLowerScreenWidth * tabsScale) * 0.5F;
}

constexpr CtrSingleScreenPlacement kOverlayPlacement =
    Place(kOverlayScale, kCtrLowerScreenWidth * 0.5F, kCtrLowerScreenHeight * 0.5F, kOverlayCenterX, kOverlayCenterY);

constexpr std::array<CtrSingleScreenRegionRule, 5> kCourseRegions{{
    {"star_medals", kCourseStarMedalsRegion,
     OnSide(Place(kCourseStarMedalsScale, kCourseStarMedalsGlyphRightX, kCourseStatusGlyphCenterY,
                  kCtrUpperScreenWidth - kHudMarginX, kHudSecondRowCenterY),
            1.0F)},
    {"lives", kCourseLivesRegion,
     OnSide(Place(kCourseLivesScale, kCourseLivesGlyphLeftX, kCourseStatusGlyphCenterY,
                  kHudMarginX, kHudFirstRowCenterY),
            -1.0F)},
    {"level_label", kCourseLevelLabelRegion,
     kCourseLevelLabelHidden
         ? Hidden()
         : Place(kPauseLevelLabelScale, kCourseLevelLabelGlyphCenterX, kCourseStatusGlyphCenterY,
                 kCtrUpperScreenWidth * 0.5F, kHudFirstRowCenterY)},
    {"reserve_caption", kCourseReserveCaptionRegion, Hidden()},
    {"reserve_item", kCourseReserveItemRegion,
     OnSide(Place(kCourseReserveItemScale, kCourseReserveItemTouchPoint.X, kCourseReserveItemTouchPoint.Y,
                  kCourseReserveItemCenterX, kCourseReserveItemCenterY),
            -1.0F)},
}};

constexpr CtrSingleScreenRegionRule kPauseLevelLabelRule{
    "level_label", kCourseLevelLabelRegion,
    Place(kPauseLevelLabelScale, kCourseLevelLabelGlyphCenterX, kCourseStatusGlyphCenterY,
          kCtrUpperScreenWidth * 0.5F, kHudFirstRowCenterY)};

constexpr CtrSingleScreenPlacement kPausePanelPlacement =
    Place(kPausePanelScale, kPausePanelLowerCenter.X, kPausePanelLowerCenter.Y, kPausePanelUpperCenter.X,
          kPausePanelUpperCenter.Y);

// The status elements first: they are drawn after the panel's backdrop too.
// Level label is hidden during gameplay, so Pause displays it centred at the top.
constexpr std::array<CtrSingleScreenRegionRule, 4> kPauseRegions{{
    kCourseRegions[0],
    kCourseRegions[1],
    kPauseLevelLabelRule,
    {"pause_panel", kPausePanelRegion, kPausePanelPlacement, kPausePanelLayer},
}};

constexpr std::array<CtrSingleScreenRegionRule, 8> kMapRegions{{
    {"home_line", kMapHomeLineRegion, Hidden()},
    {"map_tab_pointer", kMapTabPointerSlideRegion,
     Place(kMapTabsScale, kMapTabsLowerLeftX, kMapTabArrowLowerBottomY, kMapTabsLeftX, kMapTabArrowBottomY), 0, false,
     kMapTabPointerMinimumWidth, false, 0.0F, kMapTabPointerMaximumWidth, kMapTabPointerMaximumHeight, 16U, 16U},
    // Batched 16x16 world-tab badges (PicMedalW1..W8 completion stars,
    // PicNewW1..W8, PicBoxW1..W8) span up to 296x16 across the tab row; match
    // them before map_tab_bar so PicBase (320x40), PicLine (280x30), and
    // sliding ShaBase (320x8, non-16x16 texture) remain hidden.
    {"map_tabs", kMapTabsRegion,
     Place(kMapTabsScale, kMapTabsLowerLeftX, kMapTabsLowerCenterY, kMapTabsLeftX, kMapTabsCenterY), 0, false,
     kMapTabBarMinimumWidth, false, 0.0F, 0.0F, kMapTabBadgeStripMaximumHeight, 16U, 16U},
    {"map_tab_bar", kMapTabsRegion, Hidden(), 0, false, kMapTabBarMinimumWidth},
    {"map_tabs", kMapTabsRegion,
     Place(kMapTabsScale, kMapTabsLowerLeftX, kMapTabsLowerCenterY, kMapTabsLeftX, kMapTabsCenterY)},
    {"map_tab_line", kMapTabPointerRegion, Hidden(), 0, false, kMapTabLineMinimumWidth},
    {"map_tab_pointer", kMapTabPointerRegion,
     Place(kMapTabsScale, kMapTabsLowerLeftX, kMapTabArrowLowerBottomY, kMapTabsLeftX, kMapTabArrowBottomY)},
    {"map_track", kMapTrackRegion,
     OnSide(Place(kMapTrackScale, kMapTrackLowerLeftX, kMapTrackLowerBottomY, kMapTrackLeftX, kMapTrackBottomY),
            -1.0F)},
}};

constexpr CtrSingleScreenPlacement kTwoRowPanelPlacement =
    Place(kTwoRowPanelScale, kTwoRowPanelLowerCenter.X, kTwoRowPanelLowerCenter.Y, kTwoRowPanelUpperCenter.X,
          kTwoRowPanelUpperCenter.Y);

// Map pause: the panel's rows (drawn after the panel's own backdrop) first,
// because they lie inside the track's region; then the map's own rules, so the
// map's pieces stay where they are while paused.
constexpr std::array<CtrSingleScreenRegionRule, 9> kMapPauseRegions{{
    {"pause_panel", kTwoRowPanelRegion, kTwoRowPanelPlacement, kPausePanelLayer},
    kMapRegions[0],
    kMapRegions[1],
    kMapRegions[2],
    kMapRegions[3],
    kMapRegions[4],
    kMapRegions[5],
    kMapRegions[6],
    kMapRegions[7],
}};

constexpr std::array<CtrSingleScreenRegionRule, 1> kWindowRegions{{
    {"window", kWindowRegion,
     Place(kWindowScale, kWindowLowerCenter.X, kWindowLowerCenter.Y, kWindowUpperCenter.X, kWindowUpperCenter.Y),
     0, false, 0.0F, true},
}};

constexpr std::array<CtrSingleScreenRegionRule, 1> kTitleRegions{{
    {"title_prompt", kTitlePromptRegion,
     Place(kTitlePromptScale, kTitlePromptLowerCenter.X, kTitlePromptLowerCenter.Y, kTitlePromptUpperCenter.X,
           kTitlePromptUpperCenter.Y),
     kPausePanelLayer},
}};

constexpr std::array<CtrSingleScreenRegionRule, 5> kFileSelectRegions{{
    {"file_back", kFileBackButtonRegion,
     Place(kFileBackButtonScale, kFileBackButtonLowerCenter.X, kFileBackButtonLowerCenter.Y,
           kFileBackButtonUpperCenter.X, kFileBackButtonUpperCenter.Y)},
    {"file_strip_bar", kFileStripRegion, Hidden(), 0, false, kFileStripBarMinimumWidth},
    {"file_prompt", kFilePromptRegion,
     Place(kFilePromptScale, kFilePromptLowerRight.X, kFilePromptLowerRight.Y, kFilePromptUpperRight.X,
           kFilePromptUpperRight.Y)},
    {"file_rows", kFileRowsRegion,
     Place(kFileRowsScale, kFileRowsLowerCenter.X, kFileRowsLowerCenter.Y, kFileRowsUpperCenter.X,
           kFileRowsUpperCenter.Y)},
    {"file_info_zoom", kFileInfoZoomRegion,
     Place(kFileRowsScale, kFileRowsLowerCenter.X, kFileRowsLowerCenter.Y, kFileRowsUpperCenter.X,
           kFileRowsUpperCenter.Y)},
}};

constexpr std::array<CtrSingleScreenRegionRule, 2> kFileInfoRegions{{
    kFileSelectRegions[0],
    {"file_info_card", kFileInfoCardRegion,
     Place(kFileInfoCardScale, kFileInfoCardLowerCenter.X, kFileInfoCardLowerCenter.Y, kFileInfoCardUpperCenter.X,
           kFileInfoCardUpperCenter.Y)},
}};

constexpr std::array<CtrSingleScreenRegionRule, 5> kPhotoAlbumRegions{{
    {"album_back", kFileBackButtonRegion,
     OnSide(Place(kAlbumBackScale, kFileBackButtonLowerCenter.X, kFileBackButtonLowerCenter.Y,
                  kAlbumBackUpperCenter.X, kAlbumBackUpperCenter.Y),
            -1.0F)},
    {"album_prev", kAlbumPrevRegion,
     OnSide(Place(kAlbumArrowScale, kAlbumPrevLowerCenter.X, kAlbumPrevLowerCenter.Y, kAlbumPrevUpperCenter.X,
                  kAlbumPrevUpperCenter.Y),
            -1.0F)},
    {"album_next", kAlbumNextRegion,
     OnSide(Place(kAlbumArrowScale, kAlbumNextLowerCenter.X, kAlbumNextLowerCenter.Y, kAlbumNextUpperCenter.X,
                  kAlbumNextUpperCenter.Y),
            1.0F)},
    {"album_page", kAlbumPageRegion,
     Place(kAlbumPageScale, kAlbumPageLowerCenter.X, kAlbumPageLowerCenter.Y, kAlbumPageUpperCenter.X,
           kAlbumPageUpperCenter.Y)},
    {"album_save", kAlbumSaveRegion,
     OnSide(Place(kAlbumSaveScale, kAlbumSaveLowerCenter.X, kAlbumSaveLowerCenter.Y, kAlbumSaveUpperCenter.X,
                  kAlbumSaveUpperCenter.Y),
            1.0F)},
}};

// The level's status elements first, as in the pause menu.
constexpr std::array<CtrSingleScreenRegionRule, 4> kTitleMenuRegions{{
    kCourseRegions[0],
    kCourseRegions[1],
    kPauseLevelLabelRule,
    {"menu_panel", kTwoRowPanelRegion,
     Place(kGameOverPanelScale, kTwoRowPanelLowerCenter.X, kTwoRowPanelLowerCenter.Y, kGameOverPanelUpperCenter.X,
           kGameOverPanelUpperCenter.Y),
     kPausePanelLayer},
}};

// Dialog: only what the game drew in front of its dark layer is shown, as the
// menu overlay is (1:1, centred). The dimmed menu underneath is hidden, so a
// notice on the upper screen is not covered by it; the dark layer itself is a
// backdrop and stays hidden too.
constexpr std::array<CtrSingleScreenRegionRule, 1> kDialogRegions{{
    {"dialog_front", CtrLowerScreenRect{-60.0F, -60.0F, 380.0F, 300.0F}, kOverlayPlacement, 0, true},
}};

constexpr std::array<CtrSingleScreenSceneLayout, kCtrSingleScreenSceneCount> kLayouts{{
    {CtrSingleScreenScene::Unknown, {}, Hidden()},
    {CtrSingleScreenScene::Menu, {}, kOverlayPlacement},
    {CtrSingleScreenScene::Course, kCourseRegions, kCourseHidesOtherElements ? Hidden() : kOverlayPlacement},
    {CtrSingleScreenScene::Pause, kPauseRegions, Hidden()},
    {CtrSingleScreenScene::Map, kMapRegions, Hidden()},
    {CtrSingleScreenScene::Dialog, kDialogRegions, Hidden()},
    {CtrSingleScreenScene::MapPause, kMapPauseRegions, Hidden()},
    {CtrSingleScreenScene::TitleMenu, kTitleMenuRegions, Hidden()},
    {CtrSingleScreenScene::Window, kWindowRegions, Hidden()},
    {CtrSingleScreenScene::Title, kTitleRegions, Hidden()},
    {CtrSingleScreenScene::FileSelect, kFileSelectRegions, Hidden()},
    {CtrSingleScreenScene::FileInfo, kFileInfoRegions, Hidden()},
    {CtrSingleScreenScene::PhotoAlbumMenu, kPhotoAlbumRegions, Hidden()},
}};

constexpr std::array<std::string_view, kCtrSingleScreenSceneCount> kSceneNames{
    "unknown", "menu",       "course", "pause",       "map",       "dialog",     "map_pause",
    "title_menu", "window",  "title",  "file_select", "file_info", "photo_album"};

[[nodiscard]] bool Countable(const CtrLowerScreenElement& element) noexcept {
    return element.BoundsKnown && !IsCtrLowerScreenBackdrop(element);
}

[[nodiscard]] bool IsButtonRow(const CtrLowerScreenElement& element) noexcept {
    return Countable(element) && element.Bounds.Width() >= kButtonRowMinimumWidth &&
           element.Bounds.Height() >= kButtonRowMinimumHeight &&
           element.Bounds.Height() <= kButtonRowMaximumHeight;
}

[[nodiscard]] bool IsReserveRing(const CtrLowerScreenElement& element) noexcept {
    if (!Countable(element)) return false;
    const auto& bounds = element.Bounds;
    return bounds.Width() >= kReserveRingMinimumSize && bounds.Width() <= kReserveRingMaximumSize &&
           bounds.Height() >= kReserveRingMinimumSize && bounds.Height() <= kReserveRingMaximumSize &&
           std::fabs(bounds.CenterX() - kCourseReserveItemTouchPoint.X) <= kReserveRingCenterTolerance &&
           std::fabs(bounds.CenterY() - kCourseReserveItemTouchPoint.Y) <= kReserveRingCenterTolerance;
}

[[nodiscard]] bool IsShrinkingReserveRing(const CtrLowerScreenElement& element) noexcept {
    if (!Countable(element)) return false;
    const auto& bounds = element.Bounds;
    constexpr float kShrinkingMinimumSize = 16.0F;
    return bounds.Width() >= kShrinkingMinimumSize && bounds.Width() <= kReserveRingMaximumSize &&
           bounds.Height() >= kShrinkingMinimumSize && bounds.Height() <= kReserveRingMaximumSize &&
           std::fabs(bounds.Width() - bounds.Height()) <= 16.0F &&
           std::fabs(bounds.CenterX() - kCourseReserveItemTouchPoint.X) <= kReserveRingCenterTolerance &&
           std::fabs(bounds.CenterY() - kCourseReserveItemTouchPoint.Y) <= kReserveRingCenterTolerance;
}

[[nodiscard]] bool IsTitleGuideFrame(const CtrLowerScreenElement& element) noexcept {
    if (!Countable(element)) return false;
    const auto& bounds = element.Bounds;
    return bounds.Width() >= kTitleGuideFrameMinimumSize && bounds.Width() <= kTitleGuideFrameMaximumSize &&
           bounds.Height() >= kTitleGuideFrameMinimumSize && bounds.Height() <= kTitleGuideFrameMaximumSize;
}

[[nodiscard]] bool IsMapPanel(const CtrLowerScreenElement& element) noexcept {
    if (!Countable(element)) return false;
    const auto& bounds = element.Bounds;
    return bounds.Width() >= kMapPanelMinimumWidth && bounds.Height() >= kMapPanelMinimumHeight &&
           bounds.Height() <= kMapPanelMaximumHeight && bounds.CenterY() >= kMapPanelCenterTop &&
           bounds.CenterY() <= kMapPanelCenterBottom;
}

[[nodiscard]] bool IsFileInfoPaper(const CtrLowerScreenElement& element) noexcept {
    if (!Countable(element)) return false;
    const auto& bounds = element.Bounds;
    return bounds.Width() >= kFileInfoPaperMinimumWidth && bounds.Height() >= kFileInfoPaperMinimumHeight &&
           bounds.Height() <= kFileInfoPaperMaximumHeight && bounds.Bottom >= kFileInfoPaperMinimumBottom;
}

[[nodiscard]] bool IsFileInfoMiiCard(const CtrLowerScreenElement& element) noexcept {
    if (!Countable(element)) return false;
    const auto& bounds = element.Bounds;
    return bounds.Width() >= kFileInfoMiiCardMinimumSize && bounds.Width() <= kFileInfoMiiCardMaximumSize &&
           bounds.Height() >= kFileInfoMiiCardMinimumSize && bounds.Height() <= kFileInfoMiiCardMaximumSize &&
           std::fabs(bounds.CenterX() - kFileInfoMiiCardCenter.X) <= kFileInfoMiiCardCenterTolerance &&
           std::fabs(bounds.CenterY() - kFileInfoMiiCardCenter.Y) <= kFileInfoMiiCardCenterTolerance;
}

[[nodiscard]] bool IsFileInfoTopButton(const CtrLowerScreenElement& element) noexcept {
    if (!Countable(element)) return false;
    const auto& bounds = element.Bounds;
    return bounds.Width() >= kFileInfoTopButtonMinimumWidth && bounds.Width() <= kFileInfoTopButtonMaximumWidth &&
           bounds.Height() >= kFileInfoTopButtonMinimumHeight && bounds.Height() <= kFileInfoTopButtonMaximumHeight &&
           bounds.Bottom <= kFileInfoTopButtonMaximumBottom;
}

[[nodiscard]] bool IsAlbumPageBadge(const CtrLowerScreenElement& element) noexcept {
    if (!Countable(element)) return false;
    const auto& bounds = element.Bounds;
    return kAlbumPageRegion.Contains(bounds, kRegionTolerance) && bounds.Width() >= kAlbumPageMinimumWidth &&
           bounds.Width() <= kAlbumPageMaximumWidth && bounds.Height() >= kAlbumPageMinimumHeight &&
           bounds.Height() <= kAlbumPageMaximumHeight;
}

[[nodiscard]] bool IsAlbumArrowButton(const CtrLowerScreenElement& element,
                                      const CtrLowerScreenRect& region) noexcept {
    if (!Countable(element)) return false;
    const auto& bounds = element.Bounds;
    return region.Contains(bounds, kRegionTolerance) && bounds.Width() >= kAlbumArrowMinimumSize &&
           bounds.Width() <= kAlbumArrowMaximumSize && bounds.Height() >= kAlbumArrowMinimumSize &&
           bounds.Height() <= kAlbumArrowMaximumSize;
}

[[nodiscard]] bool IsAlbumSaveButton(const CtrLowerScreenElement& element) noexcept {
    return Countable(element) && kAlbumSaveRegion.Contains(element.Bounds, kRegionTolerance) &&
           element.Bounds.Width() >= kButtonRowMinimumWidth;
}

[[nodiscard]] bool RegionHoldsElement(const CtrLowerScreenRect& region,
                                      std::span<const CtrLowerScreenElement> elements) noexcept {
    return std::any_of(elements.begin(), elements.end(), [&](const CtrLowerScreenElement& element) {
        return Countable(element) && region.Contains(element.Bounds, kRegionTolerance);
    });
}

} // namespace

std::string_view CtrSingleScreenSceneName(CtrSingleScreenScene scene) noexcept {
    const auto index = static_cast<size_t>(scene);
    return index < kSceneNames.size() ? kSceneNames[index] : kSceneNames[0];
}

bool ParseCtrSingleScreenScene(std::string_view name, CtrSingleScreenScene& scene) noexcept {
    for (size_t index = 0; index < kSceneNames.size(); ++index) {
        if (kSceneNames[index] == name) {
            scene = static_cast<CtrSingleScreenScene>(index);
            return true;
        }
    }
    return false;
}

const CtrSingleScreenSceneLayout& CtrSingleScreenLayoutFor(CtrSingleScreenScene scene) noexcept {
    const auto index = static_cast<size_t>(scene);
    return kLayouts[index < kLayouts.size() ? index : 0U];
}

bool IsCtrLowerScreenBackdrop(const CtrLowerScreenElement& element) noexcept {
    return element.BoundsKnown && element.Bounds.Width() >= kCtrLowerScreenWidth * kBackdropCoverage &&
           element.Bounds.Height() >= kCtrLowerScreenHeight * kBackdropCoverage;
}

bool IsCtrLowerScreenWindowPiece(const CtrLowerScreenElement& element) noexcept {
    if (!element.BoundsKnown) return false;
    const auto matches = [&](const CtrLowerScreenRect& rect) {
        return std::fabs(element.Bounds.Left - rect.Left) <= kWindowEdgeTolerance &&
               std::fabs(element.Bounds.Top - rect.Top) <= kWindowEdgeTolerance &&
               std::fabs(element.Bounds.Right - rect.Right) <= kWindowEdgeTolerance &&
               std::fabs(element.Bounds.Bottom - rect.Bottom) <= kWindowEdgeTolerance;
    };
    if (matches(kWindowFrame) || matches(kWindowShadow)) return true;
    // The window drops in from above and bounces before it settles: for
    // some frames its frame and shadow (24 vertices each) are above their
    // place and a few pixels taller (measured 2026-11-27: frame top -213.8,
    // -117.5, -38.6, -10.3, 0.3, -5.0, -1.0, then 8.0; height 224 to 228.5).
    // They are the same pieces: without this the scene of the screen under
    // the window stayed until the window had settled, and its rules drew
    // the message and the button elsewhere for those frames.
    // When it closes it slides down while it fades (measured 2026-11-29 with
    // the StreetPass notices: frame top 8.0, 9.5, 11.7, 14.4, 16.9, 18.0, then
    // gone). Without this the scene turned to "dialog" for those frames and
    // the fading message and button were drawn at the lower screen's own
    // size, larger and lower than the window (the owner saw the text flicker
    // larger when a notice was dismissed).
    constexpr uint32_t kWindowFrameVertices = 24U;
    constexpr float kWindowDropSizeTolerance = 6.0F;
#if defined(__SWITCH__)
    constexpr float closeSlide = kWindowCloseSlide;
#else
    // SM3DL_WINDOW_CLOSE_SLIDE=pixels (desktop A/B test; 3 = the rule
    // before 2026-11-29).
    static const float closeSlide = [] {
        const char* value = std::getenv("SM3DL_WINDOW_CLOSE_SLIDE");
        return value != nullptr ? static_cast<float>(std::atof(value)) : kWindowCloseSlide;
    }();
#endif
    const auto bouncing = [&](const CtrLowerScreenRect& rect) {
        return std::fabs(element.Bounds.Left - rect.Left) <= kWindowEdgeTolerance &&
               std::fabs(element.Bounds.Right - rect.Right) <= kWindowEdgeTolerance &&
               std::fabs(element.Bounds.Height() - rect.Height()) <= kWindowDropSizeTolerance &&
               element.Bounds.Top <= rect.Top + closeSlide &&
               element.Bounds.Top >= rect.Top - kWindowDrop;
    };
    return element.VertexCount == kWindowFrameVertices && (bouncing(kWindowFrame) || bouncing(kWindowShadow));
}

bool IsCtrLowerScreenDimOverlay(const CtrLowerScreenElement& element) noexcept {
    // It has to lie over the screen: a wipe curtain waiting beside the screen
    // (the title's, at x -850..0) is as large and dims nothing.
    // Exclude the 256x512 frame capture ([-80..400, 0..240]) and bright layers
    // so level-entry / death wipe captures are never mistaken for a dark Dialog
    // scrim (which would latch mFileSelectFade across Unknown and hide upper
    // 2D cards like StageStartInfo and CounterMarioInfo).
    if (IsCtrLowerScreenFrameCapture(element) || element.AfterFrameCapture) return false;
    // A real dialog dim overlay covers the native 240 px screen height
    // (Top ~0, Bottom ~240); vertically oversized transition covers such as
    // WipeBookD (Top -30, Bottom 270) are not modal dim scrims.
    if (element.Bounds.Top < -8.0F || element.Bounds.Bottom > kCtrLowerScreenHeight + 8.0F) {
        return false;
    }
    if (element.ColorKnown &&
        (element.Color[0] > 0.5F || element.Color[1] > 0.5F || element.Color[2] > 0.5F)) {
        return false;
    }
    return IsCtrLowerScreenBackdrop(element) && element.Bounds.Width() >= kDimOverlayMinimumWidth &&
           element.Bounds.Left <= 0.0F && element.Bounds.Right >= kCtrLowerScreenWidth;
}

CtrSingleScreenScene ClassifyCtrSingleScreenScene(std::span<const CtrLowerScreenElement> elements,
                                                  CtrSingleScreenScene previousScene) noexcept {
    if (std::none_of(elements.begin(), elements.end(), Countable)) return CtrSingleScreenScene::Unknown;
    // A message window is in front of everything else the pass drew.
    if (std::any_of(elements.begin(), elements.end(), IsCtrLowerScreenWindowPiece)) {
        return CtrSingleScreenScene::Window;
    }
    const auto buttonRows = static_cast<unsigned>(std::count_if(elements.begin(), elements.end(), IsButtonRow));
    const bool hasMapPanel = std::any_of(elements.begin(), elements.end(), IsMapPanel);
    // World Map touch-select highlights/ribbons can momentarily match the
    // reserve-ring box while the World Map bottom panel is still on screen;
    // never treat a World Map screen as an in-level Course reserve ring.
    const bool reserveRing = !hasMapPanel && std::any_of(elements.begin(), elements.end(), IsReserveRing);
    // Outside a level, a dark layer over the lower screen means a notice has
    // made the menu inactive. (In a level the pause layout keeps its rules.)
    if (!reserveRing && std::any_of(elements.begin(), elements.end(), IsCtrLowerScreenDimOverlay)) {
        return CtrSingleScreenScene::Dialog;
    }
    // Hoist FileInfo above buttonRows >= 2 so sliding in over 2 or 3 FileSelect
    // rows never momentarily misclassifies the card as Menu or FileSelect.
    if (std::any_of(elements.begin(), elements.end(), IsFileInfoPaper) &&
        (std::any_of(elements.begin(), elements.end(), IsFileInfoMiiCard) ||
         std::any_of(elements.begin(), elements.end(), IsFileInfoTopButton))) {
        return CtrSingleScreenScene::FileInfo;
    }
    if (buttonRows >= kMenuMinimumButtonRows) {
        // Exactly the two rows of the two-button panel: over the map's lower
        // screen the map's pause menu; over a level's lower screen, Layer 2
        // rows are a 2-button in-level Pause (uncleared courses / Toad House),
        // while Layer 3+ rows (after two backdrops) or rows without a reserve
        // ring are the game-over menu (TitleMenu).
        const auto inTwoRowPanel = [](const CtrLowerScreenElement& element) {
            return IsButtonRow(element) && kTwoRowPanelRegion.Contains(element.Bounds, kRegionTolerance);
        };
        if (buttonRows == 2U && std::count_if(elements.begin(), elements.end(), inTwoRowPanel) == 2) {
            if (hasMapPanel) {
                return CtrSingleScreenScene::MapPause;
            }
            if (reserveRing) {
                const bool gameOverLayer =
                    std::all_of(elements.begin(), elements.end(), [&](const CtrLowerScreenElement& element) {
                        return !inTwoRowPanel(element) || element.Layer >= 3U;
                    });
                if (!gameOverLayer) return CtrSingleScreenScene::Pause;
            }
            return CtrSingleScreenScene::TitleMenu;
        }
        // Other button rows over the in-level screen are the pause menu.
        if (reserveRing) return CtrSingleScreenScene::Pause;
        // The three file rows.
        const auto fileRow = [](const CtrLowerScreenElement& element) {
            return IsButtonRow(element) && kFileRowsRegion.Contains(element.Bounds, kRegionTolerance) &&
                   element.Bounds.Left >= 24.0F && element.Bounds.Bottom <= 208.0F;
        };
        if (std::count_if(elements.begin(), elements.end(), fileRow) >= static_cast<std::ptrdiff_t>(kFileSelectRows)) {
            return CtrSingleScreenScene::FileSelect;
        }
        // Anything else with button rows is a menu of its own.
        return CtrSingleScreenScene::Menu;
    }
    const auto countStatusRegions = [&]() noexcept {
        unsigned statusRegions = 0;
        for (const auto* region : {&kCourseLevelLabelRegion, &kCourseStarMedalsRegion, &kCourseLivesRegion}) {
            if (RegionHoldsElement(*region, elements)) ++statusRegions;
        }
        return statusRegions;
    };
    if (reserveRing && countStatusRegions() >= kCourseMinimumStatusRegions) {
        return CtrSingleScreenScene::Course;
    }
    if (std::any_of(elements.begin(), elements.end(), IsAlbumPageBadge) &&
        ((std::any_of(elements.begin(), elements.end(),
                      [](const CtrLowerScreenElement& element) {
                          return IsAlbumArrowButton(element, kAlbumPrevRegion);
                      }) &&
          std::any_of(elements.begin(), elements.end(),
                      [](const CtrLowerScreenElement& element) {
                          return IsAlbumArrowButton(element, kAlbumNextRegion);
                      })) ||
         std::any_of(elements.begin(), elements.end(), IsAlbumSaveButton))) {
        return CtrSingleScreenScene::PhotoAlbumMenu;
    }
    if (hasMapPanel) return CtrSingleScreenScene::Map;
    if (std::count_if(elements.begin(), elements.end(), IsTitleGuideFrame) >=
        static_cast<std::ptrdiff_t>(kTitleMinimumGuideFrames)) {
        return CtrSingleScreenScene::Title;
    }
    // Ringless Course continuation: when already in Course and the reserve item
    // ring shrinks or disappears on flagpole grab before the course-clear wipe
    // starts, stay in Course while the status strip (or a shrinking ring with a
    // status element) remains active and no wipe frame capture has begun.
    if (previousScene == CtrSingleScreenScene::Course &&
        std::none_of(elements.begin(), elements.end(), IsCtrLowerScreenFrameCapture)) {
        const unsigned statusRegions = countStatusRegions();
        if (statusRegions >= kCourseMinimumStatusRegions ||
            (statusRegions >= 1U && std::any_of(elements.begin(), elements.end(), IsShrinkingReserveRing))) {
            return CtrSingleScreenScene::Course;
        }
    }
    return CtrSingleScreenScene::Unknown;
}

const CtrSingleScreenRegionRule* FindCtrSingleScreenRegionRule(CtrSingleScreenScene scene,
                                                               const CtrLowerScreenElement& element) noexcept {
    // A window's frame and shadow are as large as a backdrop and are not one.
    if (!element.BoundsKnown || (IsCtrLowerScreenBackdrop(element) && !IsCtrLowerScreenWindowPiece(element))) {
        return nullptr;
    }
    for (const auto& rule : CtrSingleScreenLayoutFor(scene).Regions) {
        if (element.Layer >= rule.MinimumLayer && (!rule.RequiresAfterDimOverlay || element.AfterDimOverlay) &&
            element.Bounds.Width() >= rule.MinimumWidth && element.Bounds.Height() >= rule.MinimumHeight &&
            (rule.MaximumWidth <= 0.0F || element.Bounds.Width() <= rule.MaximumWidth) &&
            (rule.MaximumHeight <= 0.0F || element.Bounds.Height() <= rule.MaximumHeight) &&
            (rule.TextureWidth == 0U || element.TextureWidth == rule.TextureWidth) &&
            (rule.TextureHeight == 0U || element.TextureHeight == rule.TextureHeight) &&
            (!rule.RequiresInWindow || element.InWindow) && rule.Region.Contains(element.Bounds, kRegionTolerance)) {
            return &rule;
        }
    }
    return nullptr;
}

namespace {
std::atomic<bool> gFadeCapture{false};
} // namespace

void SetCtrSingleScreenFadeCapture(bool enabled) noexcept {
    gFadeCapture.store(enabled, std::memory_order_relaxed);
}

bool CtrSingleScreenFadeCapture() noexcept {
    return gFadeCapture.load(std::memory_order_relaxed);
}

const CtrSingleScreenPlacement* CtrSingleScreenReserveItemPlacement(CtrSingleScreenScene scene) noexcept {
    for (const auto& rule : CtrSingleScreenLayoutFor(scene).Regions) {
        if (rule.Name == "reserve_item") return &rule.Placement;
    }
    return nullptr;
}

std::optional<CtrSingleScreenPlacement> PlaceCtrReserveItem(CtrSingleScreenScene scene, float hudScale) noexcept {
    for (const auto& rule : CtrSingleScreenLayoutFor(scene).Regions) {
        if (rule.Name == "reserve_item") {
            return ScaleCtrSingleScreenRegionPlacement(scene, rule, false, hudScale);
        }
    }
    return std::nullopt;
}

uint8_t DetectCtrUnlockedWorldTabMask(std::span<const CtrLowerScreenElement> elements, int selectedWorldTab) noexcept {
    constexpr float kTabWidth = 40.0F;
    uint8_t seenMask = 0U;
    uint8_t unlockedMask = 0U;
    for (const auto& element : elements) {
        if (!element.BoundsKnown) continue;
        const auto& bounds = element.Bounds;
        if (bounds.Width() <= 0.0F || bounds.Width() >= 38.0F || bounds.Height() <= 0.0F || bounds.Height() >= 34.0F) {
            continue;
        }
        if (bounds.Top < 10.0F || bounds.CenterY() < 18.0F || bounds.Bottom > 45.0F) continue;
        if ((element.TevStage1Constant & 0x00FFFFFFU) != 0x00FFFFFFU) continue;
        const int tab = static_cast<int>(std::floor(bounds.CenterX() / kTabWidth));
        if (tab < 0 || tab >= 8) continue;
        seenMask |= static_cast<uint8_t>(1U << tab);
        const uint32_t r = element.TevStage0Constant & 0xFFU;
        const uint32_t g = (element.TevStage0Constant >> 8U) & 0xFFU;
        const uint32_t b = (element.TevStage0Constant >> 16U) & 0xFFU;
        if (std::max(r, std::max(g, b)) < 100U) {
            unlockedMask |= static_cast<uint8_t>(1U << tab);
        }
    }
    if (seenMask != 0xFFU) return 0U;
    if (selectedWorldTab >= 0 && selectedWorldTab < 8) {
        unlockedMask |= static_cast<uint8_t>(1U << selectedWorldTab);
    }
    return unlockedMask;
}

std::vector<CtrButtonHint> CtrSingleScreenButtonHints(CtrSingleScreenScene scene, int selectedWorldTab,
                                                     bool characterButton, float wideFactor,
                                                     uint8_t unlockedWorldTabMask, float hudScale) {
    std::vector<CtrButtonHint> hints;
    const float wide = std::max(wideFactor, 1.0F);
    const float centred = (wide - 1.0F) * kCtrUpperScreenWidth * 0.5F;
    const float s = ClampCtrHudScale(hudScale);
    constexpr float kIconHeight = 9.0F;
    constexpr float kGap = 1.5F;
    if (scene == CtrSingleScreenScene::Map) {
        // World tabs are centred in the bottom white strip; L/R pills flank
        // them cleanly. The level track is left-anchored (OnSide -1.0).
        constexpr float kShoulderHeight = 8.5F;
        constexpr float kShoulderGap = 2.0F;
        const float tabsScale = MapTabsScaleFor(s);
        const float tabsScaleRatio = tabsScale / kMapTabsScale;
        const float shoulderHeight = kShoulderHeight * tabsScaleRatio;
        const float shoulderGap = kShoulderGap * tabsScaleRatio;
        const float tabsLeft = MapTabsLeftXFor(tabsScale);
        const float tabsRight = tabsLeft + tabsScale * kCtrLowerScreenWidth;
        const float halfWidth = shoulderHeight * 0.6F;
        const bool validTab = selectedWorldTab >= 0 && selectedWorldTab < 8;
        const uint8_t lowerUnlocked =
            validTab ? static_cast<uint8_t>(unlockedWorldTabMask & ((1U << selectedWorldTab) - 1U)) : 0U;
        const uint8_t upperUnlocked =
            (validTab && selectedWorldTab < 7)
                ? static_cast<uint8_t>(unlockedWorldTabMask & ~((1U << (selectedWorldTab + 1)) - 1U))
                : 0U;
        if (lowerUnlocked != 0U) {
            const float x = std::max(centred + tabsLeft - shoulderGap - halfWidth, halfWidth + 1.5F);
            hints.push_back({CtrButtonHintKind::L, {x, kMapTabsCenterY}, shoulderHeight});
        }
        if (upperUnlocked != 0U) {
            hints.push_back({CtrButtonHintKind::R,
                             {centred + tabsRight + shoulderGap + halfWidth, kMapTabsCenterY}, shoulderHeight});
        }
        if (characterButton) {
            // The button (lower (266, 169)-(318, 215)) moves with the left-anchored track.
            const float trackScale = kMapTrackScale * s;
            const float trackBottomY = MapTrackBottomYFor(s);
            const float iconHeight = kIconHeight * s;
            const float gap = kGap * s;
            const float right = kMapTrackLeftX + trackScale * (318.0F - kMapTrackLowerLeftX);
            const float middleY = trackBottomY + trackScale * (192.0F - kMapTrackLowerBottomY);
            hints.push_back({CtrButtonHintKind::Minus,
                             {right + gap + iconHeight * 0.5F, middleY}, iconHeight});
        }
    } else if (scene == CtrSingleScreenScene::Course) {
        // Bottom-right rim of the compact bottom-left reserve-item shortcut ring.
        // Sized ~28% larger than v0.3 for crisp handheld readability at default
        // HUD scale while hugging the outer rim without overlapping the item
        // frame or crossing y = 226 at any HUD scale.
        constexpr float kBadgeHeight = 9.6F;
        const float reserveScale = kCourseReserveItemScale * s;
        const float radius = kCourseReserveRingRadius * reserveScale;
        const float centerX = kHudMarginX + radius;
        const float centerY = kCtrUpperScreenHeight - kCourseReserveItemBottomMargin - radius;
        const float badgeHeight = kBadgeHeight * s;
        const float offsetX = radius * 0.80F;
        const float offsetY = radius * 0.62F;
        hints.push_back({CtrButtonHintKind::DpadUp,
                         {centerX + offsetX, centerY + offsetY},
                         badgeHeight});
    }
    return hints;
}

bool IsCtrLowerScreenFrameCapture(const CtrLowerScreenElement& element) noexcept {
    constexpr float kTolerance = 2.0F;
    return element.BoundsKnown && element.TextureWidth == 256U && element.TextureHeight == 512U &&
           element.VertexCount <= 6U && std::fabs(element.Bounds.Left + 80.0F) <= kTolerance &&
           std::fabs(element.Bounds.Top) <= kTolerance &&
           std::fabs(element.Bounds.Right - 400.0F) <= kTolerance &&
           std::fabs(element.Bounds.Bottom - kCtrLowerScreenHeight) <= kTolerance;
}

namespace {
// The screen's rectangle, white or black, a plain number for each colour
// component (on the bits: the Switch build uses -ffast-math).
bool WholeLowerScreenInWhiteOrBlack(const CtrLowerScreenElement& element) noexcept {
    if (!element.BoundsKnown || !element.ColorKnown) return false;
    const auto near = [](float value, float target) { return std::fabs(value - target) < 0.5F; };
    if (!near(element.Bounds.Left, 0.0F) || !near(element.Bounds.Top, 0.0F) ||
        !near(element.Bounds.Right, kCtrLowerScreenWidth) || !near(element.Bounds.Bottom, kCtrLowerScreenHeight)) {
        return false;
    }
    const auto& c = element.Color;
    for (float value : c) {
        if (((std::bit_cast<uint32_t>(value) >> 23U) & 0xFFU) == 0xFFU) return false;
    }
    if (!(c[3] >= 0.0F && c[3] <= 1.0F)) return false;
    const bool white = c[0] > 0.98F && c[1] > 0.98F && c[2] > 0.98F;
    const bool black = c[0] < 0.02F && c[1] < 0.02F && c[2] < 0.02F;
    return white || black;
}
} // namespace

bool IsCtrLowerScreenFadeLayer(const CtrLowerScreenElement& element) noexcept {
    return element.TextureWidth == 8U && element.TextureHeight == 8U && WholeLowerScreenInWhiteOrBlack(element);
}

CtrSingleScreenPlacement ScaleCtrSingleScreenRegionPlacement(CtrSingleScreenScene scene,
                                                             const CtrSingleScreenRegionRule& rule,
                                                             bool courseTimerHidden,
                                                             float hudScale) noexcept {
    auto placement = rule.Placement;
    if (placement.Hidden) return placement;
    const float s = ClampCtrHudScale(hudScale);
    if (scene == CtrSingleScreenScene::Course || scene == CtrSingleScreenScene::Pause ||
        scene == CtrSingleScreenScene::TitleMenu) {
        if (rule.Name == "lives") {
            placement.Scale = kCourseLivesScale * s;
            placement.TargetX = kHudMarginX;
            placement.TargetY = HudRow1Y(s);
        } else if (rule.Name == "star_medals") {
            placement.Scale = kCourseStarMedalsScale * s;
            placement.TargetX = kCtrUpperScreenWidth - kHudMarginX;
            const bool liftToRow1 =
                (scene == CtrSingleScreenScene::Course || scene == CtrSingleScreenScene::Pause) &&
                courseTimerHidden;
            // When the course timer is hidden, lift the 3 Star Medals cleanly
            // into top-right Row 1 (level with Lives on the top-left) in both
            // gameplay and Pause so they stay anchored without jumping down.
            placement.TargetY = liftToRow1 ? HudRow1Y(s) : HudRow2Y(s);
        } else if (rule.Name == "level_label") {
            placement.Scale = kPauseLevelLabelScale * s;
            placement.TargetX = kCtrUpperScreenWidth * 0.5F;
            placement.TargetY = HudRow1Y(s);
        } else if (rule.Name == "reserve_item") {
            placement.Scale = kCourseReserveItemScale * s;
            const float radius = kCourseReserveRingRadius * placement.Scale;
            placement.TargetX = kHudMarginX + radius;
            placement.TargetY = kCtrUpperScreenHeight - kCourseReserveItemBottomMargin - radius;
        }
    } else if (scene == CtrSingleScreenScene::Map || scene == CtrSingleScreenScene::MapPause) {
        if (rule.Name == "map_tabs" || rule.Name == "map_tab_pointer") {
            // Cap tabs so they remain strictly inside the fixed y=220..240
            // white strip and centred horizontally.
            const float tabsScale = MapTabsScaleFor(s);
            placement.Scale = tabsScale;
            placement.TargetX = MapTabsLeftXFor(tabsScale);
        } else if (rule.Name == "map_track") {
            placement.Scale = kMapTrackScale * s;
            placement.TargetX = kMapTrackLeftX;
            placement.TargetY = MapTrackBottomYFor(s);
        }
    }
    return placement;
}

CtrSingleScreenPlacement PlaceCtrLowerScreenElement(CtrSingleScreenScene scene,
                                                    const CtrLowerScreenElement& element,
                                                    bool courseTimerHidden,
                                                    float hudScale) noexcept {
    // A draw whose position could not be computed might be the backdrop, which
    // would cover the whole upper image: it is hidden like the backdrop and
    // counted (CtrSingleScreenStats::UnknownBoundsDraws).
    if (!element.BoundsKnown) return Hidden();
    if (CtrSingleScreenFadeCapture()) {
        if (IsCtrLowerScreenFrameCapture(element)) {
            // Lower x -80 is target line 0: the copy lies over the upper
            // picture pixel for pixel.
            CtrSingleScreenPlacement placement;
            placement.Scale = 1.0F;
            placement.AnchorX = -80.0F;
            placement.WideStretch = true;
            return placement;
        }
        if (element.AfterFrameCapture && IsCtrLowerScreenBackdrop(element) &&
            element.Bounds.Left <= 0.0F && element.Bounds.Top <= 0.0F &&
            element.Bounds.Right >= kCtrLowerScreenWidth && element.Bounds.Bottom >= kCtrLowerScreenHeight) {
            // The fade layer over the copy: over the whole upper picture
            // (400 / 320 = 1.25; the part below the picture is cut).
            CtrSingleScreenPlacement placement;
            placement.Scale = kCtrUpperScreenWidth / kCtrLowerScreenWidth;
            placement.WideStretch = true;
            return placement;
        }
    }
    if (const auto* rule = FindCtrSingleScreenRegionRule(scene, element)) {
        auto placement = ScaleCtrSingleScreenRegionPlacement(scene, *rule, courseTimerHidden, hudScale);
        if (scene == CtrSingleScreenScene::Pause && rule->Name == "pause_panel") {
            const float cy = element.Bounds.CenterY();
            if (cy < 105.0F) placement.TargetY -= kPauseRowExtraGap;
            else if (cy > 167.0F) placement.TargetY += kPauseRowExtraGap;
        } else if (scene == CtrSingleScreenScene::MapPause && rule->Name == "pause_panel") {
            const float cy = element.Bounds.CenterY();
            if (cy < 120.0F) placement.TargetY -= kPauseRowExtraGap * 0.5F;
            else placement.TargetY += kPauseRowExtraGap * 0.5F;
        }
        return placement;
    }
    if (IsCtrLowerScreenBackdrop(element)) return Hidden();
    return CtrSingleScreenLayoutFor(scene).Default;
}

CtrSingleScreenViewport CtrSingleScreenViewportFor(const CtrSingleScreenPlacement& placement) noexcept {
    // Lower pixel p lands on upper pixel Target + Scale * (p - Anchor). With
    // the lower pass's viewport scaled by Scale and its corner at (cx, cy), a
    // lower pixel (px, py) is drawn at target (cx + s * (240 - py),
    // cy + s * (320 - px)), which is upper pixel (400 - cy - s * (320 - px),
    // 240 - cx - s * (240 - py)). Solving for the corner:
    const float scale = placement.Scale;
    CtrSingleScreenViewport viewport;
    viewport.Scale = scale;
    viewport.HalfWidth = kCtrTargetHalfWidth * scale;
    viewport.HalfHeight = kCtrLowerTargetHalfHeight * scale;
    viewport.CornerX = static_cast<int16_t>(std::lround(
        kCtrUpperScreenHeight - kCtrLowerScreenHeight * scale - placement.TargetY + scale * placement.AnchorY));
    viewport.CornerY = static_cast<int16_t>(std::lround(
        kCtrUpperScreenWidth - kCtrLowerScreenWidth * scale - placement.TargetX + scale * placement.AnchorX));
    return viewport;
}

CtrScreenPoint CtrLowerToUpper(const CtrSingleScreenViewport& viewport, CtrScreenPoint lower) noexcept {
    return {kCtrUpperScreenWidth - static_cast<float>(viewport.CornerY) -
                viewport.Scale * (kCtrLowerScreenWidth - lower.X),
            kCtrUpperScreenHeight - static_cast<float>(viewport.CornerX) -
                viewport.Scale * (kCtrLowerScreenHeight - lower.Y)};
}

CtrScreenPoint CtrUpperToLower(const CtrSingleScreenViewport& viewport, CtrScreenPoint upper) noexcept {
    return {kCtrLowerScreenWidth -
                (kCtrUpperScreenWidth - static_cast<float>(viewport.CornerY) - upper.X) / viewport.Scale,
            kCtrLowerScreenHeight -
                (kCtrUpperScreenHeight - static_cast<float>(viewport.CornerX) - upper.Y) / viewport.Scale};
}

CtrLowerScreenRect CtrLowerToUpper(const CtrSingleScreenViewport& viewport, const CtrLowerScreenRect& lower) noexcept {
    const auto topLeft = CtrLowerToUpper(viewport, CtrScreenPoint{lower.Left, lower.Top});
    const auto bottomRight = CtrLowerToUpper(viewport, CtrScreenPoint{lower.Right, lower.Bottom});
    return {topLeft.X, topLeft.Y, bottomRight.X, bottomRight.Y};
}

CtrScreenPoint CtrCourseReserveItemTouchPoint() noexcept { return kCourseReserveItemTouchPoint; }
CtrScreenPoint CtrMapCharacterButtonTouchPoint() noexcept { return kMapCharacterButtonTouchPoint; }

bool IsCtrUpperScreenCutsceneFrame(const CtrLowerScreenRect& upperBounds, uint32_t vertexCount) noexcept {
    // CinemaFrame: top bar (0, 0)-(400, 20) and bottom bar (0, 220)-(400, 240),
    // drawn together (two quads, 12 vertices). They slide in from above and
    // from below, and stay active until the bars fully clear the screen so
    // relocated map HUD pieces do not pop in over retracting black bars.
    constexpr uint32_t kTwoQuads = 12U;
    constexpr float kBarHeight = 20.0F;
    constexpr float kMinimumVisibleLines = 0.5F;
    constexpr float kHidden = kBarHeight - kMinimumVisibleLines;
    return vertexCount == kTwoQuads && upperBounds.Valid() && upperBounds.Left <= 2.0F &&
           upperBounds.Right >= kCtrUpperScreenWidth - 2.0F && upperBounds.Top <= 2.0F && upperBounds.Top >= -kHidden &&
           upperBounds.Bottom >= kCtrUpperScreenHeight - 2.0F && upperBounds.Bottom <= kCtrUpperScreenHeight + kHidden;
}

bool CtrSingleScreenSceneHidesUnderCutsceneBars(CtrSingleScreenScene scene) noexcept {
    return scene == CtrSingleScreenScene::Map || scene == CtrSingleScreenScene::Course;
}

bool IsCtrUpperScreenScopeOverlay(const CtrLowerScreenRect& upperBounds,
                                  uint16_t textureWidth, uint16_t textureHeight,
                                  bool textureEnabled) noexcept {
    // GameTelescope (PicFilterL/PicFilterR: 312x307, y -33..274) and
    // GameCannonScope (PicFilter: 460x460, y -110..350) both stretch textured
    // 64x64 MyCannon.bclim past both top and bottom screen edges. Requiring an
    // enabled texture and oversized full-height bounds prevents untextured 2D
    // draws (with stale 64x64 regs) and normal 400x240 effects from tripping.
    return textureEnabled && upperBounds.Valid() && textureWidth == 64U && textureHeight == 64U &&
           upperBounds.Width() >= 260.0F && upperBounds.Height() >= 260.0F &&
           upperBounds.Top <= -4.0F && upperBounds.Bottom >= kCtrUpperScreenHeight + 4.0F;
}

bool IsCtrMessageFontSheet(uint16_t textureWidth, uint16_t textureHeight) noexcept {
    return (textureWidth == 64U && textureHeight == 64U) ||
           (textureWidth == 64U && textureHeight == 128U) ||
           (textureWidth == 128U && textureHeight == 64U) ||
           (textureWidth == 256U && textureHeight == 64U) ||
           (textureWidth == 64U && textureHeight == 256U) ||
           (textureWidth == 256U && textureHeight == 32U) ||
           (textureWidth >= 128U && textureHeight >= 128U);
}

bool IsCtrUpperScreenModalWindowFrame(const CtrLowerScreenRect& upperBounds,
                                      uint16_t textureWidth, uint16_t textureHeight,
                                      bool textureEnabled, uint32_t vertexCount) noexcept {
    if (!textureEnabled || !upperBounds.Valid() || textureWidth != 16U || textureHeight != 16U ||
        vertexCount != 24U) {
        return false;
    }
    const float w = upperBounds.Width();
    const float h = upperBounds.Height();
    // WindowSave (422x211 / 439x232), WindowInterval (384x192 / 399x211), and
    // WindowMessage (384x160 / 399x176), including 0.9x..1.05x appear/end scale
    // and vertical slide-in/out animations. Exclude exact 400x240 photo borders.
    if (std::fabs(upperBounds.CenterX() - kWindowUpperCenter.X) > 16.0F) {
        return false;
    }
    if (w < 330.0F || w > 480.0F || h < 135.0F || h > 265.0F) {
        return false;
    }
    if (std::fabs(w - kCtrUpperScreenWidth) <= 4.0F &&
        std::fabs(h - kCtrUpperScreenHeight) <= 4.0F) {
        return false;
    }
    return true;
}

CtrUpperScreenPlacement PlaceCtrUpperScreenModalElement(
    const CtrLowerScreenRect& upperBounds,
    const CtrLowerScreenRect& modalFrameBounds,
    uint16_t textureWidth, uint16_t textureHeight,
    bool textureEnabled, uint32_t vertexCount,
    float bannerScale) noexcept {
    CtrUpperScreenPlacement placement;
    if (!upperBounds.Valid() || !modalFrameBounds.Valid()) {
        return placement;
    }
    const bool isFrame = IsCtrUpperScreenModalWindowFrame(
        upperBounds, textureWidth, textureHeight, textureEnabled, vertexCount);
    if (!isFrame) {
        const float w = upperBounds.Width();
        const float h = upperBounds.Height();
        // Fullscreen dim scrim / wipe / fade stays unscaled.
        if (upperBounds.Left <= 4.0F && upperBounds.Right >= kCtrUpperScreenWidth - 4.0F &&
            upperBounds.Top <= 4.0F && upperBounds.Bottom >= kCtrUpperScreenHeight - 4.0F) {
            return placement;
        }
        // Bottom-right GuideAButton prompt (349..393, 191..235) stays unscaled.
        if (upperBounds.Left >= 340.0F && upperBounds.Top >= 185.0F && w <= 64.0F && h <= 64.0F) {
            return placement;
        }
        // WindowSaving's bottom strip (0..400, 220..240) stays unscaled.
        if (upperBounds.Left <= 4.0F && upperBounds.Right >= kCtrUpperScreenWidth - 4.0F &&
            upperBounds.Top >= 214.0F && h <= 32.0F) {
            return placement;
        }
        // Reject WindowSaving's stationary bottom-bar text ("Saving..." /
        // "Sauvegarde...") drawn at y 220..238 while WindowSave is centered.
        if (upperBounds.Top >= 216.0F && upperBounds.Bottom <= 244.0F && h <= 26.0F &&
            modalFrameBounds.Top < 60.0F && modalFrameBounds.Bottom <= 248.0F &&
            IsCtrMessageFontSheet(textureWidth, textureHeight)) {
            return placement;
        }
        // Child content lies inside the modal window's frame (text, interval
        // icons), or is WindowMessage's centered Mii balloon right beneath it
        // (PicBalloon 32x32 / PicMii 64x64: ~64x64..70x70 square, never a thin
        // bottom-bar text strip).
        const bool insideFrame = modalFrameBounds.Contains(upperBounds, 6.0F);
        const bool isMiiBalloon =
            std::fabs(upperBounds.CenterX() - kWindowUpperCenter.X) <= 24.0F &&
            w >= 44.0F && w <= 88.0F && h >= 44.0F && h <= 88.0F &&
            upperBounds.Top >= modalFrameBounds.Bottom - 28.0F &&
            upperBounds.Top <= modalFrameBounds.Bottom + 24.0F &&
            upperBounds.Bottom <= kCtrUpperScreenHeight + 12.0F;
        if (!insideFrame && !isMiiBalloon) {
            return placement;
        }
    }
    placement.Moves = true;
    placement.Scale = (bannerScale >= 0.5F && bannerScale < 0.999F) ? bannerScale : kWindowScale;
    placement.AnchorX = kWindowUpperCenter.X;
    placement.AnchorY = kWindowUpperCenter.Y;
    placement.TargetX = kWindowUpperCenter.X;
    placement.TargetY = kWindowUpperCenter.Y;
    placement.WideSide = 0.0F;
    return placement;
}

bool CtrSingleScreenSceneMovesUpperElements(CtrSingleScreenScene scene) noexcept {
    return scene == CtrSingleScreenScene::Pause || scene == CtrSingleScreenScene::Map ||
           scene == CtrSingleScreenScene::MapPause || scene == CtrSingleScreenScene::FileSelect ||
           scene == CtrSingleScreenScene::FileInfo || scene == CtrSingleScreenScene::Course;
}

bool CtrSingleScreenUpperRuleMayApply(CtrSingleScreenScene scene, uint16_t textureWidth,
                                      uint16_t textureHeight) noexcept {
    if (scene == CtrSingleScreenScene::Unknown) {
        // Guide3D bottom-right "3D" indicator (64x32) also appears in testing /
        // non-Course rooms whose lower screen lacks Course HUD elements.
        return textureWidth == 64U && textureHeight == 32U;
    }
    if (scene != CtrSingleScreenScene::Course) return CtrSingleScreenSceneMovesUpperElements(scene);
    // 3D hints (64x32, 32x32, 8x8), PictureFont20 HUD counters (32x256),
    // coin sparkle (16x16 / 32x32 / 64x64), Telescope/Cannon scope mask
    // (64x64), and GuideGyro (64x64 + 8x16).
    return (textureWidth == 64U && textureHeight == 32U) || (textureWidth == 32U && textureHeight == 32U) ||
           (textureWidth == 8U && textureHeight == 8U) || (textureWidth == 32U && textureHeight == 256U) ||
           (textureWidth == 64U && textureHeight == 64U) ||
           (textureWidth == 8U && textureHeight == 16U) || (textureWidth == 16U && textureHeight == 8U) ||
           (textureWidth == 16U && textureHeight == 16U);
}

bool CtrSingleScreenIsLayoutProjectionRow(uint32_t firstRow) noexcept {
    return firstRow < kLayoutProjectionRowLimit;
}

CtrUpperScreenPlacement PlaceCtrUpperScreenElement(CtrSingleScreenScene scene,
                                                   const CtrLowerScreenRect& upperBounds,
                                                   uint16_t textureWidth, uint16_t textureHeight,
                                                   bool coveredByWindow, bool scopeActive,
                                                   bool courseResultTransition,
                                                   float hudScale,
                                                   bool hideHud,
                                                   uint32_t vertexCount,
                                                   const CtrUpperPanelScaleConfig* panelScale,
                                                   bool titleCenteredLogo,
                                                   bool upperCurtainActive,
                                                   float upperCurtainCenterX,
                                                   float titleLogoBlend,
                                                   bool titleLogoPiece,
                                                   uint32_t hiddenHudElementsMask) noexcept {
    CtrUpperScreenPlacement placement;
    if (!upperBounds.Valid()) return placement;
    const float titleLogoScale =
        panelScale != nullptr ? std::clamp(panelScale->TitleLogo, 0.5F, 1.0F) : 1.0F;
    const float introCounterScale =
        panelScale != nullptr ? std::clamp(panelScale->IntroCounter, 0.5F, 1.0F) : 1.0F;
    const bool hideUpperHud = hideHud && !coveredByWindow;
    const float hud = ClampCtrHudScale(hudScale);
    const float row1Y = HudRow1Y(hud);
    const float row2Y = HudRow2Y(hud);
    const bool textureKnown = textureWidth != 0U && textureHeight != 0U;
    const bool wideIconTexture = textureWidth == 64U && textureHeight == 32U;
    const bool hintTexture = wideIconTexture || (textureWidth == 32U && textureHeight == 32U) ||
                             (textureWidth == 8U && textureHeight == 8U);
    // PictureFont20 is always 32x256 across every language; 256x32 is French
    // MessageFont18 ("Sauvegarde effectuee.") and must never match HUD digits.
    const bool hudFontTexture = (textureWidth == 32U && textureHeight == 256U);
    const bool mapMedalTotalTexture =
        hudFontTexture || (textureWidth <= 32U && textureHeight <= 32U);
    const bool messageFontTexture = IsCtrMessageFontSheet(textureWidth, textureHeight);
    const bool coinEffectTexture = hudFontTexture || (textureWidth == 32U && textureHeight == 32U) ||
                                   (textureWidth == 16U && textureHeight == 16U);
    const bool gyroArrowTexture = (textureWidth == 8U && textureHeight == 16U) ||
                                  (textureWidth == 16U && textureHeight == 8U);
    const bool gyroIconTexture = textureWidth == 64U && textureHeight == 64U &&
                                 upperBounds.Width() >= 48.0F && upperBounds.Width() <= 72.0F &&
                                 upperBounds.Height() >= 48.0F && upperBounds.Height() <= 72.0F;
    if (upperCurtainActive && scene != CtrSingleScreenScene::Title && !titleLogoPiece &&
        introCounterScale < 0.999F &&
        upperBounds.Width() < 340.0F &&
        std::fabs(upperBounds.CenterX() - upperCurtainCenterX) <= 340.0F &&
        upperBounds.Top >= 98.0F && upperBounds.Bottom <= 224.0F &&
        (((!textureKnown || hudFontTexture) && upperBounds.Bottom <= 184.0F) ||
         (upperBounds.Top >= 180.0F && upperBounds.Height() <= 42.0F))) {
        // Akokoo rc.9 item 8 (WipeCurtain.bclyt): keep "World ?-?" / "MONDE ?-?"
        // bold at 1.0x (y 55..107, 128x128 MarioFont) while scaling the lives row
        // (y 105..136), Star Medals / Coins row (y 140..178), and Best Time pill
        // (y 187..213) compactly around the curtain's moving horizontal centre.
        placement.Moves = true;
        placement.Scale = introCounterScale;
        placement.AnchorX = upperCurtainCenterX;
        placement.AnchorY = 134.0F;
        placement.TargetX = upperCurtainCenterX;
        placement.TargetY = 134.0F;
        placement.WideSide = 0.0F;
        return placement;
    }
    const bool hide3dHints =
        scene == CtrSingleScreenScene::Course || scene == CtrSingleScreenScene::Pause ||
        (scene == CtrSingleScreenScene::Unknown && !courseResultTransition && !upperCurtainActive);
    if (hide3dHints &&
        ((kCourse3dHintRightRegion.Contains(upperBounds, 0.0F) && (!textureKnown || wideIconTexture)) ||
         (kCourse3dHintLeftRegion.Contains(upperBounds, 0.0F) && (!textureKnown || hintTexture)))) {
        placement.Hidden = true;
    } else if (scene == CtrSingleScreenScene::Course &&
               kCourseGyroGuideUpperRegion.Contains(upperBounds, 0.0F) &&
               (gyroArrowTexture || gyroIconTexture)) {
        // Hide the 3DS clamshell tilt guide (GuideGyro) during Telescope / Cannon Scope,
        // including its slide-in animation before the scope mask finishes appearing.
        placement.Hidden = true;
    } else if ((scene == CtrSingleScreenScene::Course || scene == CtrSingleScreenScene::Pause) &&
               !scopeActive &&
               (((!textureKnown || hudFontTexture) &&
                 upperBounds.Left >= 2.0F && upperBounds.Left <= 64.0F &&
                 upperBounds.Right <= 90.0F &&
                 upperBounds.Top >= 0.0F && upperBounds.Top <= 9.0F &&
                 upperBounds.Bottom >= 27.5F && upperBounds.Bottom <= 38.0F &&
                 upperBounds.Height() >= 25.5F && upperBounds.Height() <= 33.0F) ||
                (textureKnown && !hudFontTexture && coinEffectTexture &&
                 kCourseCoinsShineUpperRegion.Contains(upperBounds, 0.0F)))) {
        if (scene == CtrSingleScreenScene::Course &&
            (hideUpperHud || (hiddenHudElementsMask & kCtrHudElementCoins) != 0U)) {
            placement.Hidden = true;
        } else {
            placement.Moves = true;
            placement.Scale = kCourseCoinsScale * hud;
            placement.AnchorX = kCourseCoinsAnchor.X;
            placement.AnchorY = kCourseCoinsAnchor.Y;
            placement.TargetX = kHudMarginX;
            placement.TargetY = row2Y;
            placement.WideSide = -1.0F;
        }
    } else if ((scene == CtrSingleScreenScene::Course || scene == CtrSingleScreenScene::Pause) &&
               kCourseTimerUpperRegion.Contains(upperBounds, 0.0F) &&
               (!textureKnown || hudFontTexture)) {
        if (scene == CtrSingleScreenScene::Course &&
            (hideUpperHud || (hiddenHudElementsMask & kCtrHudElementTimer) != 0U)) {
            placement.Hidden = true;
        } else {
            placement.Moves = true;
            placement.Scale = kCourseTimerScale * hud;
            placement.AnchorX = kCourseTimerAnchor.X;
            placement.AnchorY = kCourseTimerAnchor.Y;
            placement.TargetX = kCtrUpperScreenWidth - kHudMarginX;
            placement.TargetY = row1Y;
            placement.WideSide = 1.0F;
        }
    } else if (scene == CtrSingleScreenScene::Unknown && courseResultTransition &&
               (!textureKnown || hudFontTexture) && upperBounds.Top >= -24.0F &&
               upperBounds.Height() <= 48.0F && upperBounds.Width() <= 140.0F) {
        const float cy = upperBounds.CenterY();
        // Coins glide from top-left toward (164..249, 136.5) while Timer glides
        // from top-right toward (151..235, 104.5). Both finish easing to exact
        // native 1.0x identity by cy = 88.0F, where Coins' rightmost digit sits
        // at cx <= ~165 and Timer's leftmost stopwatch icon sits at cx >= ~192,
        // keeping every glyph cleanly separated across x = 178.5 with zero jump.
        constexpr float kCourseResultCoinsMaxCenterX = 178.5F;
        if (upperBounds.CenterX() < kCourseResultCoinsMaxCenterX && cy < kCourseResultCoinsEndY) {
            const float t = std::clamp((cy - kCourseResultStartY) / (kCourseResultCoinsEndY - kCourseResultStartY),
                                       0.0F, 1.0F);
            const float ease = t * t * (3.0F - 2.0F * t);
            const float startScale = kCourseCoinsScale * hud;
            placement.Moves = true;
            placement.Scale = startScale + (1.0F - startScale) * ease;
            placement.AnchorX = kCourseCoinsAnchor.X;
            placement.AnchorY = kCourseCoinsAnchor.Y;
            placement.TargetX = kHudMarginX + (kCourseCoinsAnchor.X - kHudMarginX) * ease;
            placement.TargetY = row2Y + (kCourseCoinsAnchor.Y - row2Y) * ease;
            placement.WideSide = -(1.0F - ease);
        } else if (upperBounds.CenterX() >= kCourseResultCoinsMaxCenterX && cy < kCourseResultTimerEndY) {
            const float t = std::clamp((cy - kCourseResultStartY) / (kCourseResultTimerEndY - kCourseResultStartY),
                                       0.0F, 1.0F);
            const float ease = t * t * (3.0F - 2.0F * t);
            const float startScale = kCourseTimerScale * hud;
            placement.Moves = true;
            placement.Scale = startScale + (1.0F - startScale) * ease;
            placement.AnchorX = kCourseTimerAnchor.X;
            placement.AnchorY = kCourseTimerAnchor.Y;
            placement.TargetX = (kCtrUpperScreenWidth - kHudMarginX) +
                                (kCourseTimerAnchor.X - (kCtrUpperScreenWidth - kHudMarginX)) * ease;
            placement.TargetY = row1Y + (kCourseTimerAnchor.Y - row1Y) * ease;
            placement.WideSide = 1.0F - ease;
        }
    } else if (scene == CtrSingleScreenScene::Unknown && !courseResultTransition &&
               introCounterScale < 0.999F && (!textureKnown || hudFontTexture) &&
               upperBounds.Left >= 136.0F && upperBounds.Right <= 264.0F &&
               upperBounds.Top >= 98.0F && upperBounds.Bottom <= 144.0F) {
        // Respawn lives splash (CounterMarioInfo.bclyt: 148..252, 105.5..137.5).
        placement.Moves = true;
        placement.Scale = introCounterScale;
        placement.AnchorX = kCtrUpperPanelPivotX;
        placement.AnchorY = kCtrUpperPanelPivotY;
        placement.TargetX = kCtrUpperPanelPivotX;
        placement.TargetY = kCtrUpperPanelPivotY;
    } else if (scene == CtrSingleScreenScene::Title && titleLogoScale < 0.999F &&
               titleCenteredLogo && titleLogoBlend > 0.001F &&
               (titleLogoPiece ||
                kFileLogoUpperRegion.Contains(upperBounds, 0.0F) ||
                (upperBounds.Left >= 50.0F && upperBounds.Right <= 355.0F &&
                 upperBounds.Top >= 210.0F && upperBounds.Bottom <= 240.0F &&
                 upperBounds.Width() >= 200.0F) ||
                (upperBounds.Width() >= kFileLogoShadowMinimumWidth &&
                 kFileLogoShadowUpperRegion.Contains(upperBounds, 0.0F)))) {
        // Akokoo rc.9 item 8: Switch-proportioned TitleLogo.bclyt (~0.75x when
        // centered, smoothly blending to 1.0x as TitleLogo_Appear shrinks pan1
        // Title from 1.0x to 0.5x into the bottom-right corner) so all pieces
        // including PicDepth5B ("3D LAND"), PicDepth4A/4B (tail), PicDepth1,
        // and ShaTitle stay unified with zero horizontal split or scale pop,
        // leaving TxtNintendo and Press A untouched at native crispness.
        const float blend = std::clamp(titleLogoBlend, 0.0F, 1.0F);
        const float effectiveScale = 1.0F + (titleLogoScale - 1.0F) * blend;
        if (effectiveScale < 0.999F) {
            placement.Moves = true;
            placement.Scale = effectiveScale;
            placement.AnchorX = kFileLogoAnchor.X;
            placement.AnchorY = kFileLogoAnchor.Y;
            placement.TargetX = kFileLogoAnchor.X;
            placement.TargetY = kFileLogoAnchor.Y + (94.0F - kFileLogoAnchor.Y) * blend;
        }
    } else if (scene == CtrSingleScreenScene::Pause && kPauseTitleUpperRegion.Contains(upperBounds, 0.0F)) {
        if (coveredByWindow) {
            placement.Hidden = true;
        } else {
            placement.Moves = true;
            placement.Scale = kPauseTitleScale;
            placement.AnchorX = kPauseTitleAnchor.X;
            placement.AnchorY = kPauseTitleAnchor.Y;
            placement.TargetX = kPauseTitleAnchor.X;
            placement.TargetY = kPauseTitleTargetY;
        }
    } else if (scene == CtrSingleScreenScene::MapPause && kPauseTitleUpperRegion.Contains(upperBounds, 0.0F)) {
        if (coveredByWindow) {
            placement.Hidden = true;
        } else {
            placement.Moves = true;
            placement.Scale = kPauseTitleScale;
            placement.AnchorX = kPauseTitleAnchor.X;
            placement.AnchorY = kPauseTitleAnchor.Y;
            placement.TargetX = kPauseTitleAnchor.X;
            placement.TargetY = kTwoRowTitleTargetY;
        }
    } else if ((scene == CtrSingleScreenScene::Map || scene == CtrSingleScreenScene::MapPause) &&
               kMapWorldLabelUpperRegion.Contains(upperBounds, 0.0F)) {
        if (hideUpperHud && scene == CtrSingleScreenScene::Map) {
            placement.Hidden = true;
        } else {
            placement.Moves = true;
            placement.Scale = kMapWorldLabelScale * hud;
            placement.AnchorX = kMapWorldLabelAnchor.X;
            placement.AnchorY = kMapWorldLabelAnchor.Y;
            placement.TargetX = kHudMarginX;
            placement.TargetY = row1Y;
            placement.WideSide = -1.0F;
        }
    } else if ((scene == CtrSingleScreenScene::Map || scene == CtrSingleScreenScene::MapPause) &&
               kMapCourseMedalsUpperRegion.Contains(upperBounds, 0.0F)) {
        if (hideUpperHud && scene == CtrSingleScreenScene::Map) {
            placement.Hidden = true;
        } else {
            placement.Moves = true;
            placement.Scale = kMapCourseMedalsScale * hud;
            placement.AnchorX = kMapCourseMedalsAnchor.X;
            placement.AnchorY = kMapCourseMedalsAnchor.Y;
            placement.TargetX = kCtrUpperScreenWidth * 0.5F;
            placement.TargetY = row1Y;
        }
    } else if ((scene == CtrSingleScreenScene::Map || scene == CtrSingleScreenScene::MapPause) &&
               kMapLivesUpperRegion.Contains(upperBounds, 0.0F)) {
        if (hideUpperHud && scene == CtrSingleScreenScene::Map) {
            placement.Hidden = true;
        } else {
            placement.Moves = true;
            placement.Scale = kMapLivesScale * hud;
            placement.AnchorX = kMapLivesAnchor.X;
            placement.AnchorY = kMapLivesAnchor.Y;
            placement.TargetX = kCtrUpperScreenWidth - kHudMarginX;
            placement.TargetY = row1Y;
            placement.WideSide = 1.0F;
        }
    } else if ((scene == CtrSingleScreenScene::Map || scene == CtrSingleScreenScene::MapPause) &&
               !upperCurtainActive &&
               !(textureWidth == 128U && textureHeight == 128U) &&
               kMapReserveSlotUpperRegion.Contains(upperBounds, 0.0F)) {
        if (hideUpperHud && scene == CtrSingleScreenScene::Map) {
            placement.Hidden = true;
        } else {
            placement.Moves = true;
            placement.Scale = kMapReserveSlotScale * hud;
            placement.AnchorX = kMapReserveSlotAnchor.X;
            placement.AnchorY = kMapReserveSlotAnchor.Y;
            // Anchor is already the disc's bottom-left corner, so keeping (16, 212)
            // fixed holds it flush-left and strictly above the y=220 white strip.
            placement.TargetX = kMapReserveSlotTarget.X;
            placement.TargetY = kMapReserveSlotTarget.Y;
            placement.WideSide = -1.0F;
        }
    } else if ((scene == CtrSingleScreenScene::Map || scene == CtrSingleScreenScene::MapPause) &&
               kMapMedalTotalUpperRegion.Contains(upperBounds, 0.0F) &&
               (!textureKnown || mapMedalTotalTexture)) {
        if (hideUpperHud && scene == CtrSingleScreenScene::Map) {
            placement.Hidden = true;
        } else {
            const float measuredHeight = upperBounds.Height();
            const float heightNorm =
                measuredHeight > 1.0F
                    ? std::clamp(kMapMedalTotalNormalHeight / measuredHeight,
                                 kMapMedalTotalMinHeightNorm, kMapMedalTotalMaxHeightNorm)
                    : 1.0F;
            placement.Moves = true;
            placement.Scale = kMapMedalTotalScale * heightNorm * hud;
            placement.AnchorX = kMapMedalTotalAnchor.X;
            placement.AnchorY =
                (upperBounds.Top < 216.0F || heightNorm < 0.95F)
                    ? (upperBounds.CenterY() - 1.4F / heightNorm)
                    : kMapMedalTotalAnchor.Y;
            placement.TargetX = kMapMedalTotalTarget.X;
            placement.TargetY = MapMedalTotalY(hud);
            placement.WideSide = 1.0F;
        }
    } else if (hideUpperHud && scene == CtrSingleScreenScene::Map &&
               (!textureKnown || !messageFontTexture) &&
               upperBounds.Top >= 216.0F && upperBounds.Bottom <= 248.0F &&
               upperBounds.Height() <= 32.0F) {
        placement.Hidden = true;
    } else if ((scene == CtrSingleScreenScene::FileSelect || scene == CtrSingleScreenScene::FileInfo) &&
               kFileLogoUpperRegion.Contains(upperBounds, 0.0F) &&
               upperBounds.Width() >= 16.0F && upperBounds.Height() >= 18.0F &&
               std::fabs(upperBounds.CenterX() - kCtrUpperScreenWidth * 0.5F) <= 140.0F &&
               ((upperBounds.Height() <= kFileModeBannerMaxHeight &&
                 upperBounds.Width() <= kFileModeBannerMaxWidth) ||
                (vertexCount > 6U && upperBounds.Height() <= 90.0F))) {
        if (coveredByWindow) {
            placement.Hidden = true;
        } else {
            placement.Moves = true;
            placement.Scale = kFileModeBannerScale;
            placement.AnchorX = kCtrUpperScreenWidth * 0.5F;
            placement.AnchorY = upperBounds.CenterY();
            placement.TargetX = kFileModeBannerTarget.X;
            placement.TargetY = kFileModeBannerTarget.Y;
        }
    } else if ((scene == CtrSingleScreenScene::FileSelect || scene == CtrSingleScreenScene::FileInfo) &&
               (kFileLogoUpperRegion.Contains(upperBounds, 0.0F) ||
                (upperBounds.Width() >= kFileLogoShadowMinimumWidth &&
                 kFileLogoShadowUpperRegion.Contains(upperBounds, 0.0F)))) {
        placement.Moves = true;
        placement.Scale = kFileLogoScale;
        placement.AnchorX = kFileLogoAnchor.X;
        placement.AnchorY = kFileLogoAnchor.Y;
        placement.TargetX = kFileLogoTarget.X;
        placement.TargetY = kFileLogoTarget.Y;
    }
    return placement;
}

CtrSingleScreenViewport CtrUpperScreenViewportFor(const CtrUpperScreenPlacement& placement,
                                                  float wideFactor) noexcept {
    // Upper pixel (ux, uy) of a clip-space point under a viewport with corner
    // (cx, cy) and the upper pass's half sizes scaled by s:
    //   ux = 400 - cy - s * 200 * (ndcY + 1),  uy = 240 - cx - s * 120 * (ndcX + 1).
    // The anchor must land on the target: cy = 400 - Tx - s * (400 - Ax),
    // cx = 240 - Ty - s * (240 - Ay).
    // Stretched over a target widened by f with the projection's row for clip
    // y multiplied by 1/f, a point lands at target y f * cy + s * 200 * ndcY +
    // f * s * 200, and an unmoved point with upper x Tx at 200 - Tx + f * 200.
    // Solving for cy gives the line below (the same as above for f = 1).
    const float scale = placement.Scale;
    const float factor = wideFactor > 1.0F ? wideFactor : 1.0F;
    const float halfUpper = kCtrUpperScreenWidth * 0.5F;
    const float effectiveTargetX =
        placement.TargetX + placement.WideSide * (factor - 1.0F) * halfUpper;
    CtrSingleScreenViewport viewport;
    viewport.Scale = scale;
    viewport.HalfWidth = kCtrTargetHalfWidth * scale;
    viewport.HalfHeight = kCtrUpperTargetHalfHeight * scale;
    viewport.CornerX = static_cast<int16_t>(std::lround(
        kCtrUpperScreenHeight - placement.TargetY - scale * (kCtrUpperScreenHeight - placement.AnchorY)));
    viewport.CornerY = static_cast<int16_t>(std::lround(
        (halfUpper - effectiveTargetX - scale * (halfUpper - placement.AnchorX)) / factor +
        halfUpper * (1.0F - scale)));
    return viewport;
}

CtrScreenPoint CtrUpperToMovedUpper(const CtrSingleScreenViewport& viewport, CtrScreenPoint upper) noexcept {
    return {kCtrUpperScreenWidth - static_cast<float>(viewport.CornerY) -
                viewport.Scale * (kCtrUpperScreenWidth - upper.X),
            kCtrUpperScreenHeight - static_cast<float>(viewport.CornerX) -
                viewport.Scale * (kCtrUpperScreenHeight - upper.Y)};
}

CtrWidescreenPlacement PlaceCtrWidescreenElement(bool known, float left, float right) noexcept {
    CtrWidescreenPlacement placement;
    if (!known || !(right > left)) return placement;
    // Reaches both edges: a layer of the whole screen.
    if (left <= 1.0F && right >= kCtrUpperScreenWidth - 1.0F) {
        placement.Stretch = true;
        return placement;
    }
    // Wider than half the screen: a panel or a title, kept in the middle.
    if (right - left > kCtrUpperScreenWidth * 0.5F) return placement;
    const float centre = (left + right) * 0.5F;
    if (centre < kCtrUpperScreenWidth / 3.0F) placement.Shift = -1.0F;
    else if (centre > kCtrUpperScreenWidth * 2.0F / 3.0F) placement.Shift = 1.0F;
    return placement;
}

bool IsCtrCourseLivesValueElement(const CtrLowerScreenElement& element,
                                  float livesAnchorLeftX) noexcept {
    return element.BoundsKnown && element.Bounds.Left >= livesAnchorLeftX + 12.0F;
}

} // namespace Sm3dlNativeGame
