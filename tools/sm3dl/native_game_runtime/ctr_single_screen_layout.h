#pragma once

// Layout of the single-screen presentation (ctr_single_screen.h): where each
// element of a title's lower screen goes on the upper screen, by scene.
//
// Everything here is plain geometry with no dependency on the PICA queue, so
// it is tested on its own (ctr_single_screen_layout_tests.cpp). The rules and
// every number they use are data in ctr_single_screen_layout.cpp, in one
// block at the top of that file.
//
// Coordinates:
//  - lower screen: pixels, 320x240, origin top-left;
//  - upper screen: pixels, 400x240, origin top-left;
//  - target: the 240x400 render target both screens are drawn into, rotated
//    a quarter turn. Target x runs along the screens' height, target y along
//    their width.
// The two functions that turn target or clip coordinates into screen pixels
// (CtrLowerScreenPointFromNdc, CtrUpperScreenPointFromTarget) hold the 3DS
// screen orientation assumptions. They are consistent with each
// other and with the measured lower display transfer (it starts 80 lines into
// the target), but they have not been compared with a screenshot.

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace Sm3dlNativeGame {

inline constexpr float kCtrLowerScreenWidth = 320.0F;
inline constexpr float kCtrLowerScreenHeight = 240.0F;
inline constexpr float kCtrUpperScreenWidth = 400.0F;
inline constexpr float kCtrUpperScreenHeight = 240.0F;
// Viewport half sizes of the two passes in the rotated target.
inline constexpr float kCtrTargetHalfWidth = 120.0F;
inline constexpr float kCtrLowerTargetHalfHeight = 160.0F;
inline constexpr float kCtrUpperTargetHalfHeight = 200.0F;

struct CtrScreenPoint {
    float X = 0.0F;
    float Y = 0.0F;
};

// HUD scaling bounds and safe-area corner margins (upper-screen pixels, 400x240).
inline constexpr float kCtrHudMinScale = 0.75F;
inline constexpr float kCtrHudMaxScale = 1.35F;
inline constexpr float kCtrHudSafeMarginX = 16.0F;
inline constexpr float kCtrHudSafeMarginTop = 9.0F;

[[nodiscard]] constexpr float ClampCtrHudScale(float scale) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(scale);
    if ((bits & 0x7F800000U) == 0x7F800000U) {
        if ((bits & 0x007FFFFFU) != 0U) return 1.0F;
        return (bits & 0x80000000U) != 0U ? kCtrHudMinScale : kCtrHudMaxScale;
    }
    if (scale < kCtrHudMinScale) return kCtrHudMinScale;
    if (scale > kCtrHudMaxScale) return kCtrHudMaxScale;
    return scale;
}

// Scales a HUD target point away from its corner safe margin ((16, 9),
// (384, 9), (200, 9), (16, 231), or (384, 231)) proportionally to
// ClampCtrHudScale(hudScale). Points already outside the safe margin
// (targetX < 16 on the left, targetX > 384 on the right, targetY < 9 at the
// top, targetY > 231 at the bottom) stay untouched so tight-margin regions
// never drift off-screen.
[[nodiscard]] constexpr CtrScreenPoint ScaleCtrHudCornerTarget(float targetX, float targetY, float wideSide,
                                                               float hudScale) noexcept {
    const float s = ClampCtrHudScale(hudScale);
    const float rightMargin = kCtrUpperScreenWidth - kCtrHudSafeMarginX;
    const float centerX = kCtrUpperScreenWidth * 0.5F;
    const float bottomMargin = kCtrUpperScreenHeight - kCtrHudSafeMarginTop;

    float outX = targetX;
    if (wideSide < 0.0F) {
        if (targetX >= kCtrHudSafeMarginX) {
            outX = kCtrHudSafeMarginX + (targetX - kCtrHudSafeMarginX) * s;
        }
    } else if (wideSide > 0.0F) {
        if (targetX <= rightMargin) {
            outX = rightMargin - (rightMargin - targetX) * s;
        }
    } else {
        outX = centerX + (targetX - centerX) * s;
    }

    float outY = targetY;
    if (targetY <= kCtrUpperScreenHeight * 0.5F) {
        if (targetY >= kCtrHudSafeMarginTop) {
            outY = kCtrHudSafeMarginTop + (targetY - kCtrHudSafeMarginTop) * s;
        }
    } else {
        if (targetY <= bottomMargin) {
            outY = bottomMargin - (bottomMargin - targetY) * s;
        }
    }

    return {outX, outY};
}

struct CtrHudScalePreset {
    std::string_view Label;
    std::string_view Token;
    float Scale = 1.0F;
};

inline constexpr size_t kCtrHudScalePresetCount = 4U;
inline constexpr size_t kCtrHudDefaultScaleIndex = 1U;
inline constexpr std::array<CtrHudScalePreset, kCtrHudScalePresetCount> kCtrHudScalePresets{{
    {"Compact", "compact", 0.85F},
    {"Normal", "normal", 1.00F},
    {"Large", "large", 1.15F},
    {"Extra large", "xlarge", 1.25F},
}};

[[nodiscard]] constexpr float CtrHudScaleForIndex(size_t index) noexcept {
    return index < kCtrHudScalePresets.size() ? kCtrHudScalePresets[index].Scale
                                              : kCtrHudScalePresets[kCtrHudDefaultScaleIndex].Scale;
}

[[nodiscard]] constexpr size_t ParseCtrHudScaleIndex(std::string_view text) noexcept {
    const auto isSpace = [](char c) constexpr noexcept {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n';
    };
    while (!text.empty() && isSpace(text.front())) text.remove_prefix(1U);
    while (!text.empty() && isSpace(text.back())) text.remove_suffix(1U);
    if (text.empty()) return kCtrHudDefaultScaleIndex;

    const auto equalsLower = [&](std::string_view token) constexpr noexcept {
        if (text.size() != token.size()) return false;
        for (size_t i = 0U; i < text.size(); ++i) {
            char c = text[i];
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            if (c != token[i]) return false;
        }
        return true;
    };

    if (equalsLower("0") || equalsLower("compact") || equalsLower("small")) return 0U;
    if (equalsLower("1") || equalsLower("normal") || equalsLower("default")) return 1U;
    if (equalsLower("2") || equalsLower("large") || equalsLower("big")) return 2U;
    if (equalsLower("3") || equalsLower("xlarge") || equalsLower("extra_large") ||
        equalsLower("extra large") || equalsLower("extra-large")) {
        return 3U;
    }

    bool isPercent = false;
    std::string_view num = text;
    if (!num.empty() && num.back() == '%') {
        isPercent = true;
        num.remove_suffix(1U);
        while (!num.empty() && isSpace(num.back())) num.remove_suffix(1U);
    }
    if (num.empty()) return kCtrHudDefaultScaleIndex;

    double value = 0.0;
    double fracScale = 0.1;
    bool seenDot = false;
    bool seenDigit = false;
    for (char c : num) {
        if (c >= '0' && c <= '9') {
            seenDigit = true;
            const double digit = static_cast<double>(c - '0');
            if (!seenDot) {
                value = value * 10.0 + digit;
            } else {
                value += digit * fracScale;
                fracScale *= 0.1;
            }
        } else if (c == '.' && !seenDot) {
            seenDot = true;
        } else {
            return kCtrHudDefaultScaleIndex;
        }
    }
    if (!seenDigit || !(value > 0.0)) return kCtrHudDefaultScaleIndex;
    if (isPercent || value >= 10.0) value /= 100.0;

    const float clamped = ClampCtrHudScale(static_cast<float>(value));
    size_t bestIndex = kCtrHudDefaultScaleIndex;
    float bestDiff = 1.0e9F;
    for (size_t i = 0U; i < kCtrHudScalePresets.size(); ++i) {
        const float diff = clamped >= kCtrHudScalePresets[i].Scale
                               ? clamped - kCtrHudScalePresets[i].Scale
                               : kCtrHudScalePresets[i].Scale - clamped;
        if (diff < bestDiff) {
            bestDiff = diff;
            bestIndex = i;
        }
    }
    return bestIndex;
}

// A rectangle in screen pixels. The default value is empty and grows with
// Include().
struct CtrLowerScreenRect {
    float Left = 320.0F;
    float Top = 240.0F;
    float Right = 0.0F;
    float Bottom = 0.0F;

    [[nodiscard]] constexpr bool Valid() const noexcept { return Left < Right && Top < Bottom; }
    [[nodiscard]] constexpr float Width() const noexcept { return Right - Left; }
    [[nodiscard]] constexpr float Height() const noexcept { return Bottom - Top; }
    [[nodiscard]] constexpr float CenterX() const noexcept { return (Left + Right) * 0.5F; }
    [[nodiscard]] constexpr float CenterY() const noexcept { return (Top + Bottom) * 0.5F; }
    [[nodiscard]] constexpr bool Contains(CtrScreenPoint point) const noexcept {
        return point.X >= Left && point.X <= Right && point.Y >= Top && point.Y <= Bottom;
    }
    // other lies inside this rectangle grown by tolerance on every side.
    [[nodiscard]] constexpr bool Contains(const CtrLowerScreenRect& other, float tolerance) const noexcept {
        return other.Left >= Left - tolerance && other.Right <= Right + tolerance &&
               other.Top >= Top - tolerance && other.Bottom <= Bottom + tolerance;
    }
    constexpr void Include(CtrScreenPoint point) noexcept {
        if (point.X < Left) Left = point.X;
        if (point.X > Right) Right = point.X;
        if (point.Y < Top) Top = point.Y;
        if (point.Y > Bottom) Bottom = point.Y;
    }
};

// Where one lower-screen element goes on the upper screen: the lower-screen
// point (AnchorX, AnchorY) lands on the upper-screen point (TargetX, TargetY)
// and everything scales around it.
struct CtrSingleScreenPlacement {
    bool Hidden = false;
    float Scale = 1.0F;
    float AnchorX = 0.0F;
    float AnchorY = 0.0F;
    float TargetX = 0.0F;
    float TargetY = 0.0F;
    // Widescreen: the side of the picture the element keeps its distance
    // from when the picture is wider than 400 pixels (-1 = left edge,
    // +1 = right edge, 0 = it stays centred with the 400-pixel layout).
    float WideSide = 0.0F;
    // Widescreen: stretched over the whole widened picture instead (a copy
    // of the frame, which holds the widened picture).
    bool WideStretch = false;
};

// One draw of the lower pass as the layout sees it.
struct CtrLowerScreenElement {
    CtrLowerScreenRect Bounds;
    uint16_t TextureWidth = 0;
    uint16_t TextureHeight = 0;
    uint32_t VertexCount = 0;
    bool BoundsKnown = false;
    // How many backdrop-sized draws the pass had issued up to and including
    // this one. A screen drawn over another (the pause panel over the in-level
    // screen) starts with its own backdrop, so its elements have a higher
    // layer than the screen underneath even where their rectangles overlap.
    uint8_t Layer = 0;
    // Drawn after a dimming layer (IsCtrLowerScreenDimOverlay) in the same
    // pass: part of whatever the game put in front of the dimmed screen.
    bool AfterDimOverlay = false;
    // Drawn after a frame copy in the same pass (IsCtrLowerScreenFrameCapture).
    bool AfterFrameCapture = false;
    // A piece of a message window (IsCtrLowerScreenWindowPiece) or drawn
    // after one in the same pass: the window, its message and its buttons.
    bool InWindow = false;
    // A backdrop's vertex colour (the vertex program's colour output of its
    // first vertex), when it could be computed: the lower screen's fades are
    // backdrops whose alpha rises (the title prompt's fade after A).
    std::array<float, 4> Color{};
    bool ColorKnown = false;
    // PICA TEV text foreground and outline constant colours (registers 0x00DB
    // and 0x00F3), used by layout text draws to distinguish unlocked world tabs.
    uint32_t TevStage0Constant = 0;
    uint32_t TevStage1Constant = 0;
};

enum class CtrSingleScreenScene : uint8_t {
    Unknown,  // no known signature (title controls guide, transitions): nothing is drawn
    Menu,     // a lower screen with button rows (file select, dialogs)
    Course,   // in a level: status strip + reserve item
    Pause,    // in a level, paused: button rows over the in-level screen
    Map,      // world map: the level-progress panel
    Dialog,   // outside a level, the lower screen dimmed behind a notice (on either screen)
    MapPause, // world map, paused: two button rows over the map's lower screen
    TitleMenu, // two button rows under a title of the upper screen (game over)
    Window,   // a message window with one or two buttons, over whatever the lower screen showed
    Title,      // title screen: controls guide and the start prompt
    FileSelect, // file select: three file rows
    FileInfo,   // file select, one file's details: paper card and copy/erase buttons
    PhotoAlbumMenu, // photo album viewer: prev/next arrows, page badge, back and SD save
};
inline constexpr size_t kCtrSingleScreenSceneCount = 13;

[[nodiscard]] std::string_view CtrSingleScreenSceneName(CtrSingleScreenScene scene) noexcept;
// "menu", "course", "pause", "map", "dialog", "map_pause", "title_menu", "window", "title", "file_select", "file_info", "photo_album", "unknown"; false for anything else.
[[nodiscard]] bool ParseCtrSingleScreenScene(std::string_view name, CtrSingleScreenScene& scene) noexcept;

// A region of the lower screen and what happens to the elements inside it.
struct CtrSingleScreenRegionRule {
    std::string_view Name;
    CtrLowerScreenRect Region;
    CtrSingleScreenPlacement Placement;
    // The rule applies to elements of at least this layer (0: any).
    uint8_t MinimumLayer = 0;
    // The rule applies only to elements drawn after a dimming layer.
    bool RequiresAfterDimOverlay = false;
    // The rule applies only to elements at least this wide (lower-screen
    // pixels; 0: any). It tells a bar apart from the pieces drawn on it.
    float MinimumWidth = 0.0F;
    // The rule applies only to a message window's pieces (InWindow).
    bool RequiresInWindow = false;
    // The rule applies only to elements at least this tall (0: any).
    float MinimumHeight = 0.0F;
    // The rule applies only to elements at most this wide / tall (0: any).
    float MaximumWidth = 0.0F;
    float MaximumHeight = 0.0F;
    // The rule applies only to elements with this texture size (0: any).
    uint16_t TextureWidth = 0;
    uint16_t TextureHeight = 0;
};

struct CtrSingleScreenSceneLayout {
    CtrSingleScreenScene Scene = CtrSingleScreenScene::Unknown;
    // First rule whose region contains the element wins.
    std::span<const CtrSingleScreenRegionRule> Regions;
    // Elements in no region.
    CtrSingleScreenPlacement Default;
};

[[nodiscard]] const CtrSingleScreenSceneLayout& CtrSingleScreenLayoutFor(CtrSingleScreenScene scene) noexcept;

// The scene a lower pass shows, from the rectangles of its draws.
// previousScene lets an active Course continue while the reserve item ring
// shrinks or hides on flagpole grab before the course-clear wipe starts.
[[nodiscard]] CtrSingleScreenScene ClassifyCtrSingleScreenScene(
    std::span<const CtrLowerScreenElement> elements,
    CtrSingleScreenScene previousScene = CtrSingleScreenScene::Unknown) noexcept;

// The lower screen's own backdrop: a draw that covers almost all of it.
[[nodiscard]] bool IsCtrLowerScreenBackdrop(const CtrLowerScreenElement& element) noexcept;
// A backdrop wider than the lower screen: the dark layer the game draws over
// a screen that a notice has made inactive (measured 400 pixels wide).
[[nodiscard]] bool IsCtrLowerScreenDimOverlay(const CtrLowerScreenElement& element) noexcept;
// One of the four quarters of a message window's frame (the confirmation
// windows of the game: "Return to the title screen?", Cancel / OK).
[[nodiscard]] bool IsCtrLowerScreenWindowPiece(const CtrLowerScreenElement& element) noexcept;

// A raw copy of the whole 240x400 target drawn over the lower screen: the
// game fades the lower screen this way at some transitions (after a file is
// chosen: the copy, then a white layer over the screen). Measured: one quad
// of the lower pass with the bounds (-80, 0)-(400, 240) and a 256x512
// texture.
[[nodiscard]] bool IsCtrLowerScreenFrameCapture(const CtrLowerScreenElement& element) noexcept;
// A fade layer of the lower screen: exactly the screen's rectangle, an 8x8
// texture (a plain fill), white or black vertex colour (Color, ColorKnown),
// alpha 0 to 1 (the title after A, a level's start). The wipe curtain's
// layers are wider with a 32x32 texture; the world map's 8x64 layer is not one.
[[nodiscard]] bool IsCtrLowerScreenFadeLayer(const CtrLowerScreenElement& element) noexcept;
// One of FileSelect's four animated selection cursor corner brackets on
// Layer >= 2 around the highlighted file row (10..24 px square near a slot's
// top or bottom edge on the left [34..62] or right [290..326] rim).
[[nodiscard]] constexpr bool IsCtrFileSelectCursorBracket(const CtrLowerScreenElement& element) noexcept {
    if (!element.BoundsKnown || element.Layer < 2U) return false;
    const auto& b = element.Bounds;
    if (!b.Valid()) return false;
    const float w = b.Width();
    const float h = b.Height();
    if (w < 10.0F || w > 24.0F || h < 10.0F || h > 24.0F) return false;
    const float cy = b.CenterY();
    if (cy < 0.0F || cy > 208.0F) return false;
    const int slot = cy < 72.0F ? 0 : (cy < 136.0F ? 1 : 2);
    const float slotTop = 8.0F + static_cast<float>(slot) * 64.0F;
    const float slotBottom = slotTop + 64.0F;
    const bool nearVertEdge = (b.Top <= slotTop + 20.0F) || (b.Bottom >= slotBottom - 20.0F);
    if (!nearVertEdge) return false;
    const bool onLeftEdge = b.Left >= 34.0F && b.Left <= 62.0F;
    const bool onRightEdge = b.Left >= 290.0F && b.Left <= 326.0F;
    return onLeftEdge || onRightEdge;
}
// The placement of the scene's item box (the rule named reserve_item), if the
// scene has one: the stored item's 3D model is placed with it.
[[nodiscard]] const CtrSingleScreenPlacement* CtrSingleScreenReserveItemPlacement(CtrSingleScreenScene scene) noexcept;
// Scaled placement for the scene's reserve item box (2D ring and 3D model),
// pinned to the left safe margin and above the bottom status pill.
[[nodiscard]] std::optional<CtrSingleScreenPlacement> PlaceCtrReserveItem(CtrSingleScreenScene scene,
                                                                          float hudScale = 1.0F) noexcept;
// Off by default (SM3DL_FADE_CAPTURE=1, config/fade_capture): a frame copy
// is placed over the upper picture (lower x -80 at upper x 0, stretched with
// 16:9) and a full-screen layer after it over the whole upper picture, in any
// scene, so such a fade shows what the screen showed (the file rows). Raw
// copies of the composed target are withheld until the lower pass has drawn,
// so the copy holds the composed picture. In the frame before the fade the
// game draws the copy over its own pieces; the copy shows the same picture
// there, and the `dialog` rules would hide the pieces under it.
void SetCtrSingleScreenFadeCapture(bool enabled) noexcept;
[[nodiscard]] bool CtrSingleScreenFadeCapture() noexcept;

// The rule that applies to an element in a scene: nullptr for the scene's
// default (and for a backdrop or an element of unknown bounds, both hidden).
[[nodiscard]] const CtrSingleScreenRegionRule* FindCtrSingleScreenRegionRule(
    CtrSingleScreenScene scene, const CtrLowerScreenElement& element) noexcept;
// Applies HUD scaling and course-timer adjustments to a region rule's placement.
[[nodiscard]] CtrSingleScreenPlacement ScaleCtrSingleScreenRegionPlacement(
    CtrSingleScreenScene scene, const CtrSingleScreenRegionRule& rule,
    bool courseTimerHidden = false, float hudScale = 1.0F) noexcept;
[[nodiscard]] CtrSingleScreenPlacement PlaceCtrLowerScreenElement(
    CtrSingleScreenScene scene, const CtrLowerScreenElement& element,
    bool courseTimerHidden = false, float hudScale = 1.0F) noexcept;

// --- upper-screen pieces that move -------------------------------------------------

// A scene may move or resize pieces of the upper screen's own 2D layer (the
// PAUSE title moves up so that the title and the buttons placed under it sit
// in the middle of the picture; the world map's reserve-item slot becomes
// small). The upper-screen point (AnchorX, AnchorY) lands on
// (TargetX, TargetY) and the piece scales around it; all in upper pixels.
struct CtrUpperScreenPlacement {
    bool Moves = false;
    // The piece is not drawn at all (the 3DS's "3D" hint icons in a level).
    bool Hidden = false;
    float Scale = 1.0F;
    float AnchorX = 0.0F;
    float AnchorY = 0.0F;
    float TargetX = 0.0F;
    float TargetY = 0.0F;
    // Widescreen: the side of the picture the moved upper piece keeps its
    // distance from when wider than 400 pixels (-1 = left edge, +1 = right
    // edge, 0 = centred with the 400-pixel layout).
    float WideSide = 0.0F;
};

// The scene has such a rule (its upper 2D draws have to be measured).
[[nodiscard]] bool CtrSingleScreenSceneMovesUpperElements(CtrSingleScreenScene scene) noexcept;
// A draw of the scene with this first texture can be subject to a rule. In a
// level only a few small textures can (the hint icons), so the level's HUD is
// not measured draw by draw.
[[nodiscard]] bool CtrSingleScreenUpperRuleMayApply(CtrSingleScreenScene scene, uint16_t textureWidth,
                                                    uint16_t textureHeight) noexcept;
// The title draws its 2D layer (HUD, titles) with vertex programs whose
// projection matrix starts at one of the first float uniforms, and its 3D
// scene with programs that keep it elsewhere. firstRow: the uniform index of
// the projection's first row (ctr_single_screen.cpp, FindProjectionRows).
[[nodiscard]] bool CtrSingleScreenIsLayoutProjectionRow(uint32_t firstRow) noexcept;
// The placement for a piece of the upper screen's 2D layer with these bounds
// (upper pixels); Moves is false when no rule of the scene applies.
// textureWidth/Height: the piece's first texture, 0 when not known (a rule
// that tells pieces apart by their texture then goes by the place alone).
// coveredByWindow: true when a confirmation window or dialog is active on top
// of `scene` (hides an underlying PAUSE header so it cannot bleed through while
// the modal fades in or out).
// scopeActive: true when a fullscreen telescope or cannon scope overlay is
// active on the upper screen (hides the 3DS GuideGyro icon and prevents
// Course HUD overlays from colliding with scope controls).
// courseResultTransition: true while transitioning out of a Course into
// Unknown (COURSE CLEAR! -> yellow wipe and tally glide) so Coins and Timer
// keep their compact Course HUD placement during the wipe and smoothly ease
// back to full size as they glide to the centre tally.
// hideHud: true to suppress gameplay HUD elements on Course and Map while
// leaving menus, dialogs, pauses, and result tallies untouched.
// vertexCount: draw's vertex count (0 when unknown), used on FileSelect/FileInfo
// to distinguish multi-glyph COPY/DELETE header banners from the full logo.
[[nodiscard]] CtrUpperScreenPlacement PlaceCtrUpperScreenElement(CtrSingleScreenScene scene,
                                                                 const CtrLowerScreenRect& upperBounds,
                                                                 uint16_t textureWidth = 0,
                                                                 uint16_t textureHeight = 0,
                                                                 bool coveredByWindow = false,
                                                                 bool scopeActive = false,
                                                                 bool courseResultTransition = false,
                                                                 float hudScale = 1.0F,
                                                                 bool hideHud = false,
                                                                 uint32_t vertexCount = 0U) noexcept;

// Fullscreen binocular/cannon scope mask (GameTelescope PicFilterL/PicFilterR
// and GameCannonScope PicFilter: textured 64x64 MyCannon.bclim stretched past
// both top and bottom screen edges).
[[nodiscard]] bool IsCtrUpperScreenScopeOverlay(const CtrLowerScreenRect& upperBounds,
                                                uint16_t textureWidth, uint16_t textureHeight,
                                                bool textureEnabled = true) noexcept;

// Localized MessageFont14 / MessageFont18 glyph-sheet dimensions across all
// supported languages (including 256x32 French MessageFont18 and 256x64
// FR/DE/PT/ES MessageFont14/18), distinct from 32x256 PictureFont20 HUD digits.
[[nodiscard]] bool IsCtrMessageFontSheet(uint16_t textureWidth, uint16_t textureHeight) noexcept;

// Upper-screen modal pop-up window frame or shadow (WindowSave, WindowInterval,
// WindowMessage: 16x16 MyWindow/MyWindowShadow 24-vertex 4-quadrant border).
[[nodiscard]] bool IsCtrUpperScreenModalWindowFrame(const CtrLowerScreenRect& upperBounds,
                                                    uint16_t textureWidth, uint16_t textureHeight,
                                                    bool textureEnabled, uint32_t vertexCount) noexcept;

// Centered compact placement (0.60x around (200, 120), matching top-screen HUD
// scaling) for an upper-screen modal pop-up frame and its child icons/text/Mii
// balloon, while leaving fullscreen scrims, bottom-right (A) prompts, and
// WindowSaving's bottom strip untouched.
[[nodiscard]] CtrUpperScreenPlacement PlaceCtrUpperScreenModalElement(
    const CtrLowerScreenRect& upperBounds,
    const CtrLowerScreenRect& modalFrameBounds,
    uint16_t textureWidth, uint16_t textureHeight,
    bool textureEnabled, uint32_t vertexCount) noexcept;

// The game's cutscene frame (CinemaFrame: black bars along the top and the
// bottom edge of the upper screen, one draw of two quads), from a piece's
// bounds and vertex count.
[[nodiscard]] bool IsCtrUpperScreenCutsceneFrame(const CtrLowerScreenRect& upperBounds, uint32_t vertexCount) noexcept;
// While the bars are up, the scene's lower-screen pieces are not drawn (on the
// map the upper screen's own HUD is not there either: Mario arriving from the
// intro).
[[nodiscard]] bool CtrSingleScreenSceneHidesUnderCutsceneBars(CtrSingleScreenScene scene) noexcept;

// --- placement math -------------------------------------------------------------

// The viewport that draws a lower-pass draw at a placement: the lower pass's
// own viewport scaled and moved inside the target. The corner is whole pixels
// (the renderer's viewport state holds integers), so a placement is honoured
// to within half a pixel; the functions below use the rounded corner, which is
// what is drawn.
struct CtrSingleScreenViewport {
    float HalfWidth = kCtrTargetHalfWidth;
    float HalfHeight = kCtrLowerTargetHalfHeight;
    int16_t CornerX = 0;
    int16_t CornerY = 0;
    float Scale = 1.0F;
};

// A lower-pass draw of a composed frame that was moved onto the upper screen.
struct CtrSingleScreenPlacedElement {
    CtrLowerScreenRect Bounds;          // lower-screen pixels
    CtrSingleScreenViewport Viewport;   // the viewport it was drawn with
    std::string_view Rule;              // region rule name, empty for the scene default
    // Widescreen: how far right of its place on the centred 400-pixel
    // picture the element is presented, in upper-screen pixels.
    float PresentedShift = 0.0F;
};

[[nodiscard]] CtrSingleScreenViewport CtrSingleScreenViewportFor(
    const CtrSingleScreenPlacement& placement) noexcept;

// Orientation assumptions (see the top of this file).
// Lower-screen pixel of a clip-space point drawn with the lower pass's
// viewport (corner 0,0, half size 120x160).
[[nodiscard]] constexpr CtrScreenPoint CtrLowerScreenPointFromNdc(float ndcX, float ndcY) noexcept {
    return {(1.0F - ndcY) * kCtrLowerTargetHalfHeight, (1.0F - ndcX) * kCtrTargetHalfWidth};
}
// Upper-screen pixel of a target pixel.
[[nodiscard]] constexpr CtrScreenPoint CtrUpperScreenPointFromTarget(float targetX, float targetY) noexcept {
    return {kCtrUpperScreenWidth - targetY, kCtrUpperScreenHeight - targetX};
}
// Target pixel of a clip-space point under a viewport.
[[nodiscard]] constexpr CtrScreenPoint CtrTargetPointFromNdc(const CtrSingleScreenViewport& viewport, float ndcX,
                                                             float ndcY) noexcept {
    return {static_cast<float>(viewport.CornerX) + (ndcX + 1.0F) * viewport.HalfWidth,
            static_cast<float>(viewport.CornerY) + (ndcY + 1.0F) * viewport.HalfHeight};
}

// Widescreen: where a 2D element of the upper image goes when the presented
// picture is wider than the 400 native pixels. Stretch: over the whole
// widened width, like the scene (backgrounds, fades, bars across the screen).
// Otherwise it keeps its size and moves with a side: Shift -1 = its distance
// from the left edge is kept, +1 = from the right edge, 0 = centred.
struct CtrWidescreenPlacement {
    bool Stretch = false;
    float Shift = 0.0F;

    bool operator==(const CtrWidescreenPlacement&) const = default;
};

// `left`/`right`: the element's extent in upper-screen pixels (0..400);
// known = false when it could not be measured.
[[nodiscard]] CtrWidescreenPlacement PlaceCtrWidescreenElement(bool known, float left, float right) noexcept;

// The viewport that draws an upper-pass draw at a placement: the upper pass's
// own viewport (corner 0,0, half size 120x200) scaled and moved. wideFactor:
// 1, or for a draw that is stretched over a widened target with its
// projection narrowed by the same factor (ctr_single_screen.h, widescreen),
// that factor: the piece then lands where a piece at the target would be on
// the widened picture.
[[nodiscard]] CtrSingleScreenViewport CtrUpperScreenViewportFor(const CtrUpperScreenPlacement& placement,
                                                                float wideFactor = 1.0F) noexcept;
// Upper-screen pixel where such a viewport (wideFactor 1) draws the upper
// pixel `upper` of the unmoved picture.
[[nodiscard]] CtrScreenPoint CtrUpperToMovedUpper(const CtrSingleScreenViewport& viewport,
                                                  CtrScreenPoint upper) noexcept;

// Upper-screen pixel where a lower-screen pixel is drawn by the viewport, and
// the inverse.
[[nodiscard]] CtrScreenPoint CtrLowerToUpper(const CtrSingleScreenViewport& viewport, CtrScreenPoint lower) noexcept;
[[nodiscard]] CtrScreenPoint CtrUpperToLower(const CtrSingleScreenViewport& viewport, CtrScreenPoint upper) noexcept;
// Upper-screen rectangle of a lower-screen rectangle.
[[nodiscard]] CtrLowerScreenRect CtrLowerToUpper(const CtrSingleScreenViewport& viewport,
                                                 const CtrLowerScreenRect& lower) noexcept;

// --- positions other code needs -----------------------------------------------

// Lower-screen point a tap must hit to take the reserve item out in a level.
[[nodiscard]] CtrScreenPoint CtrCourseReserveItemTouchPoint() noexcept;
// True for the value glyph draws ('x' and digits) of the Course Lives counter,
// drawn to the right of the primary character face icon at livesAnchorLeftX.
[[nodiscard]] bool IsCtrCourseLivesValueElement(const CtrLowerScreenElement& element,
                                                float livesAnchorLeftX) noexcept;

// Button hints for what the 3DS did by touch (drawn as an overlay in the
// style of the Switch's own Mario games): on the world map L before the
// first world tab and R after the last (L/R switch worlds), minus beside the
// Mario/Luigi button; in a level D-pad Up beside the stored item's ring.
enum class CtrButtonHintKind : uint8_t { L, R, Minus, DpadUp };
struct CtrButtonHint {
    CtrButtonHintKind Kind = CtrButtonHintKind::L;
    // Centre on the presented upper picture (x 0 to 400 times the widescreen
    // factor, y 0-240), and the height of the icon there.
    CtrScreenPoint Center;
    float Height = 0.0F;
};
// Bitmask (bits 0-7) of unlocked world tabs seen on the map's tab bar
// (0 when the full 8-tab row is not currently visible on screen).
[[nodiscard]] uint8_t DetectCtrUnlockedWorldTabMask(std::span<const CtrLowerScreenElement> elements,
                                                    int selectedWorldTab) noexcept;
// selectedWorldTab: 0-7 or negative (unknown); characterButton: the
// Mario/Luigi button is on the map's lower screen; unlockedWorldTabMask:
// bitmask of unlocked tabs (bits 0-7, default 0xFF when unknown/all unlocked).
[[nodiscard]] std::vector<CtrButtonHint> CtrSingleScreenButtonHints(CtrSingleScreenScene scene, int selectedWorldTab,
                                                                    bool characterButton, float wideFactor,
                                                                    uint8_t unlockedWorldTabMask = 0xFFU,
                                                                    float hudScale = 1.0F);
// Lower-screen point a tap must hit on the world map to switch between Mario
// and Luigi (the button exists once Luigi is unlocked).
[[nodiscard]] CtrScreenPoint CtrMapCharacterButtonTouchPoint() noexcept;

enum class CtrTitleParallaxMode : uint8_t {
    Off = 0,
    RightStick = 1,
    Sway = 2,
};

struct CtrTitleParallaxConfig {
    CtrTitleParallaxMode Mode = CtrTitleParallaxMode::Off;
    float Amplitude = 0.0F;
};

// Parse config/title_parallax (or SM3DL_TITLE_PARALLAX):
//   "off" / "0" / ""   -> steady 2D camera (default)
//   "stick" / "peek"   -> player-controlled right-stick diorama peek (0.65x)
//   "sway" / "gentle"  -> gentle centered sway (0.35x, latched once per frame)
//   "<positive float>" -> custom sway amplitude clamped to [0, 1.5]
[[nodiscard]] CtrTitleParallaxConfig ParseCtrTitleParallaxConfig(std::string_view text) noexcept;

} // namespace Sm3dlNativeGame
