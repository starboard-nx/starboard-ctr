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

// Course HUD elements a title may hide one by one
// (TitleSettingsProvider::HiddenHudElementsMask).
inline constexpr uint32_t kCtrHudElementLives = 1U << 0U;
inline constexpr uint32_t kCtrHudElementCoins = 1U << 1U;
inline constexpr uint32_t kCtrHudElementMedals = 1U << 2U;
inline constexpr uint32_t kCtrHudElementTimer = 1U << 3U;
inline constexpr uint32_t kCtrHudElementReserveItem = 1U << 4U;
inline constexpr uint32_t kCtrHudElementAllMask = (1U << 5U) - 1U;

// Whether a Course lower-screen region rule ("lives", "star_medals",
// "reserve_item") is hidden by a kCtrHudElement* mask.
[[nodiscard]] constexpr bool CtrCourseHudRuleHiddenByMask(std::string_view ruleName, uint32_t mask) noexcept {
    return (ruleName == "lives" && (mask & kCtrHudElementLives) != 0U) ||
           (ruleName == "star_medals" && (mask & kCtrHudElementMedals) != 0U) ||
           (ruleName == "reserve_item" && (mask & kCtrHudElementReserveItem) != 0U);
}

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

// The 3DS 3D slider the runtime reports for the title's stereo sway (Akokoo
// rc.9 item 7). The title sets up its camera before it is recognised, so the
// slider is up from boot and while the title is shown. The boot window used to
// end only when the Title scene itself was seen: a session that never showed a
// recognised Title (quick resume or a save state at boot, a title screen the
// composer did not classify) kept the slider at 1 for good, and the game then
// drew its 3D indicator at the bottom right of the upper screen and turned
// D-pad Up / Down into its 3D view toggle. Now any scene that can only come
// after the title (title, file select, file info, map, course, their pauses,
// game over, photo album) also ends the boot window. Unknown, Menu, Dialog and
// Window can appear before the title (boot notices) and do not.
[[nodiscard]] constexpr bool CtrSceneEndsTitleSliderBootWindow(CtrSingleScreenScene scene) noexcept {
    switch (scene) {
        case CtrSingleScreenScene::Title:
        case CtrSingleScreenScene::FileSelect:
        case CtrSingleScreenScene::FileInfo:
        case CtrSingleScreenScene::Map:
        case CtrSingleScreenScene::MapPause:
        case CtrSingleScreenScene::Course:
        case CtrSingleScreenScene::Pause:
        case CtrSingleScreenScene::TitleMenu:
        case CtrSingleScreenScene::PhotoAlbumMenu:
            return true;
        default:
            return false;
    }
}

// Explicit non-gameplay menu/title scenes where InputFrameDelay must stay
// cooled and suppressed so idle menu slack never carries over as a 9-11 ms
// stall on the first frame after entering a menu or starting a course.
// Unknown is intentionally excluded because titles without a single-screen
// scene classifier report Unknown during active gameplay.
[[nodiscard]] constexpr bool CtrSceneSuppressesInputFrameDelay(CtrSingleScreenScene scene) noexcept {
    switch (scene) {
        case CtrSingleScreenScene::Title:
        case CtrSingleScreenScene::TitleMenu:
        case CtrSingleScreenScene::FileSelect:
        case CtrSingleScreenScene::FileInfo:
        case CtrSingleScreenScene::Menu:
        case CtrSingleScreenScene::Dialog:
        case CtrSingleScreenScene::Window:
            return true;
        case CtrSingleScreenScene::Unknown:
        case CtrSingleScreenScene::Course:
        case CtrSingleScreenScene::Pause:
        case CtrSingleScreenScene::Map:
        case CtrSingleScreenScene::MapPause:
        case CtrSingleScreenScene::PhotoAlbumMenu:
        default:
            return false;
    }
}

struct CtrTitleSliderLatch {
    bool BootWindowOver = false;
    // Returns whether the 3D slider should be up this step.
    [[nodiscard]] constexpr bool Update(CtrSingleScreenScene scene, bool parallaxEnabled,
                                        bool parallaxActive) noexcept {
        if (CtrSceneEndsTitleSliderBootWindow(scene)) {
            BootWindowOver = true;
        }
        return parallaxActive || (parallaxEnabled && !BootWindowOver);
    }
};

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
// Returns the FileSelect save row index (0..2) highlighted by a Layer >= 2
// native cursor bracket, or -1 if the element is not one. Used to record
// SM3DL's true HighlightedSlot BEFORE hiding the bracket for docked nav.
[[nodiscard]] constexpr int CtrFileSelectCursorBracketSlot(const CtrLowerScreenElement& element) noexcept {
    if (!IsCtrFileSelectCursorBracket(element)) return -1;
    const float cy = element.Bounds.CenterY();
    return cy < 72.0F ? 0 : (cy < 136.0F ? 1 : 2);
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
// hiddenHudElementsMask: kCtrHudElement* bits; on Course, kCtrHudElementCoins
// hides the coin counter and its pickup shine, kCtrHudElementTimer the timer.
struct CtrUpperPanelScaleConfig;

[[nodiscard]] CtrUpperScreenPlacement PlaceCtrUpperScreenElement(CtrSingleScreenScene scene,
                                                                 const CtrLowerScreenRect& upperBounds,
                                                                 uint16_t textureWidth = 0,
                                                                 uint16_t textureHeight = 0,
                                                                 bool coveredByWindow = false,
                                                                 bool scopeActive = false,
                                                                 bool courseResultTransition = false,
                                                                 float hudScale = 1.0F,
                                                                 bool hideHud = false,
                                                                 uint32_t vertexCount = 0U,
                                                                 const CtrUpperPanelScaleConfig* panelScale = nullptr,
                                                                 bool titleCenteredLogo = false,
                                                                 bool upperCurtainActive = false,
                                                                 float upperCurtainCenterX = kCtrUpperScreenWidth * 0.5F,
                                                                 float titleLogoBlend = 1.0F,
                                                                 bool titleLogoPiece = false,
                                                                 uint32_t hiddenHudElementsMask = 0U) noexcept;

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
    bool textureEnabled, uint32_t vertexCount,
    float bannerScale = 0.0F) noexcept;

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

// Switch-proportion scales for upper-screen 2D panels (Akokoo rc.9 item 8).
// Bounds read from the game's own .bclyt files with
// tools/dev/inspect_3ds_layouts.py (upper-screen pixels, 400x240, top-left):
//  - TitleLogo.bclyt: the logo pictures PicDepth1/2A/2B/3A/4A/4B/5A/5B and PicTM
//    span x 55.5..363.6, y 13.2..235.9 in the layout's static pose (the Title
//    pane is moved in by its animation, so the logo is told apart by its
//    textures, not its place). Textures (PICA format): 256x16 ETC1A4 (13),
//    256x128 LA4 (9), 256x32 LA4, 128x64 LA4, 64x64 A8 (8), 64x64 LA4,
//    256x128 A8, 256x64 A8, 16x8 ETC1A4 (TM).
//  - WindowSave.bclyt ("game saved"): window x -11.2..411.2, y 14.4..225.6,
//    shadow x -19.7..419.7, y 7.8..240.2, text x 53.7..346.3, y 95.0..145.0.
//  - WindowInterval.bclyt ("take a break"): window x 8..392, y 24..216, text
//    x 41..359, y 95..153. Both windows: 9-slice quads of MyWindow 16x16
//    RGBA5551 (2) and MyWindowShadow 16x16 ETC1A4, centred on (200, 120).
//  - CounterMarioInfo.bclyt (lives 'x N' of the level intro/result screen):
//    text x 148..252, y 105.5..134.5, centred on (200, 120).
// A scale of 1 (the default of every field) changes nothing.
struct CtrUpperPanelScaleConfig {
    float TitleLogo = 1.0F;   // e.g. 0.75 for a Switch-sized logo
    float Banner = 1.0F;      // "game saved" / "take a break" windows and their text
    float IntroCounter = 1.0F; // coin and life counters of the intro/result screen
};

// Parse an upper-panel scale override (e.g. "0.75", "75%", "1") clamped to [0.5, 1.0].
[[nodiscard]] constexpr float ParseCtrUpperPanelScale(std::string_view text, float fallback) noexcept {
    const auto isSpace = [](char c) constexpr noexcept {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n';
    };
    while (!text.empty() && isSpace(text.front())) text.remove_prefix(1U);
    while (!text.empty() && isSpace(text.back())) text.remove_suffix(1U);
    if (text.empty()) return fallback;
    bool isPercent = false;
    if (text.back() == '%') {
        isPercent = true;
        text.remove_suffix(1U);
        while (!text.empty() && isSpace(text.back())) text.remove_suffix(1U);
    }
    if (text.empty()) return fallback;
    double value = 0.0;
    double frac = 0.1;
    bool seenDot = false;
    bool seenDigit = false;
    for (char c : text) {
        if (c >= '0' && c <= '9') {
            seenDigit = true;
            const double d = static_cast<double>(c - '0');
            if (!seenDot) value = value * 10.0 + d;
            else { value += d * frac; frac *= 0.1; }
        } else if (c == '.' && !seenDot) {
            seenDot = true;
        } else {
            return fallback;
        }
    }
    if (!seenDigit || !(value > 0.0)) return fallback;
    if (isPercent || value >= 10.0) value /= 100.0;
    const float f = static_cast<float>(value);
    return f < 0.5F ? 0.5F : (f > 1.0F ? 1.0F : f);
}

enum class CtrUpperPanelKind : uint8_t { None, TitleLogo, Banner, IntroCounter };

struct CtrUpperPanelScale {
    CtrUpperPanelKind Kind = CtrUpperPanelKind::None;
    float Scale = 1.0F;
    float PivotX = 0.0F;
    float PivotY = 0.0F;
};

inline constexpr float kCtrTitleLogoPivotX = (55.46F + 363.58F) * 0.5F;
inline constexpr float kCtrTitleLogoPivotY = (13.15F + 235.90F) * 0.5F;
inline constexpr float kCtrUpperPanelPivotX = 200.0F;
inline constexpr float kCtrUpperPanelPivotY = 120.0F;

[[nodiscard]] constexpr bool IsCtrTitleLogoTexture(uint16_t w, uint16_t h, uint8_t fmt) noexcept {
    return (w == 256U && h == 16U && fmt == 13U) || (w == 256U && h == 128U && (fmt == 9U || fmt == 8U)) ||
           (w == 256U && h == 32U && fmt == 9U) || (w == 128U && h == 64U && fmt == 9U) ||
           (w == 64U && h == 64U && (fmt == 8U || fmt == 9U)) || (w == 256U && h == 64U && fmt == 8U) ||
           (w == 16U && h == 8U && fmt == 13U);
}

[[nodiscard]] constexpr bool IsCtrWindowFrameTexture(uint16_t w, uint16_t h, uint8_t fmt) noexcept {
    return w == 16U && h == 16U && (fmt == 2U || fmt == 13U);
}

// One upper-screen 2D draw: which panel it belongs to and how to scale it.
// `bannerFrameSeen` is true when a window frame draw was seen in the same or
// the previous frame (so the window's text, drawn from a font sheet, follows
// its frame). `introScreen` is the caller's knowledge that the level
// intro/result screen is up. Font draws outside a panel stay at 1.
[[nodiscard]] constexpr bool IsCtrCenteredTitleLogoTail(
    const CtrLowerScreenRect& upper, uint16_t texW, uint16_t texH) noexcept {
    return texW == 64U && texH == 64U &&
           upper.Left >= 275.0F && upper.Right <= 375.0F &&
           upper.Top >= 95.0F && upper.Bottom <= 195.0F &&
           upper.Width() >= 55.0F && upper.Height() >= 55.0F;
}

// Estimate pan1 Title's uniform animation scale [0.5 .. 1.0] from any
// TitleLogo.bclyt picture piece (PicDepth1/2A/2B/3A/4A/4B/5A/5B and PicTM)
// using its exact static 1.0x pane bounds in TitleLogo.bclyt. Returns 0.0F
// if the draw does not match a TitleLogo picture piece's size/aspect/region.
[[nodiscard]] constexpr float EstimateCtrTitleLogoNativeScale(
    const CtrLowerScreenRect& upper, uint16_t texW, uint16_t texH) noexcept {
    const float w = upper.Width();
    const float h = upper.Height();
    if (w <= 1.0F || h <= 1.0F) return 0.0F;
    if (upper.Left < 35.0F || upper.Right > 415.0F || upper.Top < 5.0F || upper.Bottom > 255.0F) {
        return 0.0F;
    }
    float refW = 0.0F;
    float refH = 0.0F;
    if (texW == 64U && texH == 64U) {
        // PicDepth4A / PicDepth4B (tanooki tail): 71.1x71.1 at 1.0x, 35.6x35.6 at 0.5x.
        if (upper.Left < 270.0F || upper.Top < 90.0F || upper.Bottom > 235.0F) return 0.0F;
        refW = 71.1F;
        refH = 71.1F;
    } else if (texW == 256U && texH == 128U) {
        // PicDepth5A (284.4x142.2) / PicDepth2A (281.6x140.8).
        refW = 283.0F;
        refH = 141.5F;
    } else if (texW == 256U && texH == 64U) {
        // PicDepth5B ("3D LAND" lower half): 284.4x71.1.
        refW = 284.4F;
        refH = 71.1F;
    } else if (texW == 128U && texH == 64U) {
        // PicDepth3A ("SUPER"): 140.8x70.4.
        refW = 140.8F;
        refH = 70.4F;
    } else if (texW == 256U && texH == 32U) {
        // PicDepth2B: 281.6x35.2.
        refW = 281.6F;
        refH = 35.2F;
    } else if (texW == 256U && texH == 16U) {
        // PicDepth1: 281.6x17.6 rotated 8 deg in TitleLogo.bclyt -> 281.3x56.6 AABB at 1.0x
        // (also accept unrotated 281.6x17.6 for synthetic tests).
        const bool rotatedAabb = h > 22.0F;
        refW = rotatedAabb ? 281.3F : 281.6F;
        refH = rotatedAabb ? 56.6F : 17.6F;
    } else if (texW == 16U && texH == 8U) {
        // PicTM: 17.6x8.8 rotated 8 deg in TitleLogo.bclyt -> 18.65x11.16 AABB at 1.0x
        // (also accept unrotated 17.6x8.8 with relaxed height ratio).
        if (upper.Left < 280.0F || upper.Top < 100.0F || upper.Bottom > 210.0F) return 0.0F;
        const float sx = w / 18.65F;
        const float sy = h / 11.16F;
        if (sx < 0.40F || sx > 1.15F || sy < 0.30F || sy > 1.25F) return 0.0F;
        return sx;
    } else {
        return 0.0F;
    }
    const float sx = w / refW;
    const float sy = h / refH;
    if (sx < 0.40F || sx > 1.15F || sy < 0.40F || sy > 1.15F) return 0.0F;
    const float ratio = sx / sy;
    if (ratio < 0.85F || ratio > 1.18F) return 0.0F;
    return (sx + sy) * 0.5F;
}

// Smoothstep blend for Switch-proportioned TitleLogo scaling as pan1 Title
// animates from centered (nativeScale = 1.0) to the bottom-right corner
// (nativeScale = 0.5 in TitleLogo_Appear.bclan). Keeps all TitleLogo pieces
// unified and shrinking monotonically with zero horizontal split or scale pop.
[[nodiscard]] constexpr float ComputeCtrTitleLogoScaleBlend(float nativeScale) noexcept {
    if (!(nativeScale > 0.52F)) return 0.0F;
    if (nativeScale >= 0.98F) return 1.0F;
    const float u = (nativeScale - 0.52F) / (0.98F - 0.52F);
    return u * u * (3.0F - 2.0F * u);
}

[[nodiscard]] constexpr bool IsCtrTitleLogoTextureSize(uint16_t w, uint16_t h) noexcept {
    return (w == 256U && (h == 128U || h == 64U || h == 32U || h == 16U)) ||
           (w == 128U && h == 64U) || (w == 64U && h == 64U) || (w == 16U && h == 8U);
}

// PICA200 GPUREG_TEXUNIT0_TYPE (0x08E) format codes for TitleLogo.bclyt pieces
// (RGBA8=0, RGBA5551=2, RGBA4=4, A4=11, ETC1A4=13). Distinct from BCLIM format
// codes in IsCtrTitleLogoTexture and never matches MessageFont/PictureFont sheets.
[[nodiscard]] constexpr bool IsCtrTitleLogoPicaTexture(uint16_t w, uint16_t h, uint8_t picaFmt) noexcept {
    const bool colorFmt = (picaFmt == 0U || picaFmt == 2U || picaFmt == 4U || picaFmt == 13U);
    const bool alphaFmt = (picaFmt == 11U || picaFmt == 13U || picaFmt == 0U || picaFmt == 4U);
    return (w == 256U && h == 16U && alphaFmt) ||
           (w == 256U && h == 128U && (colorFmt || picaFmt == 11U)) ||
           (w == 256U && h == 64U && colorFmt) ||
           (w == 256U && h == 32U && colorFmt) ||
           (w == 128U && h == 64U && colorFmt) ||
           (w == 64U && h == 64U && colorFmt) ||
           (w == 16U && h == 8U && alphaFmt);
}

[[nodiscard]] constexpr CtrUpperPanelScale CtrUpperPanelScaleFor(
    const CtrUpperPanelScaleConfig& cfg, CtrSingleScreenScene scene, uint16_t texW, uint16_t texH, uint8_t fmt,
    bool fontSheet, float left, float top, float right, float bottom, bool bannerFrameSeen,
    bool introScreen) noexcept {
    CtrUpperPanelScale out{};
    const auto clampScale = [](float v) { return v < 0.5F ? 0.5F : (v > 1.0F ? 1.0F : v); };
    const float cx = (left + right) * 0.5F;
    const float cy = (top + bottom) * 0.5F;
    if ((scene == CtrSingleScreenScene::Title || scene == CtrSingleScreenScene::Unknown) &&
        !fontSheet && IsCtrTitleLogoTexture(texW, texH, fmt) &&
        right - left < 400.0F) {
        out = {CtrUpperPanelKind::TitleLogo, clampScale(cfg.TitleLogo), kCtrTitleLogoPivotX, kCtrTitleLogoPivotY};
    } else if (!fontSheet && IsCtrWindowFrameTexture(texW, texH, fmt) && left >= -24.0F && right <= 424.0F &&
               top >= 4.0F && bottom <= 244.0F && cx > 150.0F && cx < 250.0F && cy > 60.0F && cy < 180.0F) {
        out = {CtrUpperPanelKind::Banner, clampScale(cfg.Banner), kCtrUpperPanelPivotX, kCtrUpperPanelPivotY};
    } else if (fontSheet && bannerFrameSeen && left >= 36.0F && right <= 364.0F && top >= 90.0F &&
               bottom <= 158.0F) {
        out = {CtrUpperPanelKind::Banner, clampScale(cfg.Banner), kCtrUpperPanelPivotX, kCtrUpperPanelPivotY};
    } else if (fontSheet && introScreen && left >= 140.0F && right <= 260.0F && top >= 100.0F &&
               bottom <= 140.0F) {
        out = {CtrUpperPanelKind::IntroCounter, clampScale(cfg.IntroCounter), kCtrUpperPanelPivotX,
               kCtrUpperPanelPivotY};
    }
    return out;
}

} // namespace Sm3dlNativeGame
