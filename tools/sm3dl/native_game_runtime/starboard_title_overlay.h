#pragma once

// Optional native single-screen overlay seam for dual-screen titles.
//
// A title that keeps part of its interface on the guest's second screen can
// register a provider here and draw that interface itself, on the one host
// screen, from state it reads out of guest memory. The runtime gives it:
//  - the pad, as plain held/pressed masks (no guest input is produced),
//  - a small drawing surface (shapes, text in the title fonts, images, button
//    glyphs, and sub-rectangles of the guest's lower screen picture),
//  - the option to hold guest frames while the overlay is open.
//
// Nothing here synthesises guest input. Everything title-specific (memory
// layout, what to draw, how navigation works) lives in the title's own
// repository; this header is title-agnostic.

#include "starboard_ui_sfx.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace StarboardCtr {

// Host pad buttons, independent of the guest's own pad layout.
namespace TitleOverlayButton {
inline constexpr uint32_t A = 1U << 0U;
inline constexpr uint32_t B = 1U << 1U;
inline constexpr uint32_t X = 1U << 2U;
inline constexpr uint32_t Y = 1U << 3U;
inline constexpr uint32_t L = 1U << 4U;
inline constexpr uint32_t R = 1U << 5U;
inline constexpr uint32_t ZL = 1U << 6U;
inline constexpr uint32_t ZR = 1U << 7U;
inline constexpr uint32_t Plus = 1U << 8U;
inline constexpr uint32_t Minus = 1U << 9U;
inline constexpr uint32_t Up = 1U << 10U;
inline constexpr uint32_t Down = 1U << 11U;
inline constexpr uint32_t Left = 1U << 12U;
inline constexpr uint32_t Right = 1U << 13U;
inline constexpr uint32_t Directions = Up | Down | Left | Right;
inline constexpr uint32_t L3 = 1U << 16U;
inline constexpr uint32_t R3 = 1U << 17U;
} // namespace TitleOverlayButton

struct TitleOverlayInput {
    uint32_t Held = 0U;
    // Rising edges of this host frame.
    uint32_t Pressed = 0U;
    // Rising edges plus auto-repeat while a direction stays held.
    uint32_t Repeated = 0U;
    // Pure physical D-Pad direction bits (TitleOverlayButton::Directions)
    // without Left Stick / Circle Pad deflection merged in, so gameplay D-Pad
    // shortcuts never misfire while moving with the Left Stick.
    uint32_t DpadHeld = 0U;
    uint32_t DpadPressed = 0U;
    // Remapped 3DS guest-pad buttons after Starboard's Button Mapping.
    // Overlays that attach extra Switch actions to spare 3DS buttons (such as
    // ZL / ZR) read these when GuestPadValid is true so player rebinds work
    // seamlessly across gameplay and overlay screens.
    bool GuestPadValid = false;
    uint32_t GuestHeld = 0U;
    uint32_t GuestPressed = 0U;
    // Physical host button glyphs (TitleOverlayButton bit) currently bound to
    // 3DS L / R / ZL / ZR in Starboard's Button Mapping.
    uint32_t GlyphForGuestL = TitleOverlayButton::L;
    uint32_t GlyphForGuestR = TitleOverlayButton::R;
    uint32_t GlyphForGuestZl = TitleOverlayButton::ZL;
    uint32_t GlyphForGuestZr = TitleOverlayButton::ZR;
    // Monotonic host seconds.
    double Seconds = 0.0;
    // Another host interface (settings menu, picker) owns the pad this frame.
    bool Blocked = false;
    // The guest shows a dialogue box (where the runtime can tell).
    bool DialogVisible = false;
    // The runtime shows the guest's lower screen as a panel of its own (a
    // screen the guest needs touch or its second screen for).
    bool LowerScreenShown = false;
    // True when the runtime's lower-screen HUD detector sees an active
    // gameplay HUD (or when the title does not configure lower HUD regions).
    // False on boot, title, and loading screens where gameplay HUD is absent.
    bool LowerHudPresent = true;
    // True while Starboard's own Settings menu is open (regardless of whether
    // the guest is halted or paused natively in-guest).
    bool SettingsMenuOpen = false;
    // The player turned the gameplay HUD off in the settings menu.
    bool HideHud = false;
    // Smooth binocular/scope HUD hide progress (0 = visible, 1 = fully tucked).
    float ScopeHudHideProgress = 0.0F;
    // Full-screen upper-screen transition fade alpha (0 = clear, 1 = opaque fade).
    float UpperFadeAlpha = 0.0F;
    // Exact presented screen-normalised bounds (0..1) of the primary Lives
    // character face icon on Course, Pause, and World Map so a secondary co-op
    // partner face icon docks directly beside it at identical visual size.
    bool LivesIconValid = false;
    float LivesIconRightFrac = 0.0F;
    float LivesIconCenterYFrac = 0.0F;
    float LivesIconHeightFrac = 0.0F;
    // The settings menu's HUD scale (the composer multiplies lives-value
    // shifts by ClampCtrHudScale of it), so a title can size a shift that
    // must match an overlay piece measured on the presented picture.
    float HudScale = 1.0F;
    // The left stick after its dead zone, -1..1 (X to the right, Y up).
    float StickX = 0.0F;
    float StickY = 0.0F;
    // A finger on the touch screen (the mouse on a desktop): where on the
    // picture it is, 0..1 across and down. PointerDown is false while the
    // screen is not touched.
    bool PointerDown = false;
    float PointerX = 0.0F;
    float PointerY = 0.0F;
    // Sprites the runtime found on the guest's lower screen for the title's
    // draw probes (lower-screen pixels, origin top-left), in draw order.
    struct LowerMark {
        uint8_t Probe = 0U;
        float Left = 0.0F;
        float Top = 0.0F;
        float Right = 0.0F;
        float Bottom = 0.0F;
    };
    static constexpr size_t kMaxLowerMarks = 32U;
    std::array<LowerMark, kMaxLowerMarks> LowerMarks{};
    uint8_t LowerMarkCount = 0U;
    // Bitmask of configured UpperDrawProbes hit during the most recent upper-screen
    // pass (bit i corresponds to UpperDrawProbes[i]).
    uint8_t UpperProbeMask = 0U;
    // Bitmask of configured LowerHudRegions matched during the most recent
    // lower-screen pass (bit i corresponds to LowerHudRegions[i]).
    uint16_t LowerHudMatchedMask = 0U;
    // True when the most recent lower-screen pass actively composed matched
    // LowerHudRegions onto the upper screen (false on uncomposed/suppressed
    // passes even when lower-screen regions were observed).
    bool LowerHudComposedActive = false;
    // Active lower-screen popup transform bounds (in 320x240 lower-screen
    // pixels), when a configured LowerPopupTransform matched on the last
    // lower-screen pass. Overlays can invert Dst -> Src for exact touch mapping.
    bool LowerPopupActive = false;
    float LowerPopupSrcLeft = 0.0F;
    float LowerPopupSrcTop = 0.0F;
    float LowerPopupSrcRight = 0.0F;
    float LowerPopupSrcBottom = 0.0F;
    float LowerPopupDstLeft = 0.0F;
    float LowerPopupDstTop = 0.0F;
    float LowerPopupDstRight = 0.0F;
    float LowerPopupDstBottom = 0.0F;
};

// Optional dynamic lower-screen draw lift supplied per frame by a native title
// overlay. Lifts matching textured lower-screen draws directly onto the upper
// screen while dropping full-screen backdrops (> MaxDrawWidth x MaxDrawHeight).
// Runs independently of gameplay HideHud / HudScale / LowerHudRequiresUpper3dScene
// unless the corresponding opt-in flags are set.
struct TitleOverlayLowerLiftSpec {
    bool Active = false;
    // Source bounds in lower-screen pixels (320x240, origin top-left).
    float SrcLeft = 0.0F;
    float SrcTop = 0.0F;
    float SrcRight = 320.0F;
    float SrcBottom = 240.0F;
    // Draw size bounds in lower-screen pixels (excludes full-screen backdrops).
    float MinDrawWidth = 0.0F;
    float MinDrawHeight = 0.0F;
    float MaxDrawWidth = 316.0F;
    float MaxDrawHeight = 230.0F;
    // Lower-screen anchor (AnchorX, AnchorY) lands on upper-screen
    // (TargetX, TargetY) at Scale, anchored to WideSide (-1 left, 0 center, +1 right).
    float AnchorX = 160.0F;
    float AnchorY = 120.0F;
    float TargetX = 200.0F;
    float TargetY = 120.0F;
    float Scale = 1.0F;
    float WideSide = 0.0F;
    // Optional scissor clip in lower-screen pixels applied before relocation.
    bool ClipToSourceRegion = true;
    float ClipLeft = 0.0F;
    float ClipTop = 0.0F;
    float ClipRight = 320.0F;
    float ClipBottom = 240.0F;
    // Optional texture0 dimension filter (0 = any).
    uint16_t RequiredTextureWidth = 0U;
    uint16_t RequiredTextureHeight = 0U;
    // Optional gameplay-HUD integration flags (false by default for 2D menus):
    //   - RequireUpper3dScene: only compose when an upper 3D perspective draw was seen.
    //   - HideWithHud: respect runtime HideHud and LowerHudSuppressed state.
    //   - ApplyHudScale: scale Target/Scale by runtime HudScale preset.
    //   - CountsForHudPresence: matching draws count toward lower-screen HUD presence
    //     so upper-screen HUD rules gated on RequireLowerHudPresent stay active.
    bool RequireUpper3dScene = false;
    bool HideWithHud = false;
    bool ApplyHudScale = false;
    bool CountsForHudPresence = false;

    [[nodiscard]] constexpr bool Valid() const noexcept {
        return Active && SrcRight > SrcLeft && SrcBottom > SrcTop && Scale > 0.0F &&
               MaxDrawWidth > 0.0F && MaxDrawHeight > 0.0F;
    }
    [[nodiscard]] constexpr bool HasClipRect() const noexcept {
        return ClipRight > ClipLeft && ClipBottom > ClipTop;
    }
};

struct TitleOverlayInputResult {
    // Guest frames are not run while true (the picture under the overlay
    // stays, audio fades out, the guest sees no input).
    bool HoldsGuest = false;
    // True when the title is safely freezing gameplay in-guest (e.g. via its
    // native pause/duck path while keeping BGM streaming), so Starboard's
    // Settings menu does not need to halt the guest or mute BGM.
    bool NativeWorldPauseActive = false;
    // TitleOverlayButton bits the guest must not see this frame. A swallowed
    // button stays hidden from the guest until it is released.
    uint32_t SwallowButtons = 0U;
    // TitleOverlayButton bits handed back to the guest although still held
    // (a hold the overlay first took for itself and now passes on).
    uint32_t ReleaseButtons = 0U;
    // The player asked to see (or put away) the title's lower screen as the
    // interactive centred picture: the same toggle a title without an
    // overlay has on its own button. Ignored while the title shows the
    // lower screen by itself.
    bool ToggleLowerScreen = false;
    // The overlay changed one of the title's own settings (the key of a row
    // of TitleHooks::Settings; empty = none). The runtime stores the value,
    // shows it in the settings menu and reports it through OnSettingChanged,
    // so both places stay the same.
    std::string_view SettingKey{};
    int SettingValue = 0;
    // The guest must not see the sticks this frame (the overlay moves a
    // pointer of its own with them while the guest runs).
    bool SwallowSticks = false;
    // The guest must not see the touch screen this frame, except for a
    // GuestTouch below (the finger is on the overlay's own picture).
    bool SwallowPointer = false;
    // The player touches the guest's lower screen through the overlay: a
    // part of that screen the overlay shows itself (ScreenRegion), under the
    // player's finger or under a pointer they hold a button on. The point is
    // in lower-screen pixels (320 x 240). The guest must run to see it.
    bool GuestTouch = false;
    uint16_t GuestTouchX = 0U;
    uint16_t GuestTouchY = 0U;
    // Ask the runtime to open the host Settings menu on the next input sample.
    bool OpenSettingsMenu = false;
    // Suppress LowerPopupTransform when the title knows no lower popup is open.
    bool SuppressLowerPopupTransform = false;
    // Optional horizontal offset (in 3DS upper-screen pixels, >= 0) applied to
    // the value glyphs of the top-left Lives counter while keeping the primary
    // character icon pinned at the left edge, reserving space for a secondary
    // player badge alongside it.
    float CourseLivesValueOffsetX = 0.0F;
    // Optional per-frame vertical offsets (in 3DS upper-screen pixels,
    // default all 0) indexed by UpperHudRegions[0..15] and applied before
    // corner HUD scaling (ClampCtrHudScale(hudScale)), allowing a title
    // overlay to compact stacked upper HUD rows vertically when elements
    // above them are hidden.
    std::array<float, 16> UpperHudRegionOffsetY{};
    // Suppress lower-screen HUD extraction and RequireLowerHudPresent upper HUD
    // relocation during non-gameplay states where the lower HUD stays resident
    // (such as a Game Over screen whose own buttons overlap upper HUD bounds).
    bool SuppressLowerHud = false;
    // Suppress the runtime's automatic lower-screen modal while the title's
    // native overlay is already presenting that lower-screen mode directly.
    bool SuppressAutoModal = false;
    // Suppress automatic lower-screen SubtitleStrip lifting while the title's
    // native overlay is presenting its own prompt (such as a cutscene skip pill)
    // so raw lower-screen button text is not duplicated at bottom-center.
    bool SuppressSubtitleStrip = false;
    // Temporarily hide relocated gameplay HUD pieces (without suppressing
    // lower-screen HUD detection or feeding back into TitleOverlayInput::HideHud)
    // while a native title menu covers the viewport.
    bool HideHud = false;
    // Optional bottom-left horizontal clearance (logical pixels at 720p) when
    // the title draws a persistent bottom-left widget (e.g. minimap) so host
    // bottom-edge status toasts sit cleanly beside it without overlapping.
    float BottomLeftAvoidWidth = 0.0F;
    // Optional bottom-left horizontal clearance (logical pixels at 720p) used
    // specifically to shift the bottom-left FPS pill beside a bottom-left HUD
    // widget without moving the FPS pill for titles that only avoid toasts.
    float BottomLeftFpsAvoidWidth = 0.0F;
    // Optional bottom-left vertical clearance (logical pixels at 720p) so host
    // bottom-left status toasts remain flush bottom-left while stacking cleanly
    // above a bottom-left gameplay widget (such as SM3DL's Reserve Item ring).
    float BottomLeftAvoidHeight = 0.0F;
    // Optional host UI sound effect triggered by this overlay input step
    // (e.g. Open, Close, Cursor, Tab, Confirm, Cancel, Equip).
    UiSfxEvent SoundEffect = UiSfxEvent::None;
    // True when the overlay covers 100% of the viewport with an opaque
    // fullscreen surface (e.g. a full-screen pause/inventory/map screen),
    // letting the backend skip hidden 3D Bloom/AO/Post passes underneath
    // with zero visual loss.
    bool OpaqueFullscreen = false;
    // Optional dynamic lower-screen draw lifts (up to 2 independent regions per
    // frame) for single-screen presentation of dual-screen 2D menus or
    // mode-specific HUD elements without consuming static LowerHudRegion slots.
    static constexpr size_t kMaxLowerMenuLifts = 2U;
    std::array<TitleOverlayLowerLiftSpec, kMaxLowerMenuLifts> LowerMenuLifts{};
};

// The left stick of a guest pad as TitleOverlayInput::StickX / StickY (the
// circle pad reaches about 156 either way).
[[nodiscard]] constexpr float TitleOverlayStickFromCirclePad(int32_t circle) noexcept {
    constexpr float kFull = 156.0F;
    const float value = static_cast<float>(circle) / kFull;
    return value < -1.0F ? -1.0F : value > 1.0F ? 1.0F : value;
}

// What the guest's touch screen reads after an overlay's result: the
// overlay's own touch, nothing at all, or what the host found.
struct TitleOverlayGuestTouch {
    bool Pressed = false;
    uint16_t X = 0U;
    uint16_t Y = 0U;
};
[[nodiscard]] constexpr TitleOverlayGuestTouch ApplyTitleOverlayGuestTouch(
    const TitleOverlayInputResult& result, bool pressed, uint16_t x, uint16_t y) noexcept {
    if (result.GuestTouch) {
        return {true, static_cast<uint16_t>(result.GuestTouchX > 319U ? 319U : result.GuestTouchX),
                static_cast<uint16_t>(result.GuestTouchY > 239U ? 239U : result.GuestTouchY)};
    }
    if (result.SwallowPointer) {
        return {false, 0U, 0U};
    }
    return {pressed, x, y};
}

// Direction auto-repeat: the first repeat after kFirstDelay, then every
// kInterval, while the same direction stays held.
class TitleOverlayRepeat {
  public:
    static constexpr double kFirstDelay = 0.38;
    static constexpr double kInterval = 0.11;

    // Returns the Repeated mask for this frame.
    [[nodiscard]] uint32_t Update(uint32_t held, uint32_t pressed, double seconds) noexcept {
        const uint32_t directions = held & TitleOverlayButton::Directions;
        uint32_t repeated = pressed;
        if (directions == 0U || directions != mDirections) {
            mDirections = directions;
            mNext = seconds + kFirstDelay;
            return repeated;
        }
        if (seconds >= mNext) {
            repeated |= directions;
            mNext = seconds + kInterval;
        }
        return repeated;
    }

    void Reset() noexcept {
        mDirections = 0U;
        mNext = 0.0;
    }

  private:
    uint32_t mDirections = 0U;
    double mNext = 0.0;
};

// Hides a swallowed button from the guest until it is released, so the press
// that closed an overlay never reaches the game.
class TitleOverlaySwallowLatch {
  public:
    // `swallow` are the buttons the provider asked to hide this frame;
    // returns every button to hide from the guest this frame.
    [[nodiscard]] uint32_t Update(uint32_t held, uint32_t swallow) noexcept {
        mLatched = (mLatched | swallow) & held;
        return mLatched | swallow;
    }

    // Hands still-held buttons back to the guest.
    void Release(uint32_t buttons) noexcept { mLatched &= ~buttons; }

    void Reset() noexcept { mLatched = 0U; }

  private:
    uint32_t mLatched = 0U;
};

enum class TitleOverlayFont : uint8_t {
    Title,
    Text,
    GameText,
};

struct TitleOverlayRect {
    float X = 0.0F;
    float Y = 0.0F;
    float W = 0.0F;
    float H = 0.0F;

    [[nodiscard]] constexpr bool Valid() const noexcept { return W > 0.0F && H > 0.0F; }
};

namespace TitleOverlayCorner {
inline constexpr uint32_t TopLeft = 1U << 0U;
inline constexpr uint32_t TopRight = 1U << 1U;
inline constexpr uint32_t BottomLeft = 1U << 2U;
inline constexpr uint32_t BottomRight = 1U << 3U;
inline constexpr uint32_t Top = TopLeft | TopRight;
inline constexpr uint32_t Bottom = BottomLeft | BottomRight;
inline constexpr uint32_t All = Top | Bottom;
} // namespace TitleOverlayCorner

struct TitleOverlaySize {
    float W = 0.0F;
    float H = 0.0F;
};

#define STARBOARD_CTR_HAS_TITLE_OVERLAY_INK_BOUNDS 1

struct TitleOverlayPoint {
    float X = 0.0F;
    float Y = 0.0F;
};

struct TitleOverlayInkBounds {
    float MinX = 0.0F;
    float MaxX = 0.0F;
    float MinY = 0.0F;
    float MaxY = 0.0F;
    float AdvanceW = 0.0F;
    float LineH = 0.0F;
    bool Valid = false;
};

// Accumulates one glyph's ink rectangle (unscaled font units, multiplied by
// `scale`) into `bounds` and advances `bounds.AdvanceW` by `advanceX * scale`.
// When `fauxBoldShiftX` is non-zero, the horizontal union of pass 1 (shift 0)
// and pass 2 (shift `fauxBoldShiftX`) is included in [MinX, MaxX].
constexpr void AccumulateTitleOverlayGlyphInk(TitleOverlayInkBounds& bounds,
                                              float x0, float y0, float x1, float y1,
                                              float advanceX, bool visible,
                                              float scale, float fauxBoldShiftX = 0.0F) noexcept {
    if (visible && x1 > x0 && y1 > y0) {
        const float shiftMin = fauxBoldShiftX < 0.0F ? fauxBoldShiftX : 0.0F;
        const float shiftMax = fauxBoldShiftX > 0.0F ? fauxBoldShiftX : 0.0F;
        const float gx0 = bounds.AdvanceW + x0 * scale + shiftMin;
        const float gx1 = bounds.AdvanceW + x1 * scale + shiftMax;
        const float gy0 = y0 * scale;
        const float gy1 = y1 * scale;
        if (!bounds.Valid) {
            bounds.MinX = gx0;
            bounds.MaxX = gx1;
            bounds.MinY = gy0;
            bounds.MaxY = gy1;
            bounds.Valid = true;
        } else {
            bounds.MinX = gx0 < bounds.MinX ? gx0 : bounds.MinX;
            bounds.MaxX = gx1 > bounds.MaxX ? gx1 : bounds.MaxX;
            bounds.MinY = gy0 < bounds.MinY ? gy0 : bounds.MinY;
            bounds.MaxY = gy1 > bounds.MaxY ? gy1 : bounds.MaxY;
        }
    }
    bounds.AdvanceW += advanceX * scale;
}

[[nodiscard]] constexpr TitleOverlayPoint ComputeCenteredInkOrigin(
    const TitleOverlayInkBounds& ink, float cx, float cy) noexcept {
    if (ink.Valid) {
        return {cx - (ink.MinX + ink.MaxX) * 0.5F, cy - (ink.MinY + ink.MaxY) * 0.5F};
    }
    return {cx - ink.AdvanceW * 0.5F, cy - ink.LineH * 0.5F};
}

// A sub-rectangle of the guest's lower screen picture (320x240 logical
// pixels, origin top-left) shown at `Target` (host pixels). `Round` shows it
// through a circle inscribed in `Target`.
struct TitleOverlayScreenRegion {
    TitleOverlayRect Target{};
    // The part of the lower screen shown, in its pixels (320 x 240). Parts
    // of a pixel are allowed, so a region that follows something can glide,
    // and the rectangle may reach past the screen: its edge pixels repeat
    // there, for the overlay to draw over.
    float SourceLeft = 0.0F;
    float SourceTop = 0.0F;
    float SourceRight = 320.0F;
    float SourceBottom = 240.0F;
    bool Round = false;

    [[nodiscard]] constexpr bool Valid() const noexcept {
        return Target.Valid() && SourceLeft < SourceRight && SourceTop < SourceBottom && SourceLeft < 320.0F &&
               SourceTop < 240.0F && SourceRight > 0.0F && SourceBottom > 0.0F;
    }
};

// The drawing surface a provider gets in Draw. Colours are packed RGBA8888
// with R in the low byte (PackRgba32). Coordinates are host pixels.
class TitleOverlayCanvas {
  public:
    virtual ~TitleOverlayCanvas() = default;

    [[nodiscard]] virtual float Width() const noexcept = 0;
    [[nodiscard]] virtual float Height() const noexcept = 0;

    virtual void FillRect(const TitleOverlayRect& rect, uint32_t colour, float rounding = 0.0F) = 0;
    // FillRect with only the TitleOverlayCorner bits in `corners` rounded
    // (a band that carries one end of a rounded panel). A canvas that cannot
    // do this fills the plain rectangle.
    virtual void FillRectCorners(const TitleOverlayRect& rect, uint32_t colour, float rounding,
                                 uint32_t corners) {
        (void)rounding;
        (void)corners;
        FillRect(rect, colour, 0.0F);
    }
    virtual void StrokeRect(const TitleOverlayRect& rect, uint32_t colour, float rounding = 0.0F,
                            float thickness = 1.0F) = 0;
    virtual void FillCircle(float cx, float cy, float radius, uint32_t colour) = 0;
    virtual void StrokeCircle(float cx, float cy, float radius, uint32_t colour, float thickness = 1.0F) = 0;
    virtual void FillTriangle(float ax, float ay, float bx, float by, float cx, float cy, uint32_t colour) = 0;

    [[nodiscard]] virtual TitleOverlaySize MeasureText(TitleOverlayFont font, float size,
                                                      std::string_view text) = 0;
    [[nodiscard]] virtual TitleOverlayInkBounds MeasureTextInkBounds(TitleOverlayFont font, float size,
                                                                     std::string_view text) const {
        (void)font;
        (void)text;
        return TitleOverlayInkBounds{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, size, false};
    }
    // `wrapWidth` > 0 wraps at that width.
    virtual void Text(TitleOverlayFont font, float size, float x, float y, uint32_t colour,
                      std::string_view text, float wrapWidth = 0.0F) = 0;
    // Draws `text` with its visual glyph ink box mathematically centred at
    // (cx, cy). Uses exact float origin (no independent rounding) so smoothly
    // moving or bobbing badges translate consistently with zero 1-frame jump.
    void TextCentered(TitleOverlayFont font, float size, float cx, float cy, uint32_t colour,
                      std::string_view text) {
        TitleOverlayInkBounds ink = MeasureTextInkBounds(font, size, text);
        if (!ink.Valid && ink.AdvanceW <= 0.0F && !text.empty()) {
            const TitleOverlaySize fallback = MeasureText(font, size, text);
            ink.AdvanceW = fallback.W;
            ink.LineH = fallback.H > 0.0F ? fallback.H : size;
        }
        const TitleOverlayPoint origin = ComputeCenteredInkOrigin(ink, cx, cy);
        Text(font, size, origin.X, origin.Y, colour, text);
    }

    // A texture registered with RegisterTitleOverlayTexture; uv in [0..1].
    virtual void Image(uint32_t texture, const TitleOverlayRect& rect, float u0, float v0, float u1, float v1,
                       uint32_t tint = 0xFFFFFFFFU) = 0;

    // Returns true iff `texture` is GPU-resident and will draw on this frame
    // without being skipped while streaming asynchronously. Default assumes
    // synchronous host/mock canvases where any non-zero handle is ready; the
    // runtime ImGui canvas overrides this via IsTitleOverlayTextureReady().
    [[nodiscard]] virtual bool IsTextureReady(uint32_t texture) const noexcept {
        return texture != 0U;
    }

    // The host pad's glyph for one TitleOverlayButton bit, centred at (cx, cy).
    virtual void ButtonGlyph(uint32_t button, float cx, float cy, float size, float alpha = 1.0F) = 0;

    // Shows part of the guest's lower screen picture. It is drawn under
    // everything else the canvas draws, so leave `Target` unpainted. At most
    // kMaxScreenRegions per frame.
    virtual void ScreenRegion(const TitleOverlayScreenRegion& region) = 0;

    static constexpr size_t kMaxScreenRegions = 2U;
};

// The lower screen's picture, as screen regions show it.
enum class TitleOverlayLowerPicture : uint8_t {
    // Brought up to date only in the frames something shows it.
    AsShown,
    // Brought up to date every frame, shown or not, so that a hold that
    // starts while the overlay is away has a picture from before.
    Fresh,
    // Stays as it was: screen regions go on showing the picture from
    // before, while the guest has something on its lower screen that the
    // overlay does not show. It holds only while the runtime shows the
    // lower screen nowhere else, and the picture kept is at most two guest
    // frames older than the first one left out.
    Held,
};

// The callbacks run on the host's frame thread. Guest memory is not
// theirs to touch: a provider reads and writes guest state from the title's
// own game-thread callback and hands it over itself.
struct TitleNativeOverlayProvider {
    // Once per host frame, before the guest's input for the frame is final.
    // What it returns applies from this frame's guest input on.
    TitleOverlayInputResult (*HandleInput)(const TitleOverlayInput& input) noexcept = nullptr;
    // Once per host frame inside the host interface pass (before that
    // frame's HandleInput), while Visible says so.
    void (*Draw)(TitleOverlayCanvas& canvas, double seconds) noexcept = nullptr;

    // Whether Draw has anything to show this frame (null: always).
    bool (*Visible)() noexcept = nullptr;

    // What happens to the lower screen's picture this frame (null:
    // AsShown). See TitleOverlayLowerPicture.
    TitleOverlayLowerPicture (*LowerPicture)() noexcept = nullptr;

    // Optional teardown hook called when the game window closes, before host
    // context or filesystem shutdown (null: none).
    void (*Shutdown)() noexcept = nullptr;

    // Optional hook invoked on the game thread each time PresentVisualFrame
    // commits a completed guest visual frame into the presentation pipeline.
    // `delayedPipeline` is true when visual interpolation renders 1 step behind.
    void (*OnVisualFrameCommitted)(bool delayedPipeline) noexcept = nullptr;

    // Set to false when the overlay draws only over the top screen (never calls
    // ScreenRegion or reads lower-screen content), avoiding unnecessary lower
    // screen presentation work while the overlay is visible.
    bool NeedsLowerScreen = true;

    [[nodiscard]] constexpr bool Enabled() const noexcept {
        return HandleInput != nullptr && Draw != nullptr;
    }
};

// The guest pad (standard handheld HID bit layout, circle pad range +-156)
// as TitleOverlayButton bits; the circle pad counts as directions.
[[nodiscard]] constexpr uint32_t TitleOverlayButtonsFromGuestPad(uint32_t hidButtons, int32_t circleX,
                                                                 int32_t circleY) noexcept {
    namespace B = TitleOverlayButton;
    constexpr int32_t kStick = 78;
    uint32_t out = 0U;
    if ((hidButtons & (1U << 0U)) != 0U) out |= B::A;
    if ((hidButtons & (1U << 1U)) != 0U) out |= B::B;
    if ((hidButtons & (1U << 2U)) != 0U) out |= B::Minus;
    if ((hidButtons & (1U << 3U)) != 0U) out |= B::Plus;
    if ((hidButtons & (1U << 4U)) != 0U || circleX >= kStick) out |= B::Right;
    if ((hidButtons & (1U << 5U)) != 0U || circleX <= -kStick) out |= B::Left;
    if ((hidButtons & (1U << 6U)) != 0U || circleY >= kStick) out |= B::Up;
    if ((hidButtons & (1U << 7U)) != 0U || circleY <= -kStick) out |= B::Down;
    if ((hidButtons & (1U << 8U)) != 0U) out |= B::R;
    if ((hidButtons & (1U << 9U)) != 0U) out |= B::L;
    if ((hidButtons & (1U << 10U)) != 0U) out |= B::X;
    if ((hidButtons & (1U << 11U)) != 0U) out |= B::Y;
    if ((hidButtons & (1U << 14U)) != 0U) out |= B::ZL;
    if ((hidButtons & (1U << 15U)) != 0U) out |= B::ZR;
    return out;
}

// The controller's own buttons as the host reads them, by the names printed
// on them: one bit each, in this order.
namespace TitleOverlayHostPad {
inline constexpr uint16_t A = 1U << 0U;
inline constexpr uint16_t B = 1U << 1U;
inline constexpr uint16_t X = 1U << 2U;
inline constexpr uint16_t Y = 1U << 3U;
inline constexpr uint16_t L = 1U << 4U;
inline constexpr uint16_t R = 1U << 5U;
inline constexpr uint16_t ZL = 1U << 6U;
inline constexpr uint16_t ZR = 1U << 7U;
inline constexpr uint16_t Plus = 1U << 8U;
inline constexpr uint16_t Minus = 1U << 9U;
} // namespace TitleOverlayHostPad

// An overlay's buttons with a controller attached: the named buttons are the
// controller's own (a game's button mapping may move or cross them, and a
// tap may be held for the game to see), the directions stay as the guest
// pad gives them (D-pad and stick).
[[nodiscard]] constexpr uint32_t TitleOverlayButtonsWithHostPad(uint32_t fromGuestPad, uint16_t hostPad) noexcept {
    namespace B = TitleOverlayButton;
    namespace H = TitleOverlayHostPad;
    uint32_t out = fromGuestPad & B::Directions;
    if ((hostPad & H::A) != 0U) out |= B::A;
    if ((hostPad & H::B) != 0U) out |= B::B;
    if ((hostPad & H::X) != 0U) out |= B::X;
    if ((hostPad & H::Y) != 0U) out |= B::Y;
    if ((hostPad & H::L) != 0U) out |= B::L;
    if ((hostPad & H::R) != 0U) out |= B::R;
    if ((hostPad & H::ZL) != 0U) out |= B::ZL;
    if ((hostPad & H::ZR) != 0U) out |= B::ZR;
    if ((hostPad & H::Plus) != 0U) out |= B::Plus;
    if ((hostPad & H::Minus) != 0U) out |= B::Minus;
    return out;
}

// The guest pad bits behind a TitleOverlayButton mask (buttons only).
[[nodiscard]] constexpr uint32_t GuestPadMaskFromTitleOverlayButtons(uint32_t buttons) noexcept {
    namespace B = TitleOverlayButton;
    uint32_t out = 0U;
    if ((buttons & B::A) != 0U) out |= 1U << 0U;
    if ((buttons & B::B) != 0U) out |= 1U << 1U;
    if ((buttons & B::Minus) != 0U) out |= 1U << 2U;
    if ((buttons & B::Plus) != 0U) out |= 1U << 3U;
    if ((buttons & B::Right) != 0U) out |= 1U << 4U;
    if ((buttons & B::Left) != 0U) out |= 1U << 5U;
    if ((buttons & B::Up) != 0U) out |= 1U << 6U;
    if ((buttons & B::Down) != 0U) out |= 1U << 7U;
    if ((buttons & B::R) != 0U) out |= 1U << 8U;
    if ((buttons & B::L) != 0U) out |= 1U << 9U;
    if ((buttons & B::X) != 0U) out |= 1U << 10U;
    if ((buttons & B::Y) != 0U) out |= 1U << 11U;
    if ((buttons & B::ZL) != 0U) out |= 1U << 14U;
    if ((buttons & B::ZR) != 0U) out |= 1U << 15U;
    return out;
}

// RGBA8 texture for TitleOverlayCanvas::Image. Pass the key of an earlier
// registration to replace its pixels. Returns 0 when the host cannot show
// images (the provider then draws without them).
[[nodiscard]] uint32_t RegisterTitleOverlayTexture(uint32_t existingKey, std::span<const uint8_t> rgba8,
                                                   uint32_t width, uint32_t height);
[[nodiscard]] uint32_t RegisterTitleOverlayTextureMove(uint32_t existingKey, std::vector<uint8_t>&& rgba8,
                                                       uint32_t width, uint32_t height);
void UnregisterTitleOverlayTexture(uint32_t key);
// Lock-free GPU readiness query for a key returned by
// RegisterTitleOverlayTexture[Move]. Returns true iff the texture has finished
// uploading and has a live GPU handle (false while streaming asynchronously or
// after UnregisterTitleOverlayTexture).
#define STARBOARD_CTR_HAS_TITLE_OVERLAY_TEXTURE_READY 1
[[nodiscard]] bool IsTitleOverlayTextureReady(uint32_t key) noexcept;

// A file of the running title's own game data ("Dir/name.ext"), read from
// the user's installed copy. Empty when there is none.
[[nodiscard]] std::optional<std::vector<uint8_t>> ReadTitleGameFile(std::string_view path);

// Same as ReadTitleGameFile, transparently decompressing Yaz0 when present.
[[nodiscard]] std::optional<std::vector<uint8_t>> ReadTitleGameArchive(std::string_view path);

// Active language code selected at boot (e.g. "en", "fr", "de", "es", "it", "ja").
[[nodiscard]] std::string TitleActiveLanguageCode();

// Monotonic generation bumped when active texture packs or overlay image
// settings change so cached overlay atlases can rebuild with HD replacements.
[[nodiscard]] uint64_t TitleOverlayAssetGeneration() noexcept;

// Interpolation fraction (0..1) of the 3D scene being presented on the current
// host frame between the previous logical step (0) and the latest logical step (1).
// Returns 1.0 when visual interpolation is inactive or on step boundaries.
[[nodiscard]] float TitleOverlayVisualAlpha() noexcept;

struct TitleOverlayPixels {
    uint32_t Width = 0U;
    uint32_t Height = 0U;
    std::vector<uint8_t> Rgba8; // Width * Height * 4, rows top to bottom
};

// Crops transparent margins from an RGBA8 image (leaving `padPixels` of transparent
// border around the tight bounding box for clean bilinear filtering).
inline void TrimRgba8AlphaBounds(std::vector<uint8_t>& rgba8, uint32_t& width, uint32_t& height,
                                 uint8_t alphaThreshold = 16U, uint32_t padPixels = 1U) {
    if (rgba8.empty() || width == 0U || height == 0U ||
        rgba8.size() != static_cast<size_t>(width) * height * 4U) {
        return;
    }
    uint32_t minX = width;
    uint32_t minY = height;
    uint32_t maxX = 0U;
    uint32_t maxY = 0U;
    for (uint32_t y = 0U; y < height; ++y) {
        for (uint32_t x = 0U; x < width; ++x) {
            const uint8_t a = rgba8[(static_cast<size_t>(y) * width + x) * 4U + 3U];
            if (a >= alphaThreshold) {
                minX = std::min(minX, x);
                minY = std::min(minY, y);
                maxX = std::max(maxX, x);
                maxY = std::max(maxY, y);
            }
        }
    }
    if (minX > maxX || minY > maxY) {
        return;
    }
    const uint32_t cropW = maxX - minX + 1U;
    const uint32_t cropH = maxY - minY + 1U;
    const uint32_t outW = cropW + padPixels * 2U;
    const uint32_t outH = cropH + padPixels * 2U;
    std::vector<uint8_t> trimmed(static_cast<size_t>(outW) * outH * 4U, 0U);
    for (uint32_t y = 0U; y < cropH; ++y) {
        const uint8_t* src = rgba8.data() + (static_cast<size_t>(minY + y) * width + minX) * 4U;
        uint8_t* dst = trimmed.data() + (static_cast<size_t>(y + padPixels) * outW + padPixels) * 4U;
        std::copy(src, src + static_cast<size_t>(cropW) * 4U, dst);
    }
    rgba8 = std::move(trimmed);
    width = outW;
    height = outH;
}

// One image ("timg/name.bflim") out of a layout archive ("Dir/name.arc",
// compressed or not) of the title's game data, decoded. When `maxExtent > 0`,
// resolves active HD texture-pack replacements first and falls back to 2x/4x
// UI upscaling up to `maxExtent` pixels. The archive read last stays in memory
// until ReleaseTitleLayoutArchive, so a run of images from one archive reads
// it once.
[[nodiscard]] std::optional<TitleOverlayPixels> ReadTitleLayoutImage(std::string_view archivePath,
                                                                     std::string_view imageName,
                                                                     uint32_t maxExtent = 0U);

// Integer upscale (1, 2 or 4) ReadTitleFontGlyph applies to a decoded glyph of
// `maxDim` pixels. With matchGameSheetScale the glyph gets the scale the PICA
// path gives the game's own font sheet (`gameSheetFactor`, from
// PicaUiUpscaleFactor; 1 when 3D UI upscaling is off), so an overlay icon
// drawn beside the game's glyph has the same resolution. Without it the old
// rule holds: glyphs of 32 px or less are always upscaled.
[[nodiscard]] constexpr uint32_t TitleFontGlyphUpscale(uint32_t maxDim, uint32_t maxExtent, bool uiUpscaleOn,
                                                       uint32_t gameSheetFactor,
                                                       bool matchGameSheetScale) noexcept {
    if (maxExtent == 0U || maxDim == 0U || maxDim >= maxExtent || maxDim > 128U) {
        return 1U;
    }
    if (matchGameSheetScale) {
        if (!uiUpscaleOn || gameSheetFactor <= 1U) {
            return 1U;
        }
        uint32_t factor = gameSheetFactor >= 4U ? 4U : 2U;
        while (factor > 1U && maxDim * factor > maxExtent * 2U) {
            factor /= 2U;
        }
        return factor;
    }
    if (!uiUpscaleOn && maxDim > 32U) {
        return 1U;
    }
    return (maxDim * 4U <= maxExtent * 2U && maxDim <= 64U) ? 4U : 2U;
}

// One glyph (colour or greyscale, e.g. RGBA4 PictureFont icon) out of a BCFNT
// or BFFNT font inside a title archive, decoded to RGBA8. When `maxExtent > 0`
// and UI upscaling is active, upscales crisp 2x/4x up to `maxExtent` pixels.
#define STARBOARD_CTR_HAS_TITLE_FONT_GLYPH_MATCH_SCALE 1
[[nodiscard]] std::optional<TitleOverlayPixels> ReadTitleFontGlyph(std::string_view archivePath,
                                                                   std::string_view fontName,
                                                                   uint32_t charCode,
                                                                   uint32_t maxExtent = 0U,
                                                                   bool matchGameSheetScale = false);
// Decodes a raw PICA200 Morton-tiled texture (format 0..13) to top-to-bottom
// RGBA8, checking active HD texture-pack replacements by PICA hash first and
// falling back to Starboard's PICA detiler + UI upscaler. When `maxExtent > 0`,
// downscales oversized replacements/outputs cleanly until both sides fit.
[[nodiscard]] std::optional<TitleOverlayPixels> DecodeTitlePicaTexture(std::span<const uint8_t> rawPica,
                                                                       uint32_t width,
                                                                       uint32_t height,
                                                                       uint8_t picaFormat,
                                                                       uint32_t maxExtent = 0U);
void ReleaseTitleLayoutArchive();

} // namespace StarboardCtr
