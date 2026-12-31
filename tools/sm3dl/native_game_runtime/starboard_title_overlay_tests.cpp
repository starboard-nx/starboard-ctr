#include "starboard_title_overlay.h"

#include <cstdint>
#include <cstdlib>
#include <iostream>

namespace {

using namespace StarboardCtr;
namespace B = TitleOverlayButton;

void Require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "starboard_title_overlay_tests: FAIL: " << msg << '\n';
        std::exit(1);
    }
}

void TestRepeat() {
    TitleOverlayRepeat repeat;
    Require(repeat.Update(B::Right, B::Right, 10.0) == B::Right, "press reports at once");
    Require(repeat.Update(B::Right, 0U, 10.2) == 0U, "no repeat before the first delay");
    Require(repeat.Update(B::Right, 0U, 10.0 + TitleOverlayRepeat::kFirstDelay + 0.001) == B::Right,
            "first repeat after the delay");
    Require(repeat.Update(B::Right, 0U, 10.0 + TitleOverlayRepeat::kFirstDelay + 0.05) == 0U,
            "no repeat inside the interval");
    Require(repeat.Update(B::Right, 0U,
                          10.0 + TitleOverlayRepeat::kFirstDelay + TitleOverlayRepeat::kInterval + 0.002) ==
                B::Right,
            "second repeat after the interval");
    // A new direction restarts the delay; other buttons never repeat.
    Require(repeat.Update(B::Down, B::Down, 11.0) == B::Down, "new direction reports its press");
    Require(repeat.Update(B::Down | B::A, B::A, 11.1) == B::A, "a button press passes through");
    Require(repeat.Update(B::Down | B::A, 0U, 12.0) == B::Down, "only directions repeat");
    Require(repeat.Update(0U, 0U, 12.1) == 0U, "release is quiet");
    Require(repeat.Update(B::Down, B::Down, 12.2) == B::Down, "press after release");
    Require(repeat.Update(B::Down, 0U, 12.3) == 0U, "delay restarted after release");
}

void TestSwallowLatch() {
    TitleOverlaySwallowLatch latch;
    Require(latch.Update(B::Plus, B::Plus) == B::Plus, "swallowed while asked");
    Require(latch.Update(B::Plus, 0U) == B::Plus, "stays swallowed while still held");
    Require(latch.Update(B::Plus | B::A, 0U) == B::Plus, "other buttons pass");
    Require(latch.Update(B::A, 0U) == 0U, "released: no longer swallowed");
    Require(latch.Update(B::Plus, 0U) == 0U, "a new press is the guest's again");
    // Asked for a button that is not held: hidden this frame, not latched.
    Require(latch.Update(0U, B::Minus) == B::Minus, "swallow of an unheld button applies this frame");
    Require(latch.Update(B::Minus, 0U) == 0U, "and does not latch");
    // A latched hold handed back to the guest.
    Require(latch.Update(B::Plus, B::Plus) == B::Plus, "held and swallowed again");
    latch.Release(B::Plus);
    Require(latch.Update(B::Plus, 0U) == 0U, "released hold reaches the guest while still held");
}

void TestPadMapping() {
    Require(TitleOverlayButtonsFromGuestPad(0U, 0, 0) == 0U, "idle pad");
    Require(TitleOverlayButtonsFromGuestPad(1U << 3U, 0, 0) == B::Plus, "start is plus");
    Require(TitleOverlayButtonsFromGuestPad(1U << 2U, 0, 0) == B::Minus, "select is minus");
    Require(TitleOverlayButtonsFromGuestPad(0U, 100, 0) == B::Right, "stick right");
    Require(TitleOverlayButtonsFromGuestPad(0U, -100, 120) == (B::Left | B::Up), "stick up-left");
    Require(TitleOverlayButtonsFromGuestPad(0U, 40, -40) == 0U, "stick inside the dead zone");
    Require(TitleOverlayButtonsFromGuestPad(0U, 0, -90) == B::Down, "stick down");
    constexpr uint32_t all = B::A | B::B | B::X | B::Y | B::L | B::R | B::ZL | B::ZR | B::Plus | B::Minus |
                             B::Directions;
    for (uint32_t bit = 0U; bit < 14U; ++bit) {
        const uint32_t button = 1U << bit;
        Require((all & button) != 0U, "every bit is a button");
        const uint32_t pad = GuestPadMaskFromTitleOverlayButtons(button);
        Require(pad != 0U && (pad & (pad - 1U)) == 0U, "one pad bit per button");
        Require(TitleOverlayButtonsFromGuestPad(pad, 0, 0) == button, "pad mapping round trip");
    }
    Require(GuestPadMaskFromTitleOverlayButtons(B::Plus | B::Minus) == ((1U << 3U) | (1U << 2U)),
            "plus and minus hide start and select");
}

void TestRegion() {
    TitleOverlayScreenRegion region;
    Require(!region.Valid(), "no target: invalid");
    region.Target = {10.0F, 10.0F, 100.0F, 100.0F};
    Require(region.Valid(), "whole lower screen");
    region.SourceRight = 100.0F;
    region.SourceLeft = 100.0F;
    Require(!region.Valid(), "empty source");
    region.SourceLeft = 57.25F;
    region.SourceRight = 141.25F;
    Require(region.Valid(), "a source may start and end on parts of a pixel");
    region.SourceLeft = -20.5F;
    region.SourceRight = 63.5F;
    Require(region.Valid(), "a source may reach past the lower screen");
    region.SourceLeft = 320.0F;
    region.SourceRight = 400.0F;
    Require(!region.Valid(), "a source that misses the lower screen");
    TitleNativeOverlayProvider provider;
    Require(!provider.Enabled(), "empty provider is off");
}

void TestHostPad() {
    namespace B = TitleOverlayButton;
    namespace H = TitleOverlayHostPad;
    // A game whose mapping crosses the shoulders: the guest pad reads ZL for
    // the controller's L. The overlay goes by the controller.
    const uint32_t fromGuest = B::ZL | B::A | B::Up;
    Require(TitleOverlayButtonsWithHostPad(fromGuest, H::L) == (B::L | B::Up),
            "Named buttons are the controller's own; directions stay the guest pad's");
    Require(TitleOverlayButtonsWithHostPad(B::L | B::R, 0U) == 0U,
            "A button the guest pad still holds for the game is not held on the controller");
    const uint16_t all = H::A | H::B | H::X | H::Y | H::L | H::R | H::ZL | H::ZR | H::Plus | H::Minus;
    Require(TitleOverlayButtonsWithHostPad(0U, all) ==
                (B::A | B::B | B::X | B::Y | B::L | B::R | B::ZL | B::ZR | B::Plus | B::Minus),
            "Every named button maps to its own");
}

void TestStickAndGuestTouch() {
    Require(TitleOverlayStickFromCirclePad(0) == 0.0F, "A resting stick reads zero");
    Require(TitleOverlayStickFromCirclePad(156) == 1.0F && TitleOverlayStickFromCirclePad(-156) == -1.0F,
            "The full circle pad reads one either way");
    Require(TitleOverlayStickFromCirclePad(400) == 1.0F && TitleOverlayStickFromCirclePad(-400) == -1.0F,
            "A value past the pad's reach is clamped");
    Require(TitleOverlayStickFromCirclePad(78) == 0.5F, "Half the reach reads a half");

    TitleOverlayInputResult none{};
    auto touch = ApplyTitleOverlayGuestTouch(none, true, 100U, 50U);
    Require(touch.Pressed && touch.X == 100U && touch.Y == 50U, "Without an overlay touch the host's touch stays");
    touch = ApplyTitleOverlayGuestTouch(none, false, 0U, 0U);
    Require(!touch.Pressed, "Without any touch the guest sees none");

    TitleOverlayInputResult swallow{};
    swallow.SwallowPointer = true;
    touch = ApplyTitleOverlayGuestTouch(swallow, true, 100U, 50U);
    Require(!touch.Pressed, "A swallowed pointer never reaches the guest");

    TitleOverlayInputResult own{};
    own.SwallowPointer = true;
    own.GuestTouch = true;
    own.GuestTouchX = 20U;
    own.GuestTouchY = 30U;
    touch = ApplyTitleOverlayGuestTouch(own, false, 0U, 0U);
    Require(touch.Pressed && touch.X == 20U && touch.Y == 30U, "The overlay's own touch reaches the guest");
    touch = ApplyTitleOverlayGuestTouch(own, true, 300U, 200U);
    Require(touch.Pressed && touch.X == 20U && touch.Y == 30U, "The overlay's touch wins over the host's");
    own.GuestTouchX = 900U;
    own.GuestTouchY = 900U;
    touch = ApplyTitleOverlayGuestTouch(own, false, 0U, 0U);
    Require(touch.X == 319U && touch.Y == 239U, "A point past the lower screen is kept on it");
}

void TestTitleFontGlyphUpscale() {
    Require(TitleFontGlyphUpscale(26U, 256U, false, 1U, true) == 1U,
            "UI upscale off: matched glyph stays 1x like the game's PictureFont20 sheet");
    Require(TitleFontGlyphUpscale(26U, 256U, true, 4U, true) == 4U, "UI upscale on: 4x like the sheet");
    Require(TitleFontGlyphUpscale(26U, 256U, true, 2U, true) == 2U, "2x sheet gives a 2x glyph");
    Require(TitleFontGlyphUpscale(100U, 128U, true, 4U, true) == 2U, "extent limit halves the factor");
    Require(TitleFontGlyphUpscale(26U, 256U, false, 1U, false) == 4U, "legacy rule: tiny glyphs always 4x");
    Require(TitleFontGlyphUpscale(48U, 256U, false, 1U, false) == 1U, "legacy rule: 48 px glyph 1x when off");
    Require(TitleFontGlyphUpscale(48U, 256U, true, 1U, false) == 4U, "legacy rule: 48 px glyph 4x when on");
    Require(TitleFontGlyphUpscale(100U, 256U, true, 1U, false) == 2U, "legacy rule: 100 px glyph 2x");
    Require(TitleFontGlyphUpscale(26U, 0U, true, 4U, true) == 1U, "no extent: no upscale");
    TitleOverlayInputResult defaultOverlay{};
    Require(!defaultOverlay.OpaqueFullscreen, "OpaqueFullscreen defaults to false");
    Require(!defaultOverlay.HideHud, "HideHud defaults to false");
    Require(!defaultOverlay.SuppressAutoModal, "SuppressAutoModal defaults to false");
    Require(!defaultOverlay.SuppressSubtitleStrip, "SuppressSubtitleStrip defaults to false");
    defaultOverlay.OpaqueFullscreen = true;
    defaultOverlay.HideHud = true;
    Require(defaultOverlay.OpaqueFullscreen && defaultOverlay.HideHud,
            "OpaqueFullscreen and HideHud can be toggled true");
}

void TestTextureReadinessInterface() {
#if !defined(STARBOARD_CTR_HAS_TITLE_OVERLAY_TEXTURE_READY)
#error "STARBOARD_CTR_HAS_TITLE_OVERLAY_TEXTURE_READY must be defined"
#endif
    struct DefaultCanvas final : TitleOverlayCanvas {
        float Width() const noexcept override { return 1280.0F; }
        float Height() const noexcept override { return 720.0F; }
        void FillRect(const TitleOverlayRect&, uint32_t, float) override {}
        void StrokeRect(const TitleOverlayRect&, uint32_t, float, float) override {}
        void FillCircle(float, float, float, uint32_t) override {}
        void StrokeCircle(float, float, float, uint32_t, float) override {}
        void FillTriangle(float, float, float, float, float, float, uint32_t) override {}
        TitleOverlaySize MeasureText(TitleOverlayFont, float, std::string_view) override { return {}; }
        void Text(TitleOverlayFont, float, float, float, uint32_t, std::string_view, float) override {}
        void Image(uint32_t, const TitleOverlayRect&, float, float, float, float, uint32_t) override {}
        void ButtonGlyph(uint32_t, float, float, float, float) override {}
        void ScreenRegion(const TitleOverlayScreenRegion&) override {}
    };
    struct StreamingMockCanvas final : TitleOverlayCanvas {
        uint32_t ReadyKey = 0U;
        float Width() const noexcept override { return 1280.0F; }
        float Height() const noexcept override { return 720.0F; }
        void FillRect(const TitleOverlayRect&, uint32_t, float) override {}
        void StrokeRect(const TitleOverlayRect&, uint32_t, float, float) override {}
        void FillCircle(float, float, float, uint32_t) override {}
        void StrokeCircle(float, float, float, uint32_t, float) override {}
        void FillTriangle(float, float, float, float, float, float, uint32_t) override {}
        TitleOverlaySize MeasureText(TitleOverlayFont, float, std::string_view) override { return {}; }
        void Text(TitleOverlayFont, float, float, float, uint32_t, std::string_view, float) override {}
        void Image(uint32_t, const TitleOverlayRect&, float, float, float, float, uint32_t) override {}
        bool IsTextureReady(uint32_t texture) const noexcept override {
            return texture != 0U && texture == ReadyKey;
        }
        void ButtonGlyph(uint32_t, float, float, float, float) override {}
        void ScreenRegion(const TitleOverlayScreenRegion&) override {}
    };
    DefaultCanvas def;
    Require(!def.IsTextureReady(0U) && def.IsTextureReady(0x40000001U),
            "TitleOverlayCanvas::IsTextureReady defaults to texture != 0 without linking runtime");
    StreamingMockCanvas streaming;
    streaming.ReadyKey = 0x40000002U;
    Require(!streaming.IsTextureReady(0U) && !streaming.IsTextureReady(0x40000001U) &&
                streaming.IsTextureReady(0x40000002U),
            "TitleOverlayCanvas::IsTextureReady can distinguish streaming vs ready textures");
}

} // namespace

int main() {
    TestStickAndGuestTouch();
    TestTitleFontGlyphUpscale();
    TestTextureReadinessInterface();
    TestHostPad();
    TestRepeat();
    TestSwallowLatch();
    TestPadMapping();
    TestRegion();
    std::cout << "starboard_title_overlay_tests: all passed\n";
    return 0;
}
