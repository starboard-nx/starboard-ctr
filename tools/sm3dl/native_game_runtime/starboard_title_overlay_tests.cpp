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
    region.SourceRight = 321U;
    Require(!region.Valid(), "source outside the lower screen");
    region.SourceRight = 100U;
    region.SourceLeft = 100U;
    Require(!region.Valid(), "empty source");
    TitleNativeOverlayProvider provider;
    Require(!provider.Enabled(), "empty provider is off");
}

} // namespace

int main() {
    TestRepeat();
    TestSwallowLatch();
    TestPadMapping();
    TestRegion();
    std::cout << "starboard_title_overlay_tests: all passed\n";
    return 0;
}
