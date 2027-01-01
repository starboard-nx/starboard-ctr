// Host tests for starboard_coop_input.h. No framework: returns non-zero on failure.
#include "starboard_coop_input.h"
#include "sm3dl_native_hid_edge_capture.h"

#include <array>
#include <cstdio>
#include <vector>

using StarboardCtr::CoopPortSeats;
namespace Btn = starboard::coop::Btn;

namespace {

int gFailures = 0;
int gChecks = 0;

#define CHECK(cond)                                                                     \
    do {                                                                                \
        ++gChecks;                                                                      \
        if (!(cond)) {                                                                  \
            ++gFailures;                                                                \
            std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);               \
        }                                                                               \
    } while (0)

using Pads = std::vector<CoopPortSeats::Candidate>;

CoopPortSeats::Candidate Pad(uint32_t id, uint32_t buttons = 0U, bool connected = true) {
    CoopPortSeats::Candidate c;
    c.DeviceId = id;
    c.Connected = connected;
    c.Buttons = buttons;
    return c;
}

// Off: nothing is seated whatever is pressed.
void TestOff() {
    CoopPortSeats seats;
    const Pads pads{Pad(7, Btn::L | Btn::R)};
    seats.Update(0U, pads, 0.0);
    CHECK(seats.Ports() == 0U && !seats.SeatAt(1U).Joined);
    CHECK(!seats.SeatAt(0U).Joined && !seats.SeatAt(4U).Joined);
}

// Joining takes a fresh press of L and R together; the port reads neutral
// until the chord is let go, so the joining press never reaches the game.
void TestJoin() {
    CoopPortSeats seats;
    double t = 0.0;
    seats.Update(1U, Pads{Pad(7)}, t += 0.016);
    CHECK(!seats.SeatAt(1U).Joined);
    seats.Update(1U, Pads{Pad(7, Btn::L)}, t += 0.016);
    seats.Update(1U, Pads{Pad(7, Btn::FaceSouth)}, t += 0.016);
    CHECK(!seats.SeatAt(1U).Joined);  // other buttons do not join
    seats.Update(1U, Pads{Pad(7, Btn::L | Btn::R)}, t += 0.016);
    auto seat = seats.SeatAt(1U);
    CHECK(seat.Joined && seat.Connected && seat.Swallow && seat.DeviceId == 7U);
    CHECK(seats.JoinsAt(1U) == 1U && seats.LeavesAt(1U) == 0U);
    seats.Update(1U, Pads{Pad(7, Btn::L | Btn::R)}, t += 0.016);
    CHECK(seats.SeatAt(1U).Swallow);
    seats.Update(1U, Pads{Pad(7)}, t += 0.016);
    seat = seats.SeatAt(1U);
    CHECK(seat.Joined && !seat.Swallow && seats.JoinsAt(1U) == 1U);
}

// A controller resting with the chord held when co-op comes on does not
// take the port by itself: it must let go and press again.
void TestHeldChordNeedsFreshPress() {
    CoopPortSeats seats;
    double t = 0.0;
    seats.Update(1U, Pads{Pad(3, Btn::L | Btn::R)}, t += 0.016);
    const bool first = seats.SeatAt(1U).Joined;
    seats.Update(1U, Pads{Pad(3, Btn::L | Btn::R)}, t += 0.016);
    seats.Update(1U, Pads{Pad(3, Btn::L | Btn::R)}, t += 0.016);
    CHECK(seats.SeatAt(1U).Joined == first);
    if (!first) {
        seats.Update(1U, Pads{Pad(3)}, t += 0.016);
        seats.Update(1U, Pads{Pad(3, Btn::L | Btn::R)}, t += 0.016);
        CHECK(seats.SeatAt(1U).Joined);
    }
}

// A sideways Joy-Con joins with SL and SR, not L and R.
void TestSideways() {
    CoopPortSeats seats;
    double t = 0.0;
    CoopPortSeats::Candidate c = Pad(9);
    c.Sideways = true;
    seats.Update(1U, Pads{c}, t += 0.016);
    c.Buttons = Btn::L | Btn::R;
    seats.Update(1U, Pads{c}, t += 0.016);
    CHECK(!seats.SeatAt(1U).Joined);
    c.Buttons = 0U;
    seats.Update(1U, Pads{c}, t += 0.016);
    c.Buttons = Btn::SL | Btn::SR;
    seats.Update(1U, Pads{c}, t += 0.016);
    CHECK(seats.SeatAt(1U).Joined && seats.SeatAt(1U).DeviceId == 9U);
    // Holding Minus (mapped from (-) on Left and (+) on Right sideways Joy-Con
    // by devkitPro Switch SDL2) for 1s cleanly leaves.
    c.Buttons = 0U;
    seats.Update(1U, Pads{c}, t += 0.016);
    CHECK(!seats.SeatAt(1U).Swallow);
    for (int i = 0; i < 70; ++i) {
        c.Buttons = Btn::Minus;
        seats.Update(1U, Pads{c}, t += 0.016);
    }
    CHECK(!seats.SeatAt(1U).Joined && seats.LeavesAt(1U) == 1U);
}

void Join(CoopPortSeats& seats, uint32_t ports, uint32_t id, double& t) {
    seats.Update(ports, Pads{Pad(id)}, t += 0.016);
    seats.Update(ports, Pads{Pad(id, Btn::L | Btn::R)}, t += 0.016);
    seats.Update(ports, Pads{Pad(id)}, t += 0.016);
}

// Holding Minus for a second gives the port up; a shorter hold does not.
void TestLeave() {
    CoopPortSeats seats;
    double t = 0.0;
    Join(seats, 1U, 5U, t);
    CHECK(seats.SeatAt(1U).Joined);
    for (int i = 0; i < 30; ++i) {
        seats.Update(1U, Pads{Pad(5, Btn::Minus)}, t += 0.016);  // about half a second
    }
    CHECK(seats.SeatAt(1U).Joined);
    seats.Update(1U, Pads{Pad(5)}, t += 0.016);
    for (int i = 0; i < 70; ++i) {
        seats.Update(1U, Pads{Pad(5, Btn::Minus)}, t += 0.016);
    }
    CHECK(!seats.SeatAt(1U).Joined && seats.LeavesAt(1U) == 1U);
    // Rejoining needs a fresh chord press like anyone else.
    seats.Update(1U, Pads{Pad(5)}, t += 0.016);
    CHECK(!seats.SeatAt(1U).Joined);
    Join(seats, 1U, 5U, t);
    CHECK(seats.SeatAt(1U).Joined && seats.JoinsAt(1U) == 2U);
}

// A controller that goes away keeps its port, reading as not connected,
// for ten seconds, and has it straight back when it returns in time.
void TestReconnect() {
    CoopPortSeats seats;
    double t = 0.0;
    Join(seats, 1U, 4U, t);
    seats.Update(1U, Pads{Pad(4, 0U, false)}, t += 0.016);
    auto seat = seats.SeatAt(1U);
    CHECK(seat.Joined && !seat.Connected);
    seats.Update(1U, Pads{}, t += 5.0);
    CHECK(seats.SeatAt(1U).Joined);
    seats.Update(1U, Pads{Pad(4)}, t += 0.016);
    seat = seats.SeatAt(1U);
    CHECK(seat.Joined && seat.Connected && seats.JoinsAt(1U) == 1U);
    // Away past the grace: the port is free again.
    seats.Update(1U, Pads{}, t += 0.016);
    seats.Update(1U, Pads{}, t += 10.5);
    CHECK(!seats.SeatAt(1U).Joined && seats.LeavesAt(1U) == 1U);
}

// Player 1 is never a candidate (the input layer leaves it out), and the
// reserved id cannot be used to take a port.
void TestPrimaryReserved() {
    CoopPortSeats seats;
    double t = 0.0;
    const uint32_t reserved = CoopPortSeats::kPrimaryDeviceId;
    seats.Update(1U, Pads{Pad(reserved)}, t += 0.016);
    seats.Update(1U, Pads{Pad(reserved, Btn::L | Btn::R)}, t += 0.016);
    CHECK(!seats.SeatAt(1U).Joined);
}

// With one extra port, a second joiner waits; it gets the port once it is
// free and it presses again.
void TestOnePortTwoJoiners() {
    CoopPortSeats seats;
    double t = 0.0;
    seats.Update(1U, Pads{Pad(1), Pad(2)}, t += 0.016);
    seats.Update(1U, Pads{Pad(1, Btn::L | Btn::R), Pad(2)}, t += 0.016);
    seats.Update(1U, Pads{Pad(1), Pad(2, Btn::L | Btn::R)}, t += 0.016);
    CHECK(seats.SeatAt(1U).DeviceId == 1U);
    // Port 1's controller goes away: a fresh chord on the other one takes over.
    seats.Update(1U, Pads{Pad(1, 0U, false), Pad(2)}, t += 0.016);
    seats.Update(1U, Pads{Pad(1, 0U, false), Pad(2, Btn::L | Btn::R)}, t += 0.016);
    CHECK(seats.SeatAt(1U).Joined && seats.SeatAt(1U).DeviceId == 2U);
}

// Three extra ports fill lowest first.
void TestThreePorts() {
    CoopPortSeats seats;
    double t = 0.0;
    Pads pads{Pad(10), Pad(11), Pad(12)};
    seats.Update(3U, pads, t += 0.016);
    for (uint32_t i = 0; i < 3U; ++i) {
        pads[i].Buttons = Btn::L | Btn::R;
        seats.Update(3U, pads, t += 0.016);
        pads[i].Buttons = 0U;
        seats.Update(3U, pads, t += 0.016);
    }
    CHECK(seats.SeatAt(1U).DeviceId == 10U && seats.SeatAt(2U).DeviceId == 11U &&
          seats.SeatAt(3U).DeviceId == 12U);
    // Fewer ports wanted: everyone is let go and counted as leaving.
    seats.Update(1U, pads, t += 0.016);
    CHECK(!seats.SeatAt(1U).Joined && !seats.SeatAt(2U).Joined);
    CHECK(seats.LeavesAt(1U) == 1U && seats.LeavesAt(2U) == 1U && seats.LeavesAt(3U) == 1U);
}

// The circle pad direction bits match the HID service's: nothing within a
// radius of 40, one bit near an axis, two on a diagonal.
void TestCirclePadDirections() {
    using StarboardCtr::CoopCirclePadDirections;
    constexpr uint32_t kRight = 1U << 28U, kLeft = 1U << 29U, kUp = 1U << 30U, kDown = 1U << 31U;
    CHECK(CoopCirclePadDirections(0, 0) == 0U);
    CHECK(CoopCirclePadDirections(40, 0) == 0U);
    CHECK(CoopCirclePadDirections(28, 28) == 0U);
    CHECK(CoopCirclePadDirections(41, 0) == kRight);
    CHECK(CoopCirclePadDirections(-154, 0) == kLeft);
    CHECK(CoopCirclePadDirections(0, 154) == kUp);
    CHECK(CoopCirclePadDirections(0, -154) == kDown);
    CHECK(CoopCirclePadDirections(100, 100) == (kRight | kUp));
    CHECK(CoopCirclePadDirections(-100, -100) == (kLeft | kDown));
    CHECK(CoopCirclePadDirections(150, 30) == kRight);   // 11 degrees off the axis
    CHECK(CoopCirclePadDirections(30, -150) == kDown);
}

// The shared port state: off by default, published ports read back, ports
// past the wanted count read as not joined, counters kept.
void TestSharedPorts() {
    using namespace StarboardCtr;
    CHECK(CoopExtraPorts() == 0U);
    CoopPortInput in;
    in.Joined = true;
    in.Connected = true;
    in.GuestButtons = 0x3U;
    in.CirclePadX = 100;
    in.Joins = 1U;
    PublishCoopPort(1U, in);
    CHECK(!ReadCoopPort(1U).Joined && ReadCoopPort(1U).Joins == 1U);  // not wanted yet
    SetCoopExtraPorts(1U);
    PublishCoopPort(1U, in);
    auto out = ReadCoopPort(1U);
    CHECK(out.Joined && out.Connected && out.GuestButtons == 0x3U && out.CirclePadX == 100);
    CHECK(!ReadCoopPort(0U).Joined && !ReadCoopPort(2U).Joined && !ReadCoopPort(9U).Joined);
    SetCoopExtraPorts(9U);
    CHECK(CoopExtraPorts() == kCoopMaxExtraPorts);
    SetCoopExtraPorts(0U);
    out = ReadCoopPort(1U);
    CHECK(!out.Joined && out.GuestButtons == 0U && out.Joins == 1U && out.Leaves == 1U);
    PublishCoopPort(0U, in);  // ignored
    PublishCoopPort(7U, in);
    CHECK(!ReadCoopPort(0U).Joined);
}

// P2 pause parity (upright Start + sideways Select/+/- + 200 Hz TapLatchedButtons)
// and P2 reserve-item trigger (DpadUp + sideways Select/Minus + 200 Hz tap latch).
void TestPauseAndReserveItemParity() {
    using namespace StarboardCtr;
    constexpr uint32_t kSelect = 1U << 2U;
    constexpr uint32_t kStart = 1U << 3U;
    constexpr uint32_t kDpadUp = 1U << 6U;

    SetCoopExtraPorts(1U);

    // Upright P2: Start triggers pause (even via TapLatchedButtons), Select does not.
    CoopPortInput upright{};
    upright.Joined = true;
    upright.Connected = true;
    upright.GuestButtons = kSelect;
    CHECK(!CoopPortTriggersPause(upright));
    CHECK(!CoopPortTriggersReserveItem(upright));
    upright.GuestButtons = 0U;
    upright.TapLatchedButtons = kStart;
    CHECK(CoopPortTriggersPause(upright));
    PublishCoopPort(1U, upright);
    CHECK(AnyJoinedCoopPortTriggersPause());

    // Upright P2: 200 Hz latched DpadUp triggers reserve item without pausing.
    upright.TapLatchedButtons = kDpadUp;
    CHECK(!CoopPortTriggersPause(upright));
    CHECK(CoopPortTriggersReserveItem(upright));
    PublishCoopPort(1U, upright);
    CHECK(!AnyJoinedCoopPortTriggersPause());

    // Single sideways Joy-Con: Start (Left '-' / Right '+') triggers pause
    // without dropping a reserve item; D-pad Up after mapping (a title hook's
    // sideways reserve button, never the stick click) drops the reserve item
    // without pausing.
    CoopPortInput sideways{};
    sideways.Joined = true;
    sideways.Connected = true;
    sideways.Sideways = true;
    sideways.TapLatchedButtons = kStart;
    CHECK(CoopPortTriggersPause(sideways));
    CHECK(!CoopPortTriggersReserveItem(sideways));
    PublishCoopPort(1U, sideways);
    CHECK(AnyJoinedCoopPortTriggersPause());

    sideways.TapLatchedButtons = kDpadUp;
    CHECK(!CoopPortTriggersPause(sideways));
    CHECK(CoopPortTriggersReserveItem(sideways));
    PublishCoopPort(1U, sideways);
    CHECK(!AnyJoinedCoopPortTriggersPause());

    // Disconnected or unjoined port never triggers pause or reserve item.
    sideways.Connected = false;
    CHECK(!CoopPortTriggersPause(sideways));
    CHECK(!CoopPortTriggersReserveItem(sideways));

    SetCoopExtraPorts(0U);
    CHECK(!AnyJoinedCoopPortTriggersPause());
}

// A sideways seat's stick click is the Settings shortcut: the seat reader
// strips it (StripSingleJoyConSettingsStick) before Player 1's bindings, so it
// never becomes D-pad Up, a reserve item or pause. The seat keeps `Sideways`
// for title hooks, and its rotated face buttons still arrive.
void TestSidewaysStickClickIsSettingsOnly() {
    using Sm3dlNativeGame::SwitchNpadStyleKind;
    constexpr uint32_t kLeftStickGb = 1U << 7U;
    constexpr uint32_t kDpadUpGb = 1U << 11U;
    for (const auto style : {SwitchNpadStyleKind::JoyLeft, SwitchNpadStyleKind::JoyRight}) {
        const uint64_t stick = uint64_t{1U} << (style == SwitchNpadStyleKind::JoyLeft ? 4U : 5U);
        const uint32_t mapped = Sm3dlNativeGame::MapSwitchNpadStyleButtonsToGamepadMask(stick, style);
        CHECK(mapped == kLeftStickGb);
        CHECK((mapped & kDpadUpGb) == 0U);
        CHECK(Sm3dlNativeGame::SingleJoyConSettingsStickHeld(mapped, style));
        CHECK(Sm3dlNativeGame::StripSingleJoyConSettingsStick(mapped, style) == 0U);
        // Rotated face buttons held with it survive for the seat.
        const uint64_t face = uint64_t{1U} << (style == SwitchNpadStyleKind::JoyLeft ? 15U : 2U);
        CHECK(Sm3dlNativeGame::StripSingleJoyConSettingsStick(
                  Sm3dlNativeGame::MapSwitchNpadStyleButtonsToGamepadMask(stick | face, style), style) ==
              (1U << 0U));
    }
    for (const auto style : {SwitchNpadStyleKind::Handheld, SwitchNpadStyleKind::FullKey,
                             SwitchNpadStyleKind::JoyDual}) {
        const uint32_t mapped =
            Sm3dlNativeGame::MapSwitchNpadStyleButtonsToGamepadMask(uint64_t{1U} << 4U, style);
        CHECK(!Sm3dlNativeGame::SingleJoyConSettingsStickHeld(mapped, style));
        CHECK(Sm3dlNativeGame::StripSingleJoyConSettingsStick(mapped, style) == kLeftStickGb);
    }
    // A sideways seat holding only its stick click publishes nothing to the game.
    StarboardCtr::CoopPortInput seat{};
    seat.Joined = true;
    seat.Connected = true;
    seat.Sideways = true;
    seat.GuestButtons = 0U;
    seat.TapLatchedButtons = 0U;
    CHECK(!StarboardCtr::CoopPortTriggersReserveItem(seat));
    CHECK(!StarboardCtr::CoopPortTriggersPause(seat));
    // With the stick click held, Minus / Plus (the lone Joy-Con's Settings
    // shortcut) is stripped too, so it never pauses the game or joins a seat;
    // alone it still reaches gameplay as Start.
    for (const auto style : {Sm3dlNativeGame::SwitchNpadStyleKind::JoyLeft,
                             Sm3dlNativeGame::SwitchNpadStyleKind::JoyRight}) {
        const bool left = style == Sm3dlNativeGame::SwitchNpadStyleKind::JoyLeft;
        const uint64_t stickRaw = left ? (uint64_t{1U} << 4U) : (uint64_t{1U} << 5U);
        const uint64_t menuRaw = left ? (uint64_t{1U} << 11U) : (uint64_t{1U} << 10U);
        const uint32_t both = Sm3dlNativeGame::MapSwitchNpadStyleButtonsToGamepadMask(stickRaw | menuRaw, style);
        CHECK(Sm3dlNativeGame::StripSingleJoyConSettingsStick(both, style) == 0U);
        const uint32_t menuOnly = Sm3dlNativeGame::MapSwitchNpadStyleButtonsToGamepadMask(menuRaw, style);
        CHECK(Sm3dlNativeGame::StripSingleJoyConSettingsStick(menuOnly, style) ==
              Sm3dlNativeGame::kSingleJoyConMenuButtonGamepadBit);
    }
}

// GBAtemp #6 & Akokoo rc.9 item 2: the console's pairing screen caps slots to
// the title's supported player count (default 2P instead of SDL2's hardcoded 8
// when co-op is off, or 1 + extraPorts when co-op is active).
void TestSupportedNpadPlayers() {
    CHECK(StarboardCtr::kSwitchNpadDefaultMaxPlayers == 2U);
    CHECK(StarboardCtr::CoopSupportedNpadPlayers(0U) == 2U);
    CHECK(StarboardCtr::CoopSupportedNpadPlayers(0U, 1U) == 1U);
    CHECK(StarboardCtr::CoopSupportedNpadPlayers(0U, StarboardCtr::kSwitchNpadMaxPlayers) ==
          StarboardCtr::kSwitchNpadMaxPlayers);
    CHECK(StarboardCtr::kSwitchNpadMaxPlayers == 8U);
    CHECK(StarboardCtr::CoopSupportedNpadPlayers(1U) == 2U);
    CHECK(StarboardCtr::CoopSupportedNpadPlayers(2U) == 3U);
    CHECK(StarboardCtr::CoopSupportedNpadPlayers(StarboardCtr::kCoopMaxExtraPorts) == 1U + StarboardCtr::kCoopMaxExtraPorts);
    CHECK(StarboardCtr::CoopSupportedNpadPlayers(99U) == 1U + StarboardCtr::kCoopMaxExtraPorts);
    static_assert(StarboardCtr::CoopSupportedNpadPlayers(0U) == 2U, "co-op off defaults to 2 pairing slots instead of 8");
    static_assert(StarboardCtr::CoopSupportedNpadPlayers(1U) == 2U, "SM3DL co-op offers exactly two pairing slots");
    // SDL2's SWITCH_UpdateControllerSupport hardcodes player_count_max = 8:
    // ClampSwitchControllerSupportPlayerCounts clamps it to 2 for both co-op on (1 extra) and default co-op off.
    int8_t minP = 0;
    int8_t maxP = 8;
    StarboardCtr::ClampSwitchControllerSupportPlayerCounts(1U, minP, maxP);
    CHECK(minP == 0 && maxP == 2);
    minP = 4;
    maxP = 8;
    StarboardCtr::ClampSwitchControllerSupportPlayerCounts(1U, minP, maxP);
    CHECK(minP == 2 && maxP == 2);
    minP = 0;
    maxP = 8;
    StarboardCtr::ClampSwitchControllerSupportPlayerCounts(0U, minP, maxP);
    CHECK(minP == 0 && maxP == 2);
    minP = 0;
    maxP = 8;
    StarboardCtr::ClampSwitchControllerSupportPlayerCounts(0U, minP, maxP, 1U);
    CHECK(minP == 0 && maxP == 1);
}

} // namespace

int main() {
    struct Case {
        const char* Name;
        void (*Run)();
    };
    const Case cases[] = {
        {"off", TestOff},
        {"join", TestJoin},
        {"held chord needs a fresh press", TestHeldChordNeedsFreshPress},
        {"sideways join", TestSideways},
        {"leave", TestLeave},
        {"reconnect", TestReconnect},
        {"primary reserved", TestPrimaryReserved},
        {"one port, two joiners", TestOnePortTwoJoiners},
        {"three ports", TestThreePorts},
        {"circle pad directions", TestCirclePadDirections},
        {"shared ports", TestSharedPorts},
        {"pause and reserve item parity", TestPauseAndReserveItemParity},
        {"sideways stick click is settings only", TestSidewaysStickClickIsSettingsOnly},
        {"supported npad players", TestSupportedNpadPlayers},
    };
    for (const Case& c : cases) {
        const int before = gFailures;
        c.Run();
        std::printf("%s %s\n", gFailures == before ? "ok  " : "FAIL", c.Name);
    }
    std::printf("%d checks, %d failures\n", gChecks, gFailures);
    return gFailures == 0 ? 0 : 1;
}
