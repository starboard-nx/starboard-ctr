#pragma once
// Extra controller ports for local multiplayer (couch co-op).
//
// Player 1 keeps the runtime's usual controller pick. A title that wants more
// players asks for extra ports with SetCoopExtraPorts(n). From then on the
// input layer offers every other connected controller a port: the first one
// to press L and R together (SL and SR on a sideways Joy-Con), as on the
// console's own controller screen, takes the lowest free port. Holding Minus
// for a second gives the port up; a controller that goes away keeps its port
// for ten seconds and gets it back when it returns.
//
// A port's buttons go through Player 1's button mapping, so every player has
// the same controls, and come out in the guest pad's own layout: HID button
// bits, with the circle pad direction bits the HID service sets for port 0.
// Nothing here produces guest input. A title reads a port on its own game
// thread (ReadCoopPort) and decides what to do with it.
//
// Title-agnostic: no game names, addresses or paths.

#include "starboard_coop.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <span>

namespace StarboardCtr {

inline constexpr uint32_t kCoopMaxExtraPorts = 3U;

// Switch Npad player slots (No1..NoN, plus Handheld) the console's own
// controller screens offer for this program (the HOME menu "Change Grip/Order"
// pairing screen shows one slot per supported Npad id). SDL's Switch joystick
// driver supports all eight at start-up, so the pairing screen showed 8 players
// even on 1P/2P 3DS titles. With extra ports wanted, only Player 1 plus those
// ports are offered; with none, cap at kSwitchNpadDefaultMaxPlayers (2) so
// single-player controller swaps still work without ever showing 8 slots.
inline constexpr uint32_t kSwitchNpadMaxPlayers = 8U;
inline constexpr uint32_t kSwitchNpadDefaultMaxPlayers = 2U;
[[nodiscard]] constexpr uint32_t CoopSupportedNpadPlayers(
    uint32_t extraPorts, uint32_t defaultMaxPlayers = kSwitchNpadDefaultMaxPlayers) noexcept {
    if (extraPorts == 0U) {
        if (defaultMaxPlayers == 0U) {
            return 1U;
        }
        return defaultMaxPlayers > kSwitchNpadMaxPlayers ? kSwitchNpadMaxPlayers : defaultMaxPlayers;
    }
    return 1U + (extraPorts > kCoopMaxExtraPorts ? kCoopMaxExtraPorts : extraPorts);
}

// Clamps Switch Controller Support applet min/max player counts so SDL2's
// hardcoded 8-player pairing popup matches the active player cap (2P for
// 1P/2P titles even when co-op is off, or 1 + extraPorts for 3P/4P co-op).
inline void ClampSwitchControllerSupportPlayerCounts(
    uint32_t extraPorts, int8_t& playerCountMin, int8_t& playerCountMax,
    uint32_t defaultMaxPlayers = kSwitchNpadDefaultMaxPlayers) noexcept {
    const int8_t limit = static_cast<int8_t>(CoopSupportedNpadPlayers(extraPorts, defaultMaxPlayers));
    if (playerCountMax <= 0 || playerCountMax > limit) {
        playerCountMax = limit;
    }
    if (playerCountMin > playerCountMax) {
        playerCountMin = playerCountMax;
    }
    if (playerCountMin < 0) {
        playerCountMin = 0;
    }
}

struct CoopPortInput {
    // A controller holds this port.
    bool Joined = false;
    // ...and is attached now. While it is away the input is neutral.
    bool Connected = false;
    // Guest pad layout (HID bits: A = bit 0, B = 1, Select = 2, Start = 3,
    // D-pad right, left, up, down = 4..7, R = 8, L = 9, X = 10, Y = 11,
    // ZL = 14, ZR = 15, circle pad right, left, up, down = 28..31), after
    // Player 1's button mapping.
    uint32_t GuestButtons = 0U;
    // Guest circle pad and C-stick units (about -154..154), X to the right,
    // Y up, after the movement and look dead zones.
    int16_t CirclePadX = 0;
    int16_t CirclePadY = 0;
    int16_t CStickX = 0;
    int16_t CStickY = 0;
    // True when this port is driven by a single sideways Joy-Con.
    bool Sideways = false;
    // True when this port triggered the reserve-item action (D-pad Up after
    // Player 1's button mapping), including 200 Hz latched taps between 30 Hz
    // guest steps. A single sideways Joy-Con's stick click never counts: it is
    // reserved for the Starboard Settings shortcut and stripped from gameplay;
    // title hooks pick a sideways reserve-item button from `Sideways`.
    bool ReserveItemTriggered = false;
    // Rising-edge HID button taps latched at 200 Hz since the previous guest
    // step commit (including Start, Select, D-pad Up, and gameplay buttons).
    uint32_t TapLatchedButtons = 0U;
    // Counters a title can watch for changes ("Player 2 joined").
    uint32_t Joins = 0U;
    uint32_t Leaves = 0U;
    uint64_t Polls = 0U;
};

// True when a joined, connected co-op port is triggering Pause (Start on
// upright controllers, or Start/Select/+/- on a single sideways Joy-Con),
// including 200 Hz latched taps.
[[nodiscard]] constexpr bool CoopPortTriggersPause(const CoopPortInput& cp) noexcept {
    if (!cp.Joined || !cp.Connected) {
        return false;
    }
    constexpr uint32_t kHidSelectBit = 1U << 2U;
    constexpr uint32_t kHidStartBit = 1U << 3U;
    const uint32_t buttons = cp.GuestButtons | cp.TapLatchedButtons;
    return ((buttons & kHidStartBit) != 0U) ||
           (cp.Sideways && (buttons & kHidSelectBit) != 0U);
}

// True when a joined, connected co-op port is triggering the reserve-item
// action (D-pad Up after Player 1's button mapping, or ReserveItemTriggered),
// including 200 Hz latched taps. A single sideways Joy-Con's stick click is
// reserved for the Settings shortcut and never reaches this.
[[nodiscard]] constexpr bool CoopPortTriggersReserveItem(const CoopPortInput& cp) noexcept {
    if (!cp.Joined || !cp.Connected) {
        return false;
    }
    constexpr uint32_t kHidDpadUpBit = 1U << 6U;
    const uint32_t buttons = cp.GuestButtons | cp.TapLatchedButtons;
    return cp.ReserveItemTriggered || ((buttons & kHidDpadUpBit) != 0U);
}

namespace detail {
struct CoopPortsShared {
    std::mutex Lock;
    uint32_t Wanted = 0U;
    std::array<CoopPortInput, kCoopMaxExtraPorts + 1U> Ports{};
    std::array<bool, kCoopMaxExtraPorts + 1U> Scripted{};
    std::atomic<uint32_t> MotionOwnerPort{0U};
};
inline CoopPortsShared& CoopPorts() noexcept {
    static CoopPortsShared shared;
    return shared;
}
} // namespace detail

// Selects which player port currently owns physical SixAxis gyro aiming
// (0 = Player 1 default, 1 = Player 2 e.g. binoculars/cannon).
inline void SetCoopMotionOwnerPort(uint32_t port) noexcept {
    detail::CoopPorts().MotionOwnerPort.store(
        port <= kCoopMaxExtraPorts ? port : 0U, std::memory_order_relaxed);
}

[[nodiscard]] inline uint32_t CoopMotionOwnerPort() noexcept {
    return detail::CoopPorts().MotionOwnerPort.load(std::memory_order_relaxed);
}

// Marks an extra port as driven by an automated test timeline so physical
// controller polling does not overwrite scripted port samples.
inline void SetCoopPortScripted(uint32_t port, bool scripted) noexcept {
    auto& s = detail::CoopPorts();
    const std::lock_guard<std::mutex> lock(s.Lock);
    if (port == 0U || port > kCoopMaxExtraPorts) {
        return;
    }
    s.Scripted[port] = scripted;
}

[[nodiscard]] inline bool IsCoopPortScripted(uint32_t port) noexcept {
    auto& s = detail::CoopPorts();
    const std::lock_guard<std::mutex> lock(s.Lock);
    if (port == 0U || port > kCoopMaxExtraPorts) {
        return false;
    }
    return s.Scripted[port];
}

// Title side, any thread. 0 (the default) turns extra ports off: no other
// controller is read and every port reads as not joined.
inline void SetCoopExtraPorts(uint32_t count) noexcept {
    auto& s = detail::CoopPorts();
    const std::lock_guard<std::mutex> lock(s.Lock);
    s.Wanted = count > kCoopMaxExtraPorts ? kCoopMaxExtraPorts : count;
    for (uint32_t p = s.Wanted + 1U; p <= kCoopMaxExtraPorts; ++p) {
        const uint32_t joins = s.Ports[p].Joins;
        const uint32_t leaves = s.Ports[p].Leaves + (s.Ports[p].Joined ? 1U : 0U);
        s.Ports[p] = CoopPortInput{};
        s.Ports[p].Joins = joins;
        s.Ports[p].Leaves = leaves;
    }
}

[[nodiscard]] inline uint32_t CoopExtraPorts() noexcept {
    auto& s = detail::CoopPorts();
    const std::lock_guard<std::mutex> lock(s.Lock);
    return s.Wanted;
}

// Port 1..kCoopMaxExtraPorts. Port 0 and anything past the wanted count read
// as not joined.
[[nodiscard]] inline CoopPortInput ReadCoopPort(uint32_t port) noexcept {
    auto& s = detail::CoopPorts();
    const std::lock_guard<std::mutex> lock(s.Lock);
    if (port == 0U || port > kCoopMaxExtraPorts) {
        return {};
    }
    CoopPortInput in = s.Ports[port];
    if (port > s.Wanted) {
        const CoopPortInput counters = in;
        in = CoopPortInput{};
        in.Joins = counters.Joins;
        in.Leaves = counters.Leaves;
    }
    return in;
}

// Input side: the poll publishes each extra port once per poll.
inline void PublishCoopPort(uint32_t port, const CoopPortInput& input) noexcept {
    auto& s = detail::CoopPorts();
    const std::lock_guard<std::mutex> lock(s.Lock);
    if (port == 0U || port > kCoopMaxExtraPorts) {
        return;
    }
    s.Ports[port] = input;
}

// True when any joined, connected extra port is triggering Pause this frame.
[[nodiscard]] inline bool AnyJoinedCoopPortTriggersPause() noexcept {
    const uint32_t wanted = CoopExtraPorts();
    for (uint32_t port = 1U; port <= wanted; ++port) {
        if (CoopPortTriggersPause(ReadCoopPort(port))) {
            return true;
        }
    }
    return false;
}

namespace detail {
inline std::atomic<uint8_t>& ReserveItemRequesterSlot() noexcept {
    static std::atomic<uint8_t> slot{0U};
    return slot;
}
} // namespace detail

// Records which player (1 = P1, 2 = P2, 0 = unset) triggered the course
// reserve-item touch shortcut so title hooks can drop the item onto that player.
inline void SetCoopReserveItemRequester(uint8_t player) noexcept {
    detail::ReserveItemRequesterSlot().store(player, std::memory_order_release);
}
[[nodiscard]] inline uint8_t CoopReserveItemRequester() noexcept {
    return detail::ReserveItemRequesterSlot().load(std::memory_order_acquire);
}

// The circle pad direction bits the HID service sets for a circle pad
// position: nothing inside a radius of 40, then right or left outside 60
// degrees from the vertical and up or down outside 30 degrees from it, so the
// diagonals set two bits.
[[nodiscard]] inline uint32_t CoopCirclePadDirections(int16_t x, int16_t y) noexcept {
    constexpr uint32_t kRight = 1U << 28U;
    constexpr uint32_t kLeft = 1U << 29U;
    constexpr uint32_t kUp = 1U << 30U;
    constexpr uint32_t kDown = 1U << 31U;
    constexpr int32_t kThresholdSquared = 40 * 40;
    constexpr float kTan30 = 0.577350269F;
    constexpr float kTan60 = 1.0F / kTan30;
    const int32_t x32 = x;
    const int32_t y32 = y;
    if (x32 * x32 + y32 * y32 <= kThresholdSquared) {
        return 0U;
    }
    uint32_t bits = 0U;
    const float slope = x == 0 ? 0.0F : static_cast<float>(y32 < 0 ? -y32 : y32) /
                                            static_cast<float>(x32 < 0 ? -x32 : x32);
    if (x != 0 && slope < kTan60) {
        bits |= x > 0 ? kRight : kLeft;
    }
    if (x == 0 || slope > kTan30) {
        bits |= y > 0 ? kUp : kDown;
    }
    return bits;
}

// Who sits on which extra port. Kept apart from SDL so host tests can drive
// it: the input layer turns each controller other than Player 1's into a
// Candidate (its buttons in starboard::coop::Btn layout, unmapped) and asks
// which controller each port reads.
class CoopPortSeats {
  public:
    struct Candidate {
        uint32_t DeviceId = 0U;  // stable while the controller stays paired
        bool Connected = false;
        uint32_t Buttons = 0U;   // starboard::coop::Btn bits
        bool Sideways = false;   // a single Joy-Con held sideways (SL + SR joins)
    };
    struct Seat {
        bool Joined = false;
        bool Connected = false;
        // The join chord is still held: the port reads neutral until it is
        // let go, so the press that joins never reaches the game.
        bool Swallow = false;
        uint32_t DeviceId = 0U;
    };

    // At most this many candidates are looked at per update.
    static constexpr std::size_t kMaxCandidates = 8U;

    void Update(uint32_t extraPorts, std::span<const Candidate> candidates, double now) {
        extraPorts = extraPorts > kCoopMaxExtraPorts ? kCoopMaxExtraPorts : extraPorts;
        if (extraPorts != mPorts) {
            for (uint32_t p = 1U; p <= mPorts; ++p) {
                if (SeatAt(p).Joined) ++mLeaves[p];
            }
            mPorts = extraPorts;
            starboard::coop::AssignerConfig config;
            config.MaxPorts = static_cast<uint8_t>(1U + mPorts);
            config.AutoAssignFirst = true;  // the primary below takes port 0
            mAssigner = starboard::coop::PortAssigner(config);
        }
        if (mPorts == 0U) {
            return;
        }
        // Port 0 of the assigner stands for Player 1 whatever controller the
        // runtime picks for it: a fixed id, always first, always attached,
        // never pressing anything. Player 1's real controller is not a
        // candidate, so it can never take a second port.
        std::array<starboard::coop::DeviceSample, kMaxCandidates + 1U> samples{};
        samples[0].DeviceId = kPrimaryDeviceId;
        samples[0].Connected = true;
        std::size_t n = 1U;
        for (const Candidate& c : candidates) {
            if (n >= samples.size()) break;
            if (c.DeviceId == kPrimaryDeviceId) continue;
            auto& s = samples[n++];
            s.DeviceId = c.DeviceId;
            s.Connected = c.Connected;
            s.Frame.Buttons = (c.Buttons & starboard::coop::Btn::InputMask) |
                              (c.Sideways ? starboard::coop::Btn::Sideways : 0U);
        }
        mAssigner.Update(std::span<const starboard::coop::DeviceSample>(samples.data(), n), now);
        const uint8_t joined = mAssigner.JoinedThisUpdate();
        const uint8_t left = mAssigner.LeftThisUpdate();
        for (uint32_t p = 1U; p <= mPorts; ++p) {
            if ((joined & (1U << p)) != 0U) ++mJoins[p];
            if ((left & (1U << p)) != 0U) ++mLeaves[p];
        }
    }

    [[nodiscard]] Seat SeatAt(uint32_t port) const noexcept {
        if (port == 0U || port > mPorts) {
            return {};
        }
        const auto& slot = mAssigner.SlotAt(static_cast<uint8_t>(port));
        Seat seat;
        seat.Joined = slot.Assigned;
        seat.Connected = slot.Assigned && !slot.Held;
        seat.Swallow = slot.Swallow;
        seat.DeviceId = slot.DeviceId;
        return seat;
    }
    [[nodiscard]] uint32_t JoinsAt(uint32_t port) const noexcept {
        return port <= kCoopMaxExtraPorts ? mJoins[port] : 0U;
    }
    [[nodiscard]] uint32_t LeavesAt(uint32_t port) const noexcept {
        return port <= kCoopMaxExtraPorts ? mLeaves[port] : 0U;
    }
    [[nodiscard]] uint32_t Ports() const noexcept { return mPorts; }

    static constexpr uint32_t kPrimaryDeviceId = 0xFFFFFFFFU;

  private:
    starboard::coop::PortAssigner mAssigner{};
    uint32_t mPorts = 0U;
    std::array<uint32_t, kCoopMaxExtraPorts + 1U> mJoins{};
    std::array<uint32_t, kCoopMaxExtraPorts + 1U> mLeaves{};
};

} // namespace StarboardCtr
