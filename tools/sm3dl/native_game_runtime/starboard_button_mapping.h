#pragma once
// Button Mapping for every player.
//
// Player 1's controller goes through the active Button Mapping (the
// NativeControlConfig bindings the Settings menu edits) inside the input
// layer. A title that reads another controller itself (a co-op Player 2 read
// straight from its own Npad slot, for example) asks here for the SAME
// mapping, so every player's buttons mean the same thing.
//
// Domain: a GamepadButton bitmask, bits 0..16 (A, B, X, Y, Back, Guide,
// Start, LeftStick, RightStick, LeftShoulder, RightShoulder, D-pad up, down,
// left, right, LeftTrigger, RightTrigger), the layout
// MapSwitchNpadStyleButtonsToGamepadMask and ControllerTapLatch use; single
// sideways Joy-Cons are already rotated in it. Result: 3DS HID button bits
// (A = 0, B = 1, Select = 2, Start = 3, D-pad right, left, up, down = 4..7,
// R = 8, L = 9, X = 10, Y = 11, ZL = 14, ZR = 15).
//
// The input poll publishes the table whenever the configuration changes;
// before that the canonical table (every button on its own 3DS button) is
// active.
//
// Title-agnostic: no game names, addresses or paths.

#include "sm3dl_native_a32_input.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace StarboardCtr {

inline constexpr unsigned kButtonMappingGamepadBits = 17U;
inline constexpr uint32_t kButtonMappingGamepadMask = (uint32_t{1U} << kButtonMappingGamepadBits) - 1U;

// The 3DS HID button named like GamepadButton bit `bit` (0 for Guide and the
// stick clicks, which have no 3DS button of their own).
[[nodiscard]] constexpr uint32_t CanonicalCtrHidForGamepadBit(unsigned bit) noexcept {
    constexpr std::array<uint32_t, kButtonMappingGamepadBits> kTable{
        1U << 0U,   // A
        1U << 1U,   // B
        1U << 10U,  // X
        1U << 11U,  // Y
        1U << 2U,   // Back (Minus) -> Select
        0U,         // Guide
        1U << 3U,   // Start (Plus)
        0U,         // LeftStick
        0U,         // RightStick
        1U << 9U,   // LeftShoulder -> L
        1U << 8U,   // RightShoulder -> R
        1U << 6U,   // D-pad up
        1U << 7U,   // D-pad down
        1U << 5U,   // D-pad left
        1U << 4U,   // D-pad right
        1U << 14U,  // LeftTrigger -> ZL
        1U << 15U,  // RightTrigger -> ZR
    };
    return bit < kButtonMappingGamepadBits ? kTable[bit] : 0U;
}

// For each GamepadButton bit, the 3DS HID bits it presses.
struct ButtonMappingTable {
    std::array<uint32_t, kButtonMappingGamepadBits> HidByGamepadBit{};

    [[nodiscard]] constexpr uint32_t Map(uint32_t gamepadMask) const noexcept {
        uint32_t hid = 0U;
        gamepadMask &= kButtonMappingGamepadMask;
        for (unsigned bit = 0U; bit < kButtonMappingGamepadBits; ++bit) {
            if ((gamepadMask & (uint32_t{1U} << bit)) != 0U) {
                hid |= HidByGamepadBit[bit];
            }
        }
        return hid;
    }

    // True when GamepadButton bit `bit` no longer presses its own 3DS button
    // (Button Mapping moved it elsewhere or unbound it). Bits without a 3DS
    // button of their own count as rebound once they press anything.
    [[nodiscard]] constexpr bool IsRebound(unsigned bit) const noexcept {
        if (bit >= kButtonMappingGamepadBits) {
            return false;
        }
        const uint32_t own = CanonicalCtrHidForGamepadBit(bit);
        return own == 0U ? HidByGamepadBit[bit] != 0U : (HidByGamepadBit[bit] & own) == 0U;
    }

    // The 3DS buttons whose same-named controller button is held in
    // `gamepadMask` and still presses them: "X is held on its own slot".
    // A title uses this to give a button an extra meaning only when the player
    // did not rebind it.
    [[nodiscard]] constexpr uint32_t OwnSlotHid(uint32_t gamepadMask) const noexcept {
        uint32_t hid = 0U;
        gamepadMask &= kButtonMappingGamepadMask;
        for (unsigned bit = 0U; bit < kButtonMappingGamepadBits; ++bit) {
            if ((gamepadMask & (uint32_t{1U} << bit)) != 0U) {
                hid |= HidByGamepadBit[bit] & CanonicalCtrHidForGamepadBit(bit);
            }
        }
        return hid;
    }
};

[[nodiscard]] constexpr ButtonMappingTable CanonicalButtonMappingTable() noexcept {
    ButtonMappingTable table;
    for (unsigned bit = 0U; bit < kButtonMappingGamepadBits; ++bit) {
        table.HidByGamepadBit[bit] = CanonicalCtrHidForGamepadBit(bit);
    }
    return table;
}

// The table of config.Bindings (controller bindings only, whatever
// config.ControllerEnabled says): every action bound to a controller button
// whose 3DS control is a HID button. Start is left out when includeStart is
// false (Player 1 latches Start on its own path).
[[nodiscard]] inline ButtonMappingTable BuildButtonMappingTable(
    const Sm3dlNativeGame::NativeControlConfig& config, bool includeStart = true) noexcept {
    ButtonMappingTable table;
    for (size_t idx = 0U; idx < Sm3dlNativeGame::kNativeControlActionCount; ++idx) {
        const auto action = static_cast<Sm3dlNativeGame::NativeControlAction>(idx);
        if (!includeStart && action == Sm3dlNativeGame::NativeControlAction::Start) {
            continue;
        }
        const int bit = static_cast<int>(config.Bindings[idx].Gamepad);
        if (bit < 0 || bit >= static_cast<int>(kButtonMappingGamepadBits)) {
            continue;
        }
        ThreeDsRecomp::Input::DigitalControl control{};
        if (!Sm3dlNativeGame::MapNativeControlActionToThreeDsControl(action, &control)) {
            continue;
        }
        const auto route = ThreeDsRecomp::Input::NativeRouteFor(control);
        if (route.Channel == ThreeDsRecomp::Input::NativeChannelKind::StandardHidButton ||
            route.Channel == ThreeDsRecomp::Input::NativeChannelKind::ExtraHidButton) {
            table.HidByGamepadBit[static_cast<unsigned>(bit)] |=
                ThreeDsRecomp::Input::ButtonMask(route.ButtonValue);
        }
    }
    return table;
}

// Player 1's mapping of a GamepadButton mask: 0 while the controller is off.
[[nodiscard]] inline uint32_t MapGamepadMaskThroughBindings(
    uint32_t gamepadMask, const Sm3dlNativeGame::NativeControlConfig& config,
    bool includeStart = false) noexcept {
    if (!config.ControllerEnabled || gamepadMask == 0U) {
        return 0U;
    }
    return BuildButtonMappingTable(config, includeStart).Map(gamepadMask);
}

namespace detail {
struct ActiveButtonMappingShared {
    std::mutex Lock;
    ButtonMappingTable Table = CanonicalButtonMappingTable();
    uint64_t Revision = 0U;
    bool Published = false;
};
inline ActiveButtonMappingShared& ActiveButtonMappingState() noexcept {
    static ActiveButtonMappingShared shared;
    return shared;
}
} // namespace detail

// Input side: the poll publishes the active mapping (Start included).
inline void PublishActiveButtonMapping(const ButtonMappingTable& table, uint64_t revision) noexcept {
    auto& s = detail::ActiveButtonMappingState();
    const std::lock_guard<std::mutex> lock(s.Lock);
    s.Table = table;
    s.Revision = revision;
    s.Published = true;
}
inline void PublishActiveButtonMapping(const Sm3dlNativeGame::NativeControlConfig& config,
                                       uint64_t revision) noexcept {
    PublishActiveButtonMapping(BuildButtonMappingTable(config, /*includeStart=*/true), revision);
}
// Back to the canonical table (tests, shutdown).
inline void ResetActiveButtonMapping() noexcept {
    auto& s = detail::ActiveButtonMappingState();
    const std::lock_guard<std::mutex> lock(s.Lock);
    s.Table = CanonicalButtonMappingTable();
    s.Revision = 0U;
    s.Published = false;
}

// Title side, any thread.
[[nodiscard]] inline ButtonMappingTable ActiveButtonMapping() noexcept {
    auto& s = detail::ActiveButtonMappingState();
    const std::lock_guard<std::mutex> lock(s.Lock);
    return s.Table;
}
[[nodiscard]] inline bool ActiveButtonMappingPublished(uint64_t* revision = nullptr) noexcept {
    auto& s = detail::ActiveButtonMappingState();
    const std::lock_guard<std::mutex> lock(s.Lock);
    if (revision != nullptr) {
        *revision = s.Revision;
    }
    return s.Published;
}
// A raw (rotated) GamepadButton mask through the active Button Mapping, Start
// included: the 3DS HID buttons Player 1 would press with the same buttons.
[[nodiscard]] inline uint32_t MapActiveGamepadMaskToCtrHidButtons(uint32_t rawGamepadMask) noexcept {
    return ActiveButtonMapping().Map(rawGamepadMask);
}
// True when the active Button Mapping moved GamepadButton bit `bit` off its
// own 3DS button.
[[nodiscard]] inline bool IsActiveGamepadButtonRebound(unsigned bit) noexcept {
    return ActiveButtonMapping().IsRebound(bit);
}

} // namespace StarboardCtr
