#pragma once

// Button Mapping profile of a single sideways Joy-Con.
//
// A Joy-Con held sideways on its own has six buttons a player can rebind: its
// four face buttons (already rotated to the canonical A right, B bottom, X
// top, Y left by MapSwitchNpadStyleButtonsToGamepadMask) and the SL / SR rail
// buttons (LeftShoulder / RightShoulder in the GamepadButton mask). Its menu
// button (Minus on a left Joy-Con, Plus on a right one) is always Start and
// its stick click belongs to the Settings shortcut, so neither is listed.
//
// The profile is separate from the full controller's bindings
// (NativeControlConfig, config/button_map): editing one never changes the
// other. Player 1 and a co-op Player 2 that are single sideways Joy-Cons both
// go through it (SingleJoyConControlConfig, or the published table for a
// player a title reads itself); upright controllers keep the full bindings.
//
// Stored as text, one `slot=target` line per button, in its own config file
// (kSingleJoyConMappingFileName), written to a temporary file and renamed.
//
// Title-agnostic: no game names, addresses or paths.

#include "starboard_button_mapping.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <string_view>

namespace StarboardCtr {

inline constexpr const char* kSingleJoyConMappingFileName = "button_map_single_joycon";
inline constexpr size_t kSingleJoyConSlotCount = 6U;

// A physical button of a single sideways Joy-Con (after rotation).
struct SingleJoyConSlotInfo {
    Sm3dlNativeGame::NativeGamepadButton Button;
    const char* Key;    // file key
    const char* Label;  // menu label
};

inline constexpr std::array<SingleJoyConSlotInfo, kSingleJoyConSlotCount> kSingleJoyConSlots{{
    {Sm3dlNativeGame::NativeGamepadButton::A, "a", "A (Right)"},
    {Sm3dlNativeGame::NativeGamepadButton::B, "b", "B (Bottom)"},
    {Sm3dlNativeGame::NativeGamepadButton::X, "x", "X (Top)"},
    {Sm3dlNativeGame::NativeGamepadButton::Y, "y", "Y (Left)"},
    {Sm3dlNativeGame::NativeGamepadButton::LeftShoulder, "sl", "SL"},
    {Sm3dlNativeGame::NativeGamepadButton::RightShoulder, "sr", "SR"},
}};

// A 3DS button a single Joy-Con button can press.
struct SingleJoyConTargetInfo {
    Sm3dlNativeGame::NativeControlAction Action;
    const char* Key;
    const char* Label;
};

inline constexpr size_t kSingleJoyConTargetCount = 9U;
inline constexpr std::array<SingleJoyConTargetInfo, kSingleJoyConTargetCount> kSingleJoyConTargets{{
    {Sm3dlNativeGame::NativeControlAction::A, "a", "A"},
    {Sm3dlNativeGame::NativeControlAction::B, "b", "B"},
    {Sm3dlNativeGame::NativeControlAction::X, "x", "X"},
    {Sm3dlNativeGame::NativeControlAction::Y, "y", "Y"},
    {Sm3dlNativeGame::NativeControlAction::L, "l", "L"},
    {Sm3dlNativeGame::NativeControlAction::R, "r", "R"},
    {Sm3dlNativeGame::NativeControlAction::Zl, "zl", "ZL"},
    {Sm3dlNativeGame::NativeControlAction::Zr, "zr", "ZR"},
    {Sm3dlNativeGame::NativeControlAction::Select, "select", "Select"},
}};

[[nodiscard]] constexpr size_t SingleJoyConTargetIndex(Sm3dlNativeGame::NativeControlAction action) noexcept {
    for (size_t i = 0U; i < kSingleJoyConTargetCount; ++i) {
        if (kSingleJoyConTargets[i].Action == action) return i;
    }
    return kSingleJoyConTargetCount;
}

[[nodiscard]] constexpr bool IsSingleJoyConTarget(Sm3dlNativeGame::NativeControlAction action) noexcept {
    return SingleJoyConTargetIndex(action) < kSingleJoyConTargetCount;
}

[[nodiscard]] constexpr const char* SingleJoyConTargetLabel(Sm3dlNativeGame::NativeControlAction action) noexcept {
    const size_t idx = SingleJoyConTargetIndex(action);
    return idx < kSingleJoyConTargetCount ? kSingleJoyConTargets[idx].Label : "None";
}

// For each slot (kSingleJoyConSlots order), the 3DS button it presses. Every
// target is on one slot at most (rebinding swaps).
struct SingleJoyConMapping {
    std::array<Sm3dlNativeGame::NativeControlAction, kSingleJoyConSlotCount> Targets{
        Sm3dlNativeGame::NativeControlAction::A, Sm3dlNativeGame::NativeControlAction::B,
        Sm3dlNativeGame::NativeControlAction::X, Sm3dlNativeGame::NativeControlAction::Y,
        Sm3dlNativeGame::NativeControlAction::L, Sm3dlNativeGame::NativeControlAction::R,
    };

    [[nodiscard]] friend constexpr bool operator==(const SingleJoyConMapping& a,
                                                   const SingleJoyConMapping& b) noexcept {
        for (size_t i = 0U; i < kSingleJoyConSlotCount; ++i) {
            if (a.Targets[i] != b.Targets[i]) return false;
        }
        return true;
    }
};

[[nodiscard]] constexpr SingleJoyConMapping DefaultSingleJoyConMapping() noexcept { return {}; }

[[nodiscard]] constexpr bool IsSingleJoyConSlotDefault(const SingleJoyConMapping& m, size_t slot) noexcept {
    return slot < kSingleJoyConSlotCount && m.Targets[slot] == DefaultSingleJoyConMapping().Targets[slot];
}

// Puts `target` on `slot`. A slot that already pressed `target` takes the old
// target of `slot`. Returns that slot, or kSingleJoyConSlotCount when nothing
// was swapped (or the request was invalid).
constexpr size_t RebindSingleJoyConSlot(SingleJoyConMapping& m, size_t slot,
                                        Sm3dlNativeGame::NativeControlAction target) noexcept {
    if (slot >= kSingleJoyConSlotCount || !IsSingleJoyConTarget(target)) return kSingleJoyConSlotCount;
    const auto previous = m.Targets[slot];
    if (previous == target) return kSingleJoyConSlotCount;
    size_t swapped = kSingleJoyConSlotCount;
    for (size_t i = 0U; i < kSingleJoyConSlotCount; ++i) {
        if (i != slot && m.Targets[i] == target) {
            m.Targets[i] = previous;
            swapped = i;
            break;
        }
    }
    m.Targets[slot] = target;
    return swapped;
}

// Steps `slot` to the next (dir > 0) or previous target in
// kSingleJoyConTargets order that no other slot presses, so stepping one row
// never moves another row. With more targets than slots a free target always
// exists; the swap result is kept for the caller (kSingleJoyConSlotCount).
constexpr size_t CycleSingleJoyConSlot(SingleJoyConMapping& m, size_t slot, int dir) noexcept {
    if (slot >= kSingleJoyConSlotCount || dir == 0) return kSingleJoyConSlotCount;
    size_t idx = SingleJoyConTargetIndex(m.Targets[slot]);
    if (idx >= kSingleJoyConTargetCount) idx = 0U;
    const auto heldByOther = [&m, slot](Sm3dlNativeGame::NativeControlAction action) noexcept {
        for (size_t i = 0U; i < kSingleJoyConSlotCount; ++i) {
            if (i != slot && m.Targets[i] == action) return true;
        }
        return false;
    };
    for (size_t step = 1U; step < kSingleJoyConTargetCount; ++step) {
        idx = dir > 0 ? (idx + 1U) % kSingleJoyConTargetCount
                      : (idx + kSingleJoyConTargetCount - 1U) % kSingleJoyConTargetCount;
        if (!heldByOther(kSingleJoyConTargets[idx].Action)) {
            return RebindSingleJoyConSlot(m, slot, kSingleJoyConTargets[idx].Action);
        }
    }
    return kSingleJoyConSlotCount;
}

constexpr size_t ResetSingleJoyConSlot(SingleJoyConMapping& m, size_t slot) noexcept {
    if (slot >= kSingleJoyConSlotCount) return kSingleJoyConSlotCount;
    return RebindSingleJoyConSlot(m, slot, DefaultSingleJoyConMapping().Targets[slot]);
}

[[nodiscard]] inline std::string SerializeSingleJoyConMapping(const SingleJoyConMapping& m) {
    std::string out;
    for (size_t i = 0U; i < kSingleJoyConSlotCount; ++i) {
        const size_t t = SingleJoyConTargetIndex(m.Targets[i]);
        out += kSingleJoyConSlots[i].Key;
        out += '=';
        out += t < kSingleJoyConTargetCount ? kSingleJoyConTargets[t].Key : "a";
        out += '\n';
    }
    return out;
}

// Parses `slot=target` lines over the defaults (blank lines and `#` comments
// are skipped; each valid line is applied like a rebind, so the result never
// has one target on two slots). Returns false when a line was not understood
// (the valid lines still apply).
[[nodiscard]] inline bool ParseSingleJoyConMapping(std::string_view text, SingleJoyConMapping& out) noexcept {
    const auto trim = [](std::string_view s) noexcept {
        while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r')) s.remove_prefix(1U);
        while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) s.remove_suffix(1U);
        return s;
    };
    SingleJoyConMapping m = DefaultSingleJoyConMapping();
    bool ok = true;
    while (!text.empty()) {
        const size_t nl = text.find('\n');
        std::string_view line = trim(text.substr(0U, nl));
        text = nl == std::string_view::npos ? std::string_view{} : text.substr(nl + 1U);
        if (line.empty() || line.front() == '#') continue;
        const size_t eq = line.find('=');
        if (eq == std::string_view::npos) {
            ok = false;
            continue;
        }
        const std::string_view key = trim(line.substr(0U, eq));
        const std::string_view value = trim(line.substr(eq + 1U));
        size_t slot = kSingleJoyConSlotCount;
        for (size_t i = 0U; i < kSingleJoyConSlotCount; ++i) {
            if (key == kSingleJoyConSlots[i].Key) slot = i;
        }
        size_t target = kSingleJoyConTargetCount;
        for (size_t i = 0U; i < kSingleJoyConTargetCount; ++i) {
            if (value == kSingleJoyConTargets[i].Key) target = i;
        }
        if (slot >= kSingleJoyConSlotCount || target >= kSingleJoyConTargetCount) {
            ok = false;
            continue;
        }
        (void)RebindSingleJoyConSlot(m, slot, kSingleJoyConTargets[target].Action);
    }
    out = m;
    return ok;
}

// Reads the profile file. A missing or unreadable file leaves the defaults
// in `out` and returns false.
[[nodiscard]] inline bool LoadSingleJoyConMappingFile(const std::string& path, SingleJoyConMapping& out) {
    out = DefaultSingleJoyConMapping();
    if (path.empty()) return false;
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    std::string text;
    std::array<char, 256> buf{};
    size_t n = 0U;
    while ((n = std::fread(buf.data(), 1U, buf.size(), f)) > 0U && text.size() < 4096U) {
        text.append(buf.data(), n);
    }
    std::fclose(f);
    return ParseSingleJoyConMapping(text, out);
}

// Writes the profile to `path + ".tmp"` and renames it over `path`. Horizon's
// file system refuses a rename over an existing file, so the old file is
// removed and the rename retried in that case.
[[nodiscard]] inline bool SaveSingleJoyConMappingFile(const std::string& path, const SingleJoyConMapping& m,
                                                      std::string* err = nullptr) {
    if (path.empty()) {
        if (err != nullptr) *err = "no config path";
        return false;
    }
    const std::string tmp = path + ".tmp";
    const std::string text = SerializeSingleJoyConMapping(m);
    std::FILE* f = std::fopen(tmp.c_str(), "wb");
    if (f == nullptr) {
        if (err != nullptr) *err = "cannot create " + tmp;
        return false;
    }
    const bool wrote = std::fwrite(text.data(), 1U, text.size(), f) == text.size();
    const bool flushed = std::fflush(f) == 0;
    const bool closed = std::fclose(f) == 0;
    if (!wrote || !flushed || !closed) {
        (void)std::remove(tmp.c_str());
        if (err != nullptr) *err = "cannot write " + tmp;
        return false;
    }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        (void)std::remove(path.c_str());
        if (std::rename(tmp.c_str(), path.c_str()) != 0) {
            (void)std::remove(tmp.c_str());
            if (err != nullptr) *err = "cannot rename " + tmp;
            return false;
        }
    }
    return true;
}

// The controller bindings a single sideways Joy-Con plays with: `base` with
// every gamepad binding such a Joy-Con could press replaced by the profile.
// Profile targets lose their full-controller gamepad button, Start stays on
// the Joy-Con's menu button, and any other action bound to one of its buttons
// (or its stick click) is unbound, so no full-controller rebind leaks in.
// Keyboard and mouse bindings are kept.
[[nodiscard]] inline Sm3dlNativeGame::NativeControlConfig SingleJoyConControlConfig(
    const Sm3dlNativeGame::NativeControlConfig& base, const SingleJoyConMapping& m) {
    using GB = Sm3dlNativeGame::NativeGamepadButton;
    using Action = Sm3dlNativeGame::NativeControlAction;
    const auto producible = [](GB b) noexcept {
        return b == GB::A || b == GB::B || b == GB::X || b == GB::Y || b == GB::Start ||
               b == GB::LeftStick || b == GB::LeftShoulder || b == GB::RightShoulder;
    };
    Sm3dlNativeGame::NativeControlConfig cfg = base;
    for (size_t idx = 0U; idx < Sm3dlNativeGame::kNativeControlActionCount; ++idx) {
        const auto action = static_cast<Action>(idx);
        auto& binding = cfg.Bindings[idx].Gamepad;
        if (action == Action::Start) {
            binding = GB::Start;
        } else if (IsSingleJoyConTarget(action) || producible(binding)) {
            binding = GB::None;
        }
    }
    for (size_t slot = 0U; slot < kSingleJoyConSlotCount; ++slot) {
        const auto action = m.Targets[slot];
        if (!IsSingleJoyConTarget(action)) continue;
        cfg.Bindings[static_cast<size_t>(action)].Gamepad = kSingleJoyConSlots[slot].Button;
    }
    return cfg;
}

// The GamepadButton -> 3DS HID table of a single sideways Joy-Con (Start
// included); equal to BuildButtonMappingTable(SingleJoyConControlConfig(..))
// for every mask such a Joy-Con produces. Header-only constexpr so standalone
// title host test targets can query the active single Joy-Con table without
// linking three_ds_input.cpp or sm3dl_native_control_config.cpp.
[[nodiscard]] constexpr uint32_t SingleJoyConTargetCtrHidMask(
    Sm3dlNativeGame::NativeControlAction action) noexcept {
    switch (action) {
        case Sm3dlNativeGame::NativeControlAction::A:      return uint32_t{1U} << 0U;
        case Sm3dlNativeGame::NativeControlAction::B:      return uint32_t{1U} << 1U;
        case Sm3dlNativeGame::NativeControlAction::Select: return uint32_t{1U} << 2U;
        case Sm3dlNativeGame::NativeControlAction::Start:  return uint32_t{1U} << 3U;
        case Sm3dlNativeGame::NativeControlAction::R:      return uint32_t{1U} << 8U;
        case Sm3dlNativeGame::NativeControlAction::L:      return uint32_t{1U} << 9U;
        case Sm3dlNativeGame::NativeControlAction::X:      return uint32_t{1U} << 10U;
        case Sm3dlNativeGame::NativeControlAction::Y:      return uint32_t{1U} << 11U;
        case Sm3dlNativeGame::NativeControlAction::Zl:     return uint32_t{1U} << 14U;
        case Sm3dlNativeGame::NativeControlAction::Zr:     return uint32_t{1U} << 15U;
        default:                                           return 0U;
    }
}

[[nodiscard]] constexpr ButtonMappingTable BuildSingleJoyConButtonMappingTable(const SingleJoyConMapping& m) noexcept {
    ButtonMappingTable table;
    table.HidByGamepadBit[static_cast<unsigned>(Sm3dlNativeGame::NativeGamepadButton::Start)] =
        SingleJoyConTargetCtrHidMask(Sm3dlNativeGame::NativeControlAction::Start);
    for (size_t slot = 0U; slot < kSingleJoyConSlotCount; ++slot) {
        if (!IsSingleJoyConTarget(m.Targets[slot])) continue;
        table.HidByGamepadBit[static_cast<unsigned>(kSingleJoyConSlots[slot].Button)] |=
            SingleJoyConTargetCtrHidMask(m.Targets[slot]);
    }
    return table;
}

namespace detail {
struct ActiveSingleJoyConShared {
    std::mutex Lock;
    SingleJoyConMapping Mapping{};
    ButtonMappingTable Table = BuildSingleJoyConButtonMappingTable(SingleJoyConMapping{});
    std::atomic<uint64_t> Revision{0U};
};

inline ActiveSingleJoyConShared& ActiveSingleJoyConState() noexcept {
    static ActiveSingleJoyConShared shared;
    return shared;
}

inline std::atomic<uint32_t>& SingleSidewaysJoyConSeats() noexcept {
    static std::atomic<uint32_t> seats{0U};
    return seats;
}
} // namespace detail

// Menu side: the profile every single sideways Joy-Con uses from now on.
inline void SetActiveSingleJoyConMapping(const SingleJoyConMapping& m) noexcept {
    auto& s = detail::ActiveSingleJoyConState();
    const std::lock_guard<std::mutex> lock(s.Lock);
    s.Mapping = m;
    s.Table = BuildSingleJoyConButtonMappingTable(m);
    s.Revision.fetch_add(1U, std::memory_order_acq_rel);
}

inline void ResetActiveSingleJoyConMapping() noexcept { SetActiveSingleJoyConMapping(DefaultSingleJoyConMapping()); }

[[nodiscard]] inline SingleJoyConMapping ActiveSingleJoyConMapping() noexcept {
    auto& s = detail::ActiveSingleJoyConState();
    const std::lock_guard<std::mutex> lock(s.Lock);
    return s.Mapping;
}

// Changes with every SetActiveSingleJoyConMapping (cheap: no lock).
[[nodiscard]] inline uint64_t ActiveSingleJoyConMappingRevision() noexcept {
    return detail::ActiveSingleJoyConState().Revision.load(std::memory_order_acquire);
}

[[nodiscard]] inline ButtonMappingTable ActiveSingleJoyConButtonMapping() noexcept {
    auto& s = detail::ActiveSingleJoyConState();
    const std::lock_guard<std::mutex> lock(s.Lock);
    return s.Table;
}

// A rotated GamepadButton mask through the mapping of its controller kind:
// the single Joy-Con profile for a single sideways Joy-Con, the full Button
// Mapping otherwise (Start included in both).
[[nodiscard]] inline uint32_t MapActiveGamepadMaskToCtrHidButtons(uint32_t rawGamepadMask,
                                                                  bool singleSidewaysJoyCon) noexcept {
    return singleSidewaysJoyCon ? ActiveSingleJoyConButtonMapping().Map(rawGamepadMask)
                                : ActiveButtonMapping().Map(rawGamepadMask);
}

// Input side: which of Player 1 (bit 0) and Player 2 (bit 1) are single
// sideways Joy-Cons right now. The Settings menu opens the single Joy-Con
// Button Mapping while any is.
inline void SetSingleSidewaysJoyConSeats(bool player1, bool player2) noexcept {
    detail::SingleSidewaysJoyConSeats().store((player1 ? 1U : 0U) | (player2 ? 2U : 0U),
                                              std::memory_order_release);
}

[[nodiscard]] inline bool IsSingleSidewaysJoyConActive() noexcept {
    return detail::SingleSidewaysJoyConSeats().load(std::memory_order_acquire) != 0U;
}

} // namespace StarboardCtr
