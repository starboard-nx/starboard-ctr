// Starboard co-op primitives.
//
// Title-agnostic building blocks for local and networked co-op:
//   - PortFrame / FrameInputs: neutral per-port input records and wire format
//   - stick helpers (radial deadzone, sideways single-controller rotation)
//   - RemapBits / StickToUnit / DeriveEdges: port input to a title's layout
//   - PortAssigner: controller-to-player assignment with join, leave, reconnect
//   - SlotPatch: checked vtable-slot patch to a synthetic hook PC, and revert
//   - GuestScope: scoped guest-word swaps ("while this call runs for player 2")
//   - GuestCallChain: a short sequence of guest calls run from a synthetic hook
//   - PortRouter: scoped "guest port A means port B" remap for title hooks
//   - SharedCamera: framing several players, off-screen detection, rescue
//   - InputRing / LockstepPeer / packets: delay-based lockstep over a lossy link
//   - Fnv1a64 / DesyncMonitor: state checksums for desync detection
//   - LoopbackLink: deterministic lossy in-process link for tests
//
// Header-only, C++20, standard library only. No platform calls and no game
// knowledge. Guest memory is only touched through a caller-supplied object
// with `bool Read32(uint32_t addr, uint32_t* out)` and
// `bool Write32(uint32_t addr, uint32_t value)` (the shape of the runtime's
// title memory view). Vtables usually sit in pages that are read-only to the
// guest, so SlotPatch writes slot words through
// `bool WriteHostBytes(uint32_t addr, std::span<const uint8_t>)` when the
// view has it (the runtime's does), and through Write32 otherwise.
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace starboard::coop {

inline constexpr uint8_t kMaxPorts = 4;
inline constexpr uint8_t kAllPortsMask = (1U << kMaxPorts) - 1U;

// ---------------------------------------------------------------------------
// Input records
// ---------------------------------------------------------------------------

// Neutral button bits. Face buttons are positional (South = bottom).
namespace Btn {
inline constexpr uint32_t FaceSouth = 1U << 0;
inline constexpr uint32_t FaceEast = 1U << 1;
inline constexpr uint32_t FaceWest = 1U << 2;
inline constexpr uint32_t FaceNorth = 1U << 3;
inline constexpr uint32_t L = 1U << 4;
inline constexpr uint32_t R = 1U << 5;
inline constexpr uint32_t ZL = 1U << 6;
inline constexpr uint32_t ZR = 1U << 7;
inline constexpr uint32_t Plus = 1U << 8;
inline constexpr uint32_t Minus = 1U << 9;
inline constexpr uint32_t StickL = 1U << 10;
inline constexpr uint32_t StickR = 1U << 11;
inline constexpr uint32_t DUp = 1U << 12;
inline constexpr uint32_t DDown = 1U << 13;
inline constexpr uint32_t DLeft = 1U << 14;
inline constexpr uint32_t DRight = 1U << 15;
inline constexpr uint32_t SL = 1U << 16;
inline constexpr uint32_t SR = 1U << 17;
inline constexpr uint32_t InputMask = (1U << 18) - 1U;
inline constexpr uint32_t Connected = 1U << 30;
inline constexpr uint32_t Sideways = 1U << 31;
} // namespace Btn

struct PortFrame {
    uint32_t Buttons = 0;
    int16_t LeftX = 0;
    int16_t LeftY = 0;
    int16_t RightX = 0;
    int16_t RightY = 0;

    friend constexpr bool operator==(const PortFrame&, const PortFrame&) = default;
};

inline constexpr std::size_t kPortFrameWireBytes = 12;

struct FrameInputs {
    uint32_t Frame = 0;
    uint8_t PortMask = 0;
    std::array<PortFrame, kMaxPorts> Port{};

    friend constexpr bool operator==(const FrameInputs&, const FrameInputs&) = default;
};

namespace detail {
inline void PutU16(uint8_t* p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFU);
    p[1] = static_cast<uint8_t>(v >> 8);
}
inline void PutU32(uint8_t* p, uint32_t v) noexcept {
    for (int i = 0; i < 4; ++i) {
        p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFU);
    }
}
inline void PutU64(uint8_t* p, uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) {
        p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFU);
    }
}
inline uint16_t GetU16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0] | (p[1] << 8));
}
inline uint32_t GetU32(const uint8_t* p) noexcept {
    uint32_t v = 0;
    for (int i = 3; i >= 0; --i) {
        v = (v << 8) | p[i];
    }
    return v;
}
inline uint64_t GetU64(const uint8_t* p) noexcept {
    uint64_t v = 0;
    for (int i = 7; i >= 0; --i) {
        v = (v << 8) | p[i];
    }
    return v;
}
inline int16_t ClampS16(float v) noexcept {
    const float c = std::clamp(v, -32767.0F, 32767.0F);
    return static_cast<int16_t>(std::lround(c));
}
} // namespace detail

inline void WritePortFrame(uint8_t* out, const PortFrame& f) noexcept {
    detail::PutU32(out + 0, f.Buttons);
    detail::PutU16(out + 4, static_cast<uint16_t>(f.LeftX));
    detail::PutU16(out + 6, static_cast<uint16_t>(f.LeftY));
    detail::PutU16(out + 8, static_cast<uint16_t>(f.RightX));
    detail::PutU16(out + 10, static_cast<uint16_t>(f.RightY));
}

inline PortFrame ReadPortFrame(const uint8_t* in) noexcept {
    PortFrame f;
    f.Buttons = detail::GetU32(in + 0);
    f.LeftX = static_cast<int16_t>(detail::GetU16(in + 4));
    f.LeftY = static_cast<int16_t>(detail::GetU16(in + 6));
    f.RightX = static_cast<int16_t>(detail::GetU16(in + 8));
    f.RightY = static_cast<int16_t>(detail::GetU16(in + 10));
    return f;
}

// ---------------------------------------------------------------------------
// Stick helpers
// ---------------------------------------------------------------------------

struct Stick {
    int16_t X = 0;
    int16_t Y = 0;
    friend constexpr bool operator==(const Stick&, const Stick&) = default;
};

// Radial deadzone with rescale: inside `inner` -> 0, at or beyond `outer` -> full.
inline Stick ApplyRadialDeadzone(int32_t x, int32_t y, int32_t inner, int32_t outer) noexcept {
    const float fx = static_cast<float>(x);
    const float fy = static_cast<float>(y);
    const float mag = std::sqrt(fx * fx + fy * fy);
    if (mag <= static_cast<float>(inner) || outer <= inner) {
        return {};
    }
    const float clipped = std::min(mag, static_cast<float>(outer));
    const float norm = (clipped - static_cast<float>(inner)) / static_cast<float>(outer - inner);
    const float scale = norm * 32767.0F / mag;
    return {detail::ClampS16(fx * scale), detail::ClampS16(fy * scale)};
}

enum class SidewaysKind : uint8_t { LeftController, RightController };

// One controller half held sideways, rail on top. Rotates the stick into the
// player's frame and remaps the four buttons under the thumb to face bits by
// position. Only needed if the platform does not already do this for the
// chosen hold mode; check on hardware before enabling.
inline PortFrame RotateSideways(const PortFrame& in, SidewaysKind kind) noexcept {
    PortFrame out;
    out.Buttons = in.Buttons & ~(Btn::FaceSouth | Btn::FaceEast | Btn::FaceWest | Btn::FaceNorth |
                                 Btn::DUp | Btn::DDown | Btn::DLeft | Btn::DRight | Btn::L | Btn::R);
    const auto has = [&](uint32_t b) { return (in.Buttons & b) != 0U; };
    const auto clampNeg = [](int16_t v) -> int16_t {
        return v == std::numeric_limits<int16_t>::min() ? int16_t{32767} : static_cast<int16_t>(-v);
    };
    if (kind == SidewaysKind::LeftController) {
        // Turned a quarter turn anticlockwise: old up points left.
        out.LeftX = clampNeg(in.LeftY);
        out.LeftY = in.LeftX;
        if (has(Btn::DUp)) out.Buttons |= Btn::FaceWest;
        if (has(Btn::DRight)) out.Buttons |= Btn::FaceNorth;
        if (has(Btn::DDown)) out.Buttons |= Btn::FaceEast;
        if (has(Btn::DLeft)) out.Buttons |= Btn::FaceSouth;
    } else {
        // Turned a quarter turn clockwise: old up points right.
        out.LeftX = in.LeftY;
        out.LeftY = clampNeg(in.LeftX);
        if (has(Btn::FaceNorth)) out.Buttons |= Btn::FaceEast;
        if (has(Btn::FaceEast)) out.Buttons |= Btn::FaceSouth;
        if (has(Btn::FaceSouth)) out.Buttons |= Btn::FaceWest;
        if (has(Btn::FaceWest)) out.Buttons |= Btn::FaceNorth;
    }
    if (has(Btn::SL)) out.Buttons |= Btn::L;
    if (has(Btn::SR)) out.Buttons |= Btn::R;
    out.Buttons |= Btn::Sideways;
    out.RightX = 0;
    out.RightY = 0;
    return out;
}

// ---------------------------------------------------------------------------
// Translating a port's input into a title's own controller layout
// ---------------------------------------------------------------------------

// One row of a button table: if any bit of `From` is set in the input, every
// bit of `To` is set in the output. Bits that no row names are dropped, so a
// table is also the allow-list of what reaches the game (flags such as
// `Btn::Connected` never leak into guest memory).
struct BitMap {
    uint32_t From = 0;
    uint32_t To = 0;
};

[[nodiscard]] constexpr uint32_t RemapBits(uint32_t in, std::span<const BitMap> table) noexcept {
    uint32_t out = 0U;
    for (const BitMap& row : table) {
        if ((in & row.From) != 0U) {
            out |= row.To;
        }
    }
    return out;
}

// Stick axis as the -1..1 float most 3DS-era controller objects store.
// -32768 is clamped so both directions reach exactly 1.
[[nodiscard]] constexpr float StickToUnit(int16_t v) noexcept {
    const float f = static_cast<float>(v) / 32767.0F;
    return f < -1.0F ? -1.0F : f;
}

// The edges a controller object derives from two successive hold masks. A
// title whose controller computes edges itself (the usual case) does not need
// this at runtime; host tests use it to state what the guest must see.
struct HoldEdges {
    uint32_t Hold = 0;
    uint32_t Trigger = 0;
    uint32_t Release = 0;
};

[[nodiscard]] constexpr HoldEdges DeriveEdges(uint32_t previousHold, uint32_t hold) noexcept {
    return {hold, hold & ~previousHold, previousHold & ~hold};
}

// ---------------------------------------------------------------------------
// PortAssigner
// ---------------------------------------------------------------------------

struct DeviceSample {
    uint32_t DeviceId = 0; // opaque, stable while the controller stays paired
    bool Connected = false;
    PortFrame Frame{};     // already mapped (and rotated if sideways)
};

struct AssignerConfig {
    uint32_t JoinChord = Btn::L | Btn::R;
    uint32_t JoinChordSideways = Btn::SL | Btn::SR;
    uint32_t LeaveButton = Btn::Minus;
    double LeaveHoldSeconds = 1.0;
    double ReconnectGraceSeconds = 10.0;
    uint8_t MaxPorts = kMaxPorts;
    bool AutoAssignFirst = true; // first connected controller becomes port 0
};

class PortAssigner {
  public:
    struct Slot {
        bool Assigned = false;
        bool Held = false;       // assigned but its controller is away
        bool Swallow = false;    // join chord still held: report neutral
        uint32_t DeviceId = 0;
        double HeldSince = 0.0;
        double LeaveSince = -1.0;
    };

    explicit PortAssigner(AssignerConfig config = {}) : mConfig(config) {
        mConfig.MaxPorts = std::clamp<uint8_t>(mConfig.MaxPorts, 1, kMaxPorts);
    }

    void Update(std::span<const DeviceSample> devices, double now) {
        mJoined = 0;
        mLeft = 0;
        for (uint8_t p = 0; p < mConfig.MaxPorts; ++p) {
            UpdateAssigned(p, devices, now);
        }
        for (const DeviceSample& d : devices) {
            const uint32_t before = LastButtons(d.DeviceId);
            RememberButtons(d.DeviceId, d.Connected ? d.Frame.Buttons : 0U);
            if (!d.Connected || PortOfDevice(d.DeviceId) >= 0) {
                continue;
            }
            TryJoin(d, before);
        }
    }

    [[nodiscard]] int PortOfDevice(uint32_t id) const noexcept {
        for (uint8_t p = 0; p < mConfig.MaxPorts; ++p) {
            if (mSlots[p].Assigned && mSlots[p].DeviceId == id) {
                return p;
            }
        }
        return -1;
    }
    [[nodiscard]] const Slot& SlotAt(uint8_t port) const noexcept { return mSlots[port]; }
    [[nodiscard]] const PortFrame& FrameAt(uint8_t port) const noexcept { return mFrames[port]; }
    [[nodiscard]] const std::array<PortFrame, kMaxPorts>& Frames() const noexcept { return mFrames; }
    [[nodiscard]] uint8_t AssignedMask() const noexcept {
        uint8_t m = 0;
        for (uint8_t p = 0; p < mConfig.MaxPorts; ++p) {
            if (mSlots[p].Assigned) m = static_cast<uint8_t>(m | (1U << p));
        }
        return m;
    }
    [[nodiscard]] uint8_t JoinedThisUpdate() const noexcept { return mJoined; }
    [[nodiscard]] uint8_t LeftThisUpdate() const noexcept { return mLeft; }

  private:
    void Unassign(uint8_t p) {
        mSlots[p] = Slot{};
        mFrames[p] = PortFrame{};
        mLeft = static_cast<uint8_t>(mLeft | (1U << p));
    }

    void UpdateAssigned(uint8_t p, std::span<const DeviceSample> devices, double now) {
        Slot& s = mSlots[p];
        if (!s.Assigned) {
            mFrames[p] = PortFrame{};
            return;
        }
        const DeviceSample* dev = nullptr;
        for (const DeviceSample& d : devices) {
            if (d.DeviceId == s.DeviceId && d.Connected) {
                dev = &d;
                break;
            }
        }
        if (dev == nullptr) {
            if (!s.Held) {
                s.Held = true;
                s.HeldSince = now;
            }
            s.LeaveSince = -1.0;
            mFrames[p] = PortFrame{}; // neutral, Connected clear: never stale input
            if (p != 0 && now - s.HeldSince >= mConfig.ReconnectGraceSeconds) {
                Unassign(p);
            }
            return;
        }
        s.Held = false;
        const uint32_t buttons = dev->Frame.Buttons & Btn::InputMask;
        if (s.Swallow) {
            if ((buttons & (mConfig.JoinChord | mConfig.JoinChordSideways)) == 0U) {
                s.Swallow = false;
            } else {
                mFrames[p] = PortFrame{Btn::Connected, 0, 0, 0, 0};
                return;
            }
        }
        if (p != 0 && (buttons & mConfig.LeaveButton) != 0U) {
            if (s.LeaveSince < 0.0) {
                s.LeaveSince = now;
            } else if (now - s.LeaveSince >= mConfig.LeaveHoldSeconds) {
                Unassign(p);
                return;
            }
        } else {
            s.LeaveSince = -1.0;
        }
        mFrames[p] = dev->Frame;
        mFrames[p].Buttons = (dev->Frame.Buttons & (Btn::InputMask | Btn::Sideways)) | Btn::Connected;
    }

    // Buttons each controller held last update, so joining needs a fresh press
    // of the chord: a controller left resting with the chord held never steals a
    // port the moment one frees up.
    [[nodiscard]] uint32_t LastButtons(uint32_t id) const noexcept {
        for (const auto& e : mLast) {
            if (e.Used && e.DeviceId == id) return e.Buttons;
        }
        return 0U;
    }
    void RememberButtons(uint32_t id, uint32_t buttons) noexcept {
        for (auto& e : mLast) {
            if (e.Used && e.DeviceId == id) {
                e.Buttons = buttons;
                e.Stamp = ++mStamp;
                return;
            }
        }
        auto* slot = &mLast[0];
        for (auto& e : mLast) {
            if (!e.Used) {
                slot = &e;
                break;
            }
            if (e.Stamp < slot->Stamp) slot = &e;
        }
        *slot = LastSeen{true, id, buttons, ++mStamp};
    }

    void TryJoin(const DeviceSample& d, uint32_t before) {
        const uint32_t b = d.Frame.Buttons;
        const bool sideways = (b & Btn::Sideways) != 0U;
        const uint32_t chord = sideways ? mConfig.JoinChordSideways : mConfig.JoinChord;
        const bool chordPressed = (b & chord) == chord && (before & chord) != chord;
        int target = -1;
        if (mConfig.AutoAssignFirst && !mSlots[0].Assigned) {
            target = 0;
        } else if (chordPressed) {
            if (mSlots[0].Held) {
                target = 0; // the main player's controller went away: restore port 0 first
            }
            for (uint8_t p = 0; p < mConfig.MaxPorts && target < 0; ++p) {
                if (!mSlots[p].Assigned) target = p;
            }
            for (uint8_t p = 1; p < mConfig.MaxPorts && target < 0; ++p) {
                if (mSlots[p].Held) target = p; // take over a port whose controller left
            }
        }
        if (target < 0) {
            return;
        }
        Slot& s = mSlots[static_cast<uint8_t>(target)];
        s = Slot{};
        s.Assigned = true;
        s.DeviceId = d.DeviceId;
        s.Swallow = target != 0 || (b & chord) == chord;
        mFrames[static_cast<uint8_t>(target)] = PortFrame{Btn::Connected, 0, 0, 0, 0};
        mJoined = static_cast<uint8_t>(mJoined | (1U << target));
    }

    struct LastSeen {
        bool Used = false;
        uint32_t DeviceId = 0;
        uint32_t Buttons = 0;
        uint64_t Stamp = 0;
    };

    AssignerConfig mConfig;
    std::array<Slot, kMaxPorts> mSlots{};
    std::array<PortFrame, kMaxPorts> mFrames{};
    std::array<LastSeen, 8> mLast{};
    uint64_t mStamp = 0;
    uint8_t mJoined = 0;
    uint8_t mLeft = 0;
};

// ---------------------------------------------------------------------------
// PortRouter
// ---------------------------------------------------------------------------

class PortRouter {
  public:
    static constexpr std::size_t kDepth = 8;

    bool Enter(uint64_t scope, uint8_t from, uint8_t to) noexcept {
        if (mDepth >= kDepth) {
            ++mOverflows;
            return false;
        }
        mStack[mDepth++] = Entry{scope, from, to};
        return true;
    }

    bool Exit(uint64_t scope) noexcept {
        for (std::size_t i = mDepth; i > 0; --i) {
            if (mStack[i - 1].Scope == scope) {
                if (i != mDepth) {
                    mUnbalanced += mDepth - i; // inner scopes never exited
                }
                mDepth = i - 1;
                return true;
            }
        }
        ++mStrayExits;
        return false;
    }

    [[nodiscard]] uint8_t Resolve(uint8_t requested) const noexcept {
        for (std::size_t i = mDepth; i > 0; --i) {
            if (mStack[i - 1].From == requested) {
                return mStack[i - 1].To;
            }
        }
        return requested;
    }

    void EndFrame() noexcept {
        mUnbalanced += mDepth;
        mDepth = 0;
    }

    [[nodiscard]] std::size_t Depth() const noexcept { return mDepth; }
    [[nodiscard]] uint64_t Unbalanced() const noexcept { return mUnbalanced; }
    [[nodiscard]] uint64_t StrayExits() const noexcept { return mStrayExits; }
    [[nodiscard]] uint64_t Overflows() const noexcept { return mOverflows; }

  private:
    struct Entry {
        uint64_t Scope = 0;
        uint8_t From = 0;
        uint8_t To = 0;
    };
    std::array<Entry, kDepth> mStack{};
    std::size_t mDepth = 0;
    uint64_t mUnbalanced = 0;
    uint64_t mStrayExits = 0;
    uint64_t mOverflows = 0;
};

// ---------------------------------------------------------------------------
// SlotPatch: point a vtable slot at a synthetic hook PC, but only when the slot
// still holds the word the title expects (wrong build, or a table another
// feature already changed, is left alone).
// ---------------------------------------------------------------------------

struct SlotPatchSpec {
    uint32_t Slot = 0;      // guest address of the vtable entry
    uint32_t Original = 0;  // the function the entry must hold now
    uint32_t Synthetic = 0; // the hook PC to write instead
};

enum class SlotState : uint8_t {
    Unpatched,  // holds Original
    Patched,    // holds Synthetic
    Mismatch,   // holds something else; never written
    Unreadable, // read or write failed
};

template <typename Memory>
SlotState ReadSlotState(Memory& memory, const SlotPatchSpec& spec) noexcept {
    uint32_t word = 0;
    if (!memory.Read32(spec.Slot, &word)) {
        return SlotState::Unreadable;
    }
    if (word == spec.Synthetic) {
        return SlotState::Patched;
    }
    return word == spec.Original ? SlotState::Unpatched : SlotState::Mismatch;
}

// A slot word written the way the host patches read-only guest pages.
template <typename Memory>
bool WriteSlotWord(Memory& memory, uint32_t addr, uint32_t value) noexcept {
    if constexpr (requires(Memory& m, uint32_t a, std::span<const uint8_t> b) {
                      { m.WriteHostBytes(a, b) } -> std::convertible_to<bool>;
                  }) {
        static_assert(std::endian::native == std::endian::little, "guest words are little-endian");
        std::array<uint8_t, 4> bytes{};
        std::memcpy(bytes.data(), &value, sizeof(value));
        return memory.WriteHostBytes(addr, std::span<const uint8_t>(bytes));
    } else {
        return memory.Write32(addr, value);
    }
}

template <typename Memory>
SlotState ApplySlotPatch(Memory& memory, const SlotPatchSpec& spec) noexcept {
    const SlotState now = ReadSlotState(memory, spec);
    if (now != SlotState::Unpatched) {
        return now;
    }
    if (!WriteSlotWord(memory, spec.Slot, spec.Synthetic)) {
        return SlotState::Unreadable;
    }
    return ReadSlotState(memory, spec);
}

template <typename Memory>
SlotState RevertSlotPatch(Memory& memory, const SlotPatchSpec& spec) noexcept {
    const SlotState now = ReadSlotState(memory, spec);
    if (now != SlotState::Patched) {
        return now;
    }
    if (!WriteSlotWord(memory, spec.Slot, spec.Original)) {
        return SlotState::Unreadable;
    }
    return ReadSlotState(memory, spec);
}

// ---------------------------------------------------------------------------
// GuestScope: "while this guest call runs on behalf of X, these guest words
// hold these values". Enter saves and writes, Exit restores in reverse order,
// EndFrame restores whatever a missed Exit left behind. Nested scopes that
// swap the same word restore correctly because frames unwind innermost first.
// A frame EndFrame closes keeps its resume PC: if its call was still running
// after all, its return through the shared post PC still lands where the
// call was going (ExitTop), with the words already back.
// ---------------------------------------------------------------------------

struct WordSwap {
    uint32_t Addr = 0;
    uint32_t Value = 0;
};

class GuestScope {
  public:
    static constexpr std::size_t kDepth = 8;
    static constexpr std::size_t kMaxWords = 8;

    // All or nothing: on any failure no guest word is left changed.
    // resumePc is kept with the frame for hooks that redirect the guest's
    // return address to one shared post PC (see ExitTop).
    template <typename Memory>
    bool Enter(Memory& memory, uint64_t id, std::span<const WordSwap> swaps,
               uint32_t resumePc = 0) noexcept {
        if (mDepth >= kDepth || swaps.size() > kMaxWords) {
            ++mOverflows;
            return false;
        }
        Frame& f = mFrames[mDepth];
        f = Frame{};
        f.Id = id;
        f.ResumePc = resumePc;
        for (std::size_t i = 0; i < swaps.size(); ++i) {
            if (!memory.Read32(swaps[i].Addr, &f.Saved[i])) {
                ++mFaults;
                return false;
            }
            f.Addr[i] = swaps[i].Addr;
        }
        for (std::size_t i = 0; i < swaps.size(); ++i) {
            if (!memory.Write32(swaps[i].Addr, swaps[i].Value)) {
                for (std::size_t j = i; j > 0; --j) {
                    static_cast<void>(memory.Write32(f.Addr[j - 1], f.Saved[j - 1]));
                }
                ++mFaults;
                return false;
            }
            f.Count = static_cast<uint8_t>(i + 1U);
        }
        ++mDepth;
        ++mEntered;
        return true;
    }

    // Restores this scope and any inner scope still open above it.
    template <typename Memory>
    bool Exit(Memory& memory, uint64_t id) noexcept {
        for (std::size_t i = mDepth; i > 0; --i) {
            if (mFrames[i - 1].Id != id) {
                continue;
            }
            mUnbalanced += mDepth - i; // inner scopes that never exited
            while (mDepth >= i) {
                Restore(memory, mFrames[mDepth - 1]);
                --mDepth;
            }
            return true;
        }
        ++mStrayExits;
        return false;
    }

    // For a shared post PC: guest returns are last-in first-out, so the
    // innermost open frame is the one returning. Restores it and returns the
    // PC to resume at (0 when nothing is open).
    template <typename Memory>
    uint32_t ExitTop(Memory& memory) noexcept {
        if (mDepth == 0) {
            if (mOrphans > 0) {
                ++mOrphanReturns;  // closed by EndFrame while its call still ran
                return mOrphanPc[--mOrphans];
            }
            ++mStrayExits;
            return 0;
        }
        const Frame& f = mFrames[mDepth - 1];
        Restore(memory, f);
        --mDepth;
        return f.ResumePc;
    }

    template <typename Memory>
    std::size_t EndFrame(Memory& memory) noexcept {
        const std::size_t open = mDepth;
        for (std::size_t i = 0; i < mDepth; ++i) {  // oldest first: the newest ends on top
            if (mFrames[i].ResumePc == 0) {
                continue;
            }
            if (mOrphans == kDepth) {  // full: drop the oldest
                for (std::size_t j = 1; j < kDepth; ++j) {
                    mOrphanPc[j - 1] = mOrphanPc[j];
                }
                --mOrphans;
            }
            mOrphanPc[mOrphans++] = mFrames[i].ResumePc;
        }
        while (mDepth > 0) {
            Restore(memory, mFrames[mDepth - 1]);
            --mDepth;
        }
        mUnbalanced += open;
        return open;
    }

    [[nodiscard]] bool IsOpen(uint64_t id) const noexcept {
        for (std::size_t i = 0; i < mDepth; ++i) {
            if (mFrames[i].Id == id) {
                return true;
            }
        }
        return false;
    }
    [[nodiscard]] std::size_t Depth() const noexcept { return mDepth; }
    // Whose call the innermost open scope stands for (0 when none is open).
    [[nodiscard]] uint64_t TopId() const noexcept { return mDepth == 0 ? 0U : mFrames[mDepth - 1].Id; }
    [[nodiscard]] uint64_t Entered() const noexcept { return mEntered; }
    [[nodiscard]] uint64_t Unbalanced() const noexcept { return mUnbalanced; }
    [[nodiscard]] uint64_t StrayExits() const noexcept { return mStrayExits; }
    [[nodiscard]] uint64_t Overflows() const noexcept { return mOverflows; }
    [[nodiscard]] uint64_t Faults() const noexcept { return mFaults; }
    [[nodiscard]] std::size_t Orphans() const noexcept { return mOrphans; }
    [[nodiscard]] uint64_t OrphanReturns() const noexcept { return mOrphanReturns; }
    // No guest call outlives a save-state load: forget the closed frames.
    void ClearOrphans() noexcept { mOrphans = 0; }
    // After a load: drop every frame, open or closed, without writing its
    // saved words back. The guest RAM they swapped has been replaced.
    void Forget() noexcept {
        mDepth = 0;
        mOrphans = 0;
    }

  private:
    struct Frame {
        uint64_t Id = 0;
        uint32_t ResumePc = 0;
        uint8_t Count = 0;
        std::array<uint32_t, kMaxWords> Addr{};
        std::array<uint32_t, kMaxWords> Saved{};
    };

    template <typename Memory>
    void Restore(Memory& memory, const Frame& f) noexcept {
        for (std::size_t i = f.Count; i > 0; --i) {
            if (!memory.Write32(f.Addr[i - 1], f.Saved[i - 1])) {
                ++mFaults;
            }
        }
    }

    std::array<Frame, kDepth> mFrames{};
    std::size_t mDepth = 0;
    std::array<uint32_t, kDepth> mOrphanPc{};
    std::size_t mOrphans = 0;
    uint64_t mOrphanReturns = 0;
    uint64_t mEntered = 0;
    uint64_t mUnbalanced = 0;
    uint64_t mStrayExits = 0;
    uint64_t mOverflows = 0;
    uint64_t mFaults = 0;
};

// ---------------------------------------------------------------------------
// GuestCallChain: run a short sequence of guest function calls from inside a
// synthetic hook, then resume the interrupted guest code as if nothing
// happened. Each call sets r0..r3 and lr = a synthetic return PC; when that PC
// is hit the hook reads r0 and either makes the next call or finishes.
//
// Rules it enforces (AAPCS): at most four register arguments, sp 8-byte
// aligned at every call, sp unchanged across each call. r4..r11 are left to
// the callees, which preserve them. Begin can reserve a small scratch area
// on the guest stack (for out-parameters); Finish releases it and restores
// sp, lr and, if asked, the caller's r0..r3 and r12.
// ---------------------------------------------------------------------------

class GuestCallChain {
  public:
    static constexpr uint32_t kMaxScratch = 256;

    // r points at the 16 guest registers. resumePc is where Finish returns to.
    bool Begin(uint32_t* r, uint32_t resumePc, uint32_t scratchBytes) noexcept {
        if (mActive || scratchBytes > kMaxScratch) {
            ++mRefused;
            return false;
        }
        mActive = true;
        mInCall = false;
        for (std::size_t i = 0; i < 4; ++i) {
            mSavedArgs[i] = r[i];
        }
        mSavedR12 = r[12];
        mSavedSp = r[13];
        mSavedLr = r[14];
        mResumePc = resumePc;
        const uint32_t reserve = (scratchBytes + 7U) & ~7U;
        r[13] = (r[13] - reserve) & ~7U;
        mScratch = r[13];
        mCallSp = r[13];
        mResult = 0;
        return true;
    }

    // Returns the PC to branch to (the target). args.size() must be <= 4.
    uint32_t Call(uint32_t* r, uint32_t target, uint32_t returnPc,
                  std::span<const uint32_t> args) noexcept {
        if (!mActive || mInCall || args.size() > 4) {
            ++mMisuse;
            return 0;
        }
        for (std::size_t i = 0; i < args.size(); ++i) {
            r[i] = args[i];
        }
        r[14] = returnPc;
        r[13] = mCallSp;
        mInCall = true;
        ++mCalls;
        return target;
    }

    // At the synthetic return PC: the callee's r0.
    uint32_t Returned(const uint32_t* r) noexcept {
        if (!mActive || !mInCall) {
            ++mMisuse;
            return 0;
        }
        mInCall = false;
        if (r[13] != mCallSp) {
            ++mSpMismatches;
        }
        mResult = r[0];
        return mResult;
    }

    // Returns the PC to resume at. restoreArgs: give the interrupted code its
    // r0..r3 and r12 back (needed when resuming mid-function; a post-hook that
    // returns to the caller of a void function does not care).
    uint32_t Finish(uint32_t* r, bool restoreArgs) noexcept {
        if (!mActive) {
            ++mMisuse;
            return 0;
        }
        if (restoreArgs) {
            for (std::size_t i = 0; i < 4; ++i) {
                r[i] = mSavedArgs[i];
            }
            r[12] = mSavedR12;
        }
        r[13] = mSavedSp;
        r[14] = mSavedLr;
        mActive = false;
        mInCall = false;
        ++mFinished;
        return mResumePc;
    }

    [[nodiscard]] bool Active() const noexcept { return mActive; }
    [[nodiscard]] bool InCall() const noexcept { return mInCall; }
    [[nodiscard]] uint32_t Scratch() const noexcept { return mScratch; }
    [[nodiscard]] uint32_t SavedArg(std::size_t i) const noexcept { return i < 4 ? mSavedArgs[i] : 0U; }
    [[nodiscard]] uint32_t SavedLr() const noexcept { return mSavedLr; }
    [[nodiscard]] uint32_t LastResult() const noexcept { return mResult; }
    [[nodiscard]] uint64_t Calls() const noexcept { return mCalls; }
    [[nodiscard]] uint64_t Finished() const noexcept { return mFinished; }
    [[nodiscard]] uint64_t SpMismatches() const noexcept { return mSpMismatches; }
    [[nodiscard]] uint64_t Refused() const noexcept { return mRefused; }
    [[nodiscard]] uint64_t Misuse() const noexcept { return mMisuse; }

  private:
    bool mActive = false;
    bool mInCall = false;
    std::array<uint32_t, 4> mSavedArgs{};
    uint32_t mSavedR12 = 0;
    uint32_t mSavedSp = 0;
    uint32_t mSavedLr = 0;
    uint32_t mResumePc = 0;
    uint32_t mScratch = 0;
    uint32_t mCallSp = 0;
    uint32_t mResult = 0;
    uint64_t mCalls = 0;
    uint64_t mFinished = 0;
    uint64_t mSpMismatches = 0;
    uint64_t mRefused = 0;
    uint64_t mMisuse = 0;
};

// ---------------------------------------------------------------------------
// Vector math and the look-at matrix
// ---------------------------------------------------------------------------

struct Vec3 {
    float x = 0.0F;
    float y = 0.0F;
    float z = 0.0F;
};
inline Vec3 operator+(Vec3 a, Vec3 b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(Vec3 a, Vec3 b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator*(Vec3 a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline float Dot(Vec3 a, Vec3 b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 Cross(Vec3 a, Vec3 b) noexcept {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float Length(Vec3 a) noexcept { return std::sqrt(Dot(a, a)); }
inline Vec3 Lerp(Vec3 a, Vec3 b, float t) noexcept { return a + (b - a) * t; }
inline std::optional<Vec3> TryNormalize(Vec3 a) noexcept {
    const float len = Length(a);
    if (!(len > 1e-6F) || !std::isfinite(len)) {
        return std::nullopt;
    }
    return a * (1.0F / len);
}
inline Vec3 AnyPerpendicular(Vec3 n) noexcept {
    const Vec3 axis = std::fabs(n.x) < 0.9F ? Vec3{1.0F, 0.0F, 0.0F} : Vec3{0.0F, 1.0F, 0.0F};
    return TryNormalize(Cross(axis, n)).value_or(Vec3{0.0F, 0.0F, 1.0F});
}

// Row-major 3x4 view matrix (camera looks down -Z): rows are right, up, back.
struct Mat34 {
    std::array<float, 12> m{};
};

inline Mat34 BuildLookAt(Vec3 eye, Vec3 target, Vec3 up) noexcept {
    const Vec3 z = TryNormalize(eye - target).value_or(Vec3{0.0F, 0.0F, 1.0F});
    Vec3 x = TryNormalize(Cross(up, z)).value_or(AnyPerpendicular(z));
    const Vec3 y = Cross(z, x);
    x = TryNormalize(x).value_or(Vec3{1.0F, 0.0F, 0.0F});
    return Mat34{{x.x, x.y, x.z, -Dot(x, eye), y.x, y.y, y.z, -Dot(y, eye), z.x, z.y, z.z,
                  -Dot(z, eye)}};
}

inline Vec3 TransformPoint(const Mat34& v, Vec3 p) noexcept {
    const auto& m = v.m;
    return {m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3], m[4] * p.x + m[5] * p.y + m[6] * p.z + m[7],
            m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11]};
}

// ---------------------------------------------------------------------------
// SharedCamera
// ---------------------------------------------------------------------------

struct CameraPose {
    Vec3 Eye{};
    Vec3 Target{};
    Vec3 Up{0.0F, 1.0F, 0.0F};
    float FovY = 0.7F;   // full vertical field of view, radians
    float Aspect = 16.0F / 9.0F;
    float Near = 1.0F;
};

struct CoopTarget {
    Vec3 Position{};
    float Radius = 1.0F;
    bool Active = false;
    float Progress = 0.0F; // larger = further along; picks the leader
};

struct FramingParams {
    float Margin = 0.15F;           // fraction of each half-extent kept free
    float FollowWeight = 0.5F;      // 0 = keep the game's target, 1 = group centre
    float MaxExtraDistance = 30.0F; // furthest the eye may move back
    float ZoomOutTime = 0.25F;      // smoothing time constants, seconds
    float ZoomInTime = 1.0F;
    float TargetTime = 0.35F;
    float OffscreenGraceSeconds = 1.5F;
    float LeashDistance = 40.0F;
    // When true, shift game.Target by (groupCentre - targets[0].Position) instead
    // of pulling directly toward player feet, preserving native camera height/lead
    // and smoothly framing lone active P2 when P1 is bubbled.
    bool PreserveAnchorOffset = false;
};

enum class Rescue : uint8_t { None, Bubble, Warp };

struct FramingResult {
    CameraPose Pose{};
    Mat34 View{};
    float ExtraDistance = 0.0F;
    uint8_t Leader = 0;
    std::array<bool, kMaxPorts> OnScreen{};
    std::array<Rescue, kMaxPorts> RescueFor{};
};

// Is `p` inside the view frustum of `pose`/`view`, keeping `margin` free?
inline bool IsInsideView(const CameraPose& pose, const Mat34& view, Vec3 p, float margin) noexcept {
    const Vec3 v = TransformPoint(view, p);
    const float depth = -v.z;
    if (!(depth > pose.Near)) {
        return false;
    }
    const float tanY = std::tan(pose.FovY * 0.5F) * (1.0F - margin);
    const float tanX = std::tan(pose.FovY * 0.5F) * pose.Aspect * (1.0F - margin);
    return std::fabs(v.x) <= depth * tanX && std::fabs(v.y) <= depth * tanY;
}

// Everything SharedCamera carries from one update to the next. When the camera
// feeds the simulation (stick-relative movement), this belongs in the save
// state next to the guest RAM, or a load would change what happens next.
struct SharedCameraState {
    float Extra = 0.0F;
    Vec3 Offset{};
    std::array<float, kMaxPorts> Offscreen{};
    bool Started = false;
    std::array<uint8_t, 3> Reserved{};  // always zero: no padding, so equal states are equal bytes
    float ExtraVel = 0.0F;
    Vec3 OffsetVel{};
};
static_assert(sizeof(SharedCameraState) == 4U + sizeof(Vec3) + 4U * kMaxPorts + 4U + 4U + sizeof(Vec3), "no padding");

struct CameraJitterStats {
    uint64_t Steps = 0U;
    uint64_t JitterFlips = 0U;  // back-and-forth direction reversals (>3 units)
    uint64_t JumpEvents = 0U;   // single-step eye snaps (>120 units)
    float MaxStepDelta = 0.0F;
};

class SharedCamera {
  public:
    explicit SharedCamera(FramingParams params = {}) : mParams(params) {}

    void Reset() noexcept {
        mExtra = 0.0F;
        mSmoothTarget = {};
        mOffscreen = {};
        mStarted = false;
        mStationaryBlend = 0.0F;
        mExtraVel = 0.0F;
        mTargetVel = {};
        mHasPrevTracking = false;
        mPrevP1 = {};
        mPrevGameTarget = {};
        mHasPrevOutput = false;
        mHasPrevDelta = false;
        mPrevOutputEye = {};
        mPrevEyeDelta = {};
    }

    [[nodiscard]] const CameraJitterStats& JitterStats() const noexcept { return mJitterStats; }
    void ResetJitterStats() noexcept {
        mJitterStats = {};
        mHasPrevOutput = false;
        mHasPrevDelta = false;
        mPrevOutputEye = {};
        mPrevEyeDelta = {};
    }

    [[nodiscard]] SharedCameraState SaveState() const noexcept {
        const uint8_t stationaryByte = static_cast<uint8_t>(
            std::lround(std::clamp(mStationaryBlend, 0.0F, 1.0F) * 255.0F));
        return {mExtra, mSmoothTarget, mOffscreen, mStarted, {stationaryByte, 0U, 0U}, mExtraVel, mTargetVel};
    }
    // False after Reset until the next Update: no smoothing state is held.
    [[nodiscard]] bool Started() const noexcept { return mStarted; }
    void LoadState(const SharedCameraState& s) noexcept {
        mExtra = s.Extra;
        mSmoothTarget = s.Offset;
        mOffscreen = s.Offscreen;
        mStarted = s.Started;
        mStationaryBlend = static_cast<float>(s.Reserved[0]) / 255.0F;
        mExtraVel = s.ExtraVel;
        mTargetVel = s.OffsetVel;
        mHasPrevTracking = false;
        mPrevP1 = {};
        mPrevGameTarget = {};
        mHasPrevOutput = false;
        mHasPrevDelta = false;
        mPrevOutputEye = {};
        mPrevEyeDelta = {};
    }

    // Notify the camera when the underlying anchor player teleports (e.g. P1 popping
    // out of a bubble beside P2). Because mSmoothTarget is smoothed directly in world
    // space, the live camera stays continuous automatically; only shift the motion-
    // tracking baseline so stationary detection does not mistake the teleport for movement.
    void ShiftAnchor(Vec3 anchorDelta) noexcept {
        if (mHasPrevTracking) {
            mPrevP1 = mPrevP1 + anchorDelta;
            mPrevGameTarget = mPrevGameTarget + anchorDelta;
        }
    }

    FramingResult Update(float dt, const CameraPose& game, std::span<const CoopTarget> targets) noexcept {
        FramingResult out;
        const std::size_t n = std::min<std::size_t>(targets.size(), kMaxPorts);

        int leader = -1;
        uint8_t activeCount = 0;
        Vec3 centre{};
        float minY = 0.0F;
        float maxY = 0.0F;
        for (std::size_t i = 0; i < n; ++i) {
            if (!targets[i].Active) continue;
            if (activeCount == 0U) {
                minY = targets[i].Position.y;
                maxY = targets[i].Position.y;
            } else {
                minY = std::min(minY, targets[i].Position.y);
                maxY = std::max(maxY, targets[i].Position.y);
            }
            ++activeCount;
            centre = centre + targets[i].Position;
            if (leader < 0 || targets[i].Progress > targets[static_cast<std::size_t>(leader)].Progress) {
                leader = static_cast<int>(i);
            }
        }
        out.Leader = static_cast<uint8_t>(leader < 0 ? 0 : leader);

        const Vec3 toTarget = game.Target - game.Eye;
        const float gameDist = Length(toTarget);
        const Vec3 viewDir = TryNormalize(toTarget).value_or(Vec3{0.0F, 0.0F, -1.0F});

        // True 50/50 shared framing:
        // When PreserveAnchorOffset is true, wantOffset = (centre - P1) * FollowWeight.
        // When P1 == P2, wantOffset is identically zero (preserving fixed/cube/rail
        // cameras and native look-ahead leads). When P1 and P2 separate, the camera
        // centres smoothly on their midpoint (or on P2 if P1 is bubbled) without
        // false stationary-camera lockouts on normal look-ahead courses.
        const float panWeight = mParams.FollowWeight;
        mStationaryBlend = 0.0F;
        mHasPrevTracking = false;

        float wantExtra = 0.0F;
        Vec3 wantOffset{};
        if (activeCount >= 2) {
            centre = centre * (1.0F / static_cast<float>(activeCount));
            const float verticalSpan = maxY - minY;
            if (verticalSpan > 160.0F) {
                // Upward vertical climb bias: when players separate vertically, favor
                // the higher player (0.65 * maxY + 0.35 * minY above 220 units) so
                // climbing high never drags the camera downward.
                const float tBias = std::clamp((verticalSpan - 160.0F) / 60.0F, 0.0F, 1.0F);
                const float biasedY = maxY * 0.65F + minY * 0.35F;
                centre.y = centre.y + (biasedY - centre.y) * tBias;
            }
            if (mParams.PreserveAnchorOffset && n > 0U) {
                // Exact delta from P1: when P1 == P2, wantOffset is identically zero,
                // 100% preserving fixed/cube/rail cameras and native camera leads.
                wantOffset = (centre - targets[0].Position) * panWeight;
                // Pit-fall Y guard: if P1 plunges far below game.Target.y (SM3DL
                // freezes camera Y at the pit lip while P1 falls), attenuate only
                // upward Y offset so the camera never launches into the sky.
                const float p1PitDrop = game.Target.y - targets[0].Position.y;
                if (p1PitDrop > 250.0F && wantOffset.y > 0.0F) {
                    const float yKeep = 1.0F - std::clamp((p1PitDrop - 250.0F) / 250.0F, 0.0F, 1.0F);
                    wantOffset.y *= yKeep;
                }
            } else {
                wantOffset = (centre - game.Target) * mParams.FollowWeight;
            }
            const Vec3 framedRef = game.Target + wantOffset;
            // Frame horizontal and vertical spread independently against the real
            // frustum slopes (tanX = tanY * Aspect) so 16:9 widescreen never
            // over-zooms or pumps vertically when players walk side by side.
            const Mat34 candView = BuildLookAt(framedRef - viewDir * gameDist, framedRef, game.Up);
            const float tanY = std::max(std::tan(game.FovY * 0.5F) * (1.0F - mParams.Margin), 1e-3F);
            const float tanX = std::max(tanY * std::max(game.Aspect, 0.1F), 1e-3F);
            float neededExtra = 0.0F;
            for (std::size_t i = 0; i < n; ++i) {
                if (!targets[i].Active) continue;
                const Vec3 v = TransformPoint(candView, targets[i].Position);
                const float depth = -v.z;
                const float reqX = (std::fabs(v.x) + targets[i].Radius) / tanX - depth;
                const float reqY = (std::fabs(v.y) + targets[i].Radius) / tanY - depth;
                const float reqNear = (game.Near + targets[i].Radius) - depth;
                neededExtra = std::max({neededExtra, reqX, reqY, reqNear});
            }
            wantExtra = std::clamp(neededExtra, 0.0F, mParams.MaxExtraDistance);
        } else if (activeCount == 1 && mParams.PreserveAnchorOffset && leader > 0 && n > 0U) {
            // Single active non-anchor player (e.g. P1 is bubbled while P2 plays):
            // smoothly centre the shared camera on the sole active player while
            // preserving fixed/stationary camera pan attenuation.
            wantOffset = (targets[static_cast<std::size_t>(leader)].Position - targets[0].Position) * panWeight;
        }

        const Vec3 wantTarget = game.Target + wantOffset;
        const float cutThreshold = std::max(mParams.LeashDistance * 1.5F, gameDist * 1.5F);
        const bool hardCut = mStarted && (Length(wantTarget - mSmoothTarget) > cutThreshold);

        if (!mStarted || !(dt > 0.0F) || hardCut) {
            mExtra = wantExtra;
            mSmoothTarget = wantTarget;
            mExtraVel = 0.0F;
            mTargetVel = {};
            mStarted = true;
        } else {
            const float tz = wantExtra > mExtra ? mParams.ZoomOutTime : mParams.ZoomInTime;
            mExtra = SmoothDamp(mExtra, wantExtra, mExtraVel, tz, dt);
            mSmoothTarget.x = SmoothDamp(mSmoothTarget.x, wantTarget.x, mTargetVel.x, mParams.TargetTime, dt);
            mSmoothTarget.y = SmoothDamp(mSmoothTarget.y, wantTarget.y, mTargetVel.y, mParams.TargetTime, dt);
            mSmoothTarget.z = SmoothDamp(mSmoothTarget.z, wantTarget.z, mTargetVel.z, mParams.TargetTime, dt);
        }

        out.ExtraDistance = mExtra;
        out.Pose = game;
        out.Pose.Target = mSmoothTarget;
        out.Pose.Eye = out.Pose.Target - viewDir * (gameDist + mExtra);
        out.View = BuildLookAt(out.Pose.Eye, out.Pose.Target, out.Pose.Up);

        ++mJitterStats.Steps;
        if (mHasPrevOutput) {
            const Vec3 eyeDelta = out.Pose.Eye - mPrevOutputEye;
            const float dist = Length(eyeDelta);
            if (dist > mJitterStats.MaxStepDelta) {
                mJitterStats.MaxStepDelta = dist;
            }
            if (dist > 120.0F) {
                ++mJitterStats.JumpEvents;
            }
            if (mHasPrevDelta) {
                const float prevDist = Length(mPrevEyeDelta);
                if (dist > 3.0F && prevDist > 3.0F &&
                    Dot(eyeDelta, mPrevEyeDelta) < -0.5F * dist * prevDist) {
                    ++mJitterStats.JitterFlips;
                }
            }
            mPrevEyeDelta = eyeDelta;
            mHasPrevDelta = true;
        }
        mPrevOutputEye = out.Pose.Eye;
        mHasPrevOutput = true;

        for (std::size_t i = 0; i < n; ++i) {
            if (!targets[i].Active) {
                mOffscreen[i] = 0.0F;
                continue;
            }
            out.OnScreen[i] = IsInsideView(out.Pose, out.View, targets[i].Position, mParams.Margin * 0.5F);
            if (static_cast<int>(i) == leader) {
                mOffscreen[i] = 0.0F;
                continue;
            }
            const float apart = Length(targets[i].Position - targets[out.Leader].Position);
            if (apart > mParams.LeashDistance) {
                out.RescueFor[i] = Rescue::Warp;
                mOffscreen[i] = 0.0F;
                continue;
            }
            mOffscreen[i] = out.OnScreen[i] ? 0.0F : mOffscreen[i] + std::max(dt, 0.0F);
            if (mOffscreen[i] >= mParams.OffscreenGraceSeconds) {
                out.RescueFor[i] = Rescue::Bubble;
            }
        }
        return out;
    }

  private:
    // Critically-damped 2nd-order spring (C1 continuous velocity, zero overshoot).
    static float SmoothDamp(float cur, float target, float& vel, float smoothTime, float dt) noexcept {
        if (!(smoothTime > 1e-4F)) {
            vel = 0.0F;
            return target;
        }
        const float omega = 2.0F / smoothTime;
        const float x = omega * dt;
        const float expFactor = 1.0F / (1.0F + x + 0.48F * x * x + 0.235F * x * x * x);
        const float change = cur - target;
        const float temp = (vel + omega * change) * dt;
        vel = (vel - omega * temp) * expFactor;
        return target + (change + temp) * expFactor;
    }

    FramingParams mParams;
    float mExtra = 0.0F;
    Vec3 mSmoothTarget{};
    std::array<float, kMaxPorts> mOffscreen{};
    bool mStarted = false;
    float mStationaryBlend = 0.0F;
    float mExtraVel = 0.0F;
    Vec3 mTargetVel{};
    bool mHasPrevTracking = false;
    Vec3 mPrevP1{};
    Vec3 mPrevGameTarget{};
    CameraJitterStats mJitterStats{};
    bool mHasPrevOutput = false;
    bool mHasPrevDelta = false;
    Vec3 mPrevOutputEye{};
    Vec3 mPrevEyeDelta{};
};

// ---------------------------------------------------------------------------
// Checksums
// ---------------------------------------------------------------------------

class Fnv1a64 {
  public:
    void Bytes(const void* data, std::size_t size) noexcept {
        const auto* p = static_cast<const uint8_t*>(data);
        for (std::size_t i = 0; i < size; ++i) {
            mHash ^= p[i];
            mHash *= 0x100000001B3ULL;
        }
    }
    void U32(uint32_t v) noexcept {
        uint8_t b[4];
        detail::PutU32(b, v);
        Bytes(b, sizeof b);
    }
    void F32(float v) noexcept {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof bits);
        U32(bits);
    }
    [[nodiscard]] uint64_t Value() const noexcept { return mHash; }

  private:
    uint64_t mHash = 0xCBF29CE484222325ULL;
};

class DesyncMonitor {
  public:
    void RecordLocal(uint32_t frame, uint64_t hash) noexcept { Record(frame, hash, true); }
    void RecordRemote(uint32_t frame, uint64_t hash) noexcept { Record(frame, hash, false); }
    [[nodiscard]] bool Desynced() const noexcept { return mFirstBad.has_value(); }
    [[nodiscard]] std::optional<uint32_t> FirstBadFrame() const noexcept { return mFirstBad; }
    [[nodiscard]] uint64_t Compared() const noexcept { return mCompared; }

  private:
    struct Entry {
        uint32_t Frame = 0;
        uint64_t Local = 0;
        uint64_t Remote = 0;
        bool HasLocal = false;
        bool HasRemote = false;
        bool Used = false;
    };
    void Record(uint32_t frame, uint64_t hash, bool local) noexcept {
        Entry* e = nullptr;
        for (Entry& c : mEntries) {
            if (c.Used && c.Frame == frame) e = &c;
        }
        if (e == nullptr) {
            e = &mEntries[mNext];
            mNext = (mNext + 1) % mEntries.size();
            *e = Entry{};
            e->Used = true;
            e->Frame = frame;
        }
        if (local) {
            e->Local = hash;
            e->HasLocal = true;
        } else {
            e->Remote = hash;
            e->HasRemote = true;
        }
        if (e->HasLocal && e->HasRemote) {
            ++mCompared;
            if (e->Local != e->Remote && (!mFirstBad || frame < *mFirstBad)) {
                mFirstBad = frame;
            }
            e->Used = false;
        }
    }
    std::array<Entry, 16> mEntries{};
    std::size_t mNext = 0;
    uint64_t mCompared = 0;
    std::optional<uint32_t> mFirstBad;
};

// ---------------------------------------------------------------------------
// Lockstep input exchange
// ---------------------------------------------------------------------------

// Frame-indexed input store. Holds a window of N frames.
template <std::size_t N>
class InputRing {
  public:
    enum class PutResult : uint8_t { Stored, Duplicate, Conflict, OutOfWindow };

    PutResult Put(uint32_t frame, uint8_t port, const PortFrame& f, uint32_t windowStart) noexcept {
        if (port >= kMaxPorts || frame < windowStart || frame - windowStart >= N) {
            return PutResult::OutOfWindow;
        }
        Slot& s = mSlots[frame % N];
        if (!s.Used || s.Frame != frame) {
            s = Slot{};
            s.Used = true;
            s.Frame = frame;
        }
        const uint8_t bit = static_cast<uint8_t>(1U << port);
        if ((s.Mask & bit) != 0U) {
            return s.Port[port] == f ? PutResult::Duplicate : PutResult::Conflict;
        }
        s.Port[port] = f;
        s.Mask = static_cast<uint8_t>(s.Mask | bit);
        return PutResult::Stored;
    }

    [[nodiscard]] std::optional<FrameInputs> Take(uint32_t frame, uint8_t required) noexcept {
        Slot& s = mSlots[frame % N];
        if (!s.Used || s.Frame != frame || (s.Mask & required) != required) {
            return std::nullopt;
        }
        FrameInputs out;
        out.Frame = frame;
        out.PortMask = required;
        for (uint8_t p = 0; p < kMaxPorts; ++p) {
            if ((required & (1U << p)) != 0U) out.Port[p] = s.Port[p];
        }
        s.Used = false;
        return out;
    }

    [[nodiscard]] std::optional<PortFrame> Peek(uint32_t frame, uint8_t port) const noexcept {
        const Slot& s = mSlots[frame % N];
        if (!s.Used || s.Frame != frame || port >= kMaxPorts || (s.Mask & (1U << port)) == 0U) {
            return std::nullopt;
        }
        return s.Port[port];
    }

  private:
    struct Slot {
        bool Used = false;
        uint32_t Frame = 0;
        uint8_t Mask = 0;
        std::array<PortFrame, kMaxPorts> Port{};
    };
    std::array<Slot, N> mSlots{};
};

inline constexpr uint32_t kPacketMagic = 0x4F434253U; // "SBCO" little-endian
inline constexpr uint16_t kPacketVersion = 1;
inline constexpr std::size_t kPacketHeaderBytes = 24;
inline constexpr std::size_t kPacketChecksumBytes = 12;
inline constexpr uint8_t kMaxFramesPerPacket = 16;
inline constexpr uint16_t kPacketHasChecksum = 1U << 0;

struct PacketHeader {
    uint64_t BuildHash = 0;
    uint8_t PeerId = 0;
    uint8_t PortMask = 0;
    uint8_t FrameCount = 0;
    uint32_t FirstFrame = 0;
    std::optional<std::pair<uint32_t, uint64_t>> Checksum;
};

inline std::size_t PortCount(uint8_t mask) noexcept {
    std::size_t c = 0;
    for (uint8_t p = 0; p < kMaxPorts; ++p) c += (mask >> p) & 1U;
    return c;
}

inline std::size_t PacketSize(uint8_t portMask, uint8_t frames, bool checksum) noexcept {
    return kPacketHeaderBytes + PortCount(portMask) * frames * kPortFrameWireBytes +
           (checksum ? kPacketChecksumBytes : 0U);
}

struct LockstepConfig {
    uint8_t LocalMask = 0b0001;  // ports this console owns
    uint8_t ActiveMask = 0b0011; // ports in the session
    uint32_t InputDelay = 2;     // game frames
    uint8_t Redundancy = 8;      // frames of history in every packet
    uint64_t BuildHash = 0;      // both sides must match
    uint8_t PeerId = 0;
};

class LockstepPeer {
  public:
    static constexpr std::size_t kWindow = 64;

    struct Stats {
        uint64_t PacketsSent = 0;
        uint64_t PacketsAccepted = 0;
        uint64_t PacketsRejected = 0;
        uint64_t FramesStored = 0;
        uint64_t Duplicates = 0;
        uint64_t Conflicts = 0;
        uint64_t OutOfWindow = 0;
        uint64_t Stalls = 0;
    };

    explicit LockstepPeer(LockstepConfig config) : mConfig(config) {
        mConfig.Redundancy = std::clamp<uint8_t>(mConfig.Redundancy, 1, kMaxFramesPerPacket);
        mConfig.InputDelay = std::min<uint32_t>(mConfig.InputDelay, kWindow / 2);
        // Frames before the delay has elapsed are neutral for every port, on
        // every console, so the first real input lands on frame InputDelay.
        for (uint32_t f = 0; f < mConfig.InputDelay; ++f) {
            for (uint8_t p = 0; p < kMaxPorts; ++p) {
                if ((mConfig.ActiveMask & (1U << p)) != 0U) {
                    mRing.Put(f, p, PortFrame{}, 0);
                }
            }
        }
        mSubmitNext = mConfig.InputDelay;
    }

    // Schedules this console's live input for frame NextFrame() + InputDelay.
    // Returns false (input not used) while the session is waiting on a peer.
    bool SubmitLocal(const std::array<PortFrame, kMaxPorts>& live) noexcept {
        if (mSubmitNext > mNext + mConfig.InputDelay) {
            return false;
        }
        mHistory[mSubmitNext % kWindow] = live;
        for (uint8_t p = 0; p < kMaxPorts; ++p) {
            if ((mConfig.LocalMask & mConfig.ActiveMask & (1U << p)) != 0U) {
                mRing.Put(mSubmitNext, p, live[p], mNext);
            }
        }
        ++mSubmitNext;
        return true;
    }

    // Writes a packet with the last `Redundancy` submitted frames. Returns its size.
    std::size_t BuildPacket(std::span<uint8_t> out, std::optional<std::pair<uint32_t, uint64_t>> checksum = {}) noexcept {
        const uint8_t ports = static_cast<uint8_t>(mConfig.LocalMask & mConfig.ActiveMask);
        const uint32_t submitted = mSubmitNext - mConfig.InputDelay; // real frames submitted so far
        const uint8_t count = static_cast<uint8_t>(std::min<uint32_t>(mConfig.Redundancy, submitted));
        const std::size_t size = PacketSize(ports, count, checksum.has_value());
        if (out.size() < size) {
            return 0;
        }
        const uint32_t first = mSubmitNext - count;
        uint8_t* p = out.data();
        detail::PutU32(p + 0, kPacketMagic);
        detail::PutU16(p + 4, kPacketVersion);
        detail::PutU16(p + 6, checksum ? kPacketHasChecksum : uint16_t{0});
        detail::PutU64(p + 8, mConfig.BuildHash);
        p[16] = mConfig.PeerId;
        p[17] = ports;
        p[18] = count;
        p[19] = 0;
        detail::PutU32(p + 20, first);
        std::size_t off = kPacketHeaderBytes;
        for (uint32_t f = first; f < first + count; ++f) {
            for (uint8_t port = 0; port < kMaxPorts; ++port) {
                if ((ports & (1U << port)) == 0U) continue;
                WritePortFrame(p + off, mHistory[f % kWindow][port]);
                off += kPortFrameWireBytes;
            }
        }
        if (checksum) {
            detail::PutU32(p + off, checksum->first);
            detail::PutU64(p + off + 4, checksum->second);
            off += kPacketChecksumBytes;
        }
        ++mStats.PacketsSent;
        return off;
    }

    // Parses and validates a packet header. Does not touch the ring.
    static std::optional<PacketHeader> ParseHeader(std::span<const uint8_t> in) noexcept {
        if (in.size() < kPacketHeaderBytes) return std::nullopt;
        const uint8_t* p = in.data();
        if (detail::GetU32(p) != kPacketMagic || detail::GetU16(p + 4) != kPacketVersion) {
            return std::nullopt;
        }
        PacketHeader h;
        const uint16_t flags = detail::GetU16(p + 6);
        h.BuildHash = detail::GetU64(p + 8);
        h.PeerId = p[16];
        h.PortMask = p[17];
        h.FrameCount = p[18];
        h.FirstFrame = detail::GetU32(p + 20);
        if ((h.PortMask & ~kAllPortsMask) != 0U || h.FrameCount > kMaxFramesPerPacket ||
            (flags & ~kPacketHasChecksum) != 0U) {
            return std::nullopt;
        }
        const bool hasChecksum = (flags & kPacketHasChecksum) != 0U;
        if (in.size() != PacketSize(h.PortMask, h.FrameCount, hasChecksum)) {
            return std::nullopt;
        }
        if (hasChecksum) {
            const std::size_t off = in.size() - kPacketChecksumBytes;
            h.Checksum = std::make_pair(detail::GetU32(p + off), detail::GetU64(p + off + 4));
        }
        return h;
    }

    // Accepts a peer's packet. Returns the header if it was valid for this session.
    std::optional<PacketHeader> Receive(std::span<const uint8_t> in) noexcept {
        auto h = ParseHeader(in);
        if (!h || h->BuildHash != mConfig.BuildHash || h->PeerId == mConfig.PeerId ||
            (h->PortMask & mConfig.LocalMask) != 0U) {
            ++mStats.PacketsRejected;
            return std::nullopt;
        }
        std::size_t off = kPacketHeaderBytes;
        for (uint32_t i = 0; i < h->FrameCount; ++i) {
            const uint32_t frame = h->FirstFrame + i;
            for (uint8_t port = 0; port < kMaxPorts; ++port) {
                if ((h->PortMask & (1U << port)) == 0U) continue;
                const PortFrame f = ReadPortFrame(in.data() + off);
                off += kPortFrameWireBytes;
                if ((mConfig.ActiveMask & (1U << port)) == 0U) continue;
                switch (mRing.Put(frame, port, f, mNext)) {
                case InputRing<kWindow>::PutResult::Stored: ++mStats.FramesStored; break;
                case InputRing<kWindow>::PutResult::Duplicate: ++mStats.Duplicates; break;
                case InputRing<kWindow>::PutResult::Conflict: ++mStats.Conflicts; break;
                case InputRing<kWindow>::PutResult::OutOfWindow: ++mStats.OutOfWindow; break;
                }
            }
        }
        ++mStats.PacketsAccepted;
        return h;
    }

    // Returns the agreed inputs for the next game frame once every active port
    // has arrived, and advances. Returns nothing (a stall) otherwise.
    std::optional<FrameInputs> TryAdvance() noexcept {
        auto f = mRing.Take(mNext, mConfig.ActiveMask);
        if (!f) {
            ++mStats.Stalls;
            return std::nullopt;
        }
        ++mNext;
        return f;
    }

    [[nodiscard]] uint32_t NextFrame() const noexcept { return mNext; }
    // The frame the next SubmitLocal() call will schedule input for.
    [[nodiscard]] uint32_t NextSubmitFrame() const noexcept { return mSubmitNext; }
    [[nodiscard]] const Stats& GetStats() const noexcept { return mStats; }
    [[nodiscard]] const LockstepConfig& Config() const noexcept { return mConfig; }

  private:
    LockstepConfig mConfig;
    InputRing<kWindow> mRing;
    std::array<std::array<PortFrame, kMaxPorts>, kWindow> mHistory{};
    uint32_t mNext = 0;
    uint32_t mSubmitNext = 0;
    Stats mStats;
};

// ---------------------------------------------------------------------------
// LoopbackLink: deterministic lossy transport connecting two endpoints (tests)
// ---------------------------------------------------------------------------

class SplitMix64 {
  public:
    explicit SplitMix64(uint64_t seed) : mState(seed) {}
    uint64_t Next() noexcept {
        uint64_t z = (mState += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double Unit() noexcept { return static_cast<double>(Next() >> 11) * (1.0 / 9007199254740992.0); }

  private:
    uint64_t mState;
};

struct LinkParams {
    double DropRate = 0.0;
    uint32_t LatencyTicks = 2;
    uint32_t JitterTicks = 0;
    uint64_t Seed = 1;
};

class LoopbackLink {
  public:
    explicit LoopbackLink(LinkParams params) : mParams(params), mRng(params.Seed) {}

    void Send(int from, std::span<const uint8_t> bytes) {
        if (mRng.Unit() < mParams.DropRate) {
            ++mDropped;
            return;
        }
        const uint32_t jitter =
            mParams.JitterTicks == 0 ? 0U : static_cast<uint32_t>(mRng.Next() % (mParams.JitterTicks + 1U));
        Packet pkt{mNow + mParams.LatencyTicks + jitter, mSeq++, std::vector<uint8_t>(bytes.begin(), bytes.end())};
        mQueue[from == 0 ? 1 : 0].push_back(std::move(pkt));
    }

    // Delivers everything due for endpoint `to` at the current tick, in arrival order.
    template <typename F>
    void Deliver(int to, F&& sink) {
        auto& q = mQueue[to == 0 ? 0 : 1];
        std::stable_sort(q.begin(), q.end(), [](const Packet& a, const Packet& b) {
            return a.Due != b.Due ? a.Due < b.Due : a.Seq < b.Seq;
        });
        while (!q.empty() && q.front().Due <= mNow) {
            sink(std::span<const uint8_t>(q.front().Bytes));
            q.pop_front();
        }
    }

    void Tick() noexcept { ++mNow; }
    [[nodiscard]] uint64_t Dropped() const noexcept { return mDropped; }

  private:
    struct Packet {
        uint64_t Due = 0;
        uint64_t Seq = 0;
        std::vector<uint8_t> Bytes;
    };
    LinkParams mParams;
    SplitMix64 mRng;
    std::array<std::deque<Packet>, 2> mQueue;
    uint64_t mNow = 0;
    uint64_t mSeq = 0;
    uint64_t mDropped = 0;
};

} // namespace starboard::coop
