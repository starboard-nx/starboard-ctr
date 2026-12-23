// Host tests for starboard_coop.h. No framework: returns non-zero on failure.
#include "starboard_coop.h"

#include <array>
#include <bit>
#include <cstdio>
#include <cstring>
#include <string_view>
#include <vector>

using namespace starboard::coop;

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

bool Near(float a, float b, float eps = 1e-4F) { return std::fabs(a - b) <= eps; }
bool Near(Vec3 a, Vec3 b, float eps = 1e-4F) {
    return Near(a.x, b.x, eps) && Near(a.y, b.y, eps) && Near(a.z, b.z, eps);
}

PortFrame Btns(uint32_t b) { return PortFrame{b, 0, 0, 0, 0}; }

// ------------------------------------------------------- input translation
// A made-up two-stage layout: neutral bits -> a platform-style bit order ->
// a title-style internal order, the shape of "bindings then the game's own
// sample table". Composing the stages must equal one direct table.
void TestInputTranslation() {
    constexpr BitMap kToPlatform[] = {
        {Btn::FaceEast, 1U << 0},  {Btn::FaceSouth, 1U << 1}, {Btn::Minus, 1U << 2},
        {Btn::Plus, 1U << 3},      {Btn::DRight, 1U << 4},    {Btn::DLeft, 1U << 5},
        {Btn::DUp, 1U << 6},       {Btn::DDown, 1U << 7},     {Btn::R | Btn::ZR, 1U << 8},
        {Btn::L | Btn::ZL, 1U << 9}, {Btn::FaceNorth, 1U << 10}, {Btn::FaceWest, 1U << 11},
    };
    constexpr BitMap kToTitle[] = {
        {1U << 0, 0x1U},     {1U << 1, 0x2U},     {1U << 10, 0x8U},    {1U << 11, 0x10U},
        {1U << 3, 0x800U},   {1U << 2, 0x1000U},  {1U << 9, 0x2000U},  {1U << 8, 0x4000U},
        {1U << 6, 0x10000U}, {1U << 7, 0x20000U}, {1U << 5, 0x40000U}, {1U << 4, 0x80000U},
    };
    constexpr BitMap kDirect[] = {
        {Btn::FaceEast, 0x1U},   {Btn::FaceSouth, 0x2U},     {Btn::FaceNorth, 0x8U},
        {Btn::FaceWest, 0x10U},  {Btn::Plus, 0x800U},        {Btn::Minus, 0x1000U},
        {Btn::L | Btn::ZL, 0x2000U}, {Btn::R | Btn::ZR, 0x4000U}, {Btn::DUp, 0x10000U},
        {Btn::DDown, 0x20000U},  {Btn::DLeft, 0x40000U},     {Btn::DRight, 0x80000U},
    };
    static_assert(RemapBits(Btn::FaceEast | Btn::DUp, kDirect) == (0x1U | 0x10000U));

    // Exhaustive over every neutral input mask, with both flags set.
    uint32_t mismatches = 0;
    uint32_t leaks = 0;
    for (uint32_t in = 0; in <= Btn::InputMask; ++in) {
        const uint32_t withFlags = in | Btn::Connected | Btn::Sideways;
        const uint32_t twoStage = RemapBits(RemapBits(withFlags, kToPlatform), kToTitle);
        if (twoStage != RemapBits(withFlags, kDirect)) ++mismatches;
        if ((twoStage & ~0xF781BU) != 0U) ++leaks;  // only the twelve title bits may appear
    }
    CHECK(mismatches == 0);
    CHECK(leaks == 0);
    CHECK(RemapBits(Btn::StickL | Btn::SL | Btn::SR | Btn::Connected, kDirect) == 0U);
    CHECK(RemapBits(Btn::ZL, kDirect) == 0x2000U);
    CHECK(RemapBits(Btn::L | Btn::ZL, kDirect) == 0x2000U);

    CHECK(StickToUnit(0) == 0.0F);
    CHECK(StickToUnit(32767) == 1.0F);
    CHECK(StickToUnit(-32767) == -1.0F);
    CHECK(StickToUnit(-32768) == -1.0F);
    CHECK(Near(StickToUnit(16384), 0.50002F));

    // A one-frame tap gives exactly one trigger and one release, a hold none.
    constexpr uint32_t holds[] = {0x0U, 0x1U, 0x0U, 0x3U, 0x3U, 0x2U, 0x0U};
    uint32_t prev = 0;
    uint32_t triggers = 0;
    uint32_t releases = 0;
    for (const uint32_t h : holds) {
        const HoldEdges e = DeriveEdges(prev, h);
        CHECK(e.Hold == h);
        CHECK((e.Trigger & e.Release) == 0U);
        triggers += static_cast<uint32_t>(std::popcount(e.Trigger));
        releases += static_cast<uint32_t>(std::popcount(e.Release));
        prev = h;
    }
    CHECK(triggers == 3);  // bit 0 twice, bit 1 once
    CHECK(releases == 3);
}

// ---------------------------------------------------------------- PortFrame
void TestWireRoundTrip() {
    SplitMix64 rng(42);
    for (int i = 0; i < 1000; ++i) {
        PortFrame f;
        f.Buttons = static_cast<uint32_t>(rng.Next());
        f.LeftX = static_cast<int16_t>(rng.Next());
        f.LeftY = static_cast<int16_t>(rng.Next());
        f.RightX = static_cast<int16_t>(rng.Next());
        f.RightY = static_cast<int16_t>(rng.Next());
        uint8_t buf[kPortFrameWireBytes];
        WritePortFrame(buf, f);
        CHECK(ReadPortFrame(buf) == f);
    }
    PortFrame extreme{0xFFFFFFFFU, -32768, 32767, -1, 0};
    uint8_t buf[kPortFrameWireBytes];
    WritePortFrame(buf, extreme);
    CHECK(ReadPortFrame(buf) == extreme);
    CHECK(buf[0] == 0xFF && buf[4] == 0x00 && buf[5] == 0x80); // little-endian
}

// ---------------------------------------------------------------- sticks
void TestDeadzone() {
    CHECK((ApplyRadialDeadzone(0, 0, 2000, 30000) == Stick{}));
    CHECK((ApplyRadialDeadzone(1999, 0, 2000, 30000) == Stick{}));
    CHECK(ApplyRadialDeadzone(30000, 0, 2000, 30000).X == 32767);
    CHECK(ApplyRadialDeadzone(32767, 0, 2000, 30000).X == 32767);
    CHECK(ApplyRadialDeadzone(-32768, 0, 2000, 30000).X == -32767);
    const Stick d = ApplyRadialDeadzone(15000, 15000, 2000, 30000);
    CHECK(d.X == d.Y && d.X > 0);
    const Stick half = ApplyRadialDeadzone(16000, 0, 2000, 30000);
    CHECK(half.X > 16000 && half.X < 16500); // rescaled: (16000-2000)/28000 = 0.5
}

void TestSideways() {
    const PortFrame up{0, 0, 32767, 0, 0};
    const PortFrame l = RotateSideways(up, SidewaysKind::LeftController);
    CHECK(l.LeftX == -32767 && l.LeftY == 0);
    const PortFrame r = RotateSideways(up, SidewaysKind::RightController);
    CHECK(r.LeftX == 32767 && r.LeftY == 0);
    const PortFrame right{0, 32767, 0, 0, 0};
    CHECK(RotateSideways(right, SidewaysKind::LeftController).LeftY == 32767);
    CHECK(RotateSideways(right, SidewaysKind::RightController).LeftY == -32767);
    const PortFrame minStick{0, -32768, -32768, 0, 0};
    CHECK(RotateSideways(minStick, SidewaysKind::LeftController).LeftX == 32767);

    CHECK((RotateSideways(Btns(Btn::DLeft), SidewaysKind::LeftController).Buttons & Btn::FaceSouth) != 0U);
    CHECK((RotateSideways(Btns(Btn::DUp), SidewaysKind::LeftController).Buttons & Btn::FaceWest) != 0U);
    CHECK((RotateSideways(Btns(Btn::DRight), SidewaysKind::LeftController).Buttons & Btn::FaceNorth) != 0U);
    CHECK((RotateSideways(Btns(Btn::DDown), SidewaysKind::LeftController).Buttons & Btn::FaceEast) != 0U);
    CHECK((RotateSideways(Btns(Btn::FaceEast), SidewaysKind::RightController).Buttons & Btn::FaceSouth) != 0U);
    CHECK((RotateSideways(Btns(Btn::FaceNorth), SidewaysKind::RightController).Buttons & Btn::FaceEast) != 0U);
    const PortFrame slsr = RotateSideways(Btns(Btn::SL | Btn::SR), SidewaysKind::RightController);
    CHECK((slsr.Buttons & (Btn::L | Btn::R)) == (Btn::L | Btn::R));
    CHECK((slsr.Buttons & Btn::Sideways) != 0U);
    // No stray D-pad bits survive the remap.
    CHECK((RotateSideways(Btns(Btn::DUp), SidewaysKind::LeftController).Buttons & Btn::DUp) == 0U);
}

// ---------------------------------------------------------------- assigner
void TestAssigner() {
    PortAssigner a;
    std::vector<DeviceSample> dev;
    dev.push_back({10, true, Btns(0)});
    dev.push_back({20, true, Btns(0)});

    a.Update(dev, 0.0);
    CHECK(a.PortOfDevice(10) == 0);
    CHECK(a.PortOfDevice(20) == -1);
    CHECK(a.JoinedThisUpdate() == 0b0001);
    CHECK((a.FrameAt(0).Buttons & Btn::Connected) != 0U);

    // Second controller joins with the chord; the chord itself is swallowed.
    dev[1].Frame = Btns(Btn::L | Btn::R | Btn::FaceEast);
    a.Update(dev, 0.1);
    CHECK(a.PortOfDevice(20) == 1);
    CHECK(a.JoinedThisUpdate() == 0b0010);
    CHECK(a.FrameAt(1).Buttons == Btn::Connected);
    a.Update(dev, 0.2);
    CHECK(a.FrameAt(1).Buttons == Btn::Connected);
    dev[1].Frame = Btns(Btn::FaceEast);
    a.Update(dev, 0.3);
    CHECK(a.FrameAt(1).Buttons == (Btn::FaceEast | Btn::Connected));

    // Disconnect, then reconnect within the grace period: same port.
    dev[1].Connected = false;
    a.Update(dev, 1.0);
    CHECK(a.SlotAt(1).Held && a.SlotAt(1).Assigned);
    CHECK(a.FrameAt(1).Buttons == 0U); // neutral and not connected
    dev[1].Connected = true;
    dev[1].Frame = Btns(0);
    a.Update(dev, 5.0);
    CHECK(a.PortOfDevice(20) == 1 && !a.SlotAt(1).Held);

    // Disconnect past the grace period: port freed.
    dev[1].Connected = false;
    a.Update(dev, 6.0);
    a.Update(dev, 15.9);
    CHECK(a.SlotAt(1).Assigned);
    a.Update(dev, 16.1);
    CHECK(!a.SlotAt(1).Assigned);
    CHECK(a.LeftThisUpdate() == 0b0010);

    // A new controller takes the lowest free port, and can leave by holding Minus.
    dev.push_back({30, true, Btns(Btn::L | Btn::R)});
    a.Update(dev, 20.0);
    CHECK(a.PortOfDevice(30) == 1);
    dev[2].Frame = Btns(Btn::Minus);
    a.Update(dev, 20.1);
    a.Update(dev, 20.6);
    CHECK(a.PortOfDevice(30) == 1);
    a.Update(dev, 21.2);
    CHECK(a.PortOfDevice(30) == -1);

    // Port 0 cannot leave by holding Minus.
    dev[0].Frame = Btns(Btn::Minus);
    a.Update(dev, 30.0);
    a.Update(dev, 33.0);
    CHECK(a.PortOfDevice(10) == 0);
    dev[0].Frame = Btns(0);

    // Sideways controllers use SL + SR.
    dev[2].Frame = Btns(Btn::SL | Btn::SR | Btn::Sideways);
    a.Update(dev, 40.0);
    CHECK(a.PortOfDevice(30) == 1);
    CHECK((a.FrameAt(1).Buttons & Btn::L) == 0U); // swallowed

    // Fill all four ports, then a fifth controller cannot join.
    dev.push_back({40, true, Btns(Btn::L | Btn::R)});
    dev.push_back({50, true, Btns(Btn::L | Btn::R)});
    dev.push_back({60, true, Btns(Btn::L | Btn::R)});
    a.Update(dev, 41.0);
    CHECK(a.AssignedMask() == 0b1111);
    CHECK(a.PortOfDevice(60) == -1);

    // If the main player's controller goes away, a fresh chord press restores
    // port 0 first. A controller that just keeps holding the chord does not.
    dev[0].Connected = false;
    a.Update(dev, 50.0);
    CHECK(a.SlotAt(0).Held);
    a.Update(dev, 50.1); // device 60 is still holding the chord from before
    CHECK(a.PortOfDevice(60) == -1);
    dev[5].Frame = Btns(0);
    a.Update(dev, 50.2);
    dev[5].Frame = Btns(Btn::L | Btn::R);
    a.Update(dev, 50.3);
    CHECK(a.PortOfDevice(60) == 0);
    CHECK(a.FrameAt(0).Buttons == Btn::Connected); // chord swallowed for port 0 too
}

// ---------------------------------------------------------------- router
// A tiny guest memory: 64 words at 0x1000, with addresses that refuse reads
// or writes, to exercise the failure paths.
struct FakeGuest {
    static constexpr uint32_t kBase = 0x1000U;
    std::array<uint32_t, 64> Words{};
    uint32_t FailRead = 0xFFFFFFFFU;
    uint32_t FailWrite = 0xFFFFFFFFU;
    int Writes = 0;

    bool Read32(uint32_t addr, uint32_t* out) const noexcept {
        if (addr == FailRead || addr < kBase || addr >= kBase + 4U * Words.size() || (addr & 3U) != 0U) {
            return false;
        }
        *out = Words[(addr - kBase) / 4U];
        return true;
    }
    bool Write32(uint32_t addr, uint32_t value) noexcept {
        if (addr == FailWrite || addr < kBase || addr >= kBase + 4U * Words.size() || (addr & 3U) != 0U) {
            return false;
        }
        Words[(addr - kBase) / 4U] = value;
        ++Writes;
        return true;
    }
    uint32_t At(uint32_t addr) const noexcept { return Words[(addr - kBase) / 4U]; }
};

// The runtime's view: one range is read-only to guest writes and only the
// host path reaches it, as with vtables in a read-only segment.
struct HostPatchedGuest : FakeGuest {
    uint32_t RoBegin = 0x1000U;
    uint32_t RoEnd = 0x1040U;
    int GuestRoWrites = 0;
    int HostWrites = 0;
    bool Write32(uint32_t addr, uint32_t value) noexcept {
        if (addr >= RoBegin && addr < RoEnd) {
            ++GuestRoWrites;
            return false;
        }
        return FakeGuest::Write32(addr, value);
    }
    bool WriteHostBytes(uint32_t addr, std::span<const uint8_t> bytes) noexcept {
        if (bytes.size() != 4U) {
            return false;
        }
        uint32_t v = 0;
        std::memcpy(&v, bytes.data(), 4U);
        ++HostWrites;
        return FakeGuest::Write32(addr, v);
    }
};

void TestSlotPatch() {
    {
        HostPatchedGuest h;
        const SlotPatchSpec spec{0x1010U, 0x00132A60U, 0xFFFF0300U};
        h.Words[4] = spec.Original;
        CHECK(!h.Write32(spec.Slot, spec.Synthetic));  // a guest write cannot reach it
        CHECK(ApplySlotPatch(h, spec) == SlotState::Patched && h.At(spec.Slot) == spec.Synthetic);
        CHECK(RevertSlotPatch(h, spec) == SlotState::Unpatched && h.At(spec.Slot) == spec.Original);
        CHECK(h.HostWrites == 2 && h.GuestRoWrites == 1);
    }
    FakeGuest g;
    const SlotPatchSpec spec{0x1010U, 0x00132A60U, 0xFFFF0300U};
    g.Words[4] = spec.Original;
    CHECK(ReadSlotState(g, spec) == SlotState::Unpatched);
    CHECK(ApplySlotPatch(g, spec) == SlotState::Patched);
    CHECK(g.At(0x1010U) == spec.Synthetic);
    const int writes = g.Writes;
    CHECK(ApplySlotPatch(g, spec) == SlotState::Patched); // idempotent
    CHECK(g.Writes == writes);
    CHECK(RevertSlotPatch(g, spec) == SlotState::Unpatched);
    CHECK(g.At(0x1010U) == spec.Original);
    CHECK(RevertSlotPatch(g, spec) == SlotState::Unpatched);

    // Another build, or another feature owns the slot: never written.
    g.Words[4] = 0x00ABCDEFU;
    const int before = g.Writes;
    CHECK(ApplySlotPatch(g, spec) == SlotState::Mismatch);
    CHECK(RevertSlotPatch(g, spec) == SlotState::Mismatch);
    CHECK(g.Writes == before && g.At(0x1010U) == 0x00ABCDEFU);

    g.Words[4] = spec.Original;
    g.FailWrite = 0x1010U;
    CHECK(ApplySlotPatch(g, spec) == SlotState::Unreadable);
    CHECK(g.At(0x1010U) == spec.Original);
    const SlotPatchSpec outside{0x9000U, 1U, 2U};
    CHECK(ApplySlotPatch(g, outside) == SlotState::Unreadable);
}

void TestGuestScope() {
    constexpr uint32_t kPad0 = 0x1000U;   // pad pointer table entry 0
    constexpr uint32_t kPlayer = 0x1004U; // "the player" global
    constexpr uint32_t kConst = 0x1008U;  // movement constants pointer
    FakeGuest g;
    g.Words[0] = 0xAAAA0000U;
    g.Words[1] = 0xBBBB0000U;
    g.Words[2] = 0xCCCC0000U;
    const std::array<uint32_t, 3> original{g.Words[0], g.Words[1], g.Words[2]};
    const auto untouched = [&] {
        return g.Words[0] == original[0] && g.Words[1] == original[1] && g.Words[2] == original[2];
    };

    GuestScope scope;
    const std::array<WordSwap, 3> p2{{{kPad0, 0xAAAA0002U}, {kPlayer, 0xBBBB0002U}, {kConst, 0xCCCC0002U}}};
    CHECK(scope.Enter(g, 2, p2));
    CHECK(g.At(kPad0) == 0xAAAA0002U && g.At(kPlayer) == 0xBBBB0002U && g.At(kConst) == 0xCCCC0002U);
    CHECK(scope.IsOpen(2) && scope.Depth() == 1);
    CHECK(scope.Exit(g, 2));
    CHECK(untouched());
    CHECK(scope.Depth() == 0 && scope.Unbalanced() == 0);

    // Nested scopes swapping the same word unwind innermost first.
    const std::array<WordSwap, 1> outer{{{kPlayer, 0x11U}}};
    const std::array<WordSwap, 2> inner{{{kPlayer, 0x22U}, {kPad0, 0x33U}}};
    CHECK(scope.Enter(g, 10, outer));
    CHECK(scope.Enter(g, 11, inner));
    CHECK(g.At(kPlayer) == 0x22U);
    CHECK(scope.Exit(g, 11));
    CHECK(g.At(kPlayer) == 0x11U && g.At(kPad0) == original[0]);
    CHECK(scope.Exit(g, 10));
    CHECK(untouched());

    // Exiting the outer scope while the inner one is still open unwinds both.
    CHECK(scope.Enter(g, 10, outer));
    CHECK(scope.Enter(g, 11, inner));
    CHECK(scope.Exit(g, 10));
    CHECK(untouched() && scope.Depth() == 0 && scope.Unbalanced() == 1);

    // Stray exit changes nothing.
    CHECK(!scope.Exit(g, 99));
    CHECK(scope.StrayExits() == 1 && untouched());

    // A missed exit is repaired at the end of the frame.
    CHECK(scope.Enter(g, 2, p2));
    CHECK(scope.EndFrame(g) == 1);
    CHECK(untouched() && scope.Unbalanced() == 2);
    CHECK(scope.EndFrame(g) == 0);

    // A read fault writes nothing; a write fault rolls back what was written.
    g.FailRead = kConst;
    int writes = g.Writes;
    CHECK(!scope.Enter(g, 2, p2));
    CHECK(g.Writes == writes && untouched() && scope.Depth() == 0);
    g.FailRead = 0xFFFFFFFFU;
    g.FailWrite = kConst;
    CHECK(!scope.Enter(g, 2, p2));
    CHECK(untouched() && scope.Depth() == 0 && scope.Faults() == 2);
    g.FailWrite = 0xFFFFFFFFU;

    // Depth and width limits.
    const std::array<WordSwap, 1> one{{{0x1010U, 7U}}};
    for (uint64_t i = 0; i < GuestScope::kDepth; ++i) {
        CHECK(scope.Enter(g, 100 + i, one));
    }
    writes = g.Writes;
    CHECK(!scope.Enter(g, 200, one));
    CHECK(scope.Overflows() == 1 && g.Writes == writes);
    CHECK(scope.EndFrame(g) == GuestScope::kDepth);
    CHECK(g.At(0x1010U) == 0U);
    std::array<WordSwap, GuestScope::kMaxWords + 1> wide{};
    for (std::size_t i = 0; i < wide.size(); ++i) {
        wide[i] = WordSwap{static_cast<uint32_t>(0x1040U + 4U * i), 1U};
    }
    CHECK(!scope.Enter(g, 300, wide));
    CHECK(scope.Overflows() == 2);
    CHECK(scope.Entered() == 14); // 1 + 2 + 2 + 1 + kDepth
}

// A fake guest CPU for GuestCallChain: "functions" are host lambdas keyed by
// PC that read r0..r3, may clobber the scratch registers, and return to lr;
// synthetic PCs run the title hook. This is the shape of a "spawn a second
// actor right after the first one's virtual init returns" chain.
// A movement call for the second player redirects lr to one shared post PC;
// inside it, that player's own message handler runs and is scoped again.
void TestScopeReturnStack() {
    constexpr uint32_t kPost = 0xFFFF0310U;
    constexpr uint32_t kPlayer = 0x1004U;
    FakeGuest g;
    g.Words[1] = 0x100U; // "the player" is player 1
    GuestScope scope;
    const std::array<WordSwap, 1> p2{{{kPlayer, 0x200U}}};
    // movement(P2) called from the executor, return address 0x5000
    CHECK(scope.Enter(g, 1, p2, 0x5000U));
    // ... P2 hits an enemy, the enemy answers, P2's receiveMsg runs (return 0x6000)
    CHECK(scope.Enter(g, 2, p2, 0x6000U));
    CHECK(g.At(kPlayer) == 0x200U && scope.Depth() == 2);
    // returns arrive at kPost in LIFO order
    uint32_t pc = kPost;
    pc = scope.ExitTop(g);
    CHECK(pc == 0x6000U && g.At(kPlayer) == 0x200U); // still inside movement
    pc = scope.ExitTop(g);
    CHECK(pc == 0x5000U && g.At(kPlayer) == 0x100U);
    CHECK(scope.ExitTop(g) == 0U && scope.StrayExits() == 1);
    CHECK(scope.Unbalanced() == 0);
}

// EndFrame closes frames whose calls may still be running (a missed return,
// or a frame marker inside a call): the words come back at once, and a
// return that arrives later still resumes where its call was going.
void TestScopeOrphans() {
    constexpr uint32_t kPlayer = 0x1004U;
    FakeGuest g;
    g.Words[1] = 0x100U;
    GuestScope scope;
    const std::array<WordSwap, 1> p2{{{kPlayer, 0x200U}}};
    CHECK(scope.Enter(g, 1, p2, 0x5000U));
    CHECK(scope.Enter(g, 2, p2, 0x6000U));
    CHECK(scope.EndFrame(g) == 2U && g.At(kPlayer) == 0x100U && scope.Orphans() == 2U);
    // a new scope opened after the frame marker returns first (LIFO)
    CHECK(scope.Enter(g, 3, p2, 0x7000U));
    CHECK(scope.ExitTop(g) == 0x7000U && g.At(kPlayer) == 0x100U);
    CHECK(scope.ExitTop(g) == 0x6000U && g.At(kPlayer) == 0x100U);
    CHECK(scope.ExitTop(g) == 0x5000U && g.At(kPlayer) == 0x100U);
    CHECK(scope.OrphanReturns() == 2U && scope.StrayExits() == 0U);
    CHECK(scope.ExitTop(g) == 0U && scope.StrayExits() == 1U);
    // frames without a resume PC leave nothing behind; a full list drops the oldest
    CHECK(scope.Enter(g, 4, p2));
    CHECK(scope.EndFrame(g) == 1U && scope.Orphans() == 0U);
    for (uint32_t i = 0; i < GuestScope::kDepth + 2U; ++i) {
        CHECK(scope.Enter(g, 5, p2, 0x8000U + 4U * i));
        CHECK(scope.EndFrame(g) == 1U);
    }
    CHECK(scope.Orphans() == GuestScope::kDepth);
    CHECK(scope.ExitTop(g) == 0x8000U + 4U * (GuestScope::kDepth + 1U));
    scope.ClearOrphans();
    CHECK(scope.Orphans() == 0U && scope.ExitTop(g) == 0U && g.At(kPlayer) == 0x100U);
    // After a load: open frames are dropped without writing back into the new RAM
    CHECK(scope.Enter(g, 6, p2, 0x9000U));
    CHECK(scope.EndFrame(g) == 1U);
    CHECK(scope.Enter(g, 7, p2, 0x9100U) && g.At(kPlayer) == 0x200U);
    g.Words[1] = 0x300U;  // the loaded RAM's own word
    scope.Forget();
    CHECK(scope.Depth() == 0U && scope.Orphans() == 0U && g.At(kPlayer) == 0x300U);
    CHECK(scope.EndFrame(g) == 0U && g.At(kPlayer) == 0x300U);
    CHECK(scope.ExitTop(g) == 0U && g.At(kPlayer) == 0x300U);
}

void TestCallChainSpawn() {
    constexpr uint32_t kHalt = 0xFFFF0FF0U;
    constexpr uint32_t kSlotHook = 0xFFFF0300U; // what the patched vtable slot holds
    constexpr uint32_t kChainRet = 0xFFFF0304U;
    constexpr uint32_t kInit = 0x00010000U;
    constexpr uint32_t kAlloc = 0x00010100U;
    constexpr uint32_t kConstruct = 0x00010200U;
    constexpr uint32_t kBuildBlock = 0x00010300U;
    constexpr uint32_t kVtable = 0x00020000U;
    constexpr uint32_t kFirst = 0x1004U, kInfo = 0x1008U, kBlock = 0x100CU, kHeap = 0x77U, kBasis = 0x88U;

    FakeGuest mem;
    std::array<uint32_t, 16> r{};
    r[0] = kFirst;
    r[1] = kInfo;
    r[2] = kBlock;
    for (uint32_t i = 4; i <= 11; ++i) {
        r[i] = 0x40000000U + i; // callee-saved sentinels
    }
    r[8] = kHeap;
    r[13] = 0x10F4U; // deliberately only 4-byte aligned
    r[14] = kHalt;   // the interrupted caller's continuation

    struct InitCall {
        uint32_t Self, Info, Block;
    };
    std::vector<InitCall> inits;
    GuestCallChain chain;
    uint32_t heap = 0, second = 0;
    int step = 0, allocs = 0, guard = 0;
    uint32_t pc = kSlotHook;
    const auto clobber = [&] { r[1] = r[2] = r[3] = r[12] = 0xBADBADU; };
    while (pc != kHalt && ++guard < 100) {
        switch (pc) {
        case kInit:
            inits.push_back({r[0], r[1], r[2]});
            r[0] = 0xDEADU;
            clobber();
            pc = r[14];
            break;
        case kAlloc:
            CHECK(r[0] == 0x15CU && r[1] == kHeap);
            ++allocs;
            r[0] = 0x1080U;
            clobber();
            pc = r[14];
            break;
        case kConstruct:
            CHECK(r[1] == kBasis);
            CHECK(mem.Write32(r[0], kVtable));
            clobber();
            pc = r[14];
            break;
        case kBuildBlock:
            CHECK(r[0] == r[13] && (r[13] & 7U) == 0U); // out-buffer is the reserved scratch
            CHECK(mem.Write32(r[0], 0xA1U) && mem.Write32(r[0] + 4U, 0xA2U) && mem.Write32(r[0] + 8U, 0xA3U));
            clobber();
            pc = r[14];
            break;
        case kSlotHook: {
            CHECK(chain.Begin(r.data(), r[14], 12));
            heap = r[8];
            const std::array<uint32_t, 3> args{r[0], r[1], r[2]};
            pc = chain.Call(r.data(), kInit, kChainRet, args); // the original init first
            step = 0;
            break;
        }
        case kChainRet: {
            const uint32_t ret = chain.Returned(r.data());
            switch (step++) {
            case 0: {
                const std::array<uint32_t, 2> a{0x15CU, heap};
                pc = chain.Call(r.data(), kAlloc, kChainRet, a);
                break;
            }
            case 1: {
                second = ret;
                const std::array<uint32_t, 2> a{second, kBasis};
                pc = chain.Call(r.data(), kConstruct, kChainRet, a);
                break;
            }
            case 2: {
                const std::array<uint32_t, 1> a{chain.Scratch()};
                pc = chain.Call(r.data(), kBuildBlock, kChainRet, a);
                break;
            }
            case 3: {
                const std::array<uint32_t, 3> a{second, chain.SavedArg(1), ret};
                pc = chain.Call(r.data(), kInit, kChainRet, a); // direct, not through the slot
                break;
            }
            default:
                pc = chain.Finish(r.data(), false);
                break;
            }
            break;
        }
        default:
            CHECK(false);
            pc = kHalt;
            break;
        }
    }
    CHECK(pc == kHalt && guard < 100);
    CHECK(inits.size() == 2);
    if (inits.size() == 2) {
        CHECK(inits[0].Self == kFirst && inits[0].Info == kInfo && inits[0].Block == kBlock);
        CHECK(inits[1].Self == 0x1080U && inits[1].Info == kInfo);
        CHECK(inits[1].Block == chain.Scratch());
    }
    CHECK(allocs == 1 && mem.At(0x1080U) == kVtable);
    CHECK(chain.Scratch() == 0x10E0U); // (0x10F4 - 16) & ~7
    CHECK(mem.At(0x10E0U) == 0xA1U && mem.At(0x10E8U) == 0xA3U);
    CHECK(r[13] == 0x10F4U && r[14] == kHalt); // sp and lr exactly as before
    for (uint32_t i = 4; i <= 11; ++i) {
        CHECK(r[i] == (i == 8 ? kHeap : 0x40000000U + i));
    }
    CHECK(!chain.Active() && chain.Calls() == 5 && chain.Finished() == 1);
    CHECK(chain.SpMismatches() == 0 && chain.Misuse() == 0);
}

void TestCallChainGuards() {
    GuestCallChain chain;
    std::array<uint32_t, 16> r{};
    r[0] = 1;
    r[1] = 2;
    r[2] = 3;
    r[3] = 4;
    r[12] = 5;
    r[13] = 0x2000U;
    r[14] = 0x3000U;
    CHECK(chain.Call(r.data(), 0x100U, 0xFFFF0400U, {}) == 0U); // not begun
    CHECK(!chain.Begin(r.data(), 0x500U, GuestCallChain::kMaxScratch + 1U));
    CHECK(chain.Begin(r.data(), 0x500U, 0));
    CHECK(r[13] == 0x2000U);
    CHECK(!chain.Begin(r.data(), 0x500U, 0)); // one chain at a time
    const std::array<uint32_t, 5> five{1, 2, 3, 4, 5};
    CHECK(chain.Call(r.data(), 0x100U, 0xFFFF0400U, five) == 0U);
    const std::array<uint32_t, 1> one{9};
    CHECK(chain.Call(r.data(), 0x100U, 0xFFFF0400U, one) == 0x100U);
    CHECK(r[0] == 9U && r[14] == 0xFFFF0400U);
    CHECK(chain.Call(r.data(), 0x100U, 0xFFFF0400U, one) == 0U); // already in a call
    r[13] -= 8U;                                                 // a callee that broke the stack
    r[0] = 77U;
    CHECK(chain.Returned(r.data()) == 77U);
    CHECK(chain.SpMismatches() == 1);
    r[0] = r[1] = r[2] = r[3] = r[12] = 0xEEU;
    CHECK(chain.Finish(r.data(), true) == 0x500U);
    CHECK(r[0] == 1U && r[1] == 2U && r[2] == 3U && r[3] == 4U && r[12] == 5U);
    CHECK(r[13] == 0x2000U && r[14] == 0x3000U);
    CHECK(chain.Finish(r.data(), true) == 0U);
    CHECK(chain.Refused() == 2 && chain.Misuse() == 4);
}

void TestRouter() {
    PortRouter r;
    CHECK(r.Resolve(0) == 0);
    CHECK(r.Enter(1, 0, 1));
    CHECK(r.Resolve(0) == 1);
    CHECK(r.Resolve(1) == 1);
    CHECK(r.Resolve(2) == 2);
    CHECK(r.Enter(2, 0, 2));
    CHECK(r.Resolve(0) == 2);
    CHECK(r.Exit(2));
    CHECK(r.Resolve(0) == 1);
    CHECK(r.Exit(1));
    CHECK(r.Resolve(0) == 0 && r.Depth() == 0);

    r.Enter(3, 0, 1);
    r.EndFrame();
    CHECK(r.Depth() == 0 && r.Unbalanced() == 1);

    r.Enter(4, 0, 1);
    r.Enter(5, 1, 3);
    CHECK(r.Resolve(1) == 3);
    CHECK(r.Exit(4));
    CHECK(r.Depth() == 0 && r.Unbalanced() == 2);

    CHECK(!r.Exit(99));
    CHECK(r.StrayExits() == 1);

    for (uint64_t i = 0; i < PortRouter::kDepth; ++i) CHECK(r.Enter(100 + i, 0, 1));
    CHECK(!r.Enter(200, 0, 1));
    CHECK(r.Overflows() == 1);
    r.EndFrame();
}

// ---------------------------------------------------------------- camera math
void TestLookAt() {
    const Vec3 eye{0, 0, 10};
    const Mat34 v = BuildLookAt(eye, {0, 0, 0}, {0, 1, 0});
    CHECK(Near(TransformPoint(v, eye), {0, 0, 0}));
    CHECK(Near(TransformPoint(v, {0, 0, 0}), {0, 0, -10}));
    CHECK(Near(TransformPoint(v, {1, 0, 0}), {1, 0, -10}));
    CHECK(Near(TransformPoint(v, {0, 1, 0}), {0, 1, -10}));

    // Rows stay orthonormal for an arbitrary camera and for a degenerate up vector.
    for (const Vec3 up : {Vec3{0, 1, 0}, Vec3{0, 0, 1}}) {
        const Mat34 m = BuildLookAt({3, 4, 5}, {3, 4, -5}, up);
        const Vec3 x{m.m[0], m.m[1], m.m[2]}, y{m.m[4], m.m[5], m.m[6]}, z{m.m[8], m.m[9], m.m[10]};
        CHECK(Near(Length(x), 1) && Near(Length(y), 1) && Near(Length(z), 1));
        CHECK(Near(Dot(x, y), 0) && Near(Dot(y, z), 0) && Near(Dot(x, z), 0));
        for (float f : m.m) CHECK(std::isfinite(f));
    }
}

CameraPose GameCamera() {
    CameraPose c;
    c.Eye = {0, 6, 20};
    c.Target = {0, 0, 0};
    c.FovY = 0.7F;
    c.Aspect = 16.0F / 9.0F;
    c.Near = 1.0F;
    return c;
}

void TestSharedCameraSingle() {
    SharedCamera cam;
    CHECK(!cam.Started());
    std::array<CoopTarget, 2> t{};
    t[0] = {{0, 0, 0}, 1, true, 0};
    const CameraPose g = GameCamera();
    for (int i = 0; i < 30; ++i) {
        const FramingResult r = cam.Update(1.0F / 30.0F, g, t);
        CHECK(Near(r.Pose.Eye, g.Eye) && Near(r.Pose.Target, g.Target));
        CHECK(r.ExtraDistance == 0.0F);
        CHECK(r.OnScreen[0] && r.RescueFor[0] == Rescue::None);
    }
    CHECK(cam.Started());
    cam.Reset();
    CHECK(!cam.Started());  // nothing held: a caller may hand the view back
    cam.LoadState(SharedCameraState{0.0F, {}, {}, true});
    CHECK(cam.Started());
}

void TestSharedCameraFraming() {
    SharedCamera cam;
    const CameraPose g = GameCamera();
    std::array<CoopTarget, 2> t{};
    t[0] = {{-18, 0, 0}, 1, true, 0}; // 36 apart: inside the 40-unit leash
    t[1] = {{18, 0, 0}, 1, true, 0};

    // Without framing, the game camera cannot see both.
    const Mat34 gv = BuildLookAt(g.Eye, g.Target, g.Up);
    CHECK(!IsInsideView(g, gv, t[0].Position, 0.0F) || !IsInsideView(g, gv, t[1].Position, 0.0F));

    float last = -1.0F;
    bool monotonic = true;
    FramingResult r;
    for (int i = 0; i < 120; ++i) {
        r = cam.Update(1.0F / 30.0F, g, t);
        if (r.ExtraDistance + 1e-5F < last) monotonic = false;
        last = r.ExtraDistance;
    }
    CHECK(monotonic);
    CHECK(r.ExtraDistance > 0.0F && r.ExtraDistance <= 30.0F);
    CHECK(r.OnScreen[0] && r.OnScreen[1]);
    CHECK(r.RescueFor[0] == Rescue::None && r.RescueFor[1] == Rescue::None);
    // The camera keeps the game's view direction.
    const Vec3 gd = *TryNormalize(g.Target - g.Eye);
    const Vec3 rd = *TryNormalize(r.Pose.Target - r.Pose.Eye);
    CHECK(Near(gd, rd, 1e-4F));

    // Players come back together near the game's target: the zoom relaxes.
    t[0].Position = {-1, 0, 0};
    t[1].Position = {1, 0, 0};
    for (int i = 0; i < 300; ++i) r = cam.Update(1.0F / 30.0F, g, t);
    CHECK(r.ExtraDistance < 0.5F);
}

void TestSharedCameraRescue() {
    FramingParams p;
    p.MaxExtraDistance = 2.0F; // force the second player out of view
    SharedCamera cam(p);
    const CameraPose g = GameCamera();
    std::array<CoopTarget, 2> t{};
    t[0] = {{0, 0, 0}, 1, true, 0};
    t[1] = {{35, 0, 0}, 1, true, 0};
    FramingResult r = cam.Update(1.0F / 30.0F, g, t);
    CHECK(!r.OnScreen[1]);
    CHECK(r.RescueFor[1] == Rescue::None);
    for (int i = 0; i < 43; ++i) r = cam.Update(1.0F / 30.0F, g, t);
    CHECK(r.RescueFor[1] == Rescue::None); // 1.47 s: still inside the grace period
    for (int i = 0; i < 3; ++i) r = cam.Update(1.0F / 30.0F, g, t);
    CHECK(r.RescueFor[1] == Rescue::Bubble);
    CHECK(r.RescueFor[0] == Rescue::None); // the leader is never rescued

    // Too far apart: warp at once.
    t[1].Position = {50, 0, 0};
    r = cam.Update(1.0F / 30.0F, g, t);
    CHECK(r.RescueFor[1] == Rescue::Warp);

    // Leadership follows progress: now port 0 is the one rescued.
    t[1].Progress = 10.0F;
    r = cam.Update(1.0F / 30.0F, g, t);
    CHECK(r.Leader == 1);
    CHECK(r.RescueFor[0] == Rescue::Warp && r.RescueFor[1] == Rescue::None);

    // Inactive ports are ignored entirely.
    t[0].Active = false;
    r = cam.Update(1.0F / 30.0F, g, t);
    CHECK(r.RescueFor[0] == Rescue::None && r.Leader == 1);
}

void TestSharedCameraEqualAndAnchorShift() {
    FramingParams p;
    p.FollowWeight = 1.0F;
    p.PreserveAnchorOffset = true;
    SharedCamera cam(p);
    CameraPose g = GameCamera();
    g.Target = {0.0F, 3.0F, 0.0F}; // native vertical lead above P1 feet
    g.Eye = {0.0F, 9.0F, 20.0F};
    std::array<CoopTarget, 2> t{};
    t[0] = {{0.0F, 0.0F, 0.0F}, 1.0F, true, 0.0F};
    t[1] = {{20.0F, 0.0F, 0.0F}, 1.0F, true, 0.0F};

    FramingResult r{};
    for (int i = 0; i < 90; ++i) {
        r = cam.Update(1.0F / 30.0F, g, t);
    }
    // True 50/50 midpoint (x=10) AND preserves native y=3.0 elevation with zero dip!
    CHECK(Near(r.Pose.Target.x, 10.0F, 0.1F));
    CHECK(Near(r.Pose.Target.y, 3.0F, 0.05F));

    // P1 bubbles -> sole active P2 (x=20) becomes the smooth camera centre.
    t[0].Active = false;
    for (int i = 0; i < 90; ++i) {
        r = cam.Update(1.0F / 30.0F, g, t);
    }
    CHECK(Near(r.Pose.Target.x, 20.0F, 0.15F));
    CHECK(Near(r.Pose.Target.y, 3.0F, 0.05F));

    // P1 pops out beside P2 at x=18: ShiftAnchor(+18) keeps camera target continuous!
    const float targetBefore = r.Pose.Target.x;
    cam.ShiftAnchor({18.0F, 0.0F, 0.0F});
    g.Target.x += 18.0F;
    g.Eye.x += 18.0F;
    t[0].Position = {18.0F, 0.0F, 0.0F};
    t[0].Active = true;
    const FramingResult after = cam.Update(1.0F / 30.0F, g, t);
    CHECK(std::fabs(after.Pose.Target.x - targetBefore) < 0.25F);

    // Fixed cube-room camera check:
    // 1. When P1 == P2, fixed/cube camera target is 100% preserved (wantOffset == 0)
    //    even when |game.Target - P1| is large.
    // 2. When P1 moves while game.Target stays stationary, pan weight attenuates to 0
    //    and SharedCamera frames both players via zoom-only ExtraDistance.
    {
        FramingParams cp = p;
        cp.MaxExtraDistance = 600.0F;
        cp.LeashDistance = 2000.0F;
        SharedCamera cubeCam(cp);
        CameraPose cg{};
        cg.Eye = {0.0F, 600.0F, 1800.0F};
        cg.Target = {0.0F, 0.0F, 0.0F};
        cg.Up = {0.0F, 1.0F, 0.0F};
        cg.FovY = 0.70F;
        cg.Aspect = 16.0F / 9.0F;
        std::array<CoopTarget, 2> ct{};
        ct[0] = {{0.0F, 600.0F, 0.0F}, 60.0F, true, 0.0F};
        ct[1] = {{0.0F, 600.0F, 0.0F}, 60.0F, true, 0.0F};
        FramingResult cr{};
        for (int i = 0; i < 30; ++i) {
            cr = cubeCam.Update(1.0F / 30.0F, cg, ct);
        }
        CHECK(Near(cr.Pose.Target, cg.Target, 1e-4F));

        // Now P1 walks across the room while P2 stands at the opposite corner:
        // pure 50/50 midpoint tracks smoothly between both brothers while
        // ExtraDistance frames both within the viewport.
        ct[1].Position = {-550.0F, 300.0F, 0.0F};
        for (int i = 0; i < 60; ++i) {
            ct[0].Position.x = static_cast<float>(i) * 10.0F;
            cr = cubeCam.Update(1.0F / 30.0F, cg, ct);
        }
        // Midpoint of P1 (~590) and P2 (-550) is +20, so wantOffset = -570;
        // camera tracks cleanly toward the pair midpoint and zooms out to fit both.
        CHECK(cr.Pose.Target.x < cg.Target.x - 100.0F);
        CHECK(cr.ExtraDistance > 0.0F);
    }

    // Upward vertical climb bias: when players separate vertically by > 220 units,
    // centre.y biases upward to maxY * 0.65 + minY * 0.35 so climbing high never
    // drags the camera down.
    {
        FramingParams climbParams = p;
        climbParams.LeashDistance = 2000.0F;
        climbParams.MaxExtraDistance = 600.0F;
        SharedCamera climbCam(climbParams);
        CameraPose cg{};
        cg.Target = {0.0F, 430.0F, 0.0F};
        cg.Eye = {0.0F, 930.0F, 1800.0F};
        cg.Up = {0.0F, 1.0F, 0.0F};
        cg.FovY = 0.70F;
        cg.Aspect = 16.0F / 9.0F;
        std::array<CoopTarget, 2> ct{};
        ct[0] = {{0.0F, 400.0F, 0.0F}, 50.0F, true, 1.0F}; // climber up high
        ct[1] = {{0.0F, 0.0F, 0.0F}, 50.0F, true, 0.0F};   // partner 400 units below
        FramingResult cr{};
        for (int i = 0; i < 120; ++i) {
            cr = climbCam.Update(1.0F / 30.0F, cg, ct);
        }
        // Expected biased centre.y = 400 * 0.65 + 0 * 0.35 = 260;
        // with native lead +30 above P1 (430 - 400), target.y converges to 290 (vs 230 midpoint).
        CHECK(Near(cr.Pose.Target.y, 290.0F, 1.0F));
    }

    // Smooth world-space tracking with zero overshoot on step response.
    {
        FramingParams sp = p;
        sp.LeashDistance = 500.0F;
        SharedCamera smoothCam(sp);
        CameraPose sg{};
        sg.Target = {0.0F, 0.0F, 0.0F};
        sg.Eye = {0.0F, 30.0F, 100.0F};
        sg.Up = {0.0F, 1.0F, 0.0F};
        std::array<CoopTarget, 2> st{};
        st[0] = {{0.0F, 0.0F, 0.0F}, 1.0F, true, 0.0F};
        st[1] = {{0.0F, 0.0F, 0.0F}, 1.0F, true, 0.0F};
        (void)smoothCam.Update(1.0F / 30.0F, sg, st);
        // Step target & players to x=100 (within cut threshold): must converge
        // monotonically from 0 to 100 with zero overshoot.
        sg.Target.x = 100.0F;
        sg.Eye.x = 100.0F;
        st[0].Position.x = 100.0F;
        st[1].Position.x = 100.0F;
        float prevX = 0.0F;
        for (int i = 0; i < 120; ++i) {
            const FramingResult sr = smoothCam.Update(1.0F / 30.0F, sg, st);
            CHECK(sr.Pose.Target.x + 1e-4F >= prevX);
            CHECK(sr.Pose.Target.x <= 100.001F);
            prevX = sr.Pose.Target.x;
        }
        CHECK(Near(prevX, 100.0F, 0.25F));
    }

    // Pit-fall clamp check: if P1 plunges far below game.Target (rawLead.y = +900),
    // bounded lead prevents the camera from launching into the sky.
    {
        SharedCamera pitCam(p);
        CameraPose pg{};
        pg.Eye = {0.0F, 600.0F, 1800.0F};
        pg.Target = {0.0F, 0.0F, 0.0F};
        pg.Up = {0.0F, 1.0F, 0.0F};
        pg.FovY = 0.70F;
        pg.Aspect = 16.0F / 9.0F;
        std::array<CoopTarget, 2> pt{};
        pt[0] = {{0.0F, -900.0F, 0.0F}, 60.0F, true, 0.0F};
        pt[1] = {{0.0F, 0.0F, 0.0F}, 60.0F, true, 0.0F};
        FramingResult pr{};
        for (int i = 0; i < 90; ++i) {
            pr = pitCam.Update(1.0F / 30.0F, pg, pt);
        }
        CHECK(pr.Pose.Target.y < 100.0F);
    }
}

void TestSharedCameraDeterminism() {
    SharedCamera a, b;
    const CameraPose g = GameCamera();
    std::array<CoopTarget, 2> t{};
    SplitMix64 rng(9);
    for (int i = 0; i < 500; ++i) {
        for (auto& x : t) {
            x.Active = true;
            x.Position = {static_cast<float>(rng.Unit() * 60.0 - 30.0), 0.0F,
                          static_cast<float>(rng.Unit() * 20.0 - 10.0)};
        }
        const FramingResult ra = a.Update(1.0F / 30.0F, g, t);
        const FramingResult rb = b.Update(1.0F / 30.0F, g, t);
        CHECK(std::memcmp(&ra.View, &rb.View, sizeof ra.View) == 0);
        CHECK(ra.RescueFor == rb.RescueFor);
        if (i == 250) {
            // A camera restored from a saved state continues exactly like the
            // one that never stopped; a reset one does not.
            const SharedCameraState saved = a.SaveState();
            SharedCamera c;
            c.LoadState(saved);
            SharedCamera fresh;
            std::array<CoopTarget, 2> u = t;
            u[0].Position.x += 1.0F;
            const FramingResult ra2 = a.Update(1.0F / 30.0F, g, u);
            const FramingResult rc = c.Update(1.0F / 30.0F, g, u);
            const FramingResult rf = fresh.Update(1.0F / 30.0F, g, u);
            CHECK(std::memcmp(&ra2.View, &rc.View, sizeof ra2.View) == 0);
            CHECK(ra2.ExtraDistance == rc.ExtraDistance);
            CHECK(std::memcmp(&ra2.View, &rf.View, sizeof ra2.View) != 0);
            b.LoadState(a.SaveState());
        }
    }
}

void TestSharedCameraJitterTelemetry() {
    SharedCamera cam;
    CameraPose g = GameCamera();
    std::array<CoopTarget, 2> t{};
    t[0].Active = true;
    t[1].Active = true;
    // Smooth continuous walking produces zero jumps and zero reversal flips.
    for (int i = 0; i < 60; ++i) {
        const float x = static_cast<float>(i) * 0.5F;
        g.Target.x = x;
        g.Eye.x = x;
        t[0].Position = {x, 0.0F, 0.0F};
        t[1].Position = {x + 8.0F, 0.0F, 0.0F};
        (void)cam.Update(1.0F / 30.0F, g, t);
    }
    CHECK(cam.JitterStats().JumpEvents == 0U);
    CHECK(cam.JitterStats().JitterFlips == 0U);

    // Sudden unshifted camera+player teleport triggers JumpEvents.
    g.Target.x += 200.0F;
    g.Eye.x += 200.0F;
    t[0].Position.x += 200.0F;
    t[1].Position.x += 200.0F;
    (void)cam.Update(1.0F / 30.0F, g, t);
    CHECK(cam.JitterStats().JumpEvents >= 1U);
    CHECK(cam.JitterStats().MaxStepDelta > 120.0F);

    // Back-and-forth game-camera oscillation is cleanly damped by world-space
    // target smoothing (zero jitter reversals), while unsmoothed TargetTime=0
    // still triggers JitterFlips telemetry.
    cam.ResetJitterStats();
    for (int i = 0; i < 10; ++i) {
        const float offset = (i % 2 == 0) ? 0.0F : 12.0F;
        g.Target.x = offset;
        g.Eye.x = offset;
        (void)cam.Update(1.0F / 30.0F, g, t);
    }
    CHECK(cam.JitterStats().JitterFlips == 0U);

    FramingParams rawParams{};
    rawParams.TargetTime = 0.0F;
    SharedCamera rawCam(rawParams);
    t[0].Position = {0.0F, 0.0F, 0.0F};
    t[1].Position = {8.0F, 0.0F, 0.0F};
    for (int i = 0; i < 10; ++i) {
        const float offset = (i % 2 == 0) ? 0.0F : 12.0F;
        g.Target.x = offset;
        g.Eye.x = offset;
        (void)rawCam.Update(1.0F / 30.0F, g, t);
    }
    CHECK(rawCam.JitterStats().JitterFlips >= 4U);
}

// ---------------------------------------------------------------- checksums
uint64_t Fnv(std::string_view s) {
    Fnv1a64 h;
    h.Bytes(s.data(), s.size());
    return h.Value();
}

void TestChecksums() {
    CHECK(Fnv("") == 0xCBF29CE484222325ULL);
    CHECK(Fnv("a") == 0xAF63DC4C8601EC8CULL);
    CHECK(Fnv("foobar") == 0x85944171F73967E8ULL);

    DesyncMonitor m;
    m.RecordLocal(30, 1);
    m.RecordRemote(30, 1);
    m.RecordRemote(60, 2); // remote first
    m.RecordLocal(60, 2);
    CHECK(!m.Desynced() && m.Compared() == 2);
    m.RecordLocal(90, 3);
    m.RecordRemote(90, 4);
    CHECK(m.Desynced() && m.FirstBadFrame() == 90U);
}

// ---------------------------------------------------------------- lockstep
PortFrame Gen(uint8_t port, uint32_t frame, uint32_t delay) {
    if (frame < delay) return PortFrame{};
    SplitMix64 r((static_cast<uint64_t>(port) << 32) ^ frame ^ 0x5EEDULL);
    PortFrame f;
    f.Buttons = static_cast<uint32_t>(r.Next()) & Btn::InputMask;
    f.LeftX = static_cast<int16_t>(r.Next());
    f.LeftY = static_cast<int16_t>(r.Next());
    return f;
}

struct LockstepRun {
    std::vector<FrameInputs> A, B;
    LockstepPeer::Stats SA, SB;
    uint64_t Dropped = 0;
};

LockstepRun RunLockstep(LinkParams link, uint32_t frames, uint32_t delay, uint32_t maxTicks) {
    LockstepConfig ca;
    ca.LocalMask = 0b01;
    ca.ActiveMask = 0b11;
    ca.InputDelay = delay;
    ca.BuildHash = 0x1234;
    ca.PeerId = 0;
    LockstepConfig cb = ca;
    cb.LocalMask = 0b10;
    cb.PeerId = 1;
    LockstepPeer a(ca), b(cb);
    LoopbackLink net(link);
    LockstepRun run;
    std::array<uint8_t, 512> buf{};

    const auto step = [&](LockstepPeer& peer, int id, std::vector<FrameInputs>& out) {
        std::array<PortFrame, kMaxPorts> live{};
        for (uint8_t p = 0; p < kMaxPorts; ++p) live[p] = Gen(p, peer.NextSubmitFrame(), delay);
        peer.SubmitLocal(live);
        const std::size_t n = peer.BuildPacket(buf);
        if (n != 0) net.Send(id, std::span<const uint8_t>(buf.data(), n));
        net.Deliver(id, [&](std::span<const uint8_t> pkt) { peer.Receive(pkt); });
        if (auto f = peer.TryAdvance()) out.push_back(*f);
    };

    for (uint32_t tick = 0; tick < maxTicks; ++tick) {
        if (run.A.size() >= frames && run.B.size() >= frames) break;
        step(a, 0, run.A);
        step(b, 1, run.B);
        net.Tick();
    }
    run.SA = a.GetStats();
    run.SB = b.GetStats();
    run.Dropped = net.Dropped();
    return run;
}

void CheckRun(const LockstepRun& run, uint32_t frames, uint32_t delay) {
    CHECK(run.A.size() >= frames && run.B.size() >= frames);
    const std::size_t n = std::min(run.A.size(), run.B.size());
    bool same = true, expected = true;
    for (std::size_t i = 0; i < n; ++i) {
        if (!(run.A[i] == run.B[i])) same = false;
        const uint32_t f = static_cast<uint32_t>(i);
        if (run.A[i].Frame != f || !(run.A[i].Port[0] == Gen(0, f, delay)) ||
            !(run.A[i].Port[1] == Gen(1, f, delay))) {
            expected = false;
        }
    }
    CHECK(same);
    CHECK(expected);
    CHECK(run.SA.Conflicts == 0 && run.SB.Conflicts == 0);
}

void TestLockstepClean() {
    const LockstepRun run = RunLockstep({0.0, 1, 0, 1}, 2000, 2, 4000);
    CheckRun(run, 2000, 2);
}

void TestLockstepLossy() {
    LinkParams lp;
    lp.DropRate = 0.2;
    lp.LatencyTicks = 2;
    lp.JitterTicks = 3;
    lp.Seed = 7;
    const LockstepRun run = RunLockstep(lp, 2000, 2, 20000);
    CheckRun(run, 2000, 2);
    CHECK(run.Dropped > 0);
    CHECK(run.SA.Stalls > 0); // loss and jitter beyond the delay cause waits, not divergence
    std::printf("  lossy link: dropped %llu packets, stalls A=%llu B=%llu\n",
                static_cast<unsigned long long>(run.Dropped), static_cast<unsigned long long>(run.SA.Stalls),
                static_cast<unsigned long long>(run.SB.Stalls));
}

// A home network or local wireless at 30 game frames per second: one-way
// latency well under one frame, occasional loss. With two frames of input
// delay the session should almost never wait.
void TestLockstepLanLike() {
    LinkParams lp;
    lp.DropRate = 0.02;
    lp.LatencyTicks = 1;
    lp.JitterTicks = 0;
    lp.Seed = 3;
    const LockstepRun run = RunLockstep(lp, 3000, 2, 6000);
    CheckRun(run, 3000, 2);
    CHECK(run.SA.Stalls < 30 && run.SB.Stalls < 30); // under 1 percent of frames
    std::printf("  LAN-like link: dropped %llu packets, stalls A=%llu B=%llu\n",
                static_cast<unsigned long long>(run.Dropped), static_cast<unsigned long long>(run.SA.Stalls),
                static_cast<unsigned long long>(run.SB.Stalls));
}

void TestLockstepHeavyLoss() {
    LinkParams lp;
    lp.DropRate = 0.6;
    lp.LatencyTicks = 1;
    lp.JitterTicks = 6;
    lp.Seed = 99;
    const LockstepRun run = RunLockstep(lp, 500, 3, 40000);
    CheckRun(run, 500, 3);
}

void TestPacketValidation() {
    LockstepConfig c;
    c.LocalMask = 0b01;
    c.ActiveMask = 0b11;
    c.BuildHash = 77;
    c.PeerId = 0;
    LockstepPeer sender(c);
    std::array<PortFrame, kMaxPorts> live{};
    live[0] = Btns(Btn::FaceEast);
    sender.SubmitLocal(live);
    std::array<uint8_t, 512> buf{};
    const std::size_t n = sender.BuildPacket(buf, std::make_pair(30U, 0xABCDULL));
    CHECK(n == PacketSize(0b01, 1, true));
    const auto h = LockstepPeer::ParseHeader(std::span<const uint8_t>(buf.data(), n));
    CHECK(h.has_value() && h->FrameCount == 1 && h->PortMask == 0b01 && h->FirstFrame == 2);
    CHECK(h && h->Checksum && h->Checksum->first == 30U && h->Checksum->second == 0xABCDULL);

    CHECK(!LockstepPeer::ParseHeader(std::span<const uint8_t>(buf.data(), n - 1)));
    auto bad = buf;
    bad[0] ^= 1U;
    CHECK(!LockstepPeer::ParseHeader(std::span<const uint8_t>(bad.data(), n)));
    bad = buf;
    bad[4] = 9;
    CHECK(!LockstepPeer::ParseHeader(std::span<const uint8_t>(bad.data(), n)));
    bad = buf;
    bad[18] = 200;
    CHECK(!LockstepPeer::ParseHeader(std::span<const uint8_t>(bad.data(), n)));

    LockstepConfig other = c;
    other.LocalMask = 0b10;
    other.PeerId = 1;
    other.BuildHash = 78;
    LockstepPeer wrongBuild(other);
    CHECK(!wrongBuild.Receive(std::span<const uint8_t>(buf.data(), n)));
    other.BuildHash = 77;
    other.PeerId = 0;
    LockstepPeer samePeer(other);
    CHECK(!samePeer.Receive(std::span<const uint8_t>(buf.data(), n)));
    other.PeerId = 1;
    other.LocalMask = 0b01; // claims the sender's port
    LockstepPeer clash(other);
    CHECK(!clash.Receive(std::span<const uint8_t>(buf.data(), n)));
    other.LocalMask = 0b10;
    LockstepPeer ok(other);
    CHECK(ok.Receive(std::span<const uint8_t>(buf.data(), n)).has_value());
    CHECK(ok.GetStats().FramesStored == 1);

    // Too small an output buffer writes nothing.
    std::array<uint8_t, 8> tiny{};
    CHECK(sender.BuildPacket(tiny) == 0);
}

void TestInputRingWindow() {
    InputRing<8> ring;
    CHECK(ring.Put(3, 0, Btns(1), 0) == InputRing<8>::PutResult::Stored);
    CHECK(ring.Put(3, 0, Btns(1), 0) == InputRing<8>::PutResult::Duplicate);
    CHECK(ring.Put(3, 0, Btns(2), 0) == InputRing<8>::PutResult::Conflict);
    CHECK(ring.Put(8, 0, Btns(1), 0) == InputRing<8>::PutResult::OutOfWindow);
    CHECK(ring.Put(2, 0, Btns(1), 3) == InputRing<8>::PutResult::OutOfWindow);
    CHECK(ring.Put(3, 5, Btns(1), 0) == InputRing<8>::PutResult::OutOfWindow);
    CHECK(!ring.Take(3, 0b11).has_value());
    CHECK(ring.Put(3, 1, Btns(4), 0) == InputRing<8>::PutResult::Stored);
    const auto f = ring.Take(3, 0b11);
    CHECK(f && f->Port[0] == Btns(1) && f->Port[1] == Btns(4) && f->PortMask == 0b11);
    CHECK(!ring.Peek(3, 0).has_value()); // taken
}

} // namespace

int main() {
    struct Case {
        const char* Name;
        void (*Fn)();
    };
    const Case cases[] = {
        {"wire round trip", TestWireRoundTrip},
        {"radial deadzone", TestDeadzone},
        {"sideways controller", TestSideways},
        {"input translation", TestInputTranslation},
        {"port assigner", TestAssigner},
        {"slot patch", TestSlotPatch},
        {"guest scope", TestGuestScope},
        {"scope return stack", TestScopeReturnStack},
        {"scope orphans", TestScopeOrphans},
        {"call chain, spawn after init", TestCallChainSpawn},
        {"call chain, guards", TestCallChainGuards},
        {"port router", TestRouter},
        {"look-at matrix", TestLookAt},
        {"shared camera, one player", TestSharedCameraSingle},
        {"shared camera, framing", TestSharedCameraFraming},
        {"shared camera, rescue", TestSharedCameraRescue},
        {"shared camera, equal anchor shift", TestSharedCameraEqualAndAnchorShift},
        {"shared camera, determinism", TestSharedCameraDeterminism},
        {"shared camera, jitter telemetry", TestSharedCameraJitterTelemetry},
        {"checksums and desync monitor", TestChecksums},
        {"input ring window", TestInputRingWindow},
        {"packet validation", TestPacketValidation},
        {"lockstep, clean link", TestLockstepClean},
        {"lockstep, LAN-like link", TestLockstepLanLike},
        {"lockstep, lossy link", TestLockstepLossy},
        {"lockstep, heavy loss", TestLockstepHeavyLoss},
    };
    for (const Case& c : cases) {
        const int before = gFailures;
        std::printf("%s\n", c.Name);
        c.Fn();
        std::printf("  %s\n", gFailures == before ? "ok" : "FAILED");
    }
    std::printf("%d checks, %d failures\n", gChecks, gFailures);
    return gFailures == 0 ? 0 : 1;
}
