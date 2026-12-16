#include "ctr_sm3dl_cheats.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <unordered_map>

namespace {

using namespace Sm3dlNativeGame;

int gFailures = 0;

void Require(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        ++gFailures;
    }
}

struct FakeMemory {
    std::unordered_map<uint32_t, uint8_t> Bytes;
    uint64_t Reads = 0;
    uint64_t Writes = 0;

    void MapRange(uint32_t start, size_t size) {
        for (size_t i = 0; i < size; ++i) {
            Bytes.try_emplace(start + static_cast<uint32_t>(i), uint8_t{0U});
        }
    }

    bool IsMapped(uint32_t addr, size_t size) const noexcept {
        for (size_t i = 0; i < size; ++i) {
            if (!Bytes.contains(addr + static_cast<uint32_t>(i))) return false;
        }
        return true;
    }

    bool Read8(uint32_t addr, uint8_t* out) noexcept {
        ++Reads;
        const auto it = Bytes.find(addr);
        if (it == Bytes.end()) return false;
        *out = it->second;
        return true;
    }

    bool Read16(uint32_t addr, uint16_t* out) noexcept {
        ++Reads;
        uint8_t b[2]{};
        for (uint32_t i = 0; i < 2U; ++i) {
            const auto it = Bytes.find(addr + i);
            if (it == Bytes.end()) return false;
            b[i] = it->second;
        }
        std::memcpy(out, b, sizeof(b));
        return true;
    }

    bool Read32(uint32_t addr, uint32_t* out) noexcept {
        ++Reads;
        uint8_t b[4]{};
        for (uint32_t i = 0; i < 4U; ++i) {
            const auto it = Bytes.find(addr + i);
            if (it == Bytes.end()) return false;
            b[i] = it->second;
        }
        std::memcpy(out, b, sizeof(b));
        return true;
    }

    bool WriteHostBytes(uint32_t addr, std::span<const uint8_t> data) noexcept {
        ++Writes;
        for (size_t i = 0; i < data.size(); ++i) {
            if (!Bytes.contains(addr + static_cast<uint32_t>(i))) return false;
        }
        for (size_t i = 0; i < data.size(); ++i) {
            Bytes[addr + static_cast<uint32_t>(i)] = data[i];
        }
        return true;
    }

    void PutU32(uint32_t addr, uint32_t v) {
        MapRange(addr, 4U);
        std::array<uint8_t, 4> b{};
        std::memcpy(b.data(), &v, sizeof(v));
        for (size_t i = 0; i < 4U; ++i) Bytes[addr + static_cast<uint32_t>(i)] = b[i];
    }
    void PutS32(uint32_t addr, int32_t v) {
        uint32_t u = 0;
        std::memcpy(&u, &v, sizeof(u));
        PutU32(addr, u);
    }
    void PutS16(uint32_t addr, int16_t v) {
        MapRange(addr, 2U);
        std::array<uint8_t, 2> b{};
        std::memcpy(b.data(), &v, sizeof(v));
        Bytes[addr] = b[0];
        Bytes[addr + 1U] = b[1];
    }
    void PutU8(uint32_t addr, uint8_t v) {
        Bytes[addr] = v;
    }
    int16_t GetS16(uint32_t addr) const {
        uint8_t b[2]{Bytes.at(addr), Bytes.at(addr + 1U)};
        int16_t v = 0;
        std::memcpy(&v, b, sizeof(v));
        return v;
    }
    int32_t GetS32(uint32_t addr) const {
        uint8_t b[4]{Bytes.at(addr), Bytes.at(addr + 1U), Bytes.at(addr + 2U), Bytes.at(addr + 3U)};
        int32_t v = 0;
        std::memcpy(&v, b, sizeof(v));
        return v;
    }
    uint8_t GetU8(uint32_t addr) const { return Bytes.at(addr); }
};

struct SyntheticSm3dl {
    FakeMemory Mem;
    uint32_t FileSlot1 = 0x09001000U + 1U * CtrSm3dlCheats::kFileStride;
    uint32_t SceneState = 0x09002000U;

    explicit SyntheticSm3dl(size_t buildIndex) {
        for (const auto& [addr, word] : CtrSm3dlCheats::kKnownBuilds[buildIndex].Words) {
            Mem.PutU32(addr, word);
        }
        const uint32_t app = 0x08100000U;
        const uint32_t a1 = 0x08200000U;
        const uint32_t a2 = 0x08300000U;
        const uint32_t a3 = 0x08400000U;
        const uint32_t gameSys = 0x08500000U;
        const uint32_t holder = 0x08600000U;
        const uint32_t fileArray = 0x09001000U;
        Mem.PutU32(CtrSm3dlCheats::kAppGlobalPtr, app);
        Mem.PutU32(app + 0x14U, a1);
        Mem.PutU32(a1 + 0x1CU, a2);
        Mem.PutU32(a2 + 0x90U, a3);
        Mem.PutU32(a3 + 0x1B0U, gameSys);
        Mem.PutU32(gameSys + 0x20U, holder);
        Mem.PutU32(gameSys + 0x24U, SceneState);
        Mem.PutU32(holder + 0x04U, fileArray);
        Mem.PutU32(holder + 0x08U, 1U); // slot 1 active
        Mem.MapRange(fileArray, CtrSm3dlCheats::kFileStride * 3U);
        Mem.MapRange(SceneState, 0x40U);

        // Initial gameplay state inside a course.
        Mem.PutS16(FileSlot1 + 0x3EU, 5);   // 5 lives
        Mem.PutU8(FileSlot1 + 0x04U, 12U);  // 12 file coins
        Mem.PutU8(FileSlot1 + 0x08U, 0U);   // no reserve item
        Mem.PutS32(SceneState + 0x00U, 12); // 12 course coins
        Mem.PutS32(SceneState + 0x08U, 0);  // no course reserve item
        Mem.PutS32(SceneState + 0x18U, 4400); // 200 seconds remaining (22 ticks/s)
        Mem.PutS32(SceneState + 0x20U, 1);  // in course
    }
};

} // namespace

int main() {
    // 1. Default config (all off) performs zero reads and zero writes.
    {
        SyntheticSm3dl sim(0U);
        CtrSm3dlCheats cheats;
        CtrSm3dlCheatConfig off{};
        Require(!off.AnyEnabled(), "default cheat config must have AnyEnabled == false");
        cheats.Update(sim.Mem, off);
        Require(sim.Mem.Reads == 0U && sim.Mem.Writes == 0U,
                "disabled cheats must not read or write guest memory");
        Require(!cheats.GetStats().SignatureChecked,
                "disabled cheats must not even probe signature");
    }

    // 2. Both EUR/JPN (build 0) and USA (build 1) verify and apply all cheats cleanly.
    for (size_t build = 0U; build < 2U; ++build) {
        SyntheticSm3dl sim(build);
        CtrSm3dlCheats cheats;
        CtrSm3dlCheatConfig cfg{};
        cfg.InfiniteLives = true;
        cfg.InfiniteCoins = true;
        cfg.FreezeTimer = true;
        cfg.ReserveItem = 3U; // Super Leaf

        cheats.Update(sim.Mem, cfg);
        Require(cheats.GetStats().SignatureMatches, "known build must match signature");
        Require(sim.Mem.GetS16(sim.FileSlot1 + 0x3EU) == 99, "infinite lives must raise 5 -> 99");
        Require(sim.Mem.GetU8(sim.FileSlot1 + 0x04U) == 99U, "infinite coins must set file coins to 99");
        Require(sim.Mem.GetS32(sim.SceneState + 0x00U) == 99, "infinite coins must set course coins to 99");
        Require(sim.Mem.GetU8(sim.FileSlot1 + 0x08U) == 3U, "reserve item must set file reserve item");
        Require(sim.Mem.GetS32(sim.SceneState + 0x08U) == 3, "reserve item must set course reserve item");
        Require(sim.Mem.GetS32(sim.SceneState + 0x18U) == 4400, "first timer observation latches 4400");

        // Simulate timer ticking down -> frozen back to 4400.
        sim.Mem.PutS32(sim.SceneState + 0x18U, 4378);
        cheats.Update(sim.Mem, cfg);
        Require(sim.Mem.GetS32(sim.SceneState + 0x18U) == 4400, "frozen timer must restore latched 4400");

        // Simulate +clock pickup raising timer -> latch rises cleanly to 6600.
        sim.Mem.PutS32(sim.SceneState + 0x18U, 6600);
        cheats.Update(sim.Mem, cfg);
        Require(sim.Mem.GetS32(sim.SceneState + 0x18U) == 6600, "clock pickup must raise latched timer");
        sim.Mem.PutS32(sim.SceneState + 0x18U, 6578);
        cheats.Update(sim.Mem, cfg);
        Require(sim.Mem.GetS32(sim.SceneState + 0x18U) == 6600, "timer stays frozen at raised 6600");

        // Lives above 99 (e.g. 250) must NOT be clamped downward.
        sim.Mem.PutS16(sim.FileSlot1 + 0x3EU, 250);
        cheats.Update(sim.Mem, cfg);
        Require(sim.Mem.GetS16(sim.FileSlot1 + 0x3EU) == 250, "infinite lives must preserve >99 lives");

        // Leaving course resets timer latch cleanly.
        sim.Mem.PutS32(sim.SceneState + 0x20U, 0);
        cheats.Update(sim.Mem, cfg);
        sim.Mem.PutS32(sim.SceneState + 0x20U, 1);
        sim.Mem.PutS32(sim.SceneState + 0x18U, 2200);
        cheats.Update(sim.Mem, cfg);
        Require(sim.Mem.GetS32(sim.SceneState + 0x18U) == 2200, "new course latches fresh timer 2200");
    }

    // 3. Unknown build fails signature check and never writes guest memory.
    {
        FakeMemory unknown;
        unknown.PutU32(CtrSm3dlCheats::kAppGlobalPtr, 0x08100000U);
        CtrSm3dlCheats cheats;
        CtrSm3dlCheatConfig cfg{};
        cfg.InfiniteLives = true;
        cheats.Update(unknown, cfg);
        Require(cheats.GetStats().SignatureChecked && !cheats.GetStats().SignatureMatches,
                "unknown build must fail signature match");
        Require(unknown.Writes == 0U, "unknown build must never be written");
    }

    if (gFailures == 0) std::printf("ctr_sm3dl_cheats_tests: all passed\n");
    return gFailures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
