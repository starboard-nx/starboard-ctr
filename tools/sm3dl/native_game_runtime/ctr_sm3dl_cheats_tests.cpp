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

    bool Write32(uint32_t addr, uint32_t val) noexcept {
        std::array<uint8_t, 4> b{};
        std::memcpy(b.data(), &val, sizeof(val));
        return WriteHostBytes(addr, b);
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
        // 4. Custom reserve items (Super Star = 6, Propeller Box = 7) patch vtables,
        //    use native slot 1, route stage init & drops cleanly, and restore on off.
        {
            const auto& info = CtrSm3dlCheats::kKnownBuilds[build];
            sim.Mem.PutU32(info.PartsMakeActorDeadSlot, info.PartsMakeActorDeadPc);
            sim.Mem.PutU32(info.KinokoAppearFromStockSlot, info.KinokoAppearFromStockPc);
            sim.Mem.PutU32(info.ItemStockModelTableSlot0, info.KinokoSuperStr);

            CtrSm3dlCheats customCheats;
            CtrSm3dlCheatConfig starCfg{};
            starCfg.ReserveItem = CtrSm3dlCheats::kReserveSuperStar;
            customCheats.Update(sim.Mem, starCfg);
            Require(sim.Mem.GetU8(sim.FileSlot1 + 0x08U) == CtrSm3dlCheats::kReserveMushroom,
                    "Super Star must ride native slot 1 in active file");
            Require(sim.Mem.GetS32(sim.SceneState + 0x08U) == CtrSm3dlCheats::kReserveMushroom,
                    "Super Star must ride native slot 1 in scene state");
            uint32_t partsSlot = 0U, kinokoSlot = 0U;
            sim.Mem.Read32(info.PartsMakeActorDeadSlot, &partsSlot);
            sim.Mem.Read32(info.KinokoAppearFromStockSlot, &kinokoSlot);
            Require(partsSlot == CtrSm3dlCheats::kStageInitPrePc,
                    "PartsModel::makeActorDead slot must redirect to kStageInitPrePc");
            Require(kinokoSlot == CtrSm3dlCheats::kReserveDropPrePc,
                    "KinokoSuper::appearFromStock slot must redirect to kReserveDropPrePc");

            struct FakeState { std::array<uint32_t, 16> r{}; };
            FakeState st{};
            const uint32_t kStack = 0x0FFFF800U;
            sim.Mem.MapRange(kStack - 0x100U, 0x100U);
            const uint32_t kInitInfo = 0x09100000U;
            const uint32_t kItemGen = 0x09200000U;
            const uint32_t kItemStockRaw = 0x09201008U;
            const uint32_t kProp0 = 0x09300000U;
            const uint32_t kProp1 = 0x09300200U;
            sim.Mem.MapRange(kProp0, 0x80U);
            sim.Mem.MapRange(kProp1, 0x80U);
            sim.Mem.PutU32(kProp0, info.BlockPropellerVtable);
            sim.Mem.PutU32(kProp0 + 0x54U, 1U); // dead
            sim.Mem.PutU32(kProp1, info.BlockPropellerVtable);
            sim.Mem.PutU32(kProp1 + 0x54U, 1U); // dead

            // Drive stage-init trampoline end-to-end.
            st.r[13] = kStack;
            st.r[14] = info.ItemStockLayoutPartsDeadRetPc;
            st.r[4] = 0U;
            st.r[8] = kInitInfo;
            uint32_t next = 0U;
            Require(customCheats.ExecuteHook(CtrSm3dlCheats::kStageInitPrePc, st, sim.Mem, &next) &&
                    next == info.PartsMakeActorDeadPc, "stage init enters original makeActorDead");
            Require(customCheats.ExecuteHook(CtrSm3dlCheats::kStageInitAfterDeadPc, st, sim.Mem, &next) &&
                    next == info.GetSceneObjPc && st.r[0] == 10U, "queries ItemGenerator (10)");
            st.r[0] = kItemGen;
            Require(customCheats.ExecuteHook(CtrSm3dlCheats::kStageInitAfterGetGenPc, st, sim.Mem, &next) &&
                    next == info.GetSceneObjPc && st.r[0] == 18U, "queries ItemStock (18)");
            st.r[0] = kItemStockRaw;
            Require(customCheats.ExecuteHook(CtrSm3dlCheats::kStageInitAfterGetStockPc, st, sim.Mem, &next) &&
                    next == info.DeclareSuperStarPc && st.r[1] == (kItemStockRaw - 8U),
                    "declares SuperStar pool owned by ItemStock");
            Require(customCheats.ExecuteHook(CtrSm3dlCheats::kStageInitAfterDeclStarPc, st, sim.Mem, &next) &&
                    next == info.OperatorNewPc && st.r[0] == CtrSm3dlCheats::kBlockPropellerSize,
                    "allocates first BlockPropeller");
            st.r[0] = kProp0;
            Require(customCheats.ExecuteHook(CtrSm3dlCheats::kStageInitAfterNewPropPc, st, sim.Mem, &next) &&
                    next == info.BlockPropellerCtorPc, "constructs first BlockPropeller");
            Require(customCheats.ExecuteHook(CtrSm3dlCheats::kStageInitAfterCtorPropPc, st, sim.Mem, &next) &&
                    next == info.InitActorPc, "initialises first BlockPropeller");
            Require(customCheats.ExecuteHook(CtrSm3dlCheats::kStageInitAfterInitPropPc, st, sim.Mem, &next) &&
                    next == info.OperatorNewPc, "allocates second BlockPropeller");
            st.r[0] = kProp1;
            Require(customCheats.ExecuteHook(CtrSm3dlCheats::kStageInitAfterNewPropPc, st, sim.Mem, &next) &&
                    next == info.BlockPropellerCtorPc, "constructs second BlockPropeller");
            Require(customCheats.ExecuteHook(CtrSm3dlCheats::kStageInitAfterCtorPropPc, st, sim.Mem, &next) &&
                    next == info.InitActorPc, "initialises second BlockPropeller");
            Require(customCheats.ExecuteHook(CtrSm3dlCheats::kStageInitAfterInitPropPc, st, sim.Mem, &next) &&
                    next == info.ItemStockLayoutPartsDeadRetPc && st.r[13] == kStack,
                    "stage init restores stack and returns to ItemStockLayout::ctor");

            // Drop Super Star.
            st.r[13] = kStack;
            st.r[14] = info.UseStockItemAfterMushroomPc;
            st.r[5] = kItemStockRaw - 8U;
            Require(customCheats.ExecuteHook(CtrSm3dlCheats::kReserveDropPrePc, st, sim.Mem, &next) &&
                    next == info.AppearSuperStarPc, "Super Star drop calls appearSuperStar");
            Require(customCheats.ExecuteHook(CtrSm3dlCheats::kReserveDropPostPc, st, sim.Mem, &next) &&
                    next == info.UseStockItemAfterMushroomPc && st.r[13] == kStack,
                    "Super Star drop restores stack and returns");

            // Switch to Propeller Box and drop it.
            CtrSm3dlCheatConfig propCfg{};
            propCfg.ReserveItem = CtrSm3dlCheats::kReservePropellerBox;
            customCheats.Update(sim.Mem, propCfg);
            const uint32_t kPosAddr = 0x09400000U;
            sim.Mem.PutU32(kPosAddr + 0U, std::bit_cast<uint32_t>(10.0F));
            sim.Mem.PutU32(kPosAddr + 4U, std::bit_cast<uint32_t>(200.0F));
            sim.Mem.PutU32(kPosAddr + 8U, std::bit_cast<uint32_t>(30.0F));

            // Wire minimal HitSensorKeepers on PlayerActor and kProp0 so instant-equip
            // via BlockPropeller::receiveMsg(prop, 3, playerSensor, propBodySensor) is exercised.
            const uint32_t kPlayer = 0x09500000U;
            const uint32_t kPlayerKeeper = 0x09500100U;
            const uint32_t kPlayerArr = 0x09500120U;
            const uint32_t kPlayerSensor = 0x09500200U;
            const uint32_t kPropKeeper = 0x09500300U;
            const uint32_t kPropArr = 0x09500320U;
            const uint32_t kPropSensor = 0x09500400U;
            const uint32_t kBodyStr = 0x003BEF4CU;
            sim.Mem.PutU32(kPlayer + 0x30U, kPlayerKeeper);
            sim.Mem.PutU32(kPlayerKeeper + 0x04U, 1U);
            sim.Mem.PutU32(kPlayerKeeper + 0x08U, kPlayerArr);
            sim.Mem.PutU32(kPlayerArr, kPlayerSensor);
            sim.Mem.PutU32(kPlayerSensor + 0x04U, 1U); // al::isSensorPlayer == true
            sim.Mem.PutU32(kProp0 + 0x30U, kPropKeeper);
            sim.Mem.PutU32(kPropKeeper + 0x04U, 1U);
            sim.Mem.PutU32(kPropKeeper + 0x08U, kPropArr);
            sim.Mem.PutU32(kPropArr, kPropSensor);
            sim.Mem.PutU32(kPropSensor + 0x00U, kBodyStr);
            const char bodyName[] = "Body";
            for (uint32_t i = 0U; i < sizeof(bodyName); ++i) {
                sim.Mem.Bytes[kBodyStr + i] = static_cast<uint8_t>(bodyName[i]);
            }

            st.r[13] = kStack;
            st.r[14] = info.UseStockItemAfterMushroomPc;
            st.r[1] = kPosAddr;
            Require(customCheats.ExecuteHook(CtrSm3dlCheats::kReserveDropPrePc, st, sim.Mem, &next) &&
                    next == info.SetTransPc && st.r[0] == kProp0,
                    "Propeller drop positions ready BlockPropeller");
            Require(customCheats.ExecuteHook(CtrSm3dlCheats::kReserveDropAfterSetTransPc, st, sim.Mem, &next) &&
                    next == info.BlockPropellerAppearPc && st.r[0] == kProp0 &&
                    st.r[14] == CtrSm3dlCheats::kReserveDropAfterPropAppearPc,
                    "Propeller drop calls BlockPropeller::appear");
            Require(customCheats.ExecuteHook(CtrSm3dlCheats::kReserveDropAfterPropAppearPc, st, sim.Mem, &next) &&
                    next == info.GetPlayerActorPc &&
                    st.r[14] == CtrSm3dlCheats::kReserveDropAfterPropPlayerPc,
                    "Propeller drop queries PlayerActor after appear");
            st.r[0] = kPlayer;
            Require(customCheats.ExecuteHook(CtrSm3dlCheats::kReserveDropAfterPropPlayerPc, st, sim.Mem, &next) &&
                    next == info.BlockPropellerReceiveMsgPc && st.r[0] == kProp0 && st.r[1] == 3U &&
                    st.r[2] == kPlayerSensor && st.r[3] == kPropSensor &&
                    st.r[14] == CtrSm3dlCheats::kReserveDropPostPc,
                    "Propeller drop delivers PlayerTouch msg=3 to equip immediately");
            Require(customCheats.ExecuteHook(CtrSm3dlCheats::kReserveDropPostPc, st, sim.Mem, &next) &&
                    next == info.UseStockItemAfterMushroomPc && st.r[13] == kStack,
                    "Propeller drop restores stack and returns");

            // Turning cheats off cleanly restores both original vtable pointers.
            CtrSm3dlCheatConfig offCfg{};
            customCheats.Update(sim.Mem, offCfg);
            sim.Mem.Read32(info.PartsMakeActorDeadSlot, &partsSlot);
            sim.Mem.Read32(info.KinokoAppearFromStockSlot, &kinokoSlot);
            Require(partsSlot == info.PartsMakeActorDeadPc && kinokoSlot == info.KinokoAppearFromStockPc,
                    "disabling reserve cheat restores original vtable entries");
        }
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
