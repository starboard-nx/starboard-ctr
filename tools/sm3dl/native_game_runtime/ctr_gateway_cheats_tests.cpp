#include "ctr_gateway_cheats.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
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
    uint64_t Reads = 0U;
    uint64_t Writes = 0U;

    void MapRange(uint32_t start, size_t size) {
        for (size_t i = 0U; i < size; ++i) {
            Bytes.try_emplace(start + static_cast<uint32_t>(i), uint8_t{0U});
        }
    }

    bool IsMapped(uint32_t addr, size_t size) const noexcept {
        for (size_t i = 0U; i < size; ++i) {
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
        for (uint32_t i = 0U; i < 2U; ++i) {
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
        for (uint32_t i = 0U; i < 4U; ++i) {
            const auto it = Bytes.find(addr + i);
            if (it == Bytes.end()) return false;
            b[i] = it->second;
        }
        std::memcpy(out, b, sizeof(b));
        return true;
    }

    bool WriteHostBytes(uint32_t addr, std::span<const uint8_t> data) noexcept {
        ++Writes;
        for (size_t i = 0U; i < data.size(); ++i) {
            if (!Bytes.contains(addr + static_cast<uint32_t>(i))) return false;
        }
        for (size_t i = 0U; i < data.size(); ++i) {
            Bytes[addr + static_cast<uint32_t>(i)] = data[i];
        }
        return true;
    }

    void PutU32(uint32_t addr, uint32_t v) {
        MapRange(addr, 4U);
        std::array<uint8_t, 4> b{};
        std::memcpy(b.data(), &v, sizeof(v));
        for (size_t i = 0U; i < 4U; ++i) Bytes[addr + static_cast<uint32_t>(i)] = b[i];
    }
    void PutU16(uint32_t addr, uint16_t v) {
        MapRange(addr, 2U);
        Bytes[addr] = static_cast<uint8_t>(v & 0xFFU);
        Bytes[addr + 1U] = static_cast<uint8_t>((v >> 8U) & 0xFFU);
    }
    void PutU8(uint32_t addr, uint8_t v) {
        MapRange(addr, 1U);
        Bytes[addr] = v;
    }
    uint32_t GetU32(uint32_t addr) {
        uint32_t v = 0U;
        (void)Read32(addr, &v);
        return v;
    }
    uint16_t GetU16(uint32_t addr) {
        uint16_t v = 0U;
        (void)Read16(addr, &v);
        return v;
    }
    uint8_t GetU8(uint32_t addr) {
        uint8_t v = 0U;
        (void)Read8(addr, &v);
        return v;
    }
};

} // namespace

int main() {
    // 1. Parser skips empty section dividers, preserves {notes}, and flags static .text writes.
    {
        const char* sample = R"(
************************************
Sample Cheat List
************************************

[++Section Divider++]

[Max Lives]
D3000000 00000000
603E1300 00000000
B03E1300 00000000
DC000000 00000010
10000004 00000456
D2000000 00000000
{
Gives 1110 lives.\n
Works immediately.
}

[(L+Down) Give Coins]
DD000000 00000280
28001000 00000063
D2000000 00000000

[Static Code Patch]
00123456 EA000003

[Loop And Block Write]
D5000000 0000000A
D3000000 08002000
C0000000 00000002
D6000000 00000000
D4000000 00000001
D1000000 00000000
D2000000 00000000
E8002100 00000006
11223344 55667788
D2000000 00000000

[--]
)";
        CtrGatewayCheats engine;
        engine.LoadFromTextForTests(sample, 0x00100000U, 0x00399000U);
        Require(engine.Entries().size() == 4U, "must parse 4 non-empty cheats and skip dividers");
        Require(engine.Entries()[0].Name == "Max Lives", "first cheat name matches");
        Require(engine.Entries()[0].Description == "Gives 1110 lives. Works immediately.",
                "multi-line note parsed cleanly");
        Require(!engine.Entries()[0].StaticCodePatch, "RAM pointer cheat is not a code patch");
        Require(engine.Entries()[2].StaticCodePatch, "direct .text write flagged as StaticCodePatch");

        // Zero-touch when all cheats are disabled.
        FakeMemory mem;
        mem.PutU32(0x003E1300U, 0x08000100U);
        mem.MapRange(0x08000100U, 0x40U);
        mem.MapRange(0x08001000U, 0x10U);
        mem.MapRange(0x08002000U, 0x200U);
        mem.PutU32(0x00123456U, 0x0A000003U);
        engine.Update(mem, 0U);
        Require(mem.Reads == 0U && mem.Writes == 0U, "disabled gateway cheats must not touch guest RAM");

        // Enable Max Lives: pointer chase 0x003E1300 -> 0x08000100 + 0x10 + 0x04 = 0x08000114 -> 0x0456.
        engine.SetEnabled(0U, true);
        engine.Update(mem, 0U);
        Require(mem.GetU16(0x08000114U) == 0x0456U, "pointer + DC offset 16-bit write must succeed");

        // Enable (L+Down) Give Coins: must not fire without L+Down (0x0280), must fire with L+Down.
        engine.SetEnabled(1U, true);
        engine.Update(mem, 0x00000200U); // L only
        Require(mem.GetU8(0x08001000U) == 0U, "DD hotkey must not trigger on partial button press");
        engine.Update(mem, 0x00000280U); // L + Down
        Require(mem.GetU8(0x08001000U) == 99U, "DD hotkey must trigger when all buttons held");

        // Static .text patch must be refused safely and set HitCodePatch.
        engine.SetEnabled(2U, true);
        engine.Update(mem, 0U);
        Require(mem.GetU32(0x00123456U) == 0x0A000003U, "writes to .text segment must be refused");
        Require(engine.Entries()[2].HitCodePatch, "refused .text write must set HitCodePatch");

        // Loop (C0/D6/D4/D1) + E-type block write.
        engine.SetEnabled(3U, true);
        engine.Update(mem, 0U);
        Require(mem.GetU32(0x08002000U) == 10U &&
                mem.GetU32(0x08002004U) == 11U &&
                mem.GetU32(0x08002008U) == 12U,
                "C0/D6/D4/D1 loop must write 3 consecutive incremented words");
        Require(mem.GetU8(0x08002100U) == 0x44U &&
                mem.GetU8(0x08002103U) == 0x11U &&
                mem.GetU8(0x08002104U) == 0x88U &&
                mem.GetU8(0x08002105U) == 0x77U &&
                mem.GetU8(0x08002106U) == 0x00U,
                "E-type block write must copy exact byte length");
    }

    // 2. Pointer-chased .text write (KimDebroye style) is caught and refused at runtime.
    {
        const char* ptrCodePatch = R"(
[Pointer Code Patch]
B01007B0 00000000
0001385C E5802018
D2000000 00000000
)";
        CtrGatewayCheats engine;
        engine.LoadFromTextForTests(ptrCodePatch, 0x00100000U, 0x00399000U);
        engine.SetEnabled(0U, true);
        FakeMemory mem;
        mem.PutU32(0x001007B0U, 0x00248000U);
        mem.PutU32(0x0025B85CU, 0xE5801018U);
        engine.Update(mem, 0U);
        Require(mem.GetU32(0x0025B85CU) == 0xE5801018U, "pointer-chased .text write must be refused");
        Require(engine.Entries()[0].HitCodePatch, "pointer-chased .text write must flag HitCodePatch");
    }

    // 3. Automatic regional TitleID discovery & wrong-region detection.
    {
        const auto tmp = std::filesystem::temp_directory_path() / "starboard_gw_cheat_test";
        std::filesystem::remove_all(tmp);
        std::filesystem::create_directories(tmp / "cheats");
        {
            std::ofstream f(tmp / "cheats" / "0004000000054000.txt");
            f << "[USA Cheat]\n28000000 00000001\n";
        }
        // EUR title ID should NOT load USA file, and should report MismatchedTitleIdFiles == 1.
        const auto eurDisc = CtrGatewayCheats::DiscoverCheatFile(
            tmp / "cheats", tmp / "cheats.txt", uint64_t{0x0004000000053F00ULL});
        Require(eurDisc.SelectedFile.empty(), "EUR must not load USA TitleID cheat file");
        Require(eurDisc.MismatchedTitleIdFiles == 1U, "must report mismatched TitleID file count");

        // USA title ID matches 0004000000054000.txt automatically.
        const auto usaDisc = CtrGatewayCheats::DiscoverCheatFile(
            tmp / "cheats", tmp / "cheats.txt", uint64_t{0x0004000000054000ULL});
        Require(usaDisc.SelectedFile.filename() == "0004000000054000.txt",
                "USA must automatically select matching TitleID file");

        // Generic cheats.txt works as fallback when no TitleID file matches.
        {
            std::ofstream f(tmp / "cheats" / "cheats.txt");
            f << "[Fallback Cheat]\n28000000 00000002\n";
        }
        const auto eurFallback = CtrGatewayCheats::DiscoverCheatFile(
            tmp / "cheats", tmp / "cheats.txt", uint64_t{0x0004000000053F00ULL});
        Require(eurFallback.SelectedFile.filename() == "cheats.txt",
                "cheats.txt must serve as fallback when TitleID file absent");
        std::filesystem::remove_all(tmp);
    }

    if (gFailures == 0) std::printf("ctr_gateway_cheats_tests: all passed\n");
    return gFailures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
