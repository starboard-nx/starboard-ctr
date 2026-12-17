// Tests of the Thumb interpreter (ctr_thumb_interpreter.cpp):
// 1. Random Thumb-1 sequences replayed from ctr_thumb_vectors.json, recorded
//    on qemu-arm -cpu arm11mpcore by ctr_thumb_vectors.py: registers, flags
//    and every byte of the 4 KiB buffer they read and write must match.
// 2. Hand-written cases for what the random sequences leave out: calls and
//    returns between Thumb and ARM state, SVC, faults, the budget, and the
//    encodings that stop the interpreter.
//
// Usage: ctr_thumb_interpreter_tests [ctr_thumb_vectors.json]
#include "ctr_thumb_interpreter.h"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#ifndef CTR_THUMB_VECTORS
#define CTR_THUMB_VECTORS "ctr_thumb_vectors.json"
#endif

using Sm3dlNativeGame::CtrThumbStop;
using Sm3dlNativeGame::RunCtrThumb;
using sm3dl::recomp::a32::GuestState;

namespace {

int gFailures = 0;

void Require(bool condition, const std::string& what) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++gFailures;
    }
}

// Byte-addressed memory of a few regions; anything else faults.
class FakeMemory final : public sm3dl::recomp::a32::MemoryBus {
  public:
    void Map(uint32_t base, std::vector<uint8_t> bytes) { mRegions[base] = std::move(bytes); }

    bool Read8(uint32_t address, uint8_t* value) override {
        uint8_t* p = At(address, 1);
        if (p == nullptr) return false;
        *value = *p;
        return true;
    }
    bool Read16(uint32_t address, uint16_t* value) override {
        uint8_t* p = At(address, 2);
        if (p == nullptr) return false;
        *value = static_cast<uint16_t>(p[0] | (p[1] << 8));
        return true;
    }
    bool Read32(uint32_t address, uint32_t* value) override {
        uint8_t* p = At(address, 4);
        if (p == nullptr) return false;
        *value = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
                 (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
        return true;
    }
    bool Write8(uint32_t address, uint8_t value) override {
        uint8_t* p = At(address, 1);
        if (p == nullptr) return false;
        *p = value;
        return true;
    }
    bool Write16(uint32_t address, uint16_t value) override {
        uint8_t* p = At(address, 2);
        if (p == nullptr) return false;
        p[0] = static_cast<uint8_t>(value);
        p[1] = static_cast<uint8_t>(value >> 8);
        return true;
    }
    bool Write32(uint32_t address, uint32_t value) override {
        uint8_t* p = At(address, 4);
        if (p == nullptr) return false;
        for (int i = 0; i < 4; ++i) p[i] = static_cast<uint8_t>(value >> (8 * i));
        return true;
    }
    const std::vector<uint8_t>& Region(uint32_t base) const { return mRegions.at(base); }

  private:
    uint8_t* At(uint32_t address, uint32_t size) {
        auto it = mRegions.upper_bound(address);
        if (it == mRegions.begin()) return nullptr;
        --it;
        const uint64_t offset = uint64_t{address} - it->first;
        if (offset + size > it->second.size()) return nullptr;
        return it->second.data() + offset;
    }
    std::map<uint32_t, std::vector<uint8_t>> mRegions;
};

std::vector<uint8_t> FromHex(const std::string& hex) {
    std::vector<uint8_t> out(hex.size() / 2);
    for (size_t i = 0; i < out.size(); ++i) out[i] = static_cast<uint8_t>(std::stoul(hex.substr(i * 2, 2), nullptr, 16));
    return out;
}

std::vector<uint8_t> Halfwords(std::initializer_list<uint16_t> code) {
    std::vector<uint8_t> out;
    for (uint16_t h : code) {
        out.push_back(static_cast<uint8_t>(h));
        out.push_back(static_cast<uint8_t>(h >> 8));
    }
    return out;
}

int ReplayVectors(const char* path) {
    std::ifstream file(path);
    if (!file) {
        std::fprintf(stderr, "no vectors at %s\n", path);
        return -1;
    }
    const nlohmann::json doc = nlohmann::json::parse(file);
    const uint32_t bufferBase = doc.at("buffer_base").get<uint32_t>();
    const std::vector<uint8_t> image = FromHex(doc.at("buffer_image").get<std::string>());
    int index = 0;
    for (const auto& c : doc.at("cases")) {
        FakeMemory memory;
        memory.Map(bufferBase, image);
        const uint32_t codeBase = c.at("code_base").get<uint32_t>();
        memory.Map(codeBase, FromHex(c.at("code").get<std::string>()));
        GuestState state{};
        const auto in = c.at("regs_in").get<std::vector<uint32_t>>();
        for (size_t r = 0; r < in.size() && r < 15; ++r) state.r[r] = in[r];
        state.r[15] = codeBase | 1U;
        state.cpsr = c.at("flags_in").get<uint32_t>() | 0x10U;
        const auto run = RunCtrThumb(state, memory, 100000);
        const std::string name = "vector case " + std::to_string(index);
        Require(run.Stop == CtrThumbStop::ArmState, name + ": did not return to ARM state");
        Require(state.r[15] == (in[14] & ~3U), name + ": return address");
        const auto out = c.at("regs_out").get<std::vector<uint32_t>>();
        for (size_t r = 0; r < 15; ++r) {
            if (state.r[r] != out[r]) {
                char text[96];
                std::snprintf(text, sizeof(text), ": r%zu = %08X, qemu %08X", r, state.r[r], out[r]);
                Require(false, name + text);
            }
        }
        const uint32_t flags = c.at("flags_out").get<uint32_t>();
        if ((state.cpsr & 0xF0000000U) != flags) {
            char text[96];
            std::snprintf(text, sizeof(text), ": flags %08X, qemu %08X", state.cpsr & 0xF0000000U, flags);
            Require(false, name + text);
        }
        Require((state.cpsr & 0x20U) == 0U, name + ": T bit left set in ARM state");
        std::vector<uint8_t> expected = image;
        for (const auto& change : c.at("memory_changes")) {
            expected[change.at(0).get<size_t>()] = change.at(1).get<uint8_t>();
        }
        const auto& actual = memory.Region(bufferBase);
        for (size_t i = 0; i < expected.size(); ++i) {
            if (actual[i] != expected[i]) {
                char text[96];
                std::snprintf(text, sizeof(text), ": buffer +0x%zX = %02X, qemu %02X", i, actual[i], expected[i]);
                Require(false, name + text);
                break;
            }
        }
        ++index;
    }
    return index;
}

constexpr uint32_t kCode = 0x00100000U;
constexpr uint32_t kStack = 0x00200000U;

FakeMemory Program(std::initializer_list<uint16_t> code) {
    FakeMemory memory;
    std::vector<uint8_t> bytes = Halfwords(code);
    bytes.resize(0x100, 0);
    memory.Map(kCode, bytes);
    memory.Map(kStack - 0x100, std::vector<uint8_t>(0x200, 0));
    return memory;
}

GuestState At(uint32_t pc) {
    GuestState state{};
    state.r[13] = kStack;
    state.r[15] = pc;
    return state;
}

void HandWritten() {
    // BL to a Thumb routine and its BX LR back; then BX to ARM state.
    {
        // 0: bl +6 (to 0x0A) | 4: movs r1, #7 | 6: bx r2 | 8: (pad) | A: movs r0, #5 | C: bx lr
        FakeMemory memory = Program({0xF000, 0xF803, 0x2107, 0x4710, 0x0000, 0x2005, 0x4770});
        GuestState state = At(kCode | 1U);
        state.r[2] = 0x00300000U; // ARM target (even)
        const auto run = RunCtrThumb(state, memory, 100);
        Require(run.Stop == CtrThumbStop::ArmState && state.r[15] == 0x00300000U, "BX to ARM state");
        Require(state.r[0] == 5U && state.r[1] == 7U, "BL into a Thumb routine and back");
        Require(state.r[14] == ((kCode + 4U) | 1U), "BL leaves LR at the next instruction | 1");
        Require(run.Instructions == 6U, "instruction count");
    }
    // BLX pair to ARM state: target word-aligned, LR = next | 1.
    {
        // 0: bl prefix #0 | 2: blx suffix #4 -> (0x100004 + 8) & ~3 = 0x10000C
        FakeMemory memory = Program({0xF000, 0xE804});
        GuestState state = At(kCode | 1U);
        const auto run = RunCtrThumb(state, memory, 10);
        Require(run.Stop == CtrThumbStop::ArmState && state.r[15] == kCode + 0x0CU, "BLX pair to ARM");
        Require(state.r[14] == ((kCode + 4U) | 1U), "BLX pair LR");
    }
    // BLX register to Thumb and to ARM; BX with bit 0 stays in Thumb.
    {
        // 0: blx r3 (Thumb, odd) | 2: bx r4 | 4: movs r0, #9 | 6: bx lr
        FakeMemory memory = Program({0x4798, 0x4720, 0x2009, 0x4770});
        GuestState state = At(kCode | 1U);
        state.r[3] = (kCode + 4U) | 1U;
        state.r[4] = 0x00400000U;
        const auto run = RunCtrThumb(state, memory, 10);
        Require(run.Stop == CtrThumbStop::ArmState && state.r[15] == 0x00400000U && state.r[0] == 9U,
                "BLX register into Thumb, BX LR back, BX to ARM");
    }
    // POP {pc}: an odd value stays in Thumb, an even one goes to ARM.
    {
        // 0: push {r0, lr} | 2: pop {r1, pc} (pc = r? pushed lr)
        FakeMemory memory = Program({0xB501, 0xBD02});
        GuestState state = At(kCode | 1U);
        state.r[0] = 0x1234U;
        state.r[14] = 0x00500000U;
        auto run = RunCtrThumb(state, memory, 10);
        Require(run.Stop == CtrThumbStop::ArmState && state.r[15] == 0x00500000U && state.r[1] == 0x1234U &&
                    state.r[13] == kStack,
                "POP {pc} with an even value goes to ARM state");
        FakeMemory again = Program({0xB501, 0xBD02, 0x2042, 0x4770});
        GuestState thumb = At(kCode | 1U);
        thumb.r[14] = (kCode + 4U) | 1U; // returns into this code at "movs r0, #0x42"
        thumb.r[2] = 0;
        run = RunCtrThumb(thumb, again, 3);
        Require(run.Stop == CtrThumbStop::InstructionLimit && thumb.r[0] == 0x42U &&
                    thumb.r[15] == ((kCode + 6U) | 1U),
                "POP {pc} with an odd value stays in Thumb; budget stop points at the next instruction");
    }
    // SVC: stops at the SVC with its immediate; the caller resumes at + 2.
    {
        FakeMemory memory = Program({0x2001, 0xDF2A, 0x2002});
        GuestState state = At(kCode | 1U);
        const auto run = RunCtrThumb(state, memory, 10);
        Require(run.Stop == CtrThumbStop::Svc && run.Detail == 0x2AU && state.r[15] == ((kCode + 2U) | 1U) &&
                    state.r[0] == 1U,
                "SVC stop");
        state.r[15] += 2U;
        const auto resumed = RunCtrThumb(state, memory, 1);
        Require(resumed.Stop == CtrThumbStop::InstructionLimit && state.r[0] == 2U, "resume after SVC");
    }
    // A load from unmapped memory: stop at the load, register unchanged.
    {
        FakeMemory memory = Program({0x6808}); // ldr r0, [r1]
        GuestState state = At(kCode | 1U);
        state.r[0] = 0xAAAAAAAAU;
        state.r[1] = 0x00900000U;
        const auto run = RunCtrThumb(state, memory, 10);
        Require(run.Stop == CtrThumbStop::MemoryFault && run.Detail == 0x00900000U &&
                    state.r[15] == (kCode | 1U) && state.r[0] == 0xAAAAAAAAU,
                "memory fault");
    }
    // POP from unmapped memory writes nothing.
    {
        FakeMemory memory = Program({0xBC03}); // pop {r0, r1}
        GuestState state = At(kCode | 1U);
        state.r[13] = 0x00900000U;
        state.r[0] = 1U;
        const auto run = RunCtrThumb(state, memory, 10);
        Require(run.Stop == CtrThumbStop::MemoryFault && state.r[0] == 1U && state.r[13] == 0x00900000U,
                "faulting POP leaves registers and SP");
    }
    // Encodings that stop: UDF, SETEND, BKPT, REV's unallocated form, a BLX suffix with bit 0 set.
    {
        const struct {
            uint16_t Code;
            CtrThumbStop Stop;
            const char* Name;
        } stops[] = {
            {0xDE01, CtrThumbStop::Undefined, "UDF"},
            {0xB658, CtrThumbStop::Undefined, "SETEND BE"},
            {0xBE07, CtrThumbStop::Breakpoint, "BKPT"},
            {0xBA80, CtrThumbStop::Undefined, "REV unallocated"},
            {0xE801, CtrThumbStop::Undefined, "BLX suffix with bit 0"},
        };
        for (const auto& s : stops) {
            FakeMemory memory = Program({s.Code});
            GuestState state = At(kCode | 1U);
            const auto run = RunCtrThumb(state, memory, 10);
            Require(run.Stop == s.Stop && state.r[15] == (kCode | 1U), std::string("stop: ") + s.Name);
        }
        FakeMemory memory = Program({0xBE07});
        GuestState state = At(kCode | 1U);
        Require(RunCtrThumb(state, memory, 10).Detail == 7U, "BKPT immediate");
    }
    // CPS does nothing in user mode; the T bit is set while in Thumb.
    {
        FakeMemory memory = Program({0xB672, 0x2003}); // cpsid i; movs r0, #3
        GuestState state = At(kCode | 1U);
        const auto run = RunCtrThumb(state, memory, 2);
        Require(run.Stop == CtrThumbStop::InstructionLimit && state.r[0] == 3U && (state.cpsr & 0x20U) != 0U,
                "CPS and the T bit");
    }
    // Typical entry pattern: ARM BLX <imm> lands on a Thumb routine that ends with BX LR.
    {
        FakeMemory memory = Program({0xB510, 0x2000, 0xBD10}); // push {r4, lr}; movs r0, #0; pop {r4, pc}
        GuestState state = At(kCode | 1U);
        state.r[14] = 0x00100014U; // ARM return address after the BLX at 0x100010
        state.r[0] = 0x55U;
        const auto run = RunCtrThumb(state, memory, 10);
        Require(run.Stop == CtrThumbStop::ArmState && state.r[15] == 0x00100014U && state.r[0] == 0U &&
                    state.r[13] == kStack,
                "Thumb routine returning to an ARM caller");
    }
}

} // namespace

int main(int argc, char** argv) {
    HandWritten();
    const int replayed = ReplayVectors(argc > 1 ? argv[1] : CTR_THUMB_VECTORS);
    if (replayed < 0) {
        ++gFailures;
    }
    if (gFailures == 0) {
        std::printf("ctr_thumb_interpreter_tests: all passed (%d qemu vectors)\n", replayed);
    }
    return gFailures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
