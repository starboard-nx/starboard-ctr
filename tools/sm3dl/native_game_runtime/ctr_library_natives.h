#pragma once

// Compiler library functions (RVCT/armcc) recognized by their bytes,
// not by address: they serve any CTR title built with the same
// library.
//
// Some routines of the RVCT floating-point library call an exception helper
// (__fpl_*) that reads a literal word right after the BL
// ("ldr r4, [lr], #4") and returns through a table of slots after it. Function
// discovery sees the literal word as an instruction and marks the CFG
// as open: the function stays out of the whole-AOT (external_functions) and, without an
// interpreter, the process stops at MissingBlock when calling it. Super Mario 3D
// Land: __aeabi_f2ulz at 0x003A0D38, called at the window boot.
//
// Each entry here is the exact sequence of A32 words at the start of the routine
// (up to before the first BL, whose offset depends on the address) and a
// native implementation with the same semantics, including that of the
// helper path (saturation), checked against the return table of the binary itself.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <span>
#include <utility>
#include <vector>

namespace Sm3dlNativeGame {

enum class CtrLibraryNative : uint8_t {
    // unsigned long long __aeabi_f2ulz(float): r0 = float bits; returns
    // r0:r1 (low:high). NaN and negatives -> 0; above 2^64 and +inf ->
    // 0xFFFFFFFFFFFFFFFF (slots 0 and 3 of the __fpl helper table).
    AeabiF2ulz,
    // long long __aeabi_f2lz(float): same helper and same word 0x806DB6DB.
    // NaN -> 0 (slot 0); |x| >= 2^63 and +-inf saturate to
    // INT64_MAX/INT64_MIN (slot 3: ~(r0 asr 31), high ^ 0x80000000).
    AeabiF2lz,
};

struct CtrLibraryNativeSignature {
    CtrLibraryNative Kind;
    const char* Name;
    std::span<const uint32_t> Words;
};

inline constexpr std::array<uint32_t, 19> kRvctAeabiF2ulzWords{
    0xE1B02BC0U, // asrs r2, r0, #23
    0xE1A03400U, // lsl r3, r0, #8
    0x13833102U, // orrne r3, r3, #0x80000000
    0x4A000007U, // bmi negative
    0xE27220BEU, // rsbs r2, r2, #0xbe
    0x3A00000BU, // blo helper (overflow, NaN)
    0xE1A01233U, // lsr r1, r3, r2
    0xE252C020U, // subs ip, r2, #0x20
    0x21A00C33U, // lsrhs r0, r3, ip
    0x3262C020U, // rsblo ip, r2, #0x20
    0x31A00C13U, // lsllo r0, r3, ip
    0xE12FFF1EU, // bx lr
    0xE1A0C080U, // lsl ip, r0, #1
    0xE35C047FU, // cmp ip, #0x7f000000
    0x2A000002U, // bhs helper
    0xE3A00000U, // mov r0, #0
    0xE3A01000U, // mov r1, #0
    0xE12FFF1EU, // bx lr
    0xE92D4010U, // push {r4, lr}  (segue BL __fpl_* + literal)
};

inline constexpr std::array<uint32_t, 26> kRvctAeabiF2lzWords{
    0xE1B02BC0U, // asrs r2, r0, #23
    0xE1A03400U, // lsl r3, r0, #8
    0x13833102U, // orrne r3, r3, #0x80000000
    0x4A000007U, // bmi negative
    0xE27220BEU, // rsbs r2, r2, #0xbe
    0x9A000012U, // bls helper (>= 2^63, +inf, NaN)
    0xE1A01233U, // lsr r1, r3, r2
    0xE252C020U, // subs ip, r2, #0x20
    0x21A00C33U, // lsrhs r0, r3, ip
    0x3262C020U, // rsblo ip, r2, #0x20
    0x31A00C13U, // lsllo r0, r3, ip
    0xE12FFF1EU, // bx lr
    0xE35004DFU, // cmp r0, #0xdf000000  (-2^63)
    0x8A00000AU, // bhi helper (< -2^63, -inf, NaN)
    0xE21220FFU, // ands r2, r2, #0xff
    0xE26220BEU, // rsb r2, r2, #0xbe
    0x03C33102U, // biceq r3, r3, #0x80000000  (subnormal)
    0xE1A01233U, // lsr r1, r3, r2
    0xE252C020U, // subs ip, r2, #0x20
    0x21A00C33U, // lsrhs r0, r3, ip
    0x3262C020U, // rsblo ip, r2, #0x20
    0x31A00C13U, // lsllo r0, r3, ip
    0xE2700000U, // rsbs r0, r0, #0
    0xE2E11000U, // rsc r1, r1, #0
    0xE12FFF1EU, // bx lr
    0xE92D4010U, // push {r4, lr}  (segue BL __fpl_* + literal)
};

inline constexpr std::array<CtrLibraryNativeSignature, 2> kCtrLibraryNativeSignatures{{
    {CtrLibraryNative::AeabiF2ulz, "__aeabi_f2ulz", kRvctAeabiF2ulzWords},
    {CtrLibraryNative::AeabiF2lz, "__aeabi_f2lz", kRvctAeabiF2lzWords},
}};

inline uint64_t CtrAeabiF2ulz(uint32_t bits) noexcept {
    const uint32_t exponent = (bits >> 23U) & 0xFFU;
    if (exponent == 0xFFU && (bits & 0x7FFFFFU) != 0U) {
        return 0U; // NaN: slot 0 (r0 = r1 = 0)
    }
    if ((bits & 0x80000000U) != 0U) {
        return 0U; // (-1, 0) directly; <= -1 and -inf through slot 3 (~(r0 asr 31))
    }
    if (exponent > 0xBEU) {
        return ~uint64_t{0}; // >= 2^64 e +inf: slot 3
    }
    const uint32_t mantissa =
        (bits << 8U) | (exponent != 0U ? 0x80000000U : 0U);
    const uint32_t shift = 0xBEU - exponent;
    return shift >= 64U ? 0U : (uint64_t{mantissa} << 32U) >> shift;
}

inline uint64_t CtrAeabiF2lz(uint32_t bits) noexcept {
    const uint32_t exponent = (bits >> 23U) & 0xFFU;
    if (exponent == 0xFFU && (bits & 0x7FFFFFU) != 0U) {
        return 0U; // NaN: slot 0
    }
    const bool negative = (bits & 0x80000000U) != 0U;
    if (negative ? bits > 0xDF000000U : exponent >= 0xBEU) {
        return negative ? 0x8000000000000000ULL : 0x7FFFFFFFFFFFFFFFULL;
    }
    const uint32_t mantissa =
        (bits << 8U) | (exponent != 0U ? 0x80000000U : 0U);
    const uint32_t shift = 0xBEU - exponent;
    const uint64_t magnitude =
        shift >= 64U ? 0U : (uint64_t{mantissa} << 32U) >> shift;
    return negative ? 0U - magnitude : magnitude; // rsbs/rsc
}

struct CtrLibraryNativeEntry {
    uint32_t Pc = 0;
    CtrLibraryNative Kind = CtrLibraryNative::AeabiF2ulz;
    friend bool operator<(const CtrLibraryNativeEntry& a,
                          const CtrLibraryNativeEntry& b) noexcept {
        return a.Pc < b.Pc;
    }
};

// Searches for the signatures in an executable segment (aligned words).
inline void FindCtrLibraryNatives(uint32_t baseAddress,
                                  std::span<const uint8_t> bytes,
                                  std::vector<CtrLibraryNativeEntry>& out) {
    const size_t words = bytes.size() / 4U;
    const auto word = [&](size_t index) {
        uint32_t value = 0;
        std::memcpy(&value, bytes.data() + index * 4U, 4U);
        return value; // little-endian host, like the ARM11
    };
    for (const auto& signature : kCtrLibraryNativeSignatures) {
        const size_t length = signature.Words.size();
        for (size_t index = 0; index + length <= words; ++index) {
            if (word(index) != signature.Words[0]) {
                continue;
            }
            bool match = true;
            for (size_t offset = 1; offset < length && match; ++offset) {
                match = word(index + offset) == signature.Words[offset];
            }
            if (match) {
                out.push_back({baseAddress + static_cast<uint32_t>(index * 4U),
                               signature.Kind});
            }
        }
    }
    std::sort(out.begin(), out.end());
}

// The routine's name from the signature table ("?" for a kind without one).
inline const char* CtrLibraryNativeName(CtrLibraryNative kind) noexcept {
    for (const auto& signature : kCtrLibraryNativeSignatures) {
        if (signature.Kind == kind) {
            return signature.Name;
        }
    }
    return "?";
}

inline const CtrLibraryNativeEntry* FindCtrLibraryNative(
    std::span<const CtrLibraryNativeEntry> entries, uint32_t pc) noexcept {
    const auto it = std::lower_bound(entries.begin(), entries.end(),
                                     CtrLibraryNativeEntry{pc});
    return it != entries.end() && it->Pc == pc ? &*it : nullptr;
}

// Runs the routine with the guest registers (r0..r3 in/out) and returns
// to lr. Returns the return PC.
template <typename GuestState>
uint32_t ExecuteCtrLibraryNative(CtrLibraryNative kind, GuestState& state) {
    switch (kind) {
    case CtrLibraryNative::AeabiF2ulz: {
        const uint64_t value = CtrAeabiF2ulz(state.r[0]);
        state.r[0] = static_cast<uint32_t>(value);
        state.r[1] = static_cast<uint32_t>(value >> 32U);
        break;
    }
    case CtrLibraryNative::AeabiF2lz: {
        const uint64_t value = CtrAeabiF2lz(state.r[0]);
        state.r[0] = static_cast<uint32_t>(value);
        state.r[1] = static_cast<uint32_t>(value >> 32U);
        break;
    }
    }
    state.r[15] = state.r[14];
    return state.r[15];
}

} // namespace Sm3dlNativeGame
