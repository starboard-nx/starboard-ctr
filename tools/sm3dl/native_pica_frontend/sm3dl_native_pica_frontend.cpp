#include "sm3dl_native_pica_frontend.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>

#include <nlohmann/json.hpp>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace Sm3dlNativeGame {
namespace {

constexpr uint32_t kHardwareRegisterPhysicalBase = 0x1EB00000U;
constexpr uint32_t kHardwareRegisterOffsetLimit = 0x00420000U;
constexpr size_t kMaximumWriteBytes = 0x80U;
constexpr size_t kMaximumCommandListBytes = 0x01000000U;
constexpr size_t kPicaRegisterCount = 0x300U;
constexpr uint16_t kPicaTriggerDraw = 0x22EU;
constexpr uint16_t kPicaTriggerDrawIndexed = 0x22FU;
constexpr uint16_t kPicaIrqRequest = 0x010U;
constexpr uint16_t kPicaIrqCompare = 0x020U;
constexpr uint16_t kPicaIrqMask = 0x030U;
constexpr uint16_t kPicaIrqAutoStop = 0x034U;
// PICA command buffer channels: SIZEn (units of 8 bytes), ADDRn (physical
// address / 8) and JUMPn (any write jumps to buffer n).
constexpr uint16_t kPicaCommandBufferSize0 = 0x238U;
constexpr uint16_t kPicaCommandBufferAddress0 = 0x23AU;
constexpr uint16_t kPicaCommandBufferJump0 = 0x23CU;
constexpr uint16_t kPicaCommandBufferJump1 = 0x23DU;
// A list that jumps to itself must not trap the host.
constexpr uint32_t kMaximumCommandBufferJumps = 16384U;
constexpr uint16_t kPicaGeometryShaderBase = 0x280U;
constexpr uint16_t kPicaVertexShaderBase = 0x2B0U;
constexpr uint16_t kPicaPipelineUseGeometryShader = 0x229U;
constexpr uint16_t kPicaDefaultAttributeIndex = 0x232U;
constexpr uint16_t kPicaDefaultAttributeDataBegin = 0x233U;
constexpr uint16_t kPicaDefaultAttributeDataEnd = 0x235U;
constexpr uint16_t kPicaGeometryShaderExclusiveConfiguration = 0x244U;
constexpr uint16_t kPicaFogLutOffset = 0x0E6U;
constexpr uint16_t kPicaFogLutDataBegin = 0x0E8U;
constexpr uint16_t kPicaFogLutDataEnd = 0x0EFU;
constexpr uint16_t kPicaProcTexLutConfig = 0x0AFU;
constexpr uint16_t kPicaProcTexLutDataBegin = 0x0B0U;
constexpr uint16_t kPicaProcTexLutDataEnd = 0x0B7U;
constexpr uint16_t kPicaLightingLutConfig = 0x1C5U;
constexpr uint16_t kPicaLightingLutDataBegin = 0x1C8U;
constexpr uint16_t kPicaLightingLutDataEnd = 0x1CFU;
constexpr std::array<uint32_t, 16> kExpandedParameterMasks{
    0x00000000U, 0x000000FFU, 0x0000FF00U, 0x0000FFFFU,
    0x00FF0000U, 0x00FF00FFU, 0x00FFFF00U, 0x00FFFFFFU,
    0xFF000000U, 0xFF0000FFU, 0xFF00FF00U, 0xFF00FFFFU,
    0xFFFF0000U, 0xFFFF00FFU, 0xFFFFFF00U, 0xFFFFFFFFU,
};

// Registers whose write does more than store the value: the lookup-table,
// default-attribute and shader-stage registers (ApplyShaderRegisterSideEffects),
// the command buffer jumps, the draw triggers and the interrupt request.
// Every other write of a command list is a masked store.
constexpr std::array<bool, kPicaRegisterCount> kRegisterWriteHasEffect = [] {
    std::array<bool, kPicaRegisterCount> effect{};
    const auto range = [&](size_t first, size_t last) {
        for (size_t id = first; id <= last; ++id) effect[id] = true;
    };
    range(kPicaLightingLutDataBegin, kPicaLightingLutDataEnd);
    range(kPicaProcTexLutDataBegin, kPicaProcTexLutDataEnd);
    range(kPicaFogLutDataBegin, kPicaFogLutDataEnd);
    range(kPicaDefaultAttributeIndex, kPicaDefaultAttributeDataEnd);
    // Of the shader stages' registers, the ones with an effect: boolean and
    // integer uniforms, float uniform data, program data and
    // operand-descriptor data (ApplyShaderStageRegisterSideEffects). The
    // others (entry point, uniform index, the two offsets, the maps) only
    // store their value; the uniform index is written before every upload.
    for (const size_t base : {size_t{kPicaGeometryShaderBase},
                              size_t{kPicaVertexShaderBase}}) {
        range(base + 0x00U, base + 0x04U);
        range(base + 0x11U, base + 0x18U);
        range(base + 0x1CU, base + 0x23U);
        range(base + 0x26U, base + 0x2DU);
    }
    range(kPicaCommandBufferJump0, kPicaCommandBufferJump1);
    range(kPicaTriggerDraw, kPicaTriggerDrawIndexed);
    effect[kPicaIrqRequest] = true;
    return effect;
}();

// Unified 1-byte-per-register dispatch table (768 B total, replacing separate
// kPureStoreRunMax and kRegisterCommandHandler tables):
//   0:       slow command (side effect without a fast batch handler)
//   1..250:  consecutive pure-store run length starting at id
//   251..254: fast command handlers (VertexProgram, VertexFloatUniform,
//             DefaultAttribute, LightingLut)
constexpr uint8_t kRegDispatchSlow = 0U;
constexpr uint8_t kRegDispatchMaxPureRun = 247U;
constexpr uint8_t kRegDispatchVertexBoolIntUniform = 248U;
constexpr uint8_t kRegDispatchProcTexLut = 249U;
constexpr uint8_t kRegDispatchFogLut = 250U;
constexpr uint8_t kRegDispatchVertexProgram = 251U;
constexpr uint8_t kRegDispatchVertexFloatUniform = 252U;
constexpr uint8_t kRegDispatchDefaultAttribute = 253U;
constexpr uint8_t kRegDispatchLightingLut = 254U;

constexpr std::array<uint8_t, kPicaRegisterCount> kRegDispatch = [] {
    std::array<uint8_t, kPicaRegisterCount> table{};
    uint16_t suffix = 0U;
    for (size_t idx = kPicaRegisterCount; idx > 0U; --idx) {
        const size_t id = idx - 1U;
        if (kRegisterWriteHasEffect[id]) {
            suffix = 0U;
        } else {
            suffix = suffix < kRegDispatchMaxPureRun
                         ? static_cast<uint16_t>(suffix + 1U)
                         : uint16_t{kRegDispatchMaxPureRun};
            table[id] = static_cast<uint8_t>(suffix);
        }
    }
    const auto range = [&](size_t first, size_t last, uint8_t value) {
        for (size_t id = first; id <= last; ++id) table[id] = value;
    };
    range(kPicaVertexShaderBase + 0x00U, kPicaVertexShaderBase + 0x04U,
          kRegDispatchVertexBoolIntUniform);
    range(kPicaProcTexLutDataBegin, kPicaProcTexLutDataEnd,
          kRegDispatchProcTexLut);
    range(kPicaFogLutDataBegin, kPicaFogLutDataEnd,
          kRegDispatchFogLut);
    range(kPicaVertexShaderBase + 0x11U, kPicaVertexShaderBase + 0x18U,
          kRegDispatchVertexFloatUniform);
    range(kPicaVertexShaderBase + 0x1CU, kPicaVertexShaderBase + 0x23U,
          kRegDispatchVertexProgram);
    range(kPicaVertexShaderBase + 0x26U, kPicaVertexShaderBase + 0x2DU,
          kRegDispatchVertexProgram);
    table[kPicaDefaultAttributeIndex] = kRegDispatchDefaultAttribute;
    range(kPicaLightingLutDataBegin, kPicaLightingLutDataEnd,
          kRegDispatchLightingLut);
    return table;
}();

static_assert([] {
    uint16_t maxRun = 0U;
    uint16_t suffix = 0U;
    for (size_t idx = kPicaRegisterCount; idx > 0U; --idx) {
        const size_t id = idx - 1U;
        if (kRegisterWriteHasEffect[id]) {
            suffix = 0U;
        } else {
            ++suffix;
            if (suffix > maxRun) maxRun = suffix;
        }
        const uint8_t d = kRegDispatch[id];
        if (d >= 1U && d <= kRegDispatchMaxPureRun &&
            kRegisterWriteHasEffect[id]) {
            return false;
        }
    }
    return maxRun <= kRegDispatchMaxPureRun;
}());

// Registers whose extra words a run handler may take (ApplyLightingLutRun,
// ApplyVertexFloatUniformRun, ApplyVertexProgramRun): the first extra word
// goes to a data register, so the command's register is that one
// (ungrouped) or the one before it (grouped).
constexpr std::array<bool, kPicaRegisterCount> kRegisterStartsDataRun = [] {
    std::array<bool, kPicaRegisterCount> starts{};
    const auto range = [&](size_t first, size_t last) {
        for (size_t id = first; id <= last; ++id) starts[id] = true;
    };
    range(kPicaLightingLutDataBegin - 1U, kPicaLightingLutDataEnd);
    range(kPicaVertexShaderBase + 0x10U, kPicaVertexShaderBase + 0x18U);
    range(kPicaVertexShaderBase + 0x1BU, kPicaVertexShaderBase + 0x23U);
    range(kPicaVertexShaderBase + 0x25U, kPicaVertexShaderBase + 0x2DU);
    return starts;
}();

void SetError(std::string* error, const char* message) {
    if (error != nullptr) {
        *error = message;
    }
}

inline float DecodeFloat24(uint32_t raw) noexcept {
    const uint32_t body = raw & 0x7FFFFFU;
    const uint32_t sign = (raw & 0x800000U) << 8U;
    const uint32_t bias =
        body >= 0x7F0000U ? 0x40000000U : 0x20000000U;
    const uint32_t bits =
        body == 0U ? sign : (sign | ((body << 7U) + bias));
    return std::bit_cast<float>(bits);
}

template <typename IndexEntry, size_t Buckets, typename GetHashFn>
void EraseOpenIndex(std::array<IndexEntry, Buckets>& table, size_t slotIdx,
                    uint64_t slotHash, GetHashFn&& getHash) noexcept {
    constexpr size_t kMask = Buckets - 1U;
    static_assert((Buckets & kMask) == 0U);
    const auto target = static_cast<IndexEntry>(slotIdx + 1U);
    size_t pos = static_cast<size_t>(slotHash) & kMask;
    while (table[pos] != target) {
        if (table[pos] == 0U) return;
        pos = (pos + 1U) & kMask;
    }
    size_t hole = pos;
    size_t cur = (hole + 1U) & kMask;
    while (table[cur] != 0U) {
        const IndexEntry curEntry = table[cur];
        const size_t home =
            static_cast<size_t>(getHash(static_cast<size_t>(curEntry) - 1U)) &
            kMask;
        if (((hole - home) & kMask) < ((cur - home) & kMask)) {
            table[hole] = curEntry;
            hole = cur;
        }
        cur = (cur + 1U) & kMask;
    }
    table[hole] = 0U;
}

template <typename IndexEntry, size_t Buckets>
void InsertOpenIndex(std::array<IndexEntry, Buckets>& table, size_t slotIdx,
                     uint64_t slotHash) noexcept {
    constexpr size_t kMask = Buckets - 1U;
    static_assert((Buckets & kMask) == 0U);
    size_t pos = static_cast<size_t>(slotHash) & kMask;
    while (table[pos] != 0U) {
        pos = (pos + 1U) & kMask;
    }
    table[pos] = static_cast<IndexEntry>(slotIdx + 1U);
}

#if defined(__aarch64__) && defined(__ARM_NEON)
// Precondition: bits 24..31 of each lane in `raw` are zero (guaranteed by
// kFloat24TblIdx0..3 selecting out-of-range 0xFF for byte 3 of every lane).
inline uint32x4_t DecodePackedFloat24RawNeon(uint32x4_t raw) noexcept {
    const uint32x4_t signMask = vdupq_n_u32(0x800000U);
    const uint32x4_t body = vbicq_u32(raw, signMask);
    const uint32x4_t sign = vshlq_n_u32(vandq_u32(raw, signMask), 8);
    const uint32x4_t isInfNan = vcgeq_u32(body, vdupq_n_u32(0x7F0000U));
    const uint32x4_t isZero = vceqq_u32(body, vdupq_n_u32(0U));
    const uint32x4_t biasBase = vdupq_n_u32(0x20000000U);
    const uint32x4_t bias = vaddq_u32(biasBase, vandq_u32(isInfNan, biasBase));
    const uint32x4_t nonZeroBits = vaddq_u32(vshlq_n_u32(body, 7), bias);
    return vorrq_u32(sign, vbicq_u32(nonZeroBits, isZero));
}

// Byte permutation indices mapping packed 12-byte little-endian PICA float24
// triple {w0, w1, w2} into 4 zero-extended 32-bit lanes [x, y, z, w].
inline constexpr uint8_t kFloat24TblIdx0[16] = {
    8, 9, 10, 0xFF, 11, 4, 5, 0xFF, 6, 7, 0, 0xFF, 1, 2, 3, 0xFF};
inline constexpr uint8_t kFloat24TblIdx1[16] = {
    20, 21, 22, 0xFF, 23, 16, 17, 0xFF, 18, 19, 12, 0xFF, 13, 14, 15, 0xFF};
inline constexpr uint8_t kFloat24TblIdx2[16] = {
    16, 17, 18, 0xFF, 19, 12, 13, 0xFF, 14, 15, 8, 0xFF, 9, 10, 11, 0xFF};
inline constexpr uint8_t kFloat24TblIdx3[16] = {
    12, 13, 14, 0xFF, 15, 8, 9, 0xFF, 10, 11, 4, 0xFF, 5, 6, 7, 0xFF};

inline uint32x4_t DecodePackedFloat24Neon(uint32_t w0, uint32_t w1,
                                          uint32_t w2) noexcept {
    const uint64_t lo64 = (uint64_t{w1} << 32U) | uint64_t{w0};
    const uint8x16_t bytes = vreinterpretq_u8_u64(
        vcombine_u64(vcreate_u64(lo64), vcreate_u64(uint64_t{w2})));
    const uint32x4_t raw = vreinterpretq_u32_u8(
        vqtbl1q_u8(bytes, vld1q_u8(kFloat24TblIdx0)));
    return DecodePackedFloat24RawNeon(raw);
}

inline uint32x4_t DecodePackedFloat24NeonPtr(const uint32_t* p) noexcept {
    const uint8x8_t loBytes = vld1_u8(reinterpret_cast<const uint8_t*>(p));
    uint32x4_t words = vreinterpretq_u32_u8(vcombine_u8(loBytes, vdup_n_u8(0U)));
    words = vld1q_lane_u32(p + 2U, words, 2);
    const uint32x4_t raw = vreinterpretq_u32_u8(
        vqtbl1q_u8(vreinterpretq_u8_u32(words), vld1q_u8(kFloat24TblIdx0)));
    return DecodePackedFloat24RawNeon(raw);
}

inline void DecodeAndStorePackedFloat24PtrUnconditional(
    const uint32_t* p, std::array<float, 4>& dst) noexcept {
    vst1q_f32(dst.data(), vreinterpretq_f32_u32(DecodePackedFloat24NeonPtr(p)));
}

inline bool DecodeAndStorePackedFloat24Ptr(
    const uint32_t* p, std::array<float, 4>& dst) noexcept {
    const uint32x4_t bits = DecodePackedFloat24NeonPtr(p);
    const uint32x4_t oldBits = vreinterpretq_u32_f32(vld1q_f32(dst.data()));
    vst1q_f32(dst.data(), vreinterpretq_f32_u32(bits));
    return vmaxvq_u32(veorq_u32(oldBits, bits)) != 0U;
}

inline void DecodeAndStorePackedFloat24x4Unconditional(
    const uint32_t* p, std::array<float, 4>* dst) noexcept {
    const auto* bp = reinterpret_cast<const uint8_t*>(p);
    const uint8x16_t v0 = vld1q_u8(bp);
    const uint8x16_t v1 = vld1q_u8(bp + 16U);
    const uint8x16_t v2 = vld1q_u8(bp + 32U);
    uint8x16x2_t v01;
    v01.val[0] = v0;
    v01.val[1] = v1;
    uint8x16x2_t v12;
    v12.val[0] = v1;
    v12.val[1] = v2;
    const uint32x4_t b0 = DecodePackedFloat24RawNeon(
        vreinterpretq_u32_u8(vqtbl1q_u8(v0, vld1q_u8(kFloat24TblIdx0))));
    const uint32x4_t b1 = DecodePackedFloat24RawNeon(
        vreinterpretq_u32_u8(vqtbl2q_u8(v01, vld1q_u8(kFloat24TblIdx1))));
    const uint32x4_t b2 = DecodePackedFloat24RawNeon(
        vreinterpretq_u32_u8(vqtbl2q_u8(v12, vld1q_u8(kFloat24TblIdx2))));
    const uint32x4_t b3 = DecodePackedFloat24RawNeon(
        vreinterpretq_u32_u8(vqtbl1q_u8(v2, vld1q_u8(kFloat24TblIdx3))));
    vst1q_f32(dst[0].data(), vreinterpretq_f32_u32(b0));
    vst1q_f32(dst[1].data(), vreinterpretq_f32_u32(b1));
    vst1q_f32(dst[2].data(), vreinterpretq_f32_u32(b2));
    vst1q_f32(dst[3].data(), vreinterpretq_f32_u32(b3));
}

inline bool DecodeAndStorePackedFloat24x4(
    const uint32_t* p, std::array<float, 4>* dst) noexcept {
    const auto* bp = reinterpret_cast<const uint8_t*>(p);
    const uint8x16_t v0 = vld1q_u8(bp);
    const uint8x16_t v1 = vld1q_u8(bp + 16U);
    const uint8x16_t v2 = vld1q_u8(bp + 32U);
    uint8x16x2_t v01;
    v01.val[0] = v0;
    v01.val[1] = v1;
    uint8x16x2_t v12;
    v12.val[0] = v1;
    v12.val[1] = v2;
    const uint32x4_t b0 = DecodePackedFloat24RawNeon(
        vreinterpretq_u32_u8(vqtbl1q_u8(v0, vld1q_u8(kFloat24TblIdx0))));
    const uint32x4_t b1 = DecodePackedFloat24RawNeon(
        vreinterpretq_u32_u8(vqtbl2q_u8(v01, vld1q_u8(kFloat24TblIdx1))));
    const uint32x4_t b2 = DecodePackedFloat24RawNeon(
        vreinterpretq_u32_u8(vqtbl2q_u8(v12, vld1q_u8(kFloat24TblIdx2))));
    const uint32x4_t b3 = DecodePackedFloat24RawNeon(
        vreinterpretq_u32_u8(vqtbl1q_u8(v2, vld1q_u8(kFloat24TblIdx3))));
    const uint32x4_t d0 = veorq_u32(vreinterpretq_u32_f32(vld1q_f32(dst[0].data())), b0);
    const uint32x4_t d1 = veorq_u32(vreinterpretq_u32_f32(vld1q_f32(dst[1].data())), b1);
    const uint32x4_t d2 = veorq_u32(vreinterpretq_u32_f32(vld1q_f32(dst[2].data())), b2);
    const uint32x4_t d3 = veorq_u32(vreinterpretq_u32_f32(vld1q_f32(dst[3].data())), b3);
    vst1q_f32(dst[0].data(), vreinterpretq_f32_u32(b0));
    vst1q_f32(dst[1].data(), vreinterpretq_f32_u32(b1));
    vst1q_f32(dst[2].data(), vreinterpretq_f32_u32(b2));
    vst1q_f32(dst[3].data(), vreinterpretq_f32_u32(b3));
    return vmaxvq_u32(vorrq_u32(vorrq_u32(d0, d1), vorrq_u32(d2, d3))) != 0U;
}
#elif defined(__SSE2__)
inline __m128i DecodePackedFloat24Sse2(uint32_t w0, uint32_t w1,
                                       uint32_t w2) noexcept {
    const uint64_t lo64 = (uint64_t{w1} << 32U) | w2;
    const uint64_t hi64 = (uint64_t{w0} << 32U) | w1;
    // Upper 8 bits of each 32-bit lane are masked out by body/sign below.
    const uint64_t packLo =
        uint64_t{w2} | (static_cast<uint64_t>(static_cast<uint32_t>(lo64 >> 24U)) << 32U);
    const uint64_t packHi =
        uint64_t{static_cast<uint32_t>(hi64 >> 16U)} |
        (static_cast<uint64_t>(w0 >> 8U) << 32U);
    const __m128i raw = _mm_set_epi64x(static_cast<long long>(packHi),
                                       static_cast<long long>(packLo));
    const __m128i body = _mm_and_si128(raw, _mm_set1_epi32(0x7FFFFF));
    const __m128i sign =
        _mm_slli_epi32(_mm_and_si128(raw, _mm_set1_epi32(0x800000)), 8);
    const __m128i isInfNan = _mm_cmpgt_epi32(body, _mm_set1_epi32(0x7EFFFF));
    const __m128i isZero = _mm_cmpeq_epi32(body, _mm_setzero_si128());
    const __m128i biasBase = _mm_set1_epi32(0x20000000);
    const __m128i bias =
        _mm_add_epi32(biasBase, _mm_and_si128(isInfNan, biasBase));
    const __m128i nonZeroBits = _mm_add_epi32(_mm_slli_epi32(body, 7), bias);
    return _mm_or_si128(sign, _mm_andnot_si128(isZero, nonZeroBits));
}
#endif

inline std::array<float, 4> DecodePackedFloat24Words(
    uint32_t w0, uint32_t w1, uint32_t w2) noexcept {
#if defined(__aarch64__) && defined(__ARM_NEON)
    std::array<float, 4> out;
    vst1q_f32(out.data(),
              vreinterpretq_f32_u32(DecodePackedFloat24Neon(w0, w1, w2)));
    return out;
#elif defined(__SSE2__)
    std::array<float, 4> out;
    _mm_storeu_ps(out.data(),
                  _mm_castsi128_ps(DecodePackedFloat24Sse2(w0, w1, w2)));
    return out;
#else
    const uint64_t lo64 = (uint64_t{w1} << 32U) | w2;
    const uint64_t hi64 = (uint64_t{w0} << 32U) | w1;
    return {
        DecodeFloat24(w2),
        DecodeFloat24(static_cast<uint32_t>(lo64 >> 24U)),
        DecodeFloat24(static_cast<uint32_t>(hi64 >> 16U)),
        DecodeFloat24(w0 >> 8U),
    };
#endif
}

inline void DecodeAndStorePackedFloat24Unconditional(
    uint32_t w0, uint32_t w1, uint32_t w2,
    std::array<float, 4>& dst) noexcept {
#if defined(__aarch64__) && defined(__ARM_NEON)
    vst1q_f32(dst.data(),
              vreinterpretq_f32_u32(DecodePackedFloat24Neon(w0, w1, w2)));
#elif defined(__SSE2__)
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst.data()),
                     DecodePackedFloat24Sse2(w0, w1, w2));
#else
    dst = DecodePackedFloat24Words(w0, w1, w2);
#endif
}

inline bool DecodeAndStorePackedFloat24(uint32_t w0, uint32_t w1, uint32_t w2,
                                        std::array<float, 4>& dst) noexcept {
#if defined(__aarch64__) && defined(__ARM_NEON)
    const uint32x4_t bits = DecodePackedFloat24Neon(w0, w1, w2);
    const uint32x4_t oldBits =
        vreinterpretq_u32_f32(vld1q_f32(dst.data()));
    vst1q_f32(dst.data(), vreinterpretq_f32_u32(bits));
    const uint32x4_t diff = veorq_u32(oldBits, bits);
    const uint32x2_t folded = vorr_u32(vget_low_u32(diff), vget_high_u32(diff));
    return vget_lane_u64(vreinterpret_u64_u32(folded), 0) != 0ULL;
#elif defined(__SSE2__)
    const __m128i bits = DecodePackedFloat24Sse2(w0, w1, w2);
    const __m128i oldBits =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst.data()));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst.data()), bits);
    return _mm_movemask_epi8(_mm_cmpeq_epi32(oldBits, bits)) != 0xFFFF;
#else
    const auto decoded = DecodePackedFloat24Words(w0, w1, w2);
    const auto oldBits = std::bit_cast<std::array<uint64_t, 2>>(dst);
    const auto newBits = std::bit_cast<std::array<uint64_t, 2>>(decoded);
    dst = decoded;
    return ((oldBits[0] ^ newBits[0]) | (oldBits[1] ^ newBits[1])) != 0U;
#endif
}

inline std::array<float, 4> DecodePackedFloat24(
    const std::array<uint32_t, 4>& words) noexcept {
    return DecodePackedFloat24Words(words[0], words[1], words[2]);
}

inline std::array<float, 4> DecodePackedFloat32(
    const std::array<uint32_t, 4>& words) noexcept {
    return {
        std::bit_cast<float>(words[3]), std::bit_cast<float>(words[2]),
        std::bit_cast<float>(words[1]), std::bit_cast<float>(words[0]),
    };
}

nlohmann::json EncodeShaderState(
    const Sm3dlPicaShaderState& shader,
    const std::array<std::array<float, 4>, 96>& floatUniforms) {
    return {
        {"program", shader.Program.Values()},
        {"swizzles", shader.Swizzles.Values()},
        {"float_uniforms", floatUniforms},
        {"integer_uniforms", shader.IntegerUniforms},
        {"boolean_uniforms", shader.BooleanUniforms},
        {"program_word_count", shader.ProgramWordCount},
        {"swizzle_word_count", shader.SwizzleWordCount},
    };
}

bool DecodeShaderState(const nlohmann::json& encoded,
                       Sm3dlPicaShaderState& shader,
                       std::array<std::array<float, 4>, 96>& floatUniforms) {
    shader.Program = encoded.at("program").get<
        std::array<uint32_t, Sm3dlPicaShaderState::MaximumProgramWords>>();
    shader.Swizzles = encoded.at("swizzles").get<
        std::array<uint32_t, Sm3dlPicaShaderState::MaximumSwizzleWords>>();
    floatUniforms =
        encoded.at("float_uniforms").get<std::array<std::array<float, 4>, 96>>();
    shader.FloatUniforms = floatUniforms;
    shader.IntegerUniforms = encoded.at("integer_uniforms")
                                 .get<decltype(shader.IntegerUniforms)>();
    shader.BooleanUniforms = encoded.at("boolean_uniforms")
                                 .get<decltype(shader.BooleanUniforms)>();
    shader.ProgramWordCount =
        encoded.at("program_word_count").get<size_t>();
    shader.SwizzleWordCount =
        encoded.at("swizzle_word_count").get<size_t>();
    return shader.ProgramWordCount <= shader.Program.size() &&
           shader.SwizzleWordCount <= shader.Swizzles.size();
}

// A quick hash of the tables, used only to pick earlier snapshots that may
// hold the same content (that content is then compared in full): NH-style
// sums of one product per pair of entries, in four lanes, so a write to one
// entry updates it in constant time (LightingLutPairTerm before and after).
constexpr std::array<uint32_t, 8> kLightingLutPrefilterKeys{
    0x7F4A7C15U, 0x9E3779B9U, 0x85EBCA6BU, 0xC2B2AE35U,
    0x27D4EB2FU, 0x165667B1U, 0xD3A2646CU, 0xFD7046C5U};

uint64_t LightingLutPairTerm(uint32_t first, uint32_t second, size_t lane) {
    return static_cast<uint64_t>(first + kLightingLutPrefilterKeys[lane * 2U]) *
           static_cast<uint64_t>(second +
                                 kLightingLutPrefilterKeys[lane * 2U + 1U]);
}

std::array<uint64_t, 4> LightingLutPrefilterLanes(
    const Sm3dlPicaLightingLutState& state) {
    const uint32_t* words = state.PackedEntries.data();
    std::array<uint64_t, 4> lanes{};
    static_assert(Sm3dlPicaLightingLutState::PackedEntryCount % 8U == 0U);
    for (size_t i = 0; i < Sm3dlPicaLightingLutState::PackedEntryCount;
         i += 8U) {
        lanes[0] += LightingLutPairTerm(words[i], words[i + 1U], 0U);
        lanes[1] += LightingLutPairTerm(words[i + 2U], words[i + 3U], 1U);
        lanes[2] += LightingLutPairTerm(words[i + 4U], words[i + 5U], 2U);
        lanes[3] += LightingLutPairTerm(words[i + 6U], words[i + 7U], 3U);
    }
    return lanes;
}

uint64_t CombineLightingLutPrefilter(const std::array<uint64_t, 4>& lanes) {
    return lanes[0] ^ std::rotl(lanes[1], 16) ^ std::rotl(lanes[2], 32) ^
           std::rotl(lanes[3], 48);
}

} // namespace

uint64_t ComputeSm3dlPicaLightingLutContentHash(
    const Sm3dlPicaLightingLutState& state) {
    constexpr uint64_t kFnvOffset = 1469598103934665603ULL;
    constexpr uint64_t kFnvPrime = 1099511628211ULL;
    uint64_t hash = kFnvOffset;
    for (const uint32_t word : state.PackedEntries) {
        for (size_t byte = 0; byte < sizeof(word); ++byte) {
            hash ^= static_cast<uint8_t>(word >> (byte * 8U));
            hash *= kFnvPrime;
        }
    }
    return hash == 0U ? 1U : hash;
}

Sm3dlNativePicaFrontend::Sm3dlNativePicaFrontend(
    Sm3dlPicaPacketSink* packetSink)
    : mPacketSink(packetSink) {
    SetPicaRegister(kPicaIrqAutoStop, 1U);
    SetPicaRegister(kPicaIrqMask, 0xFFFFFFF0U);
    SetPicaRegister(kPicaIrqCompare, 0x12345678U);
}

void Sm3dlNativePicaFrontend::SetPacketSink(
    Sm3dlPicaPacketSink* packetSink) {
    mPacketSink = packetSink;
}

// The tables as they are with the uploads not applied yet (state capture).
std::array<uint32_t, Sm3dlPicaLightingLutState::PackedEntryCount>
Sm3dlNativePicaFrontend::LightingLutEntriesWithPending() const {
    auto entries = mLightingLuts->PackedEntries;
    size_t offset = 0;
    for (const LightingLutRun& run : mPendingLutRuns) {
        for (uint32_t word = 0; word < run.Count; ++word) {
            entries[run.Table * Sm3dlPicaLightingLutState::EntryCount +
                    ((run.Index + word) & 0xFFU)] = mPendingLutWords[offset + word];
        }
        offset += run.Count;
    }
    return entries;
}

void Sm3dlNativePicaFrontend::SetDiagnosticHistoryEnabled(bool enabled) {
    // With history on every write is applied at once (the reference path).
    if (enabled) FlushPendingLightingLutRuns();
    mDiagnosticHistoryEnabled = enabled;
    if (!enabled) {
        mPendingGspCommands.clear();
        mPendingRegisterWrites.clear();
        mPendingDrawPackets.clear();
    }
}

void Sm3dlNativePicaFrontend::SetCommandListCompositionDomain(
    Sm3dlPicaCompositionDomain domain) noexcept {
    mCommandListCompositionDomain = domain;
}

bool Sm3dlNativePicaFrontend::SetNextCommandListCompositionSpans(
    uint32_t commandListAddress, uint32_t commandListSize,
    std::span<const Sm3dlPicaCommandListCompositionSpan> spans,
    std::string* error) {
    const uint64_t commandListEnd =
        static_cast<uint64_t>(commandListAddress) + commandListSize;
    if ((commandListAddress & 3U) != 0U || (commandListSize & 3U) != 0U ||
        commandListEnd > std::numeric_limits<uint32_t>::max()) {
        SetError(error, "composition span command list is invalid");
        return false;
    }

    auto& validated = mActiveCommandListCompositionSpans;
    validated.assign(spans.begin(), spans.end());
    bool sorted = true;
    for (size_t i = 1U; i < validated.size(); ++i) {
        if (validated[i].BeginAddress < validated[i - 1U].BeginAddress) {
            sorted = false;
            break;
        }
    }
    if (!sorted) {
        std::sort(validated.begin(), validated.end(),
                  [](const auto& left, const auto& right) {
                      return left.BeginAddress < right.BeginAddress;
                  });
    }
    uint32_t previousEnd = commandListAddress;
    for (const auto& span : validated) {
        if ((span.BeginAddress & 3U) != 0U ||
            (span.EndAddress & 3U) != 0U ||
            span.BeginAddress < commandListAddress ||
            span.EndAddress <= span.BeginAddress ||
            span.EndAddress > commandListEnd ||
            span.BeginAddress < previousEnd ||
            span.Attribution.Layer > Sm3dlPicaCompositionLayer::Ui ||
            span.Attribution.Provenance >
                Sm3dlPicaCompositionProvenance::NativeUiLifecycle) {
            validated.clear();
            SetError(error, "composition span range or attribution is invalid");
            return false;
        }
        previousEnd = span.EndAddress;
    }

    mCompositionSpanCommandListAddress = commandListAddress;
    mCompositionSpanCommandListSize = commandListSize;
    mNextCommandListCompositionSpans.swap(validated);
    validated.clear();
    return true;
}

void Sm3dlNativePicaFrontend::MaterializeGeometryShaderIfMirrored() {
    if (!mGeometryShaderMirrored) {
        return;
    }
    mGeometryShader = mVertexShader;
    mGeometryFloatUniforms = mVertexFloatUniforms;
    mGeometryFloatWriter.Invalidate();
    mDirtyGeometryFloatPagesMask = 0xFFFFFFU;
    mGeometryShaderMirrored = false;
}

void Sm3dlNativePicaFrontend::ApplyShaderStageRegisterSideEffects(
    uint16_t registerId, uint32_t writeValue, uint16_t stageBase,
    Sm3dlPicaShaderState& shader,
    PackedAttributeQueue& uniformQueue, bool mirrorToGeometryShader) {
    constexpr uint16_t kBooleanUniformOffset = 0x00U;
    constexpr uint16_t kIntegerUniformBeginOffset = 0x01U;
    constexpr uint16_t kIntegerUniformEndOffset = 0x04U;
    constexpr uint16_t kFloatUniformSetupOffset = 0x10U;
    constexpr uint16_t kFloatUniformDataBeginOffset = 0x11U;
    constexpr uint16_t kFloatUniformDataEndOffset = 0x18U;
    constexpr uint16_t kProgramOffsetOffset = 0x1BU;
    constexpr uint16_t kProgramDataBeginOffset = 0x1CU;
    constexpr uint16_t kProgramDataEndOffset = 0x23U;
    constexpr uint16_t kSwizzleOffsetOffset = 0x25U;
    constexpr uint16_t kSwizzleDataBeginOffset = 0x26U;
    constexpr uint16_t kSwizzleDataEndOffset = 0x2DU;

    const uint16_t offset = registerId - stageBase;
    const bool isVertexStage = stageBase == kPicaVertexShaderBase;
    if (!isVertexStage || !mirrorToGeometryShader) {
        MaterializeGeometryShaderIfMirrored();
    }
    const bool mirrorNow = mirrorToGeometryShader && !mGeometryShaderMirrored;
    const auto mirror = [&](const auto& apply) {
        if (mirrorNow) {
            apply(mGeometryShader);
        }
    };
    if (offset == kBooleanUniformOffset) {
        for (size_t index = 0; index < shader.BooleanUniforms.size(); ++index) {
            shader.BooleanUniforms[index] = (writeValue & (1U << index)) != 0U;
        }
        mirror([&](Sm3dlPicaShaderState& target) {
            target.BooleanUniforms = shader.BooleanUniforms;
        });
        return;
    }
    if (offset >= kIntegerUniformBeginOffset &&
        offset <= kIntegerUniformEndOffset) {
        const size_t index = offset - kIntegerUniformBeginOffset;
        shader.IntegerUniforms[index] = {
            static_cast<uint8_t>(writeValue),
            static_cast<uint8_t>(writeValue >> 8U),
            static_cast<uint8_t>(writeValue >> 16U),
            static_cast<uint8_t>(writeValue >> 24U),
        };
        mirror([&](Sm3dlPicaShaderState& target) {
            target.IntegerUniforms[index] = shader.IntegerUniforms[index];
        });
        return;
    }
    if (offset >= kFloatUniformDataBeginOffset &&
        offset <= kFloatUniformDataEndOffset) {
        const uint32_t setup = mPicaRegisters[stageBase +
                                               kFloatUniformSetupOffset];
        const bool float32 = (setup & 0x80000000U) != 0U;
        uniformQueue.Words[uniformQueue.Count++] = writeValue;
        const size_t requiredWords = float32 ? 4U : 3U;
        if (uniformQueue.Count == requiredWords) {
            const size_t index = setup & 0x7FU;
            if (index < Sm3dlPicaShaderState::FloatUniformCount) {
                const auto decoded =
                    float32 ? DecodePackedFloat32(uniformQueue.Words)
                            : DecodePackedFloat24(uniformQueue.Words);
                if (isVertexStage) {
                    SetVertexFloatUniform(index, decoded);
                    if (mirrorNow) {
                        SetGeometryFloatUniform(index, decoded);
                    }
                } else {
                    SetGeometryFloatUniform(index, decoded);
                }
            }
            uniformQueue.Count = 0;
            SetPicaRegister(stageBase + kFloatUniformSetupOffset,
                            (setup & 0x80000000U) |
                                static_cast<uint32_t>((index + 1U) & 0x7FU));
        }
        return;
    }
    if (offset >= kProgramDataBeginOffset &&
        offset <= kProgramDataEndOffset) {
        const size_t index = mPicaRegisters[stageBase + kProgramOffsetOffset];
        if (index < shader.Program.size()) {
            // A word that already has this value is left alone: writing it
            // would copy the 16 KiB table when a draw holds it and change
            // its mutation identity, and titles upload the same program
            // again and again (SM3DL: about ten times per frame).
            if (std::as_const(shader.Program)[index] != writeValue) {
                shader.Program[index] = writeValue;
            }
            shader.ProgramWordCount = std::max(shader.ProgramWordCount, index + 1U);
            mirror([&](Sm3dlPicaShaderState& target) {
                if (std::as_const(target.Program)[index] != writeValue) {
                    target.Program[index] = writeValue;
                }
                target.ProgramWordCount =
                    std::max(target.ProgramWordCount, index + 1U);
            });
            SetPicaRegister(stageBase + kProgramOffsetOffset,
                            static_cast<uint32_t>(index + 1U));
        }
        return;
    }
    if (offset >= kSwizzleDataBeginOffset &&
        offset <= kSwizzleDataEndOffset) {
        const size_t index = mPicaRegisters[stageBase + kSwizzleOffsetOffset];
        if (index < shader.Swizzles.size()) {
            // As for the program words above.
            if (std::as_const(shader.Swizzles)[index] != writeValue) {
                shader.Swizzles[index] = writeValue;
            }
            shader.SwizzleWordCount =
                std::max(shader.SwizzleWordCount, index + 1U);
            mirror([&](Sm3dlPicaShaderState& target) {
                if (std::as_const(target.Swizzles)[index] != writeValue) {
                    target.Swizzles[index] = writeValue;
                }
                target.SwizzleWordCount =
                    std::max(target.SwizzleWordCount, index + 1U);
            });
            SetPicaRegister(stageBase + kSwizzleOffsetOffset,
                            static_cast<uint32_t>(index + 1U));
        }
    }
}

// Gives the tables' snapshot its content hash at a draw. Three ways, cheapest
// first: the uploads deferred since the last hashed snapshot are a transition
// seen before (the game re-sends its tables for every draw and goes round a
// few contents), an earlier snapshot holds the same content, or the hash is
// computed.
void Sm3dlNativePicaFrontend::HashLightingLuts() {
    std::shared_ptr<const Sm3dlPicaLightingLutState> from;
    uint64_t transitionKey = 0;
    uint64_t transitionBucketHash = 0;
    if (!mPendingLutRuns.empty()) {
        constexpr uint64_t kMul = 0x9E3779B97F4A7C15ULL;
        uint64_t h0 = kMul ^ mPendingLutWords.size();
        uint64_t h1 = 0xBF58476D1CE4E5B9ULL ^ mPendingLutRuns.size();
        for (const LightingLutRun& run : mPendingLutRuns) {
            const uint64_t v =
                (uint64_t{run.Table} << 40U) | (uint64_t{run.Index} << 32U) | run.Count;
            h0 = (h0 ^ v) * kMul;
            h0 ^= h0 >> 29U;
        }
        const uint32_t* const lutWords = mPendingLutWords.data();
        const size_t wordCount = mPendingLutWords.size();
        size_t word = 0U;
        for (; word + 4U <= wordCount; word += 4U) {
            const uint64_t p0 =
                (uint64_t{lutWords[word]} << 32U) | lutWords[word + 1U];
            const uint64_t p1 =
                (uint64_t{lutWords[word + 2U]} << 32U) | lutWords[word + 3U];
            h0 = (h0 ^ p0) * kMul;
            h1 = (h1 ^ p1) * kMul;
        }
        for (; word + 2U <= wordCount; word += 2U) {
            const uint64_t p0 =
                (uint64_t{lutWords[word]} << 32U) | lutWords[word + 1U];
            h0 = (h0 ^ p0) * kMul;
        }
        if (word < wordCount) {
            h0 = (h0 ^ lutWords[word]) * kMul;
        }
        transitionKey = h0 ^ (h1 * 0xBF58476D1CE4E5B9ULL);
        transitionKey ^= transitionKey >> 29U;
        const uintptr_t fromPtr =
            reinterpret_cast<uintptr_t>(mLightingLuts.get());
        transitionBucketHash =
            transitionKey ^ (static_cast<uint64_t>(fromPtr) * kMul);
        transitionBucketHash ^= transitionBucketHash >> 30U;

        constexpr size_t kBucketMask = kLutTransitionBuckets - 1U;
        size_t bucket = static_cast<size_t>(transitionBucketHash) & kBucketMask;
        while (const uint8_t entry = mLutTransitionIndex[bucket]) {
            const LightingLutTransition& transition =
                mLutTransitions[static_cast<size_t>(entry) - 1U];
            if (transition.Key == transitionKey &&
                transition.From.get() == mLightingLuts.get() &&
                transition.Words.size() == wordCount &&
                transition.Runs == mPendingLutRuns &&
                std::memcmp(transition.Words.data(), lutWords,
                            wordCount * sizeof(uint32_t)) == 0) {
                mLightingLuts = transition.To;
                mLightingLutPrefilterLanes = transition.ToLanes;
                mLightingLutPrefilterValid = true;
                mLightingLutsCanonical = true;
                mPendingLutRuns.clear();
                mPendingLutWords.clear();
                mPendingLutTablesMask = 0U;
                ++mLutTransitionHits;
                return;
            }
            bucket = (bucket + 1U) & kBucketMask;
        }
        ++mLutTransitionMisses;
        from = mLightingLuts;
        FlushPendingLightingLutRuns();
    }
    if (!mLightingLuts->ContentHashAvailable) {
        if (!mLightingLutPrefilterValid) {
            mLightingLutPrefilterLanes = LightingLutPrefilterLanes(*mLightingLuts);
            mLightingLutPrefilterValid = true;
        }
        const uint64_t prefilter =
            CombineLightingLutPrefilter(mLightingLutPrefilterLanes);
        ++mLightingLutHashLookups;
        bool found = false;
        for (const LightingLutHashMemo& memo : mLightingLutHashMemo) {
            if (memo.State != nullptr && memo.Prefilter == prefilter &&
                std::memcmp(memo.State->PackedEntries.data(),
                            mLightingLuts->PackedEntries.data(),
                            sizeof(mLightingLuts->PackedEntries)) == 0) {
                // The same content: the earlier snapshot stands for it (its
                // hash is known and nothing writes to it while it is held).
                mLightingLuts =
                    std::const_pointer_cast<Sm3dlPicaLightingLutState>(memo.State);
                found = true;
                ++mLightingLutHashHits;
                break;
            }
        }
        if (!found) {
            mLightingLuts->ContentHash =
                ComputeSm3dlPicaLightingLutContentHash(*mLightingLuts);
            mLightingLuts->ContentHashAvailable = true;
            LightingLutHashMemo& slot =
                mLightingLutHashMemo[mLightingLutHashMemoNext];
            mLightingLutHashMemoNext =
                (mLightingLutHashMemoNext + 1U) % mLightingLutHashMemo.size();
            slot.Prefilter = prefilter;
            slot.State = mLightingLuts;
        }
        // Held by the memo from here on: a write copies it first.
        mLightingLutsCanonical = true;
    }
    if (from != nullptr && mLightingLutsCanonical && mLightingLutPrefilterValid) {
        const size_t slotIdx = mLutTransitionNext;
        mLutTransitionNext = (slotIdx + 1U) % mLutTransitions.size();
        LightingLutTransition& transition = mLutTransitions[slotIdx];
        if (transition.From != nullptr) {
            EraseOpenIndex(mLutTransitionIndex, slotIdx, transition.BucketHash,
                           [&](size_t idx) noexcept {
                               return mLutTransitions[idx].BucketHash;
                           });
        }
        transition.From = std::move(from);
        transition.Key = transitionKey;
        transition.BucketHash = transitionBucketHash;
        transition.Runs = mFlushingLutRuns;
        transition.Words = mFlushingLutWords;
        transition.To = mLightingLuts;
        transition.ToLanes = mLightingLutPrefilterLanes;
        InsertOpenIndex(mLutTransitionIndex, slotIdx, transitionBucketHash);
    }
    static const bool stats =
        std::getenv("SM3DL_LUT_HASH_STATS") != nullptr;
    if (stats && (mLightingLutHashLookups + mLutTransitionHits) % 1000U == 0U) {
        std::fprintf(stderr,
                     "SM3DL_LUT_HASH lookups=%llu hits=%llu transition_hits=%llu "
                     "transition_misses=%llu\n",
                     static_cast<unsigned long long>(mLightingLutHashLookups),
                     static_cast<unsigned long long>(mLightingLutHashHits),
                     static_cast<unsigned long long>(mLutTransitionHits),
                     static_cast<unsigned long long>(mLutTransitionMisses));
    }
}

// `words` into one table from `index` on (the position wraps at 256), in the
// snapshot itself. An unchanged value keeps the snapshot shared by earlier
// draws and its hash (Azahar pica_core.cpp: lut_dirty only when prev !=
// value); the first changed one copies a shared snapshot.
void Sm3dlNativePicaFrontend::ApplyLightingLutWordsNow(
    size_t table, size_t index, std::span<const uint32_t> values) {
    const size_t base = table * Sm3dlPicaLightingLutState::EntryCount;
    bool changed = false;
    {
        const uint32_t* current = mLightingLuts->PackedEntries.data() + base;
        size_t probe = index;
        for (const uint32_t word : values) {
            if (current[probe] != word) {
                changed = true;
                break;
            }
            probe = (probe + 1U) & 0xFFU;
        }
    }
    if (!changed) {
        return;
    }
    if (mLightingLuts.use_count() != 1) {
        mLightingLuts =
            std::make_shared<Sm3dlPicaLightingLutState>(*mLightingLuts);
    } else {
        std::atomic_thread_fence(std::memory_order_acquire);
    }
    uint32_t* words = mLightingLuts->PackedEntries.data();
    for (const uint32_t word : values) {
        const size_t entry = base + index;
        if (words[entry] != word) {
            if (mLightingLutPrefilterValid) {
                const size_t pair = entry >> 1U;
                const size_t lane = pair & 3U;
                const uint32_t first = words[pair * 2U];
                const uint32_t second = words[pair * 2U + 1U];
                mLightingLutPrefilterLanes[lane] -=
                    LightingLutPairTerm(first, second, lane);
                mLightingLutPrefilterLanes[lane] += LightingLutPairTerm(
                    (entry & 1U) == 0U ? word : first,
                    (entry & 1U) != 0U ? word : second, lane);
            }
            words[entry] = word;
        }
        index = (index + 1U) & 0xFFU;
    }
    mLightingLuts->ContentHash = 0U;
    mLightingLuts->ContentHashAvailable = false;
    mLightingLutsCanonical = false;
}

void Sm3dlNativePicaFrontend::FlushPendingLightingLutRuns() {
    if (mPendingLutRuns.empty()) {
        return;
    }
    mFlushingLutRuns.clear();
    mFlushingLutWords.clear();
    mFlushingLutRuns.swap(mPendingLutRuns);
    mFlushingLutWords.swap(mPendingLutWords);
    mPendingLutTablesMask = 0U;
    size_t offset = 0;
    for (const LightingLutRun& run : mFlushingLutRuns) {
        ApplyLightingLutWordsNow(
            run.Table, run.Index,
            std::span<const uint32_t>(mFlushingLutWords.data() + offset, run.Count));
        offset += run.Count;
    }
}

// Words written to the lighting-table data registers, at the config
// register's table and position (which advances). When the table has no
// pending runs and the uploaded slice already matches *mLightingLuts, skip
// recording or applying it (only the config cursor advances). Otherwise,
// while the snapshot is one whose hash is known, the words are kept so the
// next draw looks the upload up as a transition (HashLightingLuts).
void Sm3dlNativePicaFrontend::WriteLightingLutWords(
    std::span<const uint32_t> head, std::span<const uint32_t> values) {
    constexpr size_t kMaximumPendingWords = 2048U;
    const size_t totalCount = head.size() + values.size();
    const uint32_t config = mPicaRegisters[kPicaLightingLutConfig];
    const size_t index = config & 0xFFU;
    const size_t table = (config >> 8U) & 0x1FU;
    if (table < Sm3dlPicaLightingLutState::TableCount && totalCount != 0U) {
        bool unchanged = false;
        if ((mPendingLutTablesMask & (uint32_t{1} << table)) == 0U &&
            index + totalCount <= Sm3dlPicaLightingLutState::EntryCount) {
            const uint32_t* current =
                mLightingLuts->PackedEntries.data() +
                table * Sm3dlPicaLightingLutState::EntryCount + index;
            unchanged = true;
            for (size_t i = 0; i < head.size(); ++i) {
                if (current[i] != head[i]) {
                    unchanged = false;
                    break;
                }
            }
            if (unchanged && !values.empty() &&
                std::memcmp(current + head.size(), values.data(),
                            values.size() * sizeof(uint32_t)) != 0) {
                unchanged = false;
            }
        }
        if (!unchanged) {
            if (mLightingLutsCanonical && !mDiagnosticHistoryEnabled &&
                mPendingLutWords.size() + totalCount <= kMaximumPendingWords) {
                if (mPendingLutWords.capacity() < 256U) {
                    mPendingLutWords.reserve(256U);
                }
                mPendingLutRuns.push_back({static_cast<uint32_t>(table),
                                           static_cast<uint32_t>(index),
                                           static_cast<uint32_t>(totalCount)});
                mPendingLutTablesMask |= uint32_t{1} << table;
                for (const uint32_t word : head) {
                    mPendingLutWords.push_back(word);
                }
                mPendingLutWords.insert(mPendingLutWords.end(), values.begin(),
                                        values.end());
            } else {
                FlushPendingLightingLutRuns();
                if (!head.empty()) {
                    ApplyLightingLutWordsNow(table, index, head);
                }
                if (!values.empty()) {
                    ApplyLightingLutWordsNow(
                        table, (index + head.size()) & 0xFFU, values);
                }
            }
        }
    }
    SetPicaRegister(kPicaLightingLutConfig,
                    (config & 0xFFFFFF00U) |
                        static_cast<uint32_t>((index + totalCount) & 0xFFU));
}

void Sm3dlNativePicaFrontend::WriteLightingLutWord(uint32_t writeValue) {
    WriteLightingLutWords({}, std::span<const uint32_t>(&writeValue, 1U));
}

bool Sm3dlNativePicaFrontend::ApplyLightingLutRun(
    uint16_t registerId, bool grouped, uint8_t parameterMask,
    std::span<const uint32_t> values) {
    if (mDiagnosticHistoryEnabled || parameterMask != 0xFU ||
        values.empty()) {
        return false;
    }
    const size_t first = registerId + (grouped ? 1U : 0U);
    const size_t last = registerId + (grouped ? values.size() : 0U);
    if (first < kPicaLightingLutDataBegin || last > kPicaLightingLutDataEnd) {
        return false;
    }
    WriteLightingLutWords({}, values);
    if (grouped) {
        for (size_t index = 0; index < values.size(); ++index) {
            SetPicaRegister(first + index, values[index]);
        }
    } else {
        SetPicaRegister(first, values.back());
    }
    return true;
}

bool Sm3dlNativePicaFrontend::ApplyLightingLutCommand(
    uint16_t registerId, bool grouped, uint8_t parameterMask, uint32_t value,
    std::span<const uint32_t> extraWords) {
    if (mDiagnosticHistoryEnabled || parameterMask != 0xFU ||
        registerId < kPicaLightingLutDataBegin ||
        registerId + (grouped ? extraWords.size() : 0U) >
            kPicaLightingLutDataEnd) {
        return false;
    }
    WriteLightingLutWords({&value, 1U}, extraWords);
    if (grouped) {
        SetPicaRegister(registerId, value);
        for (size_t index = 0; index < extraWords.size(); ++index) {
            SetPicaRegister(registerId + 1U + index, extraWords[index]);
        }
    } else {
        SetPicaRegister(registerId,
                        extraWords.empty() ? value : extraWords.back());
    }
    return true;
}

// Float uniform data words in order: every three (float24) or four (float32)
// complete a vector at the uniform index, which advances.
void Sm3dlNativePicaFrontend::WriteVertexFloatUniformWords(
    std::span<const uint32_t> head, std::span<const uint32_t> values) {
    constexpr uint16_t kSetup = kPicaVertexShaderBase + 0x10U;
    // As ApplyShaderRegisterSideEffects: the geometry shader shares the
    // vertex shader's uniforms unless it runs on its own (these registers
    // do not change within the command).
    const bool mirror =
        (mPicaRegisters[kPicaGeometryShaderExclusiveConfiguration] & 1U) == 0U &&
        (mPicaRegisters[kPicaPipelineUseGeometryShader] & 3U) == 0U;
    if (!mirror) {
        MaterializeGeometryShaderIfMirrored();
    }
    const bool mirrorNow = mirror && !mGeometryShaderMirrored;
    PackedAttributeQueue& queue = mVertexUniformQueue;
    const uint32_t setup = mPicaRegisters[kSetup];
    const uint32_t setupHigh = setup & 0x80000000U;
    const bool float32 = setupHigh != 0U;
    const size_t requiredWords = float32 ? 4U : 3U;
    uint32_t index = setup & 0x7FU;
    uint32_t dirtyVtx = mDirtyVertexFloatPagesMask;
    uint32_t dirtyGeom = mDirtyGeometryFloatPagesMask;

    const auto storeVtxAt = [&](uint32_t slot,
                                const std::array<float, 4>& decoded) {
        const auto oldBits = std::bit_cast<std::array<uint64_t, 2>>(
            mVertexFloatUniforms[slot]);
        const auto newBits = std::bit_cast<std::array<uint64_t, 2>>(decoded);
        mVertexFloatUniforms[slot] = decoded;
        const bool changed =
            ((oldBits[0] ^ newBits[0]) | (oldBits[1] ^ newBits[1])) != 0U;
        dirtyVtx |= static_cast<uint32_t>(changed)
                    << (slot >> Sm3dlPicaFloatUniformTable::PageShift);
    };
    const auto storeGeomAt = [&](uint32_t slot,
                                 const std::array<float, 4>& decoded) {
        const auto oldBits = std::bit_cast<std::array<uint64_t, 2>>(
            mGeometryFloatUniforms[slot]);
        const auto newBits = std::bit_cast<std::array<uint64_t, 2>>(decoded);
        mGeometryFloatUniforms[slot] = decoded;
        const bool changed =
            ((oldBits[0] ^ newBits[0]) | (oldBits[1] ^ newBits[1])) != 0U;
        dirtyGeom |= static_cast<uint32_t>(changed)
                     << (slot >> Sm3dlPicaFloatUniformTable::PageShift);
    };
    const auto storeDecoded = [&](const std::array<float, 4>& decoded) {
        if (index < Sm3dlPicaShaderState::FloatUniformCount) {
            storeVtxAt(index, decoded);
            if (mirrorNow) {
                storeGeomAt(index, decoded);
            }
        }
        index = (index + 1U) & 0x7FU;
    };
    const auto push = [&](uint32_t word) {
        queue.Words[queue.Count++] = word;
        if (queue.Count == requiredWords) {
            storeDecoded(float32 ? DecodePackedFloat32(queue.Words)
                                 : DecodePackedFloat24(queue.Words));
            queue.Count = 0;
        }
    };
    size_t offset = 0U;
    bool wroteDirectFirst = false;
    if (queue.Count == 0U && head.size() == 1U) {
        if (!float32 && values.size() >= 2U) {
            const uint32_t w0 = head[0];
            const uint32_t w1 = values[0];
            const uint32_t w2 = values[1];
            if (!mirrorNow &&
                index < Sm3dlPicaShaderState::FloatUniformCount) {
                const uint32_t pageBit =
                    uint32_t{1U} << (index >> Sm3dlPicaFloatUniformTable::PageShift);
                if ((dirtyVtx & pageBit) != 0U) {
                    DecodeAndStorePackedFloat24Unconditional(
                        w0, w1, w2, mVertexFloatUniforms[index]);
                } else if (DecodeAndStorePackedFloat24(
                               w0, w1, w2, mVertexFloatUniforms[index])) {
                    dirtyVtx |= pageBit;
                }
                index = (index + 1U) & 0x7FU;
            } else {
                storeDecoded(DecodePackedFloat24Words(w0, w1, w2));
            }
            offset = 2U;
            wroteDirectFirst = true;
        } else if (float32 && values.size() >= 3U) {
            const std::array<float, 4> decoded{
                std::bit_cast<float>(values[2]),
                std::bit_cast<float>(values[1]),
                std::bit_cast<float>(values[0]),
                std::bit_cast<float>(head[0]),
            };
            storeDecoded(decoded);
            offset = 3U;
            wroteDirectFirst = true;
        }
    }
    if (!wroteDirectFirst) {
        for (const uint32_t word : head) push(word);
        while (queue.Count != 0U && offset < values.size()) {
            push(values[offset++]);
        }
    }
    if (queue.Count == 0U) {
        const uint32_t* data = values.data();
        const size_t total = values.size();
        const size_t bulkStart = offset;
        if (float32) {
            const size_t fullVectors = (total - offset) >> 2U;
            if (!mirrorNow &&
                index + fullVectors <= Sm3dlPicaShaderState::FloatUniformCount) {
                for (size_t vec = 0; vec < fullVectors; ++vec, offset += 4U) {
                    const std::array<float, 4> decoded{
                        std::bit_cast<float>(data[offset + 3U]),
                        std::bit_cast<float>(data[offset + 2U]),
                        std::bit_cast<float>(data[offset + 1U]),
                        std::bit_cast<float>(data[offset]),
                    };
                    storeVtxAt(index++, decoded);
                }
            } else {
                for (; offset + 4U <= total; offset += 4U) {
                    const std::array<float, 4> decoded{
                        std::bit_cast<float>(data[offset + 3U]),
                        std::bit_cast<float>(data[offset + 2U]),
                        std::bit_cast<float>(data[offset + 1U]),
                        std::bit_cast<float>(data[offset]),
                    };
                    storeDecoded(decoded);
                }
            }
            if (offset > bulkStart) {
                queue.Words[0] = data[offset - 4U];
                queue.Words[1] = data[offset - 3U];
                queue.Words[2] = data[offset - 2U];
                queue.Words[3] = data[offset - 1U];
            } else if (wroteDirectFirst) {
                queue.Words[0] = head[0];
                queue.Words[1] = data[0];
                queue.Words[2] = data[1];
                queue.Words[3] = data[2];
            }
        } else {
            const size_t fullVectors = (total - offset) / 3U;
            if (!mirrorNow &&
                index + fullVectors <= Sm3dlPicaShaderState::FloatUniformCount) {
#if defined(__aarch64__) && defined(__ARM_NEON)
                static_assert(Sm3dlPicaFloatUniformTable::PageElements == 4U &&
                              Sm3dlPicaFloatUniformTable::PageShift == 2U);
                size_t vec = 0U;
                while (vec < fullVectors && (index & 3U) != 0U) {
                    const uint32_t pageBit = uint32_t{1U} << (index >> 2U);
                    if ((dirtyVtx & pageBit) != 0U) {
                        DecodeAndStorePackedFloat24PtrUnconditional(
                            data + offset, mVertexFloatUniforms[index]);
                    } else if (DecodeAndStorePackedFloat24Ptr(
                                   data + offset, mVertexFloatUniforms[index])) {
                        dirtyVtx |= pageBit;
                    }
                    ++vec;
                    offset += 3U;
                    ++index;
                }
                while (vec + 4U <= fullVectors) {
                    const uint32_t pageBit = uint32_t{1U} << (index >> 2U);
                    if ((dirtyVtx & pageBit) != 0U) {
                        DecodeAndStorePackedFloat24x4Unconditional(
                            data + offset, &mVertexFloatUniforms[index]);
                    } else if (DecodeAndStorePackedFloat24x4(
                                   data + offset, &mVertexFloatUniforms[index])) {
                        dirtyVtx |= pageBit;
                    }
                    vec += 4U;
                    offset += 12U;
                    index += 4U;
                }
                while (vec < fullVectors) {
                    const uint32_t pageBit = uint32_t{1U} << (index >> 2U);
                    if ((dirtyVtx & pageBit) != 0U) {
                        DecodeAndStorePackedFloat24PtrUnconditional(
                            data + offset, mVertexFloatUniforms[index]);
                    } else if (DecodeAndStorePackedFloat24Ptr(
                                   data + offset, mVertexFloatUniforms[index])) {
                        dirtyVtx |= pageBit;
                    }
                    ++vec;
                    offset += 3U;
                    ++index;
                }
#else
                for (size_t vec = 0; vec < fullVectors; ++vec, offset += 3U) {
                    const uint32_t pageBit =
                        uint32_t{1U}
                        << (index >> Sm3dlPicaFloatUniformTable::PageShift);
                    if ((dirtyVtx & pageBit) != 0U) {
                        DecodeAndStorePackedFloat24Unconditional(
                            data[offset], data[offset + 1U], data[offset + 2U],
                            mVertexFloatUniforms[index]);
                    } else if (DecodeAndStorePackedFloat24(
                                   data[offset], data[offset + 1U],
                                   data[offset + 2U],
                                   mVertexFloatUniforms[index])) {
                        dirtyVtx |= pageBit;
                    }
                    ++index;
                }
#endif
            } else {
                for (; offset + 3U <= total; offset += 3U) {
                    storeDecoded(DecodePackedFloat24Words(
                        data[offset], data[offset + 1U], data[offset + 2U]));
                }
            }
            if (offset > bulkStart) {
                queue.Words[0] = data[offset - 3U];
                queue.Words[1] = data[offset - 2U];
                queue.Words[2] = data[offset - 1U];
            } else if (wroteDirectFirst) {
                queue.Words[0] = head[0];
                queue.Words[1] = data[0];
                queue.Words[2] = data[1];
            }
        }
    }
    while (offset < values.size()) {
        push(values[offset++]);
    }
    mDirtyVertexFloatPagesMask = dirtyVtx;
    if (mirrorNow) {
        mDirtyGeometryFloatPagesMask = dirtyGeom;
    }
    SetPicaRegister(kSetup, setupHigh | (index & 0x7FU));
}

bool Sm3dlNativePicaFrontend::ApplyVertexFloatUniformRun(
    uint16_t registerId, bool grouped, uint8_t parameterMask,
    std::span<const uint32_t> values) {
    constexpr uint16_t kDataBegin = kPicaVertexShaderBase + 0x11U;
    constexpr uint16_t kDataEnd = kPicaVertexShaderBase + 0x18U;
    if (mDiagnosticHistoryEnabled || parameterMask != 0xFU ||
        values.empty()) {
        return false;
    }
    // Extra word i goes to registerId + i + 1 when grouped, else registerId.
    const size_t first = registerId + (grouped ? 1U : 0U);
    const size_t last = registerId + (grouped ? values.size() : 0U);
    if (first < kDataBegin || last > kDataEnd) {
        return false;
    }
    WriteVertexFloatUniformWords({}, values);
    // Each data register keeps the last word written to it.
    if (grouped) {
        for (size_t index = 0; index < values.size(); ++index) {
            SetPicaRegister(first + index, values[index]);
        }
    } else {
        SetPicaRegister(first, values.back());
    }
    return true;
}

bool Sm3dlNativePicaFrontend::ApplyVertexFloatUniformCommand(
    uint16_t registerId, bool grouped, uint8_t parameterMask, uint32_t value,
    std::span<const uint32_t> extraWords) {
    constexpr uint16_t kDataBegin = kPicaVertexShaderBase + 0x11U;
    constexpr uint16_t kDataEnd = kPicaVertexShaderBase + 0x18U;
    if (mDiagnosticHistoryEnabled || parameterMask != 0xFU ||
        registerId < kDataBegin ||
        registerId + (grouped ? extraWords.size() : 0U) > kDataEnd) {
        return false;
    }
    WriteVertexFloatUniformWords({&value, 1U}, extraWords);
    // Each data register keeps the last word written to it.
    if (grouped) {
        SetPicaRegister(registerId, value);
        for (size_t index = 0; index < extraWords.size(); ++index) {
            SetPicaRegister(registerId + 1U + index, extraWords[index]);
        }
    } else {
        SetPicaRegister(registerId,
                        extraWords.empty() ? value : extraWords.back());
    }
    return true;
}

// The fixed-attribute index with its three data words in one grouped
// command (SM3DL: several per draw): as writing the four registers in turn.
bool Sm3dlNativePicaFrontend::ApplyDefaultAttributeCommand(
    uint16_t registerId, bool grouped, uint8_t parameterMask, uint32_t value,
    std::span<const uint32_t> extraWords) {
    if (mDiagnosticHistoryEnabled || parameterMask != 0xFU ||
        registerId != kPicaDefaultAttributeIndex || !grouped ||
        extraWords.size() != 3U) {
        return false;
    }
    // The index register restarts the word queue; the third data word
    // completes the vector at the index, which advances.
    const uint32_t w0 = extraWords[0];
    const uint32_t w1 = extraWords[1];
    const uint32_t w2 = extraWords[2];
    mDefaultAttributeQueue.Words[0] = w0;
    mDefaultAttributeQueue.Words[1] = w1;
    mDefaultAttributeQueue.Words[2] = w2;
    mDefaultAttributeQueue.Count = 0;
    const uint32_t nextIdx = value < 15U ? (value + 1U) : value;
    uint32_t regDiff =
        (mPicaRegisters[kPicaDefaultAttributeIndex] ^ nextIdx) |
        (mPicaRegisters[kPicaDefaultAttributeDataBegin] ^ w0) |
        (mPicaRegisters[kPicaDefaultAttributeDataBegin + 1U] ^ w1) |
        (mPicaRegisters[kPicaDefaultAttributeDataBegin + 2U] ^ w2);
    mPicaRegisters[kPicaDefaultAttributeIndex] = nextIdx;
    mPicaRegisters[kPicaDefaultAttributeDataBegin] = w0;
    mPicaRegisters[kPicaDefaultAttributeDataBegin + 1U] = w1;
    mPicaRegisters[kPicaDefaultAttributeDataBegin + 2U] = w2;
    static_assert((kPicaDefaultAttributeIndex >> Sm3dlPicaRegisterFile::PageShift) ==
                  ((kPicaDefaultAttributeDataBegin + 2U) >>
                   Sm3dlPicaRegisterFile::PageShift));
    mDirtyRegisterPagesMask |=
        static_cast<uint32_t>(regDiff != 0U)
        << (kPicaDefaultAttributeIndex >> Sm3dlPicaRegisterFile::PageShift);
    if (value < 15U) {
#if defined(__aarch64__) && defined(__ARM_NEON)
        if (DecodeAndStorePackedFloat24Ptr(extraWords.data(), mDefaultAttributes[value])) {
            mDefaultAttributesDirty = true;
        }
#else
        if (DecodeAndStorePackedFloat24(w0, w1, w2, mDefaultAttributes[value])) {
            mDefaultAttributesDirty = true;
        }
#endif
    }
    return true;
}

namespace {

constexpr uint16_t kVertexProgramOffset = kPicaVertexShaderBase + 0x1BU;
constexpr uint16_t kVertexProgramDataBegin = kPicaVertexShaderBase + 0x1CU;
constexpr uint16_t kVertexProgramDataEnd = kPicaVertexShaderBase + 0x23U;
constexpr uint16_t kVertexSwizzleOffset = kPicaVertexShaderBase + 0x25U;
constexpr uint16_t kVertexSwizzleDataBegin = kPicaVertexShaderBase + 0x26U;
constexpr uint16_t kVertexSwizzleDataEnd = kPicaVertexShaderBase + 0x2DU;

uint64_t HashProgramTable(const std::array<uint32_t, 4096>& values) {
    uint64_t hash = 0x9E3779B97F4A7C15ULL;
    for (size_t index = 0; index < values.size(); index += 2U) {
        const uint64_t lane =
            values[index] | (uint64_t{values[index + 1U]} << 32U);
        hash = (hash ^ lane) * 0xD6E8FEB86659FD93ULL;
        hash ^= hash >> 32U;
    }
    return hash;
}

} // namespace

// Writes the words into one table. The table is a snapshot shared with the
// draws issued since its last change, so the first changed word copies it
// (16 KiB) and the copy is another table to everything that tells tables
// apart by mutation identity (the vertex program caches of the plan
// builder). SM3DL switches between a few programs all the time, so:
// - words equal to what is there change nothing;
// - a change seen before (same table, same offset, same words) takes the
//   table it gave then;
// - a new change is written, and if the content it gives is one already
//   kept, the kept table is taken, so that a content has one table.
// The table's values are in every case the ones a word-by-word write gives.
void Sm3dlNativePicaFrontend::ApplyProgramTableRun(
    ProgramTable& table, size_t index, std::span<const uint32_t> head,
    std::span<const uint32_t> extras) {
    const auto same = [&](const uint32_t* at) noexcept {
        return (head.empty() || at[0] == head[0]) &&
               (extras.empty() ||
                std::memcmp(at + head.size(), extras.data(),
                            extras.size_bytes()) == 0);
    };
    if (same(std::as_const(table).data() + index)) {
        return;
    }
    const uint64_t from = table.MutationIdentity();
    const size_t count = head.size() + extras.size();
    const uint32_t firstWord =
        !head.empty() ? head[0] : (!extras.empty() ? extras[0] : 0U);
    constexpr uint64_t kMul = 0x9E3779B97F4A7C15ULL;
    uint64_t bucketHash =
        ((from ^ (static_cast<uint64_t>(index) * 0xBF58476D1CE4E5B9ULL)) *
         kMul) ^
        ((static_cast<uint64_t>(count) << 32U) | firstWord);
    bucketHash ^= bucketHash >> 30U;
    bucketHash *= 0xBF58476D1CE4E5B9ULL;
    bucketHash ^= bucketHash >> 27U;

    constexpr size_t kBucketMask = kProgramTableTransitionBuckets - 1U;
    size_t bucket = static_cast<size_t>(bucketHash) & kBucketMask;
    while (const uint16_t entry = mProgramTableTransitionIndex[bucket]) {
        const auto& transition =
            mProgramTableTransitions[static_cast<size_t>(entry) - 1U];
        if (transition.From == from && transition.Index == index &&
            transition.Words.size() == count &&
            same(transition.Words.data())) {
            table = transition.To;
            ++mProgramTableTransitionHits;
            return;
        }
        bucket = (bucket + 1U) & kBucketMask;
    }
    ++mProgramTableTransitionMisses;
    {
        uint32_t* words = table.data() + index;
        if (!head.empty()) {
            words[0] = head[0];
        }
        if (!extras.empty()) {
            std::memcpy(words + head.size(), extras.data(),
                        extras.size_bytes());
        }
    }
    const uint64_t hash = HashProgramTable(table.Values());
    const auto kept = std::find_if(
        mProgramTableContents.begin(), mProgramTableContents.end(),
        [&](const ProgramTableContent& content) {
            return content.Hash == hash &&
                   content.Table.Values() == table.Values();
        });
    if (kept != mProgramTableContents.end()) {
        table = kept->Table;
    } else if (mProgramTableContents.size() < kMaximumProgramTableContents) {
        mProgramTableContents.push_back({hash, table});
    } else {
        mProgramTableContents[mProgramTableContentNext] = {hash, table};
        mProgramTableContentNext =
            (mProgramTableContentNext + 1U) % kMaximumProgramTableContents;
    }
    size_t slotIdx = 0U;
    if (mProgramTableTransitions.size() < kMaximumProgramTableTransitions) {
        slotIdx = mProgramTableTransitions.size();
        mProgramTableTransitions.emplace_back();
    } else {
        slotIdx = mProgramTableTransitionNext;
        mProgramTableTransitionNext =
            (slotIdx + 1U) % kMaximumProgramTableTransitions;
        EraseOpenIndex(mProgramTableTransitionIndex, slotIdx,
                       mProgramTableTransitions[slotIdx].BucketHash,
                       [&](size_t idx) noexcept {
                           return mProgramTableTransitions[idx].BucketHash;
                       });
    }
    ProgramTableTransition& transition = mProgramTableTransitions[slotIdx];
    transition.From = from;
    transition.Index = index;
    transition.BucketHash = bucketHash;
    transition.Words.assign(head.begin(), head.end());
    transition.Words.insert(transition.Words.end(), extras.begin(),
                            extras.end());
    transition.To = table;
    InsertOpenIndex(mProgramTableTransitionIndex, slotIdx, bucketHash);
    static const bool stats =
        std::getenv("SM3DL_LUT_HASH_STATS") != nullptr;
    if (stats && mProgramTableTransitionMisses % 100U == 0U) {
        std::fprintf(stderr,
                     "SM3DL_PROGRAM_TABLES transition_hits=%llu "
                     "transition_misses=%llu contents=%zu\n",
                     static_cast<unsigned long long>(mProgramTableTransitionHits),
                     static_cast<unsigned long long>(mProgramTableTransitionMisses),
                     mProgramTableContents.size());
    }
}

void Sm3dlNativePicaFrontend::ApplyProgramTableWords(
    bool program, std::span<const uint32_t> head,
    std::span<const uint32_t> extras) {
    const uint16_t offsetRegister =
        program ? kVertexProgramOffset : kVertexSwizzleOffset;
    // Word by word: a word at an offset inside the table is written and the
    // offset advances; at the end of the table the rest does nothing.
    const size_t index = mPicaRegisters[offsetRegister];
    const size_t tableSize = mVertexShader.Program.size();
    if (index >= tableSize) {
        return;
    }
    const size_t count =
        std::min(head.size() + extras.size(), tableSize - index);
    const auto writtenHead = head.first(std::min(head.size(), count));
    const auto writtenExtras = extras.first(count - writtenHead.size());
    // As ApplyShaderRegisterSideEffects (these registers do not change
    // within the command).
    const bool mirror =
        (mPicaRegisters[kPicaGeometryShaderExclusiveConfiguration] & 1U) == 0U &&
        (mPicaRegisters[kPicaPipelineUseGeometryShader] & 3U) == 0U;
    if (!mirror) {
        MaterializeGeometryShaderIfMirrored();
    }
    const auto apply = [&](Sm3dlPicaShaderState& shader) {
        ApplyProgramTableRun(program ? shader.Program : shader.Swizzles, index,
                             writtenHead, writtenExtras);
        auto& wordCount =
            program ? shader.ProgramWordCount : shader.SwizzleWordCount;
        wordCount = std::max(wordCount, index + count);
    };
    apply(mVertexShader);
    if (mirror && !mGeometryShaderMirrored) {
        apply(mGeometryShader);
    }
    SetPicaRegister(offsetRegister, static_cast<uint32_t>(index + count));
}

bool Sm3dlNativePicaFrontend::ApplyVertexProgramRun(
    uint16_t registerId, bool grouped, uint8_t parameterMask,
    std::span<const uint32_t> values) {
    if (mDiagnosticHistoryEnabled || parameterMask != 0xFU ||
        values.empty()) {
        return false;
    }
    // Extra word i goes to registerId + i + 1 when grouped, else registerId.
    const size_t first = registerId + (grouped ? 1U : 0U);
    const size_t last = registerId + (grouped ? values.size() : 0U);
    const bool program =
        first >= kVertexProgramDataBegin && last <= kVertexProgramDataEnd;
    if (!program &&
        !(first >= kVertexSwizzleDataBegin && last <= kVertexSwizzleDataEnd)) {
        return false;
    }
    ApplyProgramTableWords(program, {}, values);
    // Each data register keeps the last word written to it.
    if (grouped) {
        for (size_t word = 0; word < values.size(); ++word) {
            SetPicaRegister(first + word, values[word]);
        }
    } else {
        SetPicaRegister(first, values.back());
    }
    return true;
}

bool Sm3dlNativePicaFrontend::ApplyVertexProgramCommand(
    uint16_t registerId, bool grouped, uint8_t parameterMask, uint32_t value,
    std::span<const uint32_t> extraWords) {
    if (mDiagnosticHistoryEnabled || parameterMask != 0xFU) {
        return false;
    }
    const size_t last = registerId + (grouped ? extraWords.size() : 0U);
    const bool program = registerId >= kVertexProgramDataBegin &&
                         last <= kVertexProgramDataEnd;
    if (!program && !(registerId >= kVertexSwizzleDataBegin &&
                      last <= kVertexSwizzleDataEnd)) {
        return false;
    }
    ApplyProgramTableWords(program, {&value, 1U}, extraWords);
    // Each data register keeps the last word written to it.
    SetPicaRegister(registerId, value);
    if (grouped) {
        for (size_t word = 0; word < extraWords.size(); ++word) {
            SetPicaRegister(registerId + 1U + word, extraWords[word]);
        }
    } else if (!extraWords.empty()) {
        SetPicaRegister(registerId, extraWords.back());
    }
    return true;
}

void Sm3dlNativePicaFrontend::ApplyShaderRegisterSideEffects(
    uint16_t registerId, uint32_t writeValue) {
    if (registerId >= kPicaLightingLutDataBegin &&
        registerId <= kPicaLightingLutDataEnd) {
        WriteLightingLutWord(writeValue);
        return;
    }
    if (registerId >= kPicaProcTexLutDataBegin &&
        registerId <= kPicaProcTexLutDataEnd) {
        const uint32_t config = mPicaRegisters[kPicaProcTexLutConfig];
        const uint32_t index = config & 0xFFU;
        const uint32_t table = (config >> 8U) & 0xFU;
        const auto writeLut = [index, writeValue](auto& lut) {
            const size_t slot = index % lut.size();
            if (lut.Values()[slot] != writeValue) {
                lut[slot] = writeValue;
            }
        };
        switch (table) {
        case 0U:
            writeLut(mProcTexLuts.Noise);
            break;
        case 2U:
            writeLut(mProcTexLuts.ColorMap);
            break;
        case 3U:
            writeLut(mProcTexLuts.AlphaMap);
            break;
        case 4U:
            writeLut(mProcTexLuts.Color);
            break;
        case 5U:
            writeLut(mProcTexLuts.ColorDifference);
            break;
        default:
            break;
        }
        SetPicaRegister(kPicaProcTexLutConfig,
                        (config & 0xFFFFFF00U) | ((index + 1U) & 0xFFU));
        return;
    }
    if (registerId >= kPicaFogLutDataBegin &&
        registerId <= kPicaFogLutDataEnd) {
        const uint32_t offset =
            mPicaRegisters[kPicaFogLutOffset] & 0xFFFFU;
        const size_t slot = offset % mFogLut.size();
        if (mFogLut.Values()[slot] != writeValue) {
            mFogLut[slot] = writeValue;
        }
        SetPicaRegister(kPicaFogLutOffset,
                        (mPicaRegisters[kPicaFogLutOffset] & 0xFFFF0000U) |
                            ((offset + 1U) & 0xFFFFU));
        return;
    }
    if (registerId == kPicaDefaultAttributeIndex) {
        mDefaultAttributeQueue.Count = 0;
        return;
    }
    if (registerId >= kPicaDefaultAttributeDataBegin &&
        registerId <= kPicaDefaultAttributeDataEnd) {
        mDefaultAttributeQueue.Words[mDefaultAttributeQueue.Count++] =
            writeValue;
        if (mDefaultAttributeQueue.Count == 3U) {
            const size_t index = mPicaRegisters[kPicaDefaultAttributeIndex];
            if (index < 15U) {
                if (DecodeAndStorePackedFloat24(
                        mDefaultAttributeQueue.Words[0],
                        mDefaultAttributeQueue.Words[1],
                        mDefaultAttributeQueue.Words[2],
                        mDefaultAttributes[index])) {
                    mDefaultAttributesDirty = true;
                }
                SetPicaRegister(kPicaDefaultAttributeIndex,
                                static_cast<uint32_t>(index + 1U));
            }
            mDefaultAttributeQueue.Count = 0;
        }
        return;
    }
    const bool mirrorVertexState =
        (mPicaRegisters[kPicaGeometryShaderExclusiveConfiguration] & 1U) == 0U &&
        (mPicaRegisters[kPicaPipelineUseGeometryShader] & 3U) == 0U;
    if (registerId >= kPicaGeometryShaderBase &&
        registerId < kPicaGeometryShaderBase + 0x30U) {
        ApplyShaderStageRegisterSideEffects(
            registerId, writeValue, kPicaGeometryShaderBase, mGeometryShader,
            mGeometryUniformQueue, false);
    } else if (registerId >= kPicaVertexShaderBase &&
               registerId < kPicaVertexShaderBase + 0x30U) {
        ApplyShaderStageRegisterSideEffects(
            registerId, writeValue, kPicaVertexShaderBase, mVertexShader,
            mVertexUniformQueue, mirrorVertexState);
    }
}

bool Sm3dlNativePicaFrontend::WriteHardwareRegisters(
    uint32_t baseOffset, std::span<const uint32_t> values,
    std::string* error) {
    if ((baseOffset & 3U) != 0 || baseOffset >= kHardwareRegisterOffsetLimit) {
        SetError(error, "PICA hardware register offset is invalid");
        return false;
    }
    if (values.size_bytes() > kMaximumWriteBytes) {
        SetError(error, "PICA hardware register write exceeds 0x80 bytes");
        return false;
    }
    if (values.size() >
        (std::numeric_limits<uint32_t>::max() - baseOffset) / 4U) {
        SetError(error, "PICA hardware register write range overflows");
        return false;
    }

    std::vector<Sm3dlPicaHardwareRegisterWrite> writes;
    writes.reserve(values.size());
    for (size_t index = 0; index < values.size(); ++index) {
        const uint32_t offset =
            baseOffset + static_cast<uint32_t>(index * sizeof(uint32_t));
        writes.push_back({offset, kHardwareRegisterPhysicalBase + offset,
                          values[index]});
    }
    if (mPacketSink != nullptr) {
        for (const auto& write : writes) {
            if (!mPacketSink->SubmitHardwareRegisterWrite(write, error)) {
                return false;
            }
        }
    }
    for (const auto& write : writes) {
        mHardwareRegisters[write.Offset] = write.Value;
        mPendingWrites.push_back(write);
    }
    mHardwareWriteCount += writes.size();
    return true;
}

bool Sm3dlNativePicaFrontend::WriteHardwareRegistersWithMask(
    uint32_t baseOffset, std::span<const uint32_t> values,
    std::span<const uint32_t> masks, std::string* error) {
    if (values.size() != masks.size()) {
        SetError(error, "PICA hardware register value/mask sizes differ");
        return false;
    }
    std::vector<uint32_t> merged;
    merged.reserve(values.size());
    for (size_t index = 0; index < values.size(); ++index) {
        const uint32_t offset =
            baseOffset + static_cast<uint32_t>(index * sizeof(uint32_t));
        const uint32_t previous = ReadHardwareRegister(offset).value_or(0U);
        merged.push_back((previous & ~masks[index]) |
                         (values[index] & masks[index]));
    }
    return WriteHardwareRegisters(baseOffset, merged, error);
}

bool Sm3dlNativePicaFrontend::SubmitGspCommand(
    const Sm3dlGspCommandPacket& command,
    std::span<const uint32_t> submittedListWords, std::string* error,
    bool* displayTransferDeferredToGpu, bool* memoryFillDeferredToGpu,
    bool* displayTransferCpuCopySuppressed) {
    if (displayTransferDeferredToGpu != nullptr) {
        *displayTransferDeferredToGpu = false;
    }
    if (memoryFillDeferredToGpu != nullptr) {
        *memoryFillDeferredToGpu = false;
    }
    if (displayTransferCpuCopySuppressed != nullptr) {
        *displayTransferCpuCopySuppressed = false;
    }
    const uint32_t commandId = command.Control & 0xFFU;
    if (commandId > static_cast<uint32_t>(Sm3dlGspCommandId::CacheFlush)) {
        SetError(error, "GSP command ID is unsupported");
        return false;
    }
    if (commandId !=
        static_cast<uint32_t>(Sm3dlGspCommandId::SubmitCommandList)) {
        if (!submittedListWords.empty()) {
            SetError(error, "non-submit GSP command has command-list data");
            return false;
        }
        if (commandId == static_cast<uint32_t>(Sm3dlGspCommandId::TextureCopy) &&
            (command.Parameters[2] & ~15U) == 0U) {
            if (mDiagnosticHistoryEnabled) {
                mPendingGspCommands.push_back(command);
            }
            return true;
        }
        if (commandId == static_cast<uint32_t>(Sm3dlGspCommandId::TextureCopy) &&
            mPacketSink != nullptr &&
            !mPacketSink->SubmitDisplayTransfer(
                {command.Parameters[0], command.Parameters[1],
                 command.Parameters[3], command.Parameters[4],
                 command.Parameters[5], command.Parameters[2]},
                displayTransferDeferredToGpu, error,
                displayTransferCpuCopySuppressed)) {
            return false;
        }
        if (commandId ==
                static_cast<uint32_t>(Sm3dlGspCommandId::DisplayTransfer) &&
            mPacketSink != nullptr &&
            !mPacketSink->SubmitDisplayTransfer(
                {command.Parameters[0], command.Parameters[1],
                 command.Parameters[2], command.Parameters[3],
                 command.Parameters[4]},
                displayTransferDeferredToGpu, error,
                displayTransferCpuCopySuppressed)) {
            return false;
        }
        if (commandId ==
                static_cast<uint32_t>(Sm3dlGspCommandId::MemoryFill) &&
            mPacketSink != nullptr) {
            Sm3dlPicaMemoryFillCommand fill;
            fill.Fills[0] = {command.Parameters[0], command.Parameters[2],
                             command.Parameters[1],
                             static_cast<uint16_t>(command.Parameters[6])};
            fill.Fills[1] = {
                command.Parameters[3], command.Parameters[5],
                command.Parameters[4],
                static_cast<uint16_t>(command.Parameters[6] >> 16U)};
            if (!mPacketSink->SubmitMemoryFill(
                    fill, memoryFillDeferredToGpu, error)) {
                return false;
            }
        }
        if (mDiagnosticHistoryEnabled) {
            mPendingGspCommands.push_back(command);
        }
        return true;
    }

    // Address and words of the running buffer: they start at the GSP list and
    // change at each CMDBUF_JUMP0/1 (the rest of the previous buffer does not run).
    uint32_t commandListAddress = command.Parameters[0];
    std::span<const uint32_t> commandListWords = submittedListWords;
    const uint32_t commandListSize = command.Parameters[1];
    if ((commandListSize & 3U) != 0 ||
        commandListSize > kMaximumCommandListBytes ||
        commandListWords.size_bytes() != commandListSize) {
        SetError(error, "GSP submit command-list size is invalid");
        return false;
    }

    struct SubmittedCommandListGuard {
        Sm3dlNativePicaFrontend* Frontend = nullptr;
        uint32_t PrevAddress = 0U;
        uint32_t PrevFloor = 0U;
        std::span<const uint32_t> PrevWords;
        ~SubmittedCommandListGuard() {
            Frontend->mSubmittedCommandListAddress = PrevAddress;
            Frontend->mSubmittedResumeFloorAddress = PrevFloor;
            Frontend->mSubmittedCommandListWords = PrevWords;
        }
    };
    const SubmittedCommandListGuard submittedGuard{
        this, mSubmittedCommandListAddress, mSubmittedResumeFloorAddress,
        mSubmittedCommandListWords};
    mSubmittedCommandListAddress = commandListAddress;
    mSubmittedResumeFloorAddress = commandListAddress;
    mSubmittedCommandListWords = submittedListWords;

    if (!mDiagnosticHistoryEnabled && mInPlaceDrawPackets &&
        mPacketSink != nullptr) {
        struct FastBatchGuard {
            Sm3dlPicaPacketSink* Sink = nullptr;
            Sm3dlNativePicaFrontend* Frontend = nullptr;
            bool ClearSpans = false;
            ~FastBatchGuard() {
                if (Sink != nullptr) {
                    Sink->EndCommandListBatch();
                }
                if (Frontend != nullptr) {
                    Frontend->mCachedSpanLookup = nullptr;
                    Frontend->mCachedSpanMetadata = nullptr;
                    Frontend->mCachedSpanLightBinding.Reset();
                    if (ClearSpans) {
                        Frontend->mActiveCommandListCompositionSpans.clear();
                    }
                }
            }
        };
        if (mCompositionSpanCommandListAddress == commandListAddress &&
            mCompositionSpanCommandListSize == commandListSize) {
            mActiveCommandListCompositionSpans.swap(
                mNextCommandListCompositionSpans);
            mCompositionSpanCommandListAddress = 0U;
            mCompositionSpanCommandListSize = 0U;
            mNextCommandListCompositionSpans.clear();
            mCachedSpanLookup = nullptr;
            mCachedSpanMetadata = nullptr;
            mPacketSink->BeginCommandListBatch();
            const FastBatchGuard guard{mPacketSink, this, true};
            return ExecuteCommandListFast(
                commandListAddress, commandListWords,
                mActiveCommandListCompositionSpans, error);
        }
        if (mCompositionSpanCommandListAddress != 0U ||
            mCompositionSpanCommandListSize != 0U) {
            mCompositionSpanCommandListAddress = 0U;
            mCompositionSpanCommandListSize = 0U;
            mNextCommandListCompositionSpans.clear();
        }
        mCachedSpanLookup = nullptr;
        mCachedSpanMetadata = nullptr;
        mPacketSink->BeginCommandListBatch();
        const FastBatchGuard guard{mPacketSink, this, false};
        return ExecuteCommandListFast(
            commandListAddress, commandListWords, {}, error);
    }

    mActiveCommandListCompositionSpans.clear();
    if (mCompositionSpanCommandListAddress == commandListAddress &&
        mCompositionSpanCommandListSize == commandListSize) {
        mActiveCommandListCompositionSpans.swap(
            mNextCommandListCompositionSpans);
    }
    mCompositionSpanCommandListAddress = 0U;
    mCompositionSpanCommandListSize = 0U;
    mNextCommandListCompositionSpans.clear();

    const bool diagnostic = mDiagnosticHistoryEnabled;
    mCachedSpanLookup = nullptr;
    mCachedSpanMetadata = nullptr;
    struct CommandListBatchGuard {
        Sm3dlPicaPacketSink* Sink = nullptr;
        Sm3dlNativePicaFrontend* Frontend = nullptr;
        ~CommandListBatchGuard() {
            if (Sink != nullptr) {
                Sink->EndCommandListBatch();
            }
            if (Frontend != nullptr) {
                Frontend->mCachedSpanLookup = nullptr;
                Frontend->mCachedSpanMetadata = nullptr;
                Frontend->mCachedSpanLightBinding.Reset();
                Frontend->mActiveCommandListCompositionSpans.clear();
            }
        }
    };
    if (mPacketSink != nullptr) {
        mPacketSink->BeginCommandListBatch();
    }
    const CommandListBatchGuard batchGuard{mPacketSink, this};

    uint32_t jumpCount = 0;
    size_t cursor = 0;
    bool stopRequested = false;
    bool drawSubmitted = false;

    while (true) {
        cursor += (cursor & 1U);
        if (cursor >= commandListWords.size()) {
            break;
        }
        if (cursor + 2U > commandListWords.size()) {
            break;
        }
        const uint32_t valueOffset = static_cast<uint32_t>(cursor);
        const uint32_t value = commandListWords[cursor];
        const uint32_t header = commandListWords[cursor + 1U];
        cursor += 2U;
        const uint16_t registerId = static_cast<uint16_t>(header);
        if (!ExecuteCommandListSlowCommand(
                commandListAddress, commandListWords, cursor, jumpCount,
                valueOffset, value, header, registerId, drawSubmitted,
                stopRequested, mActiveCommandListCompositionSpans, error)) {
            return false;
        }
        if (stopRequested) {
            break;
        }
    }
    if (diagnostic) {
        mPendingGspCommands.push_back(command);
    }
    return true;
}

[[gnu::noinline]] bool Sm3dlNativePicaFrontend::PerformCommandBufferJump(
    uint32_t channel, uint32_t& jumpCount,
    std::span<const uint32_t>& commandListWords, uint32_t& commandListAddress,
    std::string* error) {
    uint64_t jumpSize =
        uint64_t{mPicaRegisters[kPicaCommandBufferSize0 + channel] &
                 0x000FFFFFU} *
        8U;
    const uint32_t jumpAddress =
        (mPicaRegisters[kPicaCommandBufferAddress0 + channel] & 0x0FFFFFFFU) *
        8U;
    if (++jumpCount > kMaximumCommandBufferJumps) {
        std::fprintf(stderr, "SM3DL_PICA_JUMP_LIMIT count=%u ch=%u addr=0x%08x size=0x%llx from=0x%08x\n",
                     jumpCount, channel, jumpAddress,
                     static_cast<unsigned long long>(jumpSize), commandListAddress);
        SetError(error, "PICA command buffer jump limit exceeded");
        return false;
    }
    if (jumpSize == 0U) {
        // CTR SDK's CFL/nngx can leave a command list marked running across
        // nngxClearFillCmdlist() without calling nngxStopCmdlist(), causing
        // nngxAdd3DCommand() to stream-submit a command buffer containing an
        // AddSubJump packet before the title's FinalizeSubJumps() splits the
        // request or patches CMDBUF_SIZE1. When the sub-buffer returns via
        // CMDBUF_JUMP1 with SIZE1 == 0 to an address strictly inside the
        // unsplit submitted command buffer, resume the remaining words of the
        // submitted buffer so trailing draws and the P3D IRQ execute cleanly
        // instead of deadlocking nngxWaitCmdlistDone().
        if (channel == 1U && !mSubmittedCommandListWords.empty()) {
            uint32_t resolvedGuestAddress = 0U;
            bool resolved = false;
            if (jumpAddress >= 0x20000000U && jumpAddress < 0x28000000U) {
                resolvedGuestAddress = jumpAddress - 0x0C000000U;
                resolved = true;
            } else if (jumpAddress >= 0x18000000U && jumpAddress < 0x18600000U) {
                resolvedGuestAddress = jumpAddress + 0x07000000U;
                resolved = true;
            }
            const uint64_t submittedBegin = mSubmittedCommandListAddress;
            const uint64_t submittedEnd =
                submittedBegin + mSubmittedCommandListWords.size_bytes();
            if ((!resolved ||
                 static_cast<uint64_t>(resolvedGuestAddress) <= submittedBegin ||
                 static_cast<uint64_t>(resolvedGuestAddress) >= submittedEnd) &&
                mCommandBufferViewReader) {
                std::span<const uint32_t> probeSpan;
                uint32_t viewGuestAddress = 0U;
                if (mCommandBufferViewReader(jumpAddress, 4U, probeSpan,
                                             viewGuestAddress)) {
                    resolvedGuestAddress = viewGuestAddress;
                    resolved = true;
                }
            }
            if (resolved &&
                static_cast<uint64_t>(resolvedGuestAddress) >
                    static_cast<uint64_t>(mSubmittedResumeFloorAddress) &&
                static_cast<uint64_t>(resolvedGuestAddress) < submittedEnd &&
                ((resolvedGuestAddress - mSubmittedCommandListAddress) & 3U) == 0U) {
                const size_t wordOffset =
                    static_cast<size_t>(resolvedGuestAddress -
                                        mSubmittedCommandListAddress) /
                    4U;
                const uint32_t previousAddress = commandListAddress;
                mSubmittedResumeFloorAddress = resolvedGuestAddress;
                commandListWords = mSubmittedCommandListWords.subspan(wordOffset);
                commandListAddress = resolvedGuestAddress;
                static std::atomic<uint32_t> sZeroResumeLogged{0U};
                if (sZeroResumeLogged.fetch_add(1U, std::memory_order_relaxed) < 8U) {
                    std::fprintf(
                        stderr,
                        "SM3DL_PICA_JUMP_ZERO_RESUME ch=%u addr=0x%08X guest=0x%08X "
                        "from=0x%08X rem_bytes=0x%zX jumps=%u\n",
                        channel, jumpAddress, resolvedGuestAddress,
                        previousAddress, commandListWords.size_bytes(),
                        jumpCount);
                }
                return true;
            }
        }
        // If SplitReq already shrank the submitted request to end at the
        // 0x804F0238 AddSubJump packet just before PatchSize1 wrote SIZE1
        // into guest RAM (jumpAddress - 16), perform a single non-blocking
        // check of the 4-word packet [header, size1, addr0, addr1] in live
        // memory and verify both the 0x804F0238 header and ADDR1 == jumpAddress >> 3.
        if (channel == 1U && jumpAddress >= 20U &&
            (mCommandBufferViewReader || mCommandBufferReader)) {
            constexpr uint32_t kAddSubJumpHeader = 0x804F0238U;
            const uint32_t expectedAddr1 = jumpAddress >> 3U;
            uint32_t liveHeader = 0U;
            uint32_t liveSize1 = 0U;
            uint32_t liveAddr1 = 0U;
            bool readOk = false;
            if (mCommandBufferViewReader) {
                std::span<const uint32_t> liveSpan;
                uint32_t liveGuest = 0U;
                if (mCommandBufferViewReader(jumpAddress - 20U, 16U, liveSpan,
                                             liveGuest) &&
                    liveSpan.size() == 4U) {
                    liveHeader = liveSpan[0];
                    liveSize1 = liveSpan[1];
                    liveAddr1 = liveSpan[3];
                    readOk = true;
                }
            } else if (mCommandBufferReader) {
                std::vector<uint32_t> liveWords;
                uint32_t liveGuest = 0U;
                if (mCommandBufferReader(jumpAddress - 20U, 16U, liveWords,
                                         liveGuest) &&
                    liveWords.size() == 4U) {
                    liveHeader = liveWords[0];
                    liveSize1 = liveWords[1];
                    liveAddr1 = liveWords[3];
                    readOk = true;
                }
            }
            if (readOk && liveHeader == kAddSubJumpHeader &&
                (liveAddr1 & 0x0FFFFFFFU) == expectedAddr1) {
                const uint64_t recoveredSize =
                    uint64_t{liveSize1 & 0x000FFFFFU} * 8U;
                if (recoveredSize > 0U &&
                    recoveredSize <= kMaximumCommandListBytes) {
                    jumpSize = recoveredSize;
                    SetPicaRegister(
                        static_cast<uint16_t>(kPicaCommandBufferSize0 + channel),
                        liveSize1);
                    static std::atomic<uint32_t> sZeroLiveLogged{0U};
                    if (sZeroLiveLogged.fetch_add(1U, std::memory_order_relaxed) < 8U) {
                        std::fprintf(
                            stderr,
                            "SM3DL_PICA_JUMP_ZERO_LIVE_RECOVER ch=%u addr=0x%08X "
                            "size=0x%llX from=0x%08X jumps=%u\n",
                            channel, jumpAddress,
                            static_cast<unsigned long long>(jumpSize),
                            commandListAddress, jumpCount);
                    }
                }
            }
        }
    }
    if (jumpSize == 0U) {
        static std::atomic<uint32_t> sZeroJumpLogged{0U};
        if (sZeroJumpLogged.fetch_add(1U, std::memory_order_relaxed) < 8U) {
            std::fprintf(
                stderr,
                "SM3DL_PICA_JUMP_ZERO ch=%u addr=0x%08X from=0x%08X jumps=%u "
                "sz0=0x%08X sz1=0x%08X a0=0x%08X a1=0x%08X\n",
                channel, jumpAddress, commandListAddress, jumpCount,
                mPicaRegisters[kPicaCommandBufferSize0],
                mPicaRegisters[kPicaCommandBufferSize0 + 1U],
                mPicaRegisters[kPicaCommandBufferAddress0],
                mPicaRegisters[kPicaCommandBufferAddress0 + 1U]);
        }
        commandListWords = {};
        commandListAddress = jumpAddress;
        return true;
    }
    if (!mCommandBufferViewReader && !mCommandBufferReader) {
        SetError(error, "PICA command buffer jump has no memory reader");
        return false;
    }
    uint32_t nextGuestAddress = 0;
    auto failJump = [&](const char* reason) -> bool {
        char buf[192];
        std::snprintf(
            buf, sizeof(buf),
            "PICA command buffer jump target is not readable "
            "(ch=%u addr=0x%08X size=0x%llX from=0x%08X jumps=%u reason=%s)",
            channel, jumpAddress,
            static_cast<unsigned long long>(jumpSize), commandListAddress,
            jumpCount, reason);
        std::fprintf(stderr, "SM3DL_PICA_JUMP_FAIL %s\n", buf);
        SetError(error, buf);
        return false;
    };
    if (jumpSize > kMaximumCommandListBytes) {
        return failJump("bad-size");
    }
    std::span<const uint32_t> nextSpan;
    if (mCommandBufferViewReader &&
        mCommandBufferViewReader(jumpAddress, static_cast<uint32_t>(jumpSize),
                                 nextSpan, nextGuestAddress) &&
        nextSpan.size() * 4U == jumpSize) {
        commandListWords = nextSpan;
        commandListAddress = nextGuestAddress;
        return true;
    }
    if (!mCommandBufferReader) {
        return failJump("no-reader");
    }
    // Two buffers in turn: the list being read stays valid while
    // the next one is read, and neither is allocated per jump.
    std::vector<uint32_t>& nextWords = mJumpListWords[mJumpListNext];
    mJumpListNext ^= 1U;
    if (!mCommandBufferReader(jumpAddress, static_cast<uint32_t>(jumpSize),
                              nextWords, nextGuestAddress) ||
        nextWords.size() * 4U != jumpSize) {
        return failJump("unmapped");
    }
    commandListWords = nextWords;
    commandListAddress = nextGuestAddress;
    return true;
}

void Sm3dlNativePicaFrontend::MaterializeDrawPacketSource(
    uint32_t commandListAddress, uint32_t valueOffset, bool indexed,
    std::span<const Sm3dlPicaCommandListCompositionSpan> compositionSpans,
    Sm3dlPicaDrawPacketSource& outSource) {
    if (!mLightingLuts->ContentHashAvailable || !mPendingLutRuns.empty()) {
        HashLightingLuts();
    }
    const Sm3dlPicaCommandListCompositionSpan* metadata = nullptr;
    if (!compositionSpans.empty() &&
        mCommandListCompositionDomain != Sm3dlPicaCompositionDomain::Ui) {
        const uint64_t address = static_cast<uint64_t>(commandListAddress) +
                                 static_cast<uint64_t>(valueOffset) * 4U;
        const auto* spansEnd = compositionSpans.data() + compositionSpans.size();
        if (mCachedSpanLookup != nullptr &&
            address >= mCachedSpanLookup->BeginAddress &&
            address < mCachedSpanLookup->EndAddress &&
            (mCachedSpanLookup + 1 == spansEnd ||
             address < (mCachedSpanLookup + 1)->BeginAddress)) {
            metadata = mCachedSpanLookup;
        } else if (mCachedSpanLookup != nullptr &&
                   mCachedSpanLookup + 1 < spansEnd &&
                   address >= (mCachedSpanLookup + 1)->BeginAddress &&
                   address < (mCachedSpanLookup + 1)->EndAddress &&
                   (mCachedSpanLookup + 2 == spansEnd ||
                    address < (mCachedSpanLookup + 2)->BeginAddress)) {
            metadata = mCachedSpanLookup + 1;
            mCachedSpanLookup = metadata;
        } else {
            const auto found = std::upper_bound(
                compositionSpans.begin(), compositionSpans.end(), address,
                [](uint64_t value,
                   const Sm3dlPicaCommandListCompositionSpan& span) {
                    return value < span.BeginAddress;
                });
            if (found != compositionSpans.begin()) {
                const auto& candidate = *std::prev(found);
                if (address < candidate.EndAddress) {
                    metadata = &candidate;
                    mCachedSpanLookup = metadata;
                }
            }
        }
    }
    Sm3dlPicaCompositionAttribution composition{};
    if (metadata != nullptr) {
        composition = metadata->Attribution;
        if (composition.TemporalIdentity.Available()) {
            const uint64_t address = uint64_t{commandListAddress} +
                                     uint64_t{valueOffset} * 4U;
            if (composition.TemporalPacketBeginAddress == 0 ||
                address < composition.TemporalPacketBeginAddress ||
                address >= metadata->EndAddress) {
                composition.TemporalIdentity = {};
            } else {
                composition.TemporalIdentity.Slot +=
                    address - composition.TemporalPacketBeginAddress;
            }
        }
        composition.TemporalPacketBeginAddress = 0;
    } else if (mCommandListCompositionDomain ==
               Sm3dlPicaCompositionDomain::Ui) {
        composition.Layer = Sm3dlPicaCompositionLayer::Ui;
        composition.Provenance =
            Sm3dlPicaCompositionProvenance::NativeUiLifecycle;
    }
    auto domain = mCommandListCompositionDomain;
    switch (composition.Layer) {
        case Sm3dlPicaCompositionLayer::OpaqueWorld:
        case Sm3dlPicaCompositionLayer::TransparentWorld:
        case Sm3dlPicaCompositionLayer::Atmosphere:
            domain = Sm3dlPicaCompositionDomain::Scene;
            break;
        case Sm3dlPicaCompositionLayer::Ui:
            domain = Sm3dlPicaCompositionDomain::Ui;
            break;
        case Sm3dlPicaCompositionLayer::Unknown:
            break;
    }
    mVertexFloatWriter.SnapshotInto(mVertexFloatUniforms,
                                    mDirtyVertexFloatPagesMask,
                                    mVertexShader.FloatUniforms);
    if (!mGeometryShaderMirrored) {
        mGeometryFloatWriter.SnapshotInto(mGeometryFloatUniforms,
                                          mDirtyGeometryFloatPagesMask,
                                          mGeometryShader.FloatUniforms);
    }
    const Sm3dlPicaShaderState& geometryShader =
        mGeometryShaderMirrored ? mVertexShader : mGeometryShader;
    const Sm3dlPicaSharedLightBinding* sharedLight =
        (metadata != nullptr && domain == Sm3dlPicaCompositionDomain::Scene)
            ? ResolveSpanLightBinding(metadata)
            : nullptr;
    const Sm3dlPicaDefaultAttributesState& defaultAttrsSnapshot =
        SnapshotDefaultAttributes();
    outSource = Sm3dlPicaDrawPacketSource{
        commandListAddress,
        valueOffset,
        domain,
        composition,
        nullptr,
        sharedLight,
        indexed,
        &mPicaRegisters,
        &mPagedRegisters,
        &mVertexShader,
        &mVertexFloatUniforms,
        &geometryShader,
        &mFogLut,
        &mProcTexLuts,
        {},
        &mLightingLuts,
        &mDefaultAttributes,
        &defaultAttrsSnapshot,
    };
}

[[gnu::noinline]] bool Sm3dlNativePicaFrontend::SubmitDrawTriggerFast(
    uint32_t commandListAddress, uint32_t valueOffset, bool indexed,
    std::span<const Sm3dlPicaCommandListCompositionSpan> compositionSpans,
    std::string* error) {
    if (mPacketSink->ShouldDropDrawEarly(mPicaRegisters)) {
        return true;
    }
    mRegisterWriter.SnapshotInto(mPicaRegisters, mDirtyRegisterPagesMask,
                                 mPagedRegisters);
    struct LazyDrawContext {
        Sm3dlNativePicaFrontend* Frontend = nullptr;
        uint32_t CommandListAddress = 0;
        uint32_t ValueOffset = 0;
        bool Indexed = false;
        std::span<const Sm3dlPicaCommandListCompositionSpan> CompositionSpans;
        bool Materialized = false;
        Sm3dlPicaDrawPacketSource Source{};

        static const Sm3dlPicaDrawPacketSource& Materialize(void* raw) {
            auto& ctx = *static_cast<LazyDrawContext*>(raw);
            if (!ctx.Materialized) {
                ctx.Frontend->MaterializeDrawPacketSource(
                    ctx.CommandListAddress, ctx.ValueOffset, ctx.Indexed,
                    ctx.CompositionSpans, ctx.Source);
                ctx.Materialized = true;
            }
            return ctx.Source;
        }
    };
    LazyDrawContext ctx{
        this,
        commandListAddress,
        valueOffset,
        indexed,
        compositionSpans,
        false,
        {},
    };
    const Sm3dlPicaLazyDrawSource lazy{
        indexed,
        &mPicaRegisters,
        &mPagedRegisters,
        &mVertexShader,
        &mVertexFloatUniforms,
        &mDefaultAttributes,
        &LazyDrawContext::Materialize,
        &ctx,
    };
    return mPacketSink->SubmitLazyDrawPacketSource(lazy, error);
}

bool Sm3dlNativePicaFrontend::ExecuteCommandListFast(
    uint32_t commandListAddress, std::span<const uint32_t> commandListWords,
    std::span<const Sm3dlPicaCommandListCompositionSpan> compositionSpans,
    std::string* error) {
    const uint32_t* words = commandListWords.data();
    const uint32_t* end = words + commandListWords.size();
    const uint32_t* p = words;
    uint32_t jumpCount = 0U;
    bool drawSubmitted = false;
    bool stopRequested = false;
    uint32_t* const regs = mPicaRegisters.data();

    while (true) {
        p += static_cast<size_t>(p - words) & 1U;
        if (p >= end) {
            return true;
        }
        if (static_cast<size_t>(end - p) < 2U) [[unlikely]] {
            return true;
        }
        uint32_t value = p[0];
        uint32_t header = p[1];
        p += 2U;

        // Tight single-word pure-store burst: stays pinned in registers and
        // hands the terminating non-pure-store command straight to dispatch.
        uint32_t fastReg = (header & 0x0FFFFFFFU) - 0x000F0000U;
        if (fastReg < kPicaRegisterCount &&
            static_cast<uint8_t>(kRegDispatch[fastReg] - 1U) <
                kRegDispatchMaxPureRun) {
            uint32_t dirtyPages = mDirtyRegisterPagesMask;
            for (;;) {
                const uint32_t old = regs[fastReg];
                regs[fastReg] = value;
                dirtyPages |=
                    static_cast<uint32_t>(value != old)
                    << (fastReg >> Sm3dlPicaRegisterFile::PageShift);
                if (static_cast<size_t>(end - p) < 2U) {
                    mDirtyRegisterPagesMask = dirtyPages;
                    return true;
                }
                value = p[0];
                header = p[1];
                p += 2U;
                fastReg = (header & 0x0FFFFFFFU) - 0x000F0000U;
                if (fastReg >= kPicaRegisterCount ||
                    static_cast<uint8_t>(kRegDispatch[fastReg] - 1U) >=
                        kRegDispatchMaxPureRun) {
                    mDirtyRegisterPagesMask = dirtyPages;
                    break;
                }
            }
        }

        const uint16_t registerId = static_cast<uint16_t>(header);
        if (registerId < kPicaRegisterCount) [[likely]] {
            if (fastReg < kPicaRegisterCount) {
                if (fastReg == kPicaCommandBufferJump0 ||
                    fastReg == kPicaCommandBufferJump1) {
                    SetPicaRegister(registerId, value);
                    if (!PerformCommandBufferJump(
                            fastReg - kPicaCommandBufferJump0, jumpCount,
                            commandListWords, commandListAddress, error)) {
                        return false;
                    }
                    words = commandListWords.data();
                    end = words + commandListWords.size();
                    p = words;
                    continue;
                }
                if (fastReg == kPicaTriggerDraw ||
                    fastReg == kPicaTriggerDrawIndexed) {
                    const uint32_t valueOffset =
                        static_cast<uint32_t>(p - words) - 2U;
                    SetPicaRegister(registerId, value);
                    if (!SubmitDrawTriggerFast(
                            commandListAddress, valueOffset,
                            fastReg == kPicaTriggerDrawIndexed,
                            compositionSpans, error)) {
                        return false;
                    }
                    drawSubmitted = true;
                    continue;
                }
            }

            const uint8_t parameterMask =
                static_cast<uint8_t>((header >> 16U) & 0xFU);
            const uint32_t extraDataLength = (header >> 20U) & 0xFFU;
            const bool grouped = (header >> 31U) != 0;
            const uint8_t disp = kRegDispatch[registerId];
            const size_t remaining = static_cast<size_t>(end - p);
            if (disp > kRegDispatchMaxPureRun && extraDataLength <= remaining) {
                const std::span<const uint32_t> commandExtras(p, extraDataLength);
                bool handled = false;
                switch (disp) {
                case kRegDispatchVertexBoolIntUniform:
                    if (parameterMask == 0xFU &&
                        (!grouped || registerId + extraDataLength <=
                                         kPicaVertexShaderBase + 0x04U)) {
                        const bool mirror =
                            (regs[kPicaGeometryShaderExclusiveConfiguration] &
                             1U) == 0U &&
                            (regs[kPicaPipelineUseGeometryShader] & 3U) == 0U;
                        if (!mirror) {
                            MaterializeGeometryShaderIfMirrored();
                        }
                        const bool mirrorNow = mirror && !mGeometryShaderMirrored;
                        const auto applyBoolInt = [&](uint16_t id, uint32_t val) {
                            const uint16_t off = id - kPicaVertexShaderBase;
                            if (off == 0U) {
                                for (size_t b = 0U;
                                     b < mVertexShader.BooleanUniforms.size();
                                     ++b) {
                                    mVertexShader.BooleanUniforms[b] =
                                        (val & (1U << b)) != 0U;
                                }
                                if (mirrorNow) {
                                    mGeometryShader.BooleanUniforms =
                                        mVertexShader.BooleanUniforms;
                                }
                            } else {
                                const size_t idx = off - 1U;
                                mVertexShader.IntegerUniforms[idx] = {
                                    static_cast<uint8_t>(val),
                                    static_cast<uint8_t>(val >> 8U),
                                    static_cast<uint8_t>(val >> 16U),
                                    static_cast<uint8_t>(val >> 24U),
                                };
                                if (mirrorNow) {
                                    mGeometryShader.IntegerUniforms[idx] =
                                        mVertexShader.IntegerUniforms[idx];
                                }
                            }
                        };
                        if (!grouped) {
                            const uint32_t lastVal = extraDataLength == 0U
                                                         ? value
                                                         : commandExtras.back();
                            applyBoolInt(registerId, lastVal);
                            SetPicaRegister(registerId, lastVal);
                        } else {
                            uint32_t dirtyPages = mDirtyRegisterPagesMask;
                            const auto writeReg = [&](size_t id, uint32_t val) {
                                const uint32_t old = regs[id];
                                regs[id] = val;
                                dirtyPages |=
                                    static_cast<uint32_t>(val != old)
                                    << (id >> Sm3dlPicaRegisterFile::PageShift);
                            };
                            applyBoolInt(registerId, value);
                            writeReg(registerId, value);
                            for (size_t i = 0; i < extraDataLength; ++i) {
                                const auto id = static_cast<uint16_t>(
                                    registerId + 1U + i);
                                applyBoolInt(id, commandExtras[i]);
                                writeReg(id, commandExtras[i]);
                            }
                            mDirtyRegisterPagesMask = dirtyPages;
                        }
                        handled = true;
                    }
                    break;
                case kRegDispatchFogLut:
                    if (parameterMask == 0xFU &&
                        (!grouped || registerId + extraDataLength <=
                                         kPicaFogLutDataEnd)) {
                        uint32_t offset = regs[kPicaFogLutOffset] & 0xFFFFU;
                        const auto writeFog = [&](uint32_t w) {
                            const size_t slot = offset % mFogLut.size();
                            if (mFogLut.Values()[slot] != w) {
                                mFogLut[slot] = w;
                            }
                            offset = (offset + 1U) & 0xFFFFU;
                        };
                        writeFog(value);
                        for (uint32_t i = 0; i < extraDataLength; ++i) {
                            writeFog(commandExtras[i]);
                        }
                        SetPicaRegister(
                            kPicaFogLutOffset,
                            (regs[kPicaFogLutOffset] & 0xFFFF0000U) | offset);
                        if (!grouped) {
                            SetPicaRegister(registerId,
                                            extraDataLength == 0U
                                                ? value
                                                : commandExtras.back());
                        } else {
                            uint32_t dirtyPages = mDirtyRegisterPagesMask;
                            const auto writeReg = [&](size_t id, uint32_t val) {
                                const uint32_t old = regs[id];
                                regs[id] = val;
                                dirtyPages |=
                                    static_cast<uint32_t>(val != old)
                                    << (id >> Sm3dlPicaRegisterFile::PageShift);
                            };
                            writeReg(registerId, value);
                            for (size_t i = 0; i < extraDataLength; ++i) {
                                writeReg(registerId + 1U + i, commandExtras[i]);
                            }
                            mDirtyRegisterPagesMask = dirtyPages;
                        }
                        handled = true;
                    }
                    break;
                case kRegDispatchProcTexLut:
                    if (parameterMask == 0xFU &&
                        (!grouped || registerId + extraDataLength <=
                                         kPicaProcTexLutDataEnd)) {
                        const uint32_t config = regs[kPicaProcTexLutConfig];
                        uint32_t index = config & 0xFFU;
                        const uint32_t table = (config >> 8U) & 0xFU;
                        const auto writeAll = [&](auto& lut) {
                            auto writeOne = [&](uint32_t w) {
                                const size_t slot = index % lut.size();
                                if (lut.Values()[slot] != w) {
                                    lut[slot] = w;
                                }
                                index = (index + 1U) & 0xFFU;
                            };
                            writeOne(value);
                            for (uint32_t i = 0; i < extraDataLength; ++i) {
                                writeOne(commandExtras[i]);
                            }
                        };
                        switch (table) {
                        case 0U:
                            writeAll(mProcTexLuts.Noise);
                            break;
                        case 2U:
                            writeAll(mProcTexLuts.ColorMap);
                            break;
                        case 3U:
                            writeAll(mProcTexLuts.AlphaMap);
                            break;
                        case 4U:
                            writeAll(mProcTexLuts.Color);
                            break;
                        case 5U:
                            writeAll(mProcTexLuts.ColorDifference);
                            break;
                        default:
                            index = (index + 1U + extraDataLength) & 0xFFU;
                            break;
                        }
                        SetPicaRegister(kPicaProcTexLutConfig,
                                        (config & 0xFFFFFF00U) | index);
                        if (!grouped) {
                            SetPicaRegister(registerId,
                                            extraDataLength == 0U
                                                ? value
                                                : commandExtras.back());
                        } else {
                            uint32_t dirtyPages = mDirtyRegisterPagesMask;
                            const auto writeReg = [&](size_t id, uint32_t val) {
                                const uint32_t old = regs[id];
                                regs[id] = val;
                                dirtyPages |=
                                    static_cast<uint32_t>(val != old)
                                    << (id >> Sm3dlPicaRegisterFile::PageShift);
                            };
                            writeReg(registerId, value);
                            for (size_t i = 0; i < extraDataLength; ++i) {
                                writeReg(registerId + 1U + i, commandExtras[i]);
                            }
                            mDirtyRegisterPagesMask = dirtyPages;
                        }
                        handled = true;
                    }
                    break;
                case kRegDispatchVertexFloatUniform:
                    if (parameterMask == 0xFU &&
                        (!grouped || registerId + extraDataLength <=
                                         kPicaVertexShaderBase + 0x18U)) {
                        WriteVertexFloatUniformWords({&value, 1U},
                                                     commandExtras);
                        if (!grouped) {
                            SetPicaRegister(registerId,
                                            extraDataLength == 0U
                                                ? value
                                                : commandExtras.back());
                        } else {
                            uint32_t dirtyPages = mDirtyRegisterPagesMask;
                            const auto writeReg = [&](size_t id, uint32_t val) {
                                const uint32_t old = regs[id];
                                regs[id] = val;
                                dirtyPages |=
                                    static_cast<uint32_t>(val != old)
                                    << (id >> Sm3dlPicaRegisterFile::PageShift);
                            };
                            writeReg(registerId, value);
                            for (size_t i = 0; i < extraDataLength; ++i) {
                                writeReg(registerId + 1U + i, commandExtras[i]);
                            }
                            mDirtyRegisterPagesMask = dirtyPages;
                        }
                        handled = true;
                    }
                    break;
                case kRegDispatchLightingLut:
                    if (parameterMask == 0xFU &&
                        (!grouped || registerId + extraDataLength <=
                                         kPicaLightingLutDataEnd)) {
                        WriteLightingLutWords({&value, 1U}, commandExtras);
                        if (!grouped) {
                            SetPicaRegister(registerId,
                                            extraDataLength == 0U
                                                ? value
                                                : commandExtras.back());
                        } else {
                            uint32_t dirtyPages = mDirtyRegisterPagesMask;
                            const auto writeReg = [&](size_t id, uint32_t val) {
                                const uint32_t old = regs[id];
                                regs[id] = val;
                                dirtyPages |=
                                    static_cast<uint32_t>(val != old)
                                    << (id >> Sm3dlPicaRegisterFile::PageShift);
                            };
                            writeReg(registerId, value);
                            for (size_t i = 0; i < extraDataLength; ++i) {
                                writeReg(registerId + 1U + i, commandExtras[i]);
                            }
                            mDirtyRegisterPagesMask = dirtyPages;
                        }
                        handled = true;
                    }
                    break;
                case kRegDispatchDefaultAttribute:
                    handled = ApplyDefaultAttributeCommand(
                        registerId, grouped, parameterMask, value,
                        commandExtras);
                    break;
                case kRegDispatchVertexProgram:
                    handled = ApplyVertexProgramCommand(
                        registerId, grouped, parameterMask, value,
                        commandExtras);
                    break;
                default:
                    break;
                }
                if (handled) {
                    p += extraDataLength;
                    continue;
                }
            } else if (disp != kRegDispatchSlow &&
                       disp <= kRegDispatchMaxPureRun) {
                if (extraDataLength == 0U) {
                    if (parameterMask == 0xFU) {
                        SetPicaRegister(registerId, value);
                    } else {
                        const uint32_t mask =
                            kExpandedParameterMasks[parameterMask];
                        SetPicaRegister(
                            registerId,
                            (regs[registerId] & ~mask) | (value & mask));
                    }
                    continue;
                }
                if (extraDataLength <= remaining) {
                    if (!grouped) {
                        const uint32_t lastValue = p[extraDataLength - 1U];
                        if (parameterMask == 0xFU) {
                            SetPicaRegister(registerId, lastValue);
                        } else {
                            const uint32_t mask =
                                kExpandedParameterMasks[parameterMask];
                            SetPicaRegister(
                                registerId,
                                (regs[registerId] & ~mask) |
                                    (lastValue & mask));
                        }
                        p += extraDataLength;
                        continue;
                    }
                    if (extraDataLength < disp) {
                        uint32_t dirtyPages = mDirtyRegisterPagesMask;
                        const auto writeReg = [&](size_t id, uint32_t val) {
                            const uint32_t old = regs[id];
                            regs[id] = val;
                            dirtyPages |=
                                static_cast<uint32_t>(val != old)
                                << (id >> Sm3dlPicaRegisterFile::PageShift);
                        };
                        if (parameterMask == 0xFU) {
                            writeReg(registerId, value);
                            for (uint32_t i = 0; i < extraDataLength; ++i) {
                                writeReg(registerId + 1U + i, p[i]);
                            }
                        } else {
                            const uint32_t mask =
                                kExpandedParameterMasks[parameterMask];
                            const uint32_t keep = ~mask;
                            writeReg(registerId,
                                     (regs[registerId] & keep) |
                                         (value & mask));
                            for (uint32_t i = 0; i < extraDataLength; ++i) {
                                const size_t id = registerId + 1U + i;
                                writeReg(id,
                                         (regs[id] & keep) | (p[i] & mask));
                            }
                        }
                        mDirtyRegisterPagesMask = dirtyPages;
                        p += extraDataLength;
                        continue;
                    }
                }
            }
        }

        const uint32_t valueOffset = static_cast<uint32_t>(p - words) - 2U;
        size_t cursor = static_cast<size_t>(p - words);
        if (!ExecuteCommandListSlowCommand(
                commandListAddress, commandListWords, cursor, jumpCount,
                valueOffset, value, header, registerId, drawSubmitted,
                stopRequested, compositionSpans, error)) {
            return false;
        }
        words = commandListWords.data();
        end = words + commandListWords.size();
        p = words + cursor;
        if (stopRequested) {
            return true;
        }
    }
}

[[gnu::noinline]] bool Sm3dlNativePicaFrontend::ExecuteCommandListSlowCommand(
    uint32_t& commandListAddress, std::span<const uint32_t>& commandListWords,
    size_t& cursor, uint32_t& jumpCount, uint32_t valueOffset, uint32_t value,
    uint32_t header, uint16_t registerId, bool& drawSubmitted,
    bool& stopRequested,
    std::span<const Sm3dlPicaCommandListCompositionSpan> compositionSpans,
    std::string* error) {
    const bool diagnostic = mDiagnosticHistoryEnabled;
    const uint8_t parameterMask = static_cast<uint8_t>((header >> 16U) & 0xFU);
    const uint32_t extraDataLength = (header >> 20U) & 0xFFU;
    const bool grouped = (header >> 31U) != 0;
    const uint32_t* words = commandListWords.data();
    const size_t totalWords = commandListWords.size();
    std::optional<uint32_t> pendingJumpChannel;

    const auto resolveComposition =
        [&](uint32_t offsetWords) -> const Sm3dlPicaCommandListCompositionSpan* {
        if (mCommandListCompositionDomain == Sm3dlPicaCompositionDomain::Ui) {
            return nullptr;
        }
        const uint64_t address = static_cast<uint64_t>(commandListAddress) +
                                 static_cast<uint64_t>(offsetWords) * 4U;
        const auto found = std::upper_bound(
            compositionSpans.begin(), compositionSpans.end(), address,
            [](uint64_t v, const Sm3dlPicaCommandListCompositionSpan& span) {
                return v < span.BeginAddress;
            });
        if (found == compositionSpans.begin()) {
            return nullptr;
        }
        const auto& candidate = *std::prev(found);
        return address < candidate.EndAddress ? &candidate : nullptr;
    };

    const auto applyWrite = [&](uint16_t id, uint32_t writeValue,
                                uint32_t offsetWords) -> bool {
        const bool supported = id < kPicaRegisterCount;
        uint32_t finalValue = writeValue;
        if (supported) {
            const uint32_t mask = kExpandedParameterMasks[parameterMask];
            finalValue =
                (mPicaRegisters[id] & ~mask) | (writeValue & mask);
            SetPicaRegister(id, finalValue);
            if (id != kPicaTriggerDraw && id != kPicaTriggerDrawIndexed &&
                id != kPicaCommandBufferJump0 &&
                id != kPicaCommandBufferJump1 && id != kPicaIrqRequest) {
                ApplyShaderRegisterSideEffects(id, finalValue);
            }
        }
        if (mDiagnosticHistoryEnabled) {
            mPendingRegisterWrites.push_back(
                {commandListAddress, offsetWords, id, parameterMask, supported,
                 writeValue, finalValue});
        }
        if (id == kPicaCommandBufferJump0 || id == kPicaCommandBufferJump1) {
            pendingJumpChannel = id - kPicaCommandBufferJump0;
        }
        if (id == kPicaTriggerDraw || id == kPicaTriggerDrawIndexed) {
            if (mInPlaceDrawPackets && !mDiagnosticHistoryEnabled &&
                mPacketSink != nullptr) {
                if (!SubmitDrawTriggerFast(commandListAddress, offsetWords,
                                           id == kPicaTriggerDrawIndexed,
                                           compositionSpans, error)) {
                    return false;
                }
                drawSubmitted = true;
            } else {
                if (!mLightingLuts->ContentHashAvailable ||
                    !mPendingLutRuns.empty()) {
                    HashLightingLuts();
                }
                const auto* metadata = resolveComposition(offsetWords);
                auto composition =
                    metadata != nullptr
                        ? metadata->Attribution
                        : (mCommandListCompositionDomain ==
                                   Sm3dlPicaCompositionDomain::Ui
                               ? Sm3dlPicaCompositionAttribution{
                                     Sm3dlPicaCompositionLayer::Ui,
                                     Sm3dlPicaCompositionProvenance::
                                         NativeUiLifecycle,
                                     0U, 0U}
                               : Sm3dlPicaCompositionAttribution{});
                if (composition.TemporalIdentity.Available()) {
                    const uint64_t address = uint64_t{commandListAddress} +
                                             uint64_t{offsetWords} * 4U;
                    if (metadata == nullptr ||
                        composition.TemporalPacketBeginAddress == 0 ||
                        address < composition.TemporalPacketBeginAddress ||
                        address >= metadata->EndAddress) {
                        composition.TemporalIdentity = {};
                    } else {
                        composition.TemporalIdentity.Slot +=
                            address - composition.TemporalPacketBeginAddress;
                    }
                }
                composition.TemporalPacketBeginAddress = 0;
                auto domain = mCommandListCompositionDomain;
                switch (composition.Layer) {
                    case Sm3dlPicaCompositionLayer::OpaqueWorld:
                    case Sm3dlPicaCompositionLayer::TransparentWorld:
                    case Sm3dlPicaCompositionLayer::Atmosphere:
                        domain = Sm3dlPicaCompositionDomain::Scene;
                        break;
                    case Sm3dlPicaCompositionLayer::Ui:
                        domain = Sm3dlPicaCompositionDomain::Ui;
                        break;
                    case Sm3dlPicaCompositionLayer::Unknown:
                        break;
                }
                mRegisterWriter.SnapshotInto(mPicaRegisters,
                                             mDirtyRegisterPagesMask,
                                             mPagedRegisters);
                mVertexFloatWriter.SnapshotInto(mVertexFloatUniforms,
                                                mDirtyVertexFloatPagesMask,
                                                mVertexShader.FloatUniforms);
                if (!mGeometryShaderMirrored) {
                    mGeometryFloatWriter.SnapshotInto(
                        mGeometryFloatUniforms, mDirtyGeometryFloatPagesMask,
                        mGeometryShader.FloatUniforms);
                }
                const Sm3dlPicaShaderState& geometryShader =
                    mGeometryShaderMirrored ? mVertexShader : mGeometryShader;
                const Sm3dlPicaDefaultAttributesState& defaultAttrsSnapshot =
                    SnapshotDefaultAttributes();
                Sm3dlPicaDrawPacket draw(
                    commandListAddress, offsetWords, domain, composition,
                    id == kPicaTriggerDrawIndexed, mPagedRegisters,
                    mVertexShader, geometryShader, mFogLut, mProcTexLuts,
                    mLightingLuts, defaultAttrsSnapshot);
                if (metadata != nullptr &&
                    domain == Sm3dlPicaCompositionDomain::Scene) {
                    if (const auto* sharedLight =
                            ResolveSpanLightBinding(metadata)) {
                        draw.LightBinding = *sharedLight;
                    }
                }
                if (mPacketSink != nullptr &&
                    !mPacketSink->SubmitDrawPacket(draw, error)) {
                    return false;
                }
                drawSubmitted = true;
                if (mDiagnosticHistoryEnabled) {
                    mPendingDrawPackets.push_back(std::move(draw));
                }
            }
        }
        if (id == kPicaIrqRequest && supported) {
            const uint32_t request = mPicaRegisters[kPicaIrqRequest];
            const uint32_t compare = mPicaRegisters[kPicaIrqCompare];
            const bool byteMatches =
                (request & 0xFFU) == (compare & 0xFFU) ||
                ((request >> 8U) & 0xFFU) == ((compare >> 8U) & 0xFFU) ||
                ((request >> 16U) & 0xFFU) == ((compare >> 16U) & 0xFFU) ||
                ((request >> 24U) & 0xFFU) == ((compare >> 24U) & 0xFFU);
            if (byteMatches) {
                if (!drawSubmitted) {
                    if (!(mPacketSink != nullptr &&
                          mPacketSink->QueuesInterruptsAfterGpuWork() &&
                          mPacketSink->SubmitInterruptAfterGpuWork(
                              Sm3dlPicaInterruptId::P3d, nullptr))) {
                        mPendingInterrupts.push_back(Sm3dlPicaInterruptId::P3d);
                    }
                } else if (mPacketSink != nullptr &&
                           !mPacketSink->SubmitInterruptAfterGpuWork(
                               Sm3dlPicaInterruptId::P3d, error)) {
                    return false;
                }
                stopRequested = mPicaRegisters[kPicaIrqAutoStop] != 0U;
            }
        }
        return true;
    };

    const uint32_t storeMask = kExpandedParameterMasks[parameterMask];
    const auto storesOnly = [&](uint32_t id) {
        return id < kPicaRegisterCount && !kRegisterWriteHasEffect[id] &&
               !diagnostic;
    };
    if (storesOnly(registerId)) {
        SetPicaRegister(registerId, (mPicaRegisters[registerId] & ~storeMask) |
                                        (value & storeMask));
    } else if (!applyWrite(registerId, value, valueOffset)) {
        return false;
    }
    if (extraDataLength > totalWords - cursor) {
        SetError(error, "PICA command list extra data is truncated");
        return false;
    }
    const auto extraWords = commandListWords.subspan(cursor, extraDataLength);
    if (extraDataLength != 0U && registerId < kPicaRegisterCount &&
        kRegisterStartsDataRun[registerId] &&
        (ApplyVertexFloatUniformRun(registerId, grouped, parameterMask,
                                    extraWords) ||
         ApplyLightingLutRun(registerId, grouped, parameterMask, extraWords) ||
         ApplyVertexProgramRun(registerId, grouped, parameterMask,
                               extraWords))) {
        cursor += extraDataLength;
    } else {
        for (uint32_t index = 0; index < extraDataLength; ++index) {
            const uint32_t extraOffset = static_cast<uint32_t>(cursor);
            const uint16_t extraRegister = static_cast<uint16_t>(
                registerId + (grouped ? index + 1U : 0U));
            const uint32_t extraValue = words[cursor++];
            if (storesOnly(extraRegister)) {
                SetPicaRegister(extraRegister,
                                (mPicaRegisters[extraRegister] & ~storeMask) |
                                    (extraValue & storeMask));
            } else if (!applyWrite(extraRegister, extraValue, extraOffset)) {
                return false;
            }
        }
    }
    if (pendingJumpChannel.has_value()) {
        // The jump takes effect at the end of the packet that wrote it (SM3DL
        // writes SIZE0/1, ADDR0/1 and JUMP0 in a single grouped write).
        const uint32_t channel = *pendingJumpChannel;
        pendingJumpChannel.reset();
        if (!PerformCommandBufferJump(channel, jumpCount, commandListWords,
                                      commandListAddress, error)) {
            return false;
        }
        cursor = 0U;
    }
    return true;
}

std::optional<uint32_t> Sm3dlNativePicaFrontend::ReadHardwareRegister(
    uint32_t offset) const {
    const auto found = mHardwareRegisters.find(offset);
    return found == mHardwareRegisters.end()
               ? std::nullopt
               : std::optional<uint32_t>(found->second);
}

size_t Sm3dlNativePicaFrontend::HardwareWriteCount() const {
    return mHardwareWriteCount;
}

std::span<const Sm3dlPicaHardwareRegisterWrite>
Sm3dlNativePicaFrontend::PendingWrites() const {
    return mPendingWrites;
}

std::vector<Sm3dlPicaHardwareRegisterWrite>
Sm3dlNativePicaFrontend::TakePendingWrites() {
    auto result = std::move(mPendingWrites);
    mPendingWrites.clear();
    return result;
}

std::optional<uint32_t> Sm3dlNativePicaFrontend::ReadPicaRegister(
    uint16_t registerId) const {
    return registerId < mPicaRegisters.size()
               ? std::optional<uint32_t>(mPicaRegisters[registerId])
               : std::nullopt;
}

std::span<const Sm3dlGspCommandPacket>
Sm3dlNativePicaFrontend::PendingGspCommands() const {
    return mPendingGspCommands;
}

std::span<const Sm3dlPicaRegisterWrite>
Sm3dlNativePicaFrontend::PendingRegisterWrites() const {
    return mPendingRegisterWrites;
}

std::span<const Sm3dlPicaDrawPacket>
Sm3dlNativePicaFrontend::PendingDrawPackets() const {
    return mPendingDrawPackets;
}

std::vector<Sm3dlPicaInterruptId>
Sm3dlNativePicaFrontend::TakePendingInterrupts() {
    auto result = std::move(mPendingInterrupts);
    mPendingInterrupts.clear();
    return result;
}

size_t Sm3dlNativePicaFrontend::DrainPendingInterrupts(
    uint8_t* inlineOut, size_t inlineCapacity,
    std::vector<uint8_t>* overflowOut) {
    size_t inlineCount = 0U;
    for (const auto interrupt : mPendingInterrupts) {
        const uint8_t value = static_cast<uint8_t>(interrupt);
        if (inlineCount < inlineCapacity) {
            inlineOut[inlineCount++] = value;
        } else if (overflowOut != nullptr) {
            overflowOut->push_back(value);
        }
    }
    mPendingInterrupts.clear();
    return inlineCount;
}

struct Sm3dlNativePicaFrontend::RawStateSnapshot {
    std::vector<std::pair<uint32_t, uint32_t>> HardwareRegisters;
    std::array<uint32_t, 0x300> PicaRegisters{};
    Sm3dlPicaShaderState VertexShader;
    std::array<std::array<float, 4>, 96> VertexFloatUniforms{};
    bool GeometryShaderMirrored = true;
    Sm3dlPicaShaderState GeometryShader;
    std::array<std::array<float, 4>, 96> GeometryFloatUniforms{};
    Sm3dlPicaFogLutState FogLut;
    Sm3dlPicaProcTexLutState ProcTexLuts;
    std::array<uint32_t, Sm3dlPicaLightingLutState::PackedEntryCount> LightingLuts{};
    std::array<std::array<float, 4>, 16> DefaultAttributes{};
    PackedAttributeQueue VertexUniformQueue{};
    PackedAttributeQueue GeometryUniformQueue{};
    PackedAttributeQueue DefaultAttributeQueue{};
    std::vector<Sm3dlPicaInterruptId> PendingInterrupts;
    size_t HardwareWriteCount = 0U;
    bool DiagnosticHistoryEnabled = false;
};

std::shared_ptr<const Sm3dlNativePicaFrontend::RawStateSnapshot>
Sm3dlNativePicaFrontend::CaptureRawStateSnapshot() const {
    auto raw = std::make_shared<RawStateSnapshot>();
    raw->HardwareRegisters.assign(mHardwareRegisters.begin(), mHardwareRegisters.end());
    raw->PicaRegisters = mPicaRegisters;
    raw->VertexShader = mVertexShader;
    raw->VertexFloatUniforms = mVertexFloatUniforms;
    raw->GeometryShaderMirrored = mGeometryShaderMirrored;
    if (!mGeometryShaderMirrored) {
        raw->GeometryShader = mGeometryShader;
        raw->GeometryFloatUniforms = mGeometryFloatUniforms;
    }
    raw->FogLut = mFogLut;
    raw->ProcTexLuts = mProcTexLuts;
    raw->LightingLuts = LightingLutEntriesWithPending();
    raw->DefaultAttributes = mDefaultAttributes;
    raw->VertexUniformQueue = mVertexUniformQueue;
    raw->GeometryUniformQueue = mGeometryUniformQueue;
    raw->DefaultAttributeQueue = mDefaultAttributeQueue;
    raw->PendingInterrupts = mPendingInterrupts;
    raw->HardwareWriteCount = mHardwareWriteCount;
    raw->DiagnosticHistoryEnabled = mDiagnosticHistoryEnabled;
    return raw;
}

bool Sm3dlNativePicaFrontend::RestoreRawStateSnapshot(const RawStateSnapshot& raw) {
    mHardwareRegisters.clear();
    mHardwareRegisters.reserve(raw.HardwareRegisters.size());
    for (const auto& [addr, val] : raw.HardwareRegisters) {
        mHardwareRegisters.emplace(addr, val);
    }
    mPicaRegisters = raw.PicaRegisters;
    mRegisterWriter.Invalidate();
    mPagedRegisters = Sm3dlPicaRegisterFile{};
    mDirtyRegisterPagesMask = 0xFFFFFFU;
    mVertexShader = raw.VertexShader;
    mVertexFloatUniforms = raw.VertexFloatUniforms;
    mVertexFloatWriter.Invalidate();
    mDirtyVertexFloatPagesMask = 0xFFFFFFU;
    mGeometryShaderMirrored = raw.GeometryShaderMirrored;
    if (!mGeometryShaderMirrored) {
        mGeometryShader = raw.GeometryShader;
        mGeometryFloatUniforms = raw.GeometryFloatUniforms;
    } else {
        mGeometryShader = raw.VertexShader;
        mGeometryFloatUniforms = raw.VertexFloatUniforms;
    }
    mGeometryFloatWriter.Invalidate();
    mDirtyGeometryFloatPagesMask = 0xFFFFFFU;
    mFogLut = raw.FogLut;
    mProcTexLuts = raw.ProcTexLuts;
    auto lightingLuts = std::make_shared<Sm3dlPicaLightingLutState>();
    lightingLuts->PackedEntries = raw.LightingLuts;
    lightingLuts->ContentHash = ComputeSm3dlPicaLightingLutContentHash(*lightingLuts);
    lightingLuts->ContentHashAvailable = true;
    mLightingLuts = std::move(lightingLuts);
    mLightingLutPrefilterValid = false;
    mLightingLutsCanonical = false;
    mPendingLutRuns.clear();
    mPendingLutWords.clear();
    mPendingLutTablesMask = 0U;
    mDefaultAttributes = raw.DefaultAttributes;
    mDefaultAttributesSnapshot.ResetToZero();
    mDefaultAttributesDirty = true;
    mCachedSpanLookup = nullptr;
    mCachedSpanMetadata = nullptr;
    mCachedSpanLightBinding.Reset();
    mVertexUniformQueue = raw.VertexUniformQueue;
    mGeometryUniformQueue = raw.GeometryUniformQueue;
    mDefaultAttributeQueue = raw.DefaultAttributeQueue;
    mPendingInterrupts = raw.PendingInterrupts;
    mHardwareWriteCount = raw.HardwareWriteCount;
    mDiagnosticHistoryEnabled = raw.DiagnosticHistoryEnabled;
    mPendingWrites.clear();
    mPendingGspCommands.clear();
    mPendingRegisterWrites.clear();
    mPendingDrawPackets.clear();
    return true;
}

nlohmann::json Sm3dlNativePicaFrontend::EncodeRawStateSnapshot(
    const RawStateSnapshot& raw) {
    std::vector<std::pair<uint32_t, uint32_t>> hardwareRegisters = raw.HardwareRegisters;
    std::sort(hardwareRegisters.begin(), hardwareRegisters.end());
    nlohmann::json interrupts = nlohmann::json::array();
    for (const auto interrupt : raw.PendingInterrupts) {
        interrupts.push_back(static_cast<uint32_t>(interrupt));
    }
    return {
        {"format", "sm3dl_native_pica_frontend_state_v1"},
        {"hardware_registers", std::move(hardwareRegisters)},
        {"pica_registers", raw.PicaRegisters},
        {"vertex_shader", EncodeShaderState(raw.VertexShader, raw.VertexFloatUniforms)},
        {"geometry_shader",
         raw.GeometryShaderMirrored
             ? EncodeShaderState(raw.VertexShader, raw.VertexFloatUniforms)
             : EncodeShaderState(raw.GeometryShader, raw.GeometryFloatUniforms)},
        {"fog_lut", raw.FogLut.Values()},
        {"proctex_luts",
         {{"noise", raw.ProcTexLuts.Noise.Values()},
          {"color_map", raw.ProcTexLuts.ColorMap.Values()},
          {"alpha_map", raw.ProcTexLuts.AlphaMap.Values()},
          {"color", raw.ProcTexLuts.Color.Values()},
          {"color_difference", raw.ProcTexLuts.ColorDifference.Values()}}},
        {"lighting_luts", raw.LightingLuts},
        {"default_attributes", raw.DefaultAttributes},
        {"vertex_uniform_queue",
         {{"words", raw.VertexUniformQueue.Words},
          {"count", raw.VertexUniformQueue.Count}}},
        {"geometry_uniform_queue",
         {{"words", raw.GeometryUniformQueue.Words},
          {"count", raw.GeometryUniformQueue.Count}}},
        {"default_attribute_queue",
         {{"words", raw.DefaultAttributeQueue.Words},
          {"count", raw.DefaultAttributeQueue.Count}}},
        {"pending_interrupts", std::move(interrupts)},
        {"hardware_write_count", raw.HardwareWriteCount},
        {"diagnostic_history_enabled", raw.DiagnosticHistoryEnabled},
    };
}

nlohmann::json Sm3dlNativePicaFrontend::CaptureState() const {
    return EncodeRawStateSnapshot(*CaptureRawStateSnapshot());
}

bool Sm3dlNativePicaFrontend::RestoreState(const nlohmann::json& state,
                                           std::string* error) {
    try {
        if (!state.is_object() ||
            state.value("format", std::string{}) !=
                "sm3dl_native_pica_frontend_state_v1") {
            SetError(error, "native PICA frontend state format is invalid");
            return false;
        }
        std::unordered_map<uint32_t, uint32_t> hardwareRegisters;
        for (const auto& entry : state.at("hardware_registers")) {
            const auto pair = entry.get<std::pair<uint32_t, uint32_t>>();
            if (!hardwareRegisters.emplace(pair).second) {
                SetError(error,
                         "native PICA hardware register state is duplicated");
                return false;
            }
        }
        decltype(mPicaRegisters) picaRegisters =
            state.at("pica_registers").get<decltype(mPicaRegisters)>();
        Sm3dlPicaShaderState vertexShader;
        Sm3dlPicaShaderState geometryShader;
        std::array<std::array<float, 4>, 96> vertexFloatUniforms{};
        std::array<std::array<float, 4>, 96> geometryFloatUniforms{};
        if (!DecodeShaderState(state.at("vertex_shader"), vertexShader,
                               vertexFloatUniforms) ||
            !DecodeShaderState(state.at("geometry_shader"), geometryShader,
                               geometryFloatUniforms)) {
            SetError(error, "native PICA shader state is invalid");
            return false;
        }
        auto lightingLuts =
            std::make_shared<Sm3dlPicaLightingLutState>();
        if (const auto iterator = state.find("lighting_luts");
            iterator != state.end()) {
            lightingLuts->PackedEntries =
                iterator->get<decltype(lightingLuts->PackedEntries)>();
        }
        lightingLuts->ContentHash =
            ComputeSm3dlPicaLightingLutContentHash(*lightingLuts);
        lightingLuts->ContentHashAvailable = true;
        const auto decodeQueue = [](const nlohmann::json& encoded,
                                    PackedAttributeQueue& queue) {
            queue.Words =
                encoded.at("words").get<decltype(queue.Words)>();
            queue.Count = encoded.at("count").get<size_t>();
            return queue.Count <= queue.Words.size();
        };
        PackedAttributeQueue vertexQueue;
        PackedAttributeQueue geometryQueue;
        PackedAttributeQueue defaultQueue;
        if (!decodeQueue(state.at("vertex_uniform_queue"), vertexQueue) ||
            !decodeQueue(state.at("geometry_uniform_queue"),
                         geometryQueue) ||
            !decodeQueue(state.at("default_attribute_queue"),
                         defaultQueue)) {
            SetError(error, "native PICA packed attribute queue is invalid");
            return false;
        }
        std::vector<Sm3dlPicaInterruptId> interrupts;
        for (const auto& encoded : state.at("pending_interrupts")) {
            const uint32_t raw = encoded.get<uint32_t>();
            if (raw > static_cast<uint32_t>(Sm3dlPicaInterruptId::Dma)) {
                SetError(error, "native PICA interrupt state is invalid");
                return false;
            }
            interrupts.push_back(static_cast<Sm3dlPicaInterruptId>(raw));
        }

        mHardwareRegisters = std::move(hardwareRegisters);
        mPicaRegisters = picaRegisters;
        mRegisterWriter.Invalidate();
        mPagedRegisters = Sm3dlPicaRegisterFile{};
        mDirtyRegisterPagesMask = 0xFFFFFFU;
        mVertexShader = std::move(vertexShader);
        mGeometryShader = std::move(geometryShader);
        mVertexFloatUniforms = vertexFloatUniforms;
        mVertexFloatWriter.Invalidate();
        mDirtyVertexFloatPagesMask = 0xFFFFFFU;
        mGeometryFloatUniforms = geometryFloatUniforms;
        mGeometryFloatWriter.Invalidate();
        mDirtyGeometryFloatPagesMask = 0xFFFFFFU;
        mGeometryShaderMirrored = false;
        mFogLut = state.at("fog_lut").get<decltype(mFogLut)::Array>();
        mProcTexLuts = {};
        if (const auto iterator = state.find("proctex_luts");
            iterator != state.end()) {
            mProcTexLuts.Noise =
                iterator->at("noise").get<decltype(mProcTexLuts.Noise)::Array>();
            mProcTexLuts.ColorMap = iterator->at("color_map")
                                           .get<decltype(mProcTexLuts.ColorMap)::Array>();
            mProcTexLuts.AlphaMap = iterator->at("alpha_map")
                                           .get<decltype(mProcTexLuts.AlphaMap)::Array>();
            mProcTexLuts.Color =
                iterator->at("color").get<decltype(mProcTexLuts.Color)::Array>();
            mProcTexLuts.ColorDifference =
                iterator->at("color_difference")
                    .get<decltype(mProcTexLuts.ColorDifference)::Array>();
        }
        mLightingLuts = std::move(lightingLuts);
        mLightingLutPrefilterValid = false;
        mLightingLutsCanonical = false;
        mPendingLutRuns.clear();
        mPendingLutWords.clear();
        mPendingLutTablesMask = 0U;
        mDefaultAttributes = state.at("default_attributes")
                                 .get<decltype(mDefaultAttributes)>();
        mDefaultAttributesSnapshot.ResetToZero();
        mDefaultAttributesDirty = true;
        mCachedSpanLookup = nullptr;
        mCachedSpanMetadata = nullptr;
        mCachedSpanLightBinding.Reset();
        mVertexUniformQueue = vertexQueue;
        mGeometryUniformQueue = geometryQueue;
        mDefaultAttributeQueue = defaultQueue;
        mPendingInterrupts = std::move(interrupts);
        mHardwareWriteCount =
            state.at("hardware_write_count").get<size_t>();
        mDiagnosticHistoryEnabled =
            state.at("diagnostic_history_enabled").get<bool>();
        mPendingWrites.clear();
        mPendingGspCommands.clear();
        mPendingRegisterWrites.clear();
        mPendingDrawPackets.clear();
        return true;
    } catch (const std::exception& exception) {
        if (error != nullptr) {
            *error = std::string("native PICA frontend state decode failed: ") +
                     exception.what();
        }
        return false;
    }
}

} // namespace Sm3dlNativeGame
