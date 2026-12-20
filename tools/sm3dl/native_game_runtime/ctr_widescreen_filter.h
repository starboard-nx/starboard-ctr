#pragma once

// Generic 16:9 widescreen PICA packet filter for 3DS titles that keep a
// separate lower-screen presentation (non-SM3DL dual-screen titles).
//
// Sits between Sm3dlNativePicaFrontend and Sm3dlNativePicaSubmissionQueue:
//  - Upper-screen 3D perspective draws (240x400 viewport, perspective w row)
//    stretch over the widened 16:9 top target while shrinking the horizontal
//    clip axis (uniform row FirstRow + 1) by 1 / wideFactor so 3D geometry
//    keeps exact proportions and reveals more world on the left and right.
//  - Upper-screen 2D orthographic draws keep 1:1 native proportions on the
//    widened target: full-width fades/wipes stretch edge-to-edge, corner HUD
//    widgets anchor to the 16:9 left/right edge, and dialogue boxes / logos
//    stay centered.
//  - Lower-screen draws into a shared 240x400 target (viewport height <= 322)
//    scale linearly across the target so sub-rectangle display transfers blit
//    a clean 4:3 lower-screen display texture, while tracking whether the
//    lower screen currently has visible content (used to auto-hide boot menus).

#include "ctr_adaptive_cert_probe.h"
#if defined(CTR_WIDESCREEN_FILTER_DETAIL_ONLY)
#include "../native_pica_frontend/pica_vertex_program_cpu.h"
#else
#include "ctr_single_screen.h"
#include "ctr_title_profile.h"
#include "pica_vertex_program_cpu.h"
#include "sm3dl_native_pica_draw_state.h"
#include "sm3dl_native_pica_frontend.h"
#include "sm3dl_native_pica_submission.h"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

namespace Sm3dlNativeGame {

namespace CtrWidescreenMeasureDetail {

inline constexpr uint32_t kMaxMeasuredVertices = 1536U;
inline constexpr uint32_t kMaxContentMemoVertices = 64U;
inline constexpr size_t kMemoEntries = 512U;
inline constexpr size_t kMaxVersionLoaders = 4U;

inline constexpr uint8_t kVertexFmtSignedByte = 0U;
inline constexpr uint8_t kVertexFmtUnsignedByte = 1U;
inline constexpr uint8_t kVertexFmtSignedShort = 2U;
inline constexpr uint8_t kVertexFmtFloat = 3U;

inline constexpr uint8_t kDirtyViewportScissor = 1U << 0U;
inline constexpr uint8_t kDirtyTextures = 1U << 1U;
inline constexpr uint8_t kDirtyFramebufferOutput = 1U << 2U;
inline constexpr uint8_t kDirtyVertexPage16 = 1U << 3U;
inline constexpr uint8_t kDirtyVertexPage17 = 1U << 4U;
inline constexpr uint8_t kDirtyVertexInput = kDirtyVertexPage16 | kDirtyVertexPage17;
inline constexpr uint8_t kDirtyTopology = 1U << 5U;
inline constexpr uint8_t kDirtyShaderInterface = 1U << 6U;
inline constexpr uint8_t kDirtyAll = 0x7FU;

// Bit-level finiteness checks via const-ref + memcpy survive -ffast-math
// on both GCC and Clang (by-value float/double parameters get nofpclass).
[[nodiscard]] inline bool IsFiniteBits(const float& v) noexcept {
    uint32_t bits = 0U;
    std::memcpy(&bits, &v, sizeof(bits));
    return (bits & 0x7F800000U) != 0x7F800000U;
}

[[nodiscard]] inline bool IsFiniteBits(const double& v) noexcept {
    uint64_t bits = 0U;
    std::memcpy(&bits, &v, sizeof(bits));
    return (bits & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL;
}

[[nodiscard]] inline bool SameBytes16(const void* a, const void* b) noexcept {
    uint64_t a0 = 0U;
    uint64_t a1 = 0U;
    uint64_t b0 = 0U;
    uint64_t b1 = 0U;
    std::memcpy(&a0, a, 8U);
    std::memcpy(&a1, static_cast<const uint8_t*>(a) + 8U, 8U);
    std::memcpy(&b0, b, 8U);
    std::memcpy(&b1, static_cast<const uint8_t*>(b) + 8U, 8U);
    return ((a0 ^ b0) | (a1 ^ b1)) == 0U;
}

struct PositionRegInfo {
    uint8_t Register = 0;
    std::array<uint8_t, 4> Component{0, 1, 2, 3};
    bool Found = false;
};

[[nodiscard]] inline constexpr uint32_t PackPositionRegInfo(
    const PositionRegInfo& posInfo) noexcept {
    return uint32_t{posInfo.Register} |
           (uint32_t{posInfo.Component[0]} << 8U) |
           (uint32_t{posInfo.Component[1]} << 12U) |
           (uint32_t{posInfo.Component[2]} << 16U) |
           (uint32_t{posInfo.Component[3]} << 20U);
}

struct NdcBoundsResult {
    float MinX = 0.0F;
    float MaxX = 0.0F;
    float MinY = 0.0F;
    float MaxY = 0.0F;
    bool Valid = false;
    bool ConstantW = true;
};

struct ShaderProgramView {
    std::span<const uint32_t> Program;
    std::span<const uint32_t> Swizzles;
    uint64_t ProgramIdentity = 0U;
    uint64_t SwizzleIdentity = 0U;
    const std::array<std::array<float, 4>, 96>* FloatUniforms = nullptr;
    const std::array<std::array<uint8_t, 4>, 4>* IntegerUniforms = nullptr;
    const std::array<bool, 16>* BooleanUniforms = nullptr;
};

struct CompactActiveInputsView {
    const std::array<float, 4>* Data = nullptr;
    const uint8_t* ActiveRegs = nullptr;
    const uint8_t* RegToSlot = nullptr;
    uint32_t VertexCount = 0U;
    uint16_t ActiveRegMask = 0U;
    uint8_t ActiveRegCount = 0U;
};

struct MemoStats {
    uint64_t Hits = 0;
    uint64_t VersionHits = 0;
    uint64_t ContentHits = 0;
    uint64_t Misses = 0;
    uint64_t LargeDraws = 0;
};

template <size_t Capacity>
struct MemoBucketIndex {
    static_assert(Capacity >= 1U && Capacity < 0xFFFFU && (Capacity & (Capacity - 1U)) == 0U);
    static constexpr uint16_t kEmpty = 0xFFFFU;
    std::array<uint16_t, Capacity> Head;
    std::array<uint16_t, Capacity> Prev;
    std::array<uint16_t, Capacity> Next;
    std::array<uint16_t, Capacity> Bucket;

    MemoBucketIndex() noexcept { Reset(); }

    void Reset() noexcept {
        Head.fill(kEmpty);
        Prev.fill(kEmpty);
        Next.fill(kEmpty);
        Bucket.fill(kEmpty);
    }

    [[nodiscard]] static constexpr uint16_t BucketOf(uint64_t key) noexcept {
        return static_cast<uint16_t>((key ^ (key >> 16U) ^ (key >> 32U)) & (Capacity - 1U));
    }

    void Unlink(uint16_t slot) noexcept {
        const uint16_t oldBucket = Bucket[slot];
        if (oldBucket != kEmpty) {
            const uint16_t p = Prev[slot];
            const uint16_t n = Next[slot];
            if (p != kEmpty) {
                Next[p] = n;
            } else {
                Head[oldBucket] = n;
            }
            if (n != kEmpty) {
                Prev[n] = p;
            }
            Prev[slot] = kEmpty;
            Next[slot] = kEmpty;
            Bucket[slot] = kEmpty;
        }
    }

    void Relink(uint16_t slot, uint64_t newKey) noexcept {
        Unlink(slot);
        const uint16_t b = BucketOf(newKey);
        const uint16_t oldHead = Head[b];
        Prev[slot] = kEmpty;
        Next[slot] = oldHead;
        if (oldHead != kEmpty) {
            Prev[oldHead] = slot;
        }
        Head[b] = slot;
        Bucket[slot] = b;
    }
};

template <typename T, typename EntriesContainer, typename OffsetPtr, typename CountPtr, typename CapPtr>
void StorePoolSlice(EntriesContainer& entries,
                    uint16_t slot,
                    OffsetPtr offsetMember,
                    CountPtr countMember,
                    CapPtr capMember,
                    std::vector<T>& pool,
                    std::vector<T>& scratch,
                    size_t& compactLimit,
                    size_t minCompactLimit,
                    const T* src,
                    size_t count) {
    using CountT = std::remove_reference_t<decltype(entries[slot].*countMember)>;
    auto& target = entries[slot];
    if (count == 0U) {
        target.*countMember = 0U;
        return;
    }
    if (count <= static_cast<size_t>(target.*capMember)) {
        std::memcpy(pool.data() + target.*offsetMember, src, count * sizeof(T));
        target.*countMember = static_cast<CountT>(count);
        return;
    }
    target.*countMember = 0U;
    target.*capMember = 0U;
    if (pool.size() + count > compactLimit) {
        scratch.clear();
        size_t liveTotal = 0U;
        for (const auto& entry : entries) {
            liveTotal += static_cast<size_t>(entry.*countMember);
        }
        scratch.reserve(liveTotal + count);
        for (auto& entry : entries) {
            const size_t n = static_cast<size_t>(entry.*countMember);
            if (n == 0U) {
                entry.*offsetMember = 0U;
                entry.*capMember = 0U;
                continue;
            }
            const uint32_t newOff = static_cast<uint32_t>(scratch.size());
            const T* oldPtr = pool.data() + entry.*offsetMember;
            scratch.insert(scratch.end(), oldPtr, oldPtr + n);
            entry.*offsetMember = newOff;
            entry.*capMember = static_cast<CountT>(n);
        }
        pool.swap(scratch);
        compactLimit = std::max(minCompactLimit, (liveTotal + count) * 2U);
    }
    const uint32_t newOff = static_cast<uint32_t>(pool.size());
    pool.insert(pool.end(), src, src + count);
    target.*offsetMember = newOff;
    target.*countMember = static_cast<CountT>(count);
    target.*capMember = static_cast<CountT>(count);
}

// Reference-exact per-vertex loader fallback for unusual layouts (duplicate
// input register assignments, >16 fields, or segment-boundary splits).
template <typename StateT, typename MemoryT>
[[nodiscard]] bool FetchVertexSlow(
    const std::array<std::array<float, 4>, 16>& defaultAttrs,
    const StateT& state,
    const MemoryT& memory,
    uint32_t vertex,
    std::array<std::array<float, 4>, 16>& inputs) noexcept {
    const auto& input = state.VertexInput;
    std::array<std::array<float, 4>, 16> attrs{};
    for (auto& a : attrs) a = {0.0F, 0.0F, 0.0F, 1.0F};
    for (size_t idx = 0U; idx < input.AttributeCount && idx < 12U; ++idx) {
        if (input.Attributes[idx].Default) {
            attrs[idx] = defaultAttrs[idx];
        }
    }
    for (const auto& loader : input.Loaders) {
        if (loader.ComponentCount == 0U || loader.ByteStride == 0U) continue;
        const uint64_t base64 =
            static_cast<uint64_t>(loader.PhysicalAddress) +
            static_cast<uint64_t>(loader.ByteStride) * static_cast<uint64_t>(vertex);
        if (base64 > 0xFFFFFFFFULL) return false;
        const auto view = memory.View(static_cast<uint32_t>(base64), loader.ByteStride);
        if (!view.has_value() || view->size() != loader.ByteStride) return false;
        const uint8_t* bytes = view->data();
        uint32_t off = 0U;
        for (size_t c = 0U; c < loader.ComponentCount && c < 12U; ++c) {
            const uint8_t id = loader.Components[c];
            if (id >= 12U) {
                off = (off + 3U) & ~3U;
                off += (static_cast<uint32_t>(id) - 11U) * 4U;
                continue;
            }
            const auto& attr = input.Attributes[id];
            const uint8_t fmt = static_cast<uint8_t>(attr.Format);
            const uint32_t esz = fmt == kVertexFmtFloat ? 4U
                               : (fmt == kVertexFmtSignedShort ? 2U : 1U);
            off = (off + esz - 1U) & ~(esz - 1U);
            const uint32_t ec = std::min<uint32_t>(attr.ComponentCount, 4U);
            if (off > loader.ByteStride || ec * esz > loader.ByteStride - off) {
                return false;
            }
            for (uint32_t e = 0U; e < ec; ++e) {
                const uint8_t* p = bytes + off + static_cast<size_t>(e) * esz;
                float val = 0.0F;
                if (fmt == kVertexFmtFloat) {
                    std::memcpy(&val, p, 4U);
                } else if (fmt == kVertexFmtSignedShort) {
                    int16_t raw = 0;
                    std::memcpy(&raw, p, 2U);
                    val = static_cast<float>(raw);
                } else if (fmt == kVertexFmtUnsignedByte) {
                    val = static_cast<float>(p[0]);
                } else {
                    val = static_cast<float>(static_cast<int8_t>(p[0]));
                }
                attrs[id][e] = val;
            }
            off += esz * attr.ComponentCount;
        }
    }
    for (auto& in : inputs) in = {0.0F, 0.0F, 0.0F, 1.0F};
    for (size_t idx = 0U; idx < input.AttributeCount && idx < 16U; ++idx) {
        inputs[state.ShaderInterface.InputRegisterByAttribute[idx] & 0xFU] = attrs[idx];
    }
    return true;
}

// Per-draw vertex fetcher: parses active loaders and attribute mappings once
// per draw and batch-resolves the index buffer and each loader's contiguous
// vertex span in a single memory.View() call, falling back cleanly when a
// buffer crosses a segment boundary or uses an unusual layout.
struct DrawVertexFetcher {
    struct ActiveLoader {
        uint32_t PhysicalAddress = 0U;
        uint8_t ByteStride = 0U;
        const uint8_t* BatchBytes = nullptr;
    };
    struct Field {
        uint8_t LoaderSlot = 0U;
        uint8_t InputReg = 0U;
        uint8_t ActiveSlot = 0U;
        uint8_t ElementCount = 0U;
        uint8_t Format = 0U;
        uint16_t ByteOffset = 0U;
    };

    std::array<std::array<float, 4>, 16> BaseInputs{};
    std::array<std::array<float, 4>, 16> ActiveBase{};
    std::array<ActiveLoader, 12> Loaders{};
    std::array<Field, 16> Fields{};
    std::array<uint8_t, 16> ActiveRegs{};
    std::array<uint8_t, 16> RegToActiveSlot{};
    size_t LoaderCount = 0U;
    size_t FieldCount = 0U;
    size_t ActiveRegCount = 0U;
    uint16_t ActiveRegMask = 0U;
    uint16_t UsedLoaderMask = 0U;
    std::span<const uint8_t> IndexSpan{};
    uint32_t BatchMinVertex = 0U;
    uint32_t BatchMaxVertex = 0U;
    bool FastLayout = false;
    bool InvalidLayout = false;
    bool FullBaseReady = false;
    bool BatchReady = false;
    bool IndexBatchReady = false;

    template <typename StateT>
    void Init(const std::array<std::array<float, 4>, 16>& defaultAttrs,
              const StateT& state,
              bool needFullBase = true,
              uint16_t liveRegFilter = 0xFFFFU) noexcept {
        const auto& input = state.VertexInput;
        const size_t attrLimit = std::min<size_t>(input.AttributeCount, 16U);
        uint16_t regMask = 0U;
        bool duplicateReg = false;
        for (size_t index = 0U; index < attrLimit; ++index) {
            const uint8_t reg = static_cast<uint8_t>(
                state.ShaderInterface.InputRegisterByAttribute[index] & 0xFU);
            const uint16_t bit = static_cast<uint16_t>(1U << reg);
            if ((regMask & bit) != 0U) {
                duplicateReg = true;
            }
            regMask |= bit;
        }
        const uint16_t activeMask = needFullBase ? regMask : static_cast<uint16_t>(regMask & liveRegFilter);
        ActiveRegMask = activeMask;
        ActiveRegCount = 0U;
        for (uint16_t bits = activeMask; bits != 0U; bits &= static_cast<uint16_t>(bits - 1U)) {
            const uint8_t reg = static_cast<uint8_t>(std::countr_zero(bits));
            RegToActiveSlot[reg] = static_cast<uint8_t>(ActiveRegCount);
            ActiveRegs[ActiveRegCount++] = reg;
        }
        InvalidLayout = false;
        if (duplicateReg) {
            FastLayout = false;
            FullBaseReady = false;
            return;
        }
        for (size_t s = 0U; s < ActiveRegCount; ++s) {
            ActiveBase[s] = {0.0F, 0.0F, 0.0F, 1.0F};
        }
        if (needFullBase) {
            for (auto& value : BaseInputs) value = {0.0F, 0.0F, 0.0F, 1.0F};
            FullBaseReady = true;
        } else {
            FullBaseReady = false;
        }
        for (size_t index = 0U; index < input.AttributeCount && index < 12U; ++index) {
            if (input.Attributes[index].Default) {
                const uint8_t reg = static_cast<uint8_t>(
                    state.ShaderInterface.InputRegisterByAttribute[index] & 0xFU);
                if ((activeMask & (1U << reg)) != 0U) {
                    ActiveBase[RegToActiveSlot[reg]] = defaultAttrs[index];
                }
                if (needFullBase) {
                    BaseInputs[reg] = defaultAttrs[index];
                }
            }
        }
        LoaderCount = 0U;
        FieldCount = 0U;
        UsedLoaderMask = 0U;
        for (const auto& loader : input.Loaders) {
            if (loader.ComponentCount == 0U || loader.ByteStride == 0U) continue;
            const uint8_t loaderSlot = static_cast<uint8_t>(LoaderCount);
            Loaders[LoaderCount++] = {loader.PhysicalAddress, loader.ByteStride, nullptr};
            uint32_t offset = 0U;
            for (size_t component = 0U; component < loader.ComponentCount && component < 12U;
                 ++component) {
                const uint8_t id = loader.Components[component];
                if (id >= 12U) {
                    offset = (offset + 3U) & ~3U;
                    offset += (static_cast<uint32_t>(id) - 11U) * 4U;
                    continue;
                }
                const auto& attr = input.Attributes[id];
                const uint8_t fmt = static_cast<uint8_t>(attr.Format);
                const uint32_t elementSize =
                    fmt == kVertexFmtFloat ? 4U
                    : (fmt == kVertexFmtSignedShort ? 2U : 1U);
                offset = (offset + elementSize - 1U) & ~(elementSize - 1U);
                const uint32_t elementCount = std::min<uint32_t>(attr.ComponentCount, 4U);
                if (offset > loader.ByteStride ||
                    elementCount * elementSize > loader.ByteStride - offset) {
                    FastLayout = false;
                    InvalidLayout = true;
                    return;
                }
                if (id < attrLimit) {
                    const uint8_t reg = static_cast<uint8_t>(
                        state.ShaderInterface.InputRegisterByAttribute[id] & 0xFU);
                    if ((activeMask & (1U << reg)) != 0U) {
                        if (FieldCount >= Fields.size()) {
                            FastLayout = false;
                            return;
                        }
                        Fields[FieldCount++] = {
                            loaderSlot,
                            reg,
                            RegToActiveSlot[reg],
                            static_cast<uint8_t>(elementCount),
                            fmt,
                            static_cast<uint16_t>(offset),
                        };
                        UsedLoaderMask |= static_cast<uint16_t>(1U << loaderSlot);
                    }
                }
                offset += elementSize * attr.ComponentCount;
            }
        }
        FastLayout = true;
    }

    template <typename StateT, typename MemoryT>
    void PrepareBatch(const StateT& state,
                      const MemoryT& memory,
                      uint32_t vertexCount) noexcept {
        BatchReady = false;
        IndexBatchReady = false;
        if (!FastLayout || vertexCount == 0U) return;
        const auto& input = state.VertexInput;
        uint32_t minV = 0U;
        uint32_t maxV = 0U;
        if (input.Indexed) {
            const size_t indexSize = input.IndicesAre16Bit ? 2U : 1U;
            const size_t byteSize = static_cast<size_t>(vertexCount) * indexSize;
            const auto idxView = memory.View(input.IndexPhysicalAddress, byteSize);
            if (!idxView.has_value() || idxView->size() != byteSize) return;
            IndexSpan = *idxView;
            IndexBatchReady = true;
            minV = 0xFFFFFFFFU;
            maxV = 0U;
            const uint8_t* ptr = IndexSpan.data();
            if (input.IndicesAre16Bit) {
                for (uint32_t i = 0U; i < vertexCount; ++i) {
                    uint16_t raw = 0U;
                    std::memcpy(&raw, ptr + static_cast<size_t>(i) * 2U, 2U);
                    if (raw < minV) minV = raw;
                    if (raw > maxV) maxV = raw;
                }
            } else {
                for (uint32_t i = 0U; i < vertexCount; ++i) {
                    const uint32_t raw = ptr[i];
                    if (raw < minV) minV = raw;
                    if (raw > maxV) maxV = raw;
                }
            }
        } else {
            const uint64_t last = static_cast<uint64_t>(input.VertexOffset) + vertexCount - 1U;
            if (last > 0xFFFFFFFFULL) return;
            minV = input.VertexOffset;
            maxV = static_cast<uint32_t>(last);
        }
        const uint64_t spanCount = static_cast<uint64_t>(maxV) - minV + 1U;
        for (size_t l = 0U; l < LoaderCount; ++l) {
            if ((UsedLoaderMask & (1U << l)) == 0U) continue;
            const uint64_t startByte =
                static_cast<uint64_t>(Loaders[l].PhysicalAddress) +
                static_cast<uint64_t>(minV) * Loaders[l].ByteStride;
            const uint64_t spanBytes = spanCount * Loaders[l].ByteStride;
            if (startByte > 0xFFFFFFFFULL || spanBytes == 0U || spanBytes > (16U << 20U)) {
                return;
            }
            const auto view = memory.View(static_cast<uint32_t>(startByte),
                                          static_cast<size_t>(spanBytes));
            if (!view.has_value() || view->size() != spanBytes) {
                return;
            }
            Loaders[l].BatchBytes = view->data();
        }
        BatchMinVertex = minV;
        BatchMaxVertex = maxV;
        BatchReady = true;
    }

    template <typename StateT, typename MemoryT>
    [[nodiscard]] bool VertexIndex(const StateT& state,
                                   const MemoryT& memory,
                                   uint32_t index,
                                   uint32_t& vertexOut) const noexcept {
        const auto& input = state.VertexInput;
        if (!input.Indexed) {
            const uint64_t v = static_cast<uint64_t>(input.VertexOffset) + index;
            if (v > 0xFFFFFFFFULL) return false;
            vertexOut = static_cast<uint32_t>(v);
            return true;
        }
        if (IndexBatchReady) {
            if (input.IndicesAre16Bit) {
                uint16_t raw = 0U;
                std::memcpy(&raw, IndexSpan.data() + static_cast<size_t>(index) * 2U, 2U);
                vertexOut = raw;
            } else {
                vertexOut = IndexSpan[index];
            }
            return true;
        }
        const uint32_t idxBytes = input.IndicesAre16Bit ? 2U : 1U;
        const uint64_t addr =
            static_cast<uint64_t>(input.IndexPhysicalAddress) +
            static_cast<uint64_t>(index) * idxBytes;
        if (addr > 0xFFFFFFFFULL) return false;
        const auto iv = memory.View(static_cast<uint32_t>(addr), idxBytes);
        if (!iv.has_value() || iv->size() != idxBytes) return false;
        if (input.IndicesAre16Bit) {
            uint16_t raw = 0U;
            std::memcpy(&raw, iv->data(), 2U);
            vertexOut = raw;
        } else {
            vertexOut = (*iv)[0];
        }
        return true;
    }

    static inline void DecodeField(const uint8_t* ptr, const Field& field,
                                   std::array<float, 4>& dst) noexcept {
        switch (field.Format) {
        case kVertexFmtFloat:
            switch (field.ElementCount) {
            case 4U:
                std::memcpy(&dst[0], ptr, 16U);
                break;
            case 3U:
                std::memcpy(&dst[0], ptr, 8U);
                std::memcpy(&dst[2], ptr + 8U, 4U);
                break;
            case 2U:
                std::memcpy(&dst[0], ptr, 8U);
                break;
            case 1U:
                std::memcpy(&dst[0], ptr, 4U);
                break;
            default:
                break;
            }
            break;
        case kVertexFmtSignedShort:
            for (uint32_t e = 0U; e < field.ElementCount; ++e) {
                int16_t raw = 0;
                std::memcpy(&raw, ptr + static_cast<size_t>(e) * 2U, 2U);
                dst[e] = static_cast<float>(raw);
            }
            break;
        case kVertexFmtUnsignedByte:
            for (uint32_t e = 0U; e < field.ElementCount; ++e) {
                dst[e] = static_cast<float>(ptr[e]);
            }
            break;
        default:
            for (uint32_t e = 0U; e < field.ElementCount; ++e) {
                dst[e] = static_cast<float>(static_cast<int8_t>(ptr[e]));
            }
            break;
        }
    }

    template <typename StateT, typename MemoryT>
    [[nodiscard]] bool FetchActive(const std::array<std::array<float, 4>, 16>& defaultAttrs,
                                   const StateT& state,
                                   const MemoryT& memory,
                                   uint32_t vertex,
                                   std::array<float, 4>* outActive) const noexcept {
        if (BatchReady && vertex >= BatchMinVertex && vertex <= BatchMaxVertex) {
            for (size_t s = 0U; s < ActiveRegCount; ++s) {
                outActive[s] = ActiveBase[s];
            }
            const size_t relVertex = static_cast<size_t>(vertex - BatchMinVertex);
            for (size_t f = 0U; f < FieldCount; ++f) {
                const auto& field = Fields[f];
                const auto& loader = Loaders[field.LoaderSlot];
                const uint8_t* ptr = loader.BatchBytes + relVertex * loader.ByteStride + field.ByteOffset;
                DecodeField(ptr, field, outActive[field.ActiveSlot]);
            }
            return true;
        }
        if (FastLayout) {
            std::array<const uint8_t*, 12> loaderPtrs{};
            for (size_t l = 0U; l < LoaderCount; ++l) {
                if ((UsedLoaderMask & (1U << l)) == 0U) continue;
                const uint64_t base64 =
                    static_cast<uint64_t>(Loaders[l].PhysicalAddress) +
                    static_cast<uint64_t>(Loaders[l].ByteStride) * vertex;
                if (base64 > 0xFFFFFFFFULL) return false;
                const auto view = memory.View(static_cast<uint32_t>(base64), Loaders[l].ByteStride);
                if (!view.has_value() || view->size() != Loaders[l].ByteStride) {
                    return false;
                }
                loaderPtrs[l] = view->data();
            }
            for (size_t s = 0U; s < ActiveRegCount; ++s) {
                outActive[s] = ActiveBase[s];
            }
            for (size_t f = 0U; f < FieldCount; ++f) {
                const auto& field = Fields[f];
                DecodeField(loaderPtrs[field.LoaderSlot] + field.ByteOffset, field,
                            outActive[field.ActiveSlot]);
            }
            return true;
        }
        std::array<std::array<float, 4>, 16> full{};
        if (!FetchVertexSlow(defaultAttrs, state, memory, vertex, full)) return false;
        for (size_t s = 0U; s < ActiveRegCount; ++s) {
            outActive[s] = full[ActiveRegs[s]];
        }
        return true;
    }

    template <typename StateT, typename MemoryT>
    [[nodiscard]] bool Fetch(const std::array<std::array<float, 4>, 16>& defaultAttrs,
                             const StateT& state,
                             const MemoryT& memory,
                             uint32_t vertex,
                             std::array<std::array<float, 4>, 16>& inputs) const noexcept {
        if (FullBaseReady && BatchReady && vertex >= BatchMinVertex && vertex <= BatchMaxVertex) {
            inputs = BaseInputs;
            const size_t relVertex = static_cast<size_t>(vertex - BatchMinVertex);
            for (size_t f = 0U; f < FieldCount; ++f) {
                const auto& field = Fields[f];
                const auto& loader = Loaders[field.LoaderSlot];
                const uint8_t* ptr = loader.BatchBytes + relVertex * loader.ByteStride + field.ByteOffset;
                DecodeField(ptr, field, inputs[field.InputReg]);
            }
            return true;
        }
        if (FullBaseReady && FastLayout) {
            std::array<const uint8_t*, 12> loaderPtrs{};
            for (size_t l = 0U; l < LoaderCount; ++l) {
                const uint64_t base64 =
                    static_cast<uint64_t>(Loaders[l].PhysicalAddress) +
                    static_cast<uint64_t>(Loaders[l].ByteStride) * vertex;
                if (base64 > 0xFFFFFFFFULL) return false;
                const auto view = memory.View(static_cast<uint32_t>(base64), Loaders[l].ByteStride);
                if (!view.has_value() || view->size() != Loaders[l].ByteStride) {
                    return false;
                }
                loaderPtrs[l] = view->data();
            }
            inputs = BaseInputs;
            for (size_t f = 0U; f < FieldCount; ++f) {
                const auto& field = Fields[f];
                DecodeField(loaderPtrs[field.LoaderSlot] + field.ByteOffset, field,
                            inputs[field.InputReg]);
            }
            return true;
        }
        return FetchVertexSlow(defaultAttrs, state, memory, vertex, inputs);
    }
};

// Fast per-draw NDC bounds measurement using one hoisted
// PicaVertexProgramOutputSession, batched vertex/index memory spans, static
// and draw-refined affine shortcuts (covering 1D-monotone 2D/UI, rotated
// affine 2D/UI, rigid perspective 3D, and grouped MOVA sprite shaders), and
// live-register deduplication for general shaders.
template <typename StateT, typename MemoryT>
[[nodiscard]] NdcBoundsResult MeasureNdcFastUncached(
    const StateT& state,
    const MemoryT& memory,
    const ShaderProgramView& shaderView,
    const std::array<std::array<float, 4>, 16>& defaultAttrs,
    const PositionRegInfo& posInfo,
    std::array<uint64_t, 2>* uniformReads = nullptr,
    const CompactActiveInputsView* compactInputs = nullptr,
    const DrawVertexFetcher* prebuiltFetcher = nullptr,
    std::vector<std::array<float, 4>>* scratchActiveInputs = nullptr,
    uint32_t* evalCountOut = nullptr,
    uint16_t* liveInputMaskOut = nullptr) {
    NdcBoundsResult empty{};
    const auto& input = state.VertexInput;
    const uint32_t vertexCount = input.VertexCount;
    if (!posInfo.Found || vertexCount == 0U || vertexCount > kMaxMeasuredVertices ||
        shaderView.FloatUniforms == nullptr || shaderView.IntegerUniforms == nullptr ||
        shaderView.BooleanUniforms == nullptr || shaderView.Program.empty()) {
        return empty;
    }

    PicaVertexProgramCpuInput cpuIn{};
    cpuIn.Program = shaderView.Program;
    cpuIn.Swizzles = shaderView.Swizzles;
    cpuIn.FloatUniforms = shaderView.FloatUniforms;
    cpuIn.IntegerUniforms = shaderView.IntegerUniforms;
    cpuIn.BooleanUniforms = shaderView.BooleanUniforms;
    cpuIn.EntryPoint = state.ShaderInterface.VertexMainOffset;
    cpuIn.ProgramIdentity = shaderView.ProgramIdentity;
    cpuIn.SwizzleIdentity = shaderView.SwizzleIdentity;
    cpuIn.FloatUniformReads = uniformReads;

    PicaVertexProgramOutputSession session;
    if (!session.Init(cpuIn, posInfo.Register)) {
        return empty;
    }

    const bool hasCompactIn =
        compactInputs != nullptr && compactInputs->VertexCount >= vertexCount;
    DrawVertexFetcher localFetcher;
    const DrawVertexFetcher* fetcherPtr = prebuiltFetcher;
    if (!hasCompactIn && fetcherPtr == nullptr) {
        localFetcher.Init(defaultAttrs, state, /*needFullBase=*/true);
        if (localFetcher.InvalidLayout) {
            return empty;
        }
        localFetcher.PrepareBatch(state, memory, vertexCount);
        fetcherPtr = &localFetcher;
    }

    const uint8_t posX = posInfo.Component[0];
    const uint8_t posY = posInfo.Component[1];
    const uint8_t posW = posInfo.Component[3];
    const uint16_t sliceInputMask = session.LiveInputRegMask();
    if (liveInputMaskOut != nullptr) {
        *liveInputMaskOut = session.SliceUsesLoopInts() ? uint16_t{0xFFFFU} : sliceInputMask;
    }

    std::array<std::array<float, 4>, 16> evalInputs{};
    for (auto& reg : evalInputs) reg = {0.0F, 0.0F, 0.0F, 1.0F};

    const auto buildLiveMap = [&](const CompactActiveInputsView& view,
                                  std::array<uint8_t, 16>& liveRegs,
                                  std::array<uint8_t, 16>& liveSlots) noexcept -> size_t {
        size_t count = 0U;
        const uint16_t liveMask = static_cast<uint16_t>(view.ActiveRegMask & sliceInputMask);
        for (uint16_t bits = liveMask; bits != 0U; bits &= static_cast<uint16_t>(bits - 1U)) {
            const uint8_t reg = static_cast<uint8_t>(std::countr_zero(bits));
            liveRegs[count] = reg;
            liveSlots[count] = view.RegToSlot[reg];
            ++count;
        }
        return count;
    };

    std::array<uint8_t, 16> liveRegs{};
    std::array<uint8_t, 16> liveSlots{};
    size_t liveRegCount = 0U;
    if (hasCompactIn) {
        liveRegCount = buildLiveMap(*compactInputs, liveRegs, liveSlots);
    }

    const auto loadCompactIntoEval = [&](const CompactActiveInputsView& view,
                                         uint32_t index) noexcept {
        if (liveRegCount == 0U) return;
        const auto* srcRow = view.Data + static_cast<size_t>(index) * view.ActiveRegCount;
        for (size_t k = 0U; k < liveRegCount; ++k) {
            evalInputs[liveRegs[k]] = srcRow[liveSlots[k]];
        }
    };

    const auto evalClipNdc = [&](const std::array<float, 4>& clip,
                                 float& ndcX, float& ndcY) noexcept -> bool {
        const float w = clip[posW];
        const float x = clip[posX];
        const float y = clip[posY];
        // PICA200 clip space requires w > 0; vertices with w <= 0 lie behind
        // the camera and would invert onto the screen if divided by negative w.
        if (!IsFiniteBits(w) || !IsFiniteBits(x) || !IsFiniteBits(y) ||
            !(w > 1.0e-6F)) {
            return false;
        }
        ndcX = x / w;
        ndcY = y / w;
        return IsFiniteBits(ndcX) && IsFiniteBits(ndcY);
    };

    const auto runEval = [&](std::array<float, 4>& clip) noexcept -> bool {
        if (evalCountOut != nullptr) {
            ++(*evalCountOut);
        }
        return session.Eval(evalInputs, clip);
    };

    const bool canAffine = session.CanUseAffineBounds(posInfo.Component);
    const bool canFixedAddrAffine =
        !canAffine && session.CanUseFixedAddrAffineBounds(posInfo.Component);

    const CompactActiveInputsView* activeCompact = hasCompactIn ? compactInputs : nullptr;
    std::array<std::array<float, 4>, 256> stackCompactBuf{};
    std::vector<std::array<float, 4>> localHeapCompactBuf;
    CompactActiveInputsView localCompactView{};
    if (activeCompact == nullptr && fetcherPtr != nullptr &&
        (canAffine || canFixedAddrAffine || (fetcherPtr->FastLayout && fetcherPtr->BatchReady))) {
        const size_t regCount = fetcherPtr->ActiveRegCount;
        const size_t totalVecs = static_cast<size_t>(vertexCount) * regCount;
        std::array<float, 4>* dstPtr = stackCompactBuf.data();
        if (totalVecs > stackCompactBuf.size()) {
            auto& vecBuf = scratchActiveInputs != nullptr ? *scratchActiveInputs : localHeapCompactBuf;
            vecBuf.resize(totalVecs);
            dstPtr = vecBuf.data();
        }
        for (uint32_t idx = 0U; idx < vertexCount; ++idx) {
            uint32_t vertex = 0U;
            if (!fetcherPtr->VertexIndex(state, memory, idx, vertex) ||
                !fetcherPtr->FetchActive(defaultAttrs, state, memory, vertex,
                                         dstPtr + static_cast<size_t>(idx) * regCount)) {
                return empty;
            }
        }
        localCompactView = {
            dstPtr,
            fetcherPtr->ActiveRegs.data(),
            fetcherPtr->RegToActiveSlot.data(),
            vertexCount,
            fetcherPtr->ActiveRegMask,
            static_cast<uint8_t>(regCount),
        };
        activeCompact = &localCompactView;
        liveRegCount = buildLiveMap(*activeCompact, liveRegs, liveSlots);
    }

    const auto evalIndicesExact = [&](const uint32_t* indices, size_t count,
                                      NdcBoundsResult& outBounds) noexcept -> bool {
        NdcBoundsResult b{};
        bool anyPt = false;
        float minW = 0.0F;
        float maxW = 0.0F;
        for (size_t i = 0U; i < count; ++i) {
            loadCompactIntoEval(*activeCompact, indices[i]);
            std::array<float, 4> clip{};
            if (!runEval(clip)) return false;
            float ndcX = 0.0F;
            float ndcY = 0.0F;
            if (!evalClipNdc(clip, ndcX, ndcY)) return false;
            const float w = clip[posW];
            if (!anyPt) {
                b.MinX = b.MaxX = ndcX;
                b.MinY = b.MaxY = ndcY;
                minW = maxW = w;
                anyPt = true;
            } else {
                b.MinX = std::min(b.MinX, ndcX);
                b.MaxX = std::max(b.MaxX, ndcX);
                b.MinY = std::min(b.MinY, ndcY);
                b.MaxY = std::max(b.MaxY, ndcY);
                minW = std::min(minW, w);
                maxW = std::max(maxW, w);
            }
        }
        b.Valid = anyPt;
        b.ConstantW = anyPt && ((maxW - minW) <= 1.0e-3F * std::max(1.0F, maxW));
        outBounds = b;
        return anyPt;
    };

    // Fast path 1: affine position slice (handles 1D-monotone 2D/UI draws,
    // rotated 2D/UI draws, and rigid 3D perspective draws in linear math).
    if (activeCompact != nullptr && vertexCount >= 4U && canAffine) {
        const auto* slice = session.Slice();
        auto effClass = slice->OutputClass;
        auto effDepMask = slice->CompDepMask;
        auto effDupMask = slice->CompDupMask;
        const uint64_t posDepMask = effDepMask[posX] | effDepMask[posY] | effDepMask[posW];
        std::array<uint8_t, 16> depReg{};
        std::array<uint8_t, 16> depSlot{};
        std::array<uint8_t, 16> depComp{};
        std::array<uint8_t, 16> depScalar{};
        size_t depCount = 0U;
        bool depOk = true;
        for (uint64_t bits = posDepMask; bits != 0ULL; bits &= bits - 1ULL) {
            const uint8_t scalar = static_cast<uint8_t>(std::countr_zero(bits));
            const uint8_t reg = static_cast<uint8_t>(scalar >> 2U);
            if ((activeCompact->ActiveRegMask & (1U << reg)) == 0U) continue;
            if (depCount >= depScalar.size()) {
                depOk = false;
                break;
            }
            depReg[depCount] = reg;
            depSlot[depCount] = activeCompact->RegToSlot[reg];
            depComp[depCount] = static_cast<uint8_t>(scalar & 3U);
            depScalar[depCount] = scalar;
            ++depCount;
        }
        if (depOk) {
            std::array<float, 16> minVal{};
            std::array<float, 16> maxVal{};
            std::array<uint32_t, 16> minIdx{};
            std::array<uint32_t, 16> maxIdx{};
            bool allFinite = true;
            float maxAbsInput = 0.0F;
            const auto* compactData = activeCompact->Data;
            const size_t strideRegs = activeCompact->ActiveRegCount;
            for (size_t d = 0U; d < depCount; ++d) {
                const float v0 = compactData[depSlot[d]][depComp[d]];
                if (!IsFiniteBits(v0)) {
                    allFinite = false;
                    break;
                }
                minVal[d] = maxVal[d] = v0;
                minIdx[d] = maxIdx[d] = 0U;
            }
            for (uint32_t v = 1U; v < vertexCount && allFinite; ++v) {
                const auto* row = compactData + static_cast<size_t>(v) * strideRegs;
                for (size_t d = 0U; d < depCount; ++d) {
                    const float val = row[depSlot[d]][depComp[d]];
                    if (!IsFiniteBits(val)) {
                        allFinite = false;
                        break;
                    }
                    if (val < minVal[d]) {
                        minVal[d] = val;
                        minIdx[d] = v;
                    } else if (val > maxVal[d] ||
                               std::memcmp(&val, &maxVal[d], sizeof(float)) == 0) {
                        maxVal[d] = val;
                        maxIdx[d] = v;
                    }
                }
            }
            if (allFinite) {
                uint64_t varyingMask = 0ULL;
                for (size_t d = 0U; d < depCount; ++d) {
                    maxAbsInput = std::max(maxAbsInput,
                                           std::max(std::fabs(minVal[d]), std::fabs(maxVal[d])));
                    if (minVal[d] != maxVal[d]) {
                        varyingMask |= uint64_t{1} << depScalar[d];
                    }
                }
                bool wConst =
                    effClass[posW] <= PicaVertexProgramCpuDetail::PicaSliceValueClass::Affine &&
                    (effDepMask[posW] & varyingMask) == 0ULL;
                uint64_t varyX = effDepMask[posX] & varyingMask;
                uint64_t varyY = effDepMask[posY] & varyingMask;
                bool monoX = (varyX == 0ULL) ||
                             (std::popcount(varyX) == 1 && (effDupMask[posX] & varyX) == 0ULL);
                bool monoY = (varyY == 0ULL) ||
                             (std::popcount(varyY) == 1 && (effDupMask[posY] & varyY) == 0ULL);
                bool refinedAffineOk = false;
                if (!wConst || !monoX || !monoY) {
                    if (session.RefineAffineForDraw(effClass, effDepMask, effDupMask) &&
                        effClass[posX] <= PicaVertexProgramCpuDetail::PicaSliceValueClass::Affine &&
                        effClass[posY] <= PicaVertexProgramCpuDetail::PicaSliceValueClass::Affine &&
                        effClass[posW] <= PicaVertexProgramCpuDetail::PicaSliceValueClass::Affine) {
                        refinedAffineOk = true;
                        wConst = (effDepMask[posW] & varyingMask) == 0ULL;
                        varyX = effDepMask[posX] & varyingMask;
                        varyY = effDepMask[posY] & varyingMask;
                        monoX = (varyX == 0ULL) ||
                                (std::popcount(varyX) == 1 && (effDupMask[posX] & varyX) == 0ULL);
                        monoY = (varyY == 0ULL) ||
                                (std::popcount(varyY) == 1 && (effDupMask[posY] & varyY) == 0ULL);
                    } else {
                        wConst = false;
                    }
                }
                auto findDepOfScalar = [&](uint64_t mask) noexcept -> size_t {
                    const uint8_t targetScalar = static_cast<uint8_t>(std::countr_zero(mask));
                    for (size_t d = 0U; d < depCount; ++d) {
                        if (depScalar[d] == targetScalar) return d;
                    }
                    return depCount;
                };
                if (wConst) {
                    const uint64_t posVaryMask = varyX | varyY;
                    std::array<size_t, 16> varyDepIdx{};
                    size_t varyCount = 0U;
                    for (size_t d = 0U; d < depCount; ++d) {
                        if ((posVaryMask & (uint64_t{1} << depScalar[d])) != 0ULL) {
                            varyDepIdx[varyCount++] = d;
                        }
                    }
                    if (varyCount == 0U) {
                        const uint32_t onlyZero = 0U;
                        NdcBoundsResult bounds{};
                        if (evalIndicesExact(&onlyZero, 1U, bounds)) {
                            return bounds;
                        }
                    } else if (monoX && monoY) {
                        std::array<uint32_t, 5> picks{};
                        size_t pickCount = 0U;
                        const auto addPick = [&](uint32_t idx) noexcept {
                            for (size_t p = 0U; p < pickCount; ++p) {
                                if (picks[p] == idx) return;
                            }
                            picks[pickCount++] = idx;
                        };
                        if (varyX != 0ULL) {
                            const size_t dx = findDepOfScalar(varyX);
                            addPick(minIdx[dx]);
                            addPick(maxIdx[dx]);
                        }
                        if (varyY != 0ULL) {
                            const size_t dy = findDepOfScalar(varyY);
                            addPick(minIdx[dy]);
                            addPick(maxIdx[dy]);
                        }
                        if (pickCount == 0U) addPick(0U);
                        std::sort(picks.begin(),
                                  picks.begin() + static_cast<std::ptrdiff_t>(pickCount));
                        NdcBoundsResult bounds{};
                        if (evalIndicesExact(picks.data(), pickCount, bounds)) {
                            return bounds;
                        }
                    } else if (varyCount <= 4U && vertexCount > varyCount + 4U) {
                        loadCompactIntoEval(*activeCompact, 0U);
                        std::array<float, 4> clip0{};
                        bool probesOk = runEval(clip0) &&
                                        IsFiniteBits(clip0[posX]) &&
                                        IsFiniteBits(clip0[posY]) &&
                                        IsFiniteBits(clip0[posW]) &&
                                        clip0[posW] > 1.0e-6F;
                        if (probesOk) {
                            std::array<double, 4> gx{};
                            std::array<double, 4> gy{};
                            std::array<float, 4> v0Vals{};
                            double scaleX = std::fabs(static_cast<double>(clip0[posX])) + 1.0;
                            double scaleY = std::fabs(static_cast<double>(clip0[posY])) + 1.0;
                            for (size_t k = 0U; k < varyCount && probesOk; ++k) {
                                const size_t d = varyDepIdx[k];
                                const uint8_t reg = depReg[d];
                                const uint8_t comp = depComp[d];
                                const float baseVal = evalInputs[reg][comp];
                                v0Vals[k] = baseVal;
                                const float farVal =
                                    std::fabs(maxVal[d] - baseVal) >= std::fabs(baseVal - minVal[d])
                                        ? maxVal[d]
                                        : minVal[d];
                                const double delta =
                                    static_cast<double>(farVal) - static_cast<double>(baseVal);
                                if (delta == 0.0) {
                                    probesOk = false;
                                    break;
                                }
                                evalInputs[reg][comp] = farVal;
                                std::array<float, 4> clipK{};
                                const bool ok = runEval(clipK);
                                evalInputs[reg][comp] = baseVal;
                                if (!ok || clipK[posW] != clip0[posW] ||
                                    !IsFiniteBits(clipK[posX]) || !IsFiniteBits(clipK[posY])) {
                                    probesOk = false;
                                    break;
                                }
                                gx[k] = (static_cast<double>(clipK[posX]) -
                                         static_cast<double>(clip0[posX])) / delta;
                                gy[k] = (static_cast<double>(clipK[posY]) -
                                         static_cast<double>(clip0[posY])) / delta;
                                if (!IsFiniteBits(gx[k]) || !IsFiniteBits(gy[k])) {
                                    probesOk = false;
                                    break;
                                }
                                const double span =
                                    static_cast<double>(maxVal[d]) - static_cast<double>(minVal[d]);
                                scaleX += std::fabs(gx[k]) * span;
                                scaleY += std::fabs(gy[k]) * span;
                            }
                            if (probesOk) {
                                double minSx = 0.0;
                                double maxSx = 0.0;
                                double minSy = 0.0;
                                double maxSy = 0.0;
                                for (uint32_t v = 1U; v < vertexCount; ++v) {
                                    const auto* row = compactData + static_cast<size_t>(v) * strideRegs;
                                    double sx = 0.0;
                                    double sy = 0.0;
                                    for (size_t k = 0U; k < varyCount; ++k) {
                                        const size_t d = varyDepIdx[k];
                                        const double dv =
                                            static_cast<double>(row[depSlot[d]][depComp[d]]) -
                                            static_cast<double>(v0Vals[k]);
                                        sx += gx[k] * dv;
                                        sy += gy[k] * dv;
                                    }
                                    if (sx < minSx) minSx = sx;
                                    if (sx > maxSx) maxSx = sx;
                                    if (sy < minSy) minSy = sy;
                                    if (sy > maxSy) maxSy = sy;
                                }
                                const double tolX = 1.0e-4 * scaleX;
                                const double tolY = 1.0e-4 * scaleY;
                                const size_t maxCand = std::min<size_t>(
                                    12U, static_cast<size_t>(vertexCount) - varyCount - 2U);
                                std::array<uint32_t, 12> cand{};
                                std::array<std::array<float, 4>, 12> candTuples{};
                                size_t candCount = 0U;
                                const auto tryAddCand = [&](uint32_t v) noexcept -> bool {
                                    const auto* row = compactData + static_cast<size_t>(v) * strideRegs;
                                    std::array<float, 4> tup{};
                                    for (size_t k = 0U; k < varyCount; ++k) {
                                        const size_t d = varyDepIdx[k];
                                        tup[k] = row[depSlot[d]][depComp[d]];
                                    }
                                    for (size_t c = 0U; c < candCount; ++c) {
                                        if (std::memcmp(candTuples[c].data(), tup.data(),
                                                        varyCount * sizeof(float)) == 0) {
                                            return true;
                                        }
                                    }
                                    if (candCount >= maxCand) return false;
                                    cand[candCount] = v;
                                    candTuples[candCount] = tup;
                                    ++candCount;
                                    return true;
                                };
                                bool candOk = tryAddCand(0U);
                                if (candOk && monoX && varyX != 0ULL) {
                                    const size_t dx = findDepOfScalar(varyX);
                                    candOk = tryAddCand(minIdx[dx]) && tryAddCand(maxIdx[dx]);
                                }
                                if (candOk && monoY && varyY != 0ULL) {
                                    const size_t dy = findDepOfScalar(varyY);
                                    candOk = tryAddCand(minIdx[dy]) && tryAddCand(maxIdx[dy]);
                                }
                                if (candOk && (!monoX || !monoY)) {
                                    for (uint32_t v = 1U; v < vertexCount && candOk; ++v) {
                                        const auto* row = compactData + static_cast<size_t>(v) * strideRegs;
                                        double sx = 0.0;
                                        double sy = 0.0;
                                        for (size_t k = 0U; k < varyCount; ++k) {
                                            const size_t d = varyDepIdx[k];
                                            const double dv =
                                                static_cast<double>(row[depSlot[d]][depComp[d]]) -
                                                static_cast<double>(v0Vals[k]);
                                            sx += gx[k] * dv;
                                            sy += gy[k] * dv;
                                        }
                                        const bool hitX = !monoX && (sx <= minSx + tolX || sx >= maxSx - tolX);
                                        const bool hitY = !monoY && (sy <= minSy + tolY || sy >= maxSy - tolY);
                                        if (hitX || hitY) {
                                            candOk = tryAddCand(v);
                                        }
                                    }
                                }
                                if (candOk) {
                                    std::sort(cand.begin(),
                                              cand.begin() + static_cast<std::ptrdiff_t>(candCount));
                                    NdcBoundsResult b{};
                                    float x0 = 0.0F;
                                    float y0 = 0.0F;
                                    bool evalOk = evalClipNdc(clip0, x0, y0);
                                    b.MinX = b.MaxX = x0;
                                    b.MinY = b.MaxY = y0;
                                    const float w0 = clip0[posW];
                                    for (size_t c = 0U; c < candCount && evalOk; ++c) {
                                        if (cand[c] == 0U) continue;
                                        loadCompactIntoEval(*activeCompact, cand[c]);
                                        std::array<float, 4> clip{};
                                        if (!runEval(clip) || clip[posW] != w0) {
                                            evalOk = false;
                                            break;
                                        }
                                        float ndcX = 0.0F;
                                        float ndcY = 0.0F;
                                        if (!evalClipNdc(clip, ndcX, ndcY)) {
                                            evalOk = false;
                                            break;
                                        }
                                        b.MinX = std::min(b.MinX, ndcX);
                                        b.MaxX = std::max(b.MaxX, ndcX);
                                        b.MinY = std::min(b.MinY, ndcY);
                                        b.MaxY = std::max(b.MaxY, ndcY);
                                    }
                                    if (evalOk) {
                                        b.Valid = true;
                                        return b;
                                    }
                                }
                            }
                        }
                    }
                } else if (refinedAffineOk && maxAbsInput < 1.0e12F) {
                    // Rigid 3D perspective affine shortcut: clip.(x, y, w) are
                    // exact affine functions of at most 4 varying input scalars.
                    // Probe the affine Jacobian once, bound exact NDC intervals
                    // linearly across all vertices, and verify only extremal
                    // candidate vertices with exact session.Eval().
                    const uint64_t posAllVaryMask =
                        (effDepMask[posX] | effDepMask[posY] | effDepMask[posW]) & varyingMask;
                    std::array<size_t, 16> varyDepIdx{};
                    size_t varyCount = 0U;
                    for (size_t d = 0U; d < depCount; ++d) {
                        if ((posAllVaryMask & (uint64_t{1} << depScalar[d])) != 0ULL) {
                            varyDepIdx[varyCount++] = d;
                        }
                    }
                    if (varyCount >= 1U && varyCount <= 4U && vertexCount > varyCount + 6U) {
                        loadCompactIntoEval(*activeCompact, 0U);
                        std::array<float, 4> clip0{};
                        bool probesOk = runEval(clip0) &&
                                        IsFiniteBits(clip0[posX]) &&
                                        IsFiniteBits(clip0[posY]) &&
                                        IsFiniteBits(clip0[posW]) &&
                                        clip0[posW] > 1.0e-6F;
                        if (probesOk) {
                            std::array<double, 4> gx{};
                            std::array<double, 4> gy{};
                            std::array<double, 4> gw{};
                            std::array<float, 4> v0Vals{};
                            const double c0x = static_cast<double>(clip0[posX]);
                            const double c0y = static_cast<double>(clip0[posY]);
                            const double c0w = static_cast<double>(clip0[posW]);
                            double scaleX = std::fabs(c0x) + 1.0;
                            double scaleY = std::fabs(c0y) + 1.0;
                            double scaleW = std::fabs(c0w) + 1.0;
                            for (size_t k = 0U; k < varyCount && probesOk; ++k) {
                                const size_t d = varyDepIdx[k];
                                const uint8_t reg = depReg[d];
                                const uint8_t comp = depComp[d];
                                const float baseVal = evalInputs[reg][comp];
                                v0Vals[k] = baseVal;
                                const float farVal =
                                    std::fabs(maxVal[d] - baseVal) >= std::fabs(baseVal - minVal[d])
                                        ? maxVal[d]
                                        : minVal[d];
                                const double delta =
                                    static_cast<double>(farVal) - static_cast<double>(baseVal);
                                if (delta == 0.0) {
                                    probesOk = false;
                                    break;
                                }
                                evalInputs[reg][comp] = farVal;
                                std::array<float, 4> clipK{};
                                const bool ok = runEval(clipK);
                                evalInputs[reg][comp] = baseVal;
                                if (!ok || !IsFiniteBits(clipK[posX]) ||
                                    !IsFiniteBits(clipK[posY]) || !IsFiniteBits(clipK[posW])) {
                                    probesOk = false;
                                    break;
                                }
                                gx[k] = (static_cast<double>(clipK[posX]) - c0x) / delta;
                                gy[k] = (static_cast<double>(clipK[posY]) - c0y) / delta;
                                gw[k] = (static_cast<double>(clipK[posW]) - c0w) / delta;
                                if (!IsFiniteBits(gx[k]) || !IsFiniteBits(gy[k]) ||
                                    !IsFiniteBits(gw[k])) {
                                    probesOk = false;
                                    break;
                                }
                                const double span =
                                    static_cast<double>(maxVal[d]) - static_cast<double>(minVal[d]);
                                scaleX += std::fabs(gx[k]) * span;
                                scaleY += std::fabs(gy[k]) * span;
                                scaleW += std::fabs(gw[k]) * span;
                            }
                            if (probesOk && scaleX < 1.0e12 && scaleY < 1.0e12 && scaleW < 1.0e12) {
                                const double tolX = 1.0e-4 * scaleX;
                                const double tolY = 1.0e-4 * scaleY;
                                const double tolW = 1.0e-4 * scaleW;
                                const double minSafeAbsW = std::max(1.0e-5, 2.0 * tolW);
                                double bestHiMinX = 1.0e300;
                                double bestLoMaxX = -1.0e300;
                                double bestHiMinY = 1.0e300;
                                double bestLoMaxY = -1.0e300;
                                double minProjW = c0w;
                                double maxProjW = c0w;
                                bool projectiveOk = true;
                                for (uint32_t v = 0U; v < vertexCount; ++v) {
                                    const auto* row = compactData + static_cast<size_t>(v) * strideRegs;
                                    double px = c0x;
                                    double py = c0y;
                                    double pw = c0w;
                                    for (size_t k = 0U; k < varyCount; ++k) {
                                        const size_t d = varyDepIdx[k];
                                        const double dv =
                                            static_cast<double>(row[depSlot[d]][depComp[d]]) -
                                            static_cast<double>(v0Vals[k]);
                                        px += gx[k] * dv;
                                        py += gy[k] * dv;
                                        pw += gw[k] * dv;
                                    }
                                    if (!(pw > minSafeAbsW)) {
                                        projectiveOk = false;
                                        break;
                                    }
                                    minProjW = std::min(minProjW, pw);
                                    maxProjW = std::max(maxProjW, pw);
                                    const double absW = pw;
                                    const double invW = 1.0 / pw;
                                    const double nx = px * invW;
                                    const double ny = py * invW;
                                    const double denomLo = absW - tolW;
                                    const double errNx = (tolX + std::fabs(nx) * tolW) / denomLo;
                                    const double errNy = (tolY + std::fabs(ny) * tolW) / denomLo;
                                    if (!IsFiniteBits(nx) || !IsFiniteBits(ny) ||
                                        !IsFiniteBits(errNx) || !IsFiniteBits(errNy)) {
                                        projectiveOk = false;
                                        break;
                                    }
                                    bestHiMinX = std::min(bestHiMinX, nx + errNx);
                                    bestLoMaxX = std::max(bestLoMaxX, nx - errNx);
                                    bestHiMinY = std::min(bestHiMinY, ny + errNy);
                                    bestLoMaxY = std::max(bestLoMaxY, ny - errNy);
                                }
                                if (projectiveOk) {
                                    const size_t maxCand = std::min<size_t>(
                                        12U, static_cast<size_t>(vertexCount) - varyCount - 2U);
                                    std::array<uint32_t, 12> cand{};
                                    std::array<std::array<float, 4>, 12> candTuples{};
                                    size_t candCount = 0U;
                                    const auto tryAddCand = [&](uint32_t v) noexcept -> bool {
                                        const auto* row =
                                            compactData + static_cast<size_t>(v) * strideRegs;
                                        std::array<float, 4> tup{};
                                        for (size_t k = 0U; k < varyCount; ++k) {
                                            const size_t d = varyDepIdx[k];
                                            tup[k] = row[depSlot[d]][depComp[d]];
                                        }
                                        for (size_t c = 0U; c < candCount; ++c) {
                                            if (std::memcmp(candTuples[c].data(), tup.data(),
                                                            varyCount * sizeof(float)) == 0) {
                                                return true;
                                            }
                                        }
                                        if (candCount >= maxCand) return false;
                                        cand[candCount] = v;
                                        candTuples[candCount] = tup;
                                        ++candCount;
                                        return true;
                                    };
                                    bool candOk = true;
                                    for (uint32_t v = 0U; v < vertexCount && candOk; ++v) {
                                        const auto* row =
                                            compactData + static_cast<size_t>(v) * strideRegs;
                                        double px = c0x;
                                        double py = c0y;
                                        double pw = c0w;
                                        for (size_t k = 0U; k < varyCount; ++k) {
                                            const size_t d = varyDepIdx[k];
                                            const double dv =
                                                static_cast<double>(row[depSlot[d]][depComp[d]]) -
                                                static_cast<double>(v0Vals[k]);
                                            px += gx[k] * dv;
                                            py += gy[k] * dv;
                                            pw += gw[k] * dv;
                                        }
                                        const double absW = std::fabs(pw);
                                        const double invW = 1.0 / pw;
                                        const double nx = px * invW;
                                        const double ny = py * invW;
                                        const double denomLo = absW - tolW;
                                        const double errNx = (tolX + std::fabs(nx) * tolW) / denomLo;
                                        const double errNy = (tolY + std::fabs(ny) * tolW) / denomLo;
                                        if (nx - errNx <= bestHiMinX || nx + errNx >= bestLoMaxX ||
                                            ny - errNy <= bestHiMinY || ny + errNy >= bestLoMaxY) {
                                            candOk = tryAddCand(v);
                                        }
                                    }
                                    if (candOk && candCount > 0U) {
                                        std::sort(cand.begin(),
                                                  cand.begin() + static_cast<std::ptrdiff_t>(candCount));
                                        NdcBoundsResult b{};
                                        bool anyPt = false;
                                        bool evalOk = true;
                                        for (size_t c = 0U; c < candCount; ++c) {
                                            const uint32_t v = cand[c];
                                            std::array<float, 4> clip{};
                                            if (v == 0U) {
                                                clip = clip0;
                                            } else {
                                                loadCompactIntoEval(*activeCompact, v);
                                                if (!runEval(clip)) {
                                                    evalOk = false;
                                                    break;
                                                }
                                                const auto* row =
                                                    compactData + static_cast<size_t>(v) * strideRegs;
                                                double px = c0x;
                                                double py = c0y;
                                                double pw = c0w;
                                                for (size_t k = 0U; k < varyCount; ++k) {
                                                    const size_t d = varyDepIdx[k];
                                                    const double dv =
                                                        static_cast<double>(row[depSlot[d]][depComp[d]]) -
                                                        static_cast<double>(v0Vals[k]);
                                                    px += gx[k] * dv;
                                                    py += gy[k] * dv;
                                                    pw += gw[k] * dv;
                                                }
                                                if (std::fabs(static_cast<double>(clip[posX]) - px) > tolX ||
                                                    std::fabs(static_cast<double>(clip[posY]) - py) > tolY ||
                                                    std::fabs(static_cast<double>(clip[posW]) - pw) > tolW) {
                                                    evalOk = false;
                                                    break;
                                                }
                                            }
                                            float ndcX = 0.0F;
                                            float ndcY = 0.0F;
                                            if (!evalClipNdc(clip, ndcX, ndcY)) {
                                                evalOk = false;
                                                break;
                                            }
                                            if (!anyPt) {
                                                b.MinX = b.MaxX = ndcX;
                                                b.MinY = b.MaxY = ndcY;
                                                anyPt = true;
                                            } else {
                                                b.MinX = std::min(b.MinX, ndcX);
                                                b.MaxX = std::max(b.MaxX, ndcX);
                                                b.MinY = std::min(b.MinY, ndcY);
                                                b.MaxY = std::max(b.MaxY, ndcY);
                                            }
                                        }
                                        if (evalOk && anyPt) {
                                            b.Valid = true;
                                            b.ConstantW =
                                                (maxProjW - minProjW) <= 1.0e-3 * std::max(1.0, maxProjW);
                                            return b;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Fast path 2: grouped affine shortcut for input-driven MOVA sprite shaders.
    if (activeCompact != nullptr && vertexCount >= 4U && canFixedAddrAffine) {
        const auto* slice = session.Slice();
        auto effClass = slice->FixedAddrClass;
        auto effDepMask = slice->FixedAddrDepMask;
        auto effDupMask = slice->FixedAddrDupMask;
        std::array<uint8_t, 2> addrSlot{};
        std::array<uint8_t, 2> addrComp{};
        size_t addrCount = 0U;
        for (uint64_t bits = slice->AddrDepMask; bits != 0ULL && addrCount < 2U;
             bits &= bits - 1ULL) {
            const uint8_t scalar = static_cast<uint8_t>(std::countr_zero(bits));
            const uint8_t reg = static_cast<uint8_t>(scalar >> 2U);
            if ((activeCompact->ActiveRegMask & (1U << reg)) == 0U) continue;
            addrSlot[addrCount] = activeCompact->RegToSlot[reg];
            addrComp[addrCount] = static_cast<uint8_t>(scalar & 3U);
            ++addrCount;
        }
        const uint64_t posDepMask =
            (effDepMask[posX] | effDepMask[posY] | effDepMask[posW]) & ~slice->AddrDepMask;
        std::array<uint8_t, 8> depSlot{};
        std::array<uint8_t, 8> depComp{};
        std::array<uint8_t, 8> depScalar{};
        size_t depCount = 0U;
        bool depOk = true;
        for (uint64_t bits = posDepMask; bits != 0ULL; bits &= bits - 1ULL) {
            const uint8_t scalar = static_cast<uint8_t>(std::countr_zero(bits));
            const uint8_t reg = static_cast<uint8_t>(scalar >> 2U);
            if ((activeCompact->ActiveRegMask & (1U << reg)) == 0U) continue;
            if (depCount >= depScalar.size()) {
                depOk = false;
                break;
            }
            depSlot[depCount] = activeCompact->RegToSlot[reg];
            depComp[depCount] = static_cast<uint8_t>(scalar & 3U);
            depScalar[depCount] = scalar;
            ++depCount;
        }
        if (depOk && depCount > 0U) {
            constexpr size_t kMaxAddrGroups = 16U;
            struct AddrGroup {
                uint64_t Key = 0U;
                uint32_t FirstIdx = 0U;
                std::array<float, 8> MinVal{};
                std::array<float, 8> MaxVal{};
                std::array<uint32_t, 8> MinIdx{};
                std::array<uint32_t, 8> MaxIdx{};
            };
            std::array<AddrGroup, kMaxAddrGroups> groups{};
            size_t groupCount = 0U;
            bool groupOk = true;
            const auto* compactData = activeCompact->Data;
            const size_t strideRegs = activeCompact->ActiveRegCount;
            for (uint32_t v = 0U; v < vertexCount && groupOk; ++v) {
                const auto* row = compactData + static_cast<size_t>(v) * strideRegs;
                uint64_t key = 0U;
                for (size_t a = 0U; a < addrCount; ++a) {
                    const float av = row[addrSlot[a]][addrComp[a]];
                    if (!IsFiniteBits(av)) {
                        groupOk = false;
                        break;
                    }
                    uint32_t bits = 0U;
                    std::memcpy(&bits, &av, sizeof(uint32_t));
                    key |= uint64_t{bits} << (a * 32U);
                }
                if (!groupOk) break;
                size_t g = 0U;
                for (; g < groupCount; ++g) {
                    if (groups[g].Key == key) break;
                }
                if (g == groupCount) {
                    if (groupCount >= kMaxAddrGroups) {
                        groupOk = false;
                        break;
                    }
                    auto& grp = groups[groupCount++];
                    grp.Key = key;
                    grp.FirstIdx = v;
                    for (size_t d = 0U; d < depCount; ++d) {
                        const float val = row[depSlot[d]][depComp[d]];
                        if (!IsFiniteBits(val)) {
                            groupOk = false;
                            break;
                        }
                        grp.MinVal[d] = grp.MaxVal[d] = val;
                        grp.MinIdx[d] = grp.MaxIdx[d] = v;
                    }
                } else {
                    auto& grp = groups[g];
                    for (size_t d = 0U; d < depCount; ++d) {
                        const float val = row[depSlot[d]][depComp[d]];
                        if (!IsFiniteBits(val)) {
                            groupOk = false;
                            break;
                        }
                        if (val < grp.MinVal[d]) {
                            grp.MinVal[d] = val;
                            grp.MinIdx[d] = v;
                        } else if (val > grp.MaxVal[d] ||
                                   std::memcmp(&val, &grp.MaxVal[d], sizeof(float)) == 0) {
                            grp.MaxVal[d] = val;
                            grp.MaxIdx[d] = v;
                        }
                    }
                }
            }
            if (groupOk && groupCount > 0U && groupCount * 2U < vertexCount) {
                uint64_t anyVaryMask = 0ULL;
                for (size_t g = 0U; g < groupCount; ++g) {
                    for (size_t d = 0U; d < depCount; ++d) {
                        if (groups[g].MinVal[d] != groups[g].MaxVal[d]) {
                            anyVaryMask |= uint64_t{1} << depScalar[d];
                        }
                    }
                }
                bool wConst =
                    effClass[posW] <= PicaVertexProgramCpuDetail::PicaSliceValueClass::Affine &&
                    (effDepMask[posW] & anyVaryMask) == 0ULL;
                uint64_t varyX = effDepMask[posX] & anyVaryMask;
                uint64_t varyY = effDepMask[posY] & anyVaryMask;
                bool monoX = (varyX == 0ULL) ||
                             (std::popcount(varyX) == 1 && (effDupMask[posX] & varyX) == 0ULL);
                bool monoY = (varyY == 0ULL) ||
                             (std::popcount(varyY) == 1 && (effDupMask[posY] & varyY) == 0ULL);
                if (!wConst || !monoX || !monoY) {
                    if (session.RefineFixedAddrAffineForDraw(effClass, effDepMask, effDupMask) &&
                        effClass[posX] <= PicaVertexProgramCpuDetail::PicaSliceValueClass::Affine &&
                        effClass[posY] <= PicaVertexProgramCpuDetail::PicaSliceValueClass::Affine &&
                        effClass[posW] <= PicaVertexProgramCpuDetail::PicaSliceValueClass::Affine) {
                        wConst = (effDepMask[posW] & anyVaryMask) == 0ULL;
                        varyX = effDepMask[posX] & anyVaryMask;
                        varyY = effDepMask[posY] & anyVaryMask;
                        monoX = (varyX == 0ULL) ||
                                (std::popcount(varyX) == 1 && (effDupMask[posX] & varyX) == 0ULL);
                        monoY = (varyY == 0ULL) ||
                                (std::popcount(varyY) == 1 && (effDupMask[posY] & varyY) == 0ULL);
                    } else {
                        wConst = false;
                    }
                }
                if (wConst && monoX && monoY) {
                    auto findDep = [&](uint64_t mask) noexcept -> size_t {
                        const uint8_t targetScalar = static_cast<uint8_t>(std::countr_zero(mask));
                        for (size_t d = 0U; d < depCount; ++d) {
                            if (depScalar[d] == targetScalar) return d;
                        }
                        return depCount;
                    };
                    const size_t dx = varyX != 0ULL ? findDep(varyX) : depCount;
                    const size_t dy = varyY != 0ULL ? findDep(varyY) : depCount;
                    std::array<uint32_t, kMaxAddrGroups * 4U> picks{};
                    size_t pickCount = 0U;
                    const auto addPick = [&](uint32_t idx) noexcept {
                        for (size_t p = 0U; p < pickCount; ++p) {
                            if (picks[p] == idx) return;
                        }
                        picks[pickCount++] = idx;
                    };
                    for (size_t g = 0U; g < groupCount; ++g) {
                        const auto& grp = groups[g];
                        bool addedAny = false;
                        if (dx < depCount && grp.MinVal[dx] != grp.MaxVal[dx]) {
                            addPick(grp.MinIdx[dx]);
                            addPick(grp.MaxIdx[dx]);
                            addedAny = true;
                        }
                        if (dy < depCount && grp.MinVal[dy] != grp.MaxVal[dy]) {
                            addPick(grp.MinIdx[dy]);
                            addPick(grp.MaxIdx[dy]);
                            addedAny = true;
                        }
                        if (!addedAny) {
                            addPick(grp.FirstIdx);
                        }
                    }
                    if (pickCount > 0U && pickCount < vertexCount) {
                        std::sort(picks.begin(),
                                  picks.begin() + static_cast<std::ptrdiff_t>(pickCount));
                        NdcBoundsResult bounds{};
                        if (evalIndicesExact(picks.data(), pickCount, bounds)) {
                            return bounds;
                        }
                    }
                }
            }
        }
    }

    // Fast path 3: 64-entry live-register deduplicated session evaluation.
    if (activeCompact != nullptr) {
        const auto* compactData = activeCompact->Data;
        const size_t strideRegs = activeCompact->ActiveRegCount;
        std::array<uint64_t, 64> uniqueLo{};
        std::array<uint64_t, 64> uniqueHi{};
        std::array<uint32_t, 64> uniqueIdx{};
        size_t uniqueCount = 0U;
        NdcBoundsResult bounds{};
        bool any = false;
        float minW = 0.0F;
        float maxW = 0.0F;
        for (uint32_t index = 0U; index < vertexCount; ++index) {
            const auto* row = compactData + static_cast<size_t>(index) * strideRegs;
            const size_t known = std::min(uniqueCount, size_t{64U});
            if (liveRegCount == 0U) {
                if (uniqueCount != 0U) continue;
                uniqueCount = 1U;
            } else if (liveRegCount == 1U) {
                uint64_t lo = 0U;
                uint64_t hi = 0U;
                const auto& vec = row[liveSlots[0]];
                std::memcpy(&lo, vec.data(), 8U);
                std::memcpy(&hi, vec.data() + 2U, 8U);
                bool repeated = false;
                for (size_t e = 0U; e < known; ++e) {
                    if (((uniqueLo[e] ^ lo) | (uniqueHi[e] ^ hi)) == 0U) {
                        repeated = true;
                        break;
                    }
                }
                if (repeated) continue;
                const size_t slot = uniqueCount++ & 63U;
                uniqueLo[slot] = lo;
                uniqueHi[slot] = hi;
                evalInputs[liveRegs[0]] = vec;
            } else {
                bool repeated = false;
                for (size_t e = 0U; e < known; ++e) {
                    const auto* prevRow = compactData + static_cast<size_t>(uniqueIdx[e]) * strideRegs;
                    bool same = true;
                    for (size_t k = 0U; k < liveRegCount; ++k) {
                        if (!SameBytes16(&prevRow[liveSlots[k]], &row[liveSlots[k]])) {
                            same = false;
                            break;
                        }
                    }
                    if (same) {
                        repeated = true;
                        break;
                    }
                }
                if (repeated) continue;
                uniqueIdx[uniqueCount++ & 63U] = index;
                for (size_t k = 0U; k < liveRegCount; ++k) {
                    evalInputs[liveRegs[k]] = row[liveSlots[k]];
                }
            }
            std::array<float, 4> clip{};
            if (!runEval(clip)) return empty;
            float ndcX = 0.0F;
            float ndcY = 0.0F;
            if (!evalClipNdc(clip, ndcX, ndcY)) return empty;
            const float w = clip[posW];
            if (!any) {
                bounds.MinX = bounds.MaxX = ndcX;
                bounds.MinY = bounds.MaxY = ndcY;
                minW = maxW = w;
                any = true;
            } else {
                bounds.MinX = std::min(bounds.MinX, ndcX);
                bounds.MaxX = std::max(bounds.MaxX, ndcX);
                bounds.MinY = std::min(bounds.MinY, ndcY);
                bounds.MaxY = std::max(bounds.MaxY, ndcY);
                minW = std::min(minW, w);
                maxW = std::max(maxW, w);
            }
        }
        bounds.Valid = any;
        bounds.ConstantW = any && ((maxW - minW) <= 1.0e-3F * std::max(1.0F, maxW));
        return bounds;
    }

    // Fallback 4: streaming per-vertex fetch with rolling-4 deduplication and
    // hoisted PicaVertexProgramOutputSession.
    std::array<std::array<std::array<float, 4>, 16>, 4> recentStorage{};
    size_t recentCount = 0U;
    NdcBoundsResult bounds{};
    bool any = false;
    float minW = 0.0F;
    float maxW = 0.0F;
    for (uint32_t index = 0U; index < vertexCount; ++index) {
        uint32_t vertex = 0U;
        if (!fetcherPtr->VertexIndex(state, memory, index, vertex) ||
            !fetcherPtr->Fetch(defaultAttrs, state, memory, vertex, evalInputs)) {
            return empty;
        }
        const size_t known = std::min(recentCount, size_t{4U});
        bool repeated = false;
        for (size_t earlier = 0U; earlier < known; ++earlier) {
            if (std::memcmp(recentStorage[earlier].data(), evalInputs.data(),
                            sizeof(evalInputs)) == 0) {
                repeated = true;
                break;
            }
        }
        if (repeated) continue;
        recentStorage[recentCount++ & 3U] = evalInputs;
        std::array<float, 4> clip{};
        if (!runEval(clip)) return empty;
        float ndcX = 0.0F;
        float ndcY = 0.0F;
        if (!evalClipNdc(clip, ndcX, ndcY)) return empty;
        const float w = clip[posW];
        if (!any) {
            bounds.MinX = bounds.MaxX = ndcX;
            bounds.MinY = bounds.MaxY = ndcY;
            minW = maxW = w;
            any = true;
        } else {
            bounds.MinX = std::min(bounds.MinX, ndcX);
            bounds.MaxX = std::max(bounds.MaxX, ndcX);
            bounds.MinY = std::min(bounds.MinY, ndcY);
            bounds.MaxY = std::max(bounds.MaxY, ndcY);
            minW = std::min(minW, w);
            maxW = std::max(maxW, w);
        }
    }
    bounds.Valid = any;
    bounds.ConstantW = any && ((maxW - minW) <= 1.0e-3F * std::max(1.0F, maxW));
    return bounds;
}

// The NDC position of every vertex of a draw, in draw order (a vertex shared
// by index is repeated). For the few small draws whose sprites are wanted
// one by one; nothing is cached.
template <typename StateT, typename MemoryT>
[[nodiscard]] bool MeasureNdcPointsUncached(
    const StateT& state,
    const MemoryT& memory,
    const ShaderProgramView& shaderView,
    const std::array<std::array<float, 4>, 16>& defaultAttrs,
    const PositionRegInfo& posInfo,
    std::vector<std::array<float, 2>>& points) {
    points.clear();
    const uint32_t vertexCount = state.VertexInput.VertexCount;
    if (!posInfo.Found || vertexCount == 0U || vertexCount > kMaxMeasuredVertices ||
        shaderView.FloatUniforms == nullptr || shaderView.IntegerUniforms == nullptr ||
        shaderView.BooleanUniforms == nullptr || shaderView.Program.empty()) {
        return false;
    }
    PicaVertexProgramCpuInput cpuIn{};
    cpuIn.Program = shaderView.Program;
    cpuIn.Swizzles = shaderView.Swizzles;
    cpuIn.FloatUniforms = shaderView.FloatUniforms;
    cpuIn.IntegerUniforms = shaderView.IntegerUniforms;
    cpuIn.BooleanUniforms = shaderView.BooleanUniforms;
    cpuIn.EntryPoint = state.ShaderInterface.VertexMainOffset;
    cpuIn.ProgramIdentity = shaderView.ProgramIdentity;
    cpuIn.SwizzleIdentity = shaderView.SwizzleIdentity;
    PicaVertexProgramOutputSession session;
    if (!session.Init(cpuIn, posInfo.Register)) {
        return false;
    }
    DrawVertexFetcher fetcher;
    fetcher.Init(defaultAttrs, state, /*needFullBase=*/true);
    if (fetcher.InvalidLayout) {
        return false;
    }
    fetcher.PrepareBatch(state, memory, vertexCount);
    std::array<std::array<float, 4>, 16> evalInputs{};
    for (auto& reg : evalInputs) reg = {0.0F, 0.0F, 0.0F, 1.0F};
    points.reserve(vertexCount);
    for (uint32_t index = 0U; index < vertexCount; ++index) {
        uint32_t vertex = 0U;
        std::array<float, 4> clip{};
        if (!fetcher.VertexIndex(state, memory, index, vertex) ||
            !fetcher.Fetch(defaultAttrs, state, memory, vertex, evalInputs) ||
            !session.Eval(evalInputs, clip)) {
            points.clear();
            return false;
        }
        const float w = clip[posInfo.Component[3]];
        const float x = clip[posInfo.Component[0]];
        const float y = clip[posInfo.Component[1]];
        if (!IsFiniteBits(w) || !IsFiniteBits(x) || !IsFiniteBits(y) || !(w > 1.0e-6F)) {
            points.clear();
            return false;
        }
        points.push_back({x / w, y / w});
    }
    return true;
}

// Bounded, zero-allocation-in-steady-state per-draw NDC bounds cache.
// Layer 1 (zero-gather version hit): when native memory has no physical aliases
// and program/swizzle mutation identities are tracked, verifies registers,
// default attributes, read uniforms, and index/loader RangeWriteGeneration
// without touching vertex/index bytes (covers up to kMaxMeasuredVertices).
// Layer 2 (content-verified hit): for small draws (<= kMaxContentMemoVertices),
// verifies exact byte equality of gathered active vertex inputs and read
// uniforms so stale bounds can never be returned even when guest memory
// reuses an address without write-generation tracking or under aliases.
class NdcBoundsMemoCache {
  public:
    NdcBoundsMemoCache() {
        mReadUniformPool.reserve(2048U);
        mActiveInputPool.reserve(4096U);
        mDefaultAttrPool.reserve(512U);
        mPoolScratch.reserve(4096U);
        mScratchActiveInputs.reserve(256U);
    }

    void Clear() noexcept {
        mContentIndex.Reset();
        mVersionIndex.Reset();
        mContentKeys.fill(0U);
        mVersionKeys.fill(0U);
        mProgramReadMasks.fill({});
        mNextSlot = 0U;
        for (auto& entry : mEntries) {
            entry.FrameState = 0U;
            entry.VersionValid = false;
            entry.HasContent = false;
            entry.ProgramStored = false;
            entry.SwizzlesStored = false;
            entry.ReadUniformOffset = 0U;
            entry.ReadUniformCount = 0U;
            entry.ReadUniformCapacity = 0U;
            entry.DefaultAttrOffset = 0U;
            entry.DefaultAttrCount = 0U;
            entry.DefaultAttrCapacity = 0U;
            entry.ActiveInputOffset = 0U;
            entry.ActiveInputCount = 0U;
            entry.ActiveInputCapacity = 0U;
            entry.ProgramOffset = 0U;
            entry.ProgramStoredCount = 0U;
            entry.ProgramStoredCapacity = 0U;
            entry.SwizzleOffset = 0U;
            entry.SwizzleStoredCount = 0U;
            entry.SwizzleStoredCapacity = 0U;
        }
        mReadUniformPool.clear();
        mActiveInputPool.clear();
        mDefaultAttrPool.clear();
        mProgramWordPool.clear();
        mSwizzleWordPool.clear();
        mCertProbe.Reset();
        mCertProbeFrame = ~uint64_t{0U};
    }

    void BeginBatch() noexcept { mCertProbe.BeginBatch(); }

    [[nodiscard]] const MemoStats& Stats() const noexcept { return mStats; }

    template <typename StateT, typename MemoryT>
    [[nodiscard]] NdcBoundsResult Measure(
        const std::array<uint32_t, 0x300>& registers,
        const StateT& state,
        const MemoryT& memory,
        const ShaderProgramView& shaderView,
        const std::array<std::array<float, 4>, 16>& defaultAttrs,
        const PositionRegInfo& posInfo,
        uint64_t currentFrame,
        uint32_t* evalCountOut = nullptr) {
        using IndexT = MemoBucketIndex<kMemoEntries>;
        const auto& input = state.VertexInput;
        if (!posInfo.Found || input.VertexCount == 0U ||
            input.VertexCount > kMaxMeasuredVertices ||
            shaderView.FloatUniforms == nullptr || shaderView.IntegerUniforms == nullptr ||
            shaderView.BooleanUniforms == nullptr || shaderView.Program.empty()) {
            return {};
        }

        const uint32_t posPacked = PackPositionRegInfo(posInfo);
        const size_t progCount = shaderView.Program.size();
        const size_t swizCount = shaderView.Swizzles.size();
        const uint64_t programIdentity = shaderView.ProgramIdentity;
        const uint64_t swizzleIdentity = shaderView.SwizzleIdentity;
        const bool hasProgramId =
            programIdentity != 0U && (swizCount == 0U || swizzleIdentity != 0U);
        const uint16_t boolMask =
            PicaVertexProgramCpuDetail::PackBooleanUniformMask(*shaderView.BooleanUniforms);
        const uint64_t hitStamp = (currentFrame << 1U) | 1U;
        static_assert(sizeof(*shaderView.IntegerUniforms) == 16U);

        // Lookup per-program read-uniform mask (2-way 64-set = 128 entries) so
        // shared unit-quad UI draws with distinct transform uniforms hash to
        // separate buckets in both Layer 1 (versionKey) and Layer 2 (contentKey).
        const uint64_t progMaskKeyHash =
            hasProgramId
                ? ((((programIdentity ^ (swizCount != 0U ? swizzleIdentity * 0xBF58476D1CE4E5B9ULL : 0ULL)) *
                     0x9E3779B97F4A7C15ULL) ^
                    (uint64_t{state.ShaderInterface.VertexMainOffset} << 32U) ^
                    (uint64_t{boolMask} << 16U) ^ uint64_t{posPacked}) *
                   0x94D049BB133111EBULL)
                : 0ULL;
        const size_t progMaskSet =
            static_cast<size_t>((progMaskKeyHash ^ (progMaskKeyHash >> 29U)) & (kProgMaskSets - 1U));
        bool hasProgReadMask = false;
        std::array<uint64_t, 2> progReadMask{};
        uint16_t progLiveInputMask = 0xFFFFU;
        if (hasProgramId) {
            const uint64_t swizId = swizCount != 0U ? swizzleIdentity : 0ULL;
            const auto& set = mProgramReadMasks[progMaskSet];
            for (size_t w = 0U; w < 2U; ++w) {
                const auto& e = set.Ways[w];
                if (e.Valid && e.ProgramIdentity == programIdentity && e.SwizzleIdentity == swizId &&
                    e.EntryPoint == state.ShaderInterface.VertexMainOffset &&
                    e.BoolMask == boolMask && e.PosPacked == posPacked) {
                    hasProgReadMask = true;
                    progReadMask = e.ReadMask;
                    progLiveInputMask = e.LiveInputMask;
                    break;
                }
            }
        }
        const auto mixReadUniforms = [&](uint64_t key, const std::array<uint64_t, 2>& mask) noexcept -> uint64_t {
            if ((mask[0] | mask[1]) == 0U) {
                return key;
            }
            for (uint64_t bits = mask[0]; bits != 0U; bits &= bits - 1U) {
                const size_t row = static_cast<size_t>(std::countr_zero(bits));
                uint64_t w0 = 0U, w1 = 0U;
                std::memcpy(&w0, (*shaderView.FloatUniforms)[row].data(), 8U);
                std::memcpy(&w1, (*shaderView.FloatUniforms)[row].data() + 2U, 8U);
                key = (key ^ w0) * 0x9E3779B97F4A7C15ULL;
                key = (key ^ w1) * 0xBF58476D1CE4E5B9ULL;
            }
            for (uint64_t bits = mask[1]; bits != 0U; bits &= bits - 1U) {
                const size_t row = 64U + static_cast<size_t>(std::countr_zero(bits));
                if (row < shaderView.FloatUniforms->size()) {
                    uint64_t w0 = 0U, w1 = 0U;
                    std::memcpy(&w0, (*shaderView.FloatUniforms)[row].data(), 8U);
                    std::memcpy(&w1, (*shaderView.FloatUniforms)[row].data() + 2U, 8U);
                    key = (key ^ w0) * 0x9E3779B97F4A7C15ULL;
                    key = (key ^ w1) * 0xBF58476D1CE4E5B9ULL;
                }
            }
            return key ^ (key >> 29U);
        };
        const auto rememberProgReadMask = [&](const std::array<uint64_t, 2>& mask,
                                              uint16_t liveInMask = 0xFFFFU) noexcept -> std::array<uint64_t, 2> {
            if (!hasProgramId) {
                return mask;
            }
            const uint64_t swizId = swizCount != 0U ? swizzleIdentity : 0ULL;
            auto& set = mProgramReadMasks[progMaskSet];
            if (hasProgReadMask) {
                if (liveInMask != 0xFFFFU && progLiveInputMask == 0xFFFFU) {
                    for (size_t w = 0U; w < 2U; ++w) {
                        auto& e = set.Ways[w];
                        if (e.Valid && e.ProgramIdentity == programIdentity && e.SwizzleIdentity == swizId &&
                            e.EntryPoint == state.ShaderInterface.VertexMainOffset &&
                            e.BoolMask == boolMask && e.PosPacked == posPacked) {
                            e.LiveInputMask = liveInMask;
                            progLiveInputMask = liveInMask;
                            break;
                        }
                    }
                }
                return progReadMask;
            }
            const size_t way = !set.Ways[0].Valid ? 0U : (!set.Ways[1].Valid ? 1U : (set.NextWay++ & 1U));
            set.Ways[way] = {true, programIdentity, swizId, state.ShaderInterface.VertexMainOffset,
                             posPacked, boolMask, liveInMask, mask};
            hasProgReadMask = true;
            progReadMask = mask;
            progLiveInputMask = liveInMask;
            return mask;
        };

        const auto readUniformsMatch = [&](const MemoEntry& memo) noexcept -> bool {
            if (memo.ReadUniformCount == 0U) {
                return true;
            }
            const auto* stored = mReadUniformPool.data() + memo.ReadUniformOffset;
            size_t next = 0U;
            for (uint64_t bits = memo.FloatUniformReads[0]; bits != 0U; bits &= bits - 1U) {
                const size_t row = static_cast<size_t>(std::countr_zero(bits));
                if (!SameBytes16(&stored[next++], &(*shaderView.FloatUniforms)[row])) {
                    return false;
                }
            }
            for (uint64_t bits = memo.FloatUniformReads[1]; bits != 0U; bits &= bits - 1U) {
                const size_t row = 64U + static_cast<size_t>(std::countr_zero(bits));
                if (!SameBytes16(&stored[next++], &(*shaderView.FloatUniforms)[row])) {
                    return false;
                }
            }
            return true;
        };

        // Layer 1: zero-gather version-keyed fast hit path.
        bool versionEligible =
            memory.HasNativeMemory() && !memory.HasPhysicalAliases() && hasProgramId;
        uint16_t activeLoaderMask = 0U;
        uint8_t activeLoaderCount = 0U;
        std::array<uint32_t, kMaxVersionLoaders> curLoaderPhys{};
        std::array<uint64_t, kMaxVersionLoaders> curLoaderLayout{};
        std::array<uint8_t, kMaxVersionLoaders> curLoaderStride{};
        uint64_t attrFmtRegs = 0U;
        uint64_t inputMapRegs = 0U;
        uint16_t defaultAttrMask = 0U;
        uint32_t indexOrOffset = 0U;
        uint32_t indexBytes = 0U;
        uint64_t versionMeta0 = 0U;
        uint64_t versionMeta1 = 0U;
        uint64_t baseVersionKey = 0U;
        uint64_t versionKey = 0U;

        const bool smallDraw = input.VertexCount <= kMaxContentMemoVertices;
        uint16_t genMismatchSlot = IndexT::kEmpty;
        uint64_t genMismatchCert = 0U;
        uint64_t genMismatchIdxGen = 0U;
        std::array<uint64_t, kMaxVersionLoaders> genMismatchLoaderGens{};
        bool genMismatchCertifiable = false;

        if (versionEligible) {
            const uint32_t* loaderRegs = &registers[0x203U];
            for (size_t l = 0U; l < 12U; ++l, loaderRegs += 3U) {
                const uint32_t w2 = loaderRegs[2U];
                if ((w2 & 0xF0000000U) == 0U || (w2 & 0x00FF0000U) == 0U) continue;
                if (activeLoaderCount >= kMaxVersionLoaders) {
                    versionEligible = false;
                    break;
                }
                activeLoaderMask |= static_cast<uint16_t>(1U << l);
                curLoaderPhys[activeLoaderCount] = input.Loaders[l].PhysicalAddress;
                curLoaderStride[activeLoaderCount] = static_cast<uint8_t>((w2 >> 16U) & 0xFFU);
                curLoaderLayout[activeLoaderCount] =
                    uint64_t{loaderRegs[1U]} | (uint64_t{w2 & 0xF0FFFFFFU} << 32U);
                ++activeLoaderCount;
            }
        }
        if (versionEligible) {
            attrFmtRegs = uint64_t{registers[0x201U]} | (uint64_t{registers[0x202U]} << 32U);
            inputMapRegs = uint64_t{registers[0x2BBU]} | (uint64_t{registers[0x2BCU]} << 32U);
            const uint32_t clampedAttrCount = std::min<uint32_t>(input.AttributeCount, 12U);
            defaultAttrMask = static_cast<uint16_t>(
                ((registers[0x202U] >> 16U) & 0xFFFU) &
                ((clampedAttrCount == 12U) ? 0xFFFU : ((1U << clampedAttrCount) - 1U)));
            indexOrOffset = input.Indexed ? input.IndexPhysicalAddress : input.VertexOffset;
            indexBytes =
                input.Indexed ? (input.VertexCount * (input.IndicesAre16Bit ? 2U : 1U)) : 0U;
            versionMeta0 = (uint64_t{input.Indexed ? 1U : 0U} << 62U) |
                           (uint64_t{(input.Indexed && input.IndicesAre16Bit) ? 1U : 0U} << 61U) |
                           (uint64_t{input.VertexCount} << 48U) |
                           (uint64_t{state.ShaderInterface.VertexMainOffset} << 32U) |
                           uint64_t{posPacked};
            versionMeta1 = (uint64_t{progCount} << 32U) |
                           (uint64_t{swizCount} << 16U) |
                           (uint64_t{activeLoaderCount} << 12U) |
                           uint64_t{activeLoaderMask};
            versionKey = versionMeta0 ^ (versionMeta1 * 0x9E3779B97F4A7C15ULL);
            versionKey = (versionKey ^ programIdentity) * 0x9E3779B97F4A7C15ULL;
            versionKey = (versionKey ^ (swizCount != 0U ? swizzleIdentity : 0ULL)) *
                         0xBF58476D1CE4E5B9ULL;
            versionKey = (versionKey ^
                          (uint64_t{indexOrOffset} | (uint64_t{defaultAttrMask} << 32U) |
                           (uint64_t{boolMask} << 48U))) *
                         0x9E3779B97F4A7C15ULL;
            versionKey = (versionKey ^ attrFmtRegs ^ (inputMapRegs * 0x94D049BB133111EBULL)) *
                         0x9E3779B97F4A7C15ULL;
            for (uint8_t k = 0U; k < activeLoaderCount; ++k) {
                versionKey =
                    (versionKey ^ curLoaderPhys[k] ^ curLoaderLayout[k]) * 0x9E3779B97F4A7C15ULL;
            }
            uint64_t intWords[2]{};
            std::memcpy(intWords, shaderView.IntegerUniforms, 16U);
            versionKey = (versionKey ^ intWords[0]) * 0x9E3779B97F4A7C15ULL;
            versionKey = (versionKey ^ intWords[1]) * 0x9E3779B97F4A7C15ULL;
            versionKey ^= versionKey >> 29U;
            baseVersionKey = versionKey;
            if (hasProgReadMask) {
                versionKey = mixReadUniforms(baseVersionKey, progReadMask);
            }

            constexpr uint32_t kMaxVersionCandidates = 16U;
            uint32_t versionCandidates = 0U;
            for (uint16_t slot = mVersionIndex.Head[IndexT::BucketOf(versionKey)];
                 slot != IndexT::kEmpty && versionCandidates < kMaxVersionCandidates;
                 slot = mVersionIndex.Next[slot]) {
                if (mVersionKeys[slot] != versionKey) continue;
                ++versionCandidates;
                MemoEntry& memo = mEntries[slot];
                if ((memo.FirstReadRow != 0xFFU &&
                     !SameBytes16(&memo.FirstReadUniform,
                                  &(*shaderView.FloatUniforms)[memo.FirstReadRow])) ||
                    !memo.VersionValid ||
                    (((memo.VersionMeta0 ^ versionMeta0) | (memo.VersionMeta1 ^ versionMeta1) |
                      (memo.ProgramIdentity ^ programIdentity) |
                      (swizCount != 0U ? (memo.SwizzleIdentity ^ swizzleIdentity) : 0ULL) |
                      (memo.AttrFmtRegs ^ attrFmtRegs) | (memo.InputMapRegs ^ inputMapRegs)) != 0U) ||
                    memo.VersionIndexOrOffset != indexOrOffset ||
                    memo.DefaultAttrMask != defaultAttrMask ||
                    memo.BoolMask != boolMask ||
                    !SameBytes16(&memo.IntegerUniforms, shaderView.IntegerUniforms)) {
                    continue;
                }
                bool loadersMatch = true;
                for (uint8_t k = 0U; k < activeLoaderCount; ++k) {
                    if (memo.VersionLoaders[k].PhysicalAddress != curLoaderPhys[k] ||
                        memo.VersionLoaders[k].Layout64 != curLoaderLayout[k]) {
                        loadersMatch = false;
                        break;
                    }
                }
                if (!loadersMatch) continue;
                if (defaultAttrMask != 0U) {
                    const auto* storedDef = mDefaultAttrPool.data() + memo.DefaultAttrOffset;
                    size_t d = 0U;
                    bool defaultsMatch = true;
                    for (uint16_t bits = defaultAttrMask; bits != 0U;
                         bits &= static_cast<uint16_t>(bits - 1U)) {
                        const size_t attrIdx = static_cast<size_t>(std::countr_zero(bits));
                        if (!SameBytes16(&storedDef[d++], &defaultAttrs[attrIdx])) {
                            defaultsMatch = false;
                            break;
                        }
                    }
                    if (!defaultsMatch) continue;
                }
                if (memo.ReadUniformCount != 0U && !readUniformsMatch(memo)) continue;
                if (mCertProbeFrame != currentFrame) {
                    mCertProbeFrame = currentFrame;
                    mCertProbe.BeginBatch();
                }
                const uint64_t globalCert = mCertProbe.TryPeekRelaxed(memory);
                if (globalCert == 0U || memo.LastVerifiedGlobalCert != globalCert) {
                    uint64_t certBefore = mCertProbe.TryAcquire(memory, /*detectMidBatchChange=*/true);
                    bool idxMatched = true;
                    std::optional<uint64_t> curIdxGen;
                    if (input.Indexed) {
                        curIdxGen = memory.RangeWriteGeneration(input.IndexPhysicalAddress, indexBytes);
                        if (!curIdxGen.has_value() || *curIdxGen != memo.VersionIndexGen) {
                            idxMatched = false;
                        }
                    }
                    bool gensMatch = idxMatched;
                    bool allGensValid = !input.Indexed || (curIdxGen.has_value() && *curIdxGen != 0U);
                    std::array<uint64_t, kMaxVersionLoaders> curGens{};
                    const bool wantSaveCandidate =
                        genMismatchSlot == IndexT::kEmpty && smallDraw && memo.HasContent;
                    for (uint8_t k = 0U; k < activeLoaderCount; ++k) {
                        if (!gensMatch && !wantSaveCandidate) break;
                        const auto curGen = memory.RangeWriteGeneration(
                            memo.VersionLoaders[k].SpanStart, memo.VersionLoaders[k].SpanBytes);
                        if (!curGen.has_value() || *curGen == 0U) {
                            gensMatch = false;
                            allGensValid = false;
                        } else {
                            curGens[k] = *curGen;
                            if (*curGen != memo.VersionLoaders[k].WriteGen) {
                                gensMatch = false;
                            }
                        }
                    }
                    if (!gensMatch) {
                        if (wantSaveCandidate) {
                            genMismatchSlot = slot;
                            genMismatchCert = certBefore;
                            genMismatchIdxGen = input.Indexed && curIdxGen.has_value() ? *curIdxGen : 0U;
                            genMismatchLoaderGens = curGens;
                            genMismatchCertifiable = allGensValid;
                        }
                        continue;
                    }
                    if (mCertProbe.Confirm(memory, certBefore)) {
                        memo.LastVerifiedGlobalCert = certBefore;
                    }
                }
                if (memo.FrameState != hitStamp) {
                    memo.FrameState = hitStamp;
                }
                ++mStats.Hits;
                ++mStats.VersionHits;
                return memo.Bounds;
            }
        }

        // Direct gen-mismatch content verify: Layer 1 already proved shader,
        // registers, default attributes, and all read uniforms match `cand`;
        // compare only the live vertex inputs in place before hashing/walking
        // Layer 2 (covers dynamic UI ring buffers whose 4 KiB page bumps gen
        // every frame without changing this draw's vertex bytes).
        DrawVertexFetcher fetcher;
        bool fetcherInitialized = false;
        bool activeInputsPrefetched = false;
        if (genMismatchSlot != IndexT::kEmpty) {
            MemoEntry& cand = mEntries[genMismatchSlot];
            const uint16_t liveFilter = hasProgReadMask ? progLiveInputMask : uint16_t{0xFFFFU};
            fetcher.Init(defaultAttrs, state, /*needFullBase=*/false, liveFilter);
            if (fetcher.InvalidLayout) {
                return {};
            }
            fetcher.PrepareBatch(state, memory, input.VertexCount);
            fetcherInitialized = true;
            const size_t activeRegCount = fetcher.ActiveRegCount;
            const size_t totalVecs = static_cast<size_t>(input.VertexCount) * activeRegCount;
            if (cand.ActiveRegMask == fetcher.ActiveRegMask && cand.ActiveInputCount == totalVecs) {
                const auto* stored = mActiveInputPool.data() + cand.ActiveInputOffset;
                std::array<std::array<float, 4>, 16> rowBuf{};
                bool allSame = true;
                uint32_t diffIdx = 0U;
                for (uint32_t index = 0U; index < input.VertexCount; ++index) {
                    uint32_t vertex = 0U;
                    if (!fetcher.VertexIndex(state, memory, index, vertex) ||
                        !fetcher.FetchActive(defaultAttrs, state, memory, vertex, rowBuf.data())) {
                        return {};
                    }
                    const auto* expRow = stored + static_cast<size_t>(index) * activeRegCount;
                    for (size_t s = 0U; s < activeRegCount; ++s) {
                        if (!SameBytes16(&rowBuf[s], &expRow[s])) {
                            allSame = false;
                            diffIdx = index;
                            break;
                        }
                    }
                    if (!allSame) break;
                }
                if (allSame) {
                    if (genMismatchCertifiable && fetcher.FastLayout && fetcher.BatchReady &&
                        fetcher.LoaderCount == activeLoaderCount) {
                        bool sameSpans = true;
                        const uint64_t spanCount =
                            static_cast<uint64_t>(fetcher.BatchMaxVertex) - fetcher.BatchMinVertex + 1U;
                        for (uint8_t k = 0U; k < activeLoaderCount; ++k) {
                            const uint64_t spanStart64 =
                                uint64_t{curLoaderPhys[k]} +
                                uint64_t{fetcher.BatchMinVertex} * curLoaderStride[k];
                            const uint64_t spanBytes64 = spanCount * curLoaderStride[k];
                            if (spanStart64 != cand.VersionLoaders[k].SpanStart ||
                                spanBytes64 != cand.VersionLoaders[k].SpanBytes) {
                                sameSpans = false;
                                break;
                            }
                        }
                        if (sameSpans) {
                            cand.VersionIndexGen = input.Indexed ? genMismatchIdxGen : 0U;
                            for (uint8_t k = 0U; k < activeLoaderCount; ++k) {
                                cand.VersionLoaders[k].WriteGen = genMismatchLoaderGens[k];
                            }
                            uint64_t confirmCert = genMismatchCert;
                            cand.LastVerifiedGlobalCert =
                                mCertProbe.Confirm(memory, confirmCert) ? confirmCert : 0U;
                        }
                    }
                    if (cand.FrameState != hitStamp) {
                        cand.FrameState = hitStamp;
                    }
                    ++mStats.Hits;
                    ++mStats.ContentHits;
                    return cand.Bounds;
                }
                // Vertex bytes actually changed: keep the already-decoded prefix
                // and finish gathering into mScratchActiveInputs for Layer 2.
                auto& activeInputs = mScratchActiveInputs;
                activeInputs.resize(totalVecs);
                if (diffIdx > 0U && activeRegCount > 0U) {
                    std::memcpy(activeInputs.data(), stored,
                                static_cast<size_t>(diffIdx) * activeRegCount * sizeof(activeInputs[0]));
                }
                if (activeRegCount > 0U) {
                    std::memcpy(activeInputs.data() + static_cast<size_t>(diffIdx) * activeRegCount,
                                rowBuf.data(), activeRegCount * sizeof(activeInputs[0]));
                }
                for (uint32_t index = diffIdx + 1U; index < input.VertexCount; ++index) {
                    uint32_t vertex = 0U;
                    if (!fetcher.VertexIndex(state, memory, index, vertex) ||
                        !fetcher.FetchActive(defaultAttrs, state, memory, vertex,
                                             activeInputs.data() +
                                                 static_cast<size_t>(index) * activeRegCount)) {
                        return {};
                    }
                }
                activeInputsPrefetched = true;
            }
        }

        // Sample global certificate and index write generation strictly before
        // reading indices, then loader write generations before reading vertices.
        if (mCertProbeFrame != currentFrame) {
            mCertProbeFrame = currentFrame;
            mCertProbe.BeginBatch();
        }
        uint64_t sampledGlobalCert =
            fetcherInitialized
                ? genMismatchCert
                : (versionEligible ? mCertProbe.TryAcquire(memory, /*detectMidBatchChange=*/true) : 0U);
        std::optional<uint64_t> sampledIndexGen;
        if (versionEligible && input.Indexed) {
            if (fetcherInitialized) {
                if (genMismatchCertifiable && genMismatchIdxGen != 0U) {
                    sampledIndexGen = genMismatchIdxGen;
                }
            } else {
                sampledIndexGen = memory.RangeWriteGeneration(input.IndexPhysicalAddress, indexBytes);
            }
        }

        if (!fetcherInitialized) {
            const uint16_t liveFilter =
                (!smallDraw || !hasProgReadMask) ? uint16_t{0xFFFFU} : progLiveInputMask;
            fetcher.Init(defaultAttrs, state, /*needFullBase=*/!smallDraw, liveFilter);
            if (fetcher.InvalidLayout) {
                return {};
            }
            fetcher.PrepareBatch(state, memory, input.VertexCount);
        }

        bool canCertifyVersion =
            versionEligible && fetcher.FastLayout && fetcher.BatchReady &&
            fetcher.LoaderCount == activeLoaderCount &&
            (!activeInputsPrefetched || genMismatchCertifiable) &&
            (!input.Indexed || (sampledIndexGen.has_value() && *sampledIndexGen != 0U));
        std::array<VersionLoader, kMaxVersionLoaders> sampledLoaders{};
        if (canCertifyVersion) {
            const uint64_t spanCount =
                static_cast<uint64_t>(fetcher.BatchMaxVertex) - fetcher.BatchMinVertex + 1U;
            const MemoEntry* candEntry =
                activeInputsPrefetched ? &mEntries[genMismatchSlot] : nullptr;
            for (uint8_t k = 0U; k < activeLoaderCount; ++k) {
                const uint64_t spanStart64 =
                    uint64_t{curLoaderPhys[k]} +
                    uint64_t{fetcher.BatchMinVertex} * curLoaderStride[k];
                const uint64_t spanBytes64 = spanCount * curLoaderStride[k];
                if (spanStart64 > 0xFFFFFFFFULL || spanBytes64 == 0U ||
                    spanBytes64 > 0xFFFFFFFFULL) {
                    canCertifyVersion = false;
                    break;
                }
                const uint32_t spanStart = static_cast<uint32_t>(spanStart64);
                const uint32_t spanBytes = static_cast<uint32_t>(spanBytes64);
                uint64_t genVal = 0U;
                if (candEntry != nullptr) {
                    if (spanStart != candEntry->VersionLoaders[k].SpanStart ||
                        spanBytes != candEntry->VersionLoaders[k].SpanBytes ||
                        genMismatchLoaderGens[k] == 0U) {
                        canCertifyVersion = false;
                        break;
                    }
                    genVal = genMismatchLoaderGens[k];
                } else {
                    const auto gen = memory.RangeWriteGeneration(spanStart, spanBytes);
                    if (!gen.has_value() || *gen == 0U) {
                        canCertifyVersion = false;
                        break;
                    }
                    genVal = *gen;
                }
                sampledLoaders[k] = {curLoaderLayout[k], genVal, curLoaderPhys[k], spanStart, spanBytes, 0U};
            }
        }

        const auto storeVersionFields = [&](uint16_t targetSlot) {
            MemoEntry& m = mEntries[targetSlot];
            m.VersionMeta0 = versionMeta0;
            m.VersionMeta1 = versionMeta1;
            m.AttrFmtRegs = attrFmtRegs;
            m.InputMapRegs = inputMapRegs;
            m.VersionIndexOrOffset = indexOrOffset;
            m.VersionIndexGen = input.Indexed ? *sampledIndexGen : 0U;
            uint64_t confirmCert = sampledGlobalCert;
            m.LastVerifiedGlobalCert =
                mCertProbe.Confirm(memory, confirmCert) ? confirmCert : 0U;
            m.DefaultAttrMask = defaultAttrMask;
            m.VersionLoaderCount = activeLoaderCount;
            for (uint8_t k = 0U; k < activeLoaderCount; ++k) {
                m.VersionLoaders[k] = sampledLoaders[k];
            }
            std::array<std::array<float, 4>, 12> defBuf{};
            size_t defCount = 0U;
            for (uint16_t bits = defaultAttrMask; bits != 0U;
                 bits &= static_cast<uint16_t>(bits - 1U)) {
                defBuf[defCount++] = defaultAttrs[static_cast<size_t>(std::countr_zero(bits))];
            }
            StorePoolSlice(mEntries, targetSlot,
                           &MemoEntry::DefaultAttrOffset,
                           &MemoEntry::DefaultAttrCount,
                           &MemoEntry::DefaultAttrCapacity,
                           mDefaultAttrPool, mPoolScratch,
                           mDefaultAttrCompactLimit, 2048U,
                           defBuf.data(), defCount);
            mEntries[targetSlot].VersionValid = true;
            mVersionKeys[targetSlot] = versionKey;
            mVersionIndex.Relink(targetSlot, versionKey);
        };

        const auto storeCommonUniformAndProgram = [&](uint16_t targetSlot,
                                                      const std::array<uint64_t, 2>& uniformReads,
                                                      const NdcBoundsResult& bounds) {
            MemoEntry& memo = mEntries[targetSlot];
            memo.FrameState = currentFrame << 1U;
            memo.VertexCount = static_cast<uint16_t>(input.VertexCount);
            memo.EntryPoint = state.ShaderInterface.VertexMainOffset;
            memo.PosPacked = posPacked;
            memo.ProgramWordCount = static_cast<uint32_t>(progCount);
            memo.SwizzleWordCount = static_cast<uint32_t>(swizCount);
            memo.ProgramIdentity = programIdentity;
            memo.SwizzleIdentity = swizCount != 0U ? swizzleIdentity : 0ULL;
            if (programIdentity == 0U) {
                StorePoolSlice(mEntries, targetSlot,
                               &MemoEntry::ProgramOffset,
                               &MemoEntry::ProgramStoredCount,
                               &MemoEntry::ProgramStoredCapacity,
                               mProgramWordPool, mWordPoolScratch,
                               mProgramWordCompactLimit, 4096U,
                               shaderView.Program.data(), progCount);
                memo.ProgramStored = true;
            } else {
                memo.ProgramStoredCount = 0U;
                memo.ProgramStored = false;
            }
            if (swizCount != 0U && swizzleIdentity == 0U) {
                StorePoolSlice(mEntries, targetSlot,
                               &MemoEntry::SwizzleOffset,
                               &MemoEntry::SwizzleStoredCount,
                               &MemoEntry::SwizzleStoredCapacity,
                               mSwizzleWordPool, mWordPoolScratch,
                               mSwizzleWordCompactLimit, 2048U,
                               shaderView.Swizzles.data(), swizCount);
                memo.SwizzlesStored = true;
            } else {
                memo.SwizzleStoredCount = 0U;
                memo.SwizzlesStored = false;
            }
            memo.FirstReadRow = 0xFFU;
            std::array<uint64_t, 2> restReads{};
            std::array<std::array<float, 4>, 96> readBuf{};
            size_t readCount = 0U;
            for (size_t half = 0U; half < uniformReads.size(); ++half) {
                for (uint64_t bits = uniformReads[half]; bits != 0U; bits &= bits - 1U) {
                    const uint64_t lsb = bits & (~bits + 1U);
                    const size_t row = half * 64U + static_cast<size_t>(std::countr_zero(bits));
                    if (row < shaderView.FloatUniforms->size()) {
                        if (memo.FirstReadRow == 0xFFU) {
                            memo.FirstReadRow = static_cast<uint8_t>(row);
                            memo.FirstReadUniform = (*shaderView.FloatUniforms)[row];
                        } else {
                            restReads[half] |= lsb;
                            readBuf[readCount++] = (*shaderView.FloatUniforms)[row];
                        }
                    }
                }
            }
            memo.FloatUniformReads = restReads;
            memo.IntegerUniforms = *shaderView.IntegerUniforms;
            memo.BoolMask = boolMask;
            memo.Bounds = bounds;
            StorePoolSlice(mEntries, targetSlot,
                           &MemoEntry::ReadUniformOffset,
                           &MemoEntry::ReadUniformCount,
                           &MemoEntry::ReadUniformCapacity,
                           mReadUniformPool, mPoolScratch,
                           mReadUniformCompactLimit, 8192U,
                           readBuf.data(), readCount);
        };

        // Large draw (> 64 vertices): evaluate via fast path (affine/MOVA/dedup)
        // and store a version-only entry when certifiable (avoiding active-input
        // pool bloat while still giving zero-gather hits on subsequent frames).
        if (!smallDraw) {
            ++mStats.Misses;
            ++mStats.LargeDraws;
            std::array<uint64_t, 2> uniformReads{};
            uint16_t learnedLiveMask = 0xFFFFU;
            const NdcBoundsResult bounds = MeasureNdcFastUncached(
                state, memory, shaderView, defaultAttrs, posInfo,
                canCertifyVersion ? &uniformReads : nullptr,
                nullptr, &fetcher, &mScratchActiveInputs, evalCountOut, &learnedLiveMask);
            if (canCertifyVersion && bounds.Valid) {
                const auto learnedMask = rememberProgReadMask(uniformReads, learnedLiveMask);
                if (hasProgramId) {
                    versionKey = mixReadUniforms(baseVersionKey, learnedMask);
                }
                const uint16_t slot = static_cast<uint16_t>(mNextSlot);
                mNextSlot = (mNextSlot + 1U) & (kMemoEntries - 1U);
                mContentIndex.Unlink(slot);
                mContentKeys[slot] = 0U;
                mEntries[slot].HasContent = false;
                mEntries[slot].ActiveInputCount = 0U;
                mEntries[slot].ActiveRegMask = 0U;
                storeCommonUniformAndProgram(slot, uniformReads, bounds);
                storeVersionFields(slot);
            }
            return bounds;
        }

        // Layer 2 (<= 64 vertices): gather active vertex inputs once and check
        // content-verified memo (exact byte comparison against active inputs).
        const size_t activeRegCount = fetcher.ActiveRegCount;
        const uint16_t activeMask = fetcher.ActiveRegMask;
        auto& activeInputs = mScratchActiveInputs;
        if (!activeInputsPrefetched) {
            activeInputs.resize(static_cast<size_t>(input.VertexCount) * activeRegCount);
            for (uint32_t index = 0U; index < input.VertexCount; ++index) {
                uint32_t vertex = 0U;
                if (!fetcher.VertexIndex(state, memory, index, vertex) ||
                    !fetcher.FetchActive(defaultAttrs, state, memory, vertex,
                                         activeInputs.data() +
                                             static_cast<size_t>(index) * activeRegCount)) {
                    return {};
                }
            }
        }

        uint64_t contentKey = (uint64_t{input.VertexCount} << 40U) ^
                              (uint64_t{state.ShaderInterface.VertexMainOffset} << 20U) ^
                              static_cast<uint64_t>(progCount) ^
                              (uint64_t{posInfo.Register} << 58U) ^
                              (uint64_t{activeMask} << 44U) ^
                              (uint64_t{boolMask} << 28U);
        if (!activeInputs.empty()) {
            const auto* cursor = reinterpret_cast<const uint8_t*>(activeInputs.data());
            for (size_t bytes = activeInputs.size() * sizeof(activeInputs[0]); bytes >= 8U;
                 bytes -= 8U, cursor += 8U) {
                uint64_t word = 0U;
                std::memcpy(&word, cursor, 8U);
                contentKey = (contentKey ^ word) * 0x9E3779B97F4A7C15ULL;
                contentKey ^= contentKey >> 29U;
            }
        }

        const size_t progBytes = progCount * sizeof(uint32_t);
        const size_t swizBytes = swizCount * sizeof(uint32_t);
        const size_t activeBytes = activeInputs.size() * sizeof(activeInputs[0]);
        uint16_t staleSameKeySlot = IndexT::kEmpty;
        uint16_t unhitSameKeyOldest = IndexT::kEmpty;
        size_t sameKeyUnhitCount = 0U;

        for (uint16_t slot = mContentIndex.Head[IndexT::BucketOf(contentKey)];
             slot != IndexT::kEmpty; slot = mContentIndex.Next[slot]) {
            if (mContentKeys[slot] != contentKey) continue;
            MemoEntry& memo = mEntries[slot];
            if ((memo.FirstReadRow != 0xFFU &&
                 !SameBytes16(&memo.FirstReadUniform,
                              &(*shaderView.FloatUniforms)[memo.FirstReadRow])) ||
                !memo.HasContent ||
                memo.VertexCount != input.VertexCount ||
                memo.ActiveRegMask != activeMask ||
                memo.ActiveInputCount != activeInputs.size() ||
                memo.ProgramWordCount != progCount ||
                memo.SwizzleWordCount != swizCount ||
                memo.EntryPoint != state.ShaderInterface.VertexMainOffset ||
                memo.PosPacked != posPacked ||
                memo.BoolMask != boolMask ||
                !SameBytes16(&memo.IntegerUniforms, shaderView.IntegerUniforms) ||
                (memo.ReadUniformCount != 0U && !readUniformsMatch(memo)) ||
                (activeBytes != 0U &&
                 std::memcmp(mActiveInputPool.data() + memo.ActiveInputOffset,
                             activeInputs.data(), activeBytes) != 0)) {
                const uint64_t frameState = memo.FrameState;
                if ((frameState >> 1U) + 2U <= currentFrame) {
                    staleSameKeySlot = slot;
                }
                if ((frameState & 1U) == 0U && (frameState >> 1U) < currentFrame) {
                    ++sameKeyUnhitCount;
                    unhitSameKeyOldest = slot;
                }
                continue;
            }
            const bool sameProgram =
                (memo.ProgramIdentity != 0U && programIdentity != 0U)
                    ? (memo.ProgramIdentity == programIdentity)
                    : (memo.ProgramStored && memo.ProgramStoredCount == progCount &&
                       std::memcmp(mProgramWordPool.data() + memo.ProgramOffset,
                                   shaderView.Program.data(), progBytes) == 0);
            if (!sameProgram) continue;
            const bool sameSwizzles =
                swizCount == 0U ||
                ((memo.SwizzleIdentity != 0U && swizzleIdentity != 0U)
                     ? (memo.SwizzleIdentity == swizzleIdentity)
                     : (memo.SwizzlesStored && memo.SwizzleStoredCount == swizCount &&
                        std::memcmp(mSwizzleWordPool.data() + memo.SwizzleOffset,
                                    shaderView.Swizzles.data(), swizBytes) == 0));
            if (!sameSwizzles) continue;

            // Content hit: refresh version certificate in place when eligible so
            // subsequent frames return to the zero-gather fast hit path without
            // pool reallocation or hash-bucket churn on dynamic UI buffers.
            if (canCertifyVersion) {
                if (!hasProgReadMask && hasProgramId) {
                    std::array<uint64_t, 2> fullMask = memo.FloatUniformReads;
                    if (memo.FirstReadRow != 0xFFU) {
                        fullMask[memo.FirstReadRow / 64U] |= uint64_t{1} << (memo.FirstReadRow % 64U);
                    }
                    const auto learnedMask = rememberProgReadMask(fullMask);
                    versionKey = mixReadUniforms(baseVersionKey, learnedMask);
                }
                if (!memo.VersionValid) {
                    memo.ProgramIdentity = programIdentity;
                    memo.SwizzleIdentity = swizCount != 0U ? swizzleIdentity : 0ULL;
                    storeVersionFields(slot);
                } else if (memo.VersionMeta0 == versionMeta0 && memo.VersionMeta1 == versionMeta1 &&
                           memo.VersionIndexOrOffset == indexOrOffset &&
                           memo.AttrFmtRegs == attrFmtRegs && memo.InputMapRegs == inputMapRegs &&
                           memo.DefaultAttrMask == defaultAttrMask) {
                    bool sameLoaders = true;
                    for (uint8_t k = 0U; k < activeLoaderCount; ++k) {
                        if (memo.VersionLoaders[k].PhysicalAddress != curLoaderPhys[k] ||
                            memo.VersionLoaders[k].Layout64 != curLoaderLayout[k]) {
                            sameLoaders = false;
                            break;
                        }
                    }
                    bool sameDefaults = sameLoaders;
                    if (sameDefaults && defaultAttrMask != 0U) {
                        const auto* storedDef = mDefaultAttrPool.data() + memo.DefaultAttrOffset;
                        size_t d = 0U;
                        for (uint16_t bits = defaultAttrMask; bits != 0U;
                             bits &= static_cast<uint16_t>(bits - 1U)) {
                            const size_t attrIdx = static_cast<size_t>(std::countr_zero(bits));
                            if (!SameBytes16(&storedDef[d++], &defaultAttrs[attrIdx])) {
                                sameDefaults = false;
                                break;
                            }
                        }
                    }
                    if (sameDefaults) {
                        memo.VersionIndexGen = input.Indexed ? *sampledIndexGen : 0U;
                        uint64_t confirmCert = sampledGlobalCert;
                        memo.LastVerifiedGlobalCert =
                            mCertProbe.Confirm(memory, confirmCert) ? confirmCert : 0U;
                        for (uint8_t k = 0U; k < activeLoaderCount; ++k) {
                            memo.VersionLoaders[k] = sampledLoaders[k];
                        }
                        if (mVersionKeys[slot] != versionKey) {
                            mVersionKeys[slot] = versionKey;
                            mVersionIndex.Relink(slot, versionKey);
                        }
                    }
                }
            }
            if (memo.FrameState != hitStamp) {
                memo.FrameState = hitStamp;
            }
            ++mStats.Hits;
            ++mStats.ContentHits;
            return memo.Bounds;
        }

        // Memo miss: evaluate using compact gathered inputs and store result.
        ++mStats.Misses;
        const CompactActiveInputsView compactView{
            activeInputs.data(),
            fetcher.ActiveRegs.data(),
            fetcher.RegToActiveSlot.data(),
            input.VertexCount,
            activeMask,
            static_cast<uint8_t>(activeRegCount),
        };
        std::array<uint64_t, 2> uniformReads{};
        uint16_t learnedLiveMask = 0xFFFFU;
        const NdcBoundsResult bounds = MeasureNdcFastUncached(
            state, memory, shaderView, defaultAttrs, posInfo,
            &uniformReads, &compactView, &fetcher, nullptr, evalCountOut, &learnedLiveMask);

        if (hasProgramId && (!hasProgReadMask || (learnedLiveMask != 0xFFFFU && progLiveInputMask == 0xFFFFU))) {
            const auto learnedMask = rememberProgReadMask(uniformReads, learnedLiveMask);
            if (versionEligible) {
                versionKey = mixReadUniforms(baseVersionKey, learnedMask);
            }
        }

        // Compact activeInputs to learnedLiveMask on a shader's first miss so
        // the very next draw (which fetches with liveFilter = progLiveInputMask)
        // matches ActiveRegMask and contentKey on the first try without an
        // extra miss or wasted active-input pool space.
        uint16_t storedActiveMask = activeMask;
        uint64_t storedContentKey = contentKey;
        if (hasProgramId && learnedLiveMask != 0xFFFFU &&
            (activeMask & ~learnedLiveMask) != 0U) {
            const uint16_t liveMask = static_cast<uint16_t>(activeMask & learnedLiveMask);
            std::array<uint8_t, 16> keepSlots{};
            size_t keepCount = 0U;
            for (uint16_t bits = liveMask; bits != 0U; bits &= static_cast<uint16_t>(bits - 1U)) {
                const uint8_t reg = static_cast<uint8_t>(std::countr_zero(bits));
                keepSlots[keepCount++] = fetcher.RegToActiveSlot[reg];
            }
            const size_t vCount = input.VertexCount;
            for (size_t v = 0U; v < vCount; ++v) {
                const size_t srcBase = v * activeRegCount;
                const size_t dstBase = v * keepCount;
                for (size_t k = 0U; k < keepCount; ++k) {
                    activeInputs[dstBase + k] = activeInputs[srcBase + keepSlots[k]];
                }
            }
            activeInputs.resize(vCount * keepCount);
            storedActiveMask = liveMask;
            storedContentKey = (uint64_t{input.VertexCount} << 40U) ^
                               (uint64_t{state.ShaderInterface.VertexMainOffset} << 20U) ^
                               static_cast<uint64_t>(progCount) ^
                               (uint64_t{posInfo.Register} << 58U) ^
                               (uint64_t{storedActiveMask} << 44U) ^
                               (uint64_t{boolMask} << 28U);
            if (!activeInputs.empty()) {
                const auto* cursor = reinterpret_cast<const uint8_t*>(activeInputs.data());
                for (size_t bytes = activeInputs.size() * sizeof(activeInputs[0]); bytes >= 8U;
                     bytes -= 8U, cursor += 8U) {
                    uint64_t word = 0U;
                    std::memcpy(&word, cursor, 8U);
                    storedContentKey = (storedContentKey ^ word) * 0x9E3779B97F4A7C15ULL;
                    storedContentKey ^= storedContentKey >> 29U;
                }
            }
            // Don't reuse a stale/unhit slot keyed to the pre-compaction key.
            staleSameKeySlot = IndexT::kEmpty;
            unhitSameKeyOldest = IndexT::kEmpty;
        }

        uint16_t slot = IndexT::kEmpty;
        if (staleSameKeySlot != IndexT::kEmpty) {
            slot = staleSameKeySlot;
        } else if (sameKeyUnhitCount >= 16U && unhitSameKeyOldest != IndexT::kEmpty) {
            slot = unhitSameKeyOldest;
        } else {
            slot = static_cast<uint16_t>(mNextSlot);
            mNextSlot = (mNextSlot + 1U) & (kMemoEntries - 1U);
            mContentKeys[slot] = storedContentKey;
            mContentIndex.Relink(slot, storedContentKey);
        }

        MemoEntry& memo = mEntries[slot];
        memo.HasContent = true;
        memo.ActiveRegMask = storedActiveMask;
        storeCommonUniformAndProgram(slot, uniformReads, bounds);
        StorePoolSlice(mEntries, slot,
                       &MemoEntry::ActiveInputOffset,
                       &MemoEntry::ActiveInputCount,
                       &MemoEntry::ActiveInputCapacity,
                       mActiveInputPool, mPoolScratch,
                       mActiveInputCompactLimit, 16384U,
                       activeInputs.data(), activeInputs.size());
        if (canCertifyVersion) {
            storeVersionFields(slot);
        } else {
            mEntries[slot].VersionValid = false;
            mEntries[slot].DefaultAttrCount = 0U;
            mVersionKeys[slot] = 0U;
            mVersionIndex.Unlink(slot);
        }
        return bounds;
    }

  private:
    struct VersionLoader {
        uint64_t Layout64 = 0U;
        uint64_t WriteGen = 0U;
        uint32_t PhysicalAddress = 0U;
        uint32_t SpanStart = 0U;
        uint32_t SpanBytes = 0U;
        uint32_t Reserved = 0U;
    };

    struct MemoEntry {
        uint64_t FrameState = 0U;
        uint64_t VersionMeta0 = 0U;
        uint64_t VersionMeta1 = 0U;
        uint64_t ProgramIdentity = 0U;
        uint64_t SwizzleIdentity = 0U;
        uint64_t AttrFmtRegs = 0U;
        uint64_t InputMapRegs = 0U;
        std::array<float, 4> FirstReadUniform{};
        std::array<uint64_t, 2> FloatUniformReads{};
        std::array<std::array<uint8_t, 4>, 4> IntegerUniforms{};
        uint64_t VersionIndexGen = 0U;
        uint64_t LastVerifiedGlobalCert = 0U;
        uint32_t VersionIndexOrOffset = 0U;
        uint32_t ReadUniformOffset = 0U;
        uint32_t DefaultAttrOffset = 0U;
        uint32_t ActiveInputOffset = 0U;
        uint32_t ProgramOffset = 0U;
        uint32_t SwizzleOffset = 0U;
        uint32_t ProgramWordCount = 0U;
        uint32_t SwizzleWordCount = 0U;
        uint32_t EntryPoint = 0U;
        uint32_t PosPacked = 0U;
        uint16_t ReadUniformCount = 0U;
        uint16_t ReadUniformCapacity = 0U;
        uint16_t ActiveInputCount = 0U;
        uint16_t ActiveInputCapacity = 0U;
        uint32_t ProgramStoredCount = 0U;
        uint32_t ProgramStoredCapacity = 0U;
        uint32_t SwizzleStoredCount = 0U;
        uint32_t SwizzleStoredCapacity = 0U;
        uint16_t DefaultAttrMask = 0U;
        uint16_t ActiveRegMask = 0U;
        uint16_t VertexCount = 0U;
        uint16_t BoolMask = 0U;
        uint8_t FirstReadRow = 0xFFU;
        uint8_t VersionLoaderCount = 0U;
        uint8_t DefaultAttrCount = 0U;
        uint8_t DefaultAttrCapacity = 0U;
        bool VersionValid = false;
        bool HasContent = false;
        bool ProgramStored = false;
        bool SwizzlesStored = false;
        NdcBoundsResult Bounds{};
        std::array<VersionLoader, kMaxVersionLoaders> VersionLoaders{};
    };

    static constexpr size_t kProgMaskSets = 64U;
    struct ProgramReadMaskEntry {
        bool Valid = false;
        uint64_t ProgramIdentity = 0U;
        uint64_t SwizzleIdentity = 0U;
        uint32_t EntryPoint = 0U;
        uint32_t PosPacked = 0U;
        uint16_t BoolMask = 0U;
        uint16_t LiveInputMask = 0xFFFFU;
        std::array<uint64_t, 2> ReadMask{};
    };
    struct ProgramReadMaskSet {
        std::array<ProgramReadMaskEntry, 2> Ways{};
        uint8_t NextWay = 0U;
    };

    std::array<MemoEntry, kMemoEntries> mEntries{};
    std::array<uint64_t, kMemoEntries> mContentKeys{};
    MemoBucketIndex<kMemoEntries> mContentIndex{};
    std::array<uint64_t, kMemoEntries> mVersionKeys{};
    MemoBucketIndex<kMemoEntries> mVersionIndex{};
    std::array<ProgramReadMaskSet, kProgMaskSets> mProgramReadMasks{};
    size_t mNextSlot = 0U;
    std::vector<std::array<float, 4>> mReadUniformPool;
    std::vector<std::array<float, 4>> mActiveInputPool;
    std::vector<std::array<float, 4>> mDefaultAttrPool;
    std::vector<std::array<float, 4>> mPoolScratch;
    std::vector<uint32_t> mProgramWordPool;
    std::vector<uint32_t> mSwizzleWordPool;
    std::vector<uint32_t> mWordPoolScratch;
    size_t mReadUniformCompactLimit = 8192U;
    size_t mActiveInputCompactLimit = 16384U;
    size_t mDefaultAttrCompactLimit = 2048U;
    size_t mProgramWordCompactLimit = 4096U;
    size_t mSwizzleWordCompactLimit = 2048U;
    std::vector<std::array<float, 4>> mScratchActiveInputs;
    Sm3dlNativeGame::AdaptiveGlobalCertProbe mCertProbe;
    uint64_t mCertProbeFrame = ~uint64_t{0U};
    MemoStats mStats{};
};

// Tracks incremental decoded PICA draw state across consecutive draws and
// forwards SetNextDrawDecodedState(&state) to the submission queue if and only
// if the current draw was validly decoded and remained unmodified.
template <typename StateT>
class DecodedStateTracker {
  public:
    void Reset() noexcept {
        mCurrentValid = false;
        mCurrentPartial = false;
        mCacheValid = false;
        mCachedGroupsMask = 0U;
        mPageIds = {};
    }

    void BeginDraw() noexcept {
        mCurrentValid = false;
        mCurrentPartial = false;
    }

    void InvalidateCurrentDraw() noexcept {
        mCurrentValid = false;
        mCurrentPartial = false;
    }

    void InvalidateAll() noexcept {
        mCurrentValid = false;
        mCurrentPartial = false;
        mCacheValid = false;
        mCachedGroupsMask = 0U;
    }

    [[nodiscard]] bool CurrentValid() const noexcept { return mCurrentValid; }
    [[nodiscard]] bool HasPartialDecode() const noexcept { return mCurrentPartial && !mCurrentValid; }
    [[nodiscard]] bool CacheValid() const noexcept { return mCacheValid; }
    [[nodiscard]] StateT& State() noexcept { return mState; }
    [[nodiscard]] const StateT& State() const noexcept { return mState; }

    [[nodiscard]] static constexpr uint8_t ComputeDirtyGroups(
        bool cacheValid,
        const std::array<uint64_t, 8>& prev,
        const std::array<uint64_t, 8>& cur) noexcept {
        if (!cacheValid) {
            return kDirtyAll;
        }
        uint8_t dirtyGroups = 0U;
        if (((cur[0] ^ prev[0]) | (cur[1] ^ prev[1])) != 0U) {
            dirtyGroups |= kDirtyViewportScissor;
        }
        if (cur[2] != prev[2]) {
            dirtyGroups |= kDirtyTextures;
        }
        if (cur[3] != prev[3]) {
            dirtyGroups |= kDirtyFramebufferOutput;
        }
        if (cur[4] != prev[4]) {
            dirtyGroups |= kDirtyVertexInput;
        } else if (cur[5] != prev[5]) {
            dirtyGroups |= kDirtyVertexPage17;
        }
        if (cur[6] != prev[6]) {
            dirtyGroups |= kDirtyTopology;
        }
        if (cur[7] != prev[7]) {
            dirtyGroups |= kDirtyShaderInterface;
        }
        return dirtyGroups;
    }

    template <typename PagedRegsT, typename DecodeFullFn, typename DecodePartialFn>
    bool EnsureGroupsDecoded(uint8_t requiredGroups,
                             const PagedRegsT* pagedRegisters,
                             bool indexed,
                             DecodeFullFn&& decodeFull,
                             DecodePartialFn&& decodePartial) {
        if (mCurrentValid) {
            return true;
        }
        if (pagedRegisters != nullptr) {
            const uint64_t slabId = pagedRegisters->ImmutableSlabId();
            if (slabId != 0U) {
                const uint64_t slabBase = slabId << 16U;
                const auto pageId = [&](size_t page) noexcept -> uint64_t {
                    const uint16_t slot = pagedRegisters->PageSlot(page);
                    return slot == 0U ? 0U : (slabBase | uint64_t{slot});
                };
                const std::array<uint64_t, 8> curPages{
                    pageId(2U), pageId(3U), pageId(4U), pageId(8U),
                    pageId(16U), pageId(17U), pageId(18U), pageId(21U)};
                uint8_t dirtyGroups =
                    ComputeDirtyGroups(mCachedGroupsMask != 0U, mPageIds, curPages);
                // Any group not yet cached in mState must be treated as dirty.
                dirtyGroups |= static_cast<uint8_t>(kDirtyAll & ~mCachedGroupsMask);
                if ((dirtyGroups & kDirtyVertexPage16) != 0U) {
                    dirtyGroups |= kDirtyVertexInput;
                }
                const uint8_t toDecode = static_cast<uint8_t>(dirtyGroups & requiredGroups);
                if (toDecode != 0U) {
                    if (!decodePartial(toDecode, mState)) {
                        mCacheValid = false;
                        mCachedGroupsMask = 0U;
                        mCurrentValid = false;
                        mCurrentPartial = false;
                        return false;
                    }
                    if ((toDecode & kDirtyViewportScissor) != 0U) {
                        mPageIds[0] = curPages[0];
                        mPageIds[1] = curPages[1];
                    }
                    if ((toDecode & kDirtyTextures) != 0U) {
                        mPageIds[2] = curPages[2];
                    }
                    if ((toDecode & kDirtyFramebufferOutput) != 0U) {
                        mPageIds[3] = curPages[3];
                    }
                    if ((toDecode & kDirtyVertexPage16) != 0U) {
                        mPageIds[4] = curPages[4];
                    }
                    if ((toDecode & kDirtyVertexPage17) != 0U) {
                        mPageIds[5] = curPages[5];
                    }
                    if ((toDecode & kDirtyTopology) != 0U) {
                        mPageIds[6] = curPages[6];
                    }
                    if ((toDecode & kDirtyShaderInterface) != 0U) {
                        mPageIds[7] = curPages[7];
                    }
                    mCachedGroupsMask |= toDecode;
                } else {
                    mState.VertexInput.Indexed = indexed;
                }
                const bool allFresh =
                    (mCachedGroupsMask == kDirtyAll) &&
                    (ComputeDirtyGroups(true, mPageIds, curPages) == 0U);
                mCacheValid = (mCachedGroupsMask == kDirtyAll);
                mCurrentValid = allFresh;
                mCurrentPartial = !allFresh;
                return true;
            }
        }
        mCacheValid = false;
        mCachedGroupsMask = 0U;
        mCurrentPartial = false;
        mCurrentValid = decodeFull(mState);
        return mCurrentValid;
    }

    template <typename PagedRegsT, typename DecodeFullFn, typename DecodePartialFn>
    bool EnsureDecoded(const PagedRegsT* pagedRegisters,
                       bool indexed,
                       DecodeFullFn&& decodeFull,
                       DecodePartialFn&& decodePartial) {
        return EnsureGroupsDecoded(kDirtyAll, pagedRegisters, indexed,
                                   std::forward<DecodeFullFn>(decodeFull),
                                   std::forward<DecodePartialFn>(decodePartial));
    }

    template <typename QueueT>
    void CancelDraw(QueueT& queue) noexcept {
        mCurrentValid = false;
        mCurrentPartial = false;
        queue.SetNextDrawDecodedState(nullptr);
    }

    template <typename QueueT>
    void ApplyForNextSubmit(QueueT& queue) noexcept {
        if (mCurrentValid) {
            queue.SetNextDrawDecodedState(&mState);
            mCurrentValid = false;
            mCurrentPartial = false;
        } else {
            mCurrentPartial = false;
            queue.SetNextDrawDecodedState(nullptr);
        }
    }

  private:
    StateT mState{};
    std::array<uint64_t, 8> mPageIds{};
    uint8_t mCachedGroupsMask = 0U;
    bool mCacheValid = false;
    bool mCurrentValid = false;
    bool mCurrentPartial = false;
};

} // namespace CtrWidescreenMeasureDetail

#if !defined(CTR_WIDESCREEN_FILTER_DETAIL_ONLY)

static_assert(static_cast<uint8_t>(Sm3dlPicaVertexFormat::SignedByte) ==
              CtrWidescreenMeasureDetail::kVertexFmtSignedByte);
static_assert(static_cast<uint8_t>(Sm3dlPicaVertexFormat::UnsignedByte) ==
              CtrWidescreenMeasureDetail::kVertexFmtUnsignedByte);
static_assert(static_cast<uint8_t>(Sm3dlPicaVertexFormat::SignedShort) ==
              CtrWidescreenMeasureDetail::kVertexFmtSignedShort);
static_assert(static_cast<uint8_t>(Sm3dlPicaVertexFormat::Float) ==
              CtrWidescreenMeasureDetail::kVertexFmtFloat);
static_assert(CtrWidescreenMeasureDetail::kDirtyViewportScissor ==
              Sm3dlPicaDrawStateDirtyGroup::kViewportScissor);
static_assert(CtrWidescreenMeasureDetail::kDirtyTextures ==
              Sm3dlPicaDrawStateDirtyGroup::kTextures);
static_assert(CtrWidescreenMeasureDetail::kDirtyFramebufferOutput ==
              Sm3dlPicaDrawStateDirtyGroup::kFramebufferOutput);
static_assert(CtrWidescreenMeasureDetail::kDirtyVertexPage16 ==
              Sm3dlPicaDrawStateDirtyGroup::kVertexPage16);
static_assert(CtrWidescreenMeasureDetail::kDirtyVertexPage17 ==
              Sm3dlPicaDrawStateDirtyGroup::kVertexPage17);
static_assert(CtrWidescreenMeasureDetail::kDirtyVertexInput ==
              Sm3dlPicaDrawStateDirtyGroup::kVertexInput);
static_assert(CtrWidescreenMeasureDetail::kDirtyTopology ==
              Sm3dlPicaDrawStateDirtyGroup::kTopology);
static_assert(CtrWidescreenMeasureDetail::kDirtyShaderInterface ==
              Sm3dlPicaDrawStateDirtyGroup::kShaderInterface);
static_assert(CtrWidescreenMeasureDetail::kDirtyAll ==
              Sm3dlPicaDrawStateDirtyGroup::kAll);

struct CtrWidescreenFilterStats {
    uint64_t UpperPerspectiveDraws = 0;
    uint64_t UpperOrthoStretchedDraws = 0;
    uint64_t UpperOrthoLeftDraws = 0;
    uint64_t UpperOrthoRightDraws = 0;
    uint64_t UpperOrthoCenteredDraws = 0;
    uint64_t LowerSharedTargetDraws = 0;
    uint64_t UnknownProjectionDraws = 0;
    uint64_t ComposedLowerHudFrames = 0;
    uint64_t LiftedLowerHudDraws = 0;
    uint64_t DroppedLowerHudDraws = 0;
    uint64_t RelocatedUpperHudDraws = 0;
    uint64_t SuppressedUpperHudDraws = 0;
    uint64_t HiddenUpperHudDraws = 0;
    uint64_t DroppedRightEyeDraws = 0;
    uint64_t LiftedSubtitleDraws = 0;
    uint64_t TransformedUpperDialogDraws = 0;
};

class CtrWidescreenFilter final : public Sm3dlPicaPacketSink {
  public:
    CtrWidescreenFilter(Sm3dlNativePicaSubmissionQueue& queue,
                        const Sm3dlPicaPhysicalMemoryView& memory,
                        float wideFactor) noexcept
        : mQueue(queue), mMemory(memory), mWideFactor(wideFactor > 1.0F ? wideFactor : 1.0F) {
        mCurrentSubtitleMinTop.fill(kCtrUpperScreenHeight);
    }

    ~CtrWidescreenFilter() override = default;
    [[nodiscard]] float WidescreenFactor() const noexcept { return mWideFactor; }
    [[nodiscard]] const CtrWidescreenFilterStats& Stats() const noexcept { return mStats; }
    [[nodiscard]] const CtrWidescreenMeasureDetail::MemoStats& MeasureMemoStats() const noexcept {
        return mMeasureMemo.Stats();
    }

    void SetLowerHudRegions(const CtrTitleProfile::LowerHudRegion* regions, size_t count,
                            uint32_t minLowerDraws = 0U) noexcept {
        mLowerHudRegionCount = 0U;
        if (regions != nullptr) {
            for (size_t i = 0U; i < count && mLowerHudRegionCount < CtrTitleProfile::kMaxLowerHudRegions; ++i) {
                if (regions[i].Valid()) {
                    mLowerHudRegions[mLowerHudRegionCount++] = regions[i];
                }
            }
        }
        mLowerHudMinLowerDraws = minLowerDraws;
    }

    void SetLowerDrawProbes(const CtrTitleProfile::LowerDrawProbe* probes, size_t count) noexcept {
        mLowerDrawProbeCount = 0U;
        if (probes != nullptr) {
            for (size_t i = 0U; i < count && mLowerDrawProbeCount < CtrTitleProfile::kMaxLowerDrawProbes; ++i) {
                if (probes[i].Valid()) {
                    mLowerDrawProbes[mLowerDrawProbeCount++] = probes[i];
                }
            }
        }
    }

    // The sprites the draw probes found in the last finished lower-screen
    // pass, in draw order. Safe to call from the host thread.
    [[nodiscard]] size_t LowerProbeQuads(std::span<CtrTitleProfile::LowerProbeQuad> out) const noexcept {
        const size_t count = std::min<size_t>(
            {mLastLowerProbeQuadCount.load(std::memory_order_relaxed), out.size(), mLastLowerProbeQuads.size()});
        for (size_t i = 0U; i < count; ++i) {
            out[i] = CtrTitleProfile::UnpackLowerProbeQuad(mLastLowerProbeQuads[i].load(std::memory_order_relaxed));
        }
        return count;
    }

    // Safe to call from the host thread every frame; latched on the guest
    // thread at each upper display transfer so a frame is never half-composed.
    void SetLowerHudComposeEnabled(bool enabled) noexcept {
        mLowerHudComposeEnabled.store(enabled, std::memory_order_relaxed);
    }

    // When true alongside LowerHudCompose, non-HUD lower-screen draws are
    // redirected into a dedicated colour target and transferred silently ahead
    // of the withheld upper transfer so native overlays (e.g. a live minimap
    // or map page) always sample up-to-date lower-screen contents without
    // clobbering the shared primary target.
    void SetPreserveLowerScreenDuringCompose(bool enabled) noexcept {
        mPreserveLowerScreenDuringCompose.store(enabled, std::memory_order_relaxed);
    }

    void SetUpperHudRegions(const CtrTitleProfile::UpperHudRegion* regions, size_t count) noexcept {
        mUpperHudRegionCount = 0U;
        if (regions != nullptr) {
            for (size_t i = 0U; i < count && mUpperHudRegionCount < CtrTitleProfile::kMaxUpperHudRegions; ++i) {
                if (regions[i].Valid()) {
                    mUpperHudRegions[mUpperHudRegionCount++] = regions[i];
                }
            }
        }
    }

    void SetUpperDrawProbes(const CtrTitleProfile::UpperDrawProbe* probes, size_t count) noexcept {
        mUpperDrawProbeCount = 0U;
        if (probes != nullptr) {
            for (size_t i = 0U; i < count && mUpperDrawProbeCount < CtrTitleProfile::kMaxUpperDrawProbes; ++i) {
                if (probes[i].Valid()) {
                    mUpperDrawProbes[mUpperDrawProbeCount++] = probes[i];
                }
            }
        }
    }

    void SetLowerPopupTransform(const CtrTitleProfile::LowerPopupTransform& transform) noexcept {
        mLowerPopupTransform = transform;
    }

    void SetLowerPopupTransformSuppressed(bool suppressed) noexcept {
        mLowerPopupTransformSuppressed.store(suppressed, std::memory_order_relaxed);
    }

    void SetLowerHudRequiresUpper3dScene(bool required) noexcept {
        mLowerHudRequiresUpper3dScene = required;
    }

    void SetUpperDimModalScale(float scale) noexcept {
        mUpperDimModalScale = (scale > 0.1F && scale < 0.999F) ? scale : 0.0F;
    }

    struct LowerPopupBounds {
        bool Active = false;
        float SrcLeft = 0.0F;
        float SrcTop = 0.0F;
        float SrcRight = 0.0F;
        float SrcBottom = 0.0F;
        float DstLeft = 0.0F;
        float DstTop = 0.0F;
        float DstRight = 0.0F;
        float DstBottom = 0.0F;
    };

    [[nodiscard]] LowerPopupBounds LastLowerPopupBounds() const noexcept {
        const uint64_t packedSrc = mLastLowerPopupSrcPacked.load(std::memory_order_acquire);
        if ((packedSrc >> 60U) == 0U) {
            return {};
        }
        const uint64_t packedDst = mLastLowerPopupDstPacked.load(std::memory_order_relaxed);
        const auto src = CtrTitleProfile::UnpackLowerProbeQuad(packedSrc);
        const auto dst = CtrTitleProfile::UnpackLowerProbeQuad(packedDst);
        return {true, src.Left, src.Top, src.Right, src.Bottom, dst.Left, dst.Top, dst.Right, dst.Bottom};
    }

    void SetUpperHudRelocateEnabled(bool enabled) noexcept {
        mUpperHudRelocateEnabled.store(enabled, std::memory_order_relaxed);
    }

    void SetUpperDialogTransform(const CtrTitleProfile::UpperDialogTransform& transform) noexcept {
        mUpperDialogTransform = transform;
    }

    void SetUpperModalPanelTransform(
        const CtrTitleProfile::UpperModalPanelTransform& transform) noexcept {
        mUpperModalPanelTransform = transform;
    }

    void SetActiveModalTab(uint8_t tab) noexcept {
        const uint8_t prev = mActiveModalTab.exchange(tab, std::memory_order_relaxed);
        if (prev != tab || tab >= 8U || !mUpperModalPanelTransform.Valid() ||
            (mUpperModalPanelTransform.ActiveTabMask & static_cast<uint8_t>(1U << tab)) == 0U) {
            mUpperModalPanelActive.store(false, std::memory_order_relaxed);
        }
    }

    [[nodiscard]] bool UpperModalPanelActive() const noexcept {
        return mUpperModalPanelActive.load(std::memory_order_relaxed);
    }

    // A centred confirmation box or the pause scrim is on the upper screen.
    [[nodiscard]] bool UpperCenterModalActive() const noexcept {
        return mUpperCenterModalActive.load(std::memory_order_relaxed) ||
               mUpperPauseDimActive.load(std::memory_order_relaxed);
    }

    void SetLowerSubtitleComposeEnabled(bool enabled) noexcept {
        mLowerSubtitleComposeExplicit.store(true, std::memory_order_relaxed);
        mLowerSubtitleComposeEnabled.store(enabled, std::memory_order_relaxed);
    }

    void SetHideHud(bool enabled) noexcept {
        mHideHud.store(enabled, std::memory_order_relaxed);
    }

    void SetHideUpperHudForModal(bool enabled) noexcept {
        mModalHideUpperHud.store(enabled, std::memory_order_relaxed);
    }

    [[nodiscard]] bool HideHud() const noexcept {
        return mHideHud.load(std::memory_order_relaxed);
    }

    void SetLowerAutoModeRules(const CtrTitleProfile::LowerScreenAutoModeRule* rules,
                               size_t count) noexcept {
        mLowerAutoModeRuleCount = 0U;
        if (rules != nullptr) {
            for (size_t i = 0U;
                 i < count && mLowerAutoModeRuleCount < CtrTitleProfile::kMaxLowerAutoModeRules;
                 ++i) {
                if (rules[i].Valid()) {
                    mLowerAutoModeRules[mLowerAutoModeRuleCount++] = rules[i];
                }
            }
        }
        mAutoModeEnterStreaks = {};
        mAutoModeExitStreaks = {};
        mCurrentAutoModeProbeHits = 0U;
        mCurrentSubtitleContentMask = 0U;
        mCurrentSubtitleMinTop.fill(kCtrUpperScreenHeight);
        mCurrentSubtitleMaxBottom.fill(0.0F);
        mCurrentSubtitleRawMaxBottom.fill(0.0F);
        mSubtitleLastRawBottomY.fill(0.0F);
        mActiveAutoModeIndex.store(-1, std::memory_order_relaxed);
        mLowerAutoModalPending.store(false, std::memory_order_relaxed);
        mSubtitleStripHasContent.store(false, std::memory_order_relaxed);
        mSubtitleStripTopY.store(0.0F, std::memory_order_relaxed);
        mSubtitleStripBottomY.store(0.0F, std::memory_order_relaxed);
    }

    void SetLowerQuickTapRules(const CtrTitleProfile::LowerQuickTapRule* rules,
                               size_t count) noexcept {
        mLowerQuickTapRuleCount = 0U;
        if (rules != nullptr) {
            for (size_t i = 0U;
                 i < count && mLowerQuickTapRuleCount < CtrTitleProfile::kMaxLowerQuickTapRules;
                 ++i) {
                if (rules[i].Valid()) {
                    mLowerQuickTapRules[mLowerQuickTapRuleCount++] = rules[i];
                }
            }
        }
        mQuickTapEnterStreaks = {};
        mQuickTapExitStreaks = {};
        mCurrentQuickTapProbeHits = 0U;
        mActiveQuickTapIndex.store(-1, std::memory_order_relaxed);
    }

    void SetHudScale(float scale) noexcept {
        mHudScale.store(ClampCtrHudScale(scale), std::memory_order_relaxed);
    }

    // Records the most recent active lower-screen touch coordinate (320x240)
    // so shrunken lower-screen popups can scale around the exact clicked anchor
    // point and keep directional callout tails aligned in all four directions.
    void SetLastLowerTouch(bool pressed, float x, float y) noexcept {
        if (!pressed) {
            return;
        }
        const uint32_t qx = static_cast<uint32_t>(std::clamp(std::lround(x * 4.0F), 0L, 1280L));
        const uint32_t qy = static_cast<uint32_t>(std::clamp(std::lround(y * 4.0F), 0L, 960L));
        const uint64_t packed = (1ULL << 63U) | (static_cast<uint64_t>(qx) << 16U) | static_cast<uint64_t>(qy);
        mLastLowerTouchPacked.store(packed, std::memory_order_relaxed);
    }

    [[nodiscard]] float HudScale() const noexcept {
        return mHudScale.load(std::memory_order_relaxed);
    }

    void SetFilterSkipsRightEye(bool enabled) noexcept {
        mFilterSkipsRightEye.store(enabled, std::memory_order_relaxed);
    }

    [[nodiscard]] bool UpperBottomDialogActive() const noexcept {
        return mUpperBottomDialogActive.load(std::memory_order_relaxed);
    }

    [[nodiscard]] bool UpperTopDialogActive() const noexcept {
        return mUpperTopDialogActive.load(std::memory_order_relaxed);
    }

    [[nodiscard]] uint32_t LastLowerNonBackdropDraws() const noexcept {
        return mLastLowerNonBackdropDraws.load(std::memory_order_relaxed);
    }

    [[nodiscard]] uint8_t LastMatchedLowerHudMask() const noexcept {
        return mLastMatchedLowerHudMask.load(std::memory_order_relaxed);
    }

    [[nodiscard]] int ActiveAutoModeIndex() const noexcept {
        return mActiveAutoModeIndex.load(std::memory_order_relaxed);
    }

    [[nodiscard]] int ActiveQuickTapIndex() const noexcept {
        return mActiveQuickTapIndex.load(std::memory_order_relaxed);
    }

    [[nodiscard]] bool LowerSubtitleStripActive() const noexcept {
        return ActiveSubtitleStripRule() != nullptr;
    }

    [[nodiscard]] bool LowerSubtitleHasContent() const noexcept {
        return mSubtitleStripHasContent.load(std::memory_order_relaxed);
    }

    [[nodiscard]] float LowerSubtitleTopY() const noexcept {
        return mSubtitleStripTopY.load(std::memory_order_relaxed);
    }

    [[nodiscard]] float LowerSubtitleBottomY() const noexcept {
        return mSubtitleStripBottomY.load(std::memory_order_relaxed);
    }

    [[nodiscard]] bool LowerAutoModalPending() const noexcept {
        return mLowerAutoModalPending.load(std::memory_order_relaxed);
    }

    [[nodiscard]] bool LowerHudPresent() const noexcept {
        return mLastLowerHudPresenceMask.load(std::memory_order_relaxed) != 0U;
    }

    void SetDebugLog(bool enabled) noexcept { mDebugLog = enabled; }

    // Clears transient per-frame and calibration state (e.g. on savestate load)
    // while keeping configured widescreen factor, LowerHudRegions,
    // UpperHudRegions, auto-mode rules, and HideHud intact.
    void Reset() noexcept {
        if (mHeldFillActive) {
            mQueue.DiscardHeldColorFill();
            mHeldFillActive = false;
        }
        mWithheldUpperTransfer.reset();
        mComposedColorPhys = 0U;
        mComposingLowerPass = false;
        mComposedLowerScratchDrawn = false;
        mEmittedSubtitleScrimThisPass = false;
        mSubtitleScrimFade = 0.0F;
        mSkippingRightEye = false;
        mRightEyeSkipInputAddr = 0U;
        mUpperWideOverlaySeenThisPass = false;
        mUpperBottomDialogSeenThisPass = false;
        mUpperTopDialogSeenThisPass = false;
        mUpperModalPanelSeenThisPass = false;
        mUpperModalSuppressGracePasses = 0U;
        mUpperDimScrimSeenThisPass = false;
        mUpperPauseMenuSeenThisPass = false;
        mUpperCenterModalSeenThisPass = false;
        mUpperBandDialogSeenThisPass = false;
        mUpperBandDialogActive.store(false, std::memory_order_relaxed);
        mUpperDialogTransformHeldThisPass = false;
        mUpperDialogTransformHeldLastPass = false;
        mUpperBottomDialogGracePasses = 0U;
        mUpperTopDialogGracePasses = 0U;
        mCurrentUpperProbeMask = 0U;
        mLastUpperProbeMask = 0U;
        mCurrentLowerPopupActive = false;
        mPrevLowerPopupActive = false;
        mLastLowerPopupSrcPacked.store(0U, std::memory_order_relaxed);
        mLastLowerPopupDstPacked.store(0U, std::memory_order_relaxed);
        mLowerHudAbsentFrames.store(255U, std::memory_order_relaxed);
        mLowerMenuShown.store(false, std::memory_order_relaxed);
        mUpperWideOverlayActive.store(false, std::memory_order_relaxed);
        mUpperBottomDialogActive.store(false, std::memory_order_relaxed);
        mUpperTopDialogActive.store(false, std::memory_order_relaxed);
        mUpperModalPanelActive.store(false, std::memory_order_relaxed);
        mUpperPauseDimActive.store(false, std::memory_order_relaxed);
        mUpperPauseDimStreak = 0U;
        mUpperCenterModalActive.store(false, std::memory_order_relaxed);
        mCurrentUpper3dProjectionCount = 0U;
        mPrevUpper3dProjectionCount = 0U;
        mCurrentUpperUiOverlapMask = 0U;
        mPrevUpperUiOverlapMask = 0U;
        mComposedUpperUiOverlapMask = 0U;
        mComposedUpperUiSustainedMask = 0U;
        mLastLowerTouchPacked.store(0U, std::memory_order_relaxed);
        mUpperTransfersThisFrame = 0U;
        mUpperTransfersPerFrame = 0U;
        mLowerBaseCornerX = 0;
        mLowerBaseCornerY = 0;
        mLastUpperColorPhys.reset();
        mLowerPassColorPhys.reset();
        mSawLowerPassToSameTarget = false;
        mCurrentLowerTexturedDraws = 0U;
        mCurrentLowerNonBackdropDraws = 0U;
        mCurrentLowerMatchedHudMask = 0U;
        mCurrentLowerProbeQuadCount = 0U;
        mLastLowerProbeQuadCount.store(0U, std::memory_order_relaxed);
        mCurrentLowerHudPresenceMask = 0U;
        mCurrentAutoModeProbeHits = 0U;
        mCurrentQuickTapProbeHits = 0U;
        mCurrentSubtitleContentMask = 0U;
        mCurrentSubtitleMinTop.fill(kCtrUpperScreenHeight);
        mCurrentSubtitleMaxBottom.fill(0.0F);
        mCurrentSubtitleRawMaxBottom.fill(0.0F);
        mSubtitleLastRawBottomY.fill(0.0F);
        mLastLowerTexturedDraws.store(0U, std::memory_order_relaxed);
        mLastLowerNonBackdropDraws.store(0U, std::memory_order_relaxed);
        mLastMatchedLowerHudMask.store(0U, std::memory_order_relaxed);
        mLastLowerHudPresenceMask.store(0U, std::memory_order_relaxed);
        mAutoModeEnterStreaks = {};
        mAutoModeExitStreaks = {};
        mQuickTapEnterStreaks = {};
        mQuickTapExitStreaks = {};
        mActiveAutoModeIndex.store(-1, std::memory_order_relaxed);
        mLowerAutoModalPending.store(false, std::memory_order_relaxed);
        mActiveQuickTapIndex.store(-1, std::memory_order_relaxed);
        mSubtitleStripHasContent.store(false, std::memory_order_relaxed);
        mSubtitleStripTopY.store(0.0F, std::memory_order_relaxed);
        mSubtitleStripBottomY.store(0.0F, std::memory_order_relaxed);
        mLowerHasContent.store(false, std::memory_order_relaxed);
        mSawNonEmptyLowerTransfer.store(false, std::memory_order_relaxed);
        mSawUpper3dSceneDraw.store(false, std::memory_order_relaxed);
        mUpper3dSceneActive.store(false, std::memory_order_relaxed);
        mCurrentUpper3dSceneSeen = false;
        mUpper3dSceneGracePasses = 0U;
        mEmptyLowerTransferStreak.store(0U, std::memory_order_relaxed);
        {
            std::lock_guard guard(mHudTagMutex);
            mPendingHudTags.clear();
        }
        mStagedHudViewportTag.reset();
        mSubmittedDrawOrdinal = 0U;
        mHudTagEpoch.fetch_add(1U, std::memory_order_release);
        mDecodedTracker.Reset();
        mMeasureMemo.Clear();
        mMemoFrameCounter = 0U;
    }

    // Like Reset(), but preserves frame-cadence calibration across in-session
    // savestate loads so lifted HUD composition resumes on frame 1 without a
    // 1-frame uncomposed flash.
    void ResetForStateLoad() noexcept {
        const uint32_t prevUpperTransfersPerFrame = mUpperTransfersPerFrame;
        const bool prevSameTarget = mSawLowerPassToSameTarget;
        const uint32_t prevLowerDraws = mLastLowerTexturedDraws.load(std::memory_order_relaxed);
        const uint8_t prevMatchedHud = mLastMatchedLowerHudMask.load(std::memory_order_relaxed);
        Reset();
        mUpperTransfersPerFrame = prevUpperTransfersPerFrame;
        mSawLowerPassToSameTarget = prevSameTarget;
        mLastLowerTexturedDraws.store(prevLowerDraws, std::memory_order_relaxed);
        mLastMatchedLowerHudMask.store(prevMatchedHud, std::memory_order_relaxed);
    }

    [[nodiscard]] uint64_t HudTagEpoch() const noexcept {
        return mHudTagEpoch.load(std::memory_order_acquire);
    }
    void TakeHudViewportTags(std::deque<CtrHudViewportTag>& out) {
        std::lock_guard guard(mHudTagMutex);
        while (!mPendingHudTags.empty()) {
            out.push_back(mPendingHudTags.front());
            mPendingHudTags.pop_front();
        }
    }

    // True once the title has drawn visible content onto the lower screen in
    // the most recently transferred lower-screen frame.
    [[nodiscard]] bool LowerScreenHasContent() const noexcept {
        return mLowerHasContent.load(std::memory_order_relaxed);
    }
    // Consecutive lower-screen transfers that had zero textured draws (used to
    // detect cleanly when File Select transitions into gameplay / cutscenes).
    [[nodiscard]] uint32_t EmptyLowerTransferStreak() const noexcept {
        return mEmptyLowerTransferStreak.load(std::memory_order_relaxed);
    }
    [[nodiscard]] bool SawNonEmptyLowerTransfer() const noexcept {
        return mSawNonEmptyLowerTransfer.load(std::memory_order_relaxed);
    }
    [[nodiscard]] bool SawUpper3dSceneDraw() const noexcept {
        return mSawUpper3dSceneDraw.load(std::memory_order_relaxed);
    }
    [[nodiscard]] bool Upper3dSceneActive() const noexcept {
        return mUpper3dSceneActive.load(std::memory_order_relaxed);
    }
    // Number of textured draws submitted to the lower screen before the most
    // recent lower-screen display transfer (used to distinguish a minimal
    // title prompt from a full interactive menu such as File Select).
    [[nodiscard]] uint32_t LastLowerTexturedDraws() const noexcept {
        return mLastLowerTexturedDraws.load(std::memory_order_relaxed);
    }

    bool SubmitHardwareRegisterWrite(const Sm3dlPicaHardwareRegisterWrite& write,
                                     std::string* error = nullptr) override {
        return mQueue.SubmitHardwareRegisterWrite(write, error);
    }

    bool ShouldDropDrawEarly(const std::array<uint32_t, 0x300>& registers) noexcept override {
        if (!mSkippingRightEye) {
            return false;
        }
        const bool skipRightEye =
            mWithheldUpperTransfer.has_value() ||
            (mFilterSkipsRightEye.load(std::memory_order_relaxed) &&
             mUpperTransfersThisFrame == 1U && mUpperTransfersPerFrame >= 2U);
        if (!skipRightEye) {
            return false;
        }
        const uint32_t fbDims = registers[0x11EU];
        const uint32_t fbW = fbDims & 0x7FFU;
        const uint32_t fbH = ((fbDims >> 12U) & 0x3FFU) + 1U;
        const float vpHeight = Float24(registers[0x043U]) * 2.0F;
        const bool isLowerDraw = (fbW == 240U && fbH == 320U) ||
                                 (fbW == 240U && fbH == 400U && vpHeight > 0.0F && vpHeight <= 322.0F);
        if (isLowerDraw) {
            return false;
        }
        if (mHeldFillActive) {
            mQueue.DiscardHeldColorFill();
            mHeldFillActive = false;
        }
        ++mStats.DroppedRightEyeDraws;
        return true;
    }

    bool SubmitDrawPacket(const Sm3dlPicaDrawPacket& packet,
                          std::string* error = nullptr) override {
        mStagedHudViewportTag.reset();
        mDecodedTracker.BeginDraw();
        packet.Registers.CopyTo(mScratchRegisters);
        packet.VertexShader.FloatUniforms.CopyTo(mScratchFloatUniforms);
        if (!PrepareDraw(mScratchRegisters, packet.VertexShader, mScratchFloatUniforms,
                         packet.DefaultAttributes, packet.Indexed, &packet.Registers, error)) {
            mStagedHudViewportTag.reset();
            mDecodedTracker.CancelDraw(mQueue);
            return true;
        }
        if (mDecodedTracker.HasPartialDecode()) {
            (void)EnsureScratchDecoded(mScratchRegisters, packet.Indexed, &packet.Registers);
        }
        return ForwardDrawToQueue(
            [&](std::string* innerError) { return mQueue.SubmitDrawPacket(packet, innerError); }, error);
    }

    bool SubmitDrawPacketSource(const Sm3dlPicaDrawPacketSource& source,
                                std::string* error = nullptr) override {
        mStagedHudViewportTag.reset();
        mDecodedTracker.BeginDraw();
        if (source.Registers != nullptr && source.VertexShader != nullptr &&
            source.VertexFloatUniforms != nullptr && source.DefaultAttributes != nullptr) {
            if (!PrepareDraw(*source.Registers, *source.VertexShader, *source.VertexFloatUniforms,
                             *source.DefaultAttributes, source.Indexed, source.PagedRegisters, error)) {
                mStagedHudViewportTag.reset();
                mDecodedTracker.CancelDraw(mQueue);
                return true;
            }
            if (mDecodedTracker.HasPartialDecode()) {
                (void)EnsureScratchDecoded(*source.Registers, source.Indexed, source.PagedRegisters);
            }
        }
        return ForwardDrawToQueue(
            [&](std::string* innerError) { return mQueue.SubmitDrawPacketSource(source, innerError); }, error);
    }

    bool SubmitLazyDrawPacketSource(const Sm3dlPicaLazyDrawSource& lazy,
                                    std::string* error = nullptr) override {
        mStagedHudViewportTag.reset();
        mDecodedTracker.BeginDraw();
        if (lazy.Registers != nullptr && lazy.VertexShader != nullptr &&
            lazy.VertexFloatUniforms != nullptr && lazy.DefaultAttributes != nullptr) {
            if (!PrepareDraw(*lazy.Registers, *lazy.VertexShader, *lazy.VertexFloatUniforms,
                             *lazy.DefaultAttributes, lazy.Indexed, lazy.PagedRegisters, error)) {
                mStagedHudViewportTag.reset();
                mDecodedTracker.CancelDraw(mQueue);
                return true;
            }
            if (mDecodedTracker.HasPartialDecode()) {
                (void)EnsureScratchDecoded(*lazy.Registers, lazy.Indexed, lazy.PagedRegisters);
            }
        }
        return ForwardDrawToQueue(
            [&](std::string* innerError) {
                return mQueue.SubmitDrawPacketSource(lazy.MaterializeSource(), innerError);
            },
            error);
    }

    bool SubmitInterruptAfterGpuWork(Sm3dlPicaInterruptId interrupt,
                                     std::string* error = nullptr) override {
        return mQueue.SubmitInterruptAfterGpuWork(interrupt, error);
    }

    bool SubmitDisplayTransfer(const Sm3dlPicaDisplayTransfer& transfer, bool* deferredToGpu,
                               std::string* error = nullptr,
                               bool* cpuCopySuppressed = nullptr) override {
        if (transfer.TextureCopyBytes != 0U) {
            return mQueue.SubmitDisplayTransfer(transfer, deferredToGpu, error, cpuCopySuppressed);
        }
        const uint32_t outHeight = transfer.OutputSize >> 16U;
        const bool isUpperTransfer = (outHeight == static_cast<uint32_t>(kCtrUpperScreenWidth));
        const bool isLowerTransfer = (outHeight > 0U && outHeight <= static_cast<uint32_t>(kCtrLowerScreenWidth));

        if (mDebugLog && mDebugDumpThisPass) {
            std::fprintf(stderr,
                         "SM3DL_LOWER_HUD_DEBUG xfer in=0x%08x out=0x%08x size=%ux%u flags=0x%08x "
                         "up_idx=%u/%u en=%d same=%d last_draws=%u\n",
                         transfer.InputAddress, transfer.OutputAddress,
                         transfer.OutputSize & 0xFFFFU, outHeight, transfer.Flags,
                         mUpperTransfersThisFrame, mUpperTransfersPerFrame,
                         mLowerHudComposeEnabled.load(std::memory_order_relaxed) ? 1 : 0,
                         mSawLowerPassToSameTarget ? 1 : 0,
                         mLastLowerTexturedDraws.load(std::memory_order_relaxed));
        }

        if (isUpperTransfer) {
            const bool skipRightEyeTransfer =
                mSkippingRightEye &&
                (mWithheldUpperTransfer.has_value() ||
                 (mFilterSkipsRightEye.load(std::memory_order_relaxed) &&
                  mUpperTransfersThisFrame == 1U && mUpperTransfersPerFrame >= 2U));
            if (skipRightEyeTransfer) {
                // Suppress redundant right-eye transfer while keeping any
                // withheld left-eye buffer intact for lower HUD composition.
                if (mHeldFillActive) {
                    mQueue.DiscardHeldColorFill();
                    mHeldFillActive = false;
                }
                ++mUpperTransfersThisFrame;
                mUpperWideOverlaySeenThisPass = false;
                if (mUpperTransfersThisFrame >= mUpperTransfersPerFrame) {
                    mSkippingRightEye = false;
                    mRightEyeSkipInputAddr = 0U;
                }
                if (deferredToGpu != nullptr) *deferredToGpu = false;
                if (cpuCopySuppressed != nullptr) *cpuCopySuppressed = true;
                return true;
            }
            if (mHeldFillActive) {
                ReleaseWithheldUpperTransfer(error);
                mQueue.RestoreHeldColorFill();
                mHeldFillActive = false;
            } else if (mWithheldUpperTransfer.has_value()) {
                ReleaseWithheldUpperTransfer(error);
            }
            mComposingLowerPass = false;
            mComposedLowerScratchDrawn = false;
            mSkippingRightEye = false;
            mRightEyeSkipInputAddr = 0U;
            ++mUpperTransfersThisFrame;
            mLastUpperColorPhys = mMemory.TranslateGuest(transfer.InputAddress, 1U);
            const bool isFirstUpperPass = (mUpperTransfersThisFrame == 1U);
            if (isFirstUpperPass) {
                ++mMemoFrameCounter;
                mPrevUpper3dProjections = mCurrentUpper3dProjections;
                mPrevUpper3dProjectionCount = mCurrentUpper3dProjectionCount;
                mCurrentUpper3dProjectionCount = 0U;
                mComposedUpperUiOverlapMask = mCurrentUpperUiOverlapMask;
                mComposedUpperUiSustainedMask =
                    static_cast<uint8_t>(mCurrentUpperUiOverlapMask & mPrevUpperUiOverlapMask);
                mPrevUpperUiOverlapMask = mCurrentUpperUiOverlapMask;
                mCurrentUpperUiOverlapMask = 0U;
                mUpperBottomDialogActive.store(mUpperBottomDialogSeenThisPass,
                                               std::memory_order_relaxed);
                if (mUpperBottomDialogSeenThisPass && !mUpperDialogTransformHeldThisPass) {
                    mUpperBottomDialogGracePasses = 6U;
                } else if (mUpperDialogTransformHeldThisPass) {
                    mUpperBottomDialogGracePasses = 0U;
                } else if (mUpperBottomDialogGracePasses > 0U) {
                    --mUpperBottomDialogGracePasses;
                }
                mUpperBottomDialogSeenThisPass = false;
                mUpperTopDialogActive.store(mUpperTopDialogSeenThisPass,
                                            std::memory_order_relaxed);
                if (mUpperTopDialogSeenThisPass && !mUpperDialogTransformHeldThisPass) {
                    mUpperTopDialogGracePasses = 6U;
                } else if (mUpperDialogTransformHeldThisPass) {
                    mUpperTopDialogGracePasses = 0U;
                } else if (mUpperTopDialogGracePasses > 0U) {
                    --mUpperTopDialogGracePasses;
                }
                mUpperTopDialogSeenThisPass = false;
                mUpperModalPanelActive.store(mUpperModalPanelSeenThisPass,
                                             std::memory_order_relaxed);
                mUpperModalPanelSeenThisPass = false;
                const uint8_t activeTab = mActiveModalTab.load(std::memory_order_relaxed);
                const bool inModalPanelTab =
                    mUpperModalPanelTransform.Valid() && activeTab < 8U &&
                    (mUpperModalPanelTransform.ActiveTabMask & static_cast<uint8_t>(1U << activeTab)) != 0U;
                if (inModalPanelTab) {
                    mUpperModalSuppressGracePasses = mUpperModalPanelTransform.SuppressExitGracePasses;
                } else if (mUpperModalSuppressGracePasses > 0U) {
                    --mUpperModalSuppressGracePasses;
                }
                // A box as wide as the screen along its bottom or top is a
                // dialogue, also over a blended full-screen quad (a title
                // may draw one behind every dialogue): not the pause scrim.
                const bool pauseDimNow =
                    mUpperDimScrimSeenThisPass && mUpperPauseMenuSeenThisPass &&
                    !mUpperBandDialogSeenThisPass;
                mUpperPauseDimActive.store(pauseDimNow, std::memory_order_relaxed);
                mUpperPauseDimStreak = pauseDimNow
                    ? static_cast<uint8_t>(std::min<unsigned>(mUpperPauseDimStreak + 1U, 255U))
                    : 0U;
                mUpperBandDialogActive.store(mUpperBandDialogSeenThisPass, std::memory_order_relaxed);
                mUpperBandDialogSeenThisPass = false;
                mUpperDialogTransformHeldLastPass = mUpperDialogTransformHeldThisPass;
                mUpperDialogTransformHeldThisPass = false;
                mLastUpperProbeMask = mCurrentUpperProbeMask;
                mCurrentUpperProbeMask = 0U;
                mUpperWideOverlayActive.store(mUpperWideOverlaySeenThisPass,
                                              std::memory_order_relaxed);
                mUpperCenterModalActive.store(mUpperCenterModalSeenThisPass,
                                              std::memory_order_relaxed);
                mUpperDimScrimSeenThisPass = false;
                mUpperPauseMenuSeenThisPass = false;
                mUpperCenterModalSeenThisPass = false;
            }
            mUpperWideOverlaySeenThisPass = false;
            const bool hudComposeReady =
                mLowerHudComposeEnabled.load(std::memory_order_relaxed) &&
                mUpperPauseDimStreak < 2U &&
                mLowerHudRegionCount > 0U &&
                (!mLowerHudRequiresUpper3dScene || mCurrentUpper3dSceneSeen) &&
                (mLowerHudMinLowerDraws == 0U ||
                 mLastLowerTexturedDraws.load(std::memory_order_relaxed) >= mLowerHudMinLowerDraws);
            const bool subtitleComposeAllowed =
                mLowerSubtitleComposeExplicit.load(std::memory_order_relaxed)
                    ? mLowerSubtitleComposeEnabled.load(std::memory_order_relaxed)
                    : (mLowerHudRegionCount == 0U ||
                       mLowerHudComposeEnabled.load(std::memory_order_relaxed));
            const bool subtitleComposeReady =
                (ActiveSubtitleStripRule() != nullptr) && subtitleComposeAllowed;
            const bool wantCompose =
                isFirstUpperPass &&
                mUpperTransfersPerFrame > 0U &&
                (hudComposeReady || subtitleComposeReady) &&
                mSawLowerPassToSameTarget &&
                mLastUpperColorPhys.has_value();
            if (wantCompose) {
                mWithheldUpperTransfer = transfer;
                mComposedColorPhys = *mLastUpperColorPhys;
                mEmittedSubtitleScrimThisPass = false;
                mSkippingRightEye = (mUpperTransfersPerFrame >= 2U);
                if (deferredToGpu != nullptr) *deferredToGpu = false;
                if (cpuCopySuppressed != nullptr) *cpuCopySuppressed = true;
                return true;
            }
            if (!mQueue.SubmitDisplayTransfer(transfer, deferredToGpu, error, cpuCopySuppressed)) {
                return false;
            }
            if (isFirstUpperPass && mFilterSkipsRightEye.load(std::memory_order_relaxed) &&
                mUpperTransfersPerFrame >= 2U) {
                mSkippingRightEye = true;
                mRightEyeSkipInputAddr = transfer.InputAddress;
            }
            return true;
        }

        if (isLowerTransfer) {
            if (mUpperTransfersThisFrame > 0U) {
                mUpperTransfersPerFrame = mUpperTransfersThisFrame;
                mUpperTransfersThisFrame = 0U;
            }
            mSkippingRightEye = false;
            mRightEyeSkipInputAddr = 0U;
            mUpperWideOverlaySeenThisPass = false;
            mUpperBottomDialogSeenThisPass = false;
            mUpperTopDialogSeenThisPass = false;
            mUpperModalPanelSeenThisPass = false;
            mUpperDimScrimSeenThisPass = false;
            mUpperPauseMenuSeenThisPass = false;
            mUpperCenterModalSeenThisPass = false;
            if (mCurrentUpper3dSceneSeen) {
                mUpper3dSceneGracePasses = 16U;
            } else if (mUpper3dSceneGracePasses > 0U) {
                --mUpper3dSceneGracePasses;
            }
            mUpper3dSceneActive.store(mCurrentUpper3dSceneSeen, std::memory_order_relaxed);
            mCurrentUpper3dSceneSeen = false;
            const uint32_t draws = mCurrentLowerTexturedDraws;
            const uint32_t nonBackdropDraws = mCurrentLowerNonBackdropDraws;
            const uint8_t matchedHudMask = mCurrentLowerMatchedHudMask;
            const uint8_t presenceHudMask = mCurrentLowerHudPresenceMask;
            const uint8_t autoProbeHits = mCurrentAutoModeProbeHits;
            const uint8_t quickTapProbeHits = mCurrentQuickTapProbeHits;
            const uint8_t subtitleContentMask = mCurrentSubtitleContentMask;
            const auto subtitleMinTop = mCurrentSubtitleMinTop;
            const auto subtitleMaxBottom = mCurrentSubtitleMaxBottom;
            if (mDebugLog && mDebugDumpThisPass) {
                std::fprintf(stderr, "SM3DL_LOWER_HUD_DEBUG transfer frame=%llu draws=%u non_bg=%u hud_mask=0x%02x composed=%d lifted=%llu dropped=%llu color_phys=0x%08x upper_phys=0x%08x\n",
                             static_cast<unsigned long long>(mLowerTransferCount),
                             draws, nonBackdropDraws, static_cast<unsigned>(matchedHudMask),
                             mWithheldUpperTransfer.has_value() ? 1 : 0,
                             static_cast<unsigned long long>(mStats.LiftedLowerHudDraws),
                             static_cast<unsigned long long>(mStats.DroppedLowerHudDraws),
                             mLowerPassColorPhys.value_or(0U),
                             mLastUpperColorPhys.value_or(0U));
                mDebugDumpThisPass = false;
            }
            ++mLowerTransferCount;
            if (mDebugLog && mDebugDumpsRemaining > 0U &&
                (mLowerTransferCount == 20U || (mLowerTransferCount % 120U) == 0U)) {
                mDebugDumpThisPass = true;
                --mDebugDumpsRemaining;
            }
            mLastLowerTexturedDraws.store(draws, std::memory_order_relaxed);
            mLastLowerNonBackdropDraws.store(nonBackdropDraws, std::memory_order_relaxed);
            mLastMatchedLowerHudMask.store(matchedHudMask, std::memory_order_relaxed);
            mLastLowerHudPresenceMask.store(presenceHudMask, std::memory_order_relaxed);
            if (presenceHudMask != 0U) {
                mLowerHudAbsentFrames.store(0U, std::memory_order_relaxed);
            } else {
                const uint8_t curAbsent = mLowerHudAbsentFrames.load(std::memory_order_relaxed);
                if (curAbsent < 255U) {
                    mLowerHudAbsentFrames.store(static_cast<uint8_t>(curAbsent + 1U),
                                                std::memory_order_relaxed);
                }
            }
            mPrevLowerPopupActive = mCurrentLowerPopupActive;
            if (mCurrentLowerPopupActive) {
                mPrevLowerPopupSrcLeft = mCurrentLowerPopupSrcLeft;
                mPrevLowerPopupSrcTop = mCurrentLowerPopupSrcTop;
                mPrevLowerPopupSrcRight = mCurrentLowerPopupSrcRight;
                mPrevLowerPopupSrcBottom = mCurrentLowerPopupSrcBottom;
                mPrevLowerPopupDstLeft = mCurrentLowerPopupDstLeft;
                mPrevLowerPopupDstTop = mCurrentLowerPopupDstTop;
                mPrevLowerPopupDstRight = mCurrentLowerPopupDstRight;
                mPrevLowerPopupDstBottom = mCurrentLowerPopupDstBottom;
                const uint64_t packedDst = CtrTitleProfile::PackLowerProbeQuad(
                    {1U, mCurrentLowerPopupDstLeft, mCurrentLowerPopupDstTop,
                     mCurrentLowerPopupDstRight, mCurrentLowerPopupDstBottom});
                const uint64_t packedSrc = CtrTitleProfile::PackLowerProbeQuad(
                    {1U, mCurrentLowerPopupSrcLeft, mCurrentLowerPopupSrcTop,
                     mCurrentLowerPopupSrcRight, mCurrentLowerPopupSrcBottom});
                mLastLowerPopupDstPacked.store(packedDst, std::memory_order_relaxed);
                mLastLowerPopupSrcPacked.store(packedSrc, std::memory_order_release);
            } else {
                mLastLowerPopupSrcPacked.store(0U, std::memory_order_release);
            }
            mCurrentLowerPopupActive = false;
            for (uint8_t i = 0U; i < mCurrentLowerProbeQuadCount; ++i) {
                mLastLowerProbeQuads[i].store(mCurrentLowerProbeQuads[i], std::memory_order_relaxed);
            }
            mLastLowerProbeQuadCount.store(mCurrentLowerProbeQuadCount, std::memory_order_relaxed);
            mCurrentLowerProbeQuadCount = 0U;
            UpdateLowerClassifiers(draws, presenceHudMask, autoProbeHits, quickTapProbeHits);
            {
                const int activeAuto = mActiveAutoModeIndex.load(std::memory_order_relaxed);
                const bool subtitleActiveNow =
                    activeAuto >= 0 && activeAuto < static_cast<int>(mLowerAutoModeRuleCount) &&
                    mLowerAutoModeRules[static_cast<size_t>(activeAuto)].Action ==
                        LowerScreenAutoAction::SubtitleStrip &&
                    mLowerAutoModeRules[static_cast<size_t>(activeAuto)].SubtitleSpec.Valid();
                const bool subtitleHasContent =
                    subtitleActiveNow &&
                    ((subtitleContentMask & static_cast<uint8_t>(1U << activeAuto)) != 0U);
                mSubtitleStripHasContent.store(subtitleHasContent, std::memory_order_relaxed);
                if (subtitleHasContent) {
                    mSubtitleScrimFade = std::min(1.0F, mSubtitleScrimFade + 0.14F);
                    const float topY = std::clamp(subtitleMinTop[static_cast<size_t>(activeAuto)],
                                                  0.0F, kCtrUpperScreenHeight);
                    const float botY = std::clamp(subtitleMaxBottom[static_cast<size_t>(activeAuto)],
                                                  0.0F, kCtrUpperScreenHeight);
                    mSubtitleStripTopY.store(topY, std::memory_order_relaxed);
                    mSubtitleStripBottomY.store(botY, std::memory_order_relaxed);
                    mSubtitleLastRawBottomY[static_cast<size_t>(activeAuto)] =
                        mCurrentSubtitleRawMaxBottom[static_cast<size_t>(activeAuto)];
                } else {
                    mSubtitleScrimFade = 0.0F;
                    mSubtitleStripTopY.store(0.0F, std::memory_order_relaxed);
                    mSubtitleStripBottomY.store(0.0F, std::memory_order_relaxed);
                    if (activeAuto >= 0 && activeAuto < static_cast<int>(mLowerAutoModeRuleCount)) {
                        mSubtitleLastRawBottomY[static_cast<size_t>(activeAuto)] = 0.0F;
                    }
                }
            }
            const bool hasContent = draws > 0U;
            mLowerHasContent.store(hasContent, std::memory_order_relaxed);
            if (hasContent) {
                mSawNonEmptyLowerTransfer.store(true, std::memory_order_relaxed);
                mEmptyLowerTransferStreak.store(0U, std::memory_order_relaxed);
            } else {
                const uint32_t prev = mEmptyLowerTransferStreak.load(std::memory_order_relaxed);
                mEmptyLowerTransferStreak.store(prev < 10000U ? prev + 1U : prev,
                                                std::memory_order_relaxed);
            }
            if (mLowerPassColorPhys.has_value() && mLastUpperColorPhys.has_value() &&
                *mLowerPassColorPhys == *mLastUpperColorPhys) {
                mSawLowerPassToSameTarget = true;
            }
            mCurrentLowerTexturedDraws = 0U;
            mCurrentLowerNonBackdropDraws = 0U;
            mCurrentLowerMatchedHudMask = 0U;
            mCurrentLowerHudPresenceMask = 0U;
            mCurrentAutoModeProbeHits = 0U;
            mCurrentQuickTapProbeHits = 0U;
            mCurrentSubtitleContentMask = 0U;
            mCurrentSubtitleMinTop.fill(kCtrUpperScreenHeight);
            mCurrentSubtitleMaxBottom.fill(0.0F);
            mCurrentSubtitleRawMaxBottom.fill(0.0F);
            mLowerPassColorPhys.reset();

            if (mHeldFillActive) {
                if (mWithheldUpperTransfer.has_value()) {
                    mQueue.DiscardHeldColorFill();
                    mComposingLowerPass = true;
                } else {
                    mQueue.RestoreHeldColorFill();
                }
                mHeldFillActive = false;
            }
            if (mWithheldUpperTransfer.has_value()) {
                if (mComposedLowerScratchDrawn) {
                    mComposedLowerScratchDrawn = false;
                    const auto guestInputPhys = mMemory.TranslateGuest(transfer.InputAddress, 1U);
                    const uint32_t inputOffset =
                        (guestInputPhys.has_value() && *guestInputPhys >= mComposedColorPhys)
                            ? (*guestInputPhys - mComposedColorPhys)
                            : 0U;
                    mQueue.SetNextDisplayTransferSilent();
                    mQueue.SetNextDisplayTransferInputPhysical(
                        kComposedLowerScratchColorPhys + inputOffset);
                    bool ignoredLowerDeferred = false;
                    bool ignoredLowerSuppressed = false;
                    (void)mQueue.SubmitDisplayTransfer(transfer, &ignoredLowerDeferred, error,
                                                       &ignoredLowerSuppressed);
                }
                const Sm3dlPicaDisplayTransfer upper = *mWithheldUpperTransfer;
                mWithheldUpperTransfer.reset();
                mComposingLowerPass = false;
                mEmittedSubtitleScrimThisPass = false;
                ++mStats.ComposedLowerHudFrames;
                return mQueue.SubmitDisplayTransfer(upper, deferredToGpu, error, cpuCopySuppressed);
            }
            mComposingLowerPass = false;
            mComposedLowerScratchDrawn = false;
            mEmittedSubtitleScrimThisPass = false;
        }
        return mQueue.SubmitDisplayTransfer(transfer, deferredToGpu, error, cpuCopySuppressed);
    }

    bool SubmitMemoryFill(const Sm3dlPicaMemoryFillCommand& command, bool* deferredToGpu,
                          std::string* error = nullptr) override {
        const bool holdForRightEyeSkip =
            mSkippingRightEye &&
            mFilterSkipsRightEye.load(std::memory_order_relaxed) &&
            mUpperTransfersThisFrame == 1U && mUpperTransfersPerFrame >= 2U &&
            mRightEyeSkipInputAddr != 0U;
        if (!mHeldFillActive) {
            if (mWithheldUpperTransfer.has_value()) {
                mQueue.HoldNextColorFill(mWithheldUpperTransfer->InputAddress);
            } else if (holdForRightEyeSkip) {
                mQueue.HoldNextColorFill(mRightEyeSkipInputAddr);
            }
        }
        bool deferred = false;
        const bool submitted = mQueue.SubmitMemoryFill(command, &deferred, error);
        if (deferredToGpu != nullptr) *deferredToGpu = deferred;
        if (!mHeldFillActive && (mWithheldUpperTransfer.has_value() || holdForRightEyeSkip) &&
            mQueue.HasHeldColorFill()) {
            mHeldFillActive = true;
        }
        return submitted;
    }

    void BeginCommandListBatch() override {
        mMeasureMemo.BeginBatch();
        mQueue.BeginCommandListBatch();
    }
    void EndCommandListBatch() override { mQueue.EndCommandListBatch(); }

  private:
    struct CachedProjection {
        uint64_t ProgramIdentity = 0;
        uint64_t SwizzleIdentity = 0;
        uint32_t ProgramWordCount = 0;
        uint32_t SwizzleWordCount = 0;
        uint8_t PositionReg = 0;
        CtrProjectionRows Rows{};
    };

    using PositionRegInfo = CtrWidescreenMeasureDetail::PositionRegInfo;

    static inline float Float24(uint32_t raw) noexcept {
        const uint32_t body = raw & 0x7FFFFFU;
        if (body == 0U) return 0.0F;
        const uint32_t sign = (raw & 0x800000U) << 8U;
        return std::bit_cast<float>(sign | ((body << 7U) + 0x20000000U));
    }

    static inline bool IsFiniteBits(const float& v) noexcept {
        return CtrWidescreenMeasureDetail::IsFiniteBits(v);
    }

    static PositionRegInfo FindPositionOutput(const std::array<uint32_t, 0x300>& registers) noexcept {
        PositionRegInfo result;
        uint32_t mask = registers[0x2BDU] & 0xFFFFU;
        unsigned mapIndex = 0U;
        while (mask != 0U && mapIndex < 7U) {
            const unsigned reg = static_cast<unsigned>(std::countr_zero(mask));
            mask &= mask - 1U;
            const uint32_t map = registers[0x050U + mapIndex++];
            if ((map & 0x1F1F1F1FU) == 0x03020100U) {
                result.Register = static_cast<uint8_t>(reg);
                result.Found = true;
                return result;
            }
            bool any = false;
            for (unsigned c = 0U; c < 4U; ++c) {
                const uint32_t semantic = (map >> (c * 8U)) & 0x1FU;
                if (semantic < 4U) {
                    result.Component[semantic] = static_cast<uint8_t>(c);
                    any = true;
                }
            }
            if (any) {
                result.Register = static_cast<uint8_t>(reg);
                result.Found = true;
                return result;
            }
        }
        return result;
    }

    static uint64_t HashWords(const uint32_t* words, size_t count) noexcept {
        uint64_t h = 1469598103934665603ULL;
        for (size_t i = 0U; i < count; ++i) {
            h ^= words[i];
            h *= 1099511628211ULL;
        }
        return h | 1ULL;
    }

    const CtrProjectionRows& LookupProjectionRows(const Sm3dlPicaShaderState& shader,
                                                  uint8_t positionReg) {
        const size_t progCount = std::min<size_t>(shader.ProgramWordCount, shader.Program.size());
        const size_t swizCount = std::min<size_t>(shader.SwizzleWordCount, shader.Swizzles.size());
        uint64_t progId = shader.Program.MutationIdentity();
        if (progId == 0U) progId = HashWords(shader.Program.data(), progCount);
        uint64_t swizId = shader.Swizzles.MutationIdentity();
        if (swizId == 0U) swizId = HashWords(shader.Swizzles.data(), swizCount);
        const auto matches = [&](const CachedProjection& entry) noexcept {
            return entry.ProgramIdentity == progId && entry.SwizzleIdentity == swizId &&
                   entry.ProgramWordCount == shader.ProgramWordCount &&
                   entry.SwizzleWordCount == shader.SwizzleWordCount &&
                   entry.PositionReg == positionReg;
        };
        if (mLastProjectionIndex < mProjectionCache.size() &&
            matches(mProjectionCache[mLastProjectionIndex])) {
            return mProjectionCache[mLastProjectionIndex].Rows;
        }
        for (size_t i = 0U; i < mProjectionCache.size(); ++i) {
            if (i == mLastProjectionIndex) continue;
            if (matches(mProjectionCache[i])) {
                mLastProjectionIndex = i;
                return mProjectionCache[i].Rows;
            }
        }
        CachedProjection entry;
        entry.ProgramIdentity = progId;
        entry.SwizzleIdentity = swizId;
        entry.ProgramWordCount = static_cast<uint32_t>(shader.ProgramWordCount);
        entry.SwizzleWordCount = static_cast<uint32_t>(shader.SwizzleWordCount);
        entry.PositionReg = positionReg;
        entry.Rows = FindCtrProjectionRows(
            std::span<const uint32_t>(shader.Program.data(), progCount),
            std::span<const uint32_t>(shader.Swizzles.data(), swizCount),
            positionReg);
        if (mProjectionCache.size() < 64U) {
            mLastProjectionIndex = mProjectionCache.size();
            mProjectionCache.push_back(entry);
            return mProjectionCache.back().Rows;
        }
        const size_t slot = mProjectionCacheNext;
        mProjectionCacheNext = (mProjectionCacheNext + 1U) & 63U;
        mProjectionCache[slot] = entry;
        mLastProjectionIndex = slot;
        return mProjectionCache[slot].Rows;
    }

    void ReleaseWithheldUpperTransfer(std::string* error) {
        if (!mWithheldUpperTransfer.has_value()) return;
        const Sm3dlPicaDisplayTransfer transfer = *mWithheldUpperTransfer;
        mWithheldUpperTransfer.reset();
        mQueue.SetNextDisplayTransferSilent();
        bool ignoredDeferred = false;
        bool ignoredSuppressed = false;
        (void)mQueue.SubmitDisplayTransfer(transfer, &ignoredDeferred, error, &ignoredSuppressed);
    }

    bool EnsureScratchDecoded(const std::array<uint32_t, 0x300>& registers,
                              bool indexed,
                              const Sm3dlPicaRegisterFile* pagedRegisters) {
        return mDecodedTracker.EnsureDecoded(
            pagedRegisters, indexed,
            [&](Sm3dlPicaDecodedDrawState& state) {
                return DecodeSm3dlPicaDrawState(registers, indexed, state, nullptr);
            },
            [&](uint8_t dirtyGroups, Sm3dlPicaDecodedDrawState& state) {
                return DecodeSm3dlPicaDrawStatePartial(registers, indexed, dirtyGroups, state,
                                                       nullptr);
            });
    }

    bool EnsureScratchGroupsDecoded(uint8_t requiredGroups,
                                    const std::array<uint32_t, 0x300>& registers,
                                    bool indexed,
                                    const Sm3dlPicaRegisterFile* pagedRegisters) {
        return mDecodedTracker.EnsureGroupsDecoded(
            requiredGroups, pagedRegisters, indexed,
            [&](Sm3dlPicaDecodedDrawState& state) {
                return DecodeSm3dlPicaDrawState(registers, indexed, state, nullptr);
            },
            [&](uint8_t dirtyGroups, Sm3dlPicaDecodedDrawState& state) {
                return DecodeSm3dlPicaDrawStatePartial(registers, indexed, dirtyGroups, state,
                                                       nullptr);
            });
    }

    // Measures clip-space NDC bounds [outMinX, outMaxX] and [outMinY, outMaxY]
    // for a draw (decoding only vertex input + shader interface groups so
    // dropped lower-screen draws skip fragment/texture/viewport/scissor decode).
    bool MeasureDrawNdcBounds(const std::array<uint32_t, 0x300>& registers,
                              const Sm3dlPicaShaderState& shader,
                              const std::array<std::array<float, 4>, 96>& floatUniforms,
                              const std::array<std::array<float, 4>, 16>& defaultAttrs,
                              bool indexed,
                              const Sm3dlPicaRegisterFile* pagedRegisters,
                              const PositionRegInfo& posInfo,
                              float& outMinX, float& outMaxX,
                              float& outMinY, float& outMaxY,
                              bool* outConstantW = nullptr) {
        const uint32_t rawVertexCount = registers[0x228U];
        if (rawVertexCount == 0U ||
            rawVertexCount > CtrWidescreenMeasureDetail::kMaxMeasuredVertices) {
            return false;
        }
        constexpr uint8_t kMeasureGroups =
            CtrWidescreenMeasureDetail::kDirtyVertexInput |
            CtrWidescreenMeasureDetail::kDirtyShaderInterface;
        if (!EnsureScratchGroupsDecoded(kMeasureGroups, registers, indexed, pagedRegisters)) {
            return false;
        }
        const auto& state = mDecodedTracker.State();
        const uint32_t vertexCount = state.VertexInput.VertexCount;
        if (vertexCount == 0U || vertexCount > CtrWidescreenMeasureDetail::kMaxMeasuredVertices) {
            return false;
        }

        CtrWidescreenMeasureDetail::ShaderProgramView shaderView{};
        shaderView.Program = std::span<const uint32_t>(
            shader.Program.data(),
            std::min<size_t>(shader.ProgramWordCount, shader.Program.size()));
        shaderView.Swizzles = std::span<const uint32_t>(
            shader.Swizzles.data(),
            std::min<size_t>(shader.SwizzleWordCount, shader.Swizzles.size()));
        shaderView.ProgramIdentity = shader.Program.MutationIdentity();
        shaderView.SwizzleIdentity = shader.Swizzles.MutationIdentity();
        shaderView.FloatUniforms = &floatUniforms;
        shaderView.IntegerUniforms = &shader.IntegerUniforms;
        shaderView.BooleanUniforms = &shader.BooleanUniforms;

        const auto bounds = mMeasureMemo.Measure(
            registers, state, mMemory, shaderView, defaultAttrs, posInfo, mMemoFrameCounter);
        if (!bounds.Valid) {
            return false;
        }
        outMinX = bounds.MinX;
        outMaxX = bounds.MaxX;
        outMinY = bounds.MinY;
        outMaxY = bounds.MaxY;
        if (outConstantW != nullptr) {
            *outConstantW = bounds.ConstantW;
        }
        return true;
    }

    // The NDC position of each vertex of a small draw, in draw order.
    bool MeasureDrawNdcPoints(const std::array<uint32_t, 0x300>& registers,
                              const Sm3dlPicaShaderState& shader,
                              const std::array<std::array<float, 4>, 96>& floatUniforms,
                              const std::array<std::array<float, 4>, 16>& defaultAttrs,
                              bool indexed,
                              const Sm3dlPicaRegisterFile* pagedRegisters,
                              const PositionRegInfo& posInfo,
                              std::vector<std::array<float, 2>>& points) {
        points.clear();
        constexpr uint8_t kMeasureGroups =
            CtrWidescreenMeasureDetail::kDirtyVertexInput |
            CtrWidescreenMeasureDetail::kDirtyShaderInterface;
        if (!EnsureScratchGroupsDecoded(kMeasureGroups, registers, indexed, pagedRegisters)) {
            return false;
        }
        const auto& state = mDecodedTracker.State();
        CtrWidescreenMeasureDetail::ShaderProgramView shaderView{};
        shaderView.Program = std::span<const uint32_t>(
            shader.Program.data(),
            std::min<size_t>(shader.ProgramWordCount, shader.Program.size()));
        shaderView.Swizzles = std::span<const uint32_t>(
            shader.Swizzles.data(),
            std::min<size_t>(shader.SwizzleWordCount, shader.Swizzles.size()));
        shaderView.ProgramIdentity = shader.Program.MutationIdentity();
        shaderView.SwizzleIdentity = shader.Swizzles.MutationIdentity();
        shaderView.FloatUniforms = &floatUniforms;
        shaderView.IntegerUniforms = &shader.IntegerUniforms;
        shaderView.BooleanUniforms = &shader.BooleanUniforms;
        return CtrWidescreenMeasureDetail::MeasureNdcPointsUncached(
            state, mMemory, shaderView, defaultAttrs, posInfo, points);
    }

    void PushLowerProbeQuad(uint8_t probe, float left, float top, float right, float bottom) noexcept {
        if (mCurrentLowerProbeQuadCount >= mCurrentLowerProbeQuads.size()) {
            return;
        }
        const uint64_t packed = CtrTitleProfile::PackLowerProbeQuad({probe, left, top, right, bottom});
        for (uint8_t i = 0U; i < mCurrentLowerProbeQuadCount; ++i) {
            if (mCurrentLowerProbeQuads[i] == packed) {
                return;
            }
        }
        mCurrentLowerProbeQuads[mCurrentLowerProbeQuadCount++] = packed;
    }

    // Notes the sprites of a measured, textured lower-screen draw that a
    // draw probe asks for. [left..right, top..bottom] are the draw's bounds
    // in lower-screen pixels.
    void RecordLowerDrawProbes(const std::array<uint32_t, 0x300>& registers,
                               const Sm3dlPicaShaderState& shader,
                               const std::array<std::array<float, 4>, 96>& floatUniforms,
                               const std::array<std::array<float, 4>, 16>& defaultAttrs,
                               bool indexed,
                               const Sm3dlPicaRegisterFile* pagedRegisters,
                               const PositionRegInfo& posInfo,
                               float left, float top, float right, float bottom,
                               float vpHalfW, float vpHalfH, int32_t vpCornerX, int32_t vpCornerY) {
        const uint32_t tex0Dim = registers[0x082U];
        const uint32_t tex0W = (tex0Dim >> 16U) & 0x7FFU;
        const uint32_t tex0H = tex0Dim & 0x7FFU;
        const uint32_t vertexCount = mDecodedTracker.State().VertexInput.VertexCount;
        constexpr uint32_t kSpriteVertices = CtrTitleProfile::kLowerProbeSpriteVertices;
        if (vertexCount < kSpriteVertices || (vertexCount % kSpriteVertices) != 0U) {
            return;
        }
        const uint32_t sprites = vertexCount / kSpriteVertices;
        bool pointsTried = false;
        bool pointsOk = false;
        for (uint8_t i = 0U; i < mLowerDrawProbeCount; ++i) {
            const auto& probe = mLowerDrawProbes[i];
            if (!probe.AcceptsTexture(tex0W, tex0H)) {
                continue;
            }
            if (sprites == 1U) {
                if (probe.AcceptsSize(right - left, bottom - top)) {
                    PushLowerProbeQuad(i, left, top, right, bottom);
                }
                continue;
            }
            if (sprites > CtrTitleProfile::kMaxLowerProbeQuads || (right - left) < probe.MinWidth ||
                (bottom - top) < probe.MinHeight) {
                continue;
            }
            if (!pointsTried) {
                pointsTried = true;
                pointsOk = MeasureDrawNdcPoints(registers, shader, floatUniforms, defaultAttrs, indexed,
                                                pagedRegisters, posInfo, mLowerProbePoints);
                if (pointsOk) {
                    for (auto& point : mLowerProbePoints) {
                        const float ndcX = point[0];
                        const float ndcY = point[1];
                        point[0] = kCtrLowerScreenWidth -
                                   (static_cast<float>(vpCornerY - mLowerBaseCornerY) + (ndcY + 1.0F) * vpHalfH);
                        point[1] = kCtrLowerScreenHeight -
                                   (static_cast<float>(vpCornerX - mLowerBaseCornerX) + (ndcX + 1.0F) * vpHalfW);
                    }
                }
            }
            if (!pointsOk) {
                continue;
            }
            for (uint32_t sprite = 0U; sprite < sprites; ++sprite) {
                const auto quad = CtrTitleProfile::LowerProbeSpriteBounds(mLowerProbePoints, sprite);
                if (probe.AcceptsSize(quad.Right - quad.Left, quad.Bottom - quad.Top)) {
                    PushLowerProbeQuad(i, quad.Left, quad.Top, quad.Right, quad.Bottom);
                }
            }
        }
    }

    // Measures presented screen bounds [outLeft, outRight] in 0..400 and
    // [outTop, outBottom] in 0..240 upper-screen pixels for a 2D draw.
    bool MeasureOrthoScreenBounds(const std::array<uint32_t, 0x300>& registers,
                                  const Sm3dlPicaShaderState& shader,
                                  const std::array<std::array<float, 4>, 96>& floatUniforms,
                                  const std::array<std::array<float, 4>, 16>& defaultAttrs,
                                  bool indexed,
                                  const Sm3dlPicaRegisterFile* pagedRegisters,
                                  const PositionRegInfo& posInfo,
                                  float& outLeft, float& outRight,
                                  float& outTop, float& outBottom,
                                  bool* outConstantW = nullptr) {
        float minX = 0.0F, maxX = 0.0F, minY = 0.0F, maxY = 0.0F;
        if (!MeasureDrawNdcBounds(registers, shader, floatUniforms, defaultAttrs, indexed,
                                  pagedRegisters, posInfo, minX, maxX, minY, maxY, outConstantW)) {
            return false;
        }
        outLeft = (1.0F - maxY) * 200.0F;
        outRight = (1.0F - minY) * 200.0F;
        outTop = (1.0F - maxX) * 120.0F;
        outBottom = (1.0F - minX) * 120.0F;
        return true;
    }

    // Returns true if the draw should be forwarded to mQueue, false if dropped.
    bool PrepareDraw(const std::array<uint32_t, 0x300>& registers,
                     const Sm3dlPicaShaderState& shader,
                     const std::array<std::array<float, 4>, 96>& floatUniforms,
                     const std::array<std::array<float, 4>, 16>& defaultAttrs,
                     bool indexed,
                     const Sm3dlPicaRegisterFile* pagedRegisters,
                     std::string* error) {
        const uint32_t fbDims = registers[0x11EU];
        const uint32_t fbW = fbDims & 0x7FFU;
        const uint32_t fbH = ((fbDims >> 12U) & 0x3FFU) + 1U;
        const float vpHalfW = Float24(registers[0x041U]);
        const float vpHalfH = Float24(registers[0x043U]);
        const float vpHeight = vpHalfH * 2.0F;
        const int32_t vpCornerX = static_cast<int32_t>(registers[0x068U] & 0x3FFU);
        const int32_t vpCornerY = static_cast<int32_t>((registers[0x068U] >> 16U) & 0x3FFU);
        const uint32_t colorPhys = (registers[0x11DU] & 0x0FFFFFFFU) * 8U;

        // Track lower-screen draws whether into a dedicated 240x320 target or
        // a shared 240x400 target (viewport height <= 322).
        const bool isLowerDraw = (fbW == 240U && fbH == 320U) ||
                                 (fbW == 240U && fbH == 400U && vpHeight > 0.0F && vpHeight <= 322.0F);
        if (isLowerDraw) {
            if (mHeldFillActive && !mWithheldUpperTransfer.has_value()) {
                mQueue.RestoreHeldColorFill();
                mHeldFillActive = false;
            }
            const bool textured = (registers[0x080U] & 0x7U) != 0U;
            if (textured) {
                ++mCurrentLowerTexturedDraws;
            }
            mLowerPassColorPhys = colorPhys;
            if (vpHalfW >= 118.0F && vpHalfW <= 122.0F && vpHalfH >= 158.0F && vpHalfH <= 162.0F) {
                mLowerBaseCornerX = vpCornerX;
                mLowerBaseCornerY = vpCornerY;
            }

            const bool composingThisDraw =
                mWithheldUpperTransfer.has_value() && colorPhys == mComposedColorPhys;
            if (composingThisDraw && mHeldFillActive) {
                if (mPreserveLowerScreenDuringCompose.load(std::memory_order_relaxed) &&
                    ActiveSubtitleStripRule() == nullptr) {
                    mQueue.RedirectHeldColorFill(kComposedLowerScratchColorPhys);
                    mComposedLowerScratchDrawn = true;
                } else {
                    mQueue.DiscardHeldColorFill();
                }
                mHeldFillActive = false;
                mComposingLowerPass = true;
            }

            const bool needMeasure = composingThisDraw || textured || (mDebugLog && mDebugDumpThisPass);
            if (needMeasure) {
                const PositionRegInfo posInfo = FindPositionOutput(registers);
                float minX = 0.0F, maxX = 0.0F, minY = 0.0F, maxY = 0.0F;
                const bool measured = posInfo.Found &&
                                      MeasureDrawNdcBounds(registers, shader, floatUniforms, defaultAttrs,
                                                           indexed, pagedRegisters, posInfo,
                                                           minX, maxX, minY, maxY);
                float left = 0.0F, right = 0.0F, top = 0.0F, bottom = 0.0F;
                if (measured) {
                    top = kCtrLowerScreenHeight -
                          (static_cast<float>(vpCornerX - mLowerBaseCornerX) + (maxX + 1.0F) * vpHalfW);
                    bottom = kCtrLowerScreenHeight -
                             (static_cast<float>(vpCornerX - mLowerBaseCornerX) + (minX + 1.0F) * vpHalfW);
                    left = kCtrLowerScreenWidth -
                           (static_cast<float>(vpCornerY - mLowerBaseCornerY) + (maxY + 1.0F) * vpHalfH);
                    right = kCtrLowerScreenWidth -
                            (static_cast<float>(vpCornerY - mLowerBaseCornerY) + (minY + 1.0F) * vpHalfH);
                }
                const float drawW = right - left;
                const float drawH = bottom - top;

                if (textured && measured && mLowerDrawProbeCount > 0U) {
                    RecordLowerDrawProbes(registers, shader, floatUniforms, defaultAttrs, indexed,
                                          pagedRegisters, posInfo, left, top, right, bottom,
                                          vpHalfW, vpHalfH, vpCornerX, vpCornerY);
                }

                if (textured) {
                    if (!measured) {
                        ++mCurrentLowerNonBackdropDraws;
                    } else if (drawW > 0.0F && drawH > 0.0F) {
                        const bool isFullscreenBackdrop =
                            (left <= 4.0F && right >= 316.0F && top <= 4.0F && bottom >= 236.0F);
                        if (!isFullscreenBackdrop) {
                            ++mCurrentLowerNonBackdropDraws;
                        }
                        if (mLowerAutoModeRuleCount > 0U || mLowerQuickTapRuleCount > 0U) {
                            const uint32_t tex0Dim = registers[0x082U];
                            const uint16_t tex0W = static_cast<uint16_t>((tex0Dim >> 16U) & 0x7FFU);
                            const uint16_t tex0H = static_cast<uint16_t>(tex0Dim & 0x7FFU);
                            constexpr float kProbeTol = 2.5F;
                            for (uint8_t i = 0U; i < mLowerAutoModeRuleCount; ++i) {
                                const uint8_t bit = static_cast<uint8_t>(1U << i);
                                const auto& rule = mLowerAutoModeRules[i];
                                if (!isFullscreenBackdrop &&
                                    rule.Action == LowerScreenAutoAction::SubtitleStrip &&
                                    rule.SubtitleSpec.Valid()) {
                                    const auto& sub = rule.SubtitleSpec;
                                    const bool subTexOk =
                                        (sub.RequiredTextureWidth == 0U || tex0W == sub.RequiredTextureWidth) &&
                                        (sub.RequiredTextureHeight == 0U || tex0H == sub.RequiredTextureHeight);
                                    if (subTexOk &&
                                        left >= sub.SrcLeft - kProbeTol && right <= sub.SrcRight + kProbeTol &&
                                        top >= sub.SrcTop - kProbeTol && bottom <= sub.SrcBottom + kProbeTol &&
                                        drawW <= sub.MaxDrawWidth && drawH <= sub.MaxDrawHeight) {
                                        mCurrentSubtitleContentMask |= bit;
                                        mCurrentSubtitleRawMaxBottom[i] =
                                            std::max(mCurrentSubtitleRawMaxBottom[i], bottom);
                                        const float baseAnchor =
                                            sub.AnchorBottomY > 0.0F ? sub.AnchorBottomY : sub.SrcBottom;
                                        const float effectiveAnchor =
                                            (sub.AlignBottomToContent && mSubtitleLastRawBottomY[i] > sub.SrcTop)
                                                ? mSubtitleLastRawBottomY[i]
                                                : baseAnchor;
                                        const float dstTop = sub.TargetBottomY + (top - effectiveAnchor) * sub.Scale;
                                        const float dstBottom = sub.TargetBottomY + (bottom - effectiveAnchor) * sub.Scale;
                                        mCurrentSubtitleMinTop[i] = std::min(mCurrentSubtitleMinTop[i], dstTop);
                                        mCurrentSubtitleMaxBottom[i] = std::max(mCurrentSubtitleMaxBottom[i], dstBottom);
                                    }
                                }
                                if ((mCurrentAutoModeProbeHits & bit) != 0U) {
                                    continue;
                                }
                                if (!rule.HasProbeRect() && rule.RequiredTextureWidth == 0U &&
                                    rule.RequiredTextureHeight == 0U) {
                                    continue;
                                }
                                if (rule.RequiredTextureWidth != 0U && tex0W != rule.RequiredTextureWidth) {
                                    continue;
                                }
                                if (rule.RequiredTextureHeight != 0U && tex0H != rule.RequiredTextureHeight) {
                                    continue;
                                }
                                if (rule.HasProbeRect()) {
                                    if (left < rule.ProbeLeft - kProbeTol || right > rule.ProbeRight + kProbeTol ||
                                        top < rule.ProbeTop - kProbeTol || bottom > rule.ProbeBottom + kProbeTol ||
                                        drawW > rule.MaxProbeDrawWidth || drawH > rule.MaxProbeDrawHeight) {
                                        continue;
                                    }
                                }
                                mCurrentAutoModeProbeHits |= bit;
                            }
                            for (uint8_t i = 0U; i < mLowerQuickTapRuleCount; ++i) {
                                const uint8_t bit = static_cast<uint8_t>(1U << i);
                                if ((mCurrentQuickTapProbeHits & bit) != 0U) {
                                    continue;
                                }
                                const auto& rule = mLowerQuickTapRules[i];
                                if (!rule.HasProbeRect()) {
                                    continue;
                                }
                                if (left >= rule.ProbeLeft - kProbeTol && right <= rule.ProbeRight + kProbeTol &&
                                    top >= rule.ProbeTop - kProbeTol && bottom <= rule.ProbeBottom + kProbeTol &&
                                    drawW <= rule.MaxDrawWidth && drawH <= rule.MaxDrawHeight) {
                                    mCurrentQuickTapProbeHits |= bit;
                                }
                            }
                        }
                    }
                }

                const CtrTitleProfile::LowerHudRegion* matched = nullptr;
                float lowerNudgeX = 0.0F;
                float lowerNudgeY = 0.0F;
                if (measured && drawW > 0.0F && drawH > 0.0F) {
                    const bool topDialog = mUpperTopDialogActive.load(std::memory_order_relaxed);
                    const bool bottomDialog = mUpperBottomDialogActive.load(std::memory_order_relaxed);
                    constexpr float kTol = 2.5F;
                    for (uint8_t ri = 0U; ri < mLowerHudRegionCount; ++ri) {
                        const auto& r = mLowerHudRegions[ri];
                        if (r.RequireHudPresence && mCurrentLowerHudPresenceMask == 0U &&
                            mLastLowerHudPresenceMask.load(std::memory_order_relaxed) == 0U) {
                            continue;
                        }
                        const float padL = (r.OffscreenSlideMargin > 0.0F && left < 0.0F)
                                               ? r.OffscreenSlideMargin : 0.0F;
                        const float padT = (r.OffscreenSlideMargin > 0.0F && top < 0.0F)
                                               ? r.OffscreenSlideMargin : 0.0F;
                        const float padR = (r.OffscreenSlideMargin > 0.0F && right > kCtrLowerScreenWidth)
                                               ? r.OffscreenSlideMargin : 0.0F;
                        const float padB = (r.OffscreenSlideMargin > 0.0F && bottom > kCtrLowerScreenHeight)
                                               ? r.OffscreenSlideMargin : 0.0F;
                        if (left >= r.SrcLeft - kTol - padL &&
                            right <= r.SrcRight + kTol + padR &&
                            top >= r.SrcTop - kTol - padT &&
                            bottom <= r.SrcBottom + kTol + padB &&
                            drawW <= r.MaxDrawWidth && drawH <= r.MaxDrawHeight &&
                            drawW >= r.MinDrawWidth && drawH >= r.MinDrawHeight) {
                            if (textured) {
                                const uint8_t bit = static_cast<uint8_t>(1U << ri);
                                mCurrentLowerMatchedHudMask |= bit;
                                if (r.CountsForHudPresence) {
                                    mCurrentLowerHudPresenceMask |= bit;
                                }
                            }
                            if ((r.YieldToUpperUi || r.YieldGroup != 0U) &&
                                (((r.YieldDebouncePasses > 0U ? mComposedUpperUiSustainedMask
                                                              : mComposedUpperUiOverlapMask) &
                                  static_cast<uint8_t>(1U << ri)) != 0U)) {
                                break;
                            }
                            if (!EvaluateDialogReaction(r.DialogReaction, r.DialogNudgeX, r.DialogNudgeY,
                                                        topDialog, bottomDialog, lowerNudgeX, lowerNudgeY)) {
                                break;
                            }
                            matched = &r;
                            break;
                        }
                    }
                }

                if (mDebugLog && mDebugDumpThisPass) {
                    const uint32_t tex0 = registers[0x085U];
                    const uint32_t tex0Dim = registers[0x082U];
                    const uint32_t tex0W = (tex0Dim >> 16U) & 0x7FFU;
                    const uint32_t tex0H = tex0Dim & 0x7FFU;
                    const uint32_t vtx =
                        measured ? mDecodedTracker.State().VertexInput.VertexCount : 0U;
                    std::fprintf(stderr,
                                 "SM3DL_LOWER_HUD_DEBUG draw#%u fb=%ux%u vp=(%d,%d,%.0fx%.0f) "
                                 "rect=[%.1f,%.1f..%.1f,%.1f] sz=%.1fx%.1f tex0=%08x(%ux%u) vtx=%u match=%d\n",
                                 mCurrentLowerTexturedDraws, fbW, fbH, vpCornerX, vpCornerY,
                                 static_cast<double>(vpHalfW * 2.0F), static_cast<double>(vpHalfH * 2.0F),
                                 static_cast<double>(left), static_cast<double>(top),
                                 static_cast<double>(right), static_cast<double>(bottom),
                                 static_cast<double>(drawW), static_cast<double>(drawH),
                                 tex0, tex0W, tex0H, vtx, matched != nullptr ? 1 : 0);
                }

                if (composingThisDraw) {
                    if (const auto* activeSubtitleRule = ActiveSubtitleStripRule()) {
                        const auto& sub = activeSubtitleRule->SubtitleSpec;
                        const bool isFullscreenBackdrop =
                            measured && (left <= 4.0F && right >= 316.0F && top <= 4.0F && bottom >= 236.0F);
                        constexpr float kSubTol = 2.5F;
                        const uint32_t subTex0Dim = registers[0x082U];
                        const uint16_t subTex0W = static_cast<uint16_t>((subTex0Dim >> 16U) & 0x7FFU);
                        const uint16_t subTex0H = static_cast<uint16_t>(subTex0Dim & 0x7FFU);
                        const bool subTexOk =
                            (sub.RequiredTextureWidth == 0U || subTex0W == sub.RequiredTextureWidth) &&
                            (sub.RequiredTextureHeight == 0U || subTex0H == sub.RequiredTextureHeight);
                        const bool matchesSubtitle =
                            textured && measured && !isFullscreenBackdrop && subTexOk &&
                            drawW > 0.0F && drawH > 0.0F &&
                            left >= sub.SrcLeft - kSubTol && right <= sub.SrcRight + kSubTol &&
                            top >= sub.SrcTop - kSubTol && bottom <= sub.SrcBottom + kSubTol &&
                            drawW <= sub.MaxDrawWidth && drawH <= sub.MaxDrawHeight;
                        if (!matchesSubtitle) {
                            ++mStats.DroppedLowerHudDraws;
                            return false;
                        }
                        const int activeIdx = mActiveAutoModeIndex.load(std::memory_order_relaxed);
                        const float baseAnchor = sub.AnchorBottomY > 0.0F ? sub.AnchorBottomY : sub.SrcBottom;
                        const float rawAnchor =
                            (activeIdx >= 0 && activeIdx < static_cast<int>(mSubtitleLastRawBottomY.size()))
                                ? mSubtitleLastRawBottomY[static_cast<size_t>(activeIdx)]
                                : 0.0F;
                        CtrSingleScreenPlacement placement{};
                        placement.Scale = sub.Scale;
                        placement.AnchorX = (sub.SrcLeft + sub.SrcRight) * 0.5F;
                        placement.AnchorY =
                            (sub.AlignBottomToContent && rawAnchor > sub.SrcTop) ? rawAnchor : baseAnchor;
                        placement.TargetX = sub.TargetCenterX;
                        placement.TargetY = sub.TargetBottomY;
                        placement.WideSide = 0.0F;
                        const auto placed = CtrSingleScreenViewportFor(placement);
                        const float scale = placed.Scale;
                        (void)EnsureScratchGroupsDecoded(
                            CtrWidescreenMeasureDetail::kDirtyViewportScissor,
                            registers, indexed, pagedRegisters);
                        Sm3dlPicaViewportState viewport = mDecodedTracker.State().Viewport;
                        viewport.CornerX = static_cast<int16_t>(std::lround(
                            static_cast<float>(placed.CornerX) +
                            scale * static_cast<float>(vpCornerX - mLowerBaseCornerX)));
                        viewport.CornerY = static_cast<int16_t>(std::lround(
                            static_cast<float>(placed.CornerY) +
                            scale * static_cast<float>(vpCornerY - mLowerBaseCornerY)));
                        viewport.HalfWidth = vpHalfW * scale;
                        viewport.HalfHeight = vpHalfH * scale;
                        mQueue.SetNextDrawViewport(viewport);
                        if (mWideFactor > 1.0F) {
                            mQueue.SetNextDrawWidescreen(2U, 0.0F);
                        }
                        const bool upperOverlayBlockingScrim =
                            sub.BackdropSkipWhenUpperOverlay &&
                            (mUpperTopDialogActive.load(std::memory_order_relaxed) ||
                             mUpperBottomDialogActive.load(std::memory_order_relaxed));
                        if (sub.DrawBackdropBar && !mEmittedSubtitleScrimThisPass &&
                            sub.BackdropAlpha > 0.01F && sub.BackdropHeightFrac > 0.01F &&
                            (!sub.Backdrop2dOnly || !mUpper3dSceneActive.load(std::memory_order_relaxed)) &&
                            !upperOverlayBlockingScrim) {
                            const float scrimFade = std::clamp(
                                mSubtitleScrimFade > 0.0F ? mSubtitleScrimFade : 0.25F, 0.25F, 1.0F);
                            mQueue.SetNextDrawBottomScrim(
                                std::clamp(sub.BackdropAlpha, 0.0F, 1.0F) * scrimFade,
                                std::clamp(sub.BackdropHeightFrac, 0.05F, 0.70F));
                            mEmittedSubtitleScrimThisPass = true;
                        }
                        if (sub.OutlinePixels > 0.0F) {
                            mQueue.SetNextDrawGlyphOutline(sub.OutlinePixels * scale);
                        }
                        ++mStats.LiftedSubtitleDraws;
                        ++mStats.LiftedLowerHudDraws;
                        return true;
                    }
                    if (matched == nullptr) {
                        if (mPreserveLowerScreenDuringCompose.load(std::memory_order_relaxed)) {
                            mQueue.SetNextDrawColorTarget(kComposedLowerScratchColorPhys);
                            if (measured && drawW > 0.0F && drawH > 0.0F) {
                                TryApplyLowerPopupTransform(registers, indexed, pagedRegisters,
                                                            left, top, right, bottom,
                                                            vpHalfW, vpHalfH, vpCornerX, vpCornerY, true);
                            }
                            if (mWideFactor > 1.0F && fbH == 400U) {
                                mQueue.SetNextDrawWidescreen(1U, 0.0F);
                            }
                            mComposedLowerScratchDrawn = true;
                            return true;
                        }
                        ++mStats.DroppedLowerHudDraws;
                        return false;
                    }
                    const float hudScale = HudScale();
                    const float baseTargetX = EffectiveLowerTargetX(*matched);
                    const float baseTargetY = EffectiveLowerTargetY(*matched);
                    const CtrScreenPoint target = ScaleCtrHudCornerTarget(
                        baseTargetX + lowerNudgeX, baseTargetY + lowerNudgeY,
                        matched->WideSide, hudScale);
                    CtrSingleScreenPlacement placement{};
                    placement.Scale = matched->Scale * hudScale;
                    placement.AnchorX = matched->AnchorX;
                    placement.AnchorY = matched->AnchorY;
                    placement.TargetX = target.X;
                    placement.TargetY = target.Y;
                    placement.WideSide = matched->WideSide;
                    const auto placed = CtrSingleScreenViewportFor(placement);
                    const float scale = placed.Scale;
                    (void)EnsureScratchGroupsDecoded(
                        CtrWidescreenMeasureDetail::kDirtyViewportScissor,
                        registers, indexed, pagedRegisters);
                    Sm3dlPicaViewportState viewport = mDecodedTracker.State().Viewport;
                    viewport.CornerX = static_cast<int16_t>(std::lround(
                        static_cast<float>(placed.CornerX) +
                        scale * static_cast<float>(vpCornerX - mLowerBaseCornerX)));
                    viewport.CornerY = static_cast<int16_t>(std::lround(
                        static_cast<float>(placed.CornerY) +
                        scale * static_cast<float>(vpCornerY - mLowerBaseCornerY)));
                    viewport.HalfWidth = vpHalfW * scale;
                    viewport.HalfHeight = vpHalfH * scale;
                    mQueue.SetNextDrawViewport(viewport);
                    {
                        const auto lowerFloatAt = [&](float s) noexcept {
                            const CtrScreenPoint t = ScaleCtrHudCornerTarget(
                                baseTargetX + lowerNudgeX, baseTargetY + lowerNudgeY,
                                matched->WideSide, s);
                            const float sc = matched->Scale * s;
                            const float cx = kCtrUpperScreenHeight - kCtrLowerScreenHeight * sc - t.Y +
                                             sc * matched->AnchorY +
                                             sc * static_cast<float>(vpCornerX - mLowerBaseCornerX);
                            const float cy = kCtrUpperScreenWidth - kCtrLowerScreenWidth * sc - t.X +
                                             sc * matched->AnchorX +
                                             sc * static_cast<float>(vpCornerY - mLowerBaseCornerY);
                            return std::array<float, 4>{vpHalfW * sc, vpHalfH * sc, cx, cy};
                        };
                        StageHudViewportLinear(viewport, lowerFloatAt(1.0F), lowerFloatAt(0.75F), true);
                    }
                    if (matched->ClipToSourceRegion) {
                        const auto clampPx = [](float v, float limit) -> uint16_t {
                            return static_cast<uint16_t>(std::clamp(v, 0.0F, limit));
                        };
                        Sm3dlPicaScissorState clip{};
                        clip.Mode = Sm3dlPicaScissorMode::Include;
                        clip.X1 = clampPx(std::floor(kCtrLowerScreenHeight - matched->SrcBottom),
                                          kCtrLowerScreenHeight - 1.0F);
                        clip.X2 = clampPx(std::ceil(kCtrLowerScreenHeight - matched->SrcTop),
                                          kCtrLowerScreenHeight - 1.0F);
                        clip.Y1 = clampPx(std::floor(kCtrLowerScreenWidth - matched->SrcRight),
                                          kCtrLowerScreenWidth - 1.0F);
                        clip.Y2 = clampPx(std::ceil(kCtrLowerScreenWidth - matched->SrcLeft),
                                          kCtrLowerScreenWidth - 1.0F);
                        mQueue.SetNextDrawSourceClip(clip);
                    }
                    if (mWideFactor > 1.0F) {
                        mQueue.SetNextDrawWidescreen(2U, -matched->WideSide);
                    }
                    ++mStats.LiftedLowerHudDraws;
                    return true;
                }
                if (!composingThisDraw && matched == nullptr && measured && drawW > 0.0F && drawH > 0.0F) {
                    TryApplyLowerPopupTransform(registers, indexed, pagedRegisters,
                                                left, top, right, bottom,
                                                vpHalfW, vpHalfH, vpCornerX, vpCornerY, false);
                }
            }

            if (mWideFactor > 1.0F && fbH == 400U) {
                // Keep lower-screen draws scaled proportionally across the widened
                // shared target so sub-rect display transfers blit exact 4:3.
                mQueue.SetNextDrawWidescreen(1U, 0.0F);
                ++mStats.LowerSharedTargetDraws;
            }
            return true;
        }

        // Non-lower draw: drop redundant right-eye draws when withholding the
        // left-eye image for lower-screen HUD composition or when
        // FilterSkipsRightEye is enabled.
        const bool skipRightEyeDraw =
            mSkippingRightEye &&
            (mWithheldUpperTransfer.has_value() ||
             (mFilterSkipsRightEye.load(std::memory_order_relaxed) &&
              mUpperTransfersThisFrame == 1U && mUpperTransfersPerFrame >= 2U));
        if (skipRightEyeDraw) {
            if (mHeldFillActive) {
                mQueue.DiscardHeldColorFill();
                mHeldFillActive = false;
            }
            ++mStats.DroppedRightEyeDraws;
            return false;
        }
        if (mHeldFillActive && !mWithheldUpperTransfer.has_value()) {
            mQueue.RestoreHeldColorFill();
            mHeldFillActive = false;
        }

        // If a non-lower draw targets mComposedColorPhys while an upper transfer
        // is still withheld (with or without a held colour clear), flush the
        // withheld upper transfer first so the upper frame is never overwritten
        // before capture.
        if (mWithheldUpperTransfer.has_value() && colorPhys == mComposedColorPhys) {
            ReleaseWithheldUpperTransfer(error);
            if (mHeldFillActive) {
                mQueue.RestoreHeldColorFill();
                mHeldFillActive = false;
            }
            mComposingLowerPass = false;
        }

        if (mWideFactor <= 1.0F || fbW != 240U || fbH != 400U) {
            return true;
        }

        const PositionRegInfo posInfo = FindPositionOutput(registers);
        if (!posInfo.Found) {
            mQueue.SetNextDrawWidescreen(1U, 0.0F);
            ++mStats.UnknownProjectionDraws;
            return true;
        }
        const CtrProjectionRows& rows = LookupProjectionRows(shader, posInfo.Register);
        if (!rows.Found || static_cast<size_t>(rows.FirstRow) + 3U >= floatUniforms.size()) {
            mQueue.SetNextDrawWidescreen(1U, 0.0F);
            ++mStats.UnknownProjectionDraws;
            return true;
        }

        const auto& wRow = floatUniforms[rows.FirstRow + 3U];
        const bool isPerspective =
            (wRow[0] != 0.0F) || (wRow[1] != 0.0F) || (wRow[2] != 0.0F);
        // Many 3DS titles (notably NW4F/FLYT) draw full-screen fades, wipes,
        // and pause dim scrims through a perspective projection matrix (for
        // stereo 3D UI depth) with depth test disabled (bit 0 = 0, which on
        // PICA200 also disables depth writes regardless of bit 12) and color
        // write enabled (bits 8..11 != 0). Stretch ONLY full-screen quads
        // (both width and height spanning the entire 400x240 target) edge to
        // edge in 16:9; non-full-screen stereo UI layers (multi-part 9-slice
        // dialogue boxes, per-glyph text draws, and menus) stay uniformly
        // centered via 1/mWideFactor so sub-quads never split apart or overlap.
        const uint32_t depthColorMask = registers[0x107U];
        const bool isDepthlessColorOverlay =
            ((depthColorMask & 0x0001U) == 0U) && ((depthColorMask & 0x0F00U) != 0U);
        if (isPerspective) {
            if (!isDepthlessColorOverlay) {
                RecordUpper3dSceneProjection(rows.FirstRow, floatUniforms);
            } else if (!IsUpper3dSceneProjection(rows.FirstRow, floatUniforms)) {
                float left = 0.0F, right = 400.0F, top = 0.0F, bottom = 240.0F;
                bool constantW = false;
                if (MeasureOrthoScreenBounds(registers, shader, floatUniforms, defaultAttrs,
                                             indexed, pagedRegisters, posInfo,
                                             left, right, top, bottom, &constantW) &&
                    constantW) {
                    if (left <= 6.0F && right >= 394.0F && top <= 6.0F && bottom >= 234.0F) {
                        if (mUpperTransfersThisFrame == 0U && IsAlphaBlendedDimQuad(registers)) {
                            mUpperDimScrimSeenThisPass = true;
                        }
                        mQueue.SetNextDrawWidescreen(1U, 0.0F);
                        ++mStats.UpperOrthoStretchedDraws;
                        return true;
                    }
                    RecordUpperDrawProbes(registers, left, right, top, bottom, isDepthlessColorOverlay);
                    const UpperHudMatch match = MatchUpperHudRegion(
                        registers, left, right, top, bottom, isDepthlessColorOverlay);
                    if (mDebugLog && mDebugDumpThisPass && mUpperTransfersThisFrame == 0U) {
                        const uint32_t tex0 = registers[0x085U];
                        const uint32_t tex0Dim = registers[0x082U];
                        const uint32_t tex0W = (tex0Dim >> 16U) & 0x7FFU;
                        const uint32_t tex0H = tex0Dim & 0x7FFU;
                        const bool textured = (registers[0x080U] & 0x07U) != 0U;
                        std::fprintf(stderr,
                                     "SM3DL_UPPER_HUD_DEBUG persp rect=[%.1f,%.1f..%.1f,%.1f] sz=%.1fx%.1f "
                                     "tex0=%08x(%ux%u) tex=%d wide_ov=%d top_dlg=%d bot_dlg=%d match=%u "
                                     "scrim=%d pause=%d centre=%d dlg_cfg=%d\n",
                                     static_cast<double>(left), static_cast<double>(top),
                                     static_cast<double>(right), static_cast<double>(bottom),
                                     static_cast<double>(right - left), static_cast<double>(bottom - top),
                                     tex0, tex0W, tex0H, textured ? 1 : 0,
                                     mUpperWideOverlaySeenThisPass ? 1 : 0,
                                     mUpperTopDialogActive.load(std::memory_order_relaxed) ? 1 : 0,
                                     mUpperBottomDialogActive.load(std::memory_order_relaxed) ? 1 : 0,
                                     static_cast<unsigned>(match.Outcome),
                                     mUpperDimScrimSeenThisPass ? 1 : 0,
                                     mUpperPauseDimActive.load(std::memory_order_relaxed) ? 1 : 0,
                                     (mUpperCenterModalSeenThisPass ||
                                      mUpperCenterModalActive.load(std::memory_order_relaxed))
                                         ? 1
                                         : 0,
                                     mUpperDialogTransform.Valid() ? 1 : 0);
                    }
                    if (match.Outcome == UpperHudMatchOutcome::Drop) {
                        if (match.FromHideHud) {
                            ++mStats.HiddenUpperHudDraws;
                        } else {
                            ++mStats.SuppressedUpperHudDraws;
                        }
                        return false;
                    }
                    if (match.Outcome == UpperHudMatchOutcome::Relocate && match.Region != nullptr) {
                        (void)EnsureScratchGroupsDecoded(
                            CtrWidescreenMeasureDetail::kDirtyViewportScissor,
                            registers, indexed, pagedRegisters);
                        ApplyUpperHudRelocation(*match.Region, static_cast<uint8_t>(rows.FirstRow + 1U),
                                                true, match.NudgeX, match.NudgeY);
                        return true;
                    }
                    const UpperModalPanelOutcome panelOutcome = TryApplyUpperModalPanelTransform(
                        registers, indexed, pagedRegisters,
                        left, right, top, bottom, static_cast<uint8_t>(rows.FirstRow + 1U), true);
                    if (panelOutcome == UpperModalPanelOutcome::Drop) {
                        ++mStats.SuppressedUpperHudDraws;
                        return false;
                    }
                    if (panelOutcome == UpperModalPanelOutcome::Relocated) {
                        return true;
                    }
                    NoteUpperPassOverlayBounds(registers, left, right, top, bottom, true);
                    if (TryApplyUpperDialogTransform(registers, indexed, pagedRegisters,
                                                     left, right, top, bottom,
                                                     static_cast<uint8_t>(rows.FirstRow + 1U), true)) {
                        return true;
                    }
                    if (TryApplyUpperDimModalTransform(registers, indexed, pagedRegisters,
                                                       left, right, top, bottom,
                                                       static_cast<uint8_t>(rows.FirstRow + 1U), true)) {
                        return true;
                    }
                    if (!IsAdditiveBlendQuad(registers)) {
                        NoteUpperUiBounds(left, right, top, bottom, 0.0F);
                    }
                }
            }
            mQueue.SetNextDrawWidescreen(1U, 0.0F);
            mQueue.ScaleNextDrawVertexUniformRow(static_cast<uint8_t>(rows.FirstRow + 1U),
                                                 1.0F / mWideFactor);
            if (!isDepthlessColorOverlay) {
                mSawUpper3dSceneDraw.store(true, std::memory_order_relaxed);
                mCurrentUpper3dSceneSeen = true;
            }
            ++mStats.UpperPerspectiveDraws;
            return true;
        }

        // 2D orthographic upper-screen draw: full-screen fades/wipes stretch
        // edge-to-edge; corner HUD elements anchor to 16:9 sides; dialogue
        // boxes and centred UI keep native 1:1 proportions centred.
        float left = 0.0F, right = 400.0F, top = 0.0F, bottom = 240.0F;
        if (MeasureOrthoScreenBounds(registers, shader, floatUniforms, defaultAttrs,
                                     indexed, pagedRegisters, posInfo,
                                     left, right, top, bottom)) {
            if (left <= 6.0F && right >= 394.0F && top <= 6.0F && bottom >= 234.0F) {
                if (mUpperTransfersThisFrame == 0U && isDepthlessColorOverlay &&
                    IsAlphaBlendedDimQuad(registers)) {
                    mUpperDimScrimSeenThisPass = true;
                }
                mQueue.SetNextDrawWidescreen(1U, 0.0F);
                ++mStats.UpperOrthoStretchedDraws;
            } else {
                RecordUpperDrawProbes(registers, left, right, top, bottom, isDepthlessColorOverlay);
                const UpperHudMatch match = MatchUpperHudRegion(
                    registers, left, right, top, bottom, isDepthlessColorOverlay);
                if (match.Outcome == UpperHudMatchOutcome::Drop) {
                    if (match.FromHideHud) {
                        ++mStats.HiddenUpperHudDraws;
                    } else {
                        ++mStats.SuppressedUpperHudDraws;
                    }
                    return false;
                }
                if (match.Outcome == UpperHudMatchOutcome::Relocate && match.Region != nullptr) {
                    (void)EnsureScratchGroupsDecoded(
                        CtrWidescreenMeasureDetail::kDirtyViewportScissor,
                        registers, indexed, pagedRegisters);
                    ApplyUpperHudRelocation(*match.Region, 0U, false, match.NudgeX, match.NudgeY);
                    return true;
                }
                if (isDepthlessColorOverlay) {
                    const UpperModalPanelOutcome panelOutcome =
                        TryApplyUpperModalPanelTransform(registers, indexed, pagedRegisters,
                                                         left, right, top, bottom, 0U, false);
                    if (panelOutcome == UpperModalPanelOutcome::Drop) {
                        ++mStats.SuppressedUpperHudDraws;
                        return false;
                    }
                    if (panelOutcome == UpperModalPanelOutcome::Relocated) {
                        return true;
                    }
                }
                NoteUpperPassOverlayBounds(registers, left, right, top, bottom, isDepthlessColorOverlay);
                if (isDepthlessColorOverlay &&
                    TryApplyUpperDialogTransform(registers, indexed, pagedRegisters,
                                                 left, right, top, bottom, 0U, false)) {
                    return true;
                }
                if (isDepthlessColorOverlay &&
                    TryApplyUpperDimModalTransform(registers, indexed, pagedRegisters,
                                                   left, right, top, bottom, 0U, false)) {
                    return true;
                }
                const bool inUpperDimModal = isDepthlessColorOverlay && IsUpperDimModalActive();
                float upperWideSide = 0.0F;
                if (!inUpperDimModal && right <= 170.0F && left >= -20.0F) {
                    // High-Y end of rotated 240x400 target = presented left edge (+1).
                    upperWideSide = -1.0F;
                    mQueue.SetNextDrawWidescreen(2U, 1.0F);
                    ++mStats.UpperOrthoLeftDraws;
                } else if (!inUpperDimModal && left >= 230.0F && right <= 420.0F) {
                    // Low-Y end of rotated 240x400 target = presented right edge (-1).
                    upperWideSide = 1.0F;
                    mQueue.SetNextDrawWidescreen(2U, -1.0F);
                    ++mStats.UpperOrthoRightDraws;
                } else {
                    mQueue.SetNextDrawWidescreen(2U, 0.0F);
                    ++mStats.UpperOrthoCenteredDraws;
                }
                if (isDepthlessColorOverlay && !IsAdditiveBlendQuad(registers)) {
                    NoteUpperUiBounds(left, right, top, bottom, upperWideSide);
                }
            }
        } else {
            mQueue.SetNextDrawWidescreen(2U, 0.0F);
            ++mStats.UpperOrthoCenteredDraws;
        }
        return true;
    }

    enum class UpperHudMatchOutcome : uint8_t {
        NoMatch = 0,
        Relocate = 1,
        Drop = 2,
    };

    struct UpperHudMatch {
        UpperHudMatchOutcome Outcome = UpperHudMatchOutcome::NoMatch;
        const CtrTitleProfile::UpperHudRegion* Region = nullptr;
        float NudgeX = 0.0F;
        float NudgeY = 0.0F;
        bool FromHideHud = false;
    };

    static constexpr bool EvaluateDialogReaction(HudDialogReaction reaction,
                                                 float dialogNudgeX, float dialogNudgeY,
                                                 bool topDialog, bool bottomDialog,
                                                 float& outNudgeX, float& outNudgeY) noexcept {
        outNudgeX = 0.0F;
        outNudgeY = 0.0F;
        switch (reaction) {
        case HudDialogReaction::None:
            return true;
        case HudDialogReaction::HideOnTopDialog:
            return !topDialog;
        case HudDialogReaction::HideOnBottomDialog:
            return !bottomDialog;
        case HudDialogReaction::HideOnAnyDialog:
            return !topDialog && !bottomDialog;
        case HudDialogReaction::NudgeOnTopDialog:
            if (topDialog) {
                outNudgeX = dialogNudgeX;
                outNudgeY = dialogNudgeY;
            }
            return true;
        case HudDialogReaction::NudgeOnBottomDialog:
            if (bottomDialog) {
                outNudgeX = dialogNudgeX;
                outNudgeY = dialogNudgeY;
            }
            return true;
        }
        return true;
    }

    [[nodiscard]] static bool IsAdditiveBlendQuad(
        const std::array<uint32_t, 0x300>& registers) noexcept {
        // PICA 0x100 bit 8 = alpha blend enabled; 0x101 bits 20..23 = dst RGB
        // blend factor (1 = One = additive glow/bloom/sparkle VFX).
        const bool blendEnabled = (registers[0x100U] & 0x100U) != 0U;
        const uint32_t dstRgb = (registers[0x101U] >> 20U) & 0xFU;
        return blendEnabled && dstRgb == 1U;
    }

    [[nodiscard]] static bool IsAlphaBlendedDimQuad(
        const std::array<uint32_t, 0x300>& registers) noexcept {
        // PICA 0x100 bit 8 = alpha blend enabled (vs logic op);
        // 0x101 bits 20..23 = dst RGB blend factor (0 = Zero = opaque overwrite,
        // 1 = One = additive glow/bloom, never a dark dim scrim).
        const bool blendEnabled = (registers[0x100U] & 0x100U) != 0U;
        const uint32_t dstRgb = (registers[0x101U] >> 20U) & 0xFU;
        return blendEnabled && dstRgb != 0U && dstRgb != 1U;
    }

    struct Upper3dSceneProjection {
        uint8_t FirstRow = 0U;
        std::array<std::array<float, 4>, 4> Rows{};
    };

    [[nodiscard]] static bool MatchesUpper3dProjection(
        const Upper3dSceneProjection& entry, uint8_t firstRow,
        const std::array<std::array<float, 4>, 96>& floatUniforms) noexcept {
        if (entry.FirstRow != firstRow) {
            return false;
        }
        for (size_t r = 0U; r < 4U; ++r) {
            const auto& actual = floatUniforms[firstRow + r];
            const auto& expected = entry.Rows[r];
            for (size_t c = 0U; c < 4U; ++c) {
                const float tol = 1.0e-3F * std::max(1.0F, std::fabs(expected[c]));
                if (std::fabs(actual[c] - expected[c]) > tol) {
                    return false;
                }
            }
        }
        return true;
    }

    void RecordUpper3dSceneProjection(
        uint8_t firstRow,
        const std::array<std::array<float, 4>, 96>& floatUniforms) noexcept {
        if (mUpperTransfersThisFrame != 0U || static_cast<size_t>(firstRow) + 3U >= floatUniforms.size()) {
            return;
        }
        for (uint8_t i = 0U; i < mCurrentUpper3dProjectionCount; ++i) {
            if (MatchesUpper3dProjection(mCurrentUpper3dProjections[i], firstRow, floatUniforms)) {
                return;
            }
        }
        if (mCurrentUpper3dProjectionCount >= mCurrentUpper3dProjections.size()) {
            return;
        }
        auto& dst = mCurrentUpper3dProjections[mCurrentUpper3dProjectionCount++];
        dst.FirstRow = firstRow;
        for (size_t r = 0U; r < 4U; ++r) {
            dst.Rows[r] = floatUniforms[firstRow + r];
        }
    }

    [[nodiscard]] bool IsUpper3dSceneProjection(
        uint8_t firstRow,
        const std::array<std::array<float, 4>, 96>& floatUniforms) const noexcept {
        if (static_cast<size_t>(firstRow) + 3U >= floatUniforms.size()) {
            return false;
        }
        for (uint8_t i = 0U; i < mCurrentUpper3dProjectionCount; ++i) {
            if (MatchesUpper3dProjection(mCurrentUpper3dProjections[i], firstRow, floatUniforms)) {
                return true;
            }
        }
        for (uint8_t i = 0U; i < mPrevUpper3dProjectionCount; ++i) {
            if (MatchesUpper3dProjection(mPrevUpper3dProjections[i], firstRow, floatUniforms)) {
                return true;
            }
        }
        return false;
    }

    void NoteUpperPassOverlayBounds(const std::array<uint32_t, 0x300>& registers,
                                    float left, float right, float top, float bottom,
                                    bool isDepthlessColorOverlay) noexcept {
        const float drawW = right - left;
        const float drawH = bottom - top;
        if (!(drawW > 0.0F && drawH > 0.0F)) {
            return;
        }
        // Depth-tested draws and additive glow/ring VFX (dstRgb == One) are
        // never UI modals, wide overlays, or dialogue banners.
        if (!isDepthlessColorOverlay || IsAdditiveBlendQuad(registers)) {
            return;
        }
        if (mUpperTransfersThisFrame == 0U && mUpperDimScrimSeenThisPass &&
            drawW >= 120.0F && drawW < 380.0F && drawH >= 28.0F && drawH < 210.0F) {
            mUpperPauseMenuSeenThisPass = true;
        }
        if (drawW >= 200.0F && drawH >= 48.0F && drawH < 210.0F) {
            mUpperWideOverlaySeenThisPass = true;
        }
        if (mUpperTransfersThisFrame == 0U && mUpperDimScrimSeenThisPass &&
            drawW >= 210.0F && drawH >= 48.0F && drawH < 180.0F &&
            drawW >= drawH * 1.4F &&
            top >= 18.0F && top < 105.0F && bottom > 128.0F && bottom < 220.0F) {
            mUpperCenterModalSeenThisPass = true;
        }
        // Standard dialogue boxes (>= 42 px tall) plus wide bottom-band stacked
        // planks (such as wooden signpost boards whose individual rows are ~34 px).
        // Require a depthless, textured, horizontally centred draw so off-centre
        // or untextured gameplay effects never mimic a dialogue banner.
        const bool isTextured = (registers[0x080U] & 0x07U) != 0U;
        const bool dialogCentered = std::fabs((left + right) * 0.5F - 200.0F) <= 44.0F;
        const bool gameplayLowerHudActive =
            mLastLowerHudPresenceMask.load(std::memory_order_relaxed) != 0U;
        const bool isWideBottomBandPlank =
            drawW >= (gameplayLowerHudActive ? 240.0F : 300.0F) &&
            drawH >= 24.0F && drawH < 42.0F && top >= 108.0F && bottom >= 165.0F;
        if (mUpperTransfersThisFrame == 0U && isDepthlessColorOverlay && isTextured && dialogCentered &&
            ((drawW >= 180.0F && drawH >= 42.0F && drawH < 210.0F) || isWideBottomBandPlank)) {
            if (top >= 40.0F && bottom >= 165.0F) {
                mUpperBottomDialogSeenThisPass = true;
            }
            if (!isWideBottomBandPlank && drawW >= 220.0F && drawW >= drawH * 1.4F &&
                top <= 75.0F && bottom <= 155.0F) {
                mUpperTopDialogSeenThisPass = true;
            }
            const bool inBottomBand = (top >= 108.0F && bottom >= 165.0F);
            const bool inDialogBand = (top >= 108.0F || bottom <= 136.0F);
            const bool allowNarrowBand =
                (gameplayLowerHudActive || mUpperBandDialogActive.load(std::memory_order_relaxed)) &&
                !mLowerMenuShown.load(std::memory_order_relaxed) &&
                (inBottomBand || (!mUpperCenterModalSeenThisPass &&
                                  !mUpperCenterModalActive.load(std::memory_order_relaxed)));
            const float bandMinWidth = allowNarrowBand ? 240.0F : 320.0F;
            if (inDialogBand && (drawW >= bandMinWidth || isWideBottomBandPlank)) {
                mUpperBandDialogSeenThisPass = true;
            }
        }
    }

    void RecordUpperDrawProbes(const std::array<uint32_t, 0x300>& registers,
                               float left, float right, float top, float bottom,
                               bool isDepthlessColorOverlay) noexcept {
        if (mUpperDrawProbeCount == 0U || mUpperTransfersThisFrame != 0U) {
            return;
        }
        const float drawW = right - left;
        const float drawH = bottom - top;
        if (!(drawW > 0.0F && drawH > 0.0F)) {
            return;
        }
        const bool textured = (registers[0x080U] & 0x07U) != 0U;
        const uint32_t tex0Dim = registers[0x082U];
        const uint16_t tex0W = static_cast<uint16_t>((tex0Dim >> 16U) & 0x7FFU);
        const uint16_t tex0H = static_cast<uint16_t>(tex0Dim & 0x7FFU);
        constexpr float kTol = 2.5F;
        for (uint8_t i = 0U; i < mUpperDrawProbeCount; ++i) {
            const uint8_t bit = static_cast<uint8_t>(1U << i);
            if ((mCurrentUpperProbeMask & bit) != 0U) {
                continue;
            }
            const auto& p = mUpperDrawProbes[i];
            if (p.DepthlessOnly && !isDepthlessColorOverlay) {
                continue;
            }
            if (p.TexturedOnly && !textured) {
                continue;
            }
            if (p.RequiredTextureWidth != 0U && tex0W != p.RequiredTextureWidth) {
                continue;
            }
            if (p.RequiredTextureHeight != 0U && tex0H != p.RequiredTextureHeight) {
                continue;
            }
            if (left >= p.SrcLeft - kTol && right <= p.SrcRight + kTol &&
                top >= p.SrcTop - kTol && bottom <= p.SrcBottom + kTol &&
                drawW <= p.MaxDrawWidth && drawH <= p.MaxDrawHeight &&
                drawW >= p.MinDrawWidth && drawH >= p.MinDrawHeight) {
                mCurrentUpperProbeMask |= bit;
            }
        }
    }

    void TryApplyLowerPopupTransform(const std::array<uint32_t, 0x300>& registers,
                                     bool indexed,
                                     const Sm3dlPicaRegisterFile* pagedRegisters,
                                     float left, float top, float right, float bottom,
                                     float vpHalfW, float vpHalfH,
                                     int32_t vpCornerX, int32_t vpCornerY,
                                     bool inCompose) noexcept {
        if (!mLowerPopupTransform.Valid() ||
            mLowerPopupTransformSuppressed.load(std::memory_order_relaxed)) {
            mPrevLowerPopupActive = false;
            return;
        }
        const auto& cfg = mLowerPopupTransform;
        if (cfg.ActiveOnlyDuringCompose && !inCompose) {
            return;
        }
        const float drawW = right - left;
        const float drawH = bottom - top;
        const bool isFullscreen =
            (left <= 4.0F && right >= 316.0F && top <= 4.0F && bottom >= 236.0F);
        if (isFullscreen || !(drawW > 0.0F && drawH > 0.0F)) {
            return;
        }
        bool apply = false;
        float refSrcLeft = mCurrentLowerPopupSrcLeft;
        float refSrcTop = mCurrentLowerPopupSrcTop;
        float refDstLeft = mCurrentLowerPopupDstLeft;
        float refDstTop = mCurrentLowerPopupDstTop;
        if (!mCurrentLowerPopupActive) {
            const uint32_t tex0Dim = registers[0x082U];
            const uint16_t tex0W = static_cast<uint16_t>((tex0Dim >> 16U) & 0x7FFU);
            const uint16_t tex0H = static_cast<uint16_t>(tex0Dim & 0x7FFU);
            const bool texOk =
                (cfg.ProbeTextureWidth == 0U || tex0W == cfg.ProbeTextureWidth) &&
                (cfg.ProbeTextureHeight == 0U || tex0H == cfg.ProbeTextureHeight);
            if (texOk &&
                drawW >= cfg.ProbeMinWidth && drawW <= cfg.ProbeMaxWidth &&
                drawH >= cfg.ProbeMinHeight && drawH <= cfg.ProbeMaxHeight &&
                left >= cfg.ProbeMinLeft && right <= cfg.ProbeMaxRight &&
                top >= cfg.ProbeMinTop && bottom <= cfg.ProbeMaxBottom) {
                mCurrentLowerPopupActive = true;
                mCurrentLowerPopupSrcLeft = left;
                mCurrentLowerPopupSrcTop = top;
                mCurrentLowerPopupSrcRight = right;
                mCurrentLowerPopupSrcBottom = bottom;
                const float dstW = drawW * cfg.Scale;
                const float dstH = drawH * cfg.Scale;
                const float cx = (left + right) * 0.5F;
                const float maxDstLeft = std::max(cfg.ClampLeft, cfg.ClampRight - dstW);
                const float maxDstTop = std::max(cfg.ClampTop, cfg.ClampBottom - dstH);
                float targetLeft = cx - dstW * 0.5F;
                float targetTop = bottom - dstH;
                const uint64_t touchPacked = mLastLowerTouchPacked.load(std::memory_order_relaxed);
                if ((touchPacked & (1ULL << 63U)) != 0U) {
                    const float tx = static_cast<float>((touchPacked >> 16U) & 0xFFFFU) * 0.25F;
                    const float ty = static_cast<float>(touchPacked & 0xFFFFU) * 0.25F;
                    constexpr float kTouchProximity = 36.0F;
                    if (tx >= left - kTouchProximity && tx <= right + kTouchProximity &&
                        ty >= top - kTouchProximity && ty <= bottom + kTouchProximity) {
                        const float pivotX = std::clamp(tx, left - 18.0F, right + 18.0F);
                        const float pivotY = std::clamp(ty, top - 18.0F, bottom + 18.0F);
                        targetLeft = pivotX + (left - pivotX) * cfg.Scale;
                        targetTop = pivotY + (top - pivotY) * cfg.Scale;
                    }
                }
                mCurrentLowerPopupDstLeft = std::clamp(targetLeft, cfg.ClampLeft, maxDstLeft);
                mCurrentLowerPopupDstTop = std::clamp(targetTop, cfg.ClampTop, maxDstTop);
                mCurrentLowerPopupDstRight = mCurrentLowerPopupDstLeft + dstW;
                mCurrentLowerPopupDstBottom = mCurrentLowerPopupDstTop + dstH;
                refSrcLeft = mCurrentLowerPopupSrcLeft;
                refSrcTop = mCurrentLowerPopupSrcTop;
                refDstLeft = mCurrentLowerPopupDstLeft;
                refDstTop = mCurrentLowerPopupDstTop;
                apply = true;
            } else if (mPrevLowerPopupActive &&
                       left >= mPrevLowerPopupSrcLeft - cfg.ChildPadLeft &&
                       right <= mPrevLowerPopupSrcRight + cfg.ChildPadRight &&
                       top >= mPrevLowerPopupSrcTop - cfg.ChildPadTop &&
                       bottom <= mPrevLowerPopupSrcBottom + cfg.ChildPadBottom &&
                       drawW <= cfg.ProbeMaxWidth + 16.0F &&
                       drawH <= cfg.ProbeMaxHeight + 80.0F) {
                refSrcLeft = mPrevLowerPopupSrcLeft;
                refSrcTop = mPrevLowerPopupSrcTop;
                refDstLeft = mPrevLowerPopupDstLeft;
                refDstTop = mPrevLowerPopupDstTop;
                apply = true;
            }
        } else {
            if (left >= mCurrentLowerPopupSrcLeft - cfg.ChildPadLeft &&
                right <= mCurrentLowerPopupSrcRight + cfg.ChildPadRight &&
                top >= mCurrentLowerPopupSrcTop - cfg.ChildPadTop &&
                bottom <= mCurrentLowerPopupSrcBottom + cfg.ChildPadBottom &&
                drawW <= cfg.ProbeMaxWidth + 16.0F &&
                drawH <= cfg.ProbeMaxHeight + 80.0F) {
                apply = true;
            }
        }
        if (!apply) {
            return;
        }
        const float s = cfg.Scale;
        const float relX = static_cast<float>(vpCornerX - mLowerBaseCornerX);
        const float relY = static_cast<float>(vpCornerY - mLowerBaseCornerY);
        const float newRelX = (kCtrLowerScreenHeight - refDstTop) -
                              s * (kCtrLowerScreenHeight - refSrcTop) + s * relX;
        const float newRelY = (kCtrLowerScreenWidth - refDstLeft) -
                              s * (kCtrLowerScreenWidth - refSrcLeft) + s * relY;
        (void)EnsureScratchGroupsDecoded(
            CtrWidescreenMeasureDetail::kDirtyViewportScissor,
            registers, indexed, pagedRegisters);
        Sm3dlPicaViewportState viewport = mDecodedTracker.State().Viewport;
        viewport.CornerX = static_cast<int16_t>(mLowerBaseCornerX + std::lround(newRelX));
        viewport.CornerY = static_cast<int16_t>(mLowerBaseCornerY + std::lround(newRelY));
        viewport.HalfWidth = vpHalfW * s;
        viewport.HalfHeight = vpHalfH * s;
        mQueue.SetNextDrawViewport(viewport);
    }

    [[nodiscard]] UpperHudMatch MatchUpperHudRegion(
        const std::array<uint32_t, 0x300>& registers,
        float left, float right, float top, float bottom,
        bool isDepthlessColorOverlay) const noexcept {
        if (mUpperHudRegionCount == 0U) {
            return {};
        }
        const float drawW = right - left;
        const float drawH = bottom - top;
        if (!(drawW > 0.0F && drawH > 0.0F)) {
            return {};
        }
        const bool textured = (registers[0x080U] & 0x07U) != 0U;
        const uint32_t tex0Dim = registers[0x082U];
        const uint16_t tex0W = static_cast<uint16_t>((tex0Dim >> 16U) & 0x7FFU);
        const uint16_t tex0H = static_cast<uint16_t>(tex0Dim & 0x7FFU);
        const bool hideHud = mHideHud.load(std::memory_order_relaxed);
        const bool modalHideHud = mModalHideUpperHud.load(std::memory_order_relaxed);
        const bool relocateEnabled = mUpperHudRelocateEnabled.load(std::memory_order_relaxed);
        const bool lowerComposed = mLowerHudComposeEnabled.load(std::memory_order_relaxed);
        const bool topDialog = mUpperTopDialogSeenThisPass ||
                               mUpperTopDialogActive.load(std::memory_order_relaxed);
        const bool bottomDialog = mUpperBottomDialogSeenThisPass ||
                                  mUpperBottomDialogActive.load(std::memory_order_relaxed);
        const uint8_t upperProbeMask =
            static_cast<uint8_t>(mCurrentUpperProbeMask | mLastUpperProbeMask);
        const uint8_t lowerAbsentFrames = mLowerHudAbsentFrames.load(std::memory_order_relaxed);
        constexpr float kTol = 2.5F;
        // Gameplay overlays on some titles shift upper HUD widgets upward to
        // clear a bottom description bar; allow extra vertical headroom while
        // hiding upper HUD behind an active centered gameplay modal.
        constexpr float kModalShiftUpTol = 38.0F;
        for (uint8_t ri = 0U; ri < mUpperHudRegionCount; ++ri) {
            const auto& r = mUpperHudRegions[ri];
            if (r.DepthlessOnly && !isDepthlessColorOverlay) {
                continue;
            }
            if (r.TexturedOnly && !textured) {
                continue;
            }
            if (r.RequiredTextureWidth != 0U && tex0W != r.RequiredTextureWidth) {
                continue;
            }
            if (r.RequiredTextureHeight != 0U && tex0H != r.RequiredTextureHeight) {
                continue;
            }
            if (r.RequireUpperProbeMask != 0U &&
                (upperProbeMask & r.RequireUpperProbeMask) != r.RequireUpperProbeMask) {
                continue;
            }
            if (r.ExcludeUpperProbeMask != 0U &&
                (upperProbeMask & r.ExcludeUpperProbeMask) != 0U) {
                continue;
            }
            if (r.RequireLowerHudPresent &&
                mLastLowerHudPresenceMask.load(std::memory_order_relaxed) == 0U &&
                lowerAbsentFrames > r.LowerHudGraceFrames) {
                continue;
            }
            const float padL = (r.OffscreenSlideMargin > 0.0F && left < 0.0F)
                                   ? r.OffscreenSlideMargin : 0.0F;
            const float padT = (r.OffscreenSlideMargin > 0.0F && top < 0.0F)
                                   ? r.OffscreenSlideMargin : 0.0F;
            const float padR = (r.OffscreenSlideMargin > 0.0F && right > kCtrUpperScreenWidth)
                                   ? r.OffscreenSlideMargin : 0.0F;
            const float padB = (r.OffscreenSlideMargin > 0.0F && bottom > kCtrUpperScreenHeight)
                                   ? r.OffscreenSlideMargin : 0.0F;
            const float topLimit =
                (modalHideHud && r.HideWithHud) ? (r.SrcTop - kModalShiftUpTol - kTol - padT)
                                                : (r.SrcTop - kTol - padT);
            if (left < r.SrcLeft - kTol - padL || right > r.SrcRight + kTol + padR ||
                top < topLimit || bottom > r.SrcBottom + kTol + padB ||
                drawW > r.MaxDrawWidth || drawH > r.MaxDrawHeight ||
                drawW < r.MinDrawWidth || drawH < r.MinDrawHeight) {
                continue;
            }
            if (modalHideHud && r.HideWithHud) {
                return {UpperHudMatchOutcome::Drop, &r, 0.0F, 0.0F, true};
            }
            const bool wideOverlayActive =
                mUpperWideOverlaySeenThisPass || mUpperBottomDialogSeenThisPass || mUpperTopDialogSeenThisPass;
            if (hideHud && r.HideWithHud && !(r.SuppressDuringWideOverlay && wideOverlayActive)) {
                return {UpperHudMatchOutcome::Drop, &r, 0.0F, 0.0F, true};
            }
            if (r.SuppressDuringWideOverlay && wideOverlayActive) {
                continue;
            }
            if (r.Action == UpperHudAction::Suppress) {
                if (!r.RequiresLowerHudComposed || lowerComposed) {
                    return {UpperHudMatchOutcome::Drop, &r, 0.0F, 0.0F, false};
                }
                continue;
            }
            if (!relocateEnabled) {
                continue;
            }
            if (r.SuppressBelowTop > 0.0F && top > r.SuppressBelowTop) {
                return {UpperHudMatchOutcome::Drop, &r, 0.0F, 0.0F, false};
            }
            float nudgeX = 0.0F;
            float nudgeY = 0.0F;
            if (!EvaluateDialogReaction(r.DialogReaction, r.DialogNudgeX, r.DialogNudgeY,
                                        topDialog, bottomDialog, nudgeX, nudgeY)) {
                return {UpperHudMatchOutcome::Drop, &r, 0.0F, 0.0F, false};
            }
            return {UpperHudMatchOutcome::Relocate, &r, nudgeX, nudgeY, false};
        }
        return {};
    }

    void ApplyUpperHudRelocation(const CtrTitleProfile::UpperHudRegion& r,
                                 uint8_t projWideRow,
                                 bool isPerspective,
                                 float nudgeX = 0.0F,
                                 float nudgeY = 0.0F) noexcept {
        const float hudScale = HudScale();
        const CtrScreenPoint target = ScaleCtrHudCornerTarget(
            r.TargetX + nudgeX, r.TargetY + nudgeY, r.WideSide, hudScale);
        CtrUpperScreenPlacement placement{};
        placement.Moves = true;
        placement.Scale = r.Scale * hudScale;
        placement.AnchorX = r.AnchorX;
        placement.AnchorY = r.AnchorY;
        placement.TargetX = target.X;
        placement.TargetY = target.Y;
        placement.WideSide = r.WideSide;
        const auto placed = CtrUpperScreenViewportFor(
            placement, isPerspective ? mWideFactor : 1.0F);
        Sm3dlPicaViewportState viewport = mDecodedTracker.State().Viewport;
        viewport.CornerX = placed.CornerX;
        viewport.CornerY = placed.CornerY;
        viewport.HalfWidth = placed.HalfWidth;
        viewport.HalfHeight = placed.HalfHeight;
        mQueue.SetNextDrawViewport(viewport);
        {
            const float factor = isPerspective ? mWideFactor : 1.0F;
            const float effFactor = factor > 1.0F ? factor : 1.0F;
            const float halfUpper = kCtrUpperScreenWidth * 0.5F;
            const auto upperFloatAt = [&](float s) noexcept {
                const CtrScreenPoint t = ScaleCtrHudCornerTarget(
                    r.TargetX + nudgeX, r.TargetY + nudgeY, r.WideSide, s);
                const float sc = r.Scale * s;
                const float effTx = t.X + r.WideSide * (effFactor - 1.0F) * halfUpper;
                const float cx = kCtrUpperScreenHeight - t.Y - sc * (kCtrUpperScreenHeight - r.AnchorY);
                const float cy = (halfUpper - effTx - sc * (halfUpper - r.AnchorX)) / effFactor +
                                 halfUpper * (1.0F - sc);
                return std::array<float, 4>{kCtrTargetHalfWidth * sc, kCtrUpperTargetHalfHeight * sc, cx, cy};
            };
            StageHudViewportLinear(viewport, upperFloatAt(1.0F), upperFloatAt(0.75F), true);
        }
        if (isPerspective) {
            mQueue.SetNextDrawWidescreen(1U, 0.0F);
            mQueue.ScaleNextDrawVertexUniformRow(projWideRow, 1.0F / mWideFactor);
        } else {
            mQueue.SetNextDrawWidescreen(2U, -r.WideSide);
        }
        if (r.ClipToSourceRegion) {
            const auto clampPx = [](float v, float limit) -> uint16_t {
                return static_cast<uint16_t>(std::clamp(v, 0.0F, limit));
            };
            Sm3dlPicaScissorState clip{};
            clip.Mode = Sm3dlPicaScissorMode::Include;
            clip.X1 = clampPx(std::floor(kCtrUpperScreenHeight - r.SrcBottom),
                              kCtrUpperScreenHeight - 1.0F);
            clip.X2 = clampPx(std::ceil(kCtrUpperScreenHeight - r.SrcTop),
                              kCtrUpperScreenHeight - 1.0F);
            clip.Y1 = clampPx(std::floor(kCtrUpperScreenWidth - r.SrcRight),
                              kCtrUpperScreenWidth - 1.0F);
            clip.Y2 = clampPx(std::ceil(kCtrUpperScreenWidth - r.SrcLeft),
                              kCtrUpperScreenWidth - 1.0F);
            mQueue.SetNextDrawSourceClip(clip);
        }
        ++mStats.RelocatedUpperHudDraws;
    }

    [[nodiscard]] const CtrTitleProfile::LowerScreenAutoModeRule* ActiveSubtitleStripRule() const noexcept {
        const int active = mActiveAutoModeIndex.load(std::memory_order_relaxed);
        if (active < 0 || active >= static_cast<int>(mLowerAutoModeRuleCount)) {
            return nullptr;
        }
        const auto& rule = mLowerAutoModeRules[static_cast<size_t>(active)];
        if (rule.Action != LowerScreenAutoAction::SubtitleStrip || !rule.SubtitleSpec.Valid()) {
            return nullptr;
        }
        return &rule;
    }

    enum class UpperModalPanelOutcome : uint8_t {
        NoMatch = 0,
        Relocated = 1,
        Drop = 2,
    };

    UpperModalPanelOutcome TryApplyUpperModalPanelTransform(
        const std::array<uint32_t, 0x300>& registers,
        bool indexed,
        const Sm3dlPicaRegisterFile* pagedRegisters,
        float left, float right, float top, float bottom,
        uint8_t projWideRow, bool isPerspective) noexcept {
        if (!mUpperModalPanelTransform.Valid()) {
            return UpperModalPanelOutcome::NoMatch;
        }
        const uint8_t tab = mActiveModalTab.load(std::memory_order_relaxed);
        const bool tabMatches =
            tab < 8U && (mUpperModalPanelTransform.ActiveTabMask & static_cast<uint8_t>(1U << tab)) != 0U;
        const float drawW = right - left;
        const float drawH = bottom - top;
        if (!(drawW > 0.0F && drawH > 0.0F) || (drawW >= 390.0F && drawH >= 230.0F)) {
            return UpperModalPanelOutcome::NoMatch;
        }
        const auto& cfg = mUpperModalPanelTransform;
        constexpr float kTol = 2.5F;
        if (cfg.HasSuppressRect() &&
            (tabMatches ||
             (mUpperModalSuppressGracePasses > 0U && !mUpperBottomDialogSeenThisPass &&
              !mUpperBottomDialogActive.load(std::memory_order_relaxed)))) {
            if (left >= cfg.SuppressLeft - kTol && right <= cfg.SuppressRight + kTol &&
                top >= cfg.SuppressTop - kTol && bottom <= cfg.SuppressBottom + kTol) {
                if (tabMatches) {
                    mUpperModalSuppressGracePasses = cfg.SuppressExitGracePasses;
                }
                return UpperModalPanelOutcome::Drop;
            }
        }
        if (!tabMatches) {
            return UpperModalPanelOutcome::NoMatch;
        }
        if (left < cfg.SrcLeft - kTol || right > cfg.SrcRight + kTol ||
            top < cfg.SrcTop - kTol || bottom > cfg.SrcBottom + kTol) {
            return UpperModalPanelOutcome::NoMatch;
        }
        if (mUpperTransfersThisFrame == 0U &&
            drawW >= cfg.MinProbeWidth && drawH >= cfg.MinProbeHeight) {
            mUpperModalPanelSeenThisPass = true;
        }
        CtrUpperScreenPlacement placement{};
        placement.Moves = true;
        placement.Scale = cfg.Scale;
        placement.AnchorX = cfg.AnchorX;
        placement.AnchorY = cfg.AnchorY;
        placement.TargetX = cfg.TargetX;
        placement.TargetY = cfg.TargetY;
        placement.WideSide = cfg.WideSide;
        const auto placed = CtrUpperScreenViewportFor(
            placement, isPerspective ? mWideFactor : 1.0F);
        (void)EnsureScratchGroupsDecoded(
            CtrWidescreenMeasureDetail::kDirtyViewportScissor,
            registers, indexed, pagedRegisters);
        Sm3dlPicaViewportState viewport = mDecodedTracker.State().Viewport;
        viewport.CornerX = placed.CornerX;
        viewport.CornerY = placed.CornerY;
        viewport.HalfWidth = placed.HalfWidth;
        viewport.HalfHeight = placed.HalfHeight;
        mQueue.SetNextDrawViewport(viewport);
        if (isPerspective) {
            mQueue.SetNextDrawWidescreen(1U, 0.0F);
            mQueue.ScaleNextDrawVertexUniformRow(projWideRow, 1.0F / mWideFactor);
        } else {
            mQueue.SetNextDrawWidescreen(2U, -cfg.WideSide);
        }
        ++mStats.TransformedUpperDialogDraws;
        return UpperModalPanelOutcome::Relocated;
    }

    bool TryApplyUpperDialogTransform(const std::array<uint32_t, 0x300>& registers,
                                      bool indexed,
                                      const Sm3dlPicaRegisterFile* pagedRegisters,
                                      float left, float right, float top, float bottom,
                                      uint8_t projWideRow, bool isPerspective) noexcept {
        if (!mUpperDialogTransform.Valid()) {
            return false;
        }
        // Never slice centered confirmation / pause modals sitting over a dim
        // scrim or straddling the middle gap between top and bottom dialog bands.
        // A dialogue box as wide as the screen stays a dialogue over a
        // blended full-screen quad.
        // While the lower screen is a menu of its own (a file list, a
        // save prompt), a bar along the bottom belongs to that menu.
        const bool bandDialog = (mUpperBandDialogSeenThisPass ||
                                 mUpperBandDialogActive.load(std::memory_order_relaxed)) &&
                                !mLowerMenuShown.load(std::memory_order_relaxed);
        const bool centerModal = mUpperCenterModalSeenThisPass ||
                                 mUpperCenterModalActive.load(std::memory_order_relaxed);
        // When a centre popup (such as a map-unlock card) opens above an active
        // bottom dialogue banner, leave the centre card untransformed while
        // keeping the bottom dialogue band (top >= 108) compactly scaled.
        if (centerModal && !(bandDialog && top >= 108.0F)) {
            if (!bandDialog) {
                mUpperDialogTransformHeldThisPass = true;
            }
            return false;
        }
        // Keep bottom-band preview/status bars (top >= 120) compactly scaled
        // through full-screen 3D flyover crossfades and fade-in/out gaps while
        // a boot or file-select lower menu is active or warming up.
        const bool lowerMenuOrBootActive =
            mLowerMenuShown.load(std::memory_order_relaxed) ||
            mLowerAutoModalPending.load(std::memory_order_relaxed) ||
            mLastLowerTexturedDraws.load(std::memory_order_relaxed) >= 10U;
        const bool upper3dSceneRecent =
            mCurrentUpper3dSceneSeen ||
            mUpper3dSceneActive.load(std::memory_order_relaxed) ||
            mUpper3dSceneGracePasses > 0U;
        const bool keepLowerMenuBottomBar =
            lowerMenuOrBootActive && upper3dSceneRecent && top >= 120.0F;
        if (!bandDialog && !keepLowerMenuBottomBar &&
            (mUpperDimScrimSeenThisPass ||
             mUpperPauseDimActive.load(std::memory_order_relaxed))) {
            mUpperDialogTransformHeldThisPass = true;
            return false;
        }
        const float drawW = right - left;
        const float drawH = bottom - top;
        if (!(drawW > 0.0F && drawH > 0.0F) || (drawW >= 390.0F && drawH >= 230.0F)) {
            return false;
        }
        const auto& cfg = mUpperDialogTransform;
        constexpr float kTol = 2.5F;
        // A box of the pass before counts only when that pass was free to
        // move it: a bar that was held in place (under a menu's scrim) must
        // not shrink whatever is drawn in its area the frame after it goes.
        const bool carried = !mUpperDialogTransformHeldLastPass;
        const bool bottomActive =
            mUpperBottomDialogSeenThisPass ||
            (carried && (mUpperBottomDialogActive.load(std::memory_order_relaxed) ||
                         mUpperBottomDialogGracePasses > 0U));
        const bool topActive =
            cfg.ApplyToTopDialog && cfg.TopSrcBottom > cfg.TopSrcTop &&
            (mUpperTopDialogSeenThisPass ||
             (carried && (mUpperTopDialogActive.load(std::memory_order_relaxed) ||
                          mUpperTopDialogGracePasses > 0U)));
        float anchorY = 0.0F;
        float targetY = 0.0F;
        bool matched = false;
        const bool inChoiceBand =
            cfg.ChoiceSrcRight > cfg.ChoiceSrcLeft && cfg.ChoiceSrcBottom > cfg.ChoiceSrcTop &&
            left >= cfg.ChoiceSrcLeft - kTol && right <= cfg.ChoiceSrcRight + kTol &&
            top >= cfg.ChoiceSrcTop - kTol && bottom <= cfg.ChoiceSrcBottom + kTol &&
            (cfg.ChoiceMaxDrawHeight <= 0.0F || drawH <= cfg.ChoiceMaxDrawHeight);
        if (bottomActive &&
            ((left >= cfg.SrcLeft - kTol && right <= cfg.SrcRight + kTol &&
              top >= cfg.SrcTop - kTol && bottom <= cfg.SrcBottom + kTol) ||
             inChoiceBand)) {
            anchorY = cfg.AnchorY;
            targetY = cfg.TargetY;
            matched = true;
        } else if (topActive &&
                   ((left >= cfg.SrcLeft - kTol && right <= cfg.SrcRight + kTol &&
                     top >= cfg.TopSrcTop - kTol && bottom <= cfg.TopSrcBottom + kTol) ||
                    inChoiceBand)) {
            anchorY = cfg.TopAnchorY;
            targetY = cfg.TopTargetY;
            matched = true;
        }
        if (!matched) {
            return false;
        }
        CtrUpperScreenPlacement placement{};
        placement.Moves = true;
        placement.Scale = cfg.Scale;
        placement.AnchorX = cfg.AnchorX;
        placement.AnchorY = anchorY;
        placement.TargetX = cfg.TargetX;
        placement.TargetY = targetY;
        placement.WideSide = 0.0F;
        const auto placed = CtrUpperScreenViewportFor(
            placement, isPerspective ? mWideFactor : 1.0F);
        (void)EnsureScratchGroupsDecoded(
            CtrWidescreenMeasureDetail::kDirtyViewportScissor,
            registers, indexed, pagedRegisters);
        Sm3dlPicaViewportState viewport = mDecodedTracker.State().Viewport;
        viewport.CornerX = placed.CornerX;
        viewport.CornerY = placed.CornerY;
        viewport.HalfWidth = placed.HalfWidth;
        viewport.HalfHeight = placed.HalfHeight;
        mQueue.SetNextDrawViewport(viewport);
        if (isPerspective) {
            mQueue.SetNextDrawWidescreen(1U, 0.0F);
            mQueue.ScaleNextDrawVertexUniformRow(projWideRow, 1.0F / mWideFactor);
        } else {
            mQueue.SetNextDrawWidescreen(2U, 0.0F);
        }
        const float tLeft = cfg.TargetX + (left - cfg.AnchorX) * cfg.Scale;
        const float tRight = cfg.TargetX + (right - cfg.AnchorX) * cfg.Scale;
        const float tTop = targetY + (top - anchorY) * cfg.Scale;
        const float tBottom = targetY + (bottom - anchorY) * cfg.Scale;
        NoteUpperUiBounds(tLeft, tRight, tTop, tBottom, 0.0F);
        ++mStats.TransformedUpperDialogDraws;
        return true;
    }

    [[nodiscard]] bool IsUpperDimModalActive() const noexcept {
        // Only scale gameplay centred confirmation modals over a live 3D scene
        // (never 2D menus such as File Select, or screens with an active
        // upper/lower dialogue banner).
        const bool hasUpper3d =
            mCurrentUpper3dSceneSeen || mUpper3dSceneActive.load(std::memory_order_relaxed);
        if (!hasUpper3d) {
            return false;
        }
        const bool upperBandDialog =
            mUpperBandDialogSeenThisPass || mUpperBandDialogActive.load(std::memory_order_relaxed);
        if (upperBandDialog) {
            return false;
        }
        const bool dimScrim =
            mUpperDimScrimSeenThisPass || mUpperPauseDimActive.load(std::memory_order_relaxed);
        const bool centerModal =
            mUpperCenterModalSeenThisPass ||
            mUpperCenterModalActive.load(std::memory_order_relaxed);
        return dimScrim && centerModal;
    }

    bool TryApplyUpperDimModalTransform(const std::array<uint32_t, 0x300>& registers,
                                        bool indexed,
                                        const Sm3dlPicaRegisterFile* pagedRegisters,
                                        float left, float right, float top, float bottom,
                                        uint8_t projWideRow, bool isPerspective) noexcept {
        if (mUpperDimModalScale <= 0.0F || !IsUpperDimModalActive()) {
            return false;
        }
        const float drawW = right - left;
        const float drawH = bottom - top;
        if (!(drawW > 0.0F && drawH > 0.0F) || (drawW >= 390.0F && drawH >= 230.0F)) {
            return false;
        }
        // Keep narrow top-edge minigame timers and status counters pinned in
        // their steady top position during start-countdown banners.
        if (bottom <= 58.0F && drawW < 180.0F) {
            return false;
        }
        const float s = mUpperDimModalScale;
        const float cx = kCtrUpperScreenWidth * 0.5F;
        const float cy = kCtrUpperScreenHeight * 0.5F;
        CtrUpperScreenPlacement placement{};
        placement.Moves = true;
        placement.Scale = s;
        placement.AnchorX = cx;
        placement.AnchorY = cy;
        placement.TargetX = cx;
        placement.TargetY = cy;
        placement.WideSide = 0.0F;
        const auto placed = CtrUpperScreenViewportFor(
            placement, isPerspective ? mWideFactor : 1.0F);
        (void)EnsureScratchGroupsDecoded(
            CtrWidescreenMeasureDetail::kDirtyViewportScissor,
            registers, indexed, pagedRegisters);
        Sm3dlPicaViewportState viewport = mDecodedTracker.State().Viewport;
        viewport.CornerX = placed.CornerX;
        viewport.CornerY = placed.CornerY;
        viewport.HalfWidth = placed.HalfWidth;
        viewport.HalfHeight = placed.HalfHeight;
        mQueue.SetNextDrawViewport(viewport);
        if (isPerspective) {
            mQueue.SetNextDrawWidescreen(1U, 0.0F);
            mQueue.ScaleNextDrawVertexUniformRow(projWideRow, 1.0F / mWideFactor);
            ++mStats.UpperPerspectiveDraws;
        } else {
            mQueue.SetNextDrawWidescreen(2U, 0.0F);
            ++mStats.UpperOrthoCenteredDraws;
        }
        NoteUpperUiBounds(cx + (left - cx) * s, cx + (right - cx) * s,
                          cy + (top - cy) * s, cy + (bottom - cy) * s, 0.0F);
        return true;
    }

    [[nodiscard]] float EffectiveLowerTargetX(const CtrTitleProfile::LowerHudRegion& r) const noexcept {
        if (r.AlignXWhenRegionMask == 0U) {
            return r.TargetX;
        }
        const uint8_t activeMask =
            static_cast<uint8_t>(mCurrentLowerMatchedHudMask |
                                 mLastMatchedLowerHudMask.load(std::memory_order_relaxed));
        return (activeMask & r.AlignXWhenRegionMask) == 0U ? r.AbsentTargetX : r.TargetX;
    }

    [[nodiscard]] float EffectiveLowerTargetY(const CtrTitleProfile::LowerHudRegion& r) const noexcept {
        if (r.AlignWhenGroupAbsent == 0U) {
            return r.TargetY;
        }
        uint8_t groupMask = 0U;
        for (uint8_t i = 0U; i < mLowerHudRegionCount; ++i) {
            if (mLowerHudRegions[i].YieldGroup == r.AlignWhenGroupAbsent) {
                groupMask |= static_cast<uint8_t>(1U << i);
            }
        }
        if (groupMask == 0U) {
            return r.TargetY;
        }
        const uint8_t activeMask =
            static_cast<uint8_t>(mCurrentLowerMatchedHudMask |
                                 mLastMatchedLowerHudMask.load(std::memory_order_relaxed));
        return (activeMask & groupMask) == 0U ? r.AbsentTargetY : r.TargetY;
    }

    // Records overlap between a non-fullscreen upper-screen 2D UI draw and any
    // lifted LowerHudRegion configured with YieldToUpperUi (propagating across
    // non-zero YieldGroup peers atomically).
    void NoteUpperUiBounds(float left, float right, float top, float bottom,
                           float upperWideSide = 0.0F) noexcept {
        if (mLowerHudRegionCount == 0U || right <= left || bottom <= top) {
            return;
        }
        // Only record during the first upper-screen pass before composition.
        if (mUpperTransfersThisFrame != 0U) {
            return;
        }
        constexpr float kOverlapMargin = 2.0F;
        const float hudScale = HudScale();
        const float wideMargin = (mWideFactor - 1.0F) * 200.0F;
        const float uLeft = left + wideMargin * upperWideSide;
        const float uRight = right + wideMargin * upperWideSide;
        const bool topDialog = mUpperTopDialogActive.load(std::memory_order_relaxed);
        const bool bottomDialog = mUpperBottomDialogActive.load(std::memory_order_relaxed);
        for (uint8_t ri = 0U; ri < mLowerHudRegionCount; ++ri) {
            const auto& r = mLowerHudRegions[ri];
            if (!r.YieldToUpperUi) {
                continue;
            }
            float nudgeX = 0.0F;
            float nudgeY = 0.0F;
            if (!EvaluateDialogReaction(r.DialogReaction, r.DialogNudgeX, r.DialogNudgeY,
                                        topDialog, bottomDialog, nudgeX, nudgeY)) {
                continue;
            }
            const CtrScreenPoint target = ScaleCtrHudCornerTarget(
                EffectiveLowerTargetX(r) + nudgeX, EffectiveLowerTargetY(r) + nudgeY, r.WideSide, hudScale);
            const float scale = r.Scale * hudScale;
            const float dstShift = wideMargin * r.WideSide;
            const float dstLeft = target.X + (r.SrcLeft - r.AnchorX) * scale + dstShift;
            const float dstRight = target.X + (r.SrcRight - r.AnchorX) * scale + dstShift;
            const float dstTop = target.Y + (r.SrcTop - r.AnchorY) * scale;
            const float dstBottom = target.Y + (r.SrcBottom - r.AnchorY) * scale;
            if (uRight > dstLeft - kOverlapMargin && uLeft < dstRight + kOverlapMargin &&
                bottom > dstTop - kOverlapMargin && top < dstBottom + kOverlapMargin) {
                mCurrentUpperUiOverlapMask |= static_cast<uint8_t>(1U << ri);
                if (r.YieldGroup != 0U) {
                    for (uint8_t rj = 0U; rj < mLowerHudRegionCount; ++rj) {
                        if (mLowerHudRegions[rj].YieldGroup == r.YieldGroup) {
                            mCurrentUpperUiOverlapMask |= static_cast<uint8_t>(1U << rj);
                        }
                    }
                }
            }
        }
    }

    void UpdateLowerClassifiers(uint32_t draws, uint8_t matchedHudMask,
                                uint8_t autoProbeHits, uint8_t quickTapProbeHits) noexcept {
        if (mLowerAutoModeRuleCount > 0U) {
            int rawWinner = -1;
            for (uint8_t i = 0U; i < mLowerAutoModeRuleCount; ++i) {
                const auto& rule = mLowerAutoModeRules[i];
                const bool needsProbe = rule.HasProbeRect() || rule.RequiredTextureWidth != 0U ||
                                        rule.RequiredTextureHeight != 0U;
                const bool probeOk = !needsProbe || ((autoProbeHits & static_cast<uint8_t>(1U << i)) != 0U);
                const bool hudOk = !rule.RequireNoLowerHudMatch || (matchedHudMask == 0U);
                const bool upperOverlayOk =
                    !rule.RequireNoUpperOverlay ||
                    (!mUpperWideOverlayActive.load(std::memory_order_relaxed) &&
                     !mUpperBottomDialogActive.load(std::memory_order_relaxed) &&
                     !mUpperTopDialogActive.load(std::memory_order_relaxed));
                const bool countOk = draws >= rule.MinTexturedDraws && draws <= rule.MaxTexturedDraws;
                const bool upperOverlayPresentOk =
                    !rule.RequireUpperOverlay || mUpperWideOverlayActive.load(std::memory_order_relaxed);
                if (rule.Valid() && probeOk && hudOk && upperOverlayOk && upperOverlayPresentOk && countOk) {
                    rawWinner = static_cast<int>(i);
                    break;
                }
            }
            int active = mActiveAutoModeIndex.load(std::memory_order_relaxed);
            for (uint8_t i = 0U; i < mLowerAutoModeRuleCount; ++i) {
                if (static_cast<int>(i) == rawWinner) {
                    if (mAutoModeEnterStreaks[i] < 255U) ++mAutoModeEnterStreaks[i];
                    mAutoModeExitStreaks[i] = 0U;
                } else {
                    mAutoModeEnterStreaks[i] = 0U;
                    if (static_cast<int>(i) == active && mAutoModeExitStreaks[i] < 255U) {
                        ++mAutoModeExitStreaks[i];
                    }
                }
            }
            if (active >= 0 && active < static_cast<int>(mLowerAutoModeRuleCount)) {
                const auto& activeRule = mLowerAutoModeRules[active];
                const bool fastHudExit =
                    activeRule.RequireNoLowerHudMatch && matchedHudMask != 0U;
                const bool fastFullMenuExit =
                    activeRule.Action == LowerScreenAutoAction::SubtitleStrip &&
                    !activeRule.HoldsOffAutoModal &&
                    draws > activeRule.MaxTexturedDraws;
                const uint8_t exitNeed =
                    (fastHudExit || fastFullMenuExit) ? 1U : std::max<uint8_t>(1U, activeRule.ExitStreak);
                if (mAutoModeExitStreaks[active] >= exitNeed) {
                    mAutoModeExitStreaks[active] = 0U;
                    active = -1;
                }
            }
            if (rawWinner >= 0 && rawWinner != active) {
                const bool blockedSubtitlePreempt =
                    active >= 0 &&
                    mLowerAutoModeRules[active].Action == LowerScreenAutoAction::AutoModal &&
                    mLowerAutoModeRules[rawWinner].Action == LowerScreenAutoAction::SubtitleStrip;
                const bool blockedModalPreempt =
                    active >= 0 && mLowerAutoModeRules[active].HoldsOffAutoModal &&
                    mLowerAutoModeRules[active].Action == LowerScreenAutoAction::SubtitleStrip &&
                    mLowerAutoModeRules[rawWinner].Action == LowerScreenAutoAction::AutoModal;
                if (!blockedSubtitlePreempt && !blockedModalPreempt) {
                    const uint8_t enterNeed = std::max<uint8_t>(1U, mLowerAutoModeRules[rawWinner].EnterStreak);
                    if (mAutoModeEnterStreaks[rawWinner] >= enterNeed) {
                        if (active >= 0) {
                            mAutoModeExitStreaks[active] = 0U;
                        }
                        active = rawWinner;
                    }
                }
            }
            mActiveAutoModeIndex.store(active, std::memory_order_relaxed);
            const auto isModalRule = [&](int index) noexcept {
                return index >= 0 && index < static_cast<int>(mLowerAutoModeRuleCount) &&
                       mLowerAutoModeRules[index].Action == LowerScreenAutoAction::AutoModal;
            };
            bool autoModalPending = false;
            for (uint8_t i = 0U; i < mLowerAutoModeRuleCount; ++i) {
                if (mLowerAutoModeRules[i].Action == LowerScreenAutoAction::AutoModal &&
                    mAutoModeEnterStreaks[i] > 0U) {
                    autoModalPending = true;
                    break;
                }
            }
            mLowerAutoModalPending.store(autoModalPending, std::memory_order_relaxed);
            mLowerMenuShown.store(isModalRule(rawWinner) || isModalRule(active), std::memory_order_relaxed);
        }

        if (mLowerQuickTapRuleCount > 0U) {
            int rawWinner = -1;
            for (uint8_t i = 0U; i < mLowerQuickTapRuleCount; ++i) {
                const auto& rule = mLowerQuickTapRules[i];
                const bool probeOk = !rule.HasProbeRect() || ((quickTapProbeHits & static_cast<uint8_t>(1U << i)) != 0U);
                const bool hudOk = !rule.RequireNoLowerHudMatch || (matchedHudMask == 0U);
                const bool countOk = draws >= rule.MinTotalDraws && draws <= rule.MaxTotalDraws;
                if (rule.Valid() && probeOk && hudOk && countOk) {
                    rawWinner = static_cast<int>(i);
                    break;
                }
            }
            int active = mActiveQuickTapIndex.load(std::memory_order_relaxed);
            for (uint8_t i = 0U; i < mLowerQuickTapRuleCount; ++i) {
                if (static_cast<int>(i) == rawWinner) {
                    if (mQuickTapEnterStreaks[i] < 255U) ++mQuickTapEnterStreaks[i];
                    mQuickTapExitStreaks[i] = 0U;
                } else {
                    mQuickTapEnterStreaks[i] = 0U;
                    if (static_cast<int>(i) == active && mQuickTapExitStreaks[i] < 255U) {
                        ++mQuickTapExitStreaks[i];
                    }
                }
            }
            if (active >= 0 && active < static_cast<int>(mLowerQuickTapRuleCount)) {
                const uint8_t exitNeed = std::max<uint8_t>(1U, mLowerQuickTapRules[active].ExitStreak);
                if (mQuickTapExitStreaks[active] >= exitNeed) {
                    mQuickTapExitStreaks[active] = 0U;
                    active = -1;
                }
            }
            if (rawWinner >= 0 && rawWinner != active) {
                const uint8_t enterNeed = std::max<uint8_t>(1U, mLowerQuickTapRules[rawWinner].EnterStreak);
                if (mQuickTapEnterStreaks[rawWinner] >= enterNeed) {
                    if (active >= 0) {
                        mQuickTapExitStreaks[active] = 0U;
                    }
                    active = rawWinner;
                }
            }
            mActiveQuickTapIndex.store(active, std::memory_order_relaxed);
        }
    }

    void StageHudViewportLinear(const Sm3dlPicaViewportState& expectedViewport,
                                const std::array<float, 4>& vpAt1,
                                const std::array<float, 4>& vpAt075,
                                bool hideable) noexcept {
        constexpr float kInvDelta = 1.0F / (1.0F - 0.75F);
        const bool scales =
            std::fabs(vpAt1[0] - vpAt075[0]) > 1.0e-4F ||
            std::fabs(vpAt1[1] - vpAt075[1]) > 1.0e-4F ||
            std::fabs(vpAt1[2] - vpAt075[2]) > 1.0e-4F ||
            std::fabs(vpAt1[3] - vpAt075[3]) > 1.0e-4F;
        if (!scales && !hideable) return;
        CtrHudViewportTag tag{};
        tag.ExpectedViewport = expectedViewport;
        tag.Linear.Active = true;
        tag.Linear.Hideable = hideable;
        tag.Linear.MaxScale = kCtrHudMaxScale;
        tag.Linear.RefHalfWidth = vpAt1[0];
        tag.Linear.RefHalfHeight = vpAt1[1];
        tag.Linear.RefCornerX = vpAt1[2];
        tag.Linear.RefCornerY = vpAt1[3];
        if (scales) {
            tag.Linear.SlopeHalfWidth = (vpAt1[0] - vpAt075[0]) * kInvDelta;
            tag.Linear.SlopeHalfHeight = (vpAt1[1] - vpAt075[1]) * kInvDelta;
            tag.Linear.SlopeCornerX = (vpAt1[2] - vpAt075[2]) * kInvDelta;
            tag.Linear.SlopeCornerY = (vpAt1[3] - vpAt075[3]) * kInvDelta;
        }
        mStagedHudViewportTag = tag;
    }

    template <typename RawSubmitFn>
    bool ForwardDrawToQueue(RawSubmitFn&& rawSubmit, std::string* error) {
        bool pushedTag = false;
        const uint64_t ordinal = mSubmittedDrawOrdinal;
        if (mStagedHudViewportTag.has_value()) {
            std::lock_guard guard(mHudTagMutex);
            if (mPendingHudTags.size() >= 1024U) {
                mPendingHudTags.pop_front();
            }
            CtrHudViewportTag tag = *mStagedHudViewportTag;
            tag.Epoch = mHudTagEpoch.load(std::memory_order_relaxed);
            tag.DrawOrdinal = ordinal;
            mPendingHudTags.push_back(tag);
            pushedTag = true;
        }
        mStagedHudViewportTag.reset();
        mDecodedTracker.ApplyForNextSubmit(mQueue);
        if (!rawSubmit(error)) {
            if (pushedTag) {
                std::lock_guard guard(mHudTagMutex);
                if (!mPendingHudTags.empty() && mPendingHudTags.back().DrawOrdinal == ordinal) {
                    mPendingHudTags.pop_back();
                }
            }
            return false;
        }
        ++mSubmittedDrawOrdinal;
        return true;
    }

    Sm3dlNativePicaSubmissionQueue& mQueue;
    const Sm3dlPicaPhysicalMemoryView& mMemory;
    float mWideFactor = 1.0F;
    CtrWidescreenFilterStats mStats{};
    std::vector<CachedProjection> mProjectionCache;
    size_t mLastProjectionIndex = 0U;
    size_t mProjectionCacheNext = 0U;
    CtrWidescreenMeasureDetail::DecodedStateTracker<Sm3dlPicaDecodedDrawState> mDecodedTracker{};
    CtrWidescreenMeasureDetail::NdcBoundsMemoCache mMeasureMemo{};
    uint64_t mMemoFrameCounter = 0U;
    std::array<uint32_t, 0x300> mScratchRegisters{};
    std::array<std::array<float, 4>, 96> mScratchFloatUniforms{};
    std::array<CtrTitleProfile::LowerHudRegion, CtrTitleProfile::kMaxLowerHudRegions> mLowerHudRegions{};
    uint8_t mLowerHudRegionCount = 0U;
    uint32_t mLowerHudMinLowerDraws = 0U;
    bool mLowerHudRequiresUpper3dScene = false;
    float mUpperDimModalScale = 0.0F;
    std::atomic<bool> mLowerPopupTransformSuppressed{false};
    std::array<CtrTitleProfile::LowerDrawProbe, CtrTitleProfile::kMaxLowerDrawProbes> mLowerDrawProbes{};
    uint8_t mLowerDrawProbeCount = 0U;
    std::array<uint64_t, CtrTitleProfile::kMaxLowerProbeQuads> mCurrentLowerProbeQuads{};
    uint8_t mCurrentLowerProbeQuadCount = 0U;
    std::array<std::atomic<uint64_t>, CtrTitleProfile::kMaxLowerProbeQuads> mLastLowerProbeQuads{};
    std::atomic<uint8_t> mLastLowerProbeQuadCount{0U};
    std::vector<std::array<float, 2>> mLowerProbePoints;
    static constexpr uint32_t kComposedLowerScratchColorPhys = 0x18600000U;
    std::atomic<bool> mLowerHudComposeEnabled{false};
    std::atomic<bool> mPreserveLowerScreenDuringCompose{false};
    std::array<CtrTitleProfile::UpperHudRegion, CtrTitleProfile::kMaxUpperHudRegions> mUpperHudRegions{};
    uint8_t mUpperHudRegionCount = 0U;
    std::array<CtrTitleProfile::UpperDrawProbe, CtrTitleProfile::kMaxUpperDrawProbes> mUpperDrawProbes{};
    uint8_t mUpperDrawProbeCount = 0U;
    uint8_t mCurrentUpperProbeMask = 0U;
    uint8_t mLastUpperProbeMask = 0U;
    CtrTitleProfile::LowerPopupTransform mLowerPopupTransform{};
    bool mCurrentLowerPopupActive = false;
    float mCurrentLowerPopupSrcLeft = 0.0F;
    float mCurrentLowerPopupSrcTop = 0.0F;
    float mCurrentLowerPopupSrcRight = 0.0F;
    float mCurrentLowerPopupSrcBottom = 0.0F;
    float mCurrentLowerPopupDstLeft = 0.0F;
    float mCurrentLowerPopupDstTop = 0.0F;
    float mCurrentLowerPopupDstRight = 0.0F;
    float mCurrentLowerPopupDstBottom = 0.0F;
    bool mPrevLowerPopupActive = false;
    float mPrevLowerPopupSrcLeft = 0.0F;
    float mPrevLowerPopupSrcTop = 0.0F;
    float mPrevLowerPopupSrcRight = 0.0F;
    float mPrevLowerPopupSrcBottom = 0.0F;
    float mPrevLowerPopupDstLeft = 0.0F;
    float mPrevLowerPopupDstTop = 0.0F;
    float mPrevLowerPopupDstRight = 0.0F;
    float mPrevLowerPopupDstBottom = 0.0F;
    std::atomic<uint64_t> mLastLowerPopupSrcPacked{0U};
    std::atomic<uint64_t> mLastLowerPopupDstPacked{0U};
    std::atomic<uint8_t> mLowerHudAbsentFrames{255U};
    std::atomic<bool> mUpperHudRelocateEnabled{true};
    CtrTitleProfile::UpperDialogTransform mUpperDialogTransform{};
    CtrTitleProfile::UpperModalPanelTransform mUpperModalPanelTransform{};
    std::atomic<uint8_t> mActiveModalTab{0xFFU};
    std::atomic<bool> mLowerSubtitleComposeExplicit{false};
    std::atomic<bool> mLowerSubtitleComposeEnabled{true};
    std::atomic<bool> mHideHud{false};
    std::atomic<bool> mModalHideUpperHud{false};
    std::array<CtrTitleProfile::LowerScreenAutoModeRule, CtrTitleProfile::kMaxLowerAutoModeRules> mLowerAutoModeRules{};
    uint8_t mLowerAutoModeRuleCount = 0U;
    std::array<CtrTitleProfile::LowerQuickTapRule, CtrTitleProfile::kMaxLowerQuickTapRules> mLowerQuickTapRules{};
    uint8_t mLowerQuickTapRuleCount = 0U;
    std::atomic<float> mHudScale{1.0F};
    std::atomic<bool> mFilterSkipsRightEye{false};
    bool mDebugLog = false;
    bool mDebugDumpThisPass = false;
    uint32_t mDebugDumpsRemaining = 6U;
    uint64_t mLowerTransferCount = 0U;
    uint32_t mUpperTransfersThisFrame = 0U;
    uint32_t mUpperTransfersPerFrame = 0U;
    int32_t mLowerBaseCornerX = 0;
    int32_t mLowerBaseCornerY = 0;
    std::optional<uint32_t> mLastUpperColorPhys;
    std::optional<uint32_t> mLowerPassColorPhys;
    bool mSawLowerPassToSameTarget = false;
    std::optional<Sm3dlPicaDisplayTransfer> mWithheldUpperTransfer;
    uint32_t mComposedColorPhys = 0U;
    bool mHeldFillActive = false;
    bool mComposingLowerPass = false;
    bool mComposedLowerScratchDrawn = false;
    bool mEmittedSubtitleScrimThisPass = false;
    float mSubtitleScrimFade = 0.0F;
    bool mSkippingRightEye = false;
    uint32_t mRightEyeSkipInputAddr = 0U;
    bool mUpperWideOverlaySeenThisPass = false;
    bool mUpperBottomDialogSeenThisPass = false;
    bool mUpperTopDialogSeenThisPass = false;
    bool mUpperModalPanelSeenThisPass = false;
    uint8_t mUpperModalSuppressGracePasses = 0U;
    bool mUpperDimScrimSeenThisPass = false;
    bool mUpperPauseMenuSeenThisPass = false;
    bool mUpperCenterModalSeenThisPass = false;
    bool mUpperBandDialogSeenThisPass = false;
    std::atomic<bool> mUpperBandDialogActive{false};
    bool mUpperDialogTransformHeldThisPass = false;
    bool mUpperDialogTransformHeldLastPass = false;
    uint8_t mUpperBottomDialogGracePasses = 0U;
    uint8_t mUpperTopDialogGracePasses = 0U;
    // The lower screen fits (or is shown by) an AutoModal rule.
    std::atomic<bool> mLowerMenuShown{false};
    std::atomic<bool> mUpperWideOverlayActive{false};
    std::atomic<bool> mUpperBottomDialogActive{false};
    std::atomic<bool> mUpperTopDialogActive{false};
    std::atomic<bool> mUpperModalPanelActive{false};
    std::atomic<bool> mUpperPauseDimActive{false};
    uint8_t mUpperPauseDimStreak = 0U;
    std::atomic<bool> mUpperCenterModalActive{false};
    std::array<Upper3dSceneProjection, 8> mCurrentUpper3dProjections{};
    uint8_t mCurrentUpper3dProjectionCount = 0U;
    std::array<Upper3dSceneProjection, 8> mPrevUpper3dProjections{};
    uint8_t mPrevUpper3dProjectionCount = 0U;
    uint8_t mCurrentUpperUiOverlapMask = 0U;
    uint8_t mPrevUpperUiOverlapMask = 0U;
    uint8_t mComposedUpperUiOverlapMask = 0U;
    uint8_t mComposedUpperUiSustainedMask = 0U;
    std::atomic<uint64_t> mLastLowerTouchPacked{0U};
    uint32_t mCurrentLowerTexturedDraws = 0U;
    uint32_t mCurrentLowerNonBackdropDraws = 0U;
    uint8_t mCurrentLowerMatchedHudMask = 0U;
    uint8_t mCurrentLowerHudPresenceMask = 0U;
    uint8_t mCurrentAutoModeProbeHits = 0U;
    uint8_t mCurrentQuickTapProbeHits = 0U;
    uint8_t mCurrentSubtitleContentMask = 0U;
    std::array<float, CtrTitleProfile::kMaxLowerAutoModeRules> mCurrentSubtitleMinTop{};
    std::array<float, CtrTitleProfile::kMaxLowerAutoModeRules> mCurrentSubtitleMaxBottom{};
    std::array<float, CtrTitleProfile::kMaxLowerAutoModeRules> mCurrentSubtitleRawMaxBottom{};
    std::array<float, CtrTitleProfile::kMaxLowerAutoModeRules> mSubtitleLastRawBottomY{};
    std::atomic<bool> mLowerAutoModalPending{false};
    std::atomic<uint32_t> mLastLowerTexturedDraws{0U};
    std::atomic<uint32_t> mLastLowerNonBackdropDraws{0U};
    std::atomic<uint8_t> mLastMatchedLowerHudMask{0U};
    std::atomic<uint8_t> mLastLowerHudPresenceMask{0U};
    std::array<uint8_t, CtrTitleProfile::kMaxLowerAutoModeRules> mAutoModeEnterStreaks{};
    std::array<uint8_t, CtrTitleProfile::kMaxLowerAutoModeRules> mAutoModeExitStreaks{};
    std::array<uint8_t, CtrTitleProfile::kMaxLowerQuickTapRules> mQuickTapEnterStreaks{};
    std::array<uint8_t, CtrTitleProfile::kMaxLowerQuickTapRules> mQuickTapExitStreaks{};
    std::atomic<int> mActiveAutoModeIndex{-1};
    std::atomic<int> mActiveQuickTapIndex{-1};
    std::atomic<bool> mSubtitleStripHasContent{false};
    std::atomic<float> mSubtitleStripTopY{0.0F};
    std::atomic<float> mSubtitleStripBottomY{0.0F};
    std::atomic<bool> mLowerHasContent{false};
    std::atomic<bool> mSawNonEmptyLowerTransfer{false};
    std::atomic<bool> mSawUpper3dSceneDraw{false};
    std::atomic<bool> mUpper3dSceneActive{false};
    bool mCurrentUpper3dSceneSeen = false;
    uint8_t mUpper3dSceneGracePasses = 0U;
    std::atomic<uint32_t> mEmptyLowerTransferStreak{0U};
    std::atomic<uint64_t> mHudTagEpoch{1U};
    uint64_t mSubmittedDrawOrdinal = 0U;
    std::optional<CtrHudViewportTag> mStagedHudViewportTag;
    mutable std::mutex mHudTagMutex;
    std::deque<CtrHudViewportTag> mPendingHudTags;
};

#endif // !defined(CTR_WIDESCREEN_FILTER_DETAIL_ONLY)

} // namespace Sm3dlNativeGame
