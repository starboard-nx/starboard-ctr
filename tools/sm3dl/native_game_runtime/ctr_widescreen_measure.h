#pragma once

// Heavy vertex attribute fetcher, CPU vertex-program NDC bounds evaluator, and
// memoization cache used by CtrWidescreenFilter (compiled in ctr_widescreen_measure.cpp
// and in standalone ctr_widescreen_frustum_tests.cpp).

#include "ctr_widescreen_measure_types.h"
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

struct NoOpBeforeFullScan {
    constexpr void operator()() const noexcept {}
};

// Fast per-draw NDC bounds measurement using one hoisted
// PicaVertexProgramOutputSession, batched vertex/index memory spans, static
// and draw-refined affine shortcuts (covering 1D-monotone 2D/UI, rotated
// affine 2D/UI, rigid perspective 3D, and grouped MOVA sprite shaders), and
// live-register deduplication for general shaders.
template <typename StateT, typename MemoryT, typename BeforeFullScanFn = NoOpBeforeFullScan>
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
    uint16_t* liveInputMaskOut = nullptr,
    bool requireConstantW = false,
    uint32_t* pathBitOut = nullptr,
    BeforeFullScanFn&& beforeFullScan = {}) {
    if (pathBitOut != nullptr) {
        *pathBitOut = 0U;
    }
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
    bool localFetcherNeedsBatch = false;
    if (!hasCompactIn && fetcherPtr == nullptr) {
        localFetcher.Init(defaultAttrs, state, /*needFullBase=*/true);
        if (localFetcher.InvalidLayout) {
            return empty;
        }
        if (requireConstantW && vertexCount > 16U) {
            // Defer scanning all indices/bounds until the tiny 5-vertex
            // constant-W probe below confirms W does not vary across the draw.
            localFetcherNeedsBatch = true;
        } else {
            localFetcher.PrepareBatch(state, memory, vertexCount);
        }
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
    // Early streaming constant-W probe for large uncached draws (> 16 vertices):
    // perspective 3D draws vary clip.w immediately across spread sample vertices,
    // avoiding scanning all indices and fetching up to 1,536 vertices into
    // scratchActiveInputs before discovering NonConstantW.
    if (requireConstantW && activeCompact == nullptr && fetcherPtr != nullptr &&
        vertexCount > 16U) {
        const size_t regCount = fetcherPtr->ActiveRegCount;
        if (regCount <= 16U) {
            // Spread probe indices across the full vertex range instead of
            // clustering 0, 1, 2 on the same initial triangle.
            const std::array<uint32_t, 5> probeIdx{
                0U, vertexCount / 4U, vertexCount / 2U, (vertexCount * 3U) / 4U,
                vertexCount - 1U};
            std::array<std::array<float, 4>, 16> probeRow{};
            float minW = 0.0F;
            float maxW = 0.0F;
            bool anyProbe = false;
            for (const uint32_t idx : probeIdx) {
                uint32_t vertex = 0U;
                if (!fetcherPtr->VertexIndex(state, memory, idx, vertex) ||
                    !fetcherPtr->FetchActive(defaultAttrs, state, memory, vertex,
                                             probeRow.data())) {
                    return empty;
                }
                for (size_t s = 0U; s < regCount; ++s) {
                    evalInputs[fetcherPtr->ActiveRegs[s]] = probeRow[s];
                }
                std::array<float, 4> clip{};
                if (!runEval(clip)) {
                    return empty;
                }
                float ndcX = 0.0F;
                float ndcY = 0.0F;
                if (!evalClipNdc(clip, ndcX, ndcY)) {
                    // A successful shader evaluation yielding w <= 0 or non-finite
                    // clip coordinates is unconditionally invalid regardless of
                    // requireConstantW; flush exact read uniforms so the memo can
                    // certify InvalidClip without conflating it with NonConstantW.
                    empty.ConstantW = false;
                    session.FlushReads();
                    empty.InvalidClip = true;
                    if (pathBitOut != nullptr) {
                        *pathBitOut = kMeasurePathProbeInvalidClip;
                    }
                    return empty;
                }
                const float w = clip[posW];
                if (!anyProbe) {
                    minW = maxW = w;
                    anyProbe = true;
                } else {
                    minW = std::min(minW, w);
                    maxW = std::max(maxW, w);
                    if ((maxW - minW) > 1.0e-3F * std::max(1.0F, maxW)) {
                        empty.ConstantW = false;
                        // Every Eval() above recorded all static and dynamic
                        // float uniforms read along the executed probe paths
                        // (including MOVA and branched shaders), so flushing
                        // them yields an exact soundness certificate for this
                        // NonConstantW rejection.
                        session.FlushReads();
                        empty.NonConstantW = true;
                        if (pathBitOut != nullptr) {
                            *pathBitOut = kMeasurePathProbeNonConstantW;
                        }
                        return empty;
                    }
                }
            }
            for (auto& reg : evalInputs) {
                reg = {0.0F, 0.0F, 0.0F, 1.0F};
            }
        }
        beforeFullScan();
        if (localFetcherNeedsBatch) {
            localFetcher.PrepareBatch(state, memory, vertexCount);
            localFetcherNeedsBatch = false;
        }
    } else {
        beforeFullScan();
    }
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
                if (!wConst && requireConstantW) {
                    empty.ConstantW = false;
                    if (!slice->HasMova) {
                        if (uniformReads != nullptr) {
                            (*uniformReads)[0] |= slice->StaticUniformReads[0];
                            (*uniformReads)[1] |= slice->StaticUniformReads[1];
                        }
                        empty.NonConstantW = true;
                    }
                    if (pathBitOut != nullptr) {
                        *pathBitOut = kMeasurePathAffine;
                    }
                    return empty;
                }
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
                            if (pathBitOut != nullptr) {
                                *pathBitOut = kMeasurePathAffine;
                            }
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
                            if (pathBitOut != nullptr) {
                                *pathBitOut = kMeasurePathAffine;
                            }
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
                                        if (pathBitOut != nullptr) {
                                            *pathBitOut = kMeasurePathAffine;
                                        }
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
                                            if (pathBitOut != nullptr) {
                                                *pathBitOut = kMeasurePathAffine;
                                            }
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
            constexpr size_t kMaxAddrGroups = 32U;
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
                            if (pathBitOut != nullptr) {
                                *pathBitOut = kMeasurePathFixedAddrAffine;
                            }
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
            if (!evalClipNdc(clip, ndcX, ndcY)) {
                empty.ConstantW = false;
                session.FlushReads();
                empty.InvalidClip = true;
                if (pathBitOut != nullptr) {
                    *pathBitOut = kMeasurePathFastDedup3;
                }
                return empty;
            }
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
                if (requireConstantW && (maxW - minW) > 1.0e-3F * std::max(1.0F, maxW)) {
                    empty.ConstantW = false;
                    session.FlushReads();
                    empty.NonConstantW = true;
                    if (pathBitOut != nullptr) {
                        *pathBitOut = kMeasurePathFastDedup3;
                    }
                    return empty;
                }
            }
        }
        bounds.Valid = any;
        bounds.ConstantW = any && ((maxW - minW) <= 1.0e-3F * std::max(1.0F, maxW));
        if (pathBitOut != nullptr) {
            *pathBitOut = kMeasurePathFastDedup3;
        }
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
        if (!evalClipNdc(clip, ndcX, ndcY)) {
            empty.ConstantW = false;
            session.FlushReads();
            empty.InvalidClip = true;
            if (pathBitOut != nullptr) {
                *pathBitOut = kMeasurePathStreaming4;
            }
            return empty;
        }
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
            if (requireConstantW && (maxW - minW) > 1.0e-3F * std::max(1.0F, maxW)) {
                empty.ConstantW = false;
                session.FlushReads();
                empty.NonConstantW = true;
                if (pathBitOut != nullptr) {
                    *pathBitOut = kMeasurePathStreaming4;
                }
                return empty;
            }
        }
    }
    bounds.Valid = any;
    bounds.ConstantW = any && ((maxW - minW) <= 1.0e-3F * std::max(1.0F, maxW));
    if (pathBitOut != nullptr) {
        *pathBitOut = kMeasurePathStreaming4;
    }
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

template <typename StateT, typename MemoryT>
[[nodiscard]] bool MeasureVertexColorMaxAlphaUncached(
    const StateT& state,
    const MemoryT& memory,
    const ShaderProgramView& shaderView,
    const std::array<std::array<float, 4>, 16>& defaultAttrs,
    const PositionRegInfo& colorInfo,
    std::array<float, 4>& outColor) {
    const uint32_t vertexCount = state.VertexInput.VertexCount;
    if (!colorInfo.Found || vertexCount == 0U || vertexCount > kMaxMeasuredVertices ||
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
    if (!session.Init(cpuIn, colorInfo.Register)) {
        return false;
    }
    DrawVertexFetcher fetcher;
    fetcher.Init(defaultAttrs, state, /*needFullBase=*/true);
    if (fetcher.InvalidLayout) {
        return false;
    }
    const uint32_t sampleCount = std::min<uint32_t>(vertexCount, 6U);
    fetcher.PrepareBatch(state, memory, sampleCount);
    std::array<std::array<float, 4>, 16> evalInputs{};
    for (auto& reg : evalInputs) reg = {0.0F, 0.0F, 0.0F, 1.0F};
    bool anyValid = false;
    std::array<float, 4> best{0.0F, 0.0F, 0.0F, 0.0F};
    for (uint32_t index = 0U; index < sampleCount; ++index) {
        uint32_t vertex = 0U;
        std::array<float, 4> raw{};
        if (!fetcher.VertexIndex(state, memory, index, vertex) ||
            !fetcher.Fetch(defaultAttrs, state, memory, vertex, evalInputs) ||
            !session.Eval(evalInputs, raw)) {
            continue;
        }
        std::array<float, 4> rgba{
            std::clamp(raw[colorInfo.Component[0]], 0.0F, 1.0F),
            std::clamp(raw[colorInfo.Component[1]], 0.0F, 1.0F),
            std::clamp(raw[colorInfo.Component[2]], 0.0F, 1.0F),
            std::clamp(raw[colorInfo.Component[3]], 0.0F, 1.0F),
        };
        if (!std::isfinite(rgba[0]) || !std::isfinite(rgba[1]) ||
            !std::isfinite(rgba[2]) || !std::isfinite(rgba[3])) {
            continue;
        }
        if (!anyValid || rgba[3] > best[3]) {
            best = rgba;
            anyValid = true;
        }
    }
    if (!anyValid) {
        return false;
    }
    outColor = best;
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
        mLargeRawNextSlot = 0U;
        for (auto& lr : mLargeRawMemo) {
            lr.Valid = false;
            lr.FrameState = 0U;
            lr.TotalRawBytes = 0U;
            lr.RawBytes.clear();
            lr.ReadUniformValues.clear();
            lr.StoredProgramWords.clear();
            lr.StoredSwizzleWords.clear();
        }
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
        uint32_t* evalCountOut = nullptr,
        bool requireConstantW = false) {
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
        const bool smallDraw = input.VertexCount <= kMaxContentMemoVertices;
        bool largeMetaValid = !smallDraw;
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

        uint16_t genMismatchSlot = IndexT::kEmpty;
        uint64_t genMismatchCert = 0U;
        uint64_t genMismatchIdxGen = 0U;
        std::array<uint64_t, kMaxVersionLoaders> genMismatchLoaderGens{};
        bool genMismatchCertifiable = false;

        if (versionEligible || largeMetaValid) {
            const uint32_t* loaderRegs = &registers[0x203U];
            for (size_t l = 0U; l < 12U; ++l, loaderRegs += 3U) {
                const uint32_t w2 = loaderRegs[2U];
                if ((w2 & 0xF0000000U) == 0U || (w2 & 0x00FF0000U) == 0U) continue;
                if (activeLoaderCount >= kMaxVersionLoaders) {
                    versionEligible = false;
                    largeMetaValid = false;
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
        if (versionEligible || largeMetaValid) {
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
        }
        if (versionEligible) {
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
                if ((!requireConstantW && memo.Bounds.NonConstantW) ||
                    (memo.FirstReadRow != 0xFFU &&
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
        // For large requireConstantW draws (> kMaxContentMemoVertices), defer
        // PrepareBatch and RangeWriteGeneration until AFTER the 5-vertex spread
        // constant-W probe survives so perspective 3D draws never pay for
        // scanning all indices or sampling write generations (and probe
        // rejections are NOT memoized because data write gens were not sampled).
        const bool deferLargeBatchForProbe =
            !smallDraw && requireConstantW && !fetcherInitialized;
        if (mCertProbeFrame != currentFrame) {
            mCertProbeFrame = currentFrame;
            mCertProbe.BeginBatch();
        }
        uint64_t sampledGlobalCert = 0U;
        std::optional<uint64_t> sampledIndexGen;
        bool canCertifyVersion = false;
        std::array<VersionLoader, kMaxVersionLoaders> sampledLoaders{};

        if (deferLargeBatchForProbe) {
            fetcher.Init(defaultAttrs, state, /*needFullBase=*/true, uint16_t{0xFFFFU});
            if (fetcher.InvalidLayout) {
                return {};
            }
            fetcherInitialized = true;
        } else {
            sampledGlobalCert =
                fetcherInitialized
                    ? genMismatchCert
                    : (versionEligible ? mCertProbe.TryAcquire(memory, /*detectMidBatchChange=*/true)
                                       : 0U);
            if (versionEligible && input.Indexed) {
                if (fetcherInitialized) {
                    if (genMismatchCertifiable && genMismatchIdxGen != 0U) {
                        sampledIndexGen = genMismatchIdxGen;
                    }
                } else {
                    sampledIndexGen =
                        memory.RangeWriteGeneration(input.IndexPhysicalAddress, indexBytes);
                }
            }
            if (!fetcherInitialized && (smallDraw || versionEligible || largeMetaValid)) {
                const uint16_t liveFilter =
                    (!smallDraw || !hasProgReadMask) ? uint16_t{0xFFFFU} : progLiveInputMask;
                fetcher.Init(defaultAttrs, state, /*needFullBase=*/!smallDraw, liveFilter);
                if (fetcher.InvalidLayout) {
                    return {};
                }
                fetcher.PrepareBatch(state, memory, input.VertexCount);
                fetcherInitialized = true;
            }
            canCertifyVersion =
                versionEligible && fetcher.FastLayout && fetcher.BatchReady &&
                fetcher.LoaderCount == activeLoaderCount &&
                (!activeInputsPrefetched || genMismatchCertifiable) &&
                (!input.Indexed || (sampledIndexGen.has_value() && *sampledIndexGen != 0U));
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
                    sampledLoaders[k] = {curLoaderLayout[k], genVal, curLoaderPhys[k], spanStart,
                                         spanBytes, 0U};
                }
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

        // Large draw (> kMaxContentMemoVertices): first check the bounded exact
        // raw-span memcmp memo (catches large draws whose 4 KiB write-gen page
        // bumped without changing their index/vertex bytes, in ~5-10 us with
        // zero vertex decode/eval), then evaluate via fast path (probe/affine/
        // MOVA/dedup) and store version + raw-span entries when eligible.
        if (!smallDraw) {
            if (largeMetaValid) {
                for (auto& lr : mLargeRawMemo) {
                    if (!lr.Valid) continue;
                    if ((!requireConstantW && lr.Bounds.NonConstantW) ||
                        lr.VersionMeta0 != versionMeta0 ||
                        lr.VersionMeta1 != versionMeta1 ||
                        lr.AttrFmtRegs != attrFmtRegs ||
                        lr.InputMapRegs != inputMapRegs ||
                        lr.IndexOrOffset != indexOrOffset ||
                        lr.IndexBytes != indexBytes ||
                        lr.DefaultAttrMask != defaultAttrMask ||
                        lr.BoolMask != boolMask ||
                        lr.LoaderCount != activeLoaderCount ||
                        !SameBytes16(&lr.IntegerUniforms, shaderView.IntegerUniforms)) {
                        continue;
                    }
                    const bool sameProg =
                        (lr.ProgramIdentity != 0U && programIdentity != 0U)
                            ? (lr.ProgramIdentity == programIdentity)
                            : (lr.StoredProgramWords.size() == progCount &&
                               std::memcmp(lr.StoredProgramWords.data(),
                                           shaderView.Program.data(),
                                           progCount * sizeof(uint32_t)) == 0);
                    if (!sameProg) continue;
                    const bool sameSwiz =
                        swizCount == 0U ||
                        ((lr.SwizzleIdentity != 0U && swizzleIdentity != 0U)
                             ? (lr.SwizzleIdentity == swizzleIdentity)
                             : (lr.StoredSwizzleWords.size() == swizCount &&
                                std::memcmp(lr.StoredSwizzleWords.data(),
                                            shaderView.Swizzles.data(),
                                            swizCount * sizeof(uint32_t)) == 0));
                    if (!sameSwiz) continue;
                    bool metaMatch = true;
                    for (uint8_t k = 0U; k < activeLoaderCount; ++k) {
                        if (lr.Loaders[k].PhysicalAddress != curLoaderPhys[k] ||
                            lr.Loaders[k].Layout64 != curLoaderLayout[k]) {
                            metaMatch = false;
                            break;
                        }
                    }
                    if (!metaMatch) continue;
                    for (uint16_t bits = defaultAttrMask; bits != 0U;
                         bits &= static_cast<uint16_t>(bits - 1U)) {
                        const size_t attrIdx = static_cast<size_t>(std::countr_zero(bits));
                        if (!SameBytes16(&lr.DefaultAttrs[attrIdx], &defaultAttrs[attrIdx])) {
                            metaMatch = false;
                            break;
                        }
                    }
                    if (!metaMatch) continue;
                    {
                        size_t rIdx = 0U;
                        for (size_t half = 0U; half < 2U && metaMatch; ++half) {
                            for (uint64_t bits = lr.FloatUniformReads[half]; bits != 0U;
                                 bits &= bits - 1U) {
                                const size_t row =
                                    half * 64U + static_cast<size_t>(std::countr_zero(bits));
                                if (rIdx >= lr.ReadUniformValues.size() ||
                                    !SameBytes16(&lr.ReadUniformValues[rIdx++],
                                                 &(*shaderView.FloatUniforms)[row])) {
                                    metaMatch = false;
                                    break;
                                }
                            }
                        }
                    }
                    if (!metaMatch) continue;
                    // Exact byte comparison of index span + active loader spans.
                    bool bytesMatch = true;
                    if (indexBytes != 0U) {
                        const auto iv = memory.View(input.IndexPhysicalAddress, indexBytes);
                        if (!iv.has_value() || iv->size() != indexBytes ||
                            std::memcmp(iv->data(), lr.RawBytes.data(), indexBytes) != 0) {
                            bytesMatch = false;
                        }
                    }
                    for (uint8_t k = 0U; k < activeLoaderCount && bytesMatch; ++k) {
                        const auto& ls = lr.Loaders[k];
                        if (ls.SpanBytes == 0U) continue;
                        const auto lv = memory.View(ls.SpanStart, ls.SpanBytes);
                        if (!lv.has_value() || lv->size() != ls.SpanBytes ||
                            std::memcmp(lv->data(), lr.RawBytes.data() + ls.BufferOffset,
                                        ls.SpanBytes) != 0) {
                            bytesMatch = false;
                        }
                    }
                    if (!bytesMatch) continue;
                    if (lr.FrameState != hitStamp) {
                        lr.FrameState = hitStamp;
                    }
                    ++mStats.Hits;
                    ++mStats.ContentHits;
                    ++mStats.LargeRawHits;
                    return lr.Bounds;
                }
            }
            ++mStats.Misses;
            ++mStats.LargeDraws;
            std::array<uint64_t, 2> uniformReads{};
            uint16_t learnedLiveMask = 0xFFFFU;
            uint32_t localEvals = 0U;
            uint32_t localPathBit = 0U;
            const auto onBeforeFullScan = [&]() {
                if (deferLargeBatchForProbe) {
                    sampledGlobalCert = versionEligible
                                            ? mCertProbe.TryAcquire(memory, /*detectMidBatchChange=*/true)
                                            : 0U;
                    if (versionEligible && input.Indexed) {
                        sampledIndexGen =
                            memory.RangeWriteGeneration(input.IndexPhysicalAddress, indexBytes);
                    }
                    fetcher.PrepareBatch(state, memory, input.VertexCount);
                    canCertifyVersion =
                        versionEligible && fetcher.FastLayout && fetcher.BatchReady &&
                        fetcher.LoaderCount == activeLoaderCount &&
                        (!input.Indexed || (sampledIndexGen.has_value() && *sampledIndexGen != 0U));
                    if (canCertifyVersion) {
                        const uint64_t spanCount =
                            static_cast<uint64_t>(fetcher.BatchMaxVertex) -
                            fetcher.BatchMinVertex + 1U;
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
                            const auto gen = memory.RangeWriteGeneration(spanStart, spanBytes);
                            if (!gen.has_value() || *gen == 0U) {
                                canCertifyVersion = false;
                                break;
                            }
                            sampledLoaders[k] = {curLoaderLayout[k], *gen, curLoaderPhys[k],
                                                 spanStart, spanBytes, 0U};
                        }
                    }
                }
            };
            const NdcBoundsResult bounds = MeasureNdcFastUncached(
                state, memory, shaderView, defaultAttrs, posInfo,
                (versionEligible || largeMetaValid) ? &uniformReads : nullptr,
                nullptr, fetcherInitialized ? &fetcher : nullptr,
                &mScratchActiveInputs, &localEvals, &learnedLiveMask,
                requireConstantW, &localPathBit, onBeforeFullScan);
            if (evalCountOut != nullptr) {
                *evalCountOut += localEvals;
            }
            mStats.LargeDrawEvals += localEvals;
            mStats.LargeDrawPathMask |= localPathBit;
            if (input.VertexCount >= mStats.MaxLargeDrawVerts) {
                mStats.MaxLargeDrawVerts = input.VertexCount;
                mStats.MaxLargeDrawVsHash =
                    programIdentity != 0U ? programIdentity : static_cast<uint64_t>(progCount);
            }
            if (canCertifyVersion && (bounds.Valid || bounds.NonConstantW || bounds.InvalidClip)) {
                const auto learnedMask = rememberProgReadMask(uniformReads, learnedLiveMask);
                if (hasProgramId) {
                    versionKey = mixReadUniforms(baseVersionKey, learnedMask);
                }
                const uint16_t slot = AllocateMemoSlot(currentFrame);
                mContentIndex.Unlink(slot);
                mContentKeys[slot] = 0U;
                mEntries[slot].HasContent = false;
                mEntries[slot].ActiveInputCount = 0U;
                mEntries[slot].ActiveRegMask = 0U;
                storeCommonUniformAndProgram(slot, uniformReads, bounds);
                storeVersionFields(slot);
            }
            // Populate bounded exact raw-span memcmp memo (<= 64 KiB total raw
            // index + loader spans) when full batch spans were resolved.
            if (largeMetaValid && fetcherInitialized && fetcher.FastLayout && fetcher.BatchReady &&
                fetcher.LoaderCount == activeLoaderCount &&
                (bounds.Valid || bounds.NonConstantW || bounds.InvalidClip)) {
                const uint64_t spanCount =
                    static_cast<uint64_t>(fetcher.BatchMaxVertex) - fetcher.BatchMinVertex + 1U;
                uint64_t totalBytes64 = indexBytes;
                std::array<LargeRawLoaderSpan, kMaxVersionLoaders> spans{};
                bool spansOk = true;
                for (uint8_t k = 0U; k < activeLoaderCount; ++k) {
                    const uint64_t spanStart64 =
                        uint64_t{curLoaderPhys[k]} +
                        uint64_t{fetcher.BatchMinVertex} * curLoaderStride[k];
                    const uint64_t spanBytes64 = spanCount * curLoaderStride[k];
                    if (spanStart64 > 0xFFFFFFFFULL || spanBytes64 == 0U ||
                        spanBytes64 > kLargeRawMemoMaxBytes ||
                        totalBytes64 + spanBytes64 > kLargeRawMemoMaxBytes) {
                        spansOk = false;
                        break;
                    }
                    spans[k] = {
                        curLoaderLayout[k],
                        curLoaderPhys[k],
                        static_cast<uint32_t>(spanStart64),
                        static_cast<uint32_t>(spanBytes64),
                        static_cast<uint32_t>(totalBytes64),
                    };
                    totalBytes64 += spanBytes64;
                }
                if (spansOk && totalBytes64 > 0U && totalBytes64 <= kLargeRawMemoMaxBytes) {
                    // Verify all views exist before mutating the victim slot.
                    std::optional<std::span<const uint8_t>> idxView;
                    if (indexBytes != 0U) {
                        idxView = memory.View(input.IndexPhysicalAddress, indexBytes);
                        if (!idxView.has_value() || idxView->size() != indexBytes) {
                            spansOk = false;
                        }
                    }
                    std::array<std::span<const uint8_t>, kMaxVersionLoaders> loaderViews{};
                    for (uint8_t k = 0U; k < activeLoaderCount && spansOk; ++k) {
                        const auto lv = memory.View(spans[k].SpanStart, spans[k].SpanBytes);
                        if (!lv.has_value() || lv->size() != spans[k].SpanBytes) {
                            spansOk = false;
                            break;
                        }
                        loaderViews[k] = *lv;
                    }
                    if (spansOk) {
                        size_t victim = mLargeRawNextSlot;
                        for (size_t probe = 0U; probe < kLargeRawMemoSlots; ++probe) {
                            const size_t cand = mLargeRawNextSlot;
                            mLargeRawNextSlot = (mLargeRawNextSlot + 1U) % kLargeRawMemoSlots;
                            const uint64_t fs = mLargeRawMemo[cand].FrameState;
                            if (!mLargeRawMemo[cand].Valid || (fs & 1U) == 0U ||
                                (fs >> 1U) + 1U < currentFrame) {
                                victim = cand;
                                break;
                            }
                        }
                        auto& dst = mLargeRawMemo[victim];
                        dst.Valid = true;
                        dst.FrameState = currentFrame << 1U;
                        dst.VersionMeta0 = versionMeta0;
                        dst.VersionMeta1 = versionMeta1;
                        dst.ProgramIdentity = programIdentity;
                        dst.SwizzleIdentity = swizCount != 0U ? swizzleIdentity : 0ULL;
                        if (programIdentity == 0U) {
                            dst.StoredProgramWords.assign(shaderView.Program.begin(),
                                                          shaderView.Program.end());
                        } else {
                            dst.StoredProgramWords.clear();
                        }
                        if (swizCount != 0U && swizzleIdentity == 0U) {
                            dst.StoredSwizzleWords.assign(shaderView.Swizzles.begin(),
                                                          shaderView.Swizzles.end());
                        } else {
                            dst.StoredSwizzleWords.clear();
                        }
                        dst.AttrFmtRegs = attrFmtRegs;
                        dst.InputMapRegs = inputMapRegs;
                        dst.IndexOrOffset = indexOrOffset;
                        dst.IndexBytes = indexBytes;
                        dst.DefaultAttrMask = defaultAttrMask;
                        dst.BoolMask = boolMask;
                        dst.LoaderCount = activeLoaderCount;
                        for (uint16_t bits = defaultAttrMask; bits != 0U;
                             bits &= static_cast<uint16_t>(bits - 1U)) {
                            const size_t attrIdx = static_cast<size_t>(std::countr_zero(bits));
                            dst.DefaultAttrs[attrIdx] = defaultAttrs[attrIdx];
                        }
                        dst.IntegerUniforms = *shaderView.IntegerUniforms;
                        dst.FloatUniformReads = uniformReads;
                        dst.ReadUniformValues.clear();
                        for (size_t half = 0U; half < 2U; ++half) {
                            for (uint64_t bits = uniformReads[half]; bits != 0U; bits &= bits - 1U) {
                                const size_t row =
                                    half * 64U + static_cast<size_t>(std::countr_zero(bits));
                                if (row < shaderView.FloatUniforms->size()) {
                                    dst.ReadUniformValues.push_back((*shaderView.FloatUniforms)[row]);
                                }
                            }
                        }
                        dst.Loaders = spans;
                        dst.TotalRawBytes = static_cast<uint32_t>(totalBytes64);
                        dst.RawBytes.resize(static_cast<size_t>(totalBytes64));
                        if (indexBytes != 0U) {
                            std::memcpy(dst.RawBytes.data(), idxView->data(), indexBytes);
                        }
                        for (uint8_t k = 0U; k < activeLoaderCount; ++k) {
                            std::memcpy(dst.RawBytes.data() + spans[k].BufferOffset,
                                        loaderViews[k].data(), spans[k].SpanBytes);
                        }
                        dst.Bounds = bounds;
                    }
                }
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
            if ((!requireConstantW && memo.Bounds.NonConstantW) ||
                (memo.FirstReadRow != 0xFFU &&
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
            &uniformReads, &compactView, &fetcher, nullptr, evalCountOut, &learnedLiveMask,
            requireConstantW);
        if (requireConstantW && !bounds.Valid && !bounds.NonConstantW && !bounds.InvalidClip) {
            return bounds;
        }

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
            slot = AllocateMemoSlot(currentFrame);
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
    // Clock-hand victim selection: skip entries that recorded a hit on the
    // current or immediately preceding frame so animated one-shot misses never
    // evict the live static working set out of the memo cache.
    [[nodiscard]] uint16_t AllocateMemoSlot(uint64_t currentFrame) noexcept {
        for (size_t probe = 0U; probe < kMemoEntries; ++probe) {
            const uint16_t candidate = static_cast<uint16_t>(mNextSlot);
            mNextSlot = (mNextSlot + 1U) & (kMemoEntries - 1U);
            const uint64_t fs = mEntries[candidate].FrameState;
            const bool wasHit = (fs & 1U) != 0U;
            const uint64_t lastFrame = fs >> 1U;
            if (!wasHit || lastFrame + 1U < currentFrame) {
                return candidate;
            }
        }
        const uint16_t fallback = static_cast<uint16_t>(mNextSlot);
        mNextSlot = (mNextSlot + 1U) & (kMemoEntries - 1U);
        return fallback;
    }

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

    static constexpr size_t kLargeRawMemoSlots = 8U;
    static constexpr uint32_t kLargeRawMemoMaxBytes = 64U * 1024U;
    struct LargeRawLoaderSpan {
        uint64_t Layout64 = 0U;
        uint32_t PhysicalAddress = 0U;
        uint32_t SpanStart = 0U;
        uint32_t SpanBytes = 0U;
        uint32_t BufferOffset = 0U;
    };
    struct LargeRawSpanEntry {
        bool Valid = false;
        uint64_t FrameState = 0U;
        uint64_t VersionMeta0 = 0U;
        uint64_t VersionMeta1 = 0U;
        uint64_t ProgramIdentity = 0U;
        uint64_t SwizzleIdentity = 0U;
        std::vector<uint32_t> StoredProgramWords;
        std::vector<uint32_t> StoredSwizzleWords;
        uint64_t AttrFmtRegs = 0U;
        uint64_t InputMapRegs = 0U;
        uint32_t IndexOrOffset = 0U;
        uint32_t IndexBytes = 0U;
        uint16_t DefaultAttrMask = 0U;
        uint16_t BoolMask = 0U;
        uint8_t LoaderCount = 0U;
        std::array<std::array<float, 4>, 12> DefaultAttrs{};
        std::array<std::array<uint8_t, 4>, 4> IntegerUniforms{};
        std::array<uint64_t, 2> FloatUniformReads{};
        std::vector<std::array<float, 4>> ReadUniformValues;
        std::array<LargeRawLoaderSpan, kMaxVersionLoaders> Loaders{};
        uint32_t TotalRawBytes = 0U;
        std::vector<uint8_t> RawBytes;
        NdcBoundsResult Bounds{};
    };

    std::array<MemoEntry, kMemoEntries> mEntries{};
    std::array<LargeRawSpanEntry, kLargeRawMemoSlots> mLargeRawMemo{};
    size_t mLargeRawNextSlot = 0U;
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

} // namespace CtrWidescreenMeasureDetail

} // namespace Sm3dlNativeGame
