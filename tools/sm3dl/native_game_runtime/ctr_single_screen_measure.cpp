#include "ctr_single_screen.h"

#include "fast/backends/pica_ab_cycle.h"
#include "sm3dl_native_pica_draw_state.h"
#include "pica_vertex_program_cpu.h"
#include "starboard_title_hooks.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>

namespace Sm3dlNativeGame {
namespace {

// std::isfinite and NaN comparisons do not survive the Switch build's -ffast-math: GCC folds
// isfinite to true and `!(w > 0)` to `w <= 0`, so a NaN or infinite vertex went into the bounds
// (ctr_single_screen_tests' NaN vertex case, built with -ffast-math too, saw it). The exponent
// bits do; without -ffast-math these give exactly std::isfinite and `x != x`.
inline bool IsFiniteBits(float v) noexcept {
    return (std::bit_cast<uint32_t>(v) & 0x7F800000U) != 0x7F800000U;
}
inline bool IsFiniteBits(double v) noexcept {
    return (std::bit_cast<uint64_t>(v) & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL;
}
inline bool IsNanBits(float v) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(v);
    return (bits & 0x7F800000U) == 0x7F800000U && (bits & 0x007FFFFFU) != 0U;
}

constexpr uint16_t kOutputMapRegister = 0x50U;
// Draws with more vertices are not measured (and are then hidden): a text
// line is six vertices per glyph.
constexpr uint32_t kMaximumMeasuredVertices = 1536U;
// See NdcBounds::FarOutside: 50 view widths, where the parked panes are
// thousands away and the widest pieces of a picture (the closing circle's
// quads) reach about 4.
constexpr float kFarOutsideView = 50.0F;
// Draws with more vertices than this are first measured at sample vertices:
// one in every kFarSampleStride (a quad of a 2D layer is six vertices, so
// every quad is sampled; a quad that reached from 50 view widths away into the
// view would be 50 views long) and the last.
constexpr uint32_t kFarSampleMinimumVertices = 64U;
constexpr uint32_t kFarSampleStride = 6U;

template <typename T>
bool ReadValue(const Sm3dlPicaPhysicalMemoryView& memory, uint32_t address, T& value) {
    const auto view = memory.View(address, sizeof(T));
    if (!view.has_value() || view->size() != sizeof(T)) return false;
    std::memcpy(&value, view->data(), sizeof(T));
    return true;
}

inline bool SameBytes16(const void* a, const void* b) noexcept {
    uint64_t a0 = 0U, a1 = 0U, b0 = 0U, b1 = 0U;
    std::memcpy(&a0, a, 8U);
    std::memcpy(&a1, static_cast<const uint8_t*>(a) + 8U, 8U);
    std::memcpy(&b0, b, 8U);
    std::memcpy(&b1, static_cast<const uint8_t*>(b) + 8U, 8U);
    return ((a0 ^ b0) | (a1 ^ b1)) == 0U;
}

template <typename Entry, typename OffsetPtr, typename CountPtr, typename CapPtr>
void StoreFloat4PoolSlice(std::vector<Entry>& entries,
                          uint16_t slot,
                          OffsetPtr offsetMember,
                          CountPtr countMember,
                          CapPtr capMember,
                          std::vector<std::array<float, 4>>& pool,
                          std::vector<std::array<float, 4>>& scratch,
                          size_t& compactLimit,
                          size_t minCompactLimit,
                          const std::array<float, 4>* src,
                          size_t count) {
    using CountT = std::remove_reference_t<decltype(entries[slot].*countMember)>;
    auto& target = entries[slot];
    if (count == 0U) {
        target.*countMember = 0U;
        return;
    }
    if (count <= static_cast<size_t>(target.*capMember)) {
        std::memcpy(pool.data() + target.*offsetMember, src, count * sizeof(std::array<float, 4>));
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
            const auto* oldPtr = pool.data() + entry.*offsetMember;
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

// One vertex's 16 shader input registers, from the loaders and the fixed
// attributes, exactly as the PICA assembles them.
bool FetchVertex(const std::array<std::array<float, 4>, 16>& defaultAttributes,
                 const Sm3dlPicaDecodedDrawState& state, const Sm3dlPicaPhysicalMemoryView& memory, uint32_t vertex,
                 std::array<std::array<float, 4>, 16>& inputs) {
    const auto& input = state.VertexInput;
    std::array<std::array<float, 4>, 16> attributes{};
    for (auto& attribute : attributes) attribute = {0.0F, 0.0F, 0.0F, 1.0F};
    for (size_t index = 0; index < input.AttributeCount && index < 12U; ++index) {
        if (input.Attributes[index].Default) attributes[index] = defaultAttributes[index];
    }
    for (const auto& loader : input.Loaders) {
        if (loader.ComponentCount == 0U || loader.ByteStride == 0U) continue;
        const uint32_t vertexBase = loader.PhysicalAddress + loader.ByteStride * vertex;
        const auto loaderView = memory.View(vertexBase, loader.ByteStride);
        const uint8_t* loaderBytes =
            (loaderView.has_value() && loaderView->size() == loader.ByteStride)
                ? loaderView->data()
                : nullptr;
        uint32_t offset = 0;
        for (size_t component = 0; component < loader.ComponentCount; ++component) {
            const uint8_t id = loader.Components[component];
            if (id >= 12U) {
                offset = (offset + 3U) & ~3U;
                offset += (static_cast<uint32_t>(id) - 11U) * 4U;
                continue;
            }
            const auto& attribute = input.Attributes[id];
            const uint32_t elementSize = attribute.Format == Sm3dlPicaVertexFormat::Float ? 4U
                : attribute.Format == Sm3dlPicaVertexFormat::SignedShort ? 2U : 1U;
            offset = (offset + elementSize - 1U) & ~(elementSize - 1U);
            const uint32_t elementCount = std::min<uint32_t>(attribute.ComponentCount, 4U);
            const bool insideLoader =
                loaderBytes != nullptr &&
                offset <= loader.ByteStride &&
                elementCount * elementSize <= loader.ByteStride - offset;
            const uint32_t address = vertexBase + offset;
            for (uint32_t element = 0; element < elementCount; ++element) {
                float value = 0.0F;
                if (insideLoader) {
                    const uint8_t* ptr = loaderBytes + offset + element * elementSize;
                    switch (attribute.Format) {
                    case Sm3dlPicaVertexFormat::Float:
                        std::memcpy(&value, ptr, sizeof(float));
                        break;
                    case Sm3dlPicaVertexFormat::SignedShort: {
                        int16_t raw = 0;
                        std::memcpy(&raw, ptr, sizeof(int16_t));
                        value = raw;
                        break;
                    }
                    case Sm3dlPicaVertexFormat::UnsignedByte:
                        value = ptr[0];
                        break;
                    default:
                        value = static_cast<int8_t>(ptr[0]);
                        break;
                    }
                } else {
                    const uint32_t at = address + element * elementSize;
                    switch (attribute.Format) {
                    case Sm3dlPicaVertexFormat::Float: if (!ReadValue(memory, at, value)) return false; break;
                    case Sm3dlPicaVertexFormat::SignedShort: {
                        int16_t raw = 0; if (!ReadValue(memory, at, raw)) return false; value = raw; break; }
                    case Sm3dlPicaVertexFormat::UnsignedByte: {
                        uint8_t raw = 0; if (!ReadValue(memory, at, raw)) return false; value = raw; break; }
                    default: {
                        int8_t raw = 0; if (!ReadValue(memory, at, raw)) return false; value = raw; break; }
                    }
                }
                attributes[id][element] = value;
            }
            offset += elementSize * attribute.ComponentCount;
        }
    }
    for (auto& value : inputs) value = {0.0F, 0.0F, 0.0F, 1.0F};
    for (size_t index = 0; index < input.AttributeCount && index < 16U; ++index) {
        inputs[state.ShaderInterface.InputRegisterByAttribute[index] & 0xFU] = attributes[index];
    }
    return true;
}

// Per-draw vertex fetcher: parses the active loaders and attribute map once
// and optionally maps the index buffer and each loader's contiguous vertex
// span in a single Sm3dlPicaPhysicalMemoryView::View call instead of calling
// View/FindRegion on every index and vertex. Any unusual layout or unmapped
// span falls back to FetchVertex / ReadValue with identical results.
struct DrawVertexFetcher {
    struct ActiveLoader {
        uint32_t PhysicalAddress;
        uint8_t ByteStride;
        const uint8_t* BatchBytes;
    };
    struct Field {
        uint8_t LoaderSlot;
        uint8_t InputReg;
        uint8_t ActiveSlot;
        uint8_t ElementCount;
        Sm3dlPicaVertexFormat Format;
        uint16_t ByteOffset;
    };

    std::array<std::array<float, 4>, 16> BaseInputs;
    std::array<std::array<float, 4>, 16> ActiveBase;
    std::array<ActiveLoader, 12> Loaders;
    std::array<Field, 16> Fields;
    std::array<uint8_t, 16> ActiveRegs;
    std::array<uint8_t, 16> RegToActiveSlot;
    size_t LoaderCount = 0;
    size_t FieldCount = 0;
    size_t ActiveRegCount = 0;
    uint16_t ActiveRegMask = 0;
    std::span<const uint8_t> IndexSpan;
    uint32_t BatchMinVertex = 0;
    uint32_t BatchMaxVertex = 0;
    bool FastLayout = false;
    bool FullBaseReady = false;
    bool BatchReady = false;
    bool IndexBatchReady = false;

    void Init(const std::array<std::array<float, 4>, 16>& defaultAttributes,
              const Sm3dlPicaDecodedDrawState& state,
              bool needFullBase = true) noexcept {
        const auto& input = state.VertexInput;
        const size_t attrLimit = std::min<size_t>(input.AttributeCount, 16U);
        uint16_t regMask = 0U;
        bool duplicateReg = false;
        for (size_t index = 0; index < attrLimit; ++index) {
            const uint8_t reg = state.ShaderInterface.InputRegisterByAttribute[index] & 0xFU;
            const uint16_t bit = static_cast<uint16_t>(1U << reg);
            if ((regMask & bit) != 0U) {
                duplicateReg = true;
            }
            regMask |= bit;
        }
        ActiveRegMask = regMask;
        ActiveRegCount = 0U;
        for (uint16_t bits = regMask; bits != 0U; bits &= static_cast<uint16_t>(bits - 1U)) {
            const uint8_t reg = static_cast<uint8_t>(std::countr_zero(bits));
            RegToActiveSlot[reg] = static_cast<uint8_t>(ActiveRegCount);
            ActiveRegs[ActiveRegCount++] = reg;
        }
        if (duplicateReg) {
            FastLayout = false;
            FullBaseReady = false;
            return;
        }
        for (size_t s = 0; s < ActiveRegCount; ++s) {
            ActiveBase[s] = {0.0F, 0.0F, 0.0F, 1.0F};
        }
        if (needFullBase) {
            for (auto& value : BaseInputs) value = {0.0F, 0.0F, 0.0F, 1.0F};
            FullBaseReady = true;
        } else {
            FullBaseReady = false;
        }
        for (size_t index = 0; index < input.AttributeCount && index < 12U; ++index) {
            if (input.Attributes[index].Default) {
                const uint8_t reg = state.ShaderInterface.InputRegisterByAttribute[index] & 0xFU;
                ActiveBase[RegToActiveSlot[reg]] = defaultAttributes[index];
                if (needFullBase) {
                    BaseInputs[reg] = defaultAttributes[index];
                }
            }
        }
        LoaderCount = 0U;
        FieldCount = 0U;
        for (const auto& loader : input.Loaders) {
            if (loader.ComponentCount == 0U || loader.ByteStride == 0U) continue;
            const uint8_t loaderSlot = static_cast<uint8_t>(LoaderCount);
            Loaders[LoaderCount++] = {loader.PhysicalAddress, loader.ByteStride, nullptr};
            uint32_t offset = 0U;
            for (size_t component = 0; component < loader.ComponentCount; ++component) {
                const uint8_t id = loader.Components[component];
                if (id >= 12U) {
                    offset = (offset + 3U) & ~3U;
                    offset += (static_cast<uint32_t>(id) - 11U) * 4U;
                    continue;
                }
                const auto& attribute = input.Attributes[id];
                const uint32_t elementSize =
                    attribute.Format == Sm3dlPicaVertexFormat::Float ? 4U
                    : attribute.Format == Sm3dlPicaVertexFormat::SignedShort ? 2U : 1U;
                offset = (offset + elementSize - 1U) & ~(elementSize - 1U);
                const uint32_t elementCount = std::min<uint32_t>(attribute.ComponentCount, 4U);
                if (offset > loader.ByteStride ||
                    elementCount * elementSize > loader.ByteStride - offset) {
                    FastLayout = false;
                    return;
                }
                if (id < attrLimit) {
                    if (FieldCount >= Fields.size()) {
                        FastLayout = false;
                        return;
                    }
                    const uint8_t reg =
                        static_cast<uint8_t>(state.ShaderInterface.InputRegisterByAttribute[id] & 0xFU);
                    Fields[FieldCount++] = {
                        loaderSlot,
                        reg,
                        RegToActiveSlot[reg],
                        static_cast<uint8_t>(elementCount),
                        attribute.Format,
                        static_cast<uint16_t>(offset),
                    };
                }
                offset += elementSize * attribute.ComponentCount;
            }
        }
        FastLayout = true;
    }

    void PrepareBatch(const Sm3dlPicaDecodedDrawState& state,
                      const Sm3dlPicaPhysicalMemoryView& memory,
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
            if (input.IndicesAre16Bit) {
                const uint8_t* ptr = IndexSpan.data();
                for (uint32_t i = 0; i < vertexCount; ++i) {
                    uint16_t raw = 0;
                    std::memcpy(&raw, ptr + static_cast<size_t>(i) * 2U, 2U);
                    if (raw < minV) minV = raw;
                    if (raw > maxV) maxV = raw;
                }
            } else {
                const uint8_t* ptr = IndexSpan.data();
                for (uint32_t i = 0; i < vertexCount; ++i) {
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
        for (size_t l = 0; l < LoaderCount; ++l) {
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

    bool VertexIndex(const Sm3dlPicaDecodedDrawState& state,
                     const Sm3dlPicaPhysicalMemoryView& memory,
                     uint32_t index, uint32_t& vertexOut) const noexcept {
        const auto& input = state.VertexInput;
        if (!input.Indexed) {
            vertexOut = input.VertexOffset + index;
            return true;
        }
        if (IndexBatchReady) {
            if (input.IndicesAre16Bit) {
                uint16_t raw = 0;
                std::memcpy(&raw, IndexSpan.data() + static_cast<size_t>(index) * 2U, 2U);
                vertexOut = raw;
            } else {
                vertexOut = IndexSpan[index];
            }
            return true;
        }
        if (input.IndicesAre16Bit) {
            uint16_t raw = 0;
            if (!ReadValue(memory, input.IndexPhysicalAddress + index * 2U, raw)) return false;
            vertexOut = raw;
            return true;
        }
        uint8_t raw = 0;
        if (!ReadValue(memory, input.IndexPhysicalAddress + index, raw)) return false;
        vertexOut = raw;
        return true;
    }

    static inline void DecodeField(const uint8_t* ptr, const Field& field,
                                   std::array<float, 4>& dst) noexcept {
        switch (field.Format) {
        case Sm3dlPicaVertexFormat::Float:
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
        case Sm3dlPicaVertexFormat::SignedShort:
            for (uint32_t e = 0; e < field.ElementCount; ++e) {
                int16_t raw = 0;
                std::memcpy(&raw, ptr + static_cast<size_t>(e) * 2U, 2U);
                dst[e] = static_cast<float>(raw);
            }
            break;
        case Sm3dlPicaVertexFormat::UnsignedByte:
            for (uint32_t e = 0; e < field.ElementCount; ++e) {
                dst[e] = static_cast<float>(ptr[e]);
            }
            break;
        default:
            for (uint32_t e = 0; e < field.ElementCount; ++e) {
                dst[e] = static_cast<float>(static_cast<int8_t>(ptr[e]));
            }
            break;
        }
    }

    bool FetchActive(const std::array<std::array<float, 4>, 16>& defaultAttributes,
                     const Sm3dlPicaDecodedDrawState& state,
                     const Sm3dlPicaPhysicalMemoryView& memory,
                     uint32_t vertex,
                     std::array<float, 4>* outActive) const noexcept {
        if (BatchReady && vertex >= BatchMinVertex && vertex <= BatchMaxVertex) {
            for (size_t s = 0; s < ActiveRegCount; ++s) {
                outActive[s] = ActiveBase[s];
            }
            const size_t relVertex = static_cast<size_t>(vertex - BatchMinVertex);
            for (size_t f = 0; f < FieldCount; ++f) {
                const auto& field = Fields[f];
                const auto& loader = Loaders[field.LoaderSlot];
                const uint8_t* ptr = loader.BatchBytes + relVertex * loader.ByteStride + field.ByteOffset;
                DecodeField(ptr, field, outActive[field.ActiveSlot]);
            }
            return true;
        }
        if (FastLayout) {
            std::array<const uint8_t*, 12> loaderPtrs;
            bool allMapped = true;
            for (size_t l = 0; l < LoaderCount; ++l) {
                const uint32_t base = Loaders[l].PhysicalAddress +
                                      static_cast<uint32_t>(Loaders[l].ByteStride) * vertex;
                const auto view = memory.View(base, Loaders[l].ByteStride);
                if (!view.has_value() || view->size() != Loaders[l].ByteStride) {
                    allMapped = false;
                    break;
                }
                loaderPtrs[l] = view->data();
            }
            if (allMapped) {
                for (size_t s = 0; s < ActiveRegCount; ++s) {
                    outActive[s] = ActiveBase[s];
                }
                for (size_t f = 0; f < FieldCount; ++f) {
                    const auto& field = Fields[f];
                    DecodeField(loaderPtrs[field.LoaderSlot] + field.ByteOffset, field,
                                outActive[field.ActiveSlot]);
                }
                return true;
            }
        }
        std::array<std::array<float, 4>, 16> full;
        if (!FetchVertex(defaultAttributes, state, memory, vertex, full)) return false;
        for (size_t s = 0; s < ActiveRegCount; ++s) {
            outActive[s] = full[ActiveRegs[s]];
        }
        return true;
    }

    bool Fetch(const std::array<std::array<float, 4>, 16>& defaultAttributes,
               const Sm3dlPicaDecodedDrawState& state,
               const Sm3dlPicaPhysicalMemoryView& memory,
               uint32_t vertex,
               std::array<std::array<float, 4>, 16>& inputs) const noexcept {
        if (FullBaseReady && BatchReady && vertex >= BatchMinVertex && vertex <= BatchMaxVertex) {
            inputs = BaseInputs;
            const size_t relVertex = static_cast<size_t>(vertex - BatchMinVertex);
            for (size_t f = 0; f < FieldCount; ++f) {
                const auto& field = Fields[f];
                const auto& loader = Loaders[field.LoaderSlot];
                const uint8_t* ptr = loader.BatchBytes + relVertex * loader.ByteStride + field.ByteOffset;
                DecodeField(ptr, field, inputs[field.InputReg]);
            }
            return true;
        }
        if (FullBaseReady && FastLayout) {
            std::array<const uint8_t*, 12> loaderPtrs;
            bool allMapped = true;
            for (size_t l = 0; l < LoaderCount; ++l) {
                const uint32_t base = Loaders[l].PhysicalAddress +
                                      static_cast<uint32_t>(Loaders[l].ByteStride) * vertex;
                const auto view = memory.View(base, Loaders[l].ByteStride);
                if (!view.has_value() || view->size() != Loaders[l].ByteStride) {
                    allMapped = false;
                    break;
                }
                loaderPtrs[l] = view->data();
            }
            if (allMapped) {
                inputs = BaseInputs;
                for (size_t f = 0; f < FieldCount; ++f) {
                    const auto& field = Fields[f];
                    DecodeField(loaderPtrs[field.LoaderSlot] + field.ByteOffset, field,
                                inputs[field.InputReg]);
                }
                return true;
            }
        }
        return FetchVertex(defaultAttributes, state, memory, vertex, inputs);
    }
};

void ExpandActiveInputsToFull(const std::vector<std::array<float, 4>>& activeInputs,
                              uint32_t vertexCount,
                              const std::array<uint8_t, 16>& activeRegs,
                              size_t activeRegCount,
                              std::vector<std::array<std::array<float, 4>, 16>>& fullOut) {
    fullOut.resize(vertexCount);
    for (uint32_t v = 0; v < vertexCount; ++v) {
        auto& dst = fullOut[v];
        for (auto& reg : dst) reg = {0.0F, 0.0F, 0.0F, 1.0F};
        const auto* src = activeInputs.data() + static_cast<size_t>(v) * activeRegCount;
        for (size_t s = 0; s < activeRegCount; ++s) {
            dst[activeRegs[s]] = src[s];
        }
    }
}

// The output register that carries the clip position, with the component of
// each coordinate, from the vertex shader output map.
struct PositionOutput {
    uint8_t Register = 0;
    std::array<uint8_t, 4> Component{0, 1, 2, 3};
    bool Found = false;
};

PositionOutput FindPositionOutput(const std::array<uint32_t, 0x300>& registers,
                                  const Sm3dlPicaDecodedDrawState& state) {
    PositionOutput result;
    uint32_t mask = state.ShaderInterface.OutputMask & 0xFFFFU;
    unsigned mapIndex = 0;
    while (mask != 0U && mapIndex < 7U) {
        const unsigned reg = static_cast<unsigned>(std::countr_zero(mask));
        mask &= mask - 1U;
        const uint32_t map = registers[kOutputMapRegister + mapIndex++];
        if ((map & 0x1F1F1F1FU) == 0x03020100U) {
            result.Register = static_cast<uint8_t>(reg);
            result.Found = true;
            return result;
        }
        bool any = false;
        for (unsigned component = 0; component < 4U; ++component) {
            const uint32_t semantic = (map >> (component * 8U)) & 0x1FU;
            if (semantic < 4U) {
                result.Component[semantic] = static_cast<uint8_t>(component);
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

// The four float-uniform rows of the matrix that produces the clip
// position: DP4 instructions with a uniform row as first operand (no address
// register) that write x, y, z and w of one register from consecutive rows
// and the same second operand. The group that writes the position output
// register; failing that, the last group before a MOV into that register
// that writes the MOV's source. Looks at the instructions in program order
// (not at the control flow): a program with several such paths uses the same
// rows on each in every program seen.
struct ProjectionRowsFound {
    bool Found = false;
    uint8_t FirstRow = 0;
    std::array<uint8_t, 4> Selector{0, 1, 2, 3};
};

ProjectionRowsFound FindProjectionRows(std::span<const uint32_t> program, std::span<const uint32_t> swizzles,
                                       uint32_t positionRegister) {
    struct Group {
        size_t At = 0;
        uint32_t Destination = 0;
        uint8_t FirstRow = 0;
        std::array<uint8_t, 4> Selector{};
    };
    const auto descriptor = [&](uint32_t word) {
        const uint32_t id = word & 0x7FU;
        return id < swizzles.size() ? swizzles[id] : 0U;
    };
    std::vector<Group> groups;
    for (size_t at = 0; at + 4U <= program.size(); ++at) {
        Group group;
        bool matches = true;
        for (unsigned row = 0; row < 4U && matches; ++row) {
            const uint32_t word = program[at + row];
            const uint32_t source1 = (word >> 12U) & 0x7FU;
            const uint32_t swizzle = descriptor(word);
            matches = (word >> 26U) == 0x02U && ((word >> 19U) & 3U) == 0U && source1 >= 0x20U &&
                      (swizzle & 0xFU) == (0x8U >> row) &&
                      // The second operand (the position) unswizzled.
                      ((swizzle >> 14U) & 0xFFU) == 0x1BU;
            if (!matches) break;
            const uint32_t destination = (word >> 21U) & 0x1FU;
            const uint32_t uniform = source1 - 0x20U;
            if (row == 0U) {
                group.At = at;
                group.Destination = destination;
                group.FirstRow = static_cast<uint8_t>(uniform);
            } else {
                matches = destination == group.Destination && uniform == group.FirstRow + row &&
                          ((word >> 7U) & 0x1FU) == ((program[at] >> 7U) & 0x1FU);
            }
            if (row == 3U && matches) {
                const uint32_t selectors = (swizzle >> 5U) & 0xFFU;
                for (unsigned component = 0; component < 4U; ++component) {
                    group.Selector[component] =
                        static_cast<uint8_t>((selectors >> ((3U - component) * 2U)) & 3U);
                }
            }
        }
        if (matches && group.FirstRow + 3U < 96U) groups.push_back(group);
    }
    ProjectionRowsFound result;
    const auto take = [&](const Group& group) {
        result.Found = true;
        result.FirstRow = group.FirstRow;
        result.Selector = group.Selector;
    };
    for (const Group& group : groups) {
        if (group.Destination == positionRegister) {
            take(group);
            return result;
        }
    }
    for (size_t at = 0; at < program.size(); ++at) {
        const uint32_t word = program[at];
        const uint32_t source1 = (word >> 12U) & 0x7FU;
        if ((word >> 26U) != 0x13U || ((word >> 21U) & 0x1FU) != positionRegister ||
            (descriptor(word) & 0xFU) != 0xFU || source1 < 0x10U || source1 >= 0x20U) {
            continue;
        }
        for (auto group = groups.rbegin(); group != groups.rend(); ++group) {
            if (group->At < at && group->Destination == source1) {
                take(*group);
                return result;
            }
        }
    }

    // Projection times view in the program: row i of
    // the product goes to a temporary through one MUL and three MADs, each
    // scaling one of the same four vectors (the view rows) by one component
    // of uniform row R + i, in the order x, y, z, w:
    //   mul rT, cR.xxxx, rA; mad rT, rB, cR.yyyy, rT; mad rT, rC, cR.zzzz, rT; mad rT, rD, cR.wwww, rT
    // A DP4 of the position against the four temporaries makes the clip
    // position, in the output register or in a temporary that a MOV copies
    // there (the MOV may be in a subroutine placed before the main code).
    // Rows R to R + 3 then act on the view-space position as the DP4 rows
    // above act on theirs (component selectors x, y, z, w).
    struct ProductRow {
        size_t At = 0;
        uint32_t Temporary = 0;
        uint8_t Row = 0;
        std::array<uint32_t, 4> Vectors{};
    };
    constexpr uint32_t kIdentitySelector = 0x1BU;
    const auto madDescriptor = [&](uint32_t word) {
        const uint32_t id = word & 0x1FU;
        return id < swizzles.size() ? swizzles[id] : 0U;
    };
    std::vector<ProductRow> products;
    for (size_t at = 0; at + 4U <= program.size(); ++at) {
        const uint32_t mul = program[at];
        const uint32_t mulDescriptor = descriptor(mul);
        ProductRow product;
        product.At = at;
        product.Temporary = (mul >> 21U) & 0x1FU;
        const uint32_t uniform = (mul >> 12U) & 0x7FU;
        product.Vectors[0] = (mul >> 7U) & 0x1FU;
        // Source 1 the uniform's x four times, source 2 unswizzled, no
        // negation, no address register.
        if ((mul >> 26U) != 0x08U || ((mul >> 19U) & 3U) != 0U || product.Temporary < 0x10U || uniform < 0x20U ||
            uniform - 0x20U + 3U >= 96U || (mulDescriptor & 0xFU) != 0xFU || ((mulDescriptor >> 4U) & 0x1FFU) != 0U ||
            ((mulDescriptor >> 13U) & 0x1FFU) != (kIdentitySelector << 1U)) {
            continue;
        }
        bool matches = true;
        for (uint32_t component = 1; component < 4U && matches; ++component) {
            const uint32_t mad = program[at + component];
            const uint32_t madDesc = madDescriptor(mad);
            product.Vectors[component] = (mad >> 17U) & 0x1FU;
            // Source 1 the vector, source 2 the uniform's component four
            // times, source 3 the running sum, all unnegated.
            matches = (mad >> 29U) == 7U && ((mad >> 22U) & 3U) == 0U && ((mad >> 24U) & 0x1FU) == product.Temporary &&
                      ((mad >> 10U) & 0x7FU) == uniform && ((mad >> 5U) & 0x1FU) == product.Temporary &&
                      (madDesc & 0xFU) == 0xFU && ((madDesc >> 4U) & 0x1FFU) == (kIdentitySelector << 1U) &&
                      ((madDesc >> 13U) & 0x1FFU) == ((component * 0x55U) << 1U) &&
                      ((madDesc >> 22U) & 0x1FFU) == (kIdentitySelector << 1U);
        }
        if (!matches) continue;
        product.Row = static_cast<uint8_t>(uniform - 0x20U);
        products.push_back(product);
    }
    if (products.empty()) return result;
    // The product row a DP4 at `at` reads from a temporary: the last one
    // written before it, or the only one in the program.
    const auto productOf = [&](uint32_t temporary, size_t at) -> const ProductRow* {
        const ProductRow* before = nullptr;
        const ProductRow* only = nullptr;
        size_t count = 0;
        for (const ProductRow& product : products) {
            if (product.Temporary != temporary) continue;
            if (product.At < at) before = &product;
            only = &product;
            ++count;
        }
        return before != nullptr ? before : (count == 1U ? only : nullptr);
    };
    struct ProductGroup {
        uint32_t Destination = 0;
        uint8_t FirstRow = 0;
    };
    std::vector<ProductGroup> productGroups;
    for (size_t at = 0; at + 4U <= program.size(); ++at) {
        ProductGroup group;
        const ProductRow* first = nullptr;
        bool matches = true;
        for (unsigned row = 0; row < 4U && matches; ++row) {
            const uint32_t word = program[at + row];
            const uint32_t swizzle = descriptor(word);
            const uint32_t temporary = (word >> 7U) & 0x1FU;
            // DP4 of one unswizzled vector against an unswizzled temporary,
            // one component per instruction in the order x, y, z, w.
            matches = (word >> 26U) == 0x02U && ((word >> 19U) & 3U) == 0U && temporary >= 0x10U &&
                      (swizzle & 0xFU) == (0x8U >> row) && ((swizzle >> 4U) & 0x1FFU) == (kIdentitySelector << 1U) &&
                      ((swizzle >> 13U) & 0x1FFU) == (kIdentitySelector << 1U);
            if (!matches) break;
            const uint32_t destination = (word >> 21U) & 0x1FU;
            const ProductRow* product = productOf(temporary, at + row);
            matches = product != nullptr;
            if (!matches) break;
            if (row == 0U) {
                group.Destination = destination;
                group.FirstRow = product->Row;
                first = product;
            } else {
                matches = destination == group.Destination && product->Row == group.FirstRow + row &&
                          product->Vectors == first->Vectors &&
                          ((word >> 12U) & 0x7FU) == ((program[at] >> 12U) & 0x7FU);
            }
        }
        if (matches) productGroups.push_back(group);
    }
    const auto takeProduct = [&](const ProductGroup& group) {
        result.Found = true;
        result.FirstRow = group.FirstRow;
        result.Selector = {0, 1, 2, 3};
    };
    for (const ProductGroup& group : productGroups) {
        if (group.Destination == positionRegister) {
            takeProduct(group);
            return result;
        }
    }
    for (size_t at = 0; at < program.size(); ++at) {
        const uint32_t word = program[at];
        const uint32_t source1 = (word >> 12U) & 0x7FU;
        if ((word >> 26U) != 0x13U || ((word >> 21U) & 0x1FU) != positionRegister ||
            (descriptor(word) & 0xFU) != 0xFU || source1 < 0x10U || source1 >= 0x20U) {
            continue;
        }
        for (const ProductGroup& group : productGroups) {
            if (group.Destination == source1) {
                takeProduct(group);
                return result;
            }
        }
    }
    return result;
}

} // namespace

CtrProjectionRows FindCtrProjectionRows(std::span<const uint32_t> program, std::span<const uint32_t> swizzles,
                                        uint32_t positionRegister) {
    const auto found = FindProjectionRows(program, swizzles, positionRegister);
    return {found.Found, found.FirstRow, found.Selector};
}

// config/far_sampling (desktop SM3DL_FAR_SAMPLING): on unless it starts
// with 0. See NdcBounds::FarOutside.
bool CtrSingleScreenFarSamplingEnabled() {
    static const bool enabled = [] {
#if defined(__SWITCH__)
        if (std::FILE* file = std::fopen(StarboardCtr::GetTitleHooks().Identity.SwitchConfigPath("far_sampling").c_str(), "rb")) {
            const int first = std::fgetc(file);
            std::fclose(file);
            return first != '0';
        }
        return true;
#else
        const char* value = std::getenv("SM3DL_FAR_SAMPLING");
        return value == nullptr || value[0] != '0';
#endif
    }();
    return enabled;
}

static bool FarSamplingEnabled() {
    return CtrSingleScreenFarSamplingEnabled();
}

// Desktop SM3DL_MEASURE_CORNER_MEMO=1: corner-only measurements go through
// the memo as before 2026-12-02 (for comparisons).
static bool MeasureCornerMemoEnabled() {
    static const bool enabled = [] {
#if defined(__SWITCH__)
        return false;
#else
        const char* value = std::getenv("SM3DL_MEASURE_CORNER_MEMO");
        return value != nullptr && value[0] == '1';
#endif
    }();
    return enabled;
}

// MeasureNdcUncached behind a memo of recent draws: a HUD sprite is the same
// program, uniforms and vertices frame after frame, and evaluating its vertex
// program on the CPU costs far more than comparing those inputs.
CtrSingleScreenComposer::NdcBounds CtrSingleScreenComposer::MeasureNdc(
    const DrawView& draw, const Sm3dlPicaDecodedDrawState& state, bool cornersOnly, bool allowFarProbe) const {
    using MeasureIndex = MemoBucketIndex<kMeasureMemoEntries>;
    mMeasureGatheredValid = false;
    mLastMeasureHitSlot = MeasureIndex::kEmpty;
    mLastMeasureHitState = nullptr;
    constexpr uint32_t kMaximumMemoVertices = 64U;
    const auto& input = state.VertexInput;
    const auto& shader = draw.VertexShader;
    if (cornersOnly) {
        // A corner-only measurement stops at the first vertex that is not on
        // a side of the view, which for the pieces of a 3D scene is the first
        // one. Such draws move every frame: in the memo they missed every
        // time and pushed the HUD's entries out (in a level about 30 misses
        // per frame against 96 entries). They are measured directly.
        ++mMeasureCornerCalls;
        if (!MeasureCornerMemoEnabled()) {
            ++mMeasureCornerDirect;
            return MeasureNdcUncached(draw, state, true, nullptr, nullptr, false, nullptr, allowFarProbe);
        }
    }
    if (input.VertexCount == 0U || input.VertexCount > kMaximumMemoVertices ||
        shader.ProgramWordCount > shader.Program.size() || shader.SwizzleWordCount > shader.Swizzles.size()) {
        ++mMeasureLargeDraws;
        return MeasureNdcUncached(draw, state, cornersOnly, nullptr, nullptr, false, nullptr, allowFarProbe);
    }
    const auto position = FindPositionOutput(draw.Registers, state);
    if (!position.Found) {
        return NdcBounds{};
    }
    const uint32_t posPacked =
        uint32_t{position.Register} | (uint32_t{position.Component[0]} << 8U) |
        (uint32_t{position.Component[1]} << 12U) | (uint32_t{position.Component[2]} << 16U) |
        (uint32_t{position.Component[3]} << 20U);
    const uint64_t programIdentity = shader.Program.MutationIdentity();
    const uint64_t swizzleIdentity = shader.Swizzles.MutationIdentity();
    const uint64_t currentFrame = mStats.Frames;
    const uint64_t hitStamp = (currentFrame << 1U) | 1U;

    static_assert(sizeof(shader.IntegerUniforms) == 16U);
    static_assert(sizeof(shader.BooleanUniforms) == 16U);

    const auto readUniformsMatch = [&](const MeasureMemo& memo) noexcept -> bool {
        if (memo.ReadUniformCount == 0U) {
            return true;
        }
        const auto* stored = mMeasureReadUniformPool.data() + memo.ReadUniformOffset;
        size_t next = 0U;
        for (uint64_t bits = memo.FloatUniformReads[0]; bits != 0U; bits &= bits - 1U) {
            const size_t row = static_cast<size_t>(std::countr_zero(bits));
            if (!SameBytes16(&stored[next++], &draw.FloatUniforms[row])) {
                return false;
            }
        }
        if (uint64_t bits = memo.FloatUniformReads[1]; bits != 0U) {
            for (; bits != 0U; bits &= bits - 1U) {
                const size_t row = 64U + static_cast<size_t>(std::countr_zero(bits));
                if (!SameBytes16(&stored[next++], &draw.FloatUniforms[row])) {
                    return false;
                }
            }
        }
        return true;
    };

    // Zero-gather version-keyed fast hit path: when native memory has no
    // physical aliases and the program/swizzle identities are tracked, verify
    // attribute registers, active loaders, default attributes, read uniforms,
    // and buffer write generations directly without fetching or hashing
    // vertex/index bytes.
    bool versionEligible = mMemory.HasNativeMemory() && !mMemory.HasPhysicalAliases() &&
                           programIdentity != 0U && swizzleIdentity != 0U;
    const bool hasProgId = programIdentity != 0U && swizzleIdentity != 0U;
    uint16_t packedBoolMask = 0U;
    for (size_t b = 0U; b < 16U; ++b) {
        if (shader.BooleanUniforms[b]) {
            packedBoolMask |= static_cast<uint16_t>(1U << b);
        }
    }
    const uint64_t progMaskHash =
        hasProgId ? ((((programIdentity ^ (swizzleIdentity * 0xBF58476D1CE4E5B9ULL)) * 0x9E3779B97F4A7C15ULL) ^
                      (uint64_t{state.ShaderInterface.VertexMainOffset} << 32U) ^
                      (uint64_t{packedBoolMask} << 16U) ^ uint64_t{posPacked}) *
                     0x94D049BB133111EBULL)
                  : 0ULL;
    const size_t progMaskSet =
        static_cast<size_t>((progMaskHash ^ (progMaskHash >> 29U)) & (kMeasureProgMaskSets - 1U));
    bool hasProgReadMask = false;
    std::array<uint64_t, 2> progReadMask{};
    if (hasProgId) {
        const auto& set = mMeasureProgReadMasks[progMaskSet];
        for (size_t w = 0U; w < 2U; ++w) {
            const auto& e = set.Ways[w];
            if (e.Valid && e.ProgramIdentity == programIdentity && e.SwizzleIdentity == swizzleIdentity &&
                e.EntryPoint == state.ShaderInterface.VertexMainOffset && e.BoolMask == packedBoolMask &&
                e.PosPacked == posPacked) {
                hasProgReadMask = true;
                progReadMask = e.ReadMask;
                break;
            }
        }
    }
    const auto mixReadUniforms = [&](uint64_t k, const std::array<uint64_t, 2>& mask) noexcept -> uint64_t {
        if ((mask[0] | mask[1]) == 0U) {
            return k;
        }
        for (uint64_t bits = mask[0]; bits != 0U; bits &= bits - 1U) {
            const size_t row = static_cast<size_t>(std::countr_zero(bits));
            uint64_t w0 = 0U, w1 = 0U;
            std::memcpy(&w0, draw.FloatUniforms[row].data(), 8U);
            std::memcpy(&w1, draw.FloatUniforms[row].data() + 2U, 8U);
            k = (k ^ w0) * 0x9E3779B97F4A7C15ULL;
            k = (k ^ w1) * 0xBF58476D1CE4E5B9ULL;
        }
        for (uint64_t bits = mask[1]; bits != 0U; bits &= bits - 1U) {
            const size_t row = 64U + static_cast<size_t>(std::countr_zero(bits));
            if (row < draw.FloatUniforms.size()) {
                uint64_t w0 = 0U, w1 = 0U;
                std::memcpy(&w0, draw.FloatUniforms[row].data(), 8U);
                std::memcpy(&w1, draw.FloatUniforms[row].data() + 2U, 8U);
                k = (k ^ w0) * 0x9E3779B97F4A7C15ULL;
                k = (k ^ w1) * 0xBF58476D1CE4E5B9ULL;
            }
        }
        return k ^ (k >> 29U);
    };
    const auto rememberProgReadMask = [&](const std::array<uint64_t, 2>& mask) noexcept -> std::array<uint64_t, 2> {
        if (!hasProgId) {
            return mask;
        }
        if (hasProgReadMask) {
            return progReadMask;
        }
        auto& set = mMeasureProgReadMasks[progMaskSet];
        const size_t way = !set.Ways[0].Valid ? 0U : (!set.Ways[1].Valid ? 1U : (set.NextWay++ & 1U));
        set.Ways[way] = {true, programIdentity, swizzleIdentity, state.ShaderInterface.VertexMainOffset,
                         posPacked, packedBoolMask, mask};
        hasProgReadMask = true;
        progReadMask = mask;
        return mask;
    };
    uint16_t activeLoaderMask = 0U;
    uint8_t activeLoaderCount = 0U;
    std::array<uint32_t, kMaxMeasureVersionLoaders> curLoaderPhys{};
    std::array<uint64_t, kMaxMeasureVersionLoaders> curLoaderLayout{};
    std::array<uint8_t, kMaxMeasureVersionLoaders> curLoaderStride{};
    uint64_t attrFmtRegs = 0U;
    uint64_t inputMapRegs = 0U;
    uint16_t defaultAttrMask = 0U;
    uint32_t indexOrOffset = 0U;
    uint32_t indexBytes = 0U;
    uint64_t versionMeta0 = 0U;
    uint64_t versionMeta1 = 0U;
    uint64_t baseVersionKey = 0U;
    uint64_t versionKey = 0U;

    if (versionEligible) {
        const uint32_t* loaderRegs = &draw.Registers[0x203U];
        for (size_t l = 0; l < 12U; ++l, loaderRegs += 3U) {
            const uint32_t w2 = loaderRegs[2U];
            if ((w2 & 0xF0000000U) == 0U || (w2 & 0x00FF0000U) == 0U) continue;
            if (activeLoaderCount >= kMaxMeasureVersionLoaders) {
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
        attrFmtRegs = uint64_t{draw.Registers[0x201U]} | (uint64_t{draw.Registers[0x202U]} << 32U);
        inputMapRegs = uint64_t{draw.Registers[0x2BBU]} | (uint64_t{draw.Registers[0x2BCU]} << 32U);
        const uint32_t clampedAttrCount = std::min<uint32_t>(input.AttributeCount, 12U);
        defaultAttrMask = static_cast<uint16_t>(
            ((draw.Registers[0x202U] >> 16U) & 0xFFFU) &
            ((clampedAttrCount == 12U) ? 0xFFFU : ((1U << clampedAttrCount) - 1U)));
        indexOrOffset = input.Indexed ? input.IndexPhysicalAddress : input.VertexOffset;
        indexBytes = input.Indexed ? (input.VertexCount * (input.IndicesAre16Bit ? 2U : 1U)) : 0U;
        versionMeta0 = (uint64_t{cornersOnly ? 1U : 0U} << 63U) |
                       (uint64_t{input.Indexed ? 1U : 0U} << 62U) |
                       (uint64_t{(input.Indexed && input.IndicesAre16Bit) ? 1U : 0U} << 61U) |
                       (uint64_t{input.VertexCount} << 48U) |
                       (uint64_t{state.ShaderInterface.VertexMainOffset} << 32U) |
                       uint64_t{posPacked};
        versionMeta1 = (uint64_t{shader.ProgramWordCount} << 32U) |
                       (uint64_t{shader.SwizzleWordCount} << 16U) |
                       (uint64_t{activeLoaderCount} << 12U) |
                       uint64_t{activeLoaderMask};
        versionKey = versionMeta0 ^ (versionMeta1 * 0x9E3779B97F4A7C15ULL);
        versionKey = (versionKey ^ programIdentity) * 0x9E3779B97F4A7C15ULL;
        versionKey = (versionKey ^ swizzleIdentity) * 0xBF58476D1CE4E5B9ULL;
        versionKey = (versionKey ^ (uint64_t{indexOrOffset} | (uint64_t{defaultAttrMask} << 32U))) *
                     0x9E3779B97F4A7C15ULL;
        versionKey = (versionKey ^ attrFmtRegs ^ (inputMapRegs * 0x94D049BB133111EBULL)) *
                     0x9E3779B97F4A7C15ULL;
        for (uint8_t k = 0U; k < activeLoaderCount; ++k) {
            versionKey = (versionKey ^ curLoaderPhys[k] ^ curLoaderLayout[k]) * 0x9E3779B97F4A7C15ULL;
        }
        // The integer and boolean uniforms are part of the key too (laptop,
        // 2026-12-06): HUD sprites sharing a program and a vertex buffer
        // differ in them, and without them their entries shared one key (World
        // 3-2: about 52 candidates walked per lookup, most rejected by these
        // uniforms or by the first read uniform row).
        {
            static_assert(sizeof(shader.IntegerUniforms) == 16U && sizeof(shader.BooleanUniforms) == 16U);
            uint64_t uniformWords[4];
            std::memcpy(&uniformWords[0], &shader.IntegerUniforms, 16U);
            std::memcpy(&uniformWords[2], &shader.BooleanUniforms, 16U);
            for (const uint64_t word : uniformWords) versionKey = (versionKey ^ word) * 0x9E3779B97F4A7C15ULL;
        }
        versionKey ^= versionKey >> 29U;
        baseVersionKey = versionKey;
        if (hasProgReadMask) {
            versionKey = mixReadUniforms(baseVersionKey, progReadMask);
        }

        // At most kMaxVersionCandidates entries of the same key are tried: a
        // long chain of sprites that moved costs more than the full path saves
        // (newest entries first; a draw past the limit takes the full path).
        constexpr uint32_t kMaxVersionCandidates = 16U;
        uint32_t versionCandidates = 0U;
        for (uint16_t slot = mMeasureVersionIndex.Head[MeasureIndex::BucketOf(versionKey)];
             slot != MeasureIndex::kEmpty && versionCandidates < kMaxVersionCandidates;
             slot = mMeasureVersionIndex.Next[slot]) {
            if (mMeasureVersionKeys[slot] != versionKey) continue;
            ++versionCandidates;
            MeasureMemo& memo = mMeasureMemo[slot];
            if ((memo.FirstReadRow != 0xFFU &&
                 !SameBytes16(&memo.FirstReadUniform, &draw.FloatUniforms[memo.FirstReadRow])) ||
                !memo.VersionValid ||
                (((memo.VersionMeta0 ^ versionMeta0) | (memo.VersionMeta1 ^ versionMeta1) |
                  (memo.ProgramIdentity ^ programIdentity) | (memo.SwizzleIdentity ^ swizzleIdentity) |
                  (memo.AttrFmtRegs ^ attrFmtRegs) | (memo.InputMapRegs ^ inputMapRegs)) != 0U) ||
                memo.VersionIndexOrOffset != indexOrOffset || memo.DefaultAttrMask != defaultAttrMask ||
                !SameBytes16(&memo.IntegerUniforms, &shader.IntegerUniforms) ||
                !SameBytes16(&memo.BooleanUniforms, &shader.BooleanUniforms)) {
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
                const auto* storedDef = mMeasureDefaultAttrPool.data() + memo.DefaultAttrOffset;
                size_t d = 0U;
                bool defaultsMatch = true;
                for (uint16_t bits = defaultAttrMask; bits != 0U; bits &= static_cast<uint16_t>(bits - 1U)) {
                    const size_t attrIdx = static_cast<size_t>(std::countr_zero(bits));
                    if (!SameBytes16(&storedDef[d++], &draw.DefaultAttributes[attrIdx])) {
                        defaultsMatch = false;
                        break;
                    }
                }
                if (!defaultsMatch) continue;
            }
            if (memo.ReadUniformCount != 0U && !readUniformsMatch(memo)) continue;
            const uint64_t globalCert = mMeasureCertProbe.TryPeekRelaxed(mMemory);
            if (globalCert == 0U || memo.LastVerifiedGlobalCert != globalCert) {
                uint64_t certBefore = mMeasureCertProbe.TryAcquire(mMemory, /*detectMidBatchChange=*/true);
                if (input.Indexed) {
                    const auto curIdxGen = mMemory.RangeWriteGeneration(input.IndexPhysicalAddress, indexBytes);
                    if (!curIdxGen.has_value() || *curIdxGen != memo.VersionIndexGen) continue;
                }
                bool gensMatch = true;
                for (uint8_t k = 0U; k < activeLoaderCount; ++k) {
                    const auto curGen = mMemory.RangeWriteGeneration(
                        memo.VersionLoaders[k].SpanStart, memo.VersionLoaders[k].SpanBytes);
                    if (!curGen.has_value() || *curGen != memo.VersionLoaders[k].WriteGen) {
                        gensMatch = false;
                        break;
                    }
                }
                if (!gensMatch) continue;
                if (mMeasureCertProbe.Confirm(mMemory, certBefore)) {
                    memo.LastVerifiedGlobalCert = certBefore;
                }
            }
            if (memo.FrameState != hitStamp) {
                memo.FrameState = hitStamp;
            }
            ++mMeasureMemoHits;
            ++mMeasureVersionHits;
            mLastMeasureHitSlot = slot;
            mLastMeasureHitState = &state;
            return memo.Bounds;
        }
    }

    // Slow/content path: sample index write generation before reading indices,
    // prepare batched views, then sample vertex loader write generations before
    // reading vertex bytes so any concurrent CPU write strictly advances the
    // generation above the certified snapshot.
    const uint64_t sampledGlobalCert =
        versionEligible ? mMeasureCertProbe.TryAcquire(mMemory, /*detectMidBatchChange=*/true) : 0U;
    std::optional<uint64_t> sampledIndexGen;
    if (versionEligible && input.Indexed) {
        sampledIndexGen = mMemory.RangeWriteGeneration(input.IndexPhysicalAddress, indexBytes);
    }
    // The draw's active vertex inputs as the program receives them, fetched in
    // one batch view per buffer instead of one FindRegion per index and vertex.
    DrawVertexFetcher fetcher;
    fetcher.Init(draw.DefaultAttributes, state, /*needFullBase=*/false);
    fetcher.PrepareBatch(state, mMemory, input.VertexCount);
    bool canCertifyVersion =
        versionEligible && fetcher.FastLayout && fetcher.BatchReady &&
        fetcher.LoaderCount == activeLoaderCount &&
        (!input.Indexed || (sampledIndexGen.has_value() && *sampledIndexGen != 0U));
    std::array<MeasureVersionLoader, kMaxMeasureVersionLoaders> sampledLoaders{};
    if (canCertifyVersion) {
        const uint64_t spanCount =
            static_cast<uint64_t>(fetcher.BatchMaxVertex) - fetcher.BatchMinVertex + 1U;
        for (uint8_t k = 0U; k < activeLoaderCount; ++k) {
            const uint32_t spanStart = static_cast<uint32_t>(
                uint64_t{curLoaderPhys[k]} + uint64_t{fetcher.BatchMinVertex} * curLoaderStride[k]);
            const uint32_t spanBytes = static_cast<uint32_t>(spanCount * curLoaderStride[k]);
            const auto gen = mMemory.RangeWriteGeneration(spanStart, spanBytes);
            if (!gen.has_value() || *gen == 0U) {
                canCertifyVersion = false;
                break;
            }
            sampledLoaders[k] = {curLoaderLayout[k], *gen, curLoaderPhys[k], spanStart, spanBytes, 0U};
        }
    }

    const size_t activeRegCount = fetcher.ActiveRegCount;
    const uint16_t activeMask = fetcher.ActiveRegMask;
    auto& activeInputs = mMeasureActiveInputs;
    activeInputs.resize(static_cast<size_t>(input.VertexCount) * activeRegCount);
    for (uint32_t index = 0; index < input.VertexCount; ++index) {
        uint32_t vertex = 0U;
        if (!fetcher.VertexIndex(state, mMemory, index, vertex) ||
            !fetcher.FetchActive(draw.DefaultAttributes, state, mMemory, vertex,
                                 activeInputs.data() + static_cast<size_t>(index) * activeRegCount)) {
            return MeasureNdcUncached(draw, state, cornersOnly, nullptr, nullptr, false, nullptr, allowFarProbe);
        }
    }
    // Share the gathered active vertex inputs with NoteFlatRows for the same draw.
    mMeasureGatheredState = &state;
    mMeasureGatheredVertexCount = input.VertexCount;
    mMeasureGatheredActiveMask = activeMask;
    mMeasureGatheredActiveCount = static_cast<uint8_t>(activeRegCount);
    for (size_t s = 0; s < activeRegCount; ++s) {
        const uint8_t reg = fetcher.ActiveRegs[s];
        mMeasureGatheredActiveRegs[s] = reg;
        mMeasureGatheredRegToSlot[reg] = static_cast<uint8_t>(s);
    }
    mMeasureGatheredValid = true;
    // A quick key picks the candidates; everything the result depends on is
    // then compared in full: the program, the vertices, and the float
    // uniforms the program read when the result was made (the other
    // uniforms are left over from other draws and change every frame; with
    // the same program, inputs and read uniforms the evaluation takes the
    // same path and reads the same uniforms again).
    uint64_t key = (uint64_t{cornersOnly ? 1U : 0U} << 63U) ^ (uint64_t{input.VertexCount} << 40U) ^
                   (uint64_t{state.ShaderInterface.VertexMainOffset} << 20U) ^ shader.ProgramWordCount ^
                   (uint64_t{position.Register} << 58U) ^ (uint64_t{activeMask} << 44U);
    if (!activeInputs.empty()) {
        const auto* cursor = reinterpret_cast<const uint8_t*>(activeInputs.data());
        for (size_t bytes = activeInputs.size() * sizeof(activeInputs[0]); bytes >= 8U; bytes -= 8U, cursor += 8U) {
            uint64_t word = 0;
            std::memcpy(&word, cursor, 8U);
            key = (key ^ word) * 0x9E3779B97F4A7C15ULL;
            key ^= key >> 29U;
        }
    }
    const size_t programBytes = shader.ProgramWordCount * sizeof(uint32_t);
    const size_t swizzleBytes = shader.SwizzleWordCount * sizeof(uint32_t);
    const size_t activeBytes = activeInputs.size() * sizeof(activeInputs[0]);
    uint16_t staleSameKeySlot = MeasureIndex::kEmpty;
    uint16_t unhitSameKeyOldest = MeasureIndex::kEmpty;
    size_t sameKeyUnhitCount = 0U;

    const auto storeVersionFields = [&](uint16_t targetSlot) {
        MeasureMemo& m = mMeasureMemo[targetSlot];
        m.VersionMeta0 = versionMeta0;
        m.VersionMeta1 = versionMeta1;
        m.AttrFmtRegs = attrFmtRegs;
        m.InputMapRegs = inputMapRegs;
        m.VersionIndexOrOffset = indexOrOffset;
        m.VersionIndexBytes = indexBytes;
        m.VersionIndexGen = input.Indexed ? *sampledIndexGen : 0U;
        uint64_t confirmCert = sampledGlobalCert;
        m.LastVerifiedGlobalCert =
            mMeasureCertProbe.Confirm(mMemory, confirmCert) ? confirmCert : 0U;
        m.DefaultAttrMask = defaultAttrMask;
        m.VersionLoaderCount = activeLoaderCount;
        for (uint8_t k = 0U; k < activeLoaderCount; ++k) {
            m.VersionLoaders[k] = sampledLoaders[k];
        }
        std::array<std::array<float, 4>, 12> defBuf{};
        size_t defCount = 0U;
        for (uint16_t bits = defaultAttrMask; bits != 0U; bits &= static_cast<uint16_t>(bits - 1U)) {
            defBuf[defCount++] = draw.DefaultAttributes[static_cast<size_t>(std::countr_zero(bits))];
        }
        StoreFloat4PoolSlice(mMeasureMemo, targetSlot,
                             &MeasureMemo::DefaultAttrOffset,
                             &MeasureMemo::DefaultAttrCount,
                             &MeasureMemo::DefaultAttrCapacity,
                             mMeasureDefaultAttrPool, mMeasurePoolScratch,
                             mDefaultAttrCompactLimit, 2048U,
                             defBuf.data(), defCount);
        mMeasureMemo[targetSlot].VersionValid = true;
        mMeasureVersionKeys[targetSlot] = versionKey;
        mMeasureVersionIndex.Relink(targetSlot, versionKey);
    };

    for (uint16_t slot = mMeasureMemoIndex.Head[MeasureIndex::BucketOf(key)];
         slot != MeasureIndex::kEmpty; slot = mMeasureMemoIndex.Next[slot]) {
        if (mMeasureMemoKeys[slot] != key) continue;
        MeasureMemo& memo = mMeasureMemo[slot];
        if ((memo.FirstReadRow != 0xFFU &&
             !SameBytes16(&memo.FirstReadUniform, &draw.FloatUniforms[memo.FirstReadRow])) ||
            memo.CornersOnly != cornersOnly || memo.VertexCount != input.VertexCount ||
            memo.ActiveRegMask != activeMask || memo.ActiveInputCount != activeInputs.size() ||
            memo.ProgramWordCount != shader.ProgramWordCount || memo.SwizzleWordCount != shader.SwizzleWordCount ||
            memo.EntryPoint != state.ShaderInterface.VertexMainOffset || memo.PosPacked != posPacked ||
            !SameBytes16(&memo.IntegerUniforms, &shader.IntegerUniforms) ||
            !SameBytes16(&memo.BooleanUniforms, &shader.BooleanUniforms) ||
            (memo.ReadUniformCount != 0U && !readUniformsMatch(memo)) ||
            (activeBytes != 0U &&
             std::memcmp(mMeasureActiveInputPool.data() + memo.ActiveInputOffset,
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
            (memo.ProgramIdentity != 0U && memo.ProgramIdentity == programIdentity) ||
            (memo.Program.size() == shader.ProgramWordCount &&
             std::memcmp(memo.Program.data(), shader.Program.data(), programBytes) == 0);
        if (!sameProgram) continue;
        const bool sameSwizzles =
            (memo.SwizzleIdentity != 0U && memo.SwizzleIdentity == swizzleIdentity) ||
            (memo.Swizzles.size() == shader.SwizzleWordCount &&
             std::memcmp(memo.Swizzles.data(), shader.Swizzles.data(), swizzleBytes) == 0);
        if (!sameSwizzles) continue;
        // Content hit! If this slot had the same buffer/layout (e.g. a page
        // received an unrelated write or same-byte rewrite) or was previously
        // uncertified, refresh its version certificate in place so subsequent
        // frames take the zero-gather fast hit path again.
        if (canCertifyVersion) {
            if (!hasProgReadMask && hasProgId) {
                std::array<uint64_t, 2> fullMask = memo.FloatUniformReads;
                if (memo.FirstReadRow != 0xFFU) {
                    fullMask[memo.FirstReadRow / 64U] |= uint64_t{1} << (memo.FirstReadRow % 64U);
                }
                const auto learnedMask = rememberProgReadMask(fullMask);
                versionKey = mixReadUniforms(baseVersionKey, learnedMask);
            }
            bool sameVersionTarget = !memo.VersionValid;
            if (!sameVersionTarget &&
                memo.VersionMeta0 == versionMeta0 && memo.VersionMeta1 == versionMeta1 &&
                memo.VersionIndexOrOffset == indexOrOffset &&
                memo.AttrFmtRegs == attrFmtRegs && memo.InputMapRegs == inputMapRegs &&
                memo.DefaultAttrMask == defaultAttrMask) {
                sameVersionTarget = true;
                for (uint8_t k = 0U; k < activeLoaderCount; ++k) {
                    if (memo.VersionLoaders[k].PhysicalAddress != curLoaderPhys[k] ||
                        memo.VersionLoaders[k].Layout64 != curLoaderLayout[k]) {
                        sameVersionTarget = false;
                        break;
                    }
                }
            }
            if (sameVersionTarget) {
                memo.ProgramIdentity = programIdentity;
                memo.SwizzleIdentity = swizzleIdentity;
                storeVersionFields(slot);
            }
        }
        if (memo.FrameState != hitStamp) {
            memo.FrameState = hitStamp;
        }
        ++mMeasureMemoHits;
        mLastMeasureHitSlot = slot;
        mLastMeasureHitState = &state;
        return memo.Bounds;
    }
    ++mMeasureMemoMisses;
    const CompactActiveInputsView compactView{
        activeInputs.data(),
        fetcher.ActiveRegs.data(),
        fetcher.RegToActiveSlot.data(),
        input.VertexCount,
        activeMask,
        static_cast<uint8_t>(activeRegCount),
    };
    std::array<uint64_t, 2> uniformReads{};
    bool farSampled = false;
    const NdcBounds bounds = MeasureNdcUncached(
        draw, state, cornersOnly, &uniformReads, nullptr, false, &compactView, allowFarProbe, &farSampled);
    if (farSampled) return bounds;
    if (!hasProgReadMask && hasProgId) {
        const auto learnedMask = rememberProgReadMask(uniformReads);
        if (versionEligible) {
            versionKey = mixReadUniforms(baseVersionKey, learnedMask);
        }
    }
    uint16_t slot = MeasureIndex::kEmpty;
    if (staleSameKeySlot != MeasureIndex::kEmpty) {
        slot = staleSameKeySlot;
    } else if (sameKeyUnhitCount >= 16U && unhitSameKeyOldest != MeasureIndex::kEmpty) {
        slot = unhitSameKeyOldest;
    } else {
        if (mMeasureMemo.size() < kMeasureMemoEntries) mMeasureMemo.emplace_back();
        slot = static_cast<uint16_t>(mMeasureMemoNext % mMeasureMemo.size());
        mMeasureMemoNext = (mMeasureMemoNext + 1U) % kMeasureMemoEntries;
        mMeasureMemoKeys[slot] = key;
        mMeasureMemoIndex.Relink(slot, key);
    }
    MeasureMemo& memo = mMeasureMemo[slot];
    memo.Key = key;
    memo.FrameState = currentFrame << 1U;
    memo.VertexCount = static_cast<uint16_t>(input.VertexCount);
    memo.ActiveRegMask = activeMask;
    memo.CornersOnly = cornersOnly;
    memo.FlatValid = false;
    memo.FlatDiscreteCount = 0U;
    if (memo.ProgramIdentity != programIdentity || memo.Program.size() != shader.ProgramWordCount) {
        memo.Program.assign(shader.Program.data(), shader.Program.data() + shader.ProgramWordCount);
        memo.ProgramIdentity = programIdentity;
    }
    if (memo.SwizzleIdentity != swizzleIdentity || memo.Swizzles.size() != shader.SwizzleWordCount) {
        memo.Swizzles.assign(shader.Swizzles.data(), shader.Swizzles.data() + shader.SwizzleWordCount);
        memo.SwizzleIdentity = swizzleIdentity;
    }
    memo.ProgramWordCount = static_cast<uint32_t>(shader.ProgramWordCount);
    memo.SwizzleWordCount = static_cast<uint32_t>(shader.SwizzleWordCount);
    memo.FirstReadRow = 0xFFU;
    std::array<uint64_t, 2> restReads{};
    std::array<std::array<float, 4>, 96> readBuf{};
    size_t readCount = 0U;
    for (size_t half = 0; half < uniformReads.size(); ++half) {
        for (uint64_t bits = uniformReads[half]; bits != 0U; bits &= bits - 1U) {
            const uint64_t lsb = bits & (~bits + 1U);
            const size_t row = half * 64U + static_cast<size_t>(std::countr_zero(bits));
            if (row < draw.FloatUniforms.size()) {
                if (memo.FirstReadRow == 0xFFU) {
                    memo.FirstReadRow = static_cast<uint8_t>(row);
                    memo.FirstReadUniform = draw.FloatUniforms[row];
                } else {
                    restReads[half] |= lsb;
                    readBuf[readCount++] = draw.FloatUniforms[row];
                }
            }
        }
    }
    memo.FloatUniformReads = restReads;
    memo.IntegerUniforms = shader.IntegerUniforms;
    memo.BooleanUniforms = shader.BooleanUniforms;
    memo.EntryPoint = state.ShaderInterface.VertexMainOffset;
    memo.PosPacked = posPacked;
    memo.Bounds = bounds;
    StoreFloat4PoolSlice(mMeasureMemo, slot,
                         &MeasureMemo::ReadUniformOffset,
                         &MeasureMemo::ReadUniformCount,
                         &MeasureMemo::ReadUniformCapacity,
                         mMeasureReadUniformPool, mMeasurePoolScratch,
                         mReadUniformCompactLimit, 8192U,
                         readBuf.data(), readCount);
    StoreFloat4PoolSlice(mMeasureMemo, slot,
                         &MeasureMemo::ActiveInputOffset,
                         &MeasureMemo::ActiveInputCount,
                         &MeasureMemo::ActiveInputCapacity,
                         mMeasureActiveInputPool, mMeasurePoolScratch,
                         mActiveInputCompactLimit, 16384U,
                         activeInputs.data(), activeInputs.size());
    if (canCertifyVersion) {
        storeVersionFields(slot);
    } else {
        mMeasureMemo[slot].VersionValid = false;
        mMeasureMemo[slot].DefaultAttrCount = 0U;
        mMeasureVersionKeys[slot] = 0U;
        mMeasureVersionIndex.Unlink(slot);
    }
    mLastMeasureHitSlot = slot;
    mLastMeasureHitState = &state;
    return bounds;
}

CtrSingleScreenComposer::NdcBounds CtrSingleScreenComposer::MeasureNdcUncached(
    const DrawView& draw, const Sm3dlPicaDecodedDrawState& state, bool cornersOnly,
    std::array<uint64_t, 2>* uniformReads, std::vector<std::array<float, 2>>* points, bool farProbeOnly,
    const CompactActiveInputsView* compactInputs, bool allowFarProbe, bool* farSampledOut) const {
    // farProbeOnly: only the sample test below; bounds with FarOutside when
    // the draw lies far outside, otherwise bounds that are not Known.
    if (farSampledOut != nullptr) *farSampledOut = false;
    NdcBounds bounds;
    const auto& input = state.VertexInput;
    if (input.VertexCount == 0U || input.VertexCount > kMaximumMeasuredVertices) return bounds;
    const auto position = FindPositionOutput(draw.Registers, state);
    if (!position.Found) return bounds;

    PicaVertexProgramCpuInput program;
    program.Program = {draw.VertexShader.Program.data(), draw.VertexShader.ProgramWordCount};
    program.Swizzles = {draw.VertexShader.Swizzles.data(), draw.VertexShader.SwizzleWordCount};
    program.ProgramIdentity = draw.VertexShader.Program.MutationIdentity();
    program.SwizzleIdentity = draw.VertexShader.Swizzles.MutationIdentity();
    program.FloatUniforms = &draw.FloatUniforms;
    program.IntegerUniforms = &draw.VertexShader.IntegerUniforms;
    program.BooleanUniforms = &draw.VertexShader.BooleanUniforms;
    program.EntryPoint = state.ShaderInterface.VertexMainOffset;
    program.FloatUniformReads = uniformReads;

    PicaVertexProgramOutputSession session;
    if (!session.Init(program, position.Register)) return bounds;

    const bool hasCompactIn = compactInputs != nullptr && compactInputs->VertexCount >= input.VertexCount;
    DrawVertexFetcher fetcher;
    if (!hasCompactIn) {
        fetcher.Init(draw.DefaultAttributes, state);
        if (!cornersOnly) {
            fetcher.PrepareBatch(state, mMemory, input.VertexCount);
        }
    }

    const uint8_t posX = position.Component[0];
    const uint8_t posY = position.Component[1];
    const uint8_t posW = position.Component[3];
    const uint16_t sliceInputMask = session.LiveInputRegMask();

    // Reusable 16-register input buffer initialized to hardware defaults
    // (0, 0, 0, 1); compact loading overwrites only the live active registers.
    std::array<std::array<float, 4>, 16> evalInputs;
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

    const auto loadCompactIntoEval = [&](const CompactActiveInputsView& view, uint32_t index) noexcept {
        const auto* srcRow = view.Data + static_cast<size_t>(index) * view.ActiveRegCount;
        for (size_t k = 0U; k < liveRegCount; ++k) {
            evalInputs[liveRegs[k]] = srcRow[liveSlots[k]];
        }
    };

    const auto loadVertex = [&](uint32_t index) -> bool {
        if (hasCompactIn) {
            loadCompactIntoEval(*compactInputs, index);
            return true;
        }
        uint32_t vertex = 0U;
        return fetcher.VertexIndex(state, mMemory, index, vertex) &&
               fetcher.Fetch(draw.DefaultAttributes, state, mMemory, vertex, evalInputs);
    };

    const bool canAffine = session.CanUseAffineBounds(position.Component);
    const bool canFixedAddrAffine = !canAffine && session.CanUseFixedAddrAffineBounds(position.Component);

    // If compact active inputs were not supplied (e.g. >64-vertex text lines
    // or direct MeasureNdcUncached calls) and the output slice is statically
    // affine-eligible, gather compact active inputs once so large draws also
    // benefit from the affine shortcut and live-register deduplication.
    const CompactActiveInputsView* activeCompact = hasCompactIn ? compactInputs : nullptr;
    std::array<std::array<float, 4>, 256> stackCompactBuf;
    std::vector<std::array<float, 4>> heapCompactBuf;
    CompactActiveInputsView localCompactView{};
    if (!farProbeOnly && activeCompact == nullptr && !cornersOnly && points == nullptr &&
        input.VertexCount >= 4U && (canAffine || canFixedAddrAffine)) {
        const size_t regCount = fetcher.ActiveRegCount;
        const size_t totalVecs = static_cast<size_t>(input.VertexCount) * regCount;
        std::array<float, 4>* dstPtr = nullptr;
        if (totalVecs <= stackCompactBuf.size()) {
            dstPtr = stackCompactBuf.data();
        } else {
            heapCompactBuf.resize(totalVecs);
            dstPtr = heapCompactBuf.data();
        }
        bool gatheredAll = true;
        for (uint32_t idx = 0U; idx < input.VertexCount; ++idx) {
            uint32_t vertex = 0U;
            if (!fetcher.VertexIndex(state, mMemory, idx, vertex) ||
                !fetcher.FetchActive(draw.DefaultAttributes, state, mMemory, vertex,
                                     dstPtr + static_cast<size_t>(idx) * regCount)) {
                gatheredAll = false;
                break;
            }
        }
        if (gatheredAll) {
            localCompactView = {
                dstPtr,
                fetcher.ActiveRegs.data(),
                fetcher.RegToActiveSlot.data(),
                input.VertexCount,
                fetcher.ActiveRegMask,
                static_cast<uint8_t>(regCount),
            };
            activeCompact = &localCompactView;
            liveRegCount = buildLiveMap(*activeCompact, liveRegs, liveSlots);
        }
    }

    const auto evalIndicesExact = [&](const uint32_t* indices, size_t count,
                                      NdcBounds& outBounds) -> bool {
        NdcBounds b;
        bool anyPt = false;
        for (size_t i = 0U; i < count; ++i) {
            loadCompactIntoEval(*activeCompact, indices[i]);
            ++mEvaluations[0];
            std::array<float, 4> clip;
            if (!session.Eval(evalInputs, clip)) return false;
            const float w = clip[posW];
            if (!IsFiniteBits(w) || !(w > 0.0F)) return false;
            const float x = clip[posX] / w;
            const float y = clip[posY] / w;
            if (!IsFiniteBits(x) || !IsFiniteBits(y)) return false;
            if (std::fabs(w - 1.0F) > 1.0e-4F) b.Perspective = true;
            if (!anyPt) {
                b.MinX = b.MaxX = x;
                b.MinY = b.MaxY = y;
                anyPt = true;
            } else {
                b.MinX = std::min(b.MinX, x);
                b.MaxX = std::max(b.MaxX, x);
                b.MinY = std::min(b.MinY, y);
                b.MaxY = std::max(b.MaxY, y);
            }
            b.Any = true;
        }
        b.Known = anyPt;
        b.FarOutside = anyPt && (b.MinX > kFarOutsideView || b.MaxX < -kFarOutsideView ||
                                 b.MinY > kFarOutsideView || b.MaxY < -kFarOutsideView);
        outBounds = b;
        return anyPt;
    };

    const bool farSampleableTopology =
        state.Topology == Sm3dlPicaPrimitiveTopology::TriangleList ||
        (state.Topology == Sm3dlPicaPrimitiveTopology::GeometryShader &&
         !state.ShaderInterface.GeometryShaderEnabled);
    const bool tryFarProbe =
        allowFarProbe && farSampleableTopology && !cornersOnly && points == nullptr &&
        FarSamplingEnabled() &&
        (farProbeOnly ||
         (farSampledOut != nullptr && input.VertexCount > kFarSampleStride * 2U) ||
         (uniformReads == nullptr && input.VertexCount > kFarSampleMinimumVertices));

    const auto finishAffineReturn = [&](const NdcBounds& result) noexcept -> NdcBounds {
        if (tryFarProbe && !result.Perspective && result.FarOutside) {
            ++mMeasureFarSampled;
            if (farSampledOut != nullptr) *farSampledOut = true;
        }
        return result;
    };

    // Exact affine bounds shortcut: uses cached static OutputSlice affine
    // metadata first (zero per-draw symbolic walk when clip.w is draw-constant
    // and each varying axis is monotone), falling back to draw-time
    // zero-uniform refinement only when needed (e.g. DP4 ortho matrices).
    // Runs ahead of the strided far-outside probe because 2-5 exact evals are
    // both faster and exact compared to strided probing.
    if (!farProbeOnly && activeCompact != nullptr && !cornersOnly && points == nullptr &&
        input.VertexCount >= 4U && canAffine) {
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
            for (uint32_t v = 1U; v < input.VertexCount && allFinite; ++v) {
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
                    if (minVal[d] != maxVal[d]) {
                        varyingMask |= uint64_t{1} << depScalar[d];
                    }
                }
                bool wConst = effClass[posW] <= PicaVertexProgramCpuDetail::PicaSliceValueClass::Affine &&
                              (effDepMask[posW] & varyingMask) == 0ULL;
                uint64_t varyX = effDepMask[posX] & varyingMask;
                uint64_t varyY = effDepMask[posY] & varyingMask;
                bool monoX = (varyX == 0ULL) ||
                             (std::popcount(varyX) == 1 && (effDupMask[posX] & varyX) == 0ULL);
                bool monoY = (varyY == 0ULL) ||
                             (std::popcount(varyY) == 1 && (effDupMask[posY] & varyY) == 0ULL);
                // Lazily refine with draw-time zero uniforms only when static
                // dependencies did not already prove draw-constant w and
                // separable 1D monotone axes.
                if (!wConst || !monoX || !monoY) {
                    if (session.RefineAffineForDraw(effClass, effDepMask, effDupMask) &&
                        effClass[posX] <= PicaVertexProgramCpuDetail::PicaSliceValueClass::Affine &&
                        effClass[posY] <= PicaVertexProgramCpuDetail::PicaSliceValueClass::Affine &&
                        effClass[posW] <= PicaVertexProgramCpuDetail::PicaSliceValueClass::Affine) {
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
                if (wConst) {
                    const uint64_t posVaryMask = varyX | varyY;
                    std::array<size_t, 16> varyDepIdx{};
                    size_t varyCount = 0U;
                    for (size_t d = 0U; d < depCount; ++d) {
                        if ((posVaryMask & (uint64_t{1} << depScalar[d])) != 0ULL) {
                            varyDepIdx[varyCount++] = d;
                        }
                    }
                    auto findDepOfScalar = [&](uint64_t mask) noexcept -> size_t {
                        const uint8_t targetScalar = static_cast<uint8_t>(std::countr_zero(mask));
                        for (size_t d = 0U; d < depCount; ++d) {
                            if (depScalar[d] == targetScalar) return d;
                        }
                        return depCount;
                    };
                    if (varyCount == 0U) {
                        const uint32_t onlyZero = 0U;
                        if (evalIndicesExact(&onlyZero, 1U, bounds)) {
                            return finishAffineReturn(bounds);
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
                        std::sort(picks.begin(), picks.begin() + static_cast<std::ptrdiff_t>(pickCount));
                        if (evalIndicesExact(picks.data(), pickCount, bounds)) {
                            return finishAffineReturn(bounds);
                        }
                    } else if (varyCount <= 4U && input.VertexCount > varyCount + 4U) {
                        loadCompactIntoEval(*activeCompact, 0U);
                        ++mEvaluations[0];
                        std::array<float, 4> clip0;
                        bool probesOk = session.Eval(evalInputs, clip0) && clip0[posW] > 0.0F &&
                                        IsFiniteBits(clip0[posX]) && IsFiniteBits(clip0[posY]) &&
                                        IsFiniteBits(clip0[posW]);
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
                            const double delta = static_cast<double>(farVal) - static_cast<double>(baseVal);
                            if (delta == 0.0) {
                                probesOk = false;
                                break;
                            }
                            evalInputs[reg][comp] = farVal;
                            ++mEvaluations[0];
                            std::array<float, 4> clipK;
                            const bool ok = session.Eval(evalInputs, clipK);
                            evalInputs[reg][comp] = baseVal;
                            if (!ok || clipK[posW] != clip0[posW] ||
                                !IsFiniteBits(clipK[posX]) || !IsFiniteBits(clipK[posY])) {
                                probesOk = false;
                                break;
                            }
                            gx[k] = (static_cast<double>(clipK[posX]) - static_cast<double>(clip0[posX])) / delta;
                            gy[k] = (static_cast<double>(clipK[posY]) - static_cast<double>(clip0[posY])) / delta;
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
                            double minSx = 0.0, maxSx = 0.0, minSy = 0.0, maxSy = 0.0;
                            for (uint32_t v = 1U; v < input.VertexCount; ++v) {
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
                            const size_t maxCand =
                                std::min<size_t>(12U, static_cast<size_t>(input.VertexCount) - varyCount - 2U);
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
                                for (uint32_t v = 1U; v < input.VertexCount && candOk; ++v) {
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
                                std::sort(cand.begin(), cand.begin() + static_cast<std::ptrdiff_t>(candCount));
                                NdcBounds b;
                                const float w0 = clip0[posW];
                                const float x0 = clip0[posX] / w0;
                                const float y0 = clip0[posY] / w0;
                                bool evalOk = IsFiniteBits(x0) && IsFiniteBits(y0);
                                b.MinX = b.MaxX = x0;
                                b.MinY = b.MaxY = y0;
                                b.Perspective = std::fabs(w0 - 1.0F) > 1.0e-4F;
                                b.Any = true;
                                for (size_t c = 0U; c < candCount && evalOk; ++c) {
                                    if (cand[c] == 0U) continue;
                                    loadCompactIntoEval(*activeCompact, cand[c]);
                                    ++mEvaluations[0];
                                    std::array<float, 4> clip;
                                    if (!session.Eval(evalInputs, clip)) {
                                        evalOk = false;
                                        break;
                                    }
                                    const float w = clip[posW];
                                    if (w != w0) {
                                        evalOk = false;
                                        break;
                                    }
                                    const float x = clip[posX] / w;
                                    const float y = clip[posY] / w;
                                    if (!IsFiniteBits(x) || !IsFiniteBits(y)) {
                                        evalOk = false;
                                        break;
                                    }
                                    b.MinX = std::min(b.MinX, x);
                                    b.MaxX = std::max(b.MaxX, x);
                                    b.MinY = std::min(b.MinY, y);
                                    b.MaxY = std::max(b.MaxY, y);
                                }
                                if (evalOk) {
                                    b.Known = true;
                                    b.FarOutside =
                                        b.MinX > kFarOutsideView || b.MaxX < -kFarOutsideView ||
                                        b.MinY > kFarOutsideView || b.MaxY < -kFarOutsideView;
                                    return finishAffineReturn(b);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // A large orthographic independent-triangle draw (TriangleList, or topology
    // 3 with GeometryShaderEnabled == false, which all backends assemble as
    // independent TRIANGLES) whose sample vertices all lie far beyond the same
    // side of the view is taken as wholly there (NdcBounds::FarOutside). Not
    // for strips/fans, active geometry shaders, perspective draws (where a
    // vertex near w = 0+ projects far out while its triangle crosses the view),
    // corner tests or point lists. Non-multiples of 6 step by 3 so no odd
    // triangle is skipped. Runs after the single-group affine shortcut and
    // before grouped MOVA evaluation so parked multi-pane upper layout draws
    // are caught in one stride without polluting the measurement memo.
    if (tryFarProbe) {
        const auto pointOf = [&](uint32_t index, bool& perspective) -> std::optional<std::array<float, 2>> {
            if (!loadVertex(index)) return std::nullopt;
            ++mEvaluations[0];
            std::array<float, 4> clip;
            if (!session.Eval(evalInputs, clip)) {
                return std::nullopt;
            }
            const float w = clip[posW];
            if (IsNanBits(w) || !(w > 0.0F)) return std::nullopt;
            if (std::fabs(w - 1.0F) > 1.0e-4F) perspective = true;
            return std::array<float, 2>{clip[posX] / w, clip[posY] / w};
        };
        const uint32_t stride = (input.VertexCount % kFarSampleStride == 0U) ? kFarSampleStride : 3U;
        NdcBounds sampled;
        bool perspective = false;
        bool all = true;
        for (uint32_t index = 0; index < input.VertexCount && all;
             index = index + stride < input.VertexCount || index == input.VertexCount - 1U
                         ? index + stride
                         : input.VertexCount - 1U) {
            const auto point = pointOf(index, perspective);
            if (!point || perspective) {
                all = false;
                break;
            }
            if (index == 0U) {
                sampled.MinX = sampled.MaxX = (*point)[0];
                sampled.MinY = sampled.MaxY = (*point)[1];
            } else {
                sampled.MinX = std::min(sampled.MinX, (*point)[0]);
                sampled.MaxX = std::max(sampled.MaxX, (*point)[0]);
                sampled.MinY = std::min(sampled.MinY, (*point)[1]);
                sampled.MaxY = std::max(sampled.MaxY, (*point)[1]);
            }
        }
        if (all && !perspective && (sampled.MinX > kFarOutsideView || sampled.MaxX < -kFarOutsideView ||
                                    sampled.MinY > kFarOutsideView || sampled.MaxY < -kFarOutsideView)) {
            sampled.Known = true;
            sampled.Any = true;
            sampled.Perspective = false;
            sampled.FarOutside = true;
            ++mMeasureFarSampled;
            if (farSampledOut != nullptr) *farSampledOut = true;
            return sampled;
        }
    }
    if (farProbeOnly) return NdcBounds{};

    // Grouped affine shortcut for input-driven MOVA sprite shaders (e.g.
    // corner-selector + quad-index draws): vertices sharing identical
    // AddrDepMask bits compute identical a0 values, so within each group
    // clip.x/y are separable affine and clip.w is constant. Evaluates only
    // 2 corners per axis-aligned quad instead of all 4 (8 vs 21 on a
    // 24-vertex 4-quad lower sprite, 2 vs 4 on a 6-vertex sprite).
    if (activeCompact != nullptr && !cornersOnly && points == nullptr &&
        input.VertexCount >= 4U && canFixedAddrAffine) {
        const auto* slice = session.Slice();
        auto effClass = slice->FixedAddrClass;
        auto effDepMask = slice->FixedAddrDepMask;
        auto effDupMask = slice->FixedAddrDupMask;
        std::array<uint8_t, 2> addrSlot{};
        std::array<uint8_t, 2> addrComp{};
        size_t addrCount = 0U;
        for (uint64_t bits = slice->AddrDepMask; bits != 0ULL && addrCount < 2U; bits &= bits - 1ULL) {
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
            constexpr size_t kMaxAddrGroups = 8U;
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
            for (uint32_t v = 0U; v < input.VertexCount && groupOk; ++v) {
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
            if (groupOk && groupCount > 0U && groupCount * 2U < input.VertexCount) {
                uint64_t anyVaryMask = 0ULL;
                for (size_t g = 0U; g < groupCount; ++g) {
                    for (size_t d = 0U; d < depCount; ++d) {
                        if (groups[g].MinVal[d] != groups[g].MaxVal[d]) {
                            anyVaryMask |= uint64_t{1} << depScalar[d];
                        }
                    }
                }
                bool wConst = effClass[posW] <= PicaVertexProgramCpuDetail::PicaSliceValueClass::Affine &&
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
                    if (pickCount > 0U && pickCount < input.VertexCount) {
                        std::sort(picks.begin(), picks.begin() + static_cast<std::ptrdiff_t>(pickCount));
                        if (evalIndicesExact(picks.data(), pickCount, bounds)) {
                            return bounds;
                        }
                    }
                }
            }
        }
    }

    // Deduplicated evaluation path: compare only the live input registers read
    // by the output slice across up to 64 unique vertices (avoiding 256-byte
    // full-input copies and re-evaluating shared corners across multi-quad
    // sprites). When points != nullptr (NoteUpperIris), keep the rolling-4
    // deduplication window so inner-hole coordinate sampling stays unchanged.
    if (activeCompact != nullptr && points == nullptr) {
        const auto* compactData = activeCompact->Data;
        const size_t strideRegs = activeCompact->ActiveRegCount;
        std::array<uint64_t, 64> uniqueLo{};
        std::array<uint64_t, 64> uniqueHi{};
        std::array<uint32_t, 64> uniqueIdx{};
        size_t uniqueCount = 0U;
        bool any = false;
        for (uint32_t index = 0; index < input.VertexCount; ++index) {
            const auto* row = compactData + static_cast<size_t>(index) * strideRegs;
            const size_t known = std::min(uniqueCount, size_t{64U});
            if (liveRegCount == 0U) {
                if (uniqueCount != 0U) continue;
                uniqueCount = 1U;
            } else if (liveRegCount == 1U) {
                uint64_t lo = 0U, hi = 0U;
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
            ++mEvaluations[0];
            std::array<float, 4> clip;
            if (!session.Eval(evalInputs, clip)) {
                return bounds;
            }
            const float w = clip[posW];
            if (IsNanBits(w) || !(w > 0.0F)) return bounds;
            if (std::fabs(w - 1.0F) > 1.0e-4F) bounds.Perspective = true;
            const float x = clip[posX] / w;
            const float y = clip[posY] / w;
            // A draw that spans the view from side to side has every vertex on
            // one of its two sides (y is the presented horizontal axis).
            if (cornersOnly && std::fabs(y) < 0.995F) return bounds;
            if (!any) {
                bounds.MinX = bounds.MaxX = x;
                bounds.MinY = bounds.MaxY = y;
                any = true;
            } else {
                bounds.MinX = std::min(bounds.MinX, x);
                bounds.MaxX = std::max(bounds.MaxX, x);
                bounds.MinY = std::min(bounds.MinY, y);
                bounds.MaxY = std::max(bounds.MaxY, y);
            }
            bounds.Any = true;
        }
        bounds.Known = any;
        bounds.FarOutside = any && (bounds.MinX > kFarOutsideView || bounds.MaxX < -kFarOutsideView ||
                                    bounds.MinY > kFarOutsideView || bounds.MaxY < -kFarOutsideView);
        return bounds;
    }

    // Streaming fallback (cornersOnly without compact inputs, points != nullptr,
    // or failed batch fetch).
    std::array<std::array<std::array<float, 4>, 16>, 4> recentStorage;
    size_t recentCount = 0;
    bool any = false;
    for (uint32_t index = 0; index < input.VertexCount; ++index) {
        if (!loadVertex(index)) return bounds;
        const size_t known = std::min(recentCount, size_t{4U});
        bool repeated = false;
        for (size_t earlier = 0; earlier < known; ++earlier) {
            if (std::memcmp(recentStorage[earlier].data(), evalInputs.data(), sizeof(evalInputs)) == 0) {
                repeated = true;
                break;
            }
        }
        if (repeated) continue;
        recentStorage[recentCount++ & 3U] = evalInputs;
        ++mEvaluations[0];
        std::array<float, 4> clip;
        if (!session.Eval(evalInputs, clip)) {
            return bounds;
        }
        const float w = clip[posW];
        if (IsNanBits(w) || !(w > 0.0F)) return bounds;
        if (std::fabs(w - 1.0F) > 1.0e-4F) bounds.Perspective = true;
        const float x = clip[posX] / w;
        const float y = clip[posY] / w;
        // A draw that spans the view from side to side has every vertex on
        // one of its two sides (y is the presented horizontal axis).
        if (cornersOnly && std::fabs(y) < 0.995F) return bounds;
        if (points != nullptr) points->push_back({x, y});
        if (!any) {
            bounds.MinX = bounds.MaxX = x;
            bounds.MinY = bounds.MaxY = y;
            any = true;
        } else {
            bounds.MinX = std::min(bounds.MinX, x);
            bounds.MaxX = std::max(bounds.MaxX, x);
            bounds.MinY = std::min(bounds.MinY, y);
            bounds.MaxY = std::max(bounds.MaxY, y);
        }
        bounds.Any = true;
    }
    bounds.Known = any;
    bounds.FarOutside = any && (bounds.MinX > kFarOutsideView || bounds.MaxX < -kFarOutsideView ||
                                bounds.MinY > kFarOutsideView || bounds.MaxY < -kFarOutsideView);
    return bounds;
}

// config/fade_memo (desktop SM3DL_FADE_MEMO): off unless it starts with 1
// (an empty file on Switch also turns it on). Deduplicates repeated quad
// vertices in AlphaColorComponents and caches its result per (program,
// deduplicated inputs, all read float uniform rows including index rows).
static bool FadeMemoEnabled() {
#if defined(__SWITCH__)
    static const bool enabled = [] {
        if (std::FILE* file = std::fopen(StarboardCtr::GetTitleHooks().Identity.SwitchConfigPath("fade_memo").c_str(), "rb")) {
            const int first = std::fgetc(file);
            std::fclose(file);
            return first == EOF || first != '0';
        }
        return false;
    }();
    return enabled;
#else
    const char* value = std::getenv("SM3DL_FADE_MEMO");
    return value != nullptr && value[0] == '1';
#endif
}

// The float uniform components the draw's alpha output is proportional to:
// rows the alpha is computed from (row tracking over every vertex), without
// the rows that reach an address register or a branch (the corner index of a
// layout pane) and the rows the position is computed from; of those, each
// component whose halving halves the alpha of every vertex. On the title
// prompt: one component of each corner colour row.
std::optional<CtrSingleScreenComposer::UniformComponents> CtrSingleScreenComposer::AlphaColorComponents(
    const DrawView& draw, const Sm3dlPicaDecodedDrawState& state) const {
    const auto& input = state.VertexInput;
    if (input.VertexCount == 0U || input.VertexCount > 64U) return std::nullopt;
    int alphaRegister = -1;
    int alphaComponent = 0;
    // The colour outputs (semantics 8 to 10): they must stay as they are.
    std::array<int, 3> colorRegister{-1, -1, -1};
    std::array<int, 3> colorComponent{0, 0, 0};
    std::array<uint32_t, 7> outputMap{};
    unsigned mapIndex = 0;
    for (unsigned r = 0; r < 16U && mapIndex < 7U; ++r) {
        if ((state.ShaderInterface.OutputMask & (1U << r)) == 0U) continue;
        const uint32_t map = draw.Registers[kOutputMapRegister + mapIndex];
        outputMap[mapIndex++] = map;
        for (unsigned c = 0; c < 4U; ++c) {
            const uint32_t semantic = (map >> (c * 8U)) & 0x1FU;
            if (semantic == 11U) {
                alphaRegister = static_cast<int>(r);
                alphaComponent = static_cast<int>(c);
            } else if (semantic >= 8U && semantic <= 10U) {
                colorRegister[semantic - 8U] = static_cast<int>(r);
                colorComponent[semantic - 8U] = static_cast<int>(c);
            }
        }
    }
    const auto colorOf = [&](const PicaVertexProgramCpuResult& result) {
        std::array<float, 3> color{};
        for (size_t k = 0; k < 3U; ++k) {
            if (colorRegister[k] >= 0) {
                color[k] = result.Outputs[static_cast<size_t>(colorRegister[k])][static_cast<size_t>(colorComponent[k])];
            }
        }
        return color;
    };
    const auto position = FindPositionOutput(draw.Registers, state);
    if (alphaRegister < 0 || !position.Found) return std::nullopt;

    const bool useMemo = FadeMemoEnabled();
    const auto& shader = draw.VertexShader;
    std::vector<std::array<std::array<float, 4>, 16>> uniqueInputs;
    uint64_t memoKey = 0;
    if (useMemo && shader.ProgramWordCount <= shader.Program.size() &&
        shader.SwizzleWordCount <= shader.Swizzles.size()) {
        uniqueInputs.reserve(input.VertexCount);
        std::array<std::array<float, 4>, 16> fetched{};
        for (uint32_t index = 0; index < input.VertexCount; ++index) {
            uint32_t vertex = input.VertexOffset + index;
            if (input.Indexed) {
                if (input.IndicesAre16Bit) {
                    uint16_t raw = 0;
                    if (!ReadValue(mMemory, input.IndexPhysicalAddress + index * 2U, raw)) return std::nullopt;
                    vertex = raw;
                } else {
                    uint8_t raw = 0;
                    if (!ReadValue(mMemory, input.IndexPhysicalAddress + index, raw)) return std::nullopt;
                    vertex = raw;
                }
            }
            if (!FetchVertex(draw.DefaultAttributes, state, mMemory, vertex, fetched)) return std::nullopt;
            const size_t window = std::min<size_t>(uniqueInputs.size(), 4U);
            bool repeated = false;
            for (size_t back = 1U; back <= window && !repeated; ++back) {
                repeated = std::memcmp(uniqueInputs[uniqueInputs.size() - back].data(), fetched.data(),
                                       sizeof(fetched)) == 0;
            }
            if (!repeated) uniqueInputs.push_back(fetched);
        }
        memoKey = (uint64_t{uniqueInputs.size()} << 40U) ^
                  (uint64_t{state.ShaderInterface.VertexMainOffset} << 20U) ^ shader.ProgramWordCount ^
                  (uint64_t{state.ShaderInterface.OutputMask} << 48U);
        const auto* cursor = reinterpret_cast<const uint8_t*>(uniqueInputs.data());
        for (size_t bytes = uniqueInputs.size() * sizeof(uniqueInputs[0]); bytes >= 8U; bytes -= 8U, cursor += 8U) {
            uint64_t word = 0;
            std::memcpy(&word, cursor, 8U);
            memoKey = (memoKey ^ word) * 0x9E3779B97F4A7C15ULL;
            memoKey ^= memoKey >> 29U;
        }
        const size_t programBytes = shader.ProgramWordCount * sizeof(uint32_t);
        const size_t swizzleBytes = shader.SwizzleWordCount * sizeof(uint32_t);
        const auto readUniformsMatch = [&](const FadeMemo& memo) {
            for (size_t half = 0; half < memo.FloatUniformReads.size(); ++half) {
                for (uint64_t bits = memo.FloatUniformReads[half]; bits != 0U; bits &= bits - 1U) {
                    const size_t idx = half * 64U + static_cast<size_t>(std::countr_zero(bits));
                    if (!SameBytes16(&memo.FloatUniforms[idx], &draw.FloatUniforms[idx])) {
                        return false;
                    }
                }
            }
            return true;
        };
        for (const FadeMemo& memo : mFadeMemo) {
            if (memo.Key != memoKey || memo.Inputs.size() != uniqueInputs.size() ||
                memo.Program.size() != shader.ProgramWordCount || memo.Swizzles.size() != shader.SwizzleWordCount ||
                memo.EntryPoint != state.ShaderInterface.VertexMainOffset ||
                memo.OutputMask != state.ShaderInterface.OutputMask || memo.OutputMap != outputMap ||
                !SameBytes16(&memo.IntegerUniforms, &shader.IntegerUniforms) ||
                !SameBytes16(&memo.BooleanUniforms, &shader.BooleanUniforms) ||
                std::memcmp(memo.Inputs.data(), uniqueInputs.data(),
                            uniqueInputs.size() * sizeof(uniqueInputs[0])) != 0 ||
                !readUniformsMatch(memo) ||
                std::memcmp(memo.Program.data(), shader.Program.data(), programBytes) != 0 ||
                std::memcmp(memo.Swizzles.data(), shader.Swizzles.data(), swizzleBytes) != 0) {
                continue;
            }
            ++mFadeMemoHits;
            return memo.Found;
        }
        ++mFadeMemoMisses;
    }

    std::array<uint64_t, 2> uniformReads{};
    const auto saveMemo = [&](const std::optional<UniformComponents>& result) -> const std::optional<UniformComponents>& {
        if (useMemo && !uniqueInputs.empty()) {
            constexpr size_t kFadeMemoEntries = 96U;
            if (mFadeMemo.size() < kFadeMemoEntries) mFadeMemo.emplace_back();
            FadeMemo& memo = mFadeMemo[mFadeMemoNext % mFadeMemo.size()];
            mFadeMemoNext = (mFadeMemoNext + 1U) % kFadeMemoEntries;
            memo.Key = memoKey;
            memo.Program.assign(shader.Program.data(), shader.Program.data() + shader.ProgramWordCount);
            memo.Swizzles.assign(shader.Swizzles.data(), shader.Swizzles.data() + shader.SwizzleWordCount);
            memo.FloatUniforms = draw.FloatUniforms;
            memo.FloatUniformReads = uniformReads;
            memo.IntegerUniforms = shader.IntegerUniforms;
            memo.BooleanUniforms = shader.BooleanUniforms;
            memo.EntryPoint = state.ShaderInterface.VertexMainOffset;
            memo.OutputMask = state.ShaderInterface.OutputMask;
            memo.OutputMap = outputMap;
            memo.Inputs = std::move(uniqueInputs);
            memo.Found = result;
        }
        return result;
    };

    PicaVertexProgramCpuInput program;
    program.Program = {draw.VertexShader.Program.data(), draw.VertexShader.ProgramWordCount};
    program.Swizzles = {draw.VertexShader.Swizzles.data(), draw.VertexShader.SwizzleWordCount};
    program.ProgramIdentity = draw.VertexShader.Program.MutationIdentity();
    program.SwizzleIdentity = draw.VertexShader.Swizzles.MutationIdentity();
    program.FloatUniforms = &draw.FloatUniforms;
    program.IntegerUniforms = &draw.VertexShader.IntegerUniforms;
    program.BooleanUniforms = &draw.VertexShader.BooleanUniforms;
    program.EntryPoint = state.ShaderInterface.VertexMainOffset;
    if (useMemo) program.FloatUniformReads = &uniformReads;
    // A draw whose vertex alpha is 0 everywhere shows what its texture shows
    // (the item ring): its vertex alpha cannot fade it.
    {
        std::array<std::array<float, 4>, 16> probe{};
        bool anyAlpha = false;
        const size_t probeCount = useMemo ? uniqueInputs.size() : static_cast<size_t>(input.VertexCount);
        for (size_t index = 0; index < probeCount && !anyAlpha; ++index) {
            const auto* vertexInputs = &probe;
            if (useMemo) {
                vertexInputs = &uniqueInputs[index];
            } else {
                uint32_t vertex = input.VertexOffset + static_cast<uint32_t>(index);
                if (input.Indexed) {
                    if (input.IndicesAre16Bit) {
                        uint16_t raw = 0;
                        if (!ReadValue(mMemory, input.IndexPhysicalAddress + static_cast<uint32_t>(index) * 2U, raw)) return std::nullopt;
                        vertex = raw;
                    } else {
                        uint8_t raw = 0;
                        if (!ReadValue(mMemory, input.IndexPhysicalAddress + static_cast<uint32_t>(index), raw)) return std::nullopt;
                        vertex = raw;
                    }
                }
                if (!FetchVertex(draw.DefaultAttributes, state, mMemory, vertex, probe)) return std::nullopt;
            }
            ++mEvaluations[1];
            const auto result = EvaluatePicaVertexProgramOnCpu(program, *vertexInputs);
            if (!result.Completed) return std::nullopt;
            anyAlpha = std::fabs(result.Outputs[static_cast<size_t>(alphaRegister)][static_cast<size_t>(alphaComponent)]) > 1.0e-4F;
        }
        if (!anyAlpha) {
            if (useMemo) {
                // Ensure uniformReads covers all unique vertices so a later draw
                // whose remaining corners turn non-zero does not false-hit.
                for (size_t index = 0; index < uniqueInputs.size(); ++index) {
                    const auto result = EvaluatePicaVertexProgramOnCpu(program, uniqueInputs[index]);
                    if (!result.Completed) return std::nullopt;
                }
            }
            std::optional<UniformComponents> none;
            return saveMemo(none);
        }
    }
    std::array<uint64_t, 2> rows{};
    std::array<uint64_t, 2> excluded{};
    std::vector<std::array<std::array<float, 4>, 16>> vertices;
    std::vector<float> alphas;
    std::vector<std::array<float, 3>> colors;
    std::array<std::array<float, 4>, 16> inputs{};
    const size_t baseCount = useMemo ? uniqueInputs.size() : static_cast<size_t>(input.VertexCount);
    for (size_t index = 0; index < baseCount; ++index) {
        const auto* vertexInputs = &inputs;
        if (useMemo) {
            vertexInputs = &uniqueInputs[index];
        } else {
            uint32_t vertex = input.VertexOffset + static_cast<uint32_t>(index);
            if (input.Indexed) {
                if (input.IndicesAre16Bit) {
                    uint16_t raw = 0;
                    if (!ReadValue(mMemory, input.IndexPhysicalAddress + static_cast<uint32_t>(index) * 2U, raw)) return std::nullopt;
                    vertex = raw;
                } else {
                    uint8_t raw = 0;
                    if (!ReadValue(mMemory, input.IndexPhysicalAddress + static_cast<uint32_t>(index), raw)) return std::nullopt;
                    vertex = raw;
                }
            }
            if (!FetchVertex(draw.DefaultAttributes, state, mMemory, vertex, inputs)) return std::nullopt;
        }
        PicaVertexProgramCpuTaint taint;
        program.Taint = &taint;
        ++mEvaluations[2];
        const auto result = EvaluatePicaVertexProgramOnCpu(program, *vertexInputs);
        if (!result.Completed) return std::nullopt;
        for (size_t k = 0; k < 2U; ++k) {
            rows[k] |= taint.Outputs[static_cast<size_t>(alphaRegister)][static_cast<size_t>(alphaComponent)][k];
            excluded[k] |= taint.Discrete[k];
            uniformReads[k] |= taint.Read[k];
            for (size_t c = 0; c < 4U; ++c) excluded[k] |= taint.Outputs[position.Register][c][k];
        }
        vertices.push_back(*vertexInputs);
        alphas.push_back(result.Outputs[static_cast<size_t>(alphaRegister)][static_cast<size_t>(alphaComponent)]);
        colors.push_back(colorOf(result));
    }
    program.Taint = nullptr;
    program.FloatUniformReads = nullptr;
    UniformComponents found{};
    bool any = false;
    auto uniforms = draw.FloatUniforms;
    program.FloatUniforms = &uniforms;
    for (size_t row = 0; row < uniforms.size(); ++row) {
        if (((rows[row / 64U] & ~excluded[row / 64U]) >> (row % 64U) & 1U) == 0U) continue;
        for (size_t component = 0; component < 4U; ++component) {
            const float original = uniforms[row][component];
            // The alpha is proportional to the component when halving it
            // halves the alpha of each vertex it changes (a pane's corners
            // may each have a colour row of their own) and leaves every
            // vertex's red, green and blue as they are or halves all three
            // with it (a component that changes the colour any other way
            // would tint the piece).
            if (original == 0.0F) continue;
            uniforms[row][component] = original * 0.5F;
            bool halves = true;
            bool changed = false;
            for (size_t n = 0; n < vertices.size() && halves; ++n) {
                ++mEvaluations[3];
                const auto result = EvaluatePicaVertexProgramOnCpu(program, vertices[n]);
                if (!result.Completed) {
                    uniforms[row][component] = original;
                    return std::nullopt;
                }
                const float alpha = result.Outputs[static_cast<size_t>(alphaRegister)][static_cast<size_t>(alphaComponent)];
                const bool same = std::fabs(alpha - alphas[n]) <= 1.0e-6F;
                if (!same) changed = true;
                if (!same && std::fabs(alpha - alphas[n] * 0.5F) > 1.0e-4F) halves = false;
                // Red, green and blue: all as they were, or all halved with
                // the alpha (a pane whose colour is multiplied by its alpha).
                const auto color = colorOf(result);
                bool kept = true;
                bool halved = true;
                for (size_t k = 0; k < 3U; ++k) {
                    if (std::fabs(color[k] - colors[n][k]) > 1.0e-5F) kept = false;
                    if (std::fabs(color[k] - colors[n][k] * 0.5F) > 1.0e-4F) halved = false;
                }
                if (!kept && !(halved && !same)) halves = false;
            }
            uniforms[row][component] = original;
            if (halves && changed) {
                found[component][row / 64U] |= uint64_t{1} << (row % 64U);
                any = true;
            }
        }
    }
    std::optional<UniformComponents> out;
    if (any) out = found;
    return saveMemo(out);
}

std::optional<std::array<float, 4>> CtrSingleScreenComposer::MeasureVertexColor(
    const DrawView& draw, const Sm3dlPicaDecodedDrawState& state) const {
    const auto& input = state.VertexInput;
    if (input.VertexCount == 0U) return std::nullopt;
    // The output register and component of each colour semantic (8 to 11).
    std::array<int, 4> reg{-1, -1, -1, -1};
    std::array<int, 4> component{0, 0, 0, 0};
    unsigned mapIndex = 0;
    for (unsigned r = 0; r < 16U && mapIndex < 7U; ++r) {
        if ((state.ShaderInterface.OutputMask & (1U << r)) == 0U) continue;
        const uint32_t map = draw.Registers[kOutputMapRegister + mapIndex++];
        for (unsigned c = 0; c < 4U; ++c) {
            const uint32_t semantic = (map >> (c * 8U)) & 0x1FU;
            if (semantic >= 8U && semantic <= 11U) {
                reg[semantic - 8U] = static_cast<int>(r);
                component[semantic - 8U] = static_cast<int>(c);
            }
        }
    }
    if (reg[3] < 0) return std::nullopt;
    uint32_t vertex = input.VertexOffset;
    if (input.Indexed) {
        if (input.IndicesAre16Bit) {
            uint16_t raw = 0;
            if (!ReadValue(mMemory, input.IndexPhysicalAddress, raw)) return std::nullopt;
            vertex = raw;
        } else {
            uint8_t raw = 0;
            if (!ReadValue(mMemory, input.IndexPhysicalAddress, raw)) return std::nullopt;
            vertex = raw;
        }
    }
    std::array<std::array<float, 4>, 16> inputs{};
    if (!FetchVertex(draw.DefaultAttributes, state, mMemory, vertex, inputs)) return std::nullopt;
    PicaVertexProgramCpuInput program;
    program.Program = {draw.VertexShader.Program.data(), draw.VertexShader.ProgramWordCount};
    program.Swizzles = {draw.VertexShader.Swizzles.data(), draw.VertexShader.SwizzleWordCount};
    program.ProgramIdentity = draw.VertexShader.Program.MutationIdentity();
    program.SwizzleIdentity = draw.VertexShader.Swizzles.MutationIdentity();
    program.FloatUniforms = &draw.FloatUniforms;
    program.IntegerUniforms = &draw.VertexShader.IntegerUniforms;
    program.BooleanUniforms = &draw.VertexShader.BooleanUniforms;
    program.EntryPoint = state.ShaderInterface.VertexMainOffset;
    ++mEvaluations[4];
    const auto result = EvaluatePicaVertexProgramOnCpu(program, inputs);
    if (!result.Completed) return std::nullopt;
    std::array<float, 4> color{1.0F, 1.0F, 1.0F, 1.0F};
    for (size_t k = 0; k < 4U; ++k) {
        if (reg[k] >= 0) color[k] = result.Outputs[static_cast<size_t>(reg[k])][static_cast<size_t>(component[k])];
    }
    return color;
}

#if !defined(__SWITCH__)
// Desktop diagnostics: SM3DL_PARTICLE_ROWS_DUMP=<file> lists, for 3D draws
// with at most 3 vertex attributes (the effect system's particle batches),
// the float uniform rows each vertex's position is computed from (row
// tracking), for the first 400 such draws after SM3DL_PARTICLE_ROWS_FROM
// of them.
void CtrSingleScreenComposer::DumpParticleRows(const DrawView& draw) {
    static std::FILE* const file = [] {
        const char* path = std::getenv("SM3DL_PARTICLE_ROWS_DUMP");
        return path != nullptr ? std::fopen(path, "w") : nullptr;
    }();
    if (file == nullptr) return;
    static const unsigned long from = [] {
        const char* value = std::getenv("SM3DL_PARTICLE_ROWS_FROM");
        return value != nullptr ? std::strtoul(value, nullptr, 10) : 0UL;
    }();
    static unsigned long seen = 0;
    Sm3dlPicaDecodedDrawState state;
    if (!DecodeSm3dlPicaDrawState(draw.Registers, draw.Indexed, state, nullptr)) return;
    const auto& input = state.VertexInput;
    if (input.AttributeCount > 3U || input.VertexCount < 4U || input.VertexCount > 600U) return;
    if (seen++ < from || seen > from + 400UL) return;
    const auto position = FindPositionOutput(draw.Registers, state);
    if (!position.Found) return;
    PicaVertexProgramCpuInput program;
    program.Program = {draw.VertexShader.Program.data(), draw.VertexShader.ProgramWordCount};
    program.Swizzles = {draw.VertexShader.Swizzles.data(), draw.VertexShader.SwizzleWordCount};
    program.ProgramIdentity = draw.VertexShader.Program.MutationIdentity();
    program.SwizzleIdentity = draw.VertexShader.Swizzles.MutationIdentity();
    program.FloatUniforms = &draw.FloatUniforms;
    program.IntegerUniforms = &draw.VertexShader.IntegerUniforms;
    program.BooleanUniforms = &draw.VertexShader.BooleanUniforms;
    program.EntryPoint = state.ShaderInterface.VertexMainOffset;
    PicaVertexProgramCpuTaint taint;
    program.Taint = &taint;
    std::fprintf(file, "draw %lu vertices=%u attributes=%u words=%zu entry=%u\n", seen, input.VertexCount,
                 static_cast<unsigned>(input.AttributeCount), draw.VertexShader.ProgramWordCount,
                 static_cast<unsigned>(state.ShaderInterface.VertexMainOffset));
    std::array<std::array<float, 4>, 16> inputs{};
    for (uint32_t index = 0; index < input.VertexCount; ++index) {
        uint32_t vertex = input.VertexOffset + index;
        if (input.Indexed) {
            if (input.IndicesAre16Bit) {
                uint16_t raw = 0;
                if (!ReadValue(mMemory, input.IndexPhysicalAddress + index * 2U, raw)) return;
                vertex = raw;
            } else {
                uint8_t raw = 0;
                if (!ReadValue(mMemory, input.IndexPhysicalAddress + index, raw)) return;
                vertex = raw;
            }
        }
        if (!FetchVertex(draw.DefaultAttributes, state, mMemory, vertex, inputs)) return;
        const auto result = EvaluatePicaVertexProgramOnCpu(program, inputs);
        if (!result.Completed) {
            std::fprintf(file, "  v%u not completed\n", index);
            return;
        }
        std::array<uint64_t, 2> rows{};
        for (unsigned component = 0; component < 4U; ++component) {
            rows[0] |= taint.Outputs[position.Register][component][0];
            rows[1] |= taint.Outputs[position.Register][component][1];
        }
        std::fprintf(file, "  v%u in0=(%g %g %g %g) rows:", index, inputs[0][0], inputs[0][1], inputs[0][2], inputs[0][3]);
        for (unsigned row = 0; row < 96U; ++row)
            if ((rows[row / 64U] >> (row % 64U)) & 1U) std::fprintf(file, " %u", row);
        std::fprintf(file, " | discrete:");
        for (unsigned row = 0; row < 96U; ++row)
            if ((taint.Discrete[row / 64U] >> (row % 64U)) & 1U) std::fprintf(file, " %u", row);
        std::fprintf(file, "\n");
    }
    std::fflush(file);
}
#endif

bool CtrSingleScreenComposer::FlatRowsActive() const noexcept {
    return mFlatRows != Fast::PicaAbCycle::Toggled(Fast::PicaAbCycle::kFlat);
}

void CtrSingleScreenComposer::NoteFlatRows(const DrawView& draw, const Sm3dlPicaDecodedDrawState& state) {
    // Every vertex with row tracking; the rows of the position components
    // against those of every other output component the output map uses.
    // Text draws have up to about 40 glyphs (6 vertices each). Behind a memo
    // (FlatRowsMemo); only with config/interp_flat.
    constexpr uint32_t kMaximumFlatRowVertices = 256U;
    if (!FlatRowsActive()) return;
    const auto& input = state.VertexInput;
    if (input.VertexCount == 0U || input.VertexCount > kMaximumFlatRowVertices) return;
    const auto position = FindPositionOutput(draw.Registers, state);
    if (!position.Found) return;
    uint32_t positionComponents = 0U;
    for (const uint8_t component : position.Component) positionComponents |= 1U << (component & 3U);
    // Window-frame border draws with an 8x8 solid texture (e.g. WinWipeRingLT
    // using MyBase.bclim) scale border UVs with c7 alongside position; preserve
    // bit 7 in PositionOnly so FlatPositionRows can interpolate the iris border.
    constexpr uint64_t kWindowBorderRowBit = uint64_t{1} << 7U;
    const bool preserveWindowBorderC7 =
        state.Textures[0].Enabled && state.Textures[0].Width == 8U && state.Textures[0].Height == 8U;

    const auto& shader = draw.VertexShader;
    const uint64_t programIdentity = shader.Program.MutationIdentity();
    const uint64_t swizzleIdentity = shader.Swizzles.MutationIdentity();
    const uint32_t entryPoint = state.ShaderInterface.VertexMainOffset;
    const uint32_t outputMask = state.ShaderInterface.OutputMask & 0xFFFFU;
    // Colour / alpha output components (semantics 8-11), 4 bits per output register.
    uint64_t colorMaskBits = 0U;
    {
        unsigned mapIndex = 0U;
        for (uint32_t m = outputMask; m != 0U && mapIndex < 7U; m &= m - 1U) {
            const unsigned reg = static_cast<unsigned>(std::countr_zero(m));
            const uint32_t map = draw.Registers[kOutputMapRegister + mapIndex++];
            for (unsigned c = 0U; c < 4U; ++c) {
                const uint32_t semantic = (map >> (c * 8U)) & 0x1FU;
                if (semantic >= 8U && semantic <= 11U) {
                    colorMaskBits |= uint64_t{1} << (reg * 4U + c);
                }
            }
        }
    }
    const auto isColorComponent = [&](unsigned reg, unsigned component) noexcept {
        return ((colorMaskBits >> (reg * 4U + component)) & 1ULL) != 0ULL;
    };
    if (shader.ProgramWordCount <= shader.Program.size() &&
        shader.SwizzleWordCount <= shader.Swizzles.size()) {
        static_assert(sizeof(shader.BooleanUniforms) == 16U);
        constexpr uint64_t kValidFlag = uint64_t{1} << 63U;
        constexpr uint64_t kStaticFlag = uint64_t{1} << 62U;
        uint64_t boolLo = 0U;
        uint64_t boolHi = 0U;
        std::memcpy(&boolLo, shader.BooleanUniforms.data(), 8U);
        std::memcpy(&boolHi, shader.BooleanUniforms.data() + 8U, 8U);
        const bool cacheable =
            programIdentity != 0U && swizzleIdentity != 0U &&
            entryPoint < 4096U && position.Register < 16U;
        uint64_t meta = 0U;
        StaticFlatFactsEntry* cacheSlot = nullptr;
        bool skipStaticQuery = false;
        if (cacheable) {
            meta = kValidFlag |
                   static_cast<uint64_t>(shader.ProgramWordCount) |
                   (static_cast<uint64_t>(shader.SwizzleWordCount) << 13U) |
                   (static_cast<uint64_t>(entryPoint) << 26U) |
                   (static_cast<uint64_t>(outputMask) << 38U) |
                   (static_cast<uint64_t>(position.Register) << 54U) |
                   (static_cast<uint64_t>(positionComponents) << 58U);
            const uint64_t borderSalt = preserveWindowBorderC7 ? 0x517CC1B727220A95ULL : 0ULL;
            const size_t slot = static_cast<size_t>(
                ((programIdentity ^ swizzleIdentity ^ meta ^ colorMaskBits ^ boolLo ^ boolHi ^ borderSalt) *
                 0x9E3779B97F4A7C15ULL) >>
                59U);
            cacheSlot = &mStaticFlatFactsCache[slot];
            const uint64_t storedMeta = cacheSlot->Meta;
            if ((((storedMeta ^ meta) & ~kStaticFlag) |
                 (cacheSlot->ProgramIdentity ^ programIdentity) |
                 (cacheSlot->SwizzleIdentity ^ swizzleIdentity) |
                 (cacheSlot->ColorMask ^ colorMaskBits) |
                 (cacheSlot->BoolLo ^ boolLo) |
                 (cacheSlot->BoolHi ^ boolHi)) == 0U &&
                cacheSlot->PreserveC7 == preserveWindowBorderC7) {
                if ((storedMeta & kStaticFlag) != 0U) {
                    ++mFlatRowsMemoHits;
                    mQueue.SetNextDrawFlatRows(cacheSlot->Facts);
                    return;
                }
                skipStaticQuery = true;
            }
        }
        if (!skipStaticQuery) {
            PicaVertexProgramCpuInput staticQuery;
            staticQuery.Program = {shader.Program.data(), shader.ProgramWordCount};
            staticQuery.Swizzles = {shader.Swizzles.data(), shader.SwizzleWordCount};
            staticQuery.ProgramIdentity = programIdentity;
            staticQuery.SwizzleIdentity = swizzleIdentity;
            staticQuery.BooleanUniforms = &shader.BooleanUniforms;
            staticQuery.EntryPoint = entryPoint;
            const PicaVertexProgramCpuTaint* staticTaint =
                TryGetStaticPicaVertexProgramTaint(staticQuery);
            if (staticTaint != nullptr) {
                using Rows = std::array<uint64_t, 2>;
                Rows vertexPosition{};
                Rows vertexColor{};
                Rows otherRows{};
                const auto add = [](Rows& to, const Rows& from) noexcept {
                    to[0] |= from[0];
                    to[1] |= from[1];
                };
                for (uint32_t outMask = outputMask; outMask != 0U; outMask &= outMask - 1U) {
                    const unsigned reg = static_cast<unsigned>(std::countr_zero(outMask));
                    for (unsigned component = 0; component < 4U; ++component) {
                        const bool isPosition =
                            reg == position.Register && (positionComponents & (1U << component)) != 0U;
                        if (isPosition) {
                            add(vertexPosition, staticTaint->Outputs[reg][component]);
                        } else if (isColorComponent(reg, component)) {
                            add(vertexColor, staticTaint->Outputs[reg][component]);
                        } else {
                            add(otherRows, staticTaint->Outputs[reg][component]);
                        }
                    }
                }
                Sm3dlPicaFlatRowFacts facts;
                for (size_t word = 0; word < 2U; ++word) {
                    facts.PositionOnly[word] =
                        vertexPosition[word] & ~vertexColor[word] & ~otherRows[word] & ~staticTaint->Discrete[word];
                    facts.ColorOnly[word] =
                        vertexColor[word] & ~vertexPosition[word] & ~otherRows[word] & ~staticTaint->Discrete[word];
                }
                if (preserveWindowBorderC7 &&
                    (vertexPosition[0] & kWindowBorderRowBit) != 0U &&
                    (otherRows[0] & kWindowBorderRowBit) != 0U &&
                    (vertexColor[0] & kWindowBorderRowBit) == 0U &&
                    (staticTaint->Discrete[0] & kWindowBorderRowBit) == 0U) {
                    facts.PositionOnly[0] |= kWindowBorderRowBit;
                }
                facts.Read = staticTaint->Read;
                facts.Discrete = staticTaint->Discrete;
                facts.Known = true;
                if (cacheSlot != nullptr) {
                    *cacheSlot = {meta | kStaticFlag,
                                  programIdentity,
                                  swizzleIdentity,
                                  colorMaskBits,
                                  boolLo,
                                  boolHi,
                                  facts,
                                  preserveWindowBorderC7};
                }
                ++mFlatRowsMemoHits;
                mQueue.SetNextDrawFlatRows(facts);
                return;
            }
            if (cacheSlot != nullptr) {
                *cacheSlot = {meta,
                              programIdentity,
                              swizzleIdentity,
                              colorMaskBits,
                              boolLo,
                              boolHi,
                              {},
                              preserveWindowBorderC7};
            }
        }
    }

    // If MeasureNdc already certified this draw's program, integer/boolean
    // uniforms, and all vertex inputs in a memo slot, reuse any attached
    // FlatRowFacts for matching OutputMask/Position/Discrete rows without
    // re-gathering vertices (critical for dynamic MOVA HUD sprites when
    // MeasureNdc takes the zero-gather version hit path).
    using MeasureIndex = MemoBucketIndex<kMeasureMemoEntries>;
    const bool hasMeasureSlot =
        mLastMeasureHitSlot != MeasureIndex::kEmpty && mLastMeasureHitState == &state;
    if (hasMeasureSlot) {
        const MeasureMemo& m = mMeasureMemo[mLastMeasureHitSlot];
        if (m.FlatValid && m.FlatPreserveC7 == preserveWindowBorderC7 &&
            m.FlatOutputMask == outputMask &&
            m.FlatPositionRegister == position.Register &&
            m.FlatPositionComponents == positionComponents &&
            m.FlatColorMask == colorMaskBits) {
            bool same = true;
            if (m.FlatDiscreteCount != 0U) {
                const auto* stored = mMeasureFlatDiscretePool.data() + m.FlatDiscreteOffset;
                size_t next = 0U;
                for (size_t half = 0; half < m.FlatFacts.Discrete.size() && same; ++half) {
                    for (uint64_t bits = m.FlatFacts.Discrete[half]; bits != 0U; bits &= bits - 1U) {
                        const size_t row = half * 64U + static_cast<size_t>(std::countr_zero(bits));
                        if (row < draw.FloatUniforms.size()) {
                            const auto& prevVal = stored[next++];
                            const auto& curVal = draw.FloatUniforms[row];
                            const uint8_t dMask = m.FlatFacts.ComponentMasksKnown
                                                      ? static_cast<uint8_t>(m.FlatFacts.DiscreteComponentMasks[row] & 0x0FU)
                                                      : 0x0FU;
                            if (dMask == 0x0FU || dMask == 0U) {
                                if (!SameBytes16(&prevVal, &curVal)) {
                                    same = false;
                                    break;
                                }
                            } else {
                                for (size_t c = 0U; c < 4U; ++c) {
                                    if ((dMask & (1U << c)) == 0U) continue;
                                    if (std::memcmp(&prevVal[c], &curVal[c], 4U) != 0) {
                                        same = false;
                                        break;
                                    }
                                }
                                if (!same) break;
                            }
                        }
                    }
                }
            }
            if (same) {
                ++mFlatRowsMemoHits;
                mQueue.SetNextDrawFlatRows(m.FlatFacts);
                return;
            }
        }
    }

    const auto attachFlatFactsToMeasureSlot = [&](const Sm3dlPicaFlatRowFacts& facts) {
        if (!hasMeasureSlot) return;
        std::array<std::array<float, 4>, 96> discBuf{};
        size_t discCount = 0U;
        for (size_t half = 0; half < facts.Discrete.size(); ++half) {
            for (uint64_t bits = facts.Discrete[half]; bits != 0U; bits &= bits - 1U) {
                const size_t row = half * 64U + static_cast<size_t>(std::countr_zero(bits));
                if (row < draw.FloatUniforms.size()) {
                    discBuf[discCount++] = draw.FloatUniforms[row];
                }
            }
        }
        StoreFloat4PoolSlice(mMeasureMemo, mLastMeasureHitSlot,
                             &MeasureMemo::FlatDiscreteOffset,
                             &MeasureMemo::FlatDiscreteCount,
                             &MeasureMemo::FlatDiscreteCapacity,
                             mMeasureFlatDiscretePool, mMeasurePoolScratch,
                             mFlatDiscreteCompactLimit, 2048U,
                             discBuf.data(), discCount);
        MeasureMemo& m = mMeasureMemo[mLastMeasureHitSlot];
        m.FlatOutputMask = static_cast<uint16_t>(outputMask);
        m.FlatPositionRegister = position.Register;
        m.FlatPositionComponents = static_cast<uint8_t>(positionComponents);
        m.FlatColorMask = colorMaskBits;
        m.FlatFacts = facts;
        m.FlatPreserveC7 = preserveWindowBorderC7;
        m.FlatValid = true;
    };

    // The inputs of every vertex, and a hash of the registers the
    // attributes go to (the others are (0, 0, 0, 1) in every vertex).
    // When MeasureNdc already gathered this draw's active inputs, reuse them
    // without fetching from guest memory a second time.
    const std::vector<std::array<float, 4>>* activeInputsPtr = nullptr;
    const std::array<uint8_t, 16>* activeRegsPtr = nullptr;
    const std::array<uint8_t, 16>* regToSlotPtr = nullptr;
    size_t activeRegCount = 0U;
    std::array<uint8_t, 16> localActiveRegs;
    std::array<uint8_t, 16> localRegToSlot;
    if (mMeasureGatheredValid && mMeasureGatheredState == &state &&
        mMeasureGatheredVertexCount == input.VertexCount) {
        activeInputsPtr = &mMeasureActiveInputs;
        activeRegsPtr = &mMeasureGatheredActiveRegs;
        regToSlotPtr = &mMeasureGatheredRegToSlot;
        activeRegCount = mMeasureGatheredActiveCount;
    } else {
        DrawVertexFetcher fetcher;
        fetcher.Init(draw.DefaultAttributes, state, /*needFullBase=*/false);
        fetcher.PrepareBatch(state, mMemory, input.VertexCount);
        activeRegCount = fetcher.ActiveRegCount;
        mFlatActiveInputs.resize(static_cast<size_t>(input.VertexCount) * activeRegCount);
        for (uint32_t index = 0; index < input.VertexCount; ++index) {
            uint32_t vertex = 0U;
            if (!fetcher.VertexIndex(state, mMemory, index, vertex) ||
                !fetcher.FetchActive(draw.DefaultAttributes, state, mMemory, vertex,
                                     mFlatActiveInputs.data() + static_cast<size_t>(index) * activeRegCount)) {
                return;
            }
        }
        for (size_t s = 0; s < activeRegCount; ++s) {
            const uint8_t reg = fetcher.ActiveRegs[s];
            localActiveRegs[s] = reg;
            localRegToSlot[reg] = static_cast<uint8_t>(s);
        }
        activeInputsPtr = &mFlatActiveInputs;
        activeRegsPtr = &localActiveRegs;
        regToSlotPtr = &localRegToSlot;
    }
    uint64_t inputHash = 1469598103934665603ULL ^ (uint64_t{positionComponents} << 40U) ^ position.Register ^
                         (uint64_t{preserveWindowBorderC7 ? 1U : 0U} << 48U);
    const size_t attrLimit = std::min<size_t>(input.AttributeCount, 16U);
    std::array<uint8_t, 16> attrSlot;
    for (size_t attribute = 0; attribute < attrLimit; ++attribute) {
        attrSlot[attribute] = (*regToSlotPtr)[state.ShaderInterface.InputRegisterByAttribute[attribute] & 0xFU];
    }
    const auto* activeData = activeInputsPtr->data();
    for (uint32_t index = 0; index < input.VertexCount; ++index) {
        const auto* row = activeData + static_cast<size_t>(index) * activeRegCount;
        for (size_t attribute = 0; attribute < attrLimit; ++attribute) {
            const auto& value = row[attrSlot[attribute]];
            uint64_t lo = 0U;
            uint64_t hi = 0U;
            std::memcpy(&lo, value.data(), 8U);
            std::memcpy(&hi, value.data() + 2U, 8U);
            inputHash = (inputHash ^ lo) * 0x9E3779B97F4A7C15ULL;
            inputHash = (inputHash ^ hi) * 0x9E3779B97F4A7C15ULL;
        }
    }
    using FlatIndex = MemoBucketIndex<kFlatRowsMemoEntries>;
    for (uint16_t slot = mFlatRowsMemoIndex.Head[FlatIndex::BucketOf(inputHash)];
         slot != FlatIndex::kEmpty; slot = mFlatRowsMemoIndex.Next[slot]) {
        if (mFlatRowsMemoHashes[slot] != inputHash) continue;
        const FlatRowsMemo& memo = mFlatRowsMemo[slot];
        if (memo.ProgramIdentity != programIdentity || memo.SwizzleIdentity != swizzleIdentity ||
            memo.ColorMask != colorMaskBits || memo.PreserveC7 != preserveWindowBorderC7 ||
            memo.EntryPoint != entryPoint || memo.VertexCount != input.VertexCount ||
            memo.OutputMask != state.ShaderInterface.OutputMask ||
            !SameBytes16(&memo.IntegerUniforms, &shader.IntegerUniforms) ||
            !SameBytes16(&memo.BooleanUniforms, &shader.BooleanUniforms)) {
            continue;
        }
        size_t next = 0;
        bool same = true;
        for (size_t half = 0; half < memo.Facts.Discrete.size() && same; ++half) {
            for (uint64_t bits = memo.Facts.Discrete[half]; bits != 0U; bits &= bits - 1U) {
                const size_t row = half * 64U + static_cast<size_t>(std::countr_zero(bits));
                if (row < draw.FloatUniforms.size()) {
                    const auto& prevVal = memo.DiscreteValues[next++];
                    const auto& curVal = draw.FloatUniforms[row];
                    const uint8_t dMask = memo.Facts.ComponentMasksKnown
                                              ? static_cast<uint8_t>(memo.Facts.DiscreteComponentMasks[row] & 0x0FU)
                                              : 0x0FU;
                    if (dMask == 0x0FU || dMask == 0U) {
                        if (!SameBytes16(&prevVal, &curVal)) {
                            same = false;
                            break;
                        }
                    } else {
                        for (size_t c = 0U; c < 4U; ++c) {
                            if ((dMask & (1U << c)) == 0U) continue;
                            if (std::memcmp(&prevVal[c], &curVal[c], 4U) != 0) {
                                same = false;
                                break;
                            }
                        }
                        if (!same) break;
                    }
                }
            }
        }
        if (!same) continue;
        attachFlatFactsToMeasureSlot(memo.Facts);
        ++mFlatRowsMemoHits;
        mQueue.SetNextDrawFlatRows(memo.Facts);
        return;
    }
    ++mFlatRowsMemoMisses;
    ExpandActiveInputsToFull(*activeInputsPtr, input.VertexCount, *activeRegsPtr, activeRegCount, mFlatGathered);

    PicaVertexProgramCpuInput program;
    program.Program = {shader.Program.data(), shader.ProgramWordCount};
    program.Swizzles = {shader.Swizzles.data(), shader.SwizzleWordCount};
    program.ProgramIdentity = programIdentity;
    program.SwizzleIdentity = swizzleIdentity;
    program.FloatUniforms = &draw.FloatUniforms;
    program.IntegerUniforms = &shader.IntegerUniforms;
    program.BooleanUniforms = &shader.BooleanUniforms;
    program.EntryPoint = entryPoint;
    PicaVertexProgramCpuTaint taint;
    program.Taint = &taint;
    uint64_t posOutputCompMask = 0ULL;
    uint64_t colorOutputCompMask = 0ULL;
    uint64_t nonColorOutputCompMask = 0ULL;
    for (uint32_t outMask = state.ShaderInterface.OutputMask & 0xFFFFU;
         outMask != 0U; outMask &= outMask - 1U) {
        const unsigned reg = static_cast<unsigned>(std::countr_zero(outMask));
        for (unsigned component = 0; component < 4U; ++component) {
            const uint64_t bit = uint64_t{1} << (reg * 4U + component);
            const bool isPosition = reg == position.Register && (positionComponents & (1U << component)) != 0U;
            if (isPosition) {
                posOutputCompMask |= bit;
                nonColorOutputCompMask |= bit;
            } else if (isColorComponent(reg, component)) {
                colorOutputCompMask |= bit;
            } else {
                nonColorOutputCompMask |= bit;
            }
        }
    }
    program.PositionOutputComponentMask = posOutputCompMask;
    program.ColorOutputComponentMask = colorOutputCompMask;
    program.NonColorOutputComponentMask = nonColorOutputCompMask;
    program.TrackComponentMasks = true;

    using Rows = std::array<uint64_t, 2>;
    // Rows that feed the position of every vertex (the draw's transform: the
    // pane's matrix, the projection), plus MOVA-indexed per-quad pane rows
    // that feed only clip position.
    Rows positionRows{~uint64_t{0}, ~uint64_t{0}};
    Rows positionAny{};
    Rows colorRows{};
    Rows otherRows{};
    Rows discrete{};
    Rows movaDiscrete{};
    Rows read{};
    Rows indexedRead{};
    std::array<uint8_t, 96> discreteComp{};
    std::array<uint8_t, 96> posComp{};
    std::array<uint8_t, 96> colorComp{};
    std::array<uint8_t, 96> nonColorComp{};
    bool componentMasksKnown = true;
    const auto add = [](Rows& to, const Rows& from) {
        to[0] |= from[0];
        to[1] |= from[1];
    };
    // Sprites repeat vertices: a vertex whose inputs equal one of the last
    // four has the same rows.
    std::array<size_t, 4> recent{};
    size_t recentCount = 0;
    for (uint32_t index = 0; index < input.VertexCount; ++index) {
        const auto& inputs = mFlatGathered[index];
        const size_t known = std::min(recentCount, recent.size());
        bool repeated = false;
        for (size_t earlier = 0; earlier < known && !repeated; ++earlier) {
            repeated = std::memcmp(mFlatGathered[recent[earlier]].data(), inputs.data(), sizeof(inputs)) == 0;
        }
        if (repeated) continue;
        recent[recentCount++ % recent.size()] = index;
        ++mEvaluations[5];
        const auto result = EvaluatePicaVertexProgramOnCpu(program, inputs);
        if (!result.Completed) return;
        Rows vertexPosition{};
        for (uint32_t outMask = state.ShaderInterface.OutputMask & 0xFFFFU;
             outMask != 0U; outMask &= outMask - 1U) {
            const unsigned reg = static_cast<unsigned>(std::countr_zero(outMask));
            for (unsigned component = 0; component < 4U; ++component) {
                const bool isPosition = reg == position.Register && (positionComponents & (1U << component)) != 0U;
                if (isPosition) {
                    add(vertexPosition, taint.Outputs[reg][component]);
                } else if (isColorComponent(reg, component)) {
                    add(colorRows, taint.Outputs[reg][component]);
                } else {
                    add(otherRows, taint.Outputs[reg][component]);
                }
            }
        }
        positionRows[0] &= vertexPosition[0];
        positionRows[1] &= vertexPosition[1];
        add(positionAny, vertexPosition);
        add(discrete, taint.Discrete);
        add(movaDiscrete, taint.MovaDiscrete);
        add(read, taint.Read);
        add(indexedRead, taint.IndexedRead);
        if (taint.ComponentMasksKnown) {
            for (size_t r = 0U; r < 96U; ++r) {
                discreteComp[r] |= taint.DiscreteComponents[r];
                posComp[r] |= taint.PositionComponents[r];
                colorComp[r] |= taint.ColorComponents[r];
                nonColorComp[r] |= taint.NonColorComponents[r];
            }
        } else {
            componentMasksKnown = false;
        }
    }
    // MOVA-indexed pane transform rows (c32..c95, e.g. nw::lyt Z-row c34 used
    // in a non-MOVA stereo-depth CMP/IFC guard) whose pure data flow feeds only
    // clip position and never feeds MOVA, colour, or UVs stay PositionOnly.
    if (componentMasksKnown) {
        for (size_t r = 32U; r < 96U; ++r) {
            const uint64_t bit = uint64_t{1} << (r & 63U);
            const size_t word = r >> 6U;
            if ((indexedRead[word] & bit) == 0U) continue;
            if ((discrete[word] & bit) == 0U || (movaDiscrete[word] & bit) != 0U) continue;
            if (discreteComp[r] == 0U && posComp[r] != 0U &&
                colorComp[r] == 0U && (nonColorComp[r] & ~posComp[r]) == 0U) {
                discrete[word] &= ~bit;
                otherRows[word] &= ~bit;
                colorRows[word] &= ~bit;
            }
        }
    }
    Sm3dlPicaFlatRowFacts facts;
    for (size_t word = 0; word < 2U; ++word) {
        const uint64_t posMask = positionRows[word] | (positionAny[word] & indexedRead[word]);
        facts.PositionOnly[word] = posMask & ~colorRows[word] & ~otherRows[word] & ~discrete[word];
        facts.ColorOnly[word] = colorRows[word] & ~positionAny[word] & ~otherRows[word] & ~discrete[word];
    }
    if (preserveWindowBorderC7 &&
        (positionRows[0] & kWindowBorderRowBit) != 0U &&
        (otherRows[0] & kWindowBorderRowBit) != 0U &&
        (colorRows[0] & kWindowBorderRowBit) == 0U &&
        (discrete[0] & kWindowBorderRowBit) == 0U) {
        facts.PositionOnly[0] |= kWindowBorderRowBit;
    }
    facts.Read = read;
    facts.Discrete = discrete;
    facts.IndexedRead = indexedRead;
    if (componentMasksKnown && (discrete[0] != 0U || discrete[1] != 0U)) {
        for (size_t r = 0U; r < 96U; ++r) {
            const uint8_t d4 = static_cast<uint8_t>(discreteComp[r] & 0x0FU);
            const uint8_t c4 = static_cast<uint8_t>((colorComp[r] & ~nonColorComp[r] & ~d4) & 0x0FU);
            facts.DiscreteComponentMasks[r] = static_cast<uint8_t>((c4 << 4U) | d4);
        }
        facts.ComponentMasksKnown = true;
    }
    facts.Known = true;
    attachFlatFactsToMeasureSlot(facts);
    mQueue.SetNextDrawFlatRows(facts);

    if (mFlatRowsMemo.size() < kFlatRowsMemoEntries) mFlatRowsMemo.emplace_back();
    const uint16_t slot = static_cast<uint16_t>(mFlatRowsMemoNext % mFlatRowsMemo.size());
    mFlatRowsMemoNext = (mFlatRowsMemoNext + 1U) % kFlatRowsMemoEntries;
    mFlatRowsMemoHashes[slot] = inputHash;
    mFlatRowsMemoIndex.Relink(slot, inputHash);
    FlatRowsMemo& memo = mFlatRowsMemo[slot];
    memo.ProgramIdentity = programIdentity;
    memo.SwizzleIdentity = swizzleIdentity;
    memo.InputHash = inputHash;
    memo.ColorMask = colorMaskBits;
    memo.EntryPoint = entryPoint;
    memo.VertexCount = input.VertexCount;
    memo.OutputMask = state.ShaderInterface.OutputMask;
    memo.IntegerUniforms = shader.IntegerUniforms;
    memo.BooleanUniforms = shader.BooleanUniforms;
    memo.DiscreteValues.clear();
    for (size_t half = 0; half < discrete.size(); ++half) {
        for (uint64_t bits = discrete[half]; bits != 0U; bits &= bits - 1U) {
            const size_t row = half * 64U + static_cast<size_t>(std::countr_zero(bits));
            if (row < draw.FloatUniforms.size()) {
                memo.DiscreteValues.push_back(draw.FloatUniforms[row]);
            }
        }
    }
    memo.Facts = facts;
    memo.PreserveC7 = preserveWindowBorderC7;
}

bool CtrSingleScreenComposer::FindLowerProjectionFirstRow(const DrawView& draw, uint8_t& firstRow) const {
    // As PlaceUpperDraw: the position output register from the output map,
    // then the program's projection rows (FindProjectionRows). Only used for
    // frame copies and active repeat-medal pulses, so not cached.
    constexpr uint16_t kVertexOutputMaskRegister = 0x2BDU;
    const auto& registers = draw.Registers;
    const auto& shader = draw.VertexShader;
    uint32_t positionRegister = 0xFFU;
    const uint32_t outputMask = registers[kVertexOutputMaskRegister] & 0xFFFFU;
    unsigned mapIndex = 0;
    for (unsigned reg = 0; reg < 16U && mapIndex < 7U; ++reg) {
        if ((outputMask & (1U << reg)) == 0U) continue;
        const uint32_t map = registers[kOutputMapRegister + mapIndex++];
        if ((map & 0x1F1F1F1FU) == 0x03020100U) {
            positionRegister = reg;
            break;
        }
    }
    const size_t words = shader.ProgramWordCount;
    if (positionRegister == 0xFFU || words == 0U || words > shader.Program.size()) return false;
    const auto found = FindProjectionRows(
        {shader.Program.data(), words},
        {shader.Swizzles.data(), std::min<size_t>(shader.SwizzleWordCount, shader.Swizzles.size())},
        positionRegister);
    if (!found.Found) return false;
    firstRow = found.FirstRow;
    return true;
}

bool CtrSingleScreenComposer::FindLowerClipYRow(const DrawView& draw, uint8_t& row) const {
    uint8_t firstRow = 0;
    if (!FindLowerProjectionFirstRow(draw, firstRow)) return false;
    row = static_cast<uint8_t>(firstRow + 1U);
    return true;
}

} // namespace Sm3dlNativeGame
