#include "ctr_single_screen.h"

#include "sm3dl_native_pica_draw_state.h"
#include "pica_vertex_program_cpu.h"
#include "fast/backends/pica_ab_cycle.h"
#include "starboard_title_hooks.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <cstring>
#include <new>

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

constexpr uint16_t kViewportWidthRegister = 0x41U;
constexpr uint16_t kViewportHeightRegister = 0x43U;
constexpr uint16_t kOutputMapRegister = 0x50U;
constexpr uint16_t kColorBufferAddressRegister = 0x11DU;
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
// Consecutive frames without the predicted lower pass before the prediction
// is dropped, and the same guard in upper transfers for a stream that has no
// memory fills to hang the prediction on.
constexpr uint32_t kMissedLowerPassesBeforeReset = 3U;
constexpr uint32_t kUpperFramesBeforeReset = 3U;
// Frames between two debug reports (SM3DL_SINGLE_SCREEN_DEBUG_INTERVAL on
// the desktop).
const uint64_t kDebugReportInterval = [] {
    const char* value = std::getenv("SM3DL_SINGLE_SCREEN_DEBUG_INTERVAL");
    const long interval = value != nullptr ? std::atol(value) : 0L;
    return interval > 1L ? static_cast<uint64_t>(interval) : uint64_t{120};
}();

// PICA float24: 1 sign, 7 exponent (bias 63), 16 mantissa bits.
// Nonzero values map to exact normal IEEE-754 float32 exponents [64..191];
// signed zero maps to +0.0F, matching the ldexp formula bit-for-bit.
inline constexpr float Float24(uint32_t raw) noexcept {
    const uint32_t body = raw & 0x7FFFFFU;
    if (body == 0U) return 0.0F;
    const uint32_t sign = (raw & 0x800000U) << 8U;
    return std::bit_cast<float>(sign | ((body << 7U) + 0x20000000U));
}

constexpr uint32_t kRawHalfWidth120 = 0x45E000U;
constexpr uint32_t kRawLowerHalfHeight160 = 0x464000U;
constexpr uint32_t kRawUpperHalfHeight200 = 0x469000U;
static_assert(Float24(kRawHalfWidth120) == kCtrTargetHalfWidth);
static_assert(Float24(kRawLowerHalfHeight160) == kCtrLowerTargetHalfHeight);
static_assert(Float24(kRawUpperHalfHeight200) == kCtrUpperTargetHalfHeight);

uint32_t TransferHeight(uint32_t size) noexcept { return size >> 16U; }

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

namespace {
// config/fade_capture (Switch) or SM3DL_FADE_CAPTURE (desktop): lower-
// screen fades that draw a copy of the frame show it over the upper picture
// (ctr_single_screen_layout.h, SetCtrSingleScreenFadeCapture), and raw copies
// of the composed target are withheld until the lower pass has drawn. On
// unless the file or variable starts with '0' (default since 2026-11-29
// night: the file select's rows fade with the logo instead of vanishing a
// picture before the fade; seen on deko3d for the file select fade, the
// map-to-level wipe and a walk across all eight world maps).
bool FadeCaptureConfigured() {
    static const bool configured = [] {
#if defined(__SWITCH__)
        if (std::FILE* file = std::fopen(StarboardCtr::GetTitleHooks().Identity.SwitchConfigPath("fade_capture").c_str(), "rb")) {
            const int first = std::fgetc(file);
            std::fclose(file);
            return first != '0';
        }
        return true;
#else
        const char* value = std::getenv("SM3DL_FADE_CAPTURE");
        return value == nullptr || value[0] != '0';
#endif
    }();
    return configured;
}

// config/interp_flat (Switch) or SM3DL_INTERP_FLAT (desktop), read here
// and by the in-between sampler (sm3dl_native_pica_visual_frame.cpp). On
// unless it starts with '0' (default since 2026-11-29 night).
bool FlatRowsConfigured() {
    static const bool configured = [] {
#if defined(__SWITCH__)
        if (std::FILE* file = std::fopen(StarboardCtr::GetTitleHooks().Identity.SwitchConfigPath("interp_flat").c_str(), "rb")) {
            const int first = std::fgetc(file);
            std::fclose(file);
            return first != '0';
        }
        return true;
#else
        const char* value = std::getenv("SM3DL_INTERP_FLAT");
        return value == nullptr || value[0] != '0';
#endif
    }();
    return configured;
}
} // namespace

namespace {
// config/title_parallax (Switch) or SM3DL_TITLE_PARALLAX (desktop):
// Default is Off (clean steady 2D camera, matching 2DS/Switch 3DS remasters
// and avoiding involuntary world motion on a flat screen).
// Opt-in values: "stick" / "peek" (right-stick diorama peek, 0.65x),
// "sway" / "gentle" (gentle 0.35x sway), or a positive number in (0, 1.5].
CtrTitleParallaxConfig TitleParallaxConfigured() {
#if defined(__SWITCH__)
    if (std::FILE* file = std::fopen(StarboardCtr::GetTitleHooks().Identity.SwitchConfigPath("title_parallax").c_str(), "rb")) {
        char text[32] = {};
        const size_t length = std::fread(text, 1U, sizeof(text) - 1U, file);
        std::fclose(file);
        return ParseCtrTitleParallaxConfig(std::string_view(text, length));
    }
    return {};
#else
    const char* value = std::getenv("SM3DL_TITLE_PARALLAX");
    return value != nullptr ? ParseCtrTitleParallaxConfig(value) : CtrTitleParallaxConfig{};
#endif
}

// A 3D draw: c86-c89 hold a perspective projection (its w row has x, y or z).
bool HasPerspectiveCamera(const std::array<std::array<float, 4>, 96>& floats) {
    const auto& row = floats[89];
    return row[0] != 0.0F || row[1] != 0.0F || row[2] != 0.0F;
}
} // namespace

CtrTitleParallaxConfig ParseCtrTitleParallaxConfig(std::string_view text) noexcept {
    while (!text.empty() && (text.front() == ' ' || text.front() == '\t' || text.front() == '\r' || text.front() == '\n')) {
        text.remove_prefix(1U);
    }
    while (!text.empty() && (text.back() == ' ' || text.back() == '\t' || text.back() == '\r' || text.back() == '\n')) {
        text.remove_suffix(1U);
    }
    if (text.empty()) return {};
    std::string lower;
    lower.reserve(text.size());
    for (char c : text) {
        lower.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c);
    }
    if (lower == "0" || lower == "off" || lower == "none" || lower == "false") {
        return {};
    }
    if (lower == "stick" || lower == "peek" || lower == "rstick" || lower == "manual") {
        return {CtrTitleParallaxMode::RightStick, 0.65F};
    }
    if (lower == "sway" || lower == "gentle") {
        return {CtrTitleParallaxMode::Sway, 0.35F};
    }
    char* end = nullptr;
    const float parsed = std::strtof(lower.c_str(), &end);
    if (end != lower.c_str() && parsed > 0.0F) {
        return {CtrTitleParallaxMode::Sway, std::clamp(parsed, 0.0F, 1.5F)};
    }
    return {};
}

void CtrSingleScreenComposer::SetTitleParallaxStickX(float normalizedX) noexcept {
    constexpr float kDeadzone = 0.12F;
    const float clamped = std::clamp(normalizedX, -1.0F, 1.0F);
    float mapped = 0.0F;
    if (std::fabs(clamped) > kDeadzone) {
        const float mag = (std::fabs(clamped) - kDeadzone) / (1.0F - kDeadzone);
        mapped = clamped < 0.0F ? -mag : mag;
    }
    mTitleParallaxStickTarget.store(mapped, std::memory_order_relaxed);
}

void CtrSingleScreenComposer::SetTitleParallaxConfig(CtrTitleParallaxConfig cfg) noexcept {
    mTitleParallaxMode = cfg.Mode;
    mTitleParallax = cfg.Mode == CtrTitleParallaxMode::Off ? 0.0F : std::clamp(cfg.Amplitude, 0.0F, 1.5F);
    mTitleParallaxStickSmoothed = 0.0F;
    mTitleParallaxFrameWeight = 0.5F;
    mTitleParallaxFrameWeightLatched = false;
    if (!TitleParallaxEnabled()) {
        mStereoOffset.reset();
    }
}

float CtrSingleScreenComposer::ComputeTitleParallaxWeight(double seconds) const noexcept {
    if (mTitleParallaxMode == CtrTitleParallaxMode::RightStick) {
        return 0.5F + mTitleParallax * mTitleParallaxStickSmoothed;
    }
    if (mTitleParallaxMode == CtrTitleParallaxMode::Sway) {
        constexpr double kPeriod = 8.0;
        return 0.5F + mTitleParallax * static_cast<float>(std::sin(seconds * 6.283185307179586 / kPeriod));
    }
    return 0.5F;
}

void CtrSingleScreenComposer::CaptureStereoCamera(const std::array<std::array<float, 4>, 96>& floats,
                                                  const std::array<uint32_t, 0x300>& registers) {
    if (!TitleParallaxActive() || ClassifyPass(registers) != DrawPass::Upper || !HasPerspectiveCamera(floats)) return;
    auto& target = RightEyePassActive() ? mRightCamera : mLeftCamera;
    if (target.has_value()) return;
    CameraRows rows{};
    for (size_t row = 0; row < rows.size(); ++row) rows[row] = floats[86U + row];
    target = rows;
}

CtrSingleScreenComposer::CtrSingleScreenComposer(Sm3dlNativePicaSubmissionQueue& queue,
                                                 const Sm3dlPicaPhysicalMemoryView& memory)
    : mQueue(queue), mMemory(memory) {
    mFlatRows = FlatRowsConfigured();
    SetTitleParallaxConfig(TitleParallaxConfigured());
    SetCtrSingleScreenFadeCapture(FadeCaptureConfigured());
}

CtrSingleScreenComposer::DrawPass CtrSingleScreenComposer::ClassifyPass(
    const std::array<uint32_t, 0x300>& registers) noexcept {
    if ((registers[kViewportWidthRegister] & 0xFFFFFFU) != kRawHalfWidth120) return DrawPass::Other;
    const uint32_t rawHeight = registers[kViewportHeightRegister] & 0xFFFFFFU;
    if (rawHeight == kRawUpperHalfHeight200) return DrawPass::Upper;
    if (rawHeight == kRawLowerHalfHeight160) return DrawPass::Lower;
    return DrawPass::Other;
}

bool CtrSingleScreenComposer::TargetsComposedBuffer(const std::array<uint32_t, 0x300>& registers) const noexcept {
    return mComposedTarget.has_value() &&
           (registers[kColorBufferAddressRegister] & 0x0FFFFFFFU) * 8U == *mComposedTarget;
}

bool CtrSingleScreenComposer::LowerPassComesNext() const noexcept {
    return mUpperTransfersPerFrame != 0U && mUpperTransfers == mUpperTransfersPerFrame;
}

bool CtrSingleScreenComposer::RightEyePassActive() const noexcept {
    return mDropRightEye && mUpperTransfersPerFrame == 2U && mUpperTransfers == 1U;
}

bool CtrSingleScreenComposer::ShouldDropDrawEarly(
    const std::array<uint32_t, 0x300>& registers) noexcept {
    if (mHeldFill != HeldFill::None || mLowerPassMispredicted || !RightEyePassActive()) {
        return false;
    }
    if (TitleParallaxActive() && !mRightCamera.has_value()) {
        return false;
    }
    if (ClassifyPass(registers) != DrawPass::Upper) {
        return false;
    }
    mDroppedDrawsThisPass = true;
    ++mStats.DroppedRightEyeDraws;
    return true;
}

bool CtrSingleScreenComposer::SubmitHardwareRegisterWrite(const Sm3dlPicaHardwareRegisterWrite& write,
                                                          std::string* error) {
    return mQueue.SubmitHardwareRegisterWrite(write, error);
}

bool CtrSingleScreenComposer::SubmitInterruptAfterGpuWork(Sm3dlPicaInterruptId interrupt,
                                                          std::string* error) {
    return mQueue.SubmitInterruptAfterGpuWork(interrupt, error);
}

bool CtrSingleScreenComposer::IsKnownLeftEyeOutput(uint32_t guestAddress) const noexcept {
    for (size_t index = 0; index < mLeftEyeOutputCount; ++index) {
        if (mLeftEyeOutputs[index] == guestAddress) return true;
    }
    return false;
}

void CtrSingleScreenComposer::StartFrameAfterMissedLowerPass() {
    // A new frame began without a lower pass ending the last one.
    mFrameWillNotCompose = false;
    mUpperTransfers = 0U;
    mFirstUpperTransfer.reset();
    mComposedTarget.reset();
    mComposingLowerPass = false;
    ClearLowerElements();
    mPlaced.clear();
    if (++mConsecutiveMissedLowerPasses >= kMissedLowerPassesBeforeReset) ResetPrediction();
}

bool CtrSingleScreenComposer::FlushWithheldRawCopies(std::string* error) {
    if (mWithheldRawCopies.empty()) return true;
    const auto copies = std::move(mWithheldRawCopies);
    mWithheldRawCopies.clear();
    for (const auto& copy : copies) {
        mQueue.SetNextDisplayTransferSilent();
        if (!mQueue.SubmitDisplayTransfer(copy, nullptr, error, nullptr)) return false;
    }
    return true;
}

bool CtrSingleScreenComposer::SamplesWithheldRawCopy(const std::array<uint32_t, 0x300>& registers) const noexcept {
    if (mWithheldRawCopies.empty()) return false;
    static constexpr std::array<uint16_t, 3> kTextureAddressRegisters{0x085U, 0x095U, 0x09DU};
    const uint32_t enabledMask = registers[0x080U];
    for (size_t slot = 0; slot < 3U; ++slot) {
        if ((enabledMask & (1U << slot)) == 0U) continue;
        const uint32_t texPhys = (registers[kTextureAddressRegisters[slot]] & 0x0FFFFFFFU) * 8U;
        for (const auto& copy : mWithheldRawCopies) {
            const auto outPhys = mMemory.TranslateGuest(copy.OutputAddress, 1U);
            if (outPhys.has_value() && texPhys >= *outPhys && texPhys - *outPhys < copy.TextureCopyBytes) {
                return true;
            }
        }
    }
    return false;
}

// The frame is not going to be composed after all, and nothing has drawn into
// the target since its first upper pass: the withheld transfer still copies
// that pass's image. Queued after the last draw submitted, before the clear
// that the caller puts back next.
void CtrSingleScreenComposer::ReleaseWithheldUpperTransfer() {
    (void)FlushWithheldRawCopies(nullptr);
    if (!mWithheldLeftEye.has_value()) return;
    const auto transfer = *mWithheldLeftEye;
    mWithheldLeftEye.reset();
    // The guest already had its answer, and its interrupt, when the transfer
    // was withheld.
    mQueue.SetNextDisplayTransferSilent();
    (void)mQueue.SubmitDisplayTransfer(transfer, nullptr, nullptr, nullptr);
    ++mStats.ReleasedUpperTransfers;
    mFrameWillNotCompose = true;
}

// Too late to release: other draws went into the target since.
void CtrSingleScreenComposer::DropWithheldUpperTransfer() {
    mWithheldRawCopies.clear();
    if (!mWithheldLeftEye.has_value()) return;
    mWithheldLeftEye.reset();
    ++mStats.LostUpperImages;
}

void CtrSingleScreenComposer::ResetPrediction() {
    if (mHeldFill != HeldFill::None) {
        ReleaseWithheldUpperTransfer();
        mQueue.RestoreHeldColorFill();
        mHeldFill = HeldFill::None;
    }
    mUpperTransfersPerFrame = 0U;
    mUpperTransfers = 0U;
    mFirstUpperTransfer.reset();
    mComposedTarget.reset();
    mComposingLowerPass = false;
    mLowerPassMispredicted = false;
    mDroppedDrawsThisPass = false;
    mConsecutiveMissedLowerPasses = 0U;
    mLastLowerPassComposable = false;
    mClearSinceUpperTransfer = false;
    mFrameWillNotCompose = false;
    DropWithheldUpperTransfer();
    ClearLowerElements();
    mPlaced.clear();
    {
        std::lock_guard guard(mPlacedMutex);
        mLastPlaced.clear();
    }
    mMapSettled.store(false, std::memory_order_relaxed);
    mMapRevealLayerMeasured = false;
    mMapRevealLayerApplied = false;
    mLowerFadeMeasured = 0.0F;
    mLowerFadeApplied = 0.0F;
    mLowerFadeMeasuredAtEnd = false;
    mLowerFadeAppliedAtEnd = false;
    mLowerFadeMeasuredWhite = false;
    mLowerFadeAppliedWhite = false;
    mCourseLivesMinLeftThisFrame = kCtrLowerScreenWidth;
    mMapWorldLabelMinLeftThisFrame = kCtrUpperScreenWidth;
    mMapLivesMinLeftThisFrame = kCtrUpperScreenWidth;
    mMapLivesMaxRightThisFrame = 0.0F;
    mMapMedalTotalMinLeftThisFrame = kCtrUpperScreenWidth;
    mMapMedalTotalMaxRightThisFrame = 0.0F;
    mMapMedalTotalMinTopThisFrame = kCtrUpperScreenHeight;
    mMapMedalTotalMaxBottomThisFrame = 0.0F;
    mMapBottomNoticeThisFrame = false;
    mMapTabsVisibleLastFrame = false;
    mMapUpperHudSeenThisFrame = false;
    mFileModeBannerMinTopThisFrame = kCtrUpperScreenHeight;
    mFileModeBannerMaxBottomThisFrame = 0.0F;
    mFileModeBannerCenterYValid = false;
    mCachedPauseScrimPacket.reset();
    mLastPauseScrimAlpha = 0.0F;
    mPauseScrimAlphaThisFrame = 0.0F;
    mPauseScrimHoldFrames = 0U;
    mPauseScrimOrigin = CtrSingleScreenScene::Unknown;
    mPauseScrimSubmittedThisFrame = false;
    mUpperRawCopySeenThisFrame = false;
    mScopeHudHideProgress = 0.0F;
    mScopeExitHoldFrames = 0U;
    mPublishedScopeHudProgress.store(0.0F, std::memory_order_relaxed);
    mUpperCurtain = {};
    mStarMedalPulseActive.fill(false);
    mStarMedalPolledThisPass = false;
    ++mStats.Resets;
}

void CtrSingleScreenComposer::Reset() {
    mQueue.DiscardHeldColorFill();
    mHeldFill = HeldFill::None;

    mUpperTransfers = 0U;
    mUpperTransfersPerFrame = 0U;
    mFirstUpperTransfer.reset();
    mComposedTarget.reset();
    mComposingLowerPass = false;
    mLowerViewportCornerX = 0;
    mLowerViewportCornerY = 0;
    mLowerPassMispredicted = false;
    mDroppedDrawsThisPass = false;
    mWithheldLeftEye.reset();
    mWithheldRawCopies.clear();
    mClearSinceUpperTransfer = false;
    mLastLowerPassComposable = false;
    mFrameWillNotCompose = false;
    mConsecutiveMissedLowerPasses = 0U;
    mLeftEyeOutputs = {};
    mLeftEyeOutputCount = 0U;
    mNextLeftEyeOutput = 0U;
    mRawCopyOutputs = {};
    mRawCopyOutputNext = 0U;

    const CtrSingleScreenScene initialScene = mForcedScene.value_or(CtrSingleScreenScene::Unknown);
    mScene = initialScene;
    mUpperScene = initialScene;
    mStats.Scene = initialScene;
    mDropUpperDraw = false;
    mUpperFlatCandidate = false;
    mCutsceneBarsThisFrame = false;
    mScopeOverlayThisFrame = false;
    mScopeHudHideProgress = 0.0F;
    mScopeExitHoldFrames = 0U;
    mLastCutsceneBars.store(false, std::memory_order_relaxed);
    mLastScopeOverlay.store(false, std::memory_order_relaxed);
    mPublishedScopeHudProgress.store(0.0F, std::memory_order_relaxed);
    {
        std::lock_guard guard(mHudTagMutex);
        mPendingHudTags.clear();
    }
    mStagedHudViewportTag.reset();
    mSubmittedDrawOrdinal = 0U;
    mHudTagEpoch.fetch_add(1U, std::memory_order_release);
    mFileSelectFade = false;
    mResultTransitionFromCourse = false;
    mUpperIris = {};
    mPrevUpperIris = {};
    mUpperCurtain = {};
    mStarMedalPulseActive.fill(false);
    mStarMedalPulseStart = {};
    mStarMedalPolledThisPass = false;
    {
        const auto repeatFn = StarboardCtr::GetTitleHooks().Cheats.RepeatStarMedalEvent;
        mLastStarMedalEvent = repeatFn != nullptr ? repeatFn() : 0U;
    }
    mSuppressFileSelectCursor.store(false, std::memory_order_relaxed);
    mUpperPlaced.clear();

    mCourseLivesMinLeftThisFrame = kCtrLowerScreenWidth;
    mCourseLivesAnchorX = 220.0F;
    mMapWorldLabelMinLeftThisFrame = kCtrUpperScreenWidth;
    mMapWorldLabelAnchorX = 11.0F;
    mMapLivesMinLeftThisFrame = kCtrUpperScreenWidth;
    mMapLivesMaxRightThisFrame = 0.0F;
    mMapLivesMinLeft = 340.0F;
    mMapLivesMaxRight = 394.6F;
    mMapMedalTotalMinLeftThisFrame = kCtrUpperScreenWidth;
    mMapMedalTotalMaxRightThisFrame = 0.0F;
    mMapMedalTotalMinLeft = 179.8F;
    mMapMedalTotalMaxRight = 222.2F;
    mMapMedalTotalMinTopThisFrame = kCtrUpperScreenHeight;
    mMapMedalTotalMaxBottomThisFrame = 0.0F;
    mMapMedalTotalMinTop = 220.6F;
    mMapMedalTotalMaxBottom = 240.2F;
    mMapBottomNoticeThisFrame = false;
    mMapTabsVisibleLastFrame = false;
    mMapUpperHudSeenThisFrame = false;
    mMapUpperHudEverSeen = false;
    mFileModeBannerMinTopThisFrame = kCtrUpperScreenHeight;
    mFileModeBannerMaxBottomThisFrame = 0.0F;
    mFileModeBannerCenterY = 36.0F;
    mFileModeBannerCenterYValid = false;

    mCachedPauseScrimPacket.reset();
    mCachedPauseScrimState = {};
    mLastPauseScrimAlpha = 0.0F;
    mPauseScrimAlphaThisFrame = 0.0F;
    mPauseScrimHoldFrames = 0U;
    mPauseScrimOrigin = CtrSingleScreenScene::Unknown;
    mPauseScrimSubmittedThisFrame = false;
    mUpperRawCopySeenThisFrame = false;

    ClearLowerElements();
    mLowerFadeMeasured = 0.0F;
    mLowerFadeApplied = 0.0F;
    mLowerFadeScene = CtrSingleScreenScene::Unknown;
    mLowerFadeMeasuredIndex = 0U;
    mLowerFadeAppliedIndex = 0U;
    mLowerFadeMeasuredAtEnd = false;
    mLowerFadeAppliedAtEnd = false;
    mLowerFadeMeasuredWhite = false;
    mLowerFadeAppliedWhite = false;
    mPieceThisFrame = false;
    mLastLowerFadedOut.store(false, std::memory_order_relaxed);
    mHintStrength.store(1.0F, std::memory_order_relaxed);
    mLastPiecesPlaced.store(false, std::memory_order_relaxed);

    mSelectedWorldTab.store(-1, std::memory_order_relaxed);
    mUnlockedWorldTabMask.store(0U, std::memory_order_relaxed);
    mMapTabPreview.store(-1, std::memory_order_relaxed);
    mCharacterButtonShown.store(false, std::memory_order_relaxed);
    mMapFadeHints.store(false, std::memory_order_relaxed);
    mMapSettled.store(false, std::memory_order_relaxed);
    mMapFadePatches.clear();
    mMapFadeArmed = false;
    mMapFadeThisFrame = false;
    mMapFadeOtherPiece = false;
    mMapFadeAlpha = 0.0F;
    mMapRevealLayerMeasured = false;
    mMapRevealLayerApplied = false;
    mMapFrames = 0U;

    mTitleParallaxStickSmoothed = 0.0F;
    mTitleParallaxFrameWeight = 0.5F;
    mTitleParallaxFrameWeightLatched = false;
    mLeftCamera.reset();
    mRightCamera.reset();
    mStereoOffset.reset();

    mPlaced.clear();
    {
        std::lock_guard guard(mPlacedMutex);
        mLastPlaced.clear();
        mLastPlacedScene = initialScene;
        mLastPlacedHudScale = HudScale();
        mPublishedScene.store(initialScene, std::memory_order_release);
    }

    mScratchDecodedCacheValid = false;
    mScratchDecodedValid = false;
    mMeasureGatheredValid = false;
    mLastMeasureHitSlot = MemoBucketIndex<kMeasureMemoEntries>::kEmpty;
    mLastMeasureHitState = nullptr;
}

void CtrSingleScreenComposer::ResetForStateLoad() {
    const CtrSingleScreenScene prevScene = mScene;
    const uint32_t prevUpperTransfersPerFrame = mUpperTransfersPerFrame;
    const bool prevLastLowerComposable = mLastLowerPassComposable;
    Reset();
    mUpperTransfersPerFrame = prevUpperTransfersPerFrame;
    mLastLowerPassComposable = prevLastLowerComposable;
    if (!mForcedScene.has_value() &&
        (prevScene == CtrSingleScreenScene::Course ||
         prevScene == CtrSingleScreenScene::Map)) {
        mScene = prevScene;
        mUpperScene = prevScene;
        mStats.Scene = prevScene;
        mPublishedScene.store(prevScene, std::memory_order_release);
    }
}

// Decides what happens to a draw, and settles the held colour clear when this
// is the first draw into the composed target since it was held.
CtrSingleScreenComposer::DrawAction CtrSingleScreenComposer::ReceiveDraw(
    const std::array<uint32_t, 0x300>& registers, DrawPass pass) {
    const bool composedTarget = TargetsComposedBuffer(registers);
    if (mHeldFill != HeldFill::None && composedTarget) {
        const HeldFill held = mHeldFill;
        mHeldFill = HeldFill::None;
        if (pass == DrawPass::Lower) {
            // The lower pass (also when the right eye was expected: the frame
            // has one upper pass now). It draws over the upper image.
            mQueue.DiscardHeldColorFill();
            mComposingLowerPass = true;
        } else if (held == HeldFill::RightEye) {
            // The right eye: its draws are dropped, the left image stays.
            mQueue.DiscardHeldColorFill();
        } else {
            // An upper pass where the lower one was expected: it is cleared
            // and drawn as the title sent it. Its transfer shows whether it
            // starts a new frame (SubmitDisplayTransfer).
            ReleaseWithheldUpperTransfer();
            mQueue.RestoreHeldColorFill();
            mLowerPassMispredicted = true;
        }
    }
    if (pass == DrawPass::Upper && !mLowerPassMispredicted && RightEyePassActive()) {
        mDroppedDrawsThisPass = true;
        return DrawAction::Drop;
    }
    if (pass == DrawPass::Lower && composedTarget) return DrawAction::Compose;
    if (pass == DrawPass::Upper && composedTarget && mComposingLowerPass) {
#if !defined(__SWITCH__)
        // Desktop picture gates: SM3DL_UPPER_SIZED_LOWER=forward draws such
        // a draw where the game put it (the behaviour before 2026-11-29).
        static const bool forward = [] {
            const char* value = std::getenv("SM3DL_UPPER_SIZED_LOWER");
            return value != nullptr && std::string_view(value) == "forward";
        }();
        if (forward) return DrawAction::Forward;
#endif
        return DrawAction::ComposeUpperSized;
    }
    return DrawAction::Forward;
}

#if !defined(__SWITCH__)
namespace {
// Desktop diagnostics: SM3DL_STEREO_DEBUG=1 prints the camera rows
// (c86-c92) of the first 3D draw of each upper pass, left eye and dropped
// right eye, for 40 frames.
void DebugStereoRows(const std::array<std::array<float, 4>, 96>& f, bool rightEye) {
    static const bool on = std::getenv("SM3DL_STEREO_DEBUG") != nullptr;
    static int printed = 0;
    static bool leftDone = false;
    static bool rightDone = false;
    if (!on || printed >= 80) return;
    bool& done = rightEye ? rightDone : leftDone;
    if (done) return;
    // A 3D draw: c86-c89 hold a perspective projection (w row non-zero in x, y or z).
    if (f[89][0] == 0.0F && f[89][1] == 0.0F && f[89][2] == 0.0F) return;
    done = true;
    std::fprintf(stderr, "SM3DL_STEREO %s c86=(%.3f %.3f %.3f %.3f) c87=(%.3f %.3f %.3f %.3f) c90=(%.3f %.3f %.3f %.3f) c91w=%.3f c92w=%.3f\n",
                 rightEye ? "right" : "left", f[86][0], f[86][1], f[86][2], f[86][3], f[87][0], f[87][1], f[87][2],
                 f[87][3], f[90][0], f[90][1], f[90][2], f[90][3], f[91][3], f[92][3]);
    ++printed;
    if (leftDone && rightDone) leftDone = rightDone = false;
}
} // namespace
#endif

bool CtrSingleScreenComposer::EnsureScratchDecoded(const DrawView& draw) {
    if (mScratchDecodedValid) return true;
    if (draw.PagedRegisters != nullptr) {
        const uint64_t slabId = draw.PagedRegisters->ImmutableSlabId();
        if (slabId != 0U) {
            const uint64_t slabBase = slabId << 16U;
            const auto pageId = [&](size_t page) noexcept -> uint64_t {
                const uint16_t slot = draw.PagedRegisters->PageSlot(page);
                return slot == 0U ? 0U : (slabBase | uint64_t{slot});
            };
            const uint64_t p2 = pageId(2U);
            const uint64_t p3 = pageId(3U);
            const uint64_t p4 = pageId(4U);
            const uint64_t p8 = pageId(8U);
            const uint64_t p16 = pageId(16U);
            const uint64_t p17 = pageId(17U);
            const uint64_t p18 = pageId(18U);
            const uint64_t p21 = pageId(21U);
            uint8_t dirtyGroups = 0U;
            if (!mScratchDecodedCacheValid) {
                dirtyGroups = Sm3dlPicaDrawStateDirtyGroup::kAll;
            } else {
                const auto& prev = mScratchDecodedPageIds;
                if (((p2 ^ prev[0]) | (p3 ^ prev[1])) != 0U) {
                    dirtyGroups |=
                        Sm3dlPicaDrawStateDirtyGroup::kViewportScissor;
                }
                if (p4 != prev[2]) {
                    dirtyGroups |= Sm3dlPicaDrawStateDirtyGroup::kTextures;
                }
                if (p8 != prev[3]) {
                    dirtyGroups |=
                        Sm3dlPicaDrawStateDirtyGroup::kFramebufferOutput;
                }
                if (p16 != prev[4]) {
                    dirtyGroups |= Sm3dlPicaDrawStateDirtyGroup::kVertexInput;
                } else if (p17 != prev[5]) {
                    dirtyGroups |= Sm3dlPicaDrawStateDirtyGroup::kVertexPage17;
                }
                if (p18 != prev[6]) {
                    dirtyGroups |= Sm3dlPicaDrawStateDirtyGroup::kTopology;
                }
                if (p21 != prev[7]) {
                    dirtyGroups |=
                        Sm3dlPicaDrawStateDirtyGroup::kShaderInterface;
                }
            }
            if (dirtyGroups == 0U) {
                mScratchDecodedState.VertexInput.Indexed = draw.Indexed;
                mScratchDecodedValid = true;
                return true;
            }
            if (!DecodeSm3dlPicaDrawStatePartial(draw.Registers, draw.Indexed,
                                                 dirtyGroups,
                                                 mScratchDecodedState,
                                                 nullptr)) {
                mScratchDecodedCacheValid = false;
                mScratchDecodedValid = false;
                return false;
            }
            mScratchDecodedPageIds = {p2, p3, p4, p8, p16, p17, p18, p21};
            mScratchDecodedCacheValid = true;
            mScratchDecodedValid = true;
            return true;
        }
    }
    mScratchDecodedCacheValid = false;
    mScratchDecodedValid =
        DecodeSm3dlPicaDrawState(draw.Registers, draw.Indexed, mScratchDecodedState, nullptr);
    return mScratchDecodedValid;
}

float CtrSingleScreenComposer::EffectiveScopeHudHideProgress() const noexcept {
    if (mScene != CtrSingleScreenScene::Course) return 0.0F;
    if (mScopeOverlayThisFrame) {
        return std::min(1.0F, mScopeHudHideProgress + kScopeHudEnterStep);
    }
    if (mScopeHudHideProgress >= 0.99F && mScopeExitHoldFrames > 0U) {
        return mScopeHudHideProgress;
    }
    return std::max(0.0F, mScopeHudHideProgress - kScopeHudExitStep);
}

float CtrSingleScreenComposer::UpperScopeHudHideProgress() const noexcept {
    if (mScene != CtrSingleScreenScene::Course || mUpperScene != CtrSingleScreenScene::Course) {
        return 0.0F;
    }
    if (mScopeOverlayThisFrame) {
        return std::min(1.0F, mScopeHudHideProgress + kScopeHudEnterStep);
    }
    if (mScopeHudHideProgress >= 0.99F && mScopeExitHoldFrames > 0U) {
        return mScopeHudHideProgress;
    }
    if (mLastScopeOverlay.load(std::memory_order_relaxed) && mScopeHudHideProgress > 0.001F) {
        return std::min(1.0F, mScopeHudHideProgress + kScopeHudEnterStep);
    }
    return std::max(0.0F, mScopeHudHideProgress - kScopeHudExitStep);
}

void CtrSingleScreenComposer::TakeHudViewportTags(std::deque<CtrHudViewportTag>& out) {
    std::lock_guard guard(mHudTagMutex);
    while (!mPendingHudTags.empty()) {
        out.push_back(mPendingHudTags.front());
        mPendingHudTags.pop_front();
    }
}

void CtrSingleScreenComposer::StageHudViewportTag(const Sm3dlPicaViewportState& expectedViewport,
                                                  const CtrHudViewportLinear& linear) noexcept {
    if (!linear.Active) return;
    CtrHudViewportTag tag{};
    tag.ExpectedViewport = expectedViewport;
    tag.Linear = linear;
    mStagedHudViewportTag = tag;
}

template <typename RawSubmitFn>
bool CtrSingleScreenComposer::ForwardDrawToQueue(RawSubmitFn&& rawSubmit, std::string* error) {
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

template <typename SubmitFn>
bool CtrSingleScreenComposer::SubmitDrawView(const DrawView& view, SubmitFn&& submit, std::string* error) {
    mStagedHudViewportTag.reset();
    mScratchDecodedValid = false;
    mMeasureGatheredValid = false;
    mLastMeasureHitSlot = MemoBucketIndex<kMeasureMemoEntries>::kEmpty;
    mLastMeasureHitState = nullptr;
    const DrawPass pass = ClassifyPass(view.Registers);
#if !defined(__SWITCH__)
    if (pass == DrawPass::Upper) DebugStereoRows(view.FloatUniforms, RightEyePassActive());
#endif
    CaptureStereoCamera(view.FloatUniforms, view.Registers);
    switch (ReceiveDraw(view.Registers, pass)) {
    case DrawAction::Drop:
        ++mStats.DroppedRightEyeDraws;
        return true;
    case DrawAction::Compose:
        return HandleLowerDraw(view, mComposingLowerPass, submit, error);
    case DrawAction::ComposeUpperSized:
        return HandleUpperSizedLowerDraw(view, submit, error);
    default:
        if (pass == DrawPass::Upper && PlacesUpperDraws(view.Registers)) {
            PlaceUpperDraw(view);
            if (mDropUpperDraw) {
                ++mStats.HiddenUpperDraws;
                return true;
            }
            if (mUpperFlatCandidate && FlatRowsActive() && EnsureScratchDecoded(view)) {
                NoteFlatRows(view, mScratchDecodedState);
            }
        }
        if (SamplesWithheldRawCopy(view.Registers) && !FlushWithheldRawCopies(error)) return false;
        if (mScratchDecodedValid) mQueue.SetNextDrawDecodedState(&mScratchDecodedState);
        return submit(error);
    }
}

bool CtrSingleScreenComposer::SubmitDrawPacket(const Sm3dlPicaDrawPacket& packet, std::string* error) {
    packet.Registers.CopyTo(mScratchRegisters);
    packet.VertexShader.FloatUniforms.CopyTo(mScratchFloatUniforms);
    const DrawView view{mScratchRegisters, packet.VertexShader, mScratchFloatUniforms, packet.DefaultAttributes,
                        packet.Indexed, &packet.Registers};
    return SubmitDrawView(
        view,
        [&](std::string* submitError) {
            return ForwardDrawToQueue(
                [&](std::string* innerError) { return mQueue.SubmitDrawPacket(packet, innerError); }, submitError);
        },
        error);
}

bool CtrSingleScreenComposer::SubmitDrawPacketSource(const Sm3dlPicaDrawPacketSource& source,
                                                     std::string* error) {
    const std::array<uint32_t, 0x300>* registersPtr = source.Registers;
    if (registersPtr == nullptr) {
        source.PagedRegisters->CopyTo(mScratchRegisters);
        registersPtr = &mScratchRegisters;
    }
    const std::array<std::array<float, 4>, 96>* floatsPtr = source.VertexFloatUniforms;
    if (floatsPtr == nullptr) {
        source.VertexShader->FloatUniforms.CopyTo(mScratchFloatUniforms);
        floatsPtr = &mScratchFloatUniforms;
    }
    const DrawView view{*registersPtr, *source.VertexShader, *floatsPtr, *source.DefaultAttributes, source.Indexed,
                        source.PagedRegisters};
    return SubmitDrawView(
        view,
        [&](std::string* submitError) {
            return ForwardDrawToQueue(
                [&](std::string* innerError) { return mQueue.SubmitDrawPacketSource(source, innerError); },
                submitError);
        },
        error);
}

bool CtrSingleScreenComposer::SubmitLazyDrawPacketSource(const Sm3dlPicaLazyDrawSource& lazy,
                                                         std::string* error) {
    if (lazy.Registers == nullptr || lazy.VertexShader == nullptr ||
        lazy.VertexFloatUniforms == nullptr || lazy.DefaultAttributes == nullptr) {
        return SubmitDrawPacketSource(lazy.MaterializeSource(), error);
    }
    const DrawView view{*lazy.Registers, *lazy.VertexShader, *lazy.VertexFloatUniforms,
                        *lazy.DefaultAttributes, lazy.Indexed, lazy.PagedRegisters};
    return SubmitDrawView(
        view,
        [&](std::string* submitError) {
            return ForwardDrawToQueue(
                [&](std::string* innerError) {
                    return mQueue.SubmitDrawPacketSource(lazy.MaterializeSource(), innerError);
                },
                submitError);
        },
        error);
}

// config/far_sampling (desktop SM3DL_FAR_SAMPLING): on unless it starts
// with 0. See NdcBounds::FarOutside.
static bool FarSamplingEnabled() {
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

// config/lower_fade (desktop SM3DL_LOWER_FADE): on unless it starts with 0.
static bool LowerFadeEnabled() {
    static const bool enabled = [] {
#if defined(__SWITCH__)
        if (std::FILE* file = std::fopen(StarboardCtr::GetTitleHooks().Identity.SwitchConfigPath("lower_fade").c_str(), "rb")) {
            const int first = std::fgetc(file);
            std::fclose(file);
            return first != '0';
        }
        return true;
#else
        const char* value = std::getenv("SM3DL_LOWER_FADE");
        return value == nullptr || value[0] != '0';
#endif
    }();
    return enabled;
}

// config/map_fade (desktop SM3DL_MAP_FADE): on unless it starts with 0.
static bool MapFadeEnabled() {
    static const bool enabled = [] {
#if defined(__SWITCH__)
        if (std::FILE* file = std::fopen(StarboardCtr::GetTitleHooks().Identity.SwitchConfigPath("map_fade").c_str(), "rb")) {
            const int first = std::fgetc(file);
            std::fclose(file);
            return first != '0';
        }
        return true;
#else
        const char* value = std::getenv("SM3DL_MAP_FADE");
        return value == nullptr || value[0] != '0';
#endif
    }();
    return enabled;
}

// config/lower_iris (desktop SM3DL_LOWER_IRIS): on unless it starts with 0.
static bool LowerIrisEnabled() {
    static const bool enabled = [] {
#if defined(__SWITCH__)
        if (std::FILE* file = std::fopen(StarboardCtr::GetTitleHooks().Identity.SwitchConfigPath("lower_iris").c_str(), "rb")) {
            const int first = std::fgetc(file);
            std::fclose(file);
            return first != '0';
        }
        return true;
#else
        const char* value = std::getenv("SM3DL_LOWER_IRIS");
        return value == nullptr || value[0] != '0';
#endif
    }();
    return enabled;
}

// The circle's radius as a part of the hole's half width (desktop
// SM3DL_LOWER_IRIS_RATIO to try another).
static float UpperIrisHoleRatio() {
    static const float ratio = [] {
#if !defined(__SWITCH__)
        if (const char* value = std::getenv("SM3DL_LOWER_IRIS_RATIO")) return std::strtof(value, nullptr);
#endif
        return 1.0F;
    }();
    return ratio;
}

// The closing or opening circle (see mUpperIris): 24 vertices, square bounds
// wider than the screen: four black quads around a square hole that holds
// the circle. The hole is the second and the second-last distinct coordinate
// of the vertices on each axis.
void CtrSingleScreenComposer::NoteUpperIris(const DrawView& draw, const Sm3dlPicaDecodedDrawState& state,
                                           const CtrLowerScreenRect& upper) {
    if (state.VertexInput.VertexCount != 24U || !LowerIrisEnabled()) return;
    const float width = upper.Right - upper.Left;
    const float height = upper.Bottom - upper.Top;
    if (width < kCtrUpperScreenWidth || std::fabs(width - height) > 0.02F * width) return;
    mUpperIrisPoints.clear();
    if (mUpperIrisPoints.capacity() < 24U) mUpperIrisPoints.reserve(24U);
    const NdcBounds bounds = MeasureNdcUncached(draw, state, false, nullptr, &mUpperIrisPoints);
    if (!bounds.Known || mUpperIrisPoints.size() < 8U || mUpperIrisPoints.size() > 24U) return;
    // Presented x = (1 - ndc y) * 200, presented y = (1 - ndc x) * 120.
    const auto inner = [&](size_t axis, float scale, float& low, float& high) {
        std::array<float, 24> values{};
        const size_t n = mUpperIrisPoints.size();
        for (size_t i = 0U; i < n; ++i) values[i] = (1.0F - mUpperIrisPoints[i][axis]) * scale;
        std::sort(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(n));
        std::array<float, 24> distinct{};
        size_t distinctCount = 0U;
        for (size_t i = 0U; i < n; ++i) {
            if (distinctCount == 0U || values[i] - distinct[distinctCount - 1U] > 0.5F) {
                distinct[distinctCount++] = values[i];
            }
        }
        if (distinctCount < 4U) return false;
        low = distinct[1];
        high = distinct[distinctCount - 2U];
        return high > low;
    };
    float left = 0.0F, right = 0.0F, top = 0.0F, bottom = 0.0F;
    if (!inner(1U, kCtrUpperTargetHalfHeight, left, right) || !inner(0U, kCtrTargetHalfWidth, top, bottom)) return;
    // The game's circle: a square hole, and quads that reach 811 upper pixels
    // further than the hole across (405.5 on each side) at every size. All
    // 14,190 detections in a sweep of the 136 courses (116 courses with a
    // circle) had a square hole and that margin within 0.2 (2026-12-02, sweep
    // sw61); another 24-vertex draw of that size is not taken for the circle.
    constexpr float kIrisMargin = 811.0F;
    if (std::fabs((right - left) - (bottom - top)) > 1.0F || std::fabs(width - (right - left) - kIrisMargin) > 2.0F) {
        return;
    }
    const float wideFactor = std::max(mWideFactor, 1.0F);
    mUpperIris.CenterX = (left + right) * 0.5F * wideFactor;
    mUpperIris.CenterY = (top + bottom) * 0.5F;
    mUpperIris.RadiusY = (bottom - top) * 0.5F * UpperIrisHoleRatio();
    mUpperIris.RadiusX = (right - left) * 0.5F * UpperIrisHoleRatio() * wideFactor;
    if (mDebug) {
        std::fprintf(stderr,
                     "SM3DL_UPPER_IRIS frame=%llu hole=(%.1f,%.1f)-(%.1f,%.1f) centre=(%.1f,%.1f) radius=%.1f "
                     "outer width=%.1f\n",
                     static_cast<unsigned long long>(mStats.Frames), left, top, right, bottom, mUpperIris.CenterX,
                     mUpperIris.CenterY, mUpperIris.RadiusY, width);
    }
}

bool CtrSingleScreenComposer::OutsideUpperIris(float presentedX, float presentedY) const noexcept {
    if (!(mUpperIris.RadiusX > 0.0F) || !(mUpperIris.RadiusY > 0.0F)) return false;
    const float dx = (presentedX - mUpperIris.CenterX) / mUpperIris.RadiusX;
    const float dy = (presentedY - mUpperIris.CenterY) / mUpperIris.RadiusY;
    return dx * dx + dy * dy > 1.0F;
}

void CtrSingleScreenComposer::NoteUpperCurtain(const Sm3dlPicaDecodedDrawState& state,
                                               const CtrLowerScreenRect& upper) noexcept {
    if (!upper.Valid() || !state.Textures[0].Enabled || state.Textures[0].Width != 32U ||
        state.Textures[0].Height != 32U || state.VertexInput.VertexCount == 0U ||
        state.VertexInput.VertexCount > 12U) {
        return;
    }
    const float width = upper.Right - upper.Left;
    const float height = upper.Bottom - upper.Top;
    // WipeCurtain's PicWipe / ShaWipe is a single 2D quad (~800x240) spanning
    // the full screen height with top near 0 and bottom near 240.
    if (width < 740.0F || width > 860.0F || height < 230.0F || height > 254.0F) return;
    if (upper.Top < -14.0F || upper.Top > 14.0F || upper.Bottom < 226.0F || upper.Bottom > 254.0F) return;
    if (upper.Right <= 1.0F || upper.Left >= kCtrUpperScreenWidth - 1.0F) return;
    const float wideFactor = std::max(mWideFactor, 1.0F);
    const float presentedLeft = upper.Left * wideFactor;
    const float presentedRight = upper.Right * wideFactor;
    if (!mUpperCurtain.Active) {
        mUpperCurtain.Active = true;
        mUpperCurtain.Left = presentedLeft;
        mUpperCurtain.Right = presentedRight;
    } else {
        mUpperCurtain.Left = std::min(mUpperCurtain.Left, presentedLeft);
        mUpperCurtain.Right = std::max(mUpperCurtain.Right, presentedRight);
    }
}

bool CtrSingleScreenComposer::CoveredByUpperCurtain(float presentedX) const noexcept {
    return mUpperCurtain.Active && presentedX >= mUpperCurtain.Left && presentedX <= mUpperCurtain.Right;
}

// The world map's own fade layer: a white quad over the whole lower screen
// with an 8x64 texture (a vertical gradient). At a world change its vertex
// alpha rises from 0 to 1 over the copy of the picture; on the new map it is
// the last draw of the pass, alpha 1, and the gradient uncovers the screen
// from the top.
static bool IsMapFadeLayer(const CtrLowerScreenElement& element) noexcept {
    constexpr float kTolerance = 2.0F;
    return element.BoundsKnown && element.ColorKnown && element.TextureWidth == 8U && element.TextureHeight == 64U &&
           element.VertexCount <= 6U && element.Bounds.Left <= kTolerance && element.Bounds.Top <= kTolerance &&
           element.Bounds.Right >= kCtrLowerScreenWidth - kTolerance &&
           element.Bounds.Bottom >= kCtrLowerScreenHeight - kTolerance && element.Color[0] >= 0.99F &&
           element.Color[1] >= 0.99F && element.Color[2] >= 0.99F;
}

// The fade a placed piece takes: last frame's fade layer, in the same scene.
// Not the file select's fade after a file is chosen (fade capture places the
// frame copy and the layer itself) and not a window or a notice.
float CtrSingleScreenComposer::LowerFadeFor(const CtrLowerScreenElement& element, bool frameCapture) const noexcept {
    if (!LowerFadeEnabled()) return 0.0F;
    if (frameCapture || element.AfterFrameCapture || element.AfterDimOverlay || element.InWindow) return 0.0F;
    if (mScene == CtrSingleScreenScene::Dialog || mScene == CtrSingleScreenScene::Window) return 0.0F;
    // The same scene, or the frame before was still "unknown" (same pass).
    const auto sameScene = [&](CtrSingleScreenScene scene) {
        return mScene == scene || scene == CtrSingleScreenScene::Unknown;
    };
    float fade = 0.0F;
    // Only pieces drawn before the layer in the pass (a darkening layer under
    // a menu leaves the menu as it is), except when the fade layer covered all
    // pieces at the end of the previous pass (so newly appearing pieces as a
    // menu populates still inherit the fade) or FileSelect's white fade layer
    // (which is drawn before the back button and cursor corner brackets).
    const bool coversElement = mLowerFadeAppliedAtEnd || mElements.size() <= mLowerFadeAppliedIndex ||
                               (mScene == CtrSingleScreenScene::FileSelect && mLowerFadeAppliedWhite);
    if (mLowerFadeApplied > 0.001F && sameScene(mLowerFadeScene) && coversElement) {
        fade = mLowerFadeApplied;
    }
    // While the new world map's 8x64 vertical white wipe layer is still active
    // on the lower screen, keep relocated map pieces hidden so they do not
    // appear on top of the white wipe covering the lower portion of the screen.
    if (mScene == CtrSingleScreenScene::Map && mMapRevealLayerApplied && MapFadeEnabled()) {
        return 1.0F;
    }
    // A map that has just appeared: its pieces come in over kMapAppearFrames
    // game steps once the vertical white reveal wipe finishes.
    if (mScene == CtrSingleScreenScene::Map && mMapFrames < kMapAppearFrames && MapFadeEnabled()) {
        fade = std::max(fade, 1.0F - static_cast<float>(mMapFrames + 1U) / static_cast<float>(kMapAppearFrames + 1U));
    }
    return fade;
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
                            if (!SameBytes16(&stored[next++], &draw.FloatUniforms[row])) {
                                same = false;
                                break;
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
                    if (!SameBytes16(&memo.DiscreteValues[next++], &draw.FloatUniforms[row])) {
                        same = false;
                        break;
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

    using Rows = std::array<uint64_t, 2>;
    // Rows that feed the position of every vertex (the draw's transform: the
    // pane's matrix, the projection), not those of one glyph or corner.
    Rows positionRows{~uint64_t{0}, ~uint64_t{0}};
    Rows positionAny{};
    Rows colorRows{};
    Rows otherRows{};
    Rows discrete{};
    Rows read{};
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
        add(read, taint.Read);
    }
    Sm3dlPicaFlatRowFacts facts;
    for (size_t word = 0; word < 2U; ++word) {
        facts.PositionOnly[word] = positionRows[word] & ~colorRows[word] & ~otherRows[word] & ~discrete[word];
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

void CtrSingleScreenComposer::PollStarMedalPulseEvents(std::chrono::steady_clock::time_point now) noexcept {
    const auto pollFn = StarboardCtr::GetTitleHooks().Cheats.RepeatStarMedalEvent;
    if (pollFn != nullptr) {
        const uint64_t ev = pollFn();
        const uint64_t seq = ev >> 2U;
        const uint64_t lastSeq = mLastStarMedalEvent >> 2U;
        if (seq > lastSeq) {
            mLastStarMedalEvent = ev;
            const uint8_t slot = static_cast<uint8_t>(ev & 3U);
            if (slot < mStarMedalPulseActive.size()) {
                mStarMedalPulseStart[slot] = now;
                mStarMedalPulseActive[slot] = true;
            }
        }
    }
    for (size_t i = 0U; i < mStarMedalPulseActive.size(); ++i) {
        if (!mStarMedalPulseActive[i]) continue;
        const float elapsedMs =
            std::chrono::duration<float, std::milli>(now - mStarMedalPulseStart[i]).count();
        if (elapsedMs < 0.0F || elapsedMs >= kStarMedalPulseDurationMs) {
            mStarMedalPulseActive[i] = false;
        }
    }
}

// The elements of the lower pass and the running facts about them.
void CtrSingleScreenComposer::ClearLowerElements() noexcept {
    mElements.clear();
    mPassBackdrops = 0U;
    mPassDimOverlay = false;
    mPassWindowPiece = false;
    mPassFrameCapture = false;
    mStarMedalPolledThisPass = false;
}

CtrLowerScreenElement CtrSingleScreenComposer::Measure(const DrawView& draw,
                                                       const Sm3dlPicaDecodedDrawState& state) const {
    CtrLowerScreenElement element;
    for (const auto& texture : state.Textures) {
        if (texture.Enabled) {
            element.TextureWidth = texture.Width;
            element.TextureHeight = texture.Height;
            break;
        }
    }
    element.VertexCount = state.VertexInput.VertexCount;
    const NdcBounds bounds = MeasureNdc(draw, state, /*cornersOnly=*/false, /*allowFarProbe=*/false);
    if (bounds.Any) {
        // The same rectangle as including each vertex's point: the mapping
        // is separate and monotonic per axis.
        element.Bounds.Include(CtrLowerScreenPointFromNdc(bounds.MinX, bounds.MinY));
        element.Bounds.Include(CtrLowerScreenPointFromNdc(bounds.MaxX, bounds.MaxY));
    }
    element.BoundsKnown = bounds.Known && element.Bounds.Valid();
    return element;
}

bool CtrSingleScreenComposer::SamplesRawCopy(const Sm3dlPicaDecodedDrawState& state) const noexcept {
    for (const auto& texture : state.Textures) {
        if (!texture.Enabled) continue;
        for (const auto& [start, bytes] : mRawCopyOutputs) {
            if (bytes != 0U && texture.PhysicalAddress >= start && texture.PhysicalAddress - start < bytes) {
                return true;
            }
        }
    }
    return false;
}

void CtrSingleScreenComposer::EmitPauseScrimBeforeUpper2d(const Sm3dlPicaDecodedDrawState& upperState) {
    if (mPauseScrimSubmittedThisFrame || mUpperRawCopySeenThisFrame ||
        !mCachedPauseScrimPacket.has_value() || mLastPauseScrimAlpha <= 0.01F) {
        return;
    }
    // The scrim goes in front of the first piece of the 2D layer, so that it
    // dims the whole scene and nothing of the layer. A draw that tests the
    // stencil is not such a piece: it is the scene's shadow pass (the quad
    // that darkens what the shadow volumes marked), and the scene goes on
    // after it with enemies, coins and blocks, which a scrim put here left at
    // full brightness on a dimmed course.
    if (upperState.OutputMerger.Stencil.Enabled) {
        return;
    }
    Sm3dlPicaDecodedDrawState scrimState = mCachedPauseScrimState;
    scrimState.Framebuffer = upperState.Framebuffer;
    CtrSingleScreenPlacement scrimPlacement;
    scrimPlacement.Scale = kCtrUpperScreenWidth / kCtrLowerScreenWidth;
    scrimPlacement.WideStretch = true;
    const auto placed = CtrSingleScreenViewportFor(scrimPlacement);
    Sm3dlPicaViewportState viewport = upperState.Viewport;
    viewport.HalfWidth = placed.HalfWidth;
    viewport.HalfHeight = placed.HalfHeight;
    viewport.CornerX = placed.CornerX;
    viewport.CornerY = placed.CornerY;
    mQueue.SetNextDrawViewport(viewport);
    if (mWideFactor > 1.0F) {
        mQueue.SetNextDrawWidescreen(1U, 0.0F);
    }
    const float dim = 0.44F * std::clamp(mLastPauseScrimAlpha, 0.0F, 1.0F);
    mQueue.SetNextDrawBlendDim(1.0F - dim * 1.05F, 1.0F - dim * 1.00F, 1.0F - dim * 0.88F);
    mQueue.SetNextDrawDecodedState(&scrimState);
    if (mQueue.SubmitDrawPacket(*mCachedPauseScrimPacket)) {
        if (mDebug && (mStats.Frames % kDebugReportInterval) == 1U) {
            // What the scrim went in front of: everything drawn after it
            // keeps its full brightness.
            std::fprintf(stderr,
                         "SM3DL_SINGLE_SCREEN pause scrim frame=%llu before_draw=%llu alpha=%.2f trigger: vertices=%u "
                         "tex0=%d:%ux%u depth_test=%d depth_write=%d depth_compare=%d stencil=%d blend=%d\n",
                         static_cast<unsigned long long>(mStats.Frames),
                         static_cast<unsigned long long>(mSubmittedDrawOrdinal),
                         static_cast<double>(mLastPauseScrimAlpha),
                         static_cast<unsigned>(upperState.VertexInput.VertexCount),
                         upperState.Textures[0].Enabled ? 1 : 0, static_cast<unsigned>(upperState.Textures[0].Width),
                         static_cast<unsigned>(upperState.Textures[0].Height),
                         upperState.OutputMerger.Depth.TestEnabled ? 1 : 0,
                         upperState.OutputMerger.Depth.WriteEnabled ? 1 : 0,
                         static_cast<int>(upperState.OutputMerger.Depth.Compare),
                         upperState.OutputMerger.Stencil.Enabled ? 1 : 0,
                         upperState.OutputMerger.Blend.Enabled ? 1 : 0);
        }
        ++mSubmittedDrawOrdinal;
        mPauseScrimSubmittedThisFrame = true;
    }
}

namespace {

struct FloatViewportRect {
    float HalfWidth = 0.0F;
    float HalfHeight = 0.0F;
    float CornerX = 0.0F;
    float CornerY = 0.0F;
    float Scale = 1.0F;
};

[[nodiscard]] FloatViewportRect FloatLowerViewportFor(const CtrSingleScreenPlacement& placement) noexcept {
    const float scale = placement.Scale;
    return {
        kCtrTargetHalfWidth * scale,
        kCtrLowerTargetHalfHeight * scale,
        kCtrUpperScreenHeight - kCtrLowerScreenHeight * scale - placement.TargetY + scale * placement.AnchorY,
        kCtrUpperScreenWidth - kCtrLowerScreenWidth * scale - placement.TargetX + scale * placement.AnchorX,
        scale,
    };
}

[[nodiscard]] FloatViewportRect FloatUpperViewportFor(const CtrUpperScreenPlacement& placement,
                                                      float wideFactor) noexcept {
    const float scale = placement.Scale;
    const float factor = wideFactor > 1.0F ? wideFactor : 1.0F;
    const float halfUpper = kCtrUpperScreenWidth * 0.5F;
    const float effectiveTargetX = placement.TargetX + placement.WideSide * (factor - 1.0F) * halfUpper;
    return {
        kCtrTargetHalfWidth * scale,
        kCtrUpperTargetHalfHeight * scale,
        kCtrUpperScreenHeight - placement.TargetY - scale * (kCtrUpperScreenHeight - placement.AnchorY),
        (halfUpper - effectiveTargetX - scale * (halfUpper - placement.AnchorX)) / factor +
            halfUpper * (1.0F - scale),
        scale,
    };
}

[[nodiscard]] CtrHudViewportLinear BuildHudViewportLinear(const FloatViewportRect& vpAt1,
                                                          const FloatViewportRect& vpAt075,
                                                          bool hideable,
                                                          float maxScale = kCtrHudMaxScale) noexcept {
    constexpr float kInvDelta = 1.0F / (1.0F - 0.75F);
    const bool scalesWithHud =
        std::fabs(vpAt1.HalfWidth - vpAt075.HalfWidth) > 1.0e-4F ||
        std::fabs(vpAt1.HalfHeight - vpAt075.HalfHeight) > 1.0e-4F ||
        std::fabs(vpAt1.CornerX - vpAt075.CornerX) > 1.0e-4F ||
        std::fabs(vpAt1.CornerY - vpAt075.CornerY) > 1.0e-4F;
    CtrHudViewportLinear out{};
    if (!scalesWithHud && !hideable) {
        return out;
    }
    out.Active = true;
    out.Hideable = hideable;
    out.MaxScale = maxScale;
    out.RefHalfWidth = vpAt1.HalfWidth;
    out.RefHalfHeight = vpAt1.HalfHeight;
    out.RefCornerX = vpAt1.CornerX;
    out.RefCornerY = vpAt1.CornerY;
    if (scalesWithHud) {
        out.SlopeHalfWidth = (vpAt1.HalfWidth - vpAt075.HalfWidth) * kInvDelta;
        out.SlopeHalfHeight = (vpAt1.HalfHeight - vpAt075.HalfHeight) * kInvDelta;
        out.SlopeCornerX = (vpAt1.CornerX - vpAt075.CornerX) * kInvDelta;
        out.SlopeCornerY = (vpAt1.CornerY - vpAt075.CornerY) * kInvDelta;
    }
    return out;
}

} // namespace

void CtrSingleScreenComposer::SetUpperViewport(const Sm3dlPicaViewportState& original,
                                               const CtrSingleScreenViewport& moved,
                                               const CtrHudViewportLinear* hudLinear) {
    Sm3dlPicaViewportState viewport = original;
    viewport.HalfWidth = moved.HalfWidth;
    viewport.HalfHeight = moved.HalfHeight;
    viewport.CornerX = moved.CornerX;
    viewport.CornerY = moved.CornerY;
    mQueue.SetNextDrawViewport(viewport);
    if (hudLinear != nullptr) {
        StageHudViewportTag(viewport, *hudLinear);
    }
    ++mStats.MovedUpperDraws;
}

void CtrSingleScreenComposer::RefineUpperPlacement(const Sm3dlPicaDecodedDrawState& state,
                                                   const CtrLowerScreenRect& upper,
                                                   bool hideUpperHud, float hudScale, bool stretched,
                                                   CtrUpperScreenPlacement& placement,
                                                   bool recordStats) noexcept {
    if (mUpperScene == CtrSingleScreenScene::Course && !stretched && placement.Moves) {
        const float scopeProgress = UpperScopeHudHideProgress();
        if (scopeProgress >= 0.99F) {
            placement.Hidden = true;
            placement.Moves = false;
            return;
        }
        if (scopeProgress > 0.001F && placement.TargetY < kCtrUpperScreenHeight * 0.5F) {
            const float ease = ScopeHudSlideEaseFor(scopeProgress);
            const float slideUp =
                placement.TargetY > 28.0F ? kScopeTopRow2SlideY : kScopeTopRow1SlideY;
            placement.TargetY -= slideUp * ease;
        }
    } else if (mUpperScene == CtrSingleScreenScene::Map || mUpperScene == CtrSingleScreenScene::MapPause) {
        const uint16_t texW = state.Textures[0].Width;
        const uint16_t texH = state.Textures[0].Height;
        const bool isMessageFontNoticeTex =
            (texW == 64U && texH == 64U) || (texW == 64U && texH == 128U) ||
            (texW == 128U && texH == 64U) || (texW >= 128U && texH >= 128U);
        if (recordStats && !stretched && state.Textures[0].Enabled &&
            isMessageFontNoticeTex &&
            upper.Top >= 204.0F && upper.Bottom <= 248.0F &&
            upper.Height() <= 40.0F && upper.Width() < 380.0F) {
            mMapBottomNoticeThisFrame = true;
        }
        const bool isMapUpperHudDraw =
            (placement.Moves || (hideUpperHud && placement.Hidden)) &&
            (upper.Bottom <= 108.0F ||
             (upper.Top >= 170.0F && upper.Bottom <= 256.0F && upper.Left >= 90.0F && upper.Right <= 310.0F));
        if (recordStats && isMapUpperHudDraw) {
            mMapUpperHudSeenThisFrame = true;
            mMapUpperHudEverSeen = true;
        }
        if (!stretched && placement.Moves) {
            constexpr float kMapHudRightEdge = kCtrUpperScreenWidth - kCtrHudSafeMarginX;
            constexpr float kMapLivesScale = 0.70F;
            constexpr float kMapMedalTotalScale = 0.80F;
            constexpr float kMapMedalTotalNormalHeight = 19.6F;
            const float medalTotalHeight = std::max(1.0F, mMapMedalTotalMaxBottom - mMapMedalTotalMinTop);
            const float medalTotalNorm = std::clamp(kMapMedalTotalNormalHeight / medalTotalHeight, 0.45F, 1.15F);
            const float effectiveMedalScale = kMapMedalTotalScale * medalTotalNorm * hudScale;
            const float statColWidth = std::max(
                std::max(0.0F, mMapLivesMaxRight - mMapLivesMinLeft) * (kMapLivesScale * hudScale),
                std::max(0.0F, mMapMedalTotalMaxRight - mMapMedalTotalMinLeft) * effectiveMedalScale);
            const float statColLeft = kMapHudRightEdge - statColWidth;
            if (upper.Top >= -4.0F && upper.Bottom <= 44.0F && upper.Left >= -4.0F && upper.Right <= 122.0F) {
                if (recordStats) {
                    mMapWorldLabelMinLeftThisFrame = std::min(mMapWorldLabelMinLeftThisFrame, upper.Left);
                }
                placement.AnchorX = mMapWorldLabelAnchorX;
            } else if (upper.Top >= -4.0F && upper.Bottom <= 38.0F && upper.Left >= 276.0F && upper.Right <= 406.0F) {
                if (recordStats) {
                    mMapLivesMinLeftThisFrame = std::min(mMapLivesMinLeftThisFrame, upper.Left);
                    mMapLivesMaxRightThisFrame = std::max(mMapLivesMaxRightThisFrame, upper.Right);
                }
                placement.AnchorX = mMapLivesMinLeft;
                placement.TargetX = statColLeft;
            } else if (upper.Top >= 170.0F && upper.Bottom <= 256.0F && upper.Left >= 90.0F && upper.Right <= 310.0F) {
                if (recordStats) {
                    mMapMedalTotalMinLeftThisFrame = std::min(mMapMedalTotalMinLeftThisFrame, upper.Left);
                    mMapMedalTotalMaxRightThisFrame = std::max(mMapMedalTotalMaxRightThisFrame, upper.Right);
                    mMapMedalTotalMinTopThisFrame = std::min(mMapMedalTotalMinTopThisFrame, upper.Top);
                    mMapMedalTotalMaxBottomThisFrame = std::max(mMapMedalTotalMaxBottomThisFrame, upper.Bottom);
                }
                const bool verticalJump =
                    upper.Top < mMapMedalTotalMinTop - 6.0F || upper.Bottom > mMapMedalTotalMaxBottom + 6.0F;
                if (!verticalJump) {
                    placement.Scale = effectiveMedalScale;
                    const float medalTotalCenterY = (mMapMedalTotalMinTop + mMapMedalTotalMaxBottom) * 0.5F;
                    placement.AnchorY = medalTotalCenterY - 1.4F / medalTotalNorm;
                }
                placement.AnchorX = mMapMedalTotalMinLeft;
                placement.TargetX = statColLeft;
            }
        }
    } else if (!stretched &&
               (mUpperScene == CtrSingleScreenScene::FileSelect || mUpperScene == CtrSingleScreenScene::FileInfo) &&
               placement.Moves && placement.TargetX > 250.0F) {
        if (recordStats) {
            mFileModeBannerMinTopThisFrame = std::min(mFileModeBannerMinTopThisFrame, upper.Top);
            mFileModeBannerMaxBottomThisFrame = std::max(mFileModeBannerMaxBottomThisFrame, upper.Bottom);
        }
        if (mFileModeBannerCenterYValid &&
            upper.Top >= mFileModeBannerCenterY - 45.0F && upper.Bottom <= mFileModeBannerCenterY + 45.0F) {
            placement.AnchorY = mFileModeBannerCenterY;
        }
    }
}

// A draw of the title's 2D layer with a perspective projection: measured
// whole, and moved if the scene has a rule for where it lies. wide: it is
// stretched over the widened target with its projection narrowed.
bool CtrSingleScreenComposer::MoveUpperLayoutDraw(const DrawView& draw, bool wide, bool isLayoutRow) {
    if (!EnsureScratchDecoded(draw)) return false;
    const Sm3dlPicaDecodedDrawState& state = mScratchDecodedState;
    const NdcBounds bounds = MeasureNdc(draw, state);
    if (!bounds.Known) return false;
    const CtrLowerScreenRect upper{
        (1.0F - bounds.MaxY) * kCtrUpperTargetHalfHeight, (1.0F - bounds.MaxX) * kCtrTargetHalfWidth,
        (1.0F - bounds.MinY) * kCtrUpperTargetHalfHeight, (1.0F - bounds.MinX) * kCtrTargetHalfWidth};
    if (IsCtrUpperScreenCutsceneFrame(upper, state.VertexInput.VertexCount)) mCutsceneBarsThisFrame = true;
    if (mUpperScene == CtrSingleScreenScene::Course &&
        IsCtrUpperScreenScopeOverlay(upper, state.Textures[0].Width, state.Textures[0].Height,
                                     state.Textures[0].Enabled)) {
        mScopeOverlayThisFrame = true;
    }
    if (isLayoutRow) {
        NoteUpperIris(draw, state, upper);
        NoteUpperCurtain(state, upper);
    }
    const bool coveredByWindow =
        (mScene == CtrSingleScreenScene::Window || mScene == CtrSingleScreenScene::Dialog);
    const bool scopeActive = mScopeOverlayThisFrame || mLastScopeOverlay.load(std::memory_order_relaxed);
    const bool effectiveScopeActive =
        scopeActive && !(mUpperScene == CtrSingleScreenScene::Course && !coveredByWindow &&
                         UpperScopeHudHideProgress() > 0.001F);
    const float hudScale = HudScale();
    const bool hideUpperHud = HideHud() && !coveredByWindow;
    auto placement = PlaceCtrUpperScreenElement(mUpperScene, upper, state.Textures[0].Width,
                                                state.Textures[0].Height, coveredByWindow, effectiveScopeActive,
                                                mResultTransitionFromCourse, hudScale, hideUpperHud,
                                                state.VertexInput.VertexCount);
    if (isLayoutRow && SamplesRawCopy(state)) {
        mUpperRawCopySeenThisFrame = true;
    }
    if (mUpperScene == CtrSingleScreenScene::Pause || mUpperScene == CtrSingleScreenScene::MapPause ||
        mScene == CtrSingleScreenScene::Window || mPauseScrimHoldFrames > 0U) {
        EmitPauseScrimBeforeUpper2d(state);
    }
    RefineUpperPlacement(state, upper, hideUpperHud, hudScale, false, placement);
    if (mDebug && mUpperPlaced.size() < 256U) {
        UpperPlaced placed;
        placed.Left = upper.Left;
        placed.Right = upper.Right;
        placed.Top = upper.Top;
        placed.Bottom = upper.Bottom;
        placed.Known = true;
        placed.Moved = placement.Moves;
        placed.Placement.Stretch = wide;
        placed.VertexCount = state.VertexInput.VertexCount;
        mUpperPlaced.push_back(placed);
    }
    if (placement.Hidden) {
        mDropUpperDraw = true;
        return true;
    }
    if (!placement.Moves) return false;
    const float wf = wide ? mWideFactor : 1.0F;
    CtrHudViewportLinear hudLinear{};
    if (mUpperScene == CtrSingleScreenScene::Course || mUpperScene == CtrSingleScreenScene::Pause ||
        mUpperScene == CtrSingleScreenScene::Map || mUpperScene == CtrSingleScreenScene::MapPause ||
        (mUpperScene == CtrSingleScreenScene::Unknown && mResultTransitionFromCourse)) {
        auto p1 = PlaceCtrUpperScreenElement(mUpperScene, upper, state.Textures[0].Width, state.Textures[0].Height,
                                             coveredByWindow, effectiveScopeActive, mResultTransitionFromCourse, 1.0F, false,
                                             state.VertexInput.VertexCount);
        auto p0 = PlaceCtrUpperScreenElement(mUpperScene, upper, state.Textures[0].Width, state.Textures[0].Height,
                                             coveredByWindow, effectiveScopeActive, mResultTransitionFromCourse, 0.75F, false,
                                             state.VertexInput.VertexCount);
        RefineUpperPlacement(state, upper, false, 1.0F, false, p1, false);
        RefineUpperPlacement(state, upper, false, 0.75F, false, p0, false);
        if (p1.Moves && p0.Moves) {
            const bool hideable =
                (mUpperScene == CtrSingleScreenScene::Course || mUpperScene == CtrSingleScreenScene::Map) &&
                !coveredByWindow;
            hudLinear =
                BuildHudViewportLinear(FloatUpperViewportFor(p1, wf), FloatUpperViewportFor(p0, wf), hideable);
        }
    }
    SetUpperViewport(state.Viewport, CtrUpperScreenViewportFor(placement, wf), &hudLinear);
    return true;
}

void CtrSingleScreenComposer::PlaceUpperDraw(const DrawView& draw) {
    constexpr uint16_t kVertexMainOffsetRegister = 0x2BAU;
    constexpr uint16_t kVertexOutputMaskRegister = 0x2BDU;
    const auto& registers = draw.Registers;
    const auto& shader = draw.VertexShader;
    // Position output register and its components from the output map, as
    // FindPositionOutput (identity components only).
    // Without widescreen this runs only for a scene that moves 2D pieces of
    // the upper screen (PlacesUpperDraws); nothing is told to the queue then
    // except such a move.
    const bool wide = mWideFactor > 1.0F;
    const bool movesUpper = mMeasureEveryUpperLayoutDraw || UpperRuleMayApply(registers);
    mDropUpperDraw = false;
    mUpperFlatCandidate = false;
    uint32_t positionRegister = 0xFFU;
    {
        uint32_t outputMask = registers[kVertexOutputMaskRegister] & 0xFFFFU;
        unsigned mapIndex = 0;
        while (outputMask != 0U && mapIndex < 7U) {
            const unsigned reg = static_cast<unsigned>(std::countr_zero(outputMask));
            outputMask &= outputMask - 1U;
            const uint32_t map = registers[kOutputMapRegister + mapIndex++];
            if ((map & 0x1F1F1F1FU) == 0x03020100U) {
                positionRegister = reg;
                break;
            }
        }
    }
    const uint32_t entryPoint = registers[kVertexMainOffsetRegister] & 0xFFFFU;
    const size_t words = shader.ProgramWordCount;
    ProjectionRows rows;
    if (positionRegister != 0xFFU && words != 0U && words <= shader.Program.size()) {
        const uint64_t progId = shader.Program.MutationIdentity();
        const uint64_t swizId = shader.Swizzles.MutationIdentity();
        if (mLastProjectionLookup.Valid &&
            mLastProjectionLookup.ProgramIdentity == progId &&
            mLastProjectionLookup.SwizzleIdentity == swizId &&
            mLastProjectionLookup.ProgramWordCount == words &&
            mLastProjectionLookup.SwizzleWordCount == shader.SwizzleWordCount &&
            mLastProjectionLookup.EntryPoint == entryPoint &&
            mLastProjectionLookup.PositionRegister == positionRegister) {
            rows = mLastProjectionLookup.Rows;
        } else {
            // Enough of the program to tell the handful a title uses apart.
            uint64_t fingerprint = (uint64_t{words} << 48U) ^ (uint64_t{entryPoint} << 32U) ^
                                   (uint64_t{positionRegister} << 44U) ^ shader.SwizzleWordCount;
            const auto mix = [&](size_t index) {
                fingerprint = (fingerprint ^ shader.Program[std::min(index, words - 1U)]) * 0x9E3779B97F4A7C15ULL;
            };
            mix(entryPoint);
            mix(words - 1U);
            mix(words / 2U);
            mix(words / 3U);
            mix(0U);
            const auto cached = std::find_if(mProjectionRows.begin(), mProjectionRows.end(),
                                             [&](const auto& entry) { return entry.Fingerprint == fingerprint; });
            if (cached != mProjectionRows.end()) {
                rows = *cached;
            } else {
                const auto found =
                    FindProjectionRows({shader.Program.data(), words},
                                       {shader.Swizzles.data(),
                                        std::min<size_t>(shader.SwizzleWordCount, shader.Swizzles.size())},
                                       positionRegister);
                rows.Fingerprint = fingerprint;
                rows.Found = found.Found;
                rows.FirstRow = found.FirstRow;
                rows.Selector = found.Selector;
                if (mProjectionRows.size() >= 64U) mProjectionRows.clear();
                mProjectionRows.push_back(rows);
                if (mDebug) {
                    std::fprintf(stderr,
                                 "SM3DL_SINGLE_SCREEN vertex program words=%zu entry=%u: projection rows %s c%u\n",
                                 words, entryPoint, rows.Found ? "at" : "not found,", rows.FirstRow);
                }
            }
            mLastProjectionLookup = {progId, swizId, words, shader.SwizzleWordCount,
                                     entryPoint, positionRegister, rows, true};
        }
    }
    if (rows.Found) {
        // w = dot(row3, position): a perspective projection takes it from
        // the position's x, y or z, an orthographic one from its 1.
        const auto& wRow = draw.FloatUniforms[rows.FirstRow + 3U];
        const bool perspective = wRow[rows.Selector[0]] != 0.0F || wRow[rows.Selector[1]] != 0.0F ||
                                 wRow[rows.Selector[2]] != 0.0F;
        if (perspective) {
            mUpperFlatCandidate = CtrSingleScreenIsLayoutProjectionRow(rows.FirstRow);
            if (rows.FirstRow == 86U && TitleParallaxActive() && mStereoOffset.has_value()) {
                // Latch once per frame so every 3D draw in the frame shares the
                // exact same camera phase (zero intra-frame shear).
                if (!mTitleParallaxFrameWeightLatched) {
                    const double seconds = std::chrono::duration<double>(
                                               std::chrono::steady_clock::now().time_since_epoch())
                                               .count();
                    mTitleParallaxFrameWeight = ComputeTitleParallaxWeight(seconds);
                    mTitleParallaxFrameWeightLatched = true;
                }
                const float weight = mTitleParallaxFrameWeight;
                CameraRows add{};
                for (size_t row = 0; row < add.size(); ++row)
                    for (size_t component = 0; component < 4U; ++component)
                        add[row][component] = (*mStereoOffset)[row][component] * weight;
                mQueue.AddToNextDrawVertexUniformRows(86U, add);
            }
#if !defined(__SWITCH__)
            if (!mUpperFlatCandidate) DumpParticleRows(draw);
            // SM3DL_UPPER_DRAW_DUMP=1: the viewport, scissor and vertex
            // count of every perspective draw of the upper pass on the map,
            // each distinct combination once (to find a model the game draws
            // into a piece of its 2D layer, like the stored item's).
            static const bool dumpUpper = [] {
                const char* value = std::getenv("SM3DL_UPPER_DRAW_DUMP");
                return value != nullptr && value[0] == '1';
            }();
            if (dumpUpper && mUpperScene == CtrSingleScreenScene::Map) {
                Sm3dlPicaDecodedDrawState dumped;
                if (DecodeSm3dlPicaDrawState(registers, draw.Indexed, dumped, nullptr)) {
                    static std::vector<std::array<int, 10>> seen;
                    const std::array<int, 10> key{
                        static_cast<int>(dumped.Viewport.HalfWidth), static_cast<int>(dumped.Viewport.HalfHeight),
                        dumped.Viewport.CornerX, dumped.Viewport.CornerY, static_cast<int>(dumped.Scissor.Mode),
                        static_cast<int>(dumped.Scissor.X1), static_cast<int>(dumped.Scissor.Y1),
                        static_cast<int>(dumped.Scissor.X2), static_cast<int>(dumped.Scissor.Y2),
                        static_cast<int>(rows.FirstRow) +
                            1000 * static_cast<int>(std::lround(
                                       (draw.FloatUniforms[rows.FirstRow][0] * 7.0F +
                                        draw.FloatUniforms[rows.FirstRow][3] * 13.0F +
                                        draw.FloatUniforms[rows.FirstRow + 1U][1] * 17.0F +
                                        draw.FloatUniforms[rows.FirstRow + 1U][3] * 19.0F) *
                                       100.0F))};
                    if (std::find(seen.begin(), seen.end(), key) == seen.end() && seen.size() < 200U) {
                        seen.push_back(key);
                        std::fprintf(stderr,
                                     "SM3DL_UPPER_DRAW viewport half=%dx%d corner=(%d,%d) scissor mode=%d "
                                     "(%d,%d)-(%d,%d) projection_row=%d vertices=%u\n",
                                     key[0], key[1], key[2], key[3], key[4], key[5], key[6], key[7], key[8], key[9],
                                     static_cast<unsigned>(dumped.VertexInput.VertexCount));
                        for (unsigned row = 0; row < 4U; ++row) {
                            const auto& r = draw.FloatUniforms[rows.FirstRow + row];
                            std::fprintf(stderr, "    row %u: %.4f %.4f %.4f %.4f\n", row, r[0], r[1], r[2], r[3]);
                        }
                    }
                    // Draws that lie wholly in the upper right quarter: where
                    // they are and their vertex program's other rows.
                    static unsigned printed = 0;
                    const NdcBounds b = MeasureNdc(draw, dumped);
                    if (b.Known && printed < 60U) {
                        const float left = (1.0F - b.MaxY) * kCtrUpperTargetHalfHeight;
                        const float right = (1.0F - b.MinY) * kCtrUpperTargetHalfHeight;
                        const float top = (1.0F - b.MaxX) * kCtrTargetHalfWidth;
                        const float bottom = (1.0F - b.MinX) * kCtrTargetHalfWidth;
                        if (rows.FirstRow >= 4U && left > 280.0F && bottom < 130.0F && right < 420.0F && top > 0.0F) {
                            ++printed;
                            std::fprintf(stderr,
                                         "SM3DL_UPPER_DRAW corner piece rect=(%.1f,%.1f)-(%.1f,%.1f) vertices=%u "
                                         "program_words=%zu entry=%u tex0=%ux%u depth_test=%d\n",
                                         left, top, right, bottom,
                                         static_cast<unsigned>(dumped.VertexInput.VertexCount), words, entryPoint,
                                         static_cast<unsigned>(dumped.Textures[0].Width),
                                         static_cast<unsigned>(dumped.Textures[0].Height),
                                         static_cast<int>(dumped.Viewport.ZBuffering));
                            for (unsigned row = 0; row < 12U; ++row) {
                                const auto& r = draw.FloatUniforms[rows.FirstRow - 4U + row];
                                std::fprintf(stderr, "    c%u: %.4f %.4f %.4f %.4f\n", rows.FirstRow - 4U + row, r[0],
                                             r[1], r[2], r[3]);
                            }
                        }
                    }
                }
            }
#endif
            // The title's 2D layer has a perspective projection too: its
            // pieces take the scene's upper-screen rule, if it has one.
            const bool layoutPiece =
                movesUpper && CtrSingleScreenIsLayoutProjectionRow(rows.FirstRow) &&
                MoveUpperLayoutDraw(draw, wide, /*isLayoutRow=*/true);
            // CounterCoin's pickup shine (starburst glow + radiating sparkles)
            // is emitted by nw::eft through a dedicated 45-deg perspective
            // camera at row 86 (2-attribute 32x32 billboards, <= 48 vertices)
            // over the native top-left coin icon. Relocate it with the moved
            // coin counter so the sparkle follows the compact 3D World HUD.
            bool coinShinePiece = false;
            constexpr uint16_t kVertexCountRegister = 0x228U;
            if (!layoutPiece && movesUpper && rows.FirstRow == 86U &&
                (mUpperScene == CtrSingleScreenScene::Course || mUpperScene == CtrSingleScreenScene::Pause) &&
                registers[kVertexCountRegister] <= 48U &&
                std::fabs(draw.FloatUniforms[86][1] - 2.4142135F) < 0.02F &&
                EnsureScratchDecoded(draw)) {
                const auto& st = mScratchDecodedState;
                if (st.VertexInput.AttributeCount == 2U && st.Textures[0].Enabled &&
                    st.Textures[0].Width == 32U && st.Textures[0].Height == 32U) {
                    coinShinePiece = MoveUpperLayoutDraw(draw, wide, /*isLayoutRow=*/false);
                }
            }
            // The world map's stored item: a model (744 vertices for the
            // Super Leaf) drawn into the white disc at the top right through
            // a camera of its own, about eight times narrower than the
            // scene's (projection scale 22.9 against 2.75) and 8,000 units
            // away. The disc is a 2D piece that the map's rule halves; the
            // model takes the same rule, or it stays at full size beside the
            // disc (the owner's fifth console run). Only such a narrow camera
            // is measured.
            if (!layoutPiece && !coinShinePiece && !CtrSingleScreenIsLayoutProjectionRow(rows.FirstRow) &&
                (mUpperScene == CtrSingleScreenScene::Map || mUpperScene == CtrSingleScreenScene::MapPause)) {
                constexpr float kNarrowCameraScale = 8.0F;
                const auto& xRow = draw.FloatUniforms[rows.FirstRow];
                const float scale = std::max({std::fabs(xRow[rows.Selector[0]]), std::fabs(xRow[rows.Selector[1]]),
                                              std::fabs(xRow[rows.Selector[2]])});
                if (scale >= kNarrowCameraScale) (void)MoveUpperLayoutDraw(draw, wide, /*isLayoutRow=*/false);
            }
            if (mDropUpperDraw) return;
            const bool inCourseCameraScene =
                mUpperScene == CtrSingleScreenScene::Course ||
                mUpperScene == CtrSingleScreenScene::Pause;
            const bool applyCourseCamera =
                inCourseCameraScene &&
                !CtrSingleScreenIsLayoutProjectionRow(rows.FirstRow) && !coinShinePiece;
            const float camZoom = applyCourseCamera
                                      ? mCourseCameraZoom.load(std::memory_order_relaxed)
                                      : 1.0F;
            const float camPitch = applyCourseCamera
                                       ? mCourseCameraPitch.load(std::memory_order_relaxed)
                                       : 0.0F;
            if (!wide && camZoom == 1.0F && camPitch == 0.0F) return;
            // Stretched over the widened target; the row of the presented
            // horizontal axis (clip y on the rotated screen) shrinks by the
            // same factor, so the scene keeps its proportions and shows more
            // at the sides.
            if (wide) {
                mQueue.SetNextDrawWidescreen(1U, 0.0F);
            }
            // Except quads placed in front of the camera to span the native
            // view from side to side exactly (a fade, a backdrop, the black
            // bars of a cutscene): widened, they would stop short of the
            // sides. They are stretched with the picture instead. So are
            // quads that span it from top to bottom and lie wholly beside
            // it: the wipe curtain the game keeps there (title, file select,
            // map; 6 vertices, y 1.04 to 5.0) would show its edge in the
            // extra width; stretched, it stays outside as on a 3DS. A quad
            // partly in view keeps the widened projection, so it stays
            // aligned with the scene (the last castle has 12-vertex quads of
            // full height beside the view).
            constexpr uint32_t kMaximumScreenQuadVertices = 12U;
            bool fillsView = false;
            if (!coinShinePiece && registers[kVertexCountRegister] <= kMaximumScreenQuadVertices) {
                if (EnsureScratchDecoded(draw)) {
                    const auto& st = mScratchDecodedState;
                    const bool irisActive =
                        mUpperIris.RadiusY > 0.0F ||
                        (mPrevUpperIris.RadiusY > 0.0F && mPrevUpperIris.RadiusY <= 260.0F);
                    if (irisActive && CtrSingleScreenIsLayoutProjectionRow(rows.FirstRow) &&
                        st.Textures[0].Enabled && st.Textures[0].Width == 128U &&
                        st.Textures[0].Height == 128U) {
                        // Keep the 128x128 iris ring center unstretched so it matches
                        // the 24-vertex outer black frame (which always takes 1/mWideFactor)
                        // at every radius without horizontal overlap bars or ovalizing.
                        fillsView = false;
                    } else {
                        const NdcBounds bounds = MeasureNdc(draw, st, true);
                        fillsView = bounds.Known && ((bounds.MinY <= -0.995F && bounds.MaxY >= 0.995F) ||
                                                     (bounds.MinX <= -0.995F && bounds.MaxX >= 0.995F &&
                                                      (bounds.MinY >= 1.0F || bounds.MaxY <= -1.0F)));
                    }
                }
            }
            if (fillsView) {
                if (CtrSingleScreenIsLayoutProjectionRow(rows.FirstRow) &&
                    EnsureScratchDecoded(draw) && SamplesRawCopy(mScratchDecodedState)) {
                    mUpperRawCopySeenThisFrame = true;
                }
                if (wide) ++mWideViewFillingQuads;
            } else {
                bool skipCameraForPostProcess = false;
                if ((camZoom != 1.0F || camPitch != 0.0F) && EnsureScratchDecoded(draw)) {
                    skipCameraForPostProcess = SamplesRawCopy(mScratchDecodedState);
                }
                if ((camZoom == 1.0F && camPitch == 0.0F) || skipCameraForPostProcess) {
                    if (wide) {
                        mQueue.ScaleNextDrawVertexUniformRow(static_cast<uint8_t>(rows.FirstRow + 1U),
                                                             1.0F / mWideFactor);
                    }
                } else {
                    mQueue.TransformNextDrawProjectionRows(rows.FirstRow, camZoom, camPitch,
                                                           camZoom / mWideFactor);
                }
            }
            if (wide) ++mWidePerspectiveDraws;
            return;
        }
    } else if (wide) {
        ++mWideUnknownProgramDraws;
    }
    // A 2D draw (or a program whose projection was not found): measured.
    UpperPlaced placed;
    if (!EnsureScratchDecoded(draw)) {
        if (wide) mQueue.SetNextDrawWidescreen(2U, 0.0F);
        return;
    }
    const Sm3dlPicaDecodedDrawState& state = mScratchDecodedState;
    placed.VertexCount = state.VertexInput.VertexCount;
    mUpperFlatCandidate = true;
    bool placedPerspective = false;
    if (SamplesRawCopy(state)) {
        // A captured frame (screen wipe): the copy holds the whole widened
        // picture (already carrying any hoisted pause scrim baked into it).
        placed.Placement.Stretch = true;
        mUpperRawCopySeenThisFrame = true;
    } else {
        const NdcBounds bounds = MeasureNdc(draw, state);
        placed.Known = bounds.Known;
        placedPerspective = bounds.Perspective;
        if (bounds.FarOutside && FarSamplingEnabled()) {
            // Not seen in any picture: its flat rows are not tracked.
            mUpperFlatCandidate = false;
            ++mFlatFarSkipped;
        }
        if (bounds.Known) {
            placed.Left = (1.0F - bounds.MaxY) * kCtrUpperTargetHalfHeight;
            placed.Right = (1.0F - bounds.MinY) * kCtrUpperTargetHalfHeight;
            placed.Top = (1.0F - bounds.MaxX) * kCtrTargetHalfWidth;
            placed.Bottom = (1.0F - bounds.MinX) * kCtrTargetHalfWidth;
        }
        // Perspective through a program whose projection rows were not
        // found: stretched with the scene (6.7% wider at 16:9) rather than
        // cut at the native picture's sides.
        if (bounds.Perspective || !bounds.Known) {
            // Also what could not be measured: stretched 6.7% is less wrong
            // than a full-screen layer that stops at the native picture.
            placed.Placement.Stretch = true;
        } else {
            placed.Placement = PlaceCtrWidescreenElement(placed.Known, placed.Left, placed.Right);
            // Sides only in a level, where the upper screen's own 2D pieces
            // are the HUD (coins, timer). Elsewhere a title, a panel or a
            // line of text may be several draws that must stay together.
            if (mScene != CtrSingleScreenScene::Course && mScene != CtrSingleScreenScene::Pause) {
                placed.Placement.Shift = 0.0F;
            }
        }
    }
    if (placed.Known &&
        IsCtrUpperScreenCutsceneFrame(CtrLowerScreenRect{placed.Left, placed.Top, placed.Right, placed.Bottom},
                                      placed.VertexCount)) {
        mCutsceneBarsThisFrame = true;
    }
    if (placed.Known && mUpperScene == CtrSingleScreenScene::Course &&
        IsCtrUpperScreenScopeOverlay(CtrLowerScreenRect{placed.Left, placed.Top, placed.Right, placed.Bottom},
                                     state.Textures[0].Width, state.Textures[0].Height,
                                     state.Textures[0].Enabled)) {
        mScopeOverlayThisFrame = true;
    }
    if (placed.Known && !placedPerspective) {
        const CtrLowerScreenRect upperRect{placed.Left, placed.Top, placed.Right, placed.Bottom};
        NoteUpperIris(draw, state, upperRect);
        NoteUpperCurtain(state, upperRect);
        // Pin WinWipeRingC (128x128 iris ring center) to WidePlacement = 1,
        // Shift = 0 so off-center shrinking irises never flip WideCanvasShift
        // 0 -> +/-1 or separate from WinWipeRingLT mid-wipe.
        const bool irisActive =
            mUpperIris.RadiusY > 0.0F ||
            (mPrevUpperIris.RadiusY > 0.0F && mPrevUpperIris.RadiusY <= 260.0F);
        if (irisActive && state.Textures[0].Enabled &&
            state.Textures[0].Width == 128U && state.Textures[0].Height == 128U &&
            placed.VertexCount <= 12U) {
            const float w = placed.Right - placed.Left;
            const float h = placed.Bottom - placed.Top;
            if (w > 0.0F && h > 0.0F &&
                std::fabs(w - h) <= std::max(4.0F, 0.1F * std::max(w, h))) {
                placed.Placement.Stretch = true;
                placed.Placement.Shift = 0.0F;
            }
        }
    }
    // A scene's rule for pieces of the upper screen's 2D layer.
    if ((mUpperScene == CtrSingleScreenScene::Pause || mUpperScene == CtrSingleScreenScene::MapPause ||
         mScene == CtrSingleScreenScene::Window || mPauseScrimHoldFrames > 0U) &&
        placed.Known && !placed.Placement.Stretch) {
        EmitPauseScrimBeforeUpper2d(state);
    }
    const bool coveredByWindow =
        (mScene == CtrSingleScreenScene::Window || mScene == CtrSingleScreenScene::Dialog);
    const bool hideUpperHud = HideHud() && !coveredByWindow;
    const bool checkStretchedMapStrip = hideUpperHud && mUpperScene == CtrSingleScreenScene::Map;
    if (movesUpper && placed.Known && (!placed.Placement.Stretch || checkStretchedMapStrip)) {
        const bool scopeActive = mScopeOverlayThisFrame || mLastScopeOverlay.load(std::memory_order_relaxed);
        const bool effectiveScopeActive =
            scopeActive && !(mUpperScene == CtrSingleScreenScene::Course && !coveredByWindow &&
                             UpperScopeHudHideProgress() > 0.001F);
        const float hudScale = HudScale();
        const CtrLowerScreenRect upper{placed.Left, placed.Top, placed.Right, placed.Bottom};
        auto placement = PlaceCtrUpperScreenElement(
            mUpperScene, upper, state.Textures[0].Width, state.Textures[0].Height, coveredByWindow,
            effectiveScopeActive, mResultTransitionFromCourse, hudScale, hideUpperHud, placed.VertexCount);
        RefineUpperPlacement(state, upper, hideUpperHud, hudScale, placed.Placement.Stretch, placement);
        if (placement.Hidden) {
            mDropUpperDraw = true;
            return;
        }
        if (!placed.Placement.Stretch && placement.Moves) {
            CtrHudViewportLinear hudLinear{};
            if (mUpperScene == CtrSingleScreenScene::Course || mUpperScene == CtrSingleScreenScene::Pause ||
                mUpperScene == CtrSingleScreenScene::Map || mUpperScene == CtrSingleScreenScene::MapPause ||
                (mUpperScene == CtrSingleScreenScene::Unknown && mResultTransitionFromCourse)) {
                auto p1 = PlaceCtrUpperScreenElement(mUpperScene, upper, state.Textures[0].Width,
                                                     state.Textures[0].Height, coveredByWindow, effectiveScopeActive,
                                                     mResultTransitionFromCourse, 1.0F, false, placed.VertexCount);
                auto p0 = PlaceCtrUpperScreenElement(mUpperScene, upper, state.Textures[0].Width,
                                                     state.Textures[0].Height, coveredByWindow, effectiveScopeActive,
                                                     mResultTransitionFromCourse, 0.75F, false, placed.VertexCount);
                RefineUpperPlacement(state, upper, false, 1.0F, false, p1, false);
                RefineUpperPlacement(state, upper, false, 0.75F, false, p0, false);
                if (p1.Moves && p0.Moves) {
                    const bool hideable =
                        (mUpperScene == CtrSingleScreenScene::Course || mUpperScene == CtrSingleScreenScene::Map) &&
                        !coveredByWindow;
                    hudLinear = BuildHudViewportLinear(FloatUpperViewportFor(p1, 1.0F), FloatUpperViewportFor(p0, 1.0F),
                                                       hideable);
                }
            }
            SetUpperViewport(state.Viewport, CtrUpperScreenViewportFor(placement), &hudLinear);
            if (placement.WideSide != 0.0F) placed.Placement.Shift = placement.WideSide;
            placed.Moved = true;
        }
    }
    if (wide) {
        if (placed.Placement.Stretch) mQueue.SetNextDrawWidescreen(1U, 0.0F);
        // Presented left is the end of the target's Y axis.
        else mQueue.SetNextDrawWidescreen(2U, -placed.Placement.Shift);
    }
    if (mDebug && mUpperPlaced.size() < 256U) mUpperPlaced.push_back(placed);
}

// compose false: the frame is still being learned; the draw is measured for
// the scene and forwarded as it is.
template <typename SubmitFn>
bool CtrSingleScreenComposer::HandleLowerDraw(const DrawView& draw, bool compose, SubmitFn&& submit,
                                              std::string* error) {
    if (!EnsureScratchDecoded(draw)) {
        if (SamplesWithheldRawCopy(draw.Registers) && !FlushWithheldRawCopies(error)) return false;
        return submit(error);
    }
    const Sm3dlPicaDecodedDrawState& state = mScratchDecodedState;
    auto element = Measure(draw, state);
    // NW4C layout text draws place their foreground tint in TEV stage 3
    // (0x00DB: e.g. 0xFF140A00 unlocked, 0xFF000000 selected, 0xFFC8C8C8
    // locked on CourseSelectWorld) and their outline tint in TEV stage 4
    // (0x00F3: 0x00FFFFFF).
    constexpr uint32_t kTevTextForegroundConstantRegister = 0x00DBU;
    constexpr uint32_t kTevTextOutlineConstantRegister = 0x00F3U;
    element.TevStage0Constant = draw.Registers[kTevTextForegroundConstantRegister];
    element.TevStage1Constant = draw.Registers[kTevTextOutlineConstantRegister];
    mLowerViewportCornerX = state.Viewport.CornerX;
    mLowerViewportCornerY = state.Viewport.CornerY;
    // What the pass has drawn so far (kept as running facts: a menu has 80
    // elements, and each used to scan all earlier ones).
    element.Layer = static_cast<uint8_t>(std::min<uint32_t>(element.Layer + mPassBackdrops, 255U));
    element.AfterDimOverlay = mPassDimOverlay;
    element.InWindow = mPassWindowPiece;
    element.AfterFrameCapture = mPassFrameCapture;
    const bool backdrop = IsCtrLowerScreenBackdrop(element);
    if (backdrop) ++mPassBackdrops;
    if (IsCtrLowerScreenDimOverlay(element)) mPassDimOverlay = true;
    if (IsCtrLowerScreenFrameCapture(element)) mPassFrameCapture = true;
    if (IsCtrLowerScreenWindowPiece(element)) {
        element.InWindow = true;
        mPassWindowPiece = true;
    }
    if (backdrop) {
        element.Layer = static_cast<uint8_t>(std::min<uint32_t>(element.Layer + 1U, 255U));
        if (const auto color = MeasureVertexColor(draw, state)) {
            element.Color = *color;
            element.ColorKnown = true;
        }
    }
    mElements.push_back(element);
    if (!compose) {
        if (SamplesWithheldRawCopy(draw.Registers) && !FlushWithheldRawCopies(error)) return false;
        mQueue.SetNextDrawDecodedState(&state);
        return submit(error);
    }

    if (mScene == CtrSingleScreenScene::Course && !mStarMedalPolledThisPass) {
        mStarMedalPolledThisPass = true;
        mStarMedalPassNow = std::chrono::steady_clock::now();
        PollStarMedalPulseEvents(mStarMedalPassNow);
    }

    const bool isDarkScrimBackdrop =
        backdrop && mPassBackdrops >= 2U &&
        !IsCtrLowerScreenWindowPiece(element) &&
        !IsCtrLowerScreenFrameCapture(element);
    if ((mScene == CtrSingleScreenScene::Course || mScene == CtrSingleScreenScene::Pause ||
         mScene == CtrSingleScreenScene::Map || mScene == CtrSingleScreenScene::MapPause ||
         mScene == CtrSingleScreenScene::Window || mScene == CtrSingleScreenScene::Dialog) &&
        isDarkScrimBackdrop) {
        const float alpha = element.ColorKnown ? std::clamp(element.Color[3], 0.0F, 1.0F) : 1.0F;
        mPauseScrimAlphaThisFrame =
            1.0F - (1.0F - mPauseScrimAlphaThisFrame) * (1.0F - alpha);
        if (!mCachedPauseScrimPacket.has_value()) {
            Sm3dlPicaDrawPacket packet{};
            packet.Registers = draw.Registers;
            packet.VertexShader = draw.VertexShader;
            packet.VertexShader.FloatUniforms = draw.FloatUniforms;
            packet.DefaultAttributes = draw.DefaultAttributes;
            packet.Indexed = draw.Indexed;
            mCachedPauseScrimPacket = std::move(packet);
            mCachedPauseScrimState = state;
        }
    }

    const float hudScale = HudScale();
    const auto* rule = FindCtrSingleScreenRegionRule(mScene, element);
    auto placement = PlaceCtrLowerScreenElement(
        mScene, element, mCourseTimerHidden.load(std::memory_order_relaxed), hudScale);
    if ((mScene == CtrSingleScreenScene::Course || mScene == CtrSingleScreenScene::Pause ||
         mScene == CtrSingleScreenScene::TitleMenu) &&
        rule != nullptr && rule->Name == "lives" && !placement.Hidden && element.BoundsKnown) {
        if (element.Bounds.Left >= 192.0F && element.Bounds.Left <= 315.0F) {
            mCourseLivesMinLeftThisFrame = std::min(mCourseLivesMinLeftThisFrame, element.Bounds.Left);
        }
        placement.AnchorX = mCourseLivesAnchorX;
    }
    if (mScene == CtrSingleScreenScene::Map && rule != nullptr && !placement.Hidden && element.BoundsKnown) {
        // A world chosen with L and R and not tapped yet: the arrow and the
        // selected tab's light square (a 40 x 40 piece at the top) move by
        // whole tabs to it, so the choice shows before the world changes.
        // Measure the element's own drawn tab column instead of the previous
        // frame's selected tab so the switch frame never overshoots into an
        // adjacent tab or over the [L] button.
        const int preview = mMapTabPreview.load(std::memory_order_relaxed);
        if (preview >= 0) {
            constexpr float kTab = 40.0F;
            constexpr float kSlack = 4.0F;
            const auto& bounds = element.Bounds;
            const bool pointer = rule->Name == "map_tab_pointer";
            const bool selectedSquare = rule->Name == "map_tabs" && std::fabs(bounds.Width() - kTab) <= kSlack &&
                                        std::fabs(bounds.Height() - kTab) <= kSlack && std::fabs(bounds.Top) <= kSlack;
            if (pointer || selectedSquare) {
                const int drawnTab = std::clamp(static_cast<int>(bounds.CenterX() / kTab), 0, 7);
                if (preview != drawnTab) {
                    placement.TargetX += static_cast<float>(preview - drawnTab) * kTab * placement.Scale;
                }
            }
        }
    }
    const bool frameCapture = CtrSingleScreenFadeCapture() && IsCtrLowerScreenFrameCapture(element);
    if (mMapFadeArmed && CtrSingleScreenFadeCapture() && MapFadeEnabled() && !HideHud()) {
        // The world map's fade at a world change (see mMapFadePatches).
        if (frameCapture && mElements.size() == 1U) {
            mMapFadeThisFrame = true;
            return DrawMapFadePatches(draw, state, placement, true, submit, error);
        }
        if (mMapFadeThisFrame) {
            // Only the world change's own layer. The Mario/Luigi switch
            // draws the copy and then a black 8x8 layer while the upper
            // screen closes a circle: patches under that layer stood as
            // bright rectangles in the dark picture.
            if (element.AfterFrameCapture && IsMapFadeLayer(element)) {
                mMapFadeAlpha = std::clamp(element.Color[3], 0.0F, 1.0F);
                if (mMapFadeAlpha <= 0.001F) {
                    ++mStats.HiddenDraws;
                    return true;
                }
                return DrawMapFadePatches(draw, state, placement, false, submit, error);
            }
            mMapFadeOtherPiece = true;
            if (mDebug) {
                std::fprintf(stderr, "SM3DL_MAP_FADE other piece: after_capture=%d color_known=%d layer=%d tex=%ux%u\n",
                             element.AfterFrameCapture ? 1 : 0, element.ColorKnown ? 1 : 0,
                             IsCtrLowerScreenFadeLayer(element) ? 1 : 0, static_cast<unsigned>(element.TextureWidth),
                             static_cast<unsigned>(element.TextureHeight));
            }
        }
    }
    if (CtrSingleScreenFadeCapture()) {
        // Only the white fade after a file is chosen: the level-entry card
        // (yellow WipeCurtainD) and death screen (black WipeFadeBlackD) draw a
        // frame copy first as well, and placed over the picture they cover the
        // upper card's text (StageStartInfo / CounterMarioInfo).
        if (mScene == CtrSingleScreenScene::FileSelect || mScene == CtrSingleScreenScene::Dialog) {
            if (frameCapture) mFileSelectFade = true;
        } else if (mScene != CtrSingleScreenScene::Unknown) {
            mFileSelectFade = false;
        }
        if (mFileSelectFade && element.AfterFrameCapture && element.ColorKnown) {
            const bool whiteFade =
                element.Color[0] > 0.95F && element.Color[1] > 0.95F && element.Color[2] > 0.95F;
            if (!whiteFade) {
                mFileSelectFade = false;
            }
        }
        if (!mFileSelectFade && (frameCapture || element.AfterFrameCapture)) placement.Hidden = true;
    }
    // Fades of the lower screen: a white or black layer over the whole lower
    // screen, drawn after the pieces (the title after A: alpha 0 to 1 in five
    // frames; a level's start: 1 while the level card shows, then 1 to 0 in
    // eight frames). The layer stays hidden, as every backdrop; the pieces
    // placed before it take its alpha in the next frame (they are drawn
    // first). Without it "Press A" stayed opaque on the white picture after A
    // for about 0.3 s and the level's status pieces lay over the level card.
    // Measured also while the pieces are hidden (the scene is still being
    // learned: at a level's start the first frames are "unknown" with the
    // layer already at 1, and the first "course" frame would draw the pieces
    // at full strength for one picture).
    if (placement.Hidden && mPieceThisFrame && IsCtrLowerScreenFadeLayer(element)) {
        const float alpha = std::clamp(element.Color[3], 0.0F, 1.0F);
        // Ignore inactive (alpha 0) layers when a stronger fade layer was
        // already seen in this pass (FileSelect keeps an alpha-0 8x8 layer
        // before its back button and cursor brackets).
        if (alpha > 0.001F && alpha >= mLowerFadeMeasured) {
            mLowerFadeMeasured = alpha;
            mLowerFadeMeasuredIndex = mElements.size() - 1U;
            mLowerFadeMeasuredAtEnd = true;
            mLowerFadeMeasuredWhite = element.Color[0] > 0.98F && element.Color[1] > 0.98F && element.Color[2] > 0.98F;
        }
    } else if (placement.Hidden && mPieceThisFrame && !mMapFadeThisFrame && IsMapFadeLayer(element) &&
               element.Color[3] > 0.01F) {
        mMapRevealLayerMeasured = true;
    }
    if (!IsCtrLowerScreenBackdrop(element)) {
        mPieceThisFrame = true;
        if (mLowerFadeMeasured > 0.001F) mLowerFadeMeasuredAtEnd = false;
    }
    if (!element.BoundsKnown) ++mStats.UnknownBoundsDraws;
    if (mCutsceneBarsThisFrame && CtrSingleScreenSceneHidesUnderCutsceneBars(mScene)) placement.Hidden = true;
    const float scopeProgress = EffectiveScopeHudHideProgress();
    float scopeSlideDeltaY = 0.0F;
    if (mScene == CtrSingleScreenScene::Course && scopeProgress > 0.001F && !placement.Hidden) {
        if (scopeProgress >= 0.99F) {
            placement.Hidden = true;
        } else {
            const float ease = ScopeHudSlideEaseFor(scopeProgress);
            if (rule != nullptr && rule->Name == "reserve_item") {
                scopeSlideDeltaY = kScopeReserveSlideY * ease;
            } else if (placement.TargetY < kCtrUpperScreenHeight * 0.5F) {
                const float slideUp =
                    placement.TargetY > 28.0F ? kScopeTopRow2SlideY : kScopeTopRow1SlideY;
                scopeSlideDeltaY = -slideUp * ease;
            } else {
                scopeSlideDeltaY = kScopeReserveSlideY * ease;
            }
            placement.TargetY += scopeSlideDeltaY;
        }
    }
    if (mMapBottomNoticeThisFrame &&
        (mScene == CtrSingleScreenScene::Map || mScene == CtrSingleScreenScene::MapPause) &&
        rule != nullptr && (rule->Name == "map_tabs" || rule->Name == "map_tab_pointer")) {
        placement.Hidden = true;
    }
    const bool mapHudWaiting =
        mScene == CtrSingleScreenScene::Map &&
        (!mMapTabsVisibleLastFrame || (mMapUpperHudEverSeen && !mMapUpperHudSeenThisFrame));
    if (mapHudWaiting) placement.Hidden = true;
    if (HideHud() && (mScene == CtrSingleScreenScene::Course || mScene == CtrSingleScreenScene::Map)) {
        placement.Hidden = true;
    }
    if (((mScene == CtrSingleScreenScene::FileSelect &&
          mSuppressFileSelectCursor.load(std::memory_order_relaxed)) ||
         mScene == CtrSingleScreenScene::FileInfo) &&
        IsCtrFileSelectCursorBracket(element)) {
        placement.Hidden = true;
    }
    if (placement.Hidden) {
        ++mStats.HiddenDraws;
        return true;
    }
    if ((mUpperIris.RadiusY > 0.0F || (mUpperCurtain.Active && mScene == CtrSingleScreenScene::Course)) &&
        element.BoundsKnown && !placement.WideStretch) {
        // Outside the upper screen's circle or behind a fullscreen level-card
        // curtain: test multi-glyph HUD counters (lives, star medals) at a
        // shared group centre so individual digits do not linger behind.
        const auto upper = CtrLowerToUpper(CtrSingleScreenViewportFor(placement), element.Bounds);
        const float wideFactor = std::max(mWideFactor, 1.0F);
        const float shift = (wideFactor - 1.0F) * kCtrUpperScreenWidth * 0.5F * (1.0F + placement.WideSide);
        float testX = upper.CenterX() + shift;
        float testY = upper.CenterY();
        if (rule != nullptr && rule->Name == "lives") {
            testX = placement.TargetX + 20.0F * hudScale + shift;
            testY = placement.TargetY;
        } else if (rule != nullptr && rule->Name == "star_medals") {
            testX = placement.TargetX - 22.0F * hudScale + shift;
            testY = placement.TargetY;
        }
        if (OutsideUpperIris(testX, testY) ||
            (mScene == CtrSingleScreenScene::Course && CoveredByUpperCurtain(testX))) {
            ++mStats.HiddenDraws;
            return true;
        }
    }
    std::optional<UniformComponents> fadeComponents;
    const float fade = LowerFadeFor(element, frameCapture);
    // Under a layer that covers the screen the piece is left out (no search:
    // a level card keeps the layer at 1 for about 2.7 s).
    if (fade > 0.99F) {
        ++mStats.HiddenDraws;
        return true;
    }
    if (fade > 0.001F) {
        fadeComponents = AlphaColorComponents(draw, state);
        // A piece whose alpha cannot be scaled (the item ring: its texture
        // gives the alpha, or cursor corner brackets with fixed vertex alpha)
        // stays hidden until the fade passes its cutoff. Course's Reserve Item
        // uses a 0.50 cutoff so it does not pop out early during flagpole fade.
        const float nonScalableFadeCutoff =
            (mScene == CtrSingleScreenScene::Course && rule != nullptr && rule->Name == "reserve_item")
                ? 0.50F
                : 0.15F;
        if (!fadeComponents && fade > nonScalableFadeCutoff) {
            ++mStats.HiddenDraws;
            return true;
        }
    }
    if (SamplesWithheldRawCopy(draw.Registers) && !FlushWithheldRawCopies(error)) return false;
    const auto placed = CtrSingleScreenViewportFor(placement);
    Sm3dlPicaViewportState viewport = state.Viewport;
    viewport.HalfWidth = placed.HalfWidth;
    viewport.HalfHeight = placed.HalfHeight;
    viewport.CornerX = placed.CornerX;
    viewport.CornerY = placed.CornerY;
    if (frameCapture) {
        // The copy's quad reaches lower x -80 to 400: clip y -1.5 to 1.5 of
        // the lower viewport, which the GPU would cut at 1. Its clip y row
        // is scaled by 2/3 and the viewport made 1.5 times as wide about the
        // same centre: the same placement, nothing cut, so the copy covers
        // the whole upper picture.
        uint8_t clipYRow = 0;
        if (FindLowerClipYRow(draw, clipYRow)) {
            constexpr float kWiden = 1.5F;
            mQueue.ScaleNextDrawVertexUniformRow(clipYRow, 1.0F / kWiden);
            viewport.CornerY = static_cast<int16_t>(
                std::lround(static_cast<float>(placed.CornerY) - (kWiden - 1.0F) * placed.HalfHeight));
            viewport.HalfHeight = placed.HalfHeight * kWiden;
        }
    }
    CtrHudViewportLinear hudTagLinear{};
    if (!frameCapture && rule != nullptr &&
        (mScene == CtrSingleScreenScene::Course || mScene == CtrSingleScreenScene::Pause ||
         mScene == CtrSingleScreenScene::TitleMenu || mScene == CtrSingleScreenScene::Map ||
         mScene == CtrSingleScreenScene::MapPause)) {
        const bool timerHidden = mCourseTimerHidden.load(std::memory_order_relaxed);
        const auto makeRefPlacement = [&](float refScale) noexcept {
            auto ref = ScaleCtrSingleScreenRegionPlacement(mScene, *rule, timerHidden, refScale);
            if ((mScene == CtrSingleScreenScene::Course || mScene == CtrSingleScreenScene::Pause ||
                 mScene == CtrSingleScreenScene::TitleMenu) &&
                rule->Name == "lives" && !ref.Hidden && element.BoundsKnown) {
                ref.AnchorX = mCourseLivesAnchorX;
            }
            if (mScene == CtrSingleScreenScene::Map && !ref.Hidden && element.BoundsKnown) {
                const int preview = mMapTabPreview.load(std::memory_order_relaxed);
                if (preview >= 0) {
                    constexpr float kTab = 40.0F;
                    constexpr float kSlack = 4.0F;
                    const auto& bounds = element.Bounds;
                    const bool pointer = rule->Name == "map_tab_pointer";
                    const bool selectedSquare =
                        rule->Name == "map_tabs" && std::fabs(bounds.Width() - kTab) <= kSlack &&
                        std::fabs(bounds.Height() - kTab) <= kSlack && std::fabs(bounds.Top) <= kSlack;
                    if (pointer || selectedSquare) {
                        const int drawnTab = std::clamp(static_cast<int>(bounds.CenterX() / kTab), 0, 7);
                        if (preview != drawnTab) {
                            ref.TargetX += static_cast<float>(preview - drawnTab) * kTab * ref.Scale;
                        }
                    }
                }
            }
            ref.TargetY += scopeSlideDeltaY;
            return ref;
        };
        const auto p1 = makeRefPlacement(1.0F);
        const auto p0 = makeRefPlacement(0.75F);
        if (!p1.Hidden && !p0.Hidden) {
            const float maxScale =
                ((mScene == CtrSingleScreenScene::Map || mScene == CtrSingleScreenScene::MapPause) &&
                 (rule->Name == "map_tabs" || rule->Name == "map_tab_pointer"))
                    ? (0.50F / 0.45F)
                    : kCtrHudMaxScale;
            const bool hideable =
                mScene == CtrSingleScreenScene::Course || mScene == CtrSingleScreenScene::Map;
            hudTagLinear = BuildHudViewportLinear(FloatLowerViewportFor(p1), FloatLowerViewportFor(p0),
                                                  hideable, maxScale);
        }
    }
    if (mScene == CtrSingleScreenScene::Course && !frameCapture &&
        rule != nullptr && rule->Name == "star_medals" && element.BoundsKnown) {
        const CtrStarMedalSlots slots = ComputeCtrStarMedalSlots(element.Bounds.Width());
        bool anySlotActive = false;
        std::array<float, 3> slotScale{1.0F, 1.0F, 1.0F};
        for (uint8_t s = 0U; s < slots.Count; ++s) {
            if (mStarMedalPulseActive[s]) {
                const float elapsedMs =
                    std::chrono::duration<float, std::milli>(mStarMedalPassNow - mStarMedalPulseStart[s]).count();
                slotScale[s] = ComputeStarMedalPulseScale(elapsedMs);
                anySlotActive = true;
            }
        }
        uint8_t firstRow = 0U;
        if (anySlotActive && FindLowerProjectionFirstRow(draw, firstRow)) {
            float presentedShift = 0.0F;
            if (mWideFactor > 1.0F && !placement.WideStretch) {
                presentedShift = placement.WideSide * (mWideFactor - 1.0F) * kCtrUpperScreenWidth * 0.5F;
            }
            const float baseTop = element.Bounds.Top - 2.0F;
            const float baseBottom = element.Bounds.Bottom + 2.0F;
            // Map lower-screen clip bounds directly through the moved upper-screen
            // viewport and clamp only at the upper-screen target edges (0..239 x 0..399),
            // never at lower-screen y=0: when a medal pulses upward past lower y=0,
            // it still sits ~20 px below the top of the upper screen and stays unclipped.
            const auto toMovedTargetClip = [&](float clipL, float clipT, float clipR, float clipB) noexcept {
                Sm3dlPicaScissorState moved{};
                if (!(viewport.HalfWidth > 0.0F) || !(viewport.HalfHeight > 0.0F)) {
                    return moved;
                }
                const float scaleX = viewport.HalfWidth / kCtrTargetHalfWidth;
                const float scaleY = viewport.HalfHeight / kCtrLowerTargetHalfHeight;
                const float left = static_cast<float>(viewport.CornerX) + (kCtrLowerScreenHeight - clipB) * scaleX;
                const float right = static_cast<float>(viewport.CornerX) + (kCtrLowerScreenHeight - clipT) * scaleX;
                const float top = static_cast<float>(viewport.CornerY) + (kCtrLowerScreenWidth - clipR) * scaleY;
                const float bottom = static_cast<float>(viewport.CornerY) + (kCtrLowerScreenWidth - clipL) * scaleY;
                constexpr float kMaxX = kCtrUpperScreenHeight - 1.0F;
                constexpr float kMaxY = kCtrUpperScreenWidth - 1.0F;
                if (right <= 0.0F || bottom <= 0.0F ||
                    left >= kCtrUpperScreenHeight || top >= kCtrUpperScreenWidth) {
                    return moved;
                }
                const float x1 = std::clamp(std::floor(left), 0.0F, kMaxX);
                const float x2 = std::clamp(std::ceil(right) - 1.0F, 0.0F, kMaxX);
                const float y1 = std::clamp(std::floor(top), 0.0F, kMaxY);
                const float y2 = std::clamp(std::ceil(bottom) - 1.0F, 0.0F, kMaxY);
                if (x2 < x1 || y2 < y1) {
                    return moved;
                }
                moved.Mode = Sm3dlPicaScissorMode::Include;
                moved.X1 = static_cast<uint16_t>(x1);
                moved.X2 = static_cast<uint16_t>(x2);
                moved.Y1 = static_cast<uint16_t>(y1);
                moved.Y2 = static_cast<uint16_t>(y2);
                return moved;
            };
            const auto emitSlot = [&](uint8_t s, bool pulsing) -> bool {
                const auto& slot = slots.Slots[s];
                const float p = pulsing ? slotScale[s] : 1.0F;
                const float mx = slot.CenterX;
                const float my = slot.CenterY;
                const float clipL = pulsing ? (mx + (slot.ClipLeft - mx) * p) : slot.ClipLeft;
                const float clipR = pulsing ? (mx + (slot.ClipRight - mx) * p) : slot.ClipRight;
                const float clipT = pulsing ? (my + (baseTop - my) * p) : baseTop;
                const float clipB = pulsing ? (my + (baseBottom - my) * p) : baseBottom;
                const Sm3dlPicaScissorState movedClip = toMovedTargetClip(clipL, clipT, clipR, clipB);
                if (movedClip.Mode != Sm3dlPicaScissorMode::Include) {
                    return true;
                }
                mQueue.SetNextDrawViewport(viewport);
                if (hudTagLinear.Active) {
                    StageHudViewportTag(viewport, hudTagLinear);
                }
                if (mWideFactor > 1.0F) {
                    if (placement.WideStretch) {
                        mQueue.SetNextDrawWidescreen(1U, 0.0F);
                    } else {
                        mQueue.SetNextDrawWidescreen(2U, -placement.WideSide);
                    }
                }
                NoteFlatRows(draw, state);
                if (fadeComponents) {
                    mQueue.ScaleNextDrawVertexUniformComponents(*fadeComponents, 1.0F - fade);
                }
                if (pulsing) {
                    const float ndcX = 1.0F - my / kCtrTargetHalfWidth;
                    const float ndcY = 1.0F - mx / kCtrLowerTargetHalfHeight;
                    mQueue.TransformNextDrawProjectionRows(
                        firstRow, p, (1.0F - p) * ndcX, p, (1.0F - p) * ndcY);
                }
                mQueue.SetNextDrawTargetClip(movedClip);
                mQueue.SetNextDrawDecodedState(&state);
                if (!submit(error)) return false;
                ++mStats.RelocatedDraws;
                return true;
            };
            // Emit non-pulsing slots first, then pulsing slot(s) last so an
            // enlarged pulsing medal renders cleanly over adjacent medals.
            for (uint8_t s = 0U; s < slots.Count; ++s) {
                if (!mStarMedalPulseActive[s] && !emitSlot(s, false)) return false;
            }
            for (uint8_t s = 0U; s < slots.Count; ++s) {
                if (mStarMedalPulseActive[s] && !emitSlot(s, true)) return false;
            }
            mPlaced.push_back({element.Bounds, placed, rule->Name, presentedShift});
            return true;
        }
    }
    mQueue.SetNextDrawViewport(viewport);
    if (hudTagLinear.Active) {
        StageHudViewportTag(viewport, hudTagLinear);
    }
    if (element.BoundsKnown) {
        // The element's bounds in the lower pass's framebuffer (240 x 320:
        // a lower pixel (px, py) is target pixel (240 - py, 320 - px)),
        // grown by two pixels, for the tight clip.
        constexpr float kMargin = 2.0F;
        const auto pixel = [](float value, float limit) {
            return static_cast<uint16_t>(std::clamp(value, 0.0F, limit));
        };
        Sm3dlPicaScissorState clip;
        clip.Mode = Sm3dlPicaScissorMode::Include;
        clip.X1 = pixel(std::floor(kCtrLowerScreenHeight - element.Bounds.Bottom - kMargin), kCtrLowerScreenHeight - 1.0F);
        clip.X2 = pixel(std::ceil(kCtrLowerScreenHeight - element.Bounds.Top + kMargin), kCtrLowerScreenHeight - 1.0F);
        clip.Y1 = pixel(std::floor(kCtrLowerScreenWidth - element.Bounds.Right - kMargin), kCtrLowerScreenWidth - 1.0F);
        clip.Y2 = pixel(std::ceil(kCtrLowerScreenWidth - element.Bounds.Left + kMargin), kCtrLowerScreenWidth - 1.0F);
        mQueue.SetNextDrawSourceClip(clip);
    }
    float presentedShift = 0.0F;
    if (mWideFactor > 1.0F) {
        // The element's rule names its side (a menu's pieces stay together
        // in the middle). Presented left is the end of the target's Y axis.
        if (placement.WideStretch) {
            mQueue.SetNextDrawWidescreen(1U, 0.0F);
        } else {
            mQueue.SetNextDrawWidescreen(2U, -placement.WideSide);
            presentedShift = placement.WideSide * (mWideFactor - 1.0F) * kCtrUpperScreenWidth * 0.5F;
        }
    }
    NoteFlatRows(draw, state);
    if (fadeComponents) mQueue.ScaleNextDrawVertexUniformComponents(*fadeComponents, 1.0F - fade);
    mQueue.SetNextDrawDecodedState(&state);
    if (!submit(error)) return false;
    mPlaced.push_back(
        {element.Bounds, placed, rule != nullptr ? rule->Name : std::string_view{}, presentedShift});
    ++mStats.RelocatedDraws;
    return true;
}

// One submit of the draw per patch: the copy (placed pixel for pixel over the
// picture, as the file select's fade places it) or the white layer after it
// (over the whole picture), cut to the patch.
template <typename SubmitFn>
bool CtrSingleScreenComposer::DrawMapFadePatches(const DrawView& draw, const Sm3dlPicaDecodedDrawState& state,
                                                 const CtrSingleScreenPlacement& placement, bool copy,
                                                 SubmitFn&& submit, std::string* error) {
    if (SamplesWithheldRawCopy(draw.Registers) && !FlushWithheldRawCopies(error)) return false;
    const auto placed = CtrSingleScreenViewportFor(placement);
    const float wide = std::max(mWideFactor, 1.0F);
    uint8_t clipYRow = 0;
    const bool widen = copy && FindLowerClipYRow(draw, clipYRow);
    if (copy && !widen && mDebug) {
        // The copy is then cut at the lower viewport: the world list's patch
        // (from x 6) would stay empty (cloud review B08, item 2).
        std::fprintf(stderr, "SM3DL_MAP_FADE copy without its clip row frame=%llu\n",
                     static_cast<unsigned long long>(mStats.Frames));
    }
    for (const auto& patch : mMapFadePatches) {
        Sm3dlPicaViewportState viewport = state.Viewport;
        if (copy) {
            viewport.HalfWidth = placed.HalfWidth;
            viewport.HalfHeight = placed.HalfHeight;
            viewport.CornerX = placed.CornerX;
            viewport.CornerY = placed.CornerY;
        } else {
            // The layer: the lower screen stretched over the whole upper
            // picture (320 to 400 across, 240 to 240 down), so its gradient
            // is at the same height as the upper screen's own.
            viewport.HalfWidth = kCtrTargetHalfWidth;
            viewport.HalfHeight = kCtrUpperTargetHalfHeight;
            viewport.CornerX = 0;
            viewport.CornerY = 0;
        }
        if (widen) {
            // As HandleLowerDraw does for the copy: its quad reaches lower x
            // -80 to 400, which the lower viewport would cut.
            constexpr float kWiden = 1.5F;
            mQueue.ScaleNextDrawVertexUniformRow(clipYRow, 1.0F / kWiden);
            viewport.CornerY = static_cast<int16_t>(
                std::lround(static_cast<float>(placed.CornerY) - (kWiden - 1.0F) * placed.HalfHeight));
            viewport.HalfHeight = placed.HalfHeight * kWiden;
        }
        mQueue.SetNextDrawViewport(viewport);
        if (mWideFactor > 1.0F) mQueue.SetNextDrawWidescreen(1U, 0.0F);
        // The patch on the target: presented (x right, y down) is target
        // pixel (240 - y, 400 - x); a stretched draw's 400 target lines span
        // the widened picture.
        const auto line = [](float value, float last) {
            return static_cast<uint16_t>(std::clamp(value, 0.0F, last));
        };
        Sm3dlPicaScissorState clip;
        clip.Mode = Sm3dlPicaScissorMode::Include;
        clip.X1 = line(std::floor(kCtrUpperScreenHeight - patch.Bottom), kCtrUpperScreenHeight - 1.0F);
        clip.X2 = line(std::ceil(kCtrUpperScreenHeight - patch.Top) - 1.0F, kCtrUpperScreenHeight - 1.0F);
        clip.Y1 = line(std::floor(kCtrUpperScreenWidth - patch.Right / wide), kCtrUpperScreenWidth - 1.0F);
        clip.Y2 = line(std::ceil(kCtrUpperScreenWidth - patch.Left / wide) - 1.0F, kCtrUpperScreenWidth - 1.0F);
        mQueue.SetNextDrawTargetClip(clip);
        mQueue.SetNextDrawDecodedState(&state);
        if (!submit(error)) return false;
        ++mStats.RelocatedDraws;
    }
    return true;
}

template <typename SubmitFn>
bool CtrSingleScreenComposer::HandleUpperSizedLowerDraw(const DrawView& draw, SubmitFn&& submit,
                                                        std::string* error) {
    std::optional<CtrSingleScreenPlacement> placement = PlaceCtrReserveItem(mScene, HudScale());
    const float scopeProgress = EffectiveScopeHudHideProgress();
    if ((scopeProgress >= 0.99F || HideHud()) && mScene == CtrSingleScreenScene::Course) {
        ++mStats.HiddenDraws;
        return true;
    }
    if (mScene == CtrSingleScreenScene::Course && LowerFadeEnabled() &&
        (mLowerFadeScene == mScene || mLowerFadeScene == CtrSingleScreenScene::Unknown) && mLowerFadeApplied > 0.50F) {
        // The stored item's model under a fade layer, matching the ring's
        // non-scalable fade cutoff so both appear and fade out together.
        ++mStats.HiddenDraws;
        return true;
    }
    if (!placement.has_value() || placement->Hidden || !EnsureScratchDecoded(draw)) {
        // No item box in this scene: on a 3DS the draw only reaches the lower
        // screen, so it is not drawn over the picture.
        ++mStats.HiddenDraws;
        return true;
    }
    float scopeSlideDeltaY = 0.0F;
    if (mScene == CtrSingleScreenScene::Course && scopeProgress > 0.001F) {
        scopeSlideDeltaY = kScopeReserveSlideY * ScopeHudSlideEaseFor(scopeProgress);
        placement->TargetY += scopeSlideDeltaY;
    }
    const Sm3dlPicaDecodedDrawState& state = mScratchDecodedState;
    if (mUpperIris.RadiusY > 0.0F || (mUpperCurtain.Active && mScene == CtrSingleScreenScene::Course)) {
        // With its ring: left out once the ring's middle is outside the upper
        // screen's circle (see mUpperIris) or behind a fullscreen yellow wipe.
        const auto ring = CtrLowerToUpper(CtrSingleScreenViewportFor(*placement), CtrCourseReserveItemTouchPoint());
        const float wideFactor = std::max(mWideFactor, 1.0F);
        const float shift = (wideFactor - 1.0F) * kCtrUpperScreenWidth * 0.5F * (1.0F + placement->WideSide);
        if (OutsideUpperIris(ring.X + shift, ring.Y) ||
            (mScene == CtrSingleScreenScene::Course && CoveredByUpperCurtain(ring.X + shift))) {
            ++mStats.HiddenDraws;
            return true;
        }
    }
    if (SamplesWithheldRawCopy(draw.Registers) && !FlushWithheldRawCopies(error)) return false;
    // The lower pass's own draws go from their viewport (corner C, half H) to
    // the placed one (corner P, half H * s): target pixel t -> P + s (t - C).
    // The same map takes this draw's viewport (corner c, half h) to
    // P + s (c - C) with half h * s.
    const auto placed = CtrSingleScreenViewportFor(*placement);
    const float scale = placed.Scale;
    Sm3dlPicaViewportState viewport = state.Viewport;
    viewport.CornerX = static_cast<int16_t>(std::lround(
        static_cast<float>(placed.CornerX) +
        scale * static_cast<float>(state.Viewport.CornerX - mLowerViewportCornerX)));
    viewport.CornerY = static_cast<int16_t>(std::lround(
        static_cast<float>(placed.CornerY) +
        scale * static_cast<float>(state.Viewport.CornerY - mLowerViewportCornerY)));
    viewport.HalfWidth = state.Viewport.HalfWidth * scale;
    viewport.HalfHeight = state.Viewport.HalfHeight * scale;
    mQueue.SetNextDrawViewport(viewport);
    {
        auto p1 = PlaceCtrReserveItem(mScene, 1.0F);
        auto p0 = PlaceCtrReserveItem(mScene, 0.75F);
        if (p1.has_value() && p0.has_value() && !p1->Hidden && !p0->Hidden) {
            p1->TargetY += scopeSlideDeltaY;
            p0->TargetY += scopeSlideDeltaY;
            const auto makeUpperSizedFloat = [&](const CtrSingleScreenPlacement& p) noexcept -> FloatViewportRect {
                const auto f = FloatLowerViewportFor(p);
                return {
                    state.Viewport.HalfWidth * f.Scale,
                    state.Viewport.HalfHeight * f.Scale,
                    f.CornerX + f.Scale * static_cast<float>(state.Viewport.CornerX - mLowerViewportCornerX),
                    f.CornerY + f.Scale * static_cast<float>(state.Viewport.CornerY - mLowerViewportCornerY),
                    f.Scale,
                };
            };
            const bool hideable = mScene == CtrSingleScreenScene::Course;
            StageHudViewportTag(viewport, BuildHudViewportLinear(makeUpperSizedFloat(*p1), makeUpperSizedFloat(*p0),
                                                                 hideable));
        }
    }
    if (mWideFactor > 1.0F) mQueue.SetNextDrawWidescreen(2U, -placement->WideSide);
    mQueue.SetNextDrawDecodedState(&state);
    if (!submit(error)) return false;
    ++mStats.RelocatedDraws;
    return true;
}

bool CtrSingleScreenComposer::SubmitMemoryFill(const Sm3dlPicaMemoryFillCommand& command,
                                               bool* deferredToGpu, std::string* error) {
    HeldFill predicted = HeldFill::None;
    if (mHeldFill == HeldFill::None && mFirstUpperTransfer.has_value() && mComposedTarget.has_value()) {
        if (RightEyePassActive()) predicted = HeldFill::RightEye;
        else if (LowerPassComesNext()) predicted = HeldFill::Lower;
    }
    if (predicted != HeldFill::None) {
        // Keep the upper image in the target: the pass that follows either
        // draws nothing (right eye) or draws the lower elements over it. Depth
        // is still cleared and the command's interrupt is still delivered. The
        // first draw of the pass settles it (ReceiveDraw).
        mQueue.HoldNextColorFill(mFirstUpperTransfer->InputAddress);
    }
    const Sm3dlPicaMemoryFillCommand* effectiveCommand = &command;
    Sm3dlPicaMemoryFillCommand remappedCommand;
    if (predicted == HeldFill::None &&
        (mUpperScene == CtrSingleScreenScene::Map || mUpperScene == CtrSingleScreenScene::MapPause)) {
        bool needsRemap = false;
        for (const auto& fill : command.Fills) {
            if (fill.StartAddress != 0U && (fill.Control & 1U) != 0U &&
                (fill.Control & (1U << 9U)) != 0U && fill.Value == 0x0000FFFFU) {
                needsRemap = true;
                break;
            }
        }
        if (needsRemap) {
            remappedCommand = command;
            for (auto& fill : remappedCommand.Fills) {
                if (fill.StartAddress != 0U && (fill.Control & 1U) != 0U &&
                    (fill.Control & (1U << 9U)) != 0U && fill.Value == 0x0000FFFFU) {
                    fill.Value = 0xD1FBFFFFU;
                }
            }
            effectiveCommand = &remappedCommand;
        }
    }
    bool deferred = false;
    const bool submitted = mQueue.SubmitMemoryFill(*effectiveCommand, &deferred, error);
    if (deferredToGpu != nullptr) *deferredToGpu = deferred;
    if (predicted != HeldFill::None && mQueue.HasHeldColorFill()) mHeldFill = predicted;
    if (submitted && deferred && mFirstUpperTransfer.has_value()) {
        for (const auto& fill : command.Fills) {
            if (fill.StartAddress == mFirstUpperTransfer->InputAddress) mClearSinceUpperTransfer = true;
        }
    }
    return submitted;
}

bool CtrSingleScreenComposer::SubmitDisplayTransfer(const Sm3dlPicaDisplayTransfer& transfer,
                                                    bool* deferredToGpu, std::string* error,
                                                    bool* cpuCopySuppressed) {
    if (transfer.TextureCopyBytes != 0U) {
        // Textures are named by physical address.
        const auto outputPhysical = mMemory.TranslateGuest(transfer.OutputAddress, 1U);
        if (outputPhysical.has_value()) {
            mRawCopyOutputs[mRawCopyOutputNext] = {*outputPhysical, transfer.TextureCopyBytes};
            mRawCopyOutputNext = (mRawCopyOutputNext + 1U) % mRawCopyOutputs.size();
        }
        // When a screen wipe captures *mComposedTarget before the lower pass
        // has drawn its relocated pieces into it, withhold the raw copy until
        // right after the lower draws (or release it with mWithheldLeftEye if
        // the frame turns out not to be composed).
        // Off unless SM3DL_WITHHOLD_RAW_COPIES=1 (2026-11-27): it mends a
        // one-frame flaw (the file rows are missing from the copy a fade
        // uses), the caller is told the copy was not deferred (so no
        // deferred write covers its destination), and it has not been run on
        // deko3d with 60 fps. Checked on Linux Vulkan at 30 fps only.
        static const bool withholdRawCopies = [] {
            const char* value = std::getenv("SM3DL_WITHHOLD_RAW_COPIES");
            return (value != nullptr && value[0] == '1') || FadeCaptureConfigured();
        }();
        if (withholdRawCopies && mWithheldLeftEye.has_value() && mComposedTarget.has_value() &&
            outputPhysical.has_value() && mQueue.DefersRawTextureCopies() &&
            mMemory.TranslateGuest(transfer.InputAddress, 1U) == mComposedTarget) {
            if (deferredToGpu != nullptr) *deferredToGpu = false;
            if (cpuCopySuppressed != nullptr) *cpuCopySuppressed = true;
            mWithheldRawCopies.push_back(transfer);
            ++mStats.WithheldRawCopies;
            return true;
        }
        return mQueue.SubmitDisplayTransfer(transfer, deferredToGpu, error, cpuCopySuppressed);
    }
    const uint32_t outputHeight = TransferHeight(transfer.OutputSize);
    if (outputHeight == static_cast<uint32_t>(kCtrUpperScreenWidth)) {
        if (mHeldFill != HeldFill::None) {
            // The pass ended without a draw into the composed target.
            const HeldFill held = mHeldFill;
            mHeldFill = HeldFill::None;
            if (held == HeldFill::RightEye) {
                mQueue.DiscardHeldColorFill();
            } else {
                ReleaseWithheldUpperTransfer();
                mQueue.RestoreHeldColorFill();
                mLowerPassMispredicted = true;
            }
        }
        const bool startsFrame = IsKnownLeftEyeOutput(transfer.OutputAddress);
        if (startsFrame && mWithheldLeftEye.has_value()) {
            // The previous frame's upper image was withheld for a lower pass
            // that never came, and nothing showed the mistake in time to
            // release it (a stream without colour clears): that picture is
            // lost. Stop predicting until a lower pass returns.
            DropWithheldUpperTransfer();
            ResetPrediction();
        }
        if (mDroppedDrawsThisPass && startsFrame) {
            // The pass dropped as the right eye was a frame's first pass: the
            // prediction is wrong, stop before it costs another frame.
            ResetPrediction();
        }
        mDroppedDrawsThisPass = false;
        if (mLowerPassMispredicted) {
            mLowerPassMispredicted = false;
            ++mStats.MissedLowerPasses;
            // Otherwise the frame has one more upper pass than the last one
            // had; it is counted below and the frame goes on.
            if (startsFrame) StartFrameAfterMissedLowerPass();
        }
        if (mUpperTransfersPerFrame == 0U && startsFrame && mUpperTransfers != 0U) {
            // Nothing is predicted and frames have no lower pass to end them:
            // count the upper passes of this frame only, so that the first
            // frame with a lower pass teaches the right number.
            mUpperTransfers = 0U;
            mFirstUpperTransfer.reset();
            mComposedTarget.reset();
            ClearLowerElements();
        }
        if (mUpperTransfers == 0U) {
            mFirstUpperTransfer = transfer;
            mComposedTarget = mMemory.TranslateGuest(transfer.InputAddress, 1U);
        }
        ++mUpperTransfers;
        if (mUpperTransfersPerFrame != 0U &&
            mUpperTransfers > mUpperTransfersPerFrame * kUpperFramesBeforeReset) {
            // No lower pass for a while: stop predicting until one returns.
            ResetPrediction();
        }
        mClearSinceUpperTransfer = false;
        if (mUpperTransfersPerFrame != 0U && mComposedTarget.has_value() && mLastLowerPassComposable &&
            !mFrameWillNotCompose) {
            // A composed frame presents one upper transfer only: the one that
            // replaces the lower transfer, after the lower elements are drawn.
            // The renderer ends a guest frame at every transfer of the upper
            // target that later draws follow, so an upper transfer forwarded
            // here would split the frame and the elements would be presented
            // alone over a stale target. The guest still gets its interrupt
            // (not deferred, CPU copy suppressed: the GSP service signals it).
            if (deferredToGpu != nullptr) *deferredToGpu = false;
            if (cpuCopySuppressed != nullptr) *cpuCopySuppressed = true;
            if (mUpperTransfers == 1U) mWithheldLeftEye = transfer;
            ++mStats.WithheldUpperTransfers;
            return true;
        }
        return mQueue.SubmitDisplayTransfer(transfer, deferredToGpu, error, cpuCopySuppressed);
    }
    if (outputHeight == static_cast<uint32_t>(kCtrLowerScreenWidth)) {
        mLowerPassMispredicted = false;
        mDroppedDrawsThisPass = false;
        if (mHeldFill != HeldFill::None) {
            // A lower pass with no draw: the upper image is presented as it is.
            mHeldFill = HeldFill::None;
            mQueue.DiscardHeldColorFill();
            mComposingLowerPass = true;
        }
        bool submitted = false;
        if (mComposingLowerPass && mFirstUpperTransfer.has_value()) {
            // The target now holds the upper image plus the relocated lower
            // elements: flush any withheld raw copies so screen wipes capture
            // the composed picture, then present where the upper image went.
            if (!FlushWithheldRawCopies(error)) return false;
            mWithheldLeftEye.reset();
            submitted = mQueue.SubmitDisplayTransfer(*mFirstUpperTransfer, deferredToGpu, error,
                                                     cpuCopySuppressed);
            ++mStats.ComposedFrames;
        } else {
            // The lower pass drew into the target as the title sent it: a
            // withheld upper image can no longer be copied.
            DropWithheldUpperTransfer();
            submitted = mQueue.SubmitDisplayTransfer(transfer, deferredToGpu, error, cpuCopySuppressed);
        }
        FinishFrame(transfer);
        return submitted;
    }
    return mQueue.SubmitDisplayTransfer(transfer, deferredToGpu, error, cpuCopySuppressed);
}

void CtrSingleScreenComposer::FinishFrame(const Sm3dlPicaDisplayTransfer& lowerTransfer) {
    ++mStats.Frames;
    mLastLowerFadedOut.store(mLowerFadeMeasured > 0.5F, std::memory_order_relaxed);
    {
        // The world map's fade: this frame drew patches and nothing else.
        const bool mapFade = mMapFadeArmed && mMapFadeThisFrame && !mMapFadeOtherPiece;
        if (mScene == CtrSingleScreenScene::Map && !mPlaced.empty() && !mMapFadeThisFrame) {
            // The map's pieces, gathered into the strip's and the track's
            // rectangle on the presented picture.
            const float centred = (std::max(mWideFactor, 1.0F) - 1.0F) * kCtrUpperScreenWidth * 0.5F;
            CtrLowerScreenRect strip{1.0e9F, 1.0e9F, -1.0e9F, -1.0e9F};
            CtrLowerScreenRect track = strip;
            for (const auto& piece : mPlaced) {
                const auto upper = CtrLowerToUpper(piece.Viewport, piece.Bounds);
                auto& group = piece.Rule == "map_track" ? track : strip;
                group.Left = std::min(group.Left, upper.Left + centred + piece.PresentedShift);
                group.Right = std::max(group.Right, upper.Right + centred + piece.PresentedShift);
                group.Top = std::min(group.Top, upper.Top);
                group.Bottom = std::max(group.Bottom, upper.Bottom);
            }
            mMapFadePatches.clear();
            for (auto group : {strip, track}) {
                if (group.Right <= group.Left || group.Bottom <= group.Top) continue;
                group.Left -= 1.0F;
                group.Top -= 1.0F;
                group.Right += 1.0F;
                group.Bottom += 1.0F;
                mMapFadePatches.push_back(group);
            }
            mMapFadeArmed = !mMapFadePatches.empty();
        } else if (!mapFade) {
            mMapFadeArmed = false;
        }
        if (mDebug && (mapFade || mMapFadeThisFrame || mMapFadeOtherPiece)) {
            std::fprintf(stderr, "SM3DL_MAP_FADE frame=%llu armed=%d this=%d other=%d alpha=%.3f patches=%zu elements=%zu\n",
                         static_cast<unsigned long long>(mStats.Frames), mMapFadeArmed ? 1 : 0,
                         mMapFadeThisFrame ? 1 : 0, mMapFadeOtherPiece ? 1 : 0, mMapFadeAlpha,
                         mMapFadePatches.size(), mElements.size());
            for (const auto& patch : mMapFadePatches) {
                std::fprintf(stderr, "    patch (%.1f,%.1f)-(%.1f,%.1f)\n", patch.Left, patch.Top, patch.Right, patch.Bottom);
            }
        }
        const bool cutsceneHidden = mCutsceneBarsThisFrame && CtrSingleScreenSceneHidesUnderCutsceneBars(mScene);
        const bool mapRevealWipe = mScene == CtrSingleScreenScene::Map && mMapRevealLayerMeasured && MapFadeEnabled();
        const bool mapHudWaiting =
            mScene == CtrSingleScreenScene::Map &&
            (!mMapTabsVisibleLastFrame || (mMapUpperHudEverSeen && !mMapUpperHudSeenThisFrame));
        mMapFadeHints.store(mapFade, std::memory_order_relaxed);
        const float scopeProgressThisFrame = EffectiveScopeHudHideProgress();
        // A full-screen 8x8 backdrop/dim layer drawn BEFORE active UI (e.g.
        // Title's backdrop before "Press A" or Pause's scrim before menu rows)
        // does not fade the UI drawn after it; only a fade layer at the end of
        // the pass (or FileSelect's white fade) covers hints.
        const bool lowerFadeCoversHints =
            mLowerFadeMeasuredAtEnd ||
            (mScene == CtrSingleScreenScene::FileSelect && mLowerFadeMeasuredWhite);
        const float effectiveLowerFade =
            lowerFadeCoversHints ? std::clamp(mLowerFadeMeasured, 0.0F, 1.0F) : 0.0F;
        float strength = mapFade ? 1.0F - mMapFadeAlpha : 1.0F - effectiveLowerFade;
        if (mapRevealWipe || cutsceneHidden || mapHudWaiting) {
            strength = 0.0F;
        } else if (mScene == CtrSingleScreenScene::Map && mMapFrames < kMapAppearFrames && MapFadeEnabled()) {
            strength *= static_cast<float>(mMapFrames + 1U) / static_cast<float>(kMapAppearFrames + 1U);
        }
        if (mScene == CtrSingleScreenScene::Course && scopeProgressThisFrame > 0.001F) {
            strength *= 1.0F - ScopeHudSlideEaseFor(scopeProgressThisFrame);
        }
        mHintStrength.store(strength, std::memory_order_relaxed);
        // The map's own pause menu keeps the world list and the level track
        // on screen: it does not restart their ramp (closing it made them
        // drop to a tenth and come back over ten steps). A message window,
        // dialog, cutscene bars, or the world-change vertical white reveal
        // wipe hides them, so the ramp starts cleanly once they finish.
        if (mScene == CtrSingleScreenScene::Map && !cutsceneHidden && !mapRevealWipe && !mMapRevealLayerApplied &&
            !mapHudWaiting) {
            mMapFrames = std::min<uint32_t>(mMapFrames + 1U, 1000U);
        } else if (mScene != CtrSingleScreenScene::MapPause) {
            mMapFrames = 0U;
        }
        mMapSettled.store(mScene == CtrSingleScreenScene::Map && !mapFade && !mMapFadeThisFrame && !mapRevealWipe &&
                              !cutsceneHidden && !mapHudWaiting && (mMapFrames > kMapAppearFrames || !MapFadeEnabled()),
                          std::memory_order_relaxed);
        mLastPiecesPlaced.store(mapFade || !mPlaced.empty(), std::memory_order_relaxed);
        mMapFadeThisFrame = false;
        mMapFadeOtherPiece = false;
        mMapFadeAlpha = 0.0F;
        mMapRevealLayerApplied = mMapRevealLayerMeasured;
        mMapRevealLayerMeasured = false;
    }
    const CtrSingleScreenScene shown = ClassifyCtrSingleScreenScene(mElements, mScene);
    {
        bool mapTabsVisibleThisFrame = false;
        if (shown == CtrSingleScreenScene::Map || shown == CtrSingleScreenScene::MapPause) {
            for (const auto& element : mElements) {
                const auto* rule = FindCtrSingleScreenRegionRule(CtrSingleScreenScene::Map, element);
                if (rule != nullptr && rule->Name == "map_tabs" && element.Bounds.Bottom > 4.0F) {
                    mapTabsVisibleThisFrame = true;
                    break;
                }
            }
        }
        mMapTabsVisibleLastFrame = mapTabsVisibleThisFrame;
        mMapUpperHudSeenThisFrame = false;
    }
    mLowerFadeApplied = mLowerFadeMeasured;
    mLowerFadeAppliedIndex = mLowerFadeMeasuredIndex;
    mLowerFadeAppliedAtEnd = mLowerFadeMeasuredAtEnd;
    mLowerFadeAppliedWhite = mLowerFadeMeasuredWhite;
    mLowerFadeScene = mForcedScene.value_or(shown);
    mLowerFadeMeasured = 0.0F;
    mLowerFadeMeasuredIndex = 0U;
    mLowerFadeMeasuredAtEnd = false;
    mLowerFadeMeasuredWhite = false;
    mPieceThisFrame = false;
    if (mCutsceneBarsThisFrame && CtrSingleScreenSceneHidesUnderCutsceneBars(mScene)) ++mStats.CutsceneBarFrames;
    // Published before it is cleared: the button hints wait while a cutscene's
    // bars hide the pieces they belong to (it was stored after the clear, so
    // it was always false and the hints stayed over cutscenes).
    mLastCutsceneBars.store(mCutsceneBarsThisFrame && CtrSingleScreenSceneHidesUnderCutsceneBars(mScene),
                            std::memory_order_relaxed);
    mCutsceneBarsThisFrame = false;
    mLastScopeOverlay.store(mScopeOverlayThisFrame, std::memory_order_relaxed);
    const CtrSingleScreenScene nextSceneForScope = mForcedScene.value_or(shown);
    if (mScene == CtrSingleScreenScene::Course && nextSceneForScope == CtrSingleScreenScene::Course) {
        if (mScopeOverlayThisFrame) {
            mScopeHudHideProgress = std::min(1.0F, mScopeHudHideProgress + kScopeHudEnterStep);
            mScopeExitHoldFrames = kScopeExitHoldFrames;
        } else if (mScopeHudHideProgress >= 0.99F && mScopeExitHoldFrames > 0U) {
            --mScopeExitHoldFrames;
        } else {
            mScopeExitHoldFrames = 0U;
            mScopeHudHideProgress = std::max(0.0F, mScopeHudHideProgress - kScopeHudExitStep);
        }
    } else {
        if (mScene == CtrSingleScreenScene::Course && mScopeHudHideProgress > 0.001F) {
            mHintStrength.store(1.0F - std::clamp(mLowerFadeApplied, 0.0F, 1.0F), std::memory_order_relaxed);
        }
        mScopeHudHideProgress = 0.0F;
        mScopeExitHoldFrames = 0U;
    }
    mPublishedScopeHudProgress.store(mScopeHudHideProgress, std::memory_order_relaxed);
    mScopeOverlayThisFrame = false;
    if (mCourseLivesMinLeftThisFrame < kCtrLowerScreenWidth - 1.0F && mCourseLivesMinLeftThisFrame >= 192.0F) {
        mCourseLivesAnchorX = mCourseLivesMinLeftThisFrame;
    }
    mCourseLivesMinLeftThisFrame = kCtrLowerScreenWidth;
    if (mMapWorldLabelMinLeftThisFrame < 120.0F && mMapWorldLabelMinLeftThisFrame >= -4.0F) {
        mMapWorldLabelAnchorX = mMapWorldLabelMinLeftThisFrame;
    }
    mMapWorldLabelMinLeftThisFrame = kCtrUpperScreenWidth;
    if (mMapLivesMinLeftThisFrame < mMapLivesMaxRightThisFrame &&
        mMapLivesMinLeftThisFrame >= 276.0F && mMapLivesMaxRightThisFrame <= 406.0F) {
        mMapLivesMinLeft = mMapLivesMinLeftThisFrame;
        mMapLivesMaxRight = mMapLivesMaxRightThisFrame;
    }
    mMapLivesMinLeftThisFrame = kCtrUpperScreenWidth;
    mMapLivesMaxRightThisFrame = 0.0F;
    if (mMapMedalTotalMinLeftThisFrame < mMapMedalTotalMaxRightThisFrame &&
        mMapMedalTotalMinLeftThisFrame >= 90.0F && mMapMedalTotalMaxRightThisFrame <= 310.0F) {
        mMapMedalTotalMinLeft = mMapMedalTotalMinLeftThisFrame;
        mMapMedalTotalMaxRight = mMapMedalTotalMaxRightThisFrame;
    }
    mMapMedalTotalMinLeftThisFrame = kCtrUpperScreenWidth;
    mMapMedalTotalMaxRightThisFrame = 0.0F;
    if (mMapMedalTotalMinTopThisFrame < mMapMedalTotalMaxBottomThisFrame &&
        mMapMedalTotalMinTopThisFrame >= 170.0F && mMapMedalTotalMaxBottomThisFrame <= 256.0F) {
        mMapMedalTotalMinTop = mMapMedalTotalMinTopThisFrame;
        mMapMedalTotalMaxBottom = mMapMedalTotalMaxBottomThisFrame;
    }
    mMapMedalTotalMinTopThisFrame = kCtrUpperScreenHeight;
    mMapMedalTotalMaxBottomThisFrame = 0.0F;
    if (mFileModeBannerMinTopThisFrame < mFileModeBannerMaxBottomThisFrame) {
        mFileModeBannerCenterY = (mFileModeBannerMinTopThisFrame + mFileModeBannerMaxBottomThisFrame) * 0.5F;
        mFileModeBannerCenterYValid = true;
    } else {
        mFileModeBannerCenterYValid = false;
    }
    mFileModeBannerMinTopThisFrame = kCtrUpperScreenHeight;
    mFileModeBannerMaxBottomThisFrame = 0.0F;
    constexpr uint8_t kPauseScrimHoldFrames = 3U;
    mPauseScrimSubmittedThisFrame = false;
    const bool upperRawCopySeen = mUpperRawCopySeenThisFrame;
    mUpperRawCopySeenThisFrame = false;
    const bool pauseOrModalScene =
        shown == CtrSingleScreenScene::Pause || shown == CtrSingleScreenScene::MapPause ||
        shown == CtrSingleScreenScene::Window || shown == CtrSingleScreenScene::Dialog;
    if (pauseOrModalScene && mPauseScrimAlphaThisFrame > 0.01F) {
        mLastPauseScrimAlpha = mPauseScrimAlphaThisFrame;
        mPauseScrimHoldFrames = kPauseScrimHoldFrames;
        if (shown == CtrSingleScreenScene::Pause || shown == CtrSingleScreenScene::MapPause) {
            mPauseScrimOrigin = shown;
        }
    } else if (!upperRawCopySeen && mPauseScrimHoldFrames > 0U && mLastPauseScrimAlpha > 0.01F &&
               mCachedPauseScrimPacket.has_value() &&
               (pauseOrModalScene || shown == CtrSingleScreenScene::Unknown)) {
        --mPauseScrimHoldFrames;
        if (mPauseScrimHoldFrames == 0U) {
            mCachedPauseScrimPacket.reset();
            mLastPauseScrimAlpha = 0.0F;
            mPauseScrimOrigin = CtrSingleScreenScene::Unknown;
        }
    } else {
        mCachedPauseScrimPacket.reset();
        mLastPauseScrimAlpha = 0.0F;
        mPauseScrimHoldFrames = 0U;
        mPauseScrimOrigin = CtrSingleScreenScene::Unknown;
    }
    mPauseScrimAlphaThisFrame = 0.0F;
    mPrevUpperIris = mUpperIris;
    mUpperIris = {};
    mUpperCurtain = {};
    if (mDebug && (mWideFactor > 1.0F || !mUpperPlaced.empty()) && (mStats.Frames % kDebugReportInterval) == 1U) {
        std::fprintf(stderr,
                     "SM3DL_WIDESCREEN frame=%llu factor=%.4f perspective_draws=%llu view_filling_quads=%llu "
                     "unknown_program_draws=%llu upper_2d=%zu\n",
                     static_cast<unsigned long long>(mStats.Frames), static_cast<double>(mWideFactor),
                     static_cast<unsigned long long>(mWidePerspectiveDraws),
                     static_cast<unsigned long long>(mWideViewFillingQuads),
                     static_cast<unsigned long long>(mWideUnknownProgramDraws), mUpperPlaced.size());
        for (size_t index = 0; index < mUpperPlaced.size(); ++index) {
            const auto& placed = mUpperPlaced[index];
            std::fprintf(stderr,
                         "  upper 2d %zu: known=%d rect=(%.1f,%.1f)-(%.1f,%.1f) vtx=%u %s shift=%.0f "
                         "moved=%d\n",
                         index, placed.Known ? 1 : 0, placed.Left, placed.Top, placed.Right, placed.Bottom,
                         placed.VertexCount, placed.Placement.Stretch ? "stretch" : "canvas",
                         static_cast<double>(placed.Placement.Shift), placed.Moved ? 1 : 0);
        }
    }
    if (mUiDrawDumper.Enabled()) {
        mUiDrawDumper.BeginFrame(mStats.Frames);
        if (mUiDrawDumper.FrameActive()) {
            for (size_t index = 0; index < mUpperPlaced.size(); ++index) {
                const auto& placed = mUpperPlaced[index];
                UiDrawDumpRecord rec{};
                rec.Frame = mStats.Frames;
                rec.Pass = "upper";
                rec.DrawIdx = static_cast<uint32_t>(index);
                rec.Action = placed.Placement.Stretch ? "stretch" : (placed.Moved ? "shift" : "keep");
                rec.Src = {placed.Left, placed.Top, placed.Right, placed.Bottom};
                rec.WideSide = placed.Placement.Shift;
                rec.VertexCount = placed.VertexCount;
                mUiDrawDumper.Record(rec);
            }
            for (size_t index = 0; index < mElements.size(); ++index) {
                const auto& element = mElements[index];
                const auto placement = PlaceCtrLowerScreenElement(
                    mScene, element, mCourseTimerHidden.load(std::memory_order_relaxed), HudScale());
                UiDrawDumpRecord rec{};
                rec.Frame = mStats.Frames;
                rec.Pass = "lower";
                rec.DrawIdx = static_cast<uint32_t>(index);
                rec.Action = placement.Hidden ? "hide" : "relocate";
                rec.Src = {element.Bounds.Left, element.Bounds.Top, element.Bounds.Right, element.Bounds.Bottom};
                if (!placement.Hidden) {
                    const auto upper = CtrLowerToUpper(CtrSingleScreenViewportFor(placement), element.Bounds);
                    rec.HasDst = true;
                    rec.Dst = {upper.Left, upper.Top, upper.Right, upper.Bottom};
                }
                rec.Tex0Width = element.TextureWidth;
                rec.Tex0Height = element.TextureHeight;
                rec.VertexCount = element.VertexCount;
                mUiDrawDumper.Record(rec);
            }
            mUiDrawDumper.EndFrame();
        }
    }
    mUpperPlaced.clear();
    if (mDebug && (mStats.Frames % kDebugReportInterval) == 1U) {
        std::fprintf(stderr, "SM3DL_SINGLE_SCREEN frame=%llu submitted_draws=%llu\n",
                     static_cast<unsigned long long>(mStats.Frames),
                     static_cast<unsigned long long>(mSubmittedDrawOrdinal));
        const std::string_view sceneName = CtrSingleScreenSceneName(mScene);
        const std::string_view shownName = CtrSingleScreenSceneName(shown);
        std::fprintf(stderr,
                     "SM3DL_SINGLE_SCREEN frame=%llu layout_scene=%.*s this_frame_scene=%.*s forced=%d "
                     "upper_transfers=%u composed=%d elements=%zu relocated=%llu hidden=%llu unknown=%llu "
                     "right_eye_dropped=%llu missed_lower=%llu resets=%llu cutscene_bar_frames=%llu\n",
                     static_cast<unsigned long long>(mStats.Frames), static_cast<int>(sceneName.size()),
                     sceneName.data(), static_cast<int>(shownName.size()), shownName.data(),
                     mForcedScene.has_value() ? 1 : 0, mUpperTransfers, mComposingLowerPass ? 1 : 0,
                     mElements.size(), static_cast<unsigned long long>(mStats.RelocatedDraws),
                     static_cast<unsigned long long>(mStats.HiddenDraws),
                     static_cast<unsigned long long>(mStats.UnknownBoundsDraws),
                     static_cast<unsigned long long>(mStats.DroppedRightEyeDraws),
                     static_cast<unsigned long long>(mStats.MissedLowerPasses),
                     static_cast<unsigned long long>(mStats.Resets),
                     static_cast<unsigned long long>(mStats.CutsceneBarFrames));
        std::fprintf(stderr, "  measure memo: hits=%llu misses=%llu corner_calls=%llu corner_direct=%llu large=%llu "
                     "far_sampled=%llu flat_far_skipped=%llu version_hits=%llu\n",
                     static_cast<unsigned long long>(mMeasureMemoHits),
                     static_cast<unsigned long long>(mMeasureMemoMisses),
                     static_cast<unsigned long long>(mMeasureCornerCalls),
                     static_cast<unsigned long long>(mMeasureCornerDirect),
                     static_cast<unsigned long long>(mMeasureLargeDraws),
                     static_cast<unsigned long long>(mMeasureFarSampled),
                     static_cast<unsigned long long>(mFlatFarSkipped),
                     static_cast<unsigned long long>(mMeasureVersionHits));
        // Vertex programs evaluated on the CPU, by place: the measurement, the
        // fade search (probe, first pass, one pass per uniform row), a
        // vertex colour, the flat rows.
        std::fprintf(stderr, "  evaluations: measure=%llu fade_probe=%llu fade_base=%llu fade_rows=%llu color=%llu flat=%llu\n",
                     static_cast<unsigned long long>(mEvaluations[0]), static_cast<unsigned long long>(mEvaluations[1]),
                     static_cast<unsigned long long>(mEvaluations[2]), static_cast<unsigned long long>(mEvaluations[3]),
                     static_cast<unsigned long long>(mEvaluations[4]), static_cast<unsigned long long>(mEvaluations[5]));
        // What the orientation assumptions rest on: where the lower transfer
        // reads from, relative to the upper one, and both transfers' flags.
        std::fprintf(stderr,
                     "  lower transfer: input=0x%08X output=0x%08X in_size=0x%08X out_size=0x%08X flags=0x%08X; "
                     "first upper transfer: input=0x%08X flags=0x%08X\n",
                     lowerTransfer.InputAddress, lowerTransfer.OutputAddress, lowerTransfer.InputSize,
                     lowerTransfer.OutputSize, lowerTransfer.Flags,
                     mFirstUpperTransfer.has_value() ? mFirstUpperTransfer->InputAddress : 0U,
                     mFirstUpperTransfer.has_value() ? mFirstUpperTransfer->Flags : 0U);
        for (size_t index = 0; index < mElements.size(); ++index) {
            const auto& element = mElements[index];
            const auto* rule = FindCtrSingleScreenRegionRule(mScene, element);
            const auto placement = PlaceCtrLowerScreenElement(
                mScene, element, mCourseTimerHidden.load(std::memory_order_relaxed), HudScale());
            const std::string_view ruleName = rule != nullptr ? rule->Name : std::string_view{"default"};
            std::fprintf(stderr,
                         "  element %zu: known=%d rect=(%.1f,%.1f)-(%.1f,%.1f) tex=%ux%u vtx=%u layer=%u after_dim=%d "
                         "rule=%.*s",
                         index, element.BoundsKnown ? 1 : 0, element.Bounds.Left, element.Bounds.Top,
                         element.Bounds.Right, element.Bounds.Bottom, element.TextureWidth,
                         element.TextureHeight, element.VertexCount, static_cast<unsigned>(element.Layer),
                         element.AfterDimOverlay ? 1 : 0, static_cast<int>(ruleName.size()),
                         ruleName.data());
            if (element.ColorKnown) {
                std::fprintf(stderr, " color=(%.3f,%.3f,%.3f,%.3f)", static_cast<double>(element.Color[0]),
                             static_cast<double>(element.Color[1]), static_cast<double>(element.Color[2]),
                             static_cast<double>(element.Color[3]));
            }
            if (placement.Hidden) {
                std::fprintf(stderr, " hidden\n");
            } else {
                const auto upper = CtrLowerToUpper(CtrSingleScreenViewportFor(placement), element.Bounds);
                std::fprintf(stderr, " upper=(%.1f,%.1f)-(%.1f,%.1f)\n", upper.Left, upper.Top, upper.Right,
                             upper.Bottom);
            }
        }
    }
    const CtrSingleScreenScene placedScene = mScene;
    const CtrSingleScreenScene previousUpperScene = mUpperScene;
    mScene = mForcedScene.value_or(shown);
    if (mScene != CtrSingleScreenScene::Course) {
        mStarMedalPulseActive.fill(false);
    }
    // The upper screen's pieces keep the placement of the screen a message
    // window or a notice was opened over (the file select's logo stays on
    // the left behind "You don't have any usable Mii characters").
    if (mScene != CtrSingleScreenScene::Window && mScene != CtrSingleScreenScene::Dialog) mUpperScene = mScene;
    if (mUpperScene == CtrSingleScreenScene::Unknown) {
        if (previousUpperScene == CtrSingleScreenScene::Course) mResultTransitionFromCourse = true;
    } else {
        mResultTransitionFromCourse = false;
    }
    mStats.Scene = mScene;
    mUpperTransfersPerFrame = mUpperTransfers;
    mUpperTransfers = 0U;
    mLastLowerPassComposable = mComposingLowerPass || mClearSinceUpperTransfer;
    mClearSinceUpperTransfer = false;
    mFrameWillNotCompose = false;
    mComposingLowerPass = false;
    mConsecutiveMissedLowerPasses = 0U;
    if (mFirstUpperTransfer.has_value() && !IsKnownLeftEyeOutput(mFirstUpperTransfer->OutputAddress)) {
        mLeftEyeOutputs[mNextLeftEyeOutput] = mFirstUpperTransfer->OutputAddress;
        mNextLeftEyeOutput = (mNextLeftEyeOutput + 1U) % mLeftEyeOutputs.size();
        mLeftEyeOutputCount = std::min(mLeftEyeOutputCount + 1U, mLeftEyeOutputs.size());
    }
    mFirstUpperTransfer.reset();
    mComposedTarget.reset();
    // The selected world tab (CourseSelectWorld: PicCursorWn, 40 x 40 at
    // lower (40 n, 0)). Kept while it is not seen on the map (it scales in
    // its push animation), cleared elsewhere.
    const bool titleParallaxNow = TitleParallaxEnabled() && mScene == CtrSingleScreenScene::Title;
    if (mLeftCamera.has_value() && mRightCamera.has_value()) {
        CameraRows offset{};
        for (size_t row = 0; row < offset.size(); ++row)
            for (size_t component = 0; component < 4U; ++component)
                offset[row][component] = (*mRightCamera)[row][component] - (*mLeftCamera)[row][component];
        mStereoOffset = offset;
    } else if (!titleParallaxNow) {
        mStereoOffset.reset();
        mTitleParallaxStickSmoothed = 0.0F;
    }
    if (titleParallaxNow && mTitleParallaxMode == CtrTitleParallaxMode::RightStick) {
        const float target = mTitleParallaxStickTarget.load(std::memory_order_relaxed);
        constexpr float kEase = 0.18F;
        mTitleParallaxStickSmoothed += (target - mTitleParallaxStickSmoothed) * kEase;
        if (std::fabs(target) < 1e-4F && std::fabs(mTitleParallaxStickSmoothed) < 1e-3F) {
            mTitleParallaxStickSmoothed = 0.0F;
        }
    }
    mTitleParallaxFrameWeightLatched = false;
    mLeftCamera.reset();
    mRightCamera.reset();
    if (mScene == CtrSingleScreenScene::Map) {
        constexpr float kTab = 40.0F;
        constexpr float kSlack = 4.0F;
        // The Mario/Luigi button (ButtonLuigi: lower (266, 169)-(318, 215)).
        bool characterButton = false;
        for (const auto& element : mElements) {
            if (!element.BoundsKnown) continue;
            const auto& bounds = element.Bounds;
            if (std::fabs(bounds.Left - 266.0F) <= 8.0F && std::fabs(bounds.Right - 318.0F) <= 8.0F &&
                std::fabs(bounds.Top - 169.0F) <= 8.0F && std::fabs(bounds.Bottom - 215.0F) <= 8.0F) {
                characterButton = true;
            }
        }
        mCharacterButtonShown.store(characterButton, std::memory_order_relaxed);
        int detectedSelectedTab = -1;
        for (const auto& element : mElements) {
            if (!element.BoundsKnown) continue;
            const auto& bounds = element.Bounds;
            if (std::fabs(bounds.Width() - kTab) > kSlack || std::fabs(bounds.Height() - kTab) > kSlack ||
                std::fabs(bounds.Top) > kSlack) {
                continue;
            }
            const int tab = static_cast<int>(std::lround(bounds.Left / kTab));
            if (tab >= 0 && tab < 8 && std::fabs(bounds.Left - static_cast<float>(tab) * kTab) <= kSlack) {
                detectedSelectedTab = tab;
                mSelectedWorldTab.store(tab, std::memory_order_relaxed);
            }
        }
        const int activeTab =
            detectedSelectedTab >= 0 ? detectedSelectedTab : mSelectedWorldTab.load(std::memory_order_relaxed);
        const uint8_t unlockedMask = DetectCtrUnlockedWorldTabMask(mElements, activeTab);
        if (mMapBottomNoticeThisFrame) {
            // Suppress L/R bottom-strip button hints while a "Saving..." /
            // "Save complete" notice occupies the bottom strip.
            mUnlockedWorldTabMask.store(0U, std::memory_order_relaxed);
        } else if (unlockedMask != 0U) {
            mUnlockedWorldTabMask.store(unlockedMask, std::memory_order_relaxed);
        } else if (activeTab >= 0 && activeTab < 8) {
            const uint8_t prevMask = mUnlockedWorldTabMask.load(std::memory_order_relaxed);
            if (prevMask != 0U) {
                mUnlockedWorldTabMask.store(static_cast<uint8_t>(prevMask | (1U << activeTab)),
                                            std::memory_order_relaxed);
            }
        }
    } else if (!mMapFadeHints.load(std::memory_order_relaxed)) {
        // (Kept during the map's fade at a world change: its hints stay.)
        mSelectedWorldTab.store(-1, std::memory_order_relaxed);
        mUnlockedWorldTabMask.store(0U, std::memory_order_relaxed);
        mCharacterButtonShown.store(false, std::memory_order_relaxed);
    }
    mMapBottomNoticeThisFrame = false;
    ClearLowerElements();
    {
        std::lock_guard guard(mPlacedMutex);
        if (mScene != placedScene && mScene != CtrSingleScreenScene::Unknown) {
            // mPlaced holds elements laid out under the previous scene; drop
            // stale-scene placements atomically with the new scene so readers
            // never pair FileSelect's file_back with FileInfo before FileInfo's
            // own elements are composed.
            mLastPlaced.clear();
        } else {
            mLastPlaced = std::move(mPlaced);
        }
        mLastPlacedScene = mScene;
        mLastPlacedHudScale = HudScale();
        mPublishedScene.store(mScene, std::memory_order_release);
    }
    mPlaced.clear();
}

std::vector<CtrSingleScreenComposer::PlacedElement> CtrSingleScreenComposer::LastPlacedElements() const {
    std::lock_guard guard(mPlacedMutex);
    return mLastPlaced;
}

std::optional<std::pair<uint16_t, uint16_t>> CtrSingleScreenComposer::MapTouch(float upperX,
                                                                              float upperY) const {
    if (HideHud()) {
        const CtrSingleScreenScene published = Scene();
        if (published == CtrSingleScreenScene::Course || published == CtrSingleScreenScene::Map) {
            return std::nullopt;
        }
    }
    std::lock_guard guard(mPlacedMutex);
    // The smallest element under the point: a button wins over the panel
    // behind it.
    const PlacedElement* best = nullptr;
    float bestArea = 0.0F;
    for (const auto& placed : mLastPlaced) {
        const auto upper = CtrLowerToUpper(placed.Viewport, placed.Bounds);
        if (!upper.Contains(CtrScreenPoint{upperX - placed.PresentedShift, upperY})) continue;
        const float area = upper.Width() * upper.Height();
        if (best == nullptr || area < bestArea) {
            best = &placed;
            bestArea = area;
        }
    }
    if (best == nullptr) {
        // No drawn piece under the point: the scene's rules, so the whole
        // placed region of a control works, not only its drawn pixels (a
        // world tab on the map is mostly its bar, which is hidden, and empty
        // space above its name). The smallest region under the point wins.
        // Only where the lower screen is a set of controls laid out over the
        // picture (the map, a level); a menu, dialog or window keeps its
        // drawn buttons only, so a touch never reaches what it covers.
        if (mLastPlacedScene != CtrSingleScreenScene::Map && mLastPlacedScene != CtrSingleScreenScene::Course) {
            return std::nullopt;
        }
        const CtrSingleScreenRegionRule* bestRule = nullptr;
        CtrSingleScreenViewport bestViewport{};
        float bestShift = 0.0F;
        const bool courseTimerHidden = mCourseTimerHidden.load(std::memory_order_relaxed);
        for (const auto& rule : CtrSingleScreenLayoutFor(mLastPlacedScene).Regions) {
            const auto placement =
                ScaleCtrSingleScreenRegionPlacement(mLastPlacedScene, rule, courseTimerHidden, mLastPlacedHudScale);
            if (placement.Hidden || placement.WideStretch) continue;
            const auto viewport = CtrSingleScreenViewportFor(placement);
            const float shift = mWideFactor > 1.0F
                                    ? placement.WideSide * (mWideFactor - 1.0F) * kCtrUpperScreenWidth * 0.5F
                                    : 0.0F;
            const auto upper = CtrLowerToUpper(viewport, rule.Region);
            if (!upper.Contains(CtrScreenPoint{upperX - shift, upperY})) continue;
            const float area = upper.Width() * upper.Height();
            if (bestRule == nullptr || area < bestArea) {
                bestRule = &rule;
                bestViewport = viewport;
                bestShift = shift;
                bestArea = area;
            }
        }
        if (bestRule == nullptr) return std::nullopt;
        const auto lower = CtrUpperToLower(bestViewport, CtrScreenPoint{upperX - bestShift, upperY});
        return std::pair<uint16_t, uint16_t>{
            static_cast<uint16_t>(std::clamp(lower.X, 0.0F, kCtrLowerScreenWidth - 1.0F)),
            static_cast<uint16_t>(std::clamp(lower.Y, 0.0F, kCtrLowerScreenHeight - 1.0F))};
    }
    const auto lower =
        CtrUpperToLower(best->Viewport, CtrScreenPoint{upperX - best->PresentedShift, upperY});
    return std::pair<uint16_t, uint16_t>{
        static_cast<uint16_t>(std::clamp(lower.X, 0.0F, kCtrLowerScreenWidth - 1.0F)),
        static_cast<uint16_t>(std::clamp(lower.Y, 0.0F, kCtrLowerScreenHeight - 1.0F))};
}

} // namespace Sm3dlNativeGame
