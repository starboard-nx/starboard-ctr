#include "sm3dl_native_pica_vulkan_plan.h"
#include "starboard_title_hooks.h"
#include "starboard_title_identity.h"
#include "fast/backends/gfx_deko3d.h"
#include "fast/backends/pica_ab_cycle.h"
#include "sm3dl_cpu_phase_probe.h"
#include "sm3dl_native_pica_geometry_shader.h"
#include "sm3dl_native_pica_tev_expressions.h"
#include "fast/sm3dl/pica_fragment_lighting.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <optional>
#include <span>
#include <utility>

namespace Sm3dlNativeGame {
namespace {

static_assert(sizeof(Sm3dlPicaVulkanVertexAttribute) == 6U);

uint64_t NextGlobalFragmentProgramRevision() noexcept {
    static std::atomic<uint64_t> counter{1U};
    uint64_t rev = counter.fetch_add(1U, std::memory_order_relaxed);
    if (rev == 0U) {
        rev = counter.fetch_add(1U, std::memory_order_relaxed);
    }
    return rev;
}

std::atomic<uint64_t> gShaderGenNanoseconds{0U};

void RecordShaderGenElapsed(std::chrono::steady_clock::time_point started) noexcept {
    const auto elapsed = std::chrono::steady_clock::now() - started;
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
    if (ns > 0) {
        gShaderGenNanoseconds.fetch_add(static_cast<uint64_t>(ns), std::memory_order_relaxed);
    }
}

inline uint64_t MixPlanHash64(uint64_t x) noexcept {
    x ^= x >> 30U;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27U;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31U);
}

void SetError(std::string* error, const char* message) {
    if (error != nullptr) {
        *error = message;
    }
}

size_t FormatByteSize(Sm3dlPicaVertexFormat format) {
    switch (format) {
    case Sm3dlPicaVertexFormat::SignedByte:
    case Sm3dlPicaVertexFormat::UnsignedByte:
        return 1U;
    case Sm3dlPicaVertexFormat::SignedShort:
        return 2U;
    case Sm3dlPicaVertexFormat::Float:
        return 4U;
    }
    return 0U;
}

size_t AlignUp(size_t value, size_t alignment) {
    return (value + alignment - 1U) & ~(alignment - 1U);
}

// The fixed binding's bytes: the (0,0,0,1) slot plus one float4 per default
// attribute, built on the stack.
struct FixedBindingScratch {
    std::array<uint8_t, 16U * sizeof(std::array<float, 4>)> Bytes;
    size_t Size = 0;

    bool Append(const std::array<float, 4>& value) {
        if (Size + sizeof(value) > Bytes.size()) return false;
        std::memcpy(Bytes.data() + Size, value.data(), sizeof(value));
        Size += sizeof(value);
        return true;
    }
    std::span<const uint8_t> View() const { return {Bytes.data(), Size}; }
};

// Entries beyond this are dropped all at once: distinct defaults are few.
constexpr size_t kMaxFixedBindingBytes = 1024U;

constexpr uint64_t kGeometryFnvOffset = 1469598103934665603ULL;
constexpr uint64_t kGeometryFnvPrime = 1099511628211ULL;
constexpr uint64_t kGeometryFnvPrime2 = kGeometryFnvPrime * kGeometryFnvPrime;
constexpr uint64_t kGeometryFnvPrime4 = kGeometryFnvPrime2 * kGeometryFnvPrime2;
constexpr uint64_t kGeometryFnvPrime8 = kGeometryFnvPrime4 * kGeometryFnvPrime4;

template <typename Value>
[[gnu::always_inline]] inline void HashGeometryValue(uint64_t &hash, const Value &value) noexcept {
  if constexpr (sizeof(Value) == 1U) {
    uint8_t b = 0U;
    std::memcpy(&b, &value, 1U);
    hash = (hash ^ b) * kGeometryFnvPrime;
  } else if constexpr (sizeof(Value) == 2U) {
    uint16_t v = 0U;
    std::memcpy(&v, &value, 2U);
    if (v == 0U) {
      hash *= kGeometryFnvPrime2;
    } else if ((v >> 8U) == 0U) {
      hash = (hash ^ static_cast<uint8_t>(v)) * kGeometryFnvPrime2;
    } else {
      hash = (hash ^ static_cast<uint8_t>(v)) * kGeometryFnvPrime;
      hash = (hash ^ static_cast<uint8_t>(v >> 8U)) * kGeometryFnvPrime;
    }
  } else if constexpr (sizeof(Value) == 4U) {
    uint32_t v = 0U;
    std::memcpy(&v, &value, 4U);
    if (v == 0U) {
      hash *= kGeometryFnvPrime4;
    } else {
      hash = (hash ^ static_cast<uint8_t>(v)) * kGeometryFnvPrime;
      hash = (hash ^ static_cast<uint8_t>(v >> 8U)) * kGeometryFnvPrime;
      hash = (hash ^ static_cast<uint8_t>(v >> 16U)) * kGeometryFnvPrime;
      hash = (hash ^ static_cast<uint8_t>(v >> 24U)) * kGeometryFnvPrime;
    }
  } else if constexpr (sizeof(Value) == 8U) {
    uint64_t v = 0U;
    std::memcpy(&v, &value, 8U);
    if (v == 0U) {
      hash *= kGeometryFnvPrime8;
    } else {
      hash = (hash ^ static_cast<uint8_t>(v)) * kGeometryFnvPrime;
      hash = (hash ^ static_cast<uint8_t>(v >> 8U)) * kGeometryFnvPrime;
      hash = (hash ^ static_cast<uint8_t>(v >> 16U)) * kGeometryFnvPrime;
      hash = (hash ^ static_cast<uint8_t>(v >> 24U)) * kGeometryFnvPrime;
      const uint32_t hi = static_cast<uint32_t>(v >> 32U);
      if (hi == 0U) {
        hash *= kGeometryFnvPrime4;
      } else {
        hash = (hash ^ static_cast<uint8_t>(hi)) * kGeometryFnvPrime;
        hash = (hash ^ static_cast<uint8_t>(hi >> 8U)) * kGeometryFnvPrime;
        hash = (hash ^ static_cast<uint8_t>(hi >> 16U)) * kGeometryFnvPrime;
        hash = (hash ^ static_cast<uint8_t>(hi >> 24U)) * kGeometryFnvPrime;
      }
    }
  } else {
    const auto *bytes = reinterpret_cast<const uint8_t *>(&value);
    for (size_t index = 0; index < sizeof(Value); ++index) {
      hash = (hash ^ bytes[index]) * kGeometryFnvPrime;
    }
  }
}

uint64_t HashGeometryBytes(std::span<const uint8_t> bytes) {
  const uint64_t hash = HashSm3dlPicaSnapshot(bytes);
  return hash == 0U ? 1U : hash;
}

uint64_t DefaultFixedBindingHash() noexcept {
  static const uint64_t hash = [] {
    const std::array<float, 4> zeroOne{0.0F, 0.0F, 0.0F, 1.0F};
    std::array<uint8_t, sizeof(zeroOne)> bytes{};
    std::memcpy(bytes.data(), zeroOne.data(), sizeof(zeroOne));
    return HashGeometryBytes(bytes);
  }();
  return hash;
}

// Unowned aliasing shared_ptr (null control block) pointing to immortal static
// bytes: copying and destroying it across worker and render threads performs
// zero atomic refcount updates and zero guard checks.
const std::vector<uint8_t> kDefaultFixedBindingBytes = [] {
  const std::array<float, 4> zeroOne{0.0F, 0.0F, 0.0F, 1.0F};
  std::vector<uint8_t> bytes(sizeof(zeroOne));
  std::memcpy(bytes.data(), zeroOne.data(), sizeof(zeroOne));
  return bytes;
}();
const std::shared_ptr<const std::vector<uint8_t>> kDefaultFixedBindingShared(
    std::shared_ptr<void>{}, &kDefaultFixedBindingBytes);

uint16_t ComputeFullNonZeroLoaderMask(
    const std::array<Sm3dlPicaVertexLoaderState, 12>& loaders) noexcept {
    static_assert(offsetof(Sm3dlPicaVertexLoaderState, DataOffset) == 0U);
    static_assert(offsetof(Sm3dlPicaVertexLoaderState, PhysicalAddress) == 4U);
    static_assert(offsetof(Sm3dlPicaVertexLoaderState, ByteStride) == 8U);
    uint16_t mask = 0U;
    for (size_t i = 0; i < 12U; ++i) {
        const auto& loader = loaders[i];
        uint64_t addrPair = 0U;
        uint64_t lo = 0U;
        uint64_t hi = 0U;
        std::memcpy(&addrPair, &loader.DataOffset, 8U);
        std::memcpy(&lo, &loader.ByteStride, 8U);
        std::memcpy(&hi, &loader.ByteStride + 6U, 8U);
        hi >>= 16U;
        if ((addrPair | lo | hi) != 0U) {
            mask |= static_cast<uint16_t>(1U << i);
        }
    }
    return mask;
}

[[gnu::always_inline]] inline bool MatchesRasterSlot(
    const Sm3dlPicaVulkanCachedRasterState& slot,
    uint64_t meta,
    uint16_t nonZeroLoaderMask,
    const std::array<uint64_t, 5>& scalars,
    const std::array<uint64_t, 4>& regs64,
    const std::array<uint64_t, 6>& attrs64,
    const std::array<Sm3dlPicaVulkanCachedRasterState::LoaderWords, 12>&
        activeLoaders) noexcept {
    if (!slot.Valid || slot.Meta != meta) {
        return false;
    }
    const uint64_t diff =
        (slot.Scalars[0] ^ scalars[0]) | (slot.Scalars[1] ^ scalars[1]) |
        (slot.Scalars[2] ^ scalars[2]) | (slot.Scalars[3] ^ scalars[3]) |
        (slot.Scalars[4] ^ scalars[4]) |
        (slot.Regs100To107[0] ^ regs64[0]) |
        (slot.Regs100To107[1] ^ regs64[1]) |
        (slot.Regs100To107[2] ^ regs64[2]) |
        (slot.Regs100To107[3] ^ regs64[3]) |
        (slot.Attributes[0] ^ attrs64[0]) |
        (slot.Attributes[1] ^ attrs64[1]) |
        (slot.Attributes[2] ^ attrs64[2]) |
        (slot.Attributes[3] ^ attrs64[3]) |
        (slot.Attributes[4] ^ attrs64[4]) |
        (slot.Attributes[5] ^ attrs64[5]);
    if (diff != 0U) {
        return false;
    }
    if (nonZeroLoaderMask != 0U) {
        uint64_t loaderDiff = 0U;
        for (uint32_t m = nonZeroLoaderMask; m != 0U; m &= m - 1U) {
            const size_t i = static_cast<size_t>(std::countr_zero(m));
            loaderDiff |= (slot.Loaders[i].Lo ^ activeLoaders[i].Lo) |
                          (slot.Loaders[i].Hi ^ activeLoaders[i].Hi);
        }
        if (loaderDiff != 0U) {
            return false;
        }
    }
    return true;
}

[[gnu::always_inline]] inline uint64_t ResolvePipelineId(
    Sm3dlPicaVulkanShaderSourceCache::L1Tables& l1,
    size_t pipelineMask,
    uint64_t vertexProgramId,
    uint64_t fragmentProgramId,
    uint64_t rasterId) noexcept {
    constexpr uint64_t kMul1 = 0x9E3779B97F4A7C15ULL;
    constexpr uint64_t kMul2 = 0xBF58476D1CE4E5B9ULL;
    const uint64_t ph =
        MixPlanHash64(vertexProgramId ^ (fragmentProgramId * kMul1) ^
                      (rasterId * kMul2));
    auto& pSlot = l1.PipelineIdCache[ph & pipelineMask];
    if (pSlot.PipelineId != 0U &&
        pSlot.VertexProgramId == vertexProgramId &&
        pSlot.FragmentProgramId == fragmentProgramId &&
        pSlot.RasterStateId == rasterId) {
        return pSlot.PipelineId;
    }
    const uint64_t id = BuildSm3dlPicaCanonicalPipelineId(
        vertexProgramId, fragmentProgramId, rasterId);
    pSlot = {vertexProgramId, fragmentProgramId, rasterId, id};
    return id;
}

void ResolveRasterAndPipelineIds(
    const Sm3dlPicaDrawPacket& packet,
    const Sm3dlPicaDecodedDrawState& state,
    uint64_t vertexProgramId,
    uint64_t fragmentProgramId,
    Sm3dlPicaVulkanShaderSourceCache::L1Tables& l1,
    bool useNewCaches,
    uint64_t& rasterStateIdOut,
    uint64_t& pipelineIdOut,
    uint16_t* fullNonZeroLoaderMaskOut = nullptr) {
    static_assert(std::endian::native == std::endian::little);
    static_assert(sizeof(Sm3dlPicaVertexAttributeState) == 3U &&
                  alignof(Sm3dlPicaVertexAttributeState) == 1U);
    static_assert(sizeof(state.VertexInput.Attributes) == 48U);
    static_assert(offsetof(Sm3dlPicaVertexLoaderState, DataOffset) == 0U);
    static_assert(offsetof(Sm3dlPicaVertexLoaderState, PhysicalAddress) == 4U);
    static_assert(offsetof(Sm3dlPicaVertexLoaderState, ByteStride) == 8U);
    static_assert(offsetof(Sm3dlPicaVertexLoaderState, ComponentCount) ==
                  offsetof(Sm3dlPicaVertexLoaderState, ByteStride) + 1U);
    static_assert(offsetof(Sm3dlPicaVertexLoaderState, Components) ==
                  offsetof(Sm3dlPicaVertexLoaderState, ByteStride) + 2U);
    static_assert(offsetof(Sm3dlPicaVertexLoaderState, Components) + 12U ==
                  offsetof(Sm3dlPicaVertexLoaderState, ByteStride) + 14U);
    static_assert(offsetof(Sm3dlPicaOutputMergerState, ColorWriteMask) == 1U);
    static_assert(offsetof(Sm3dlPicaOutputMergerState, LogicOperation) == 2U);
    static_assert(offsetof(Sm3dlPicaOutputMergerState, Depth) == 3U);
    static_assert(offsetof(Sm3dlPicaDepthState, WriteEnabled) == 1U &&
                  offsetof(Sm3dlPicaDepthState, Compare) == 2U);
    static_assert(offsetof(Sm3dlPicaOutputMergerState, Stencil) == 6U);
    static_assert(offsetof(Sm3dlPicaStencilState, Compare) == 1U &&
                  offsetof(Sm3dlPicaStencilState, CompareMask) == 3U &&
                  offsetof(Sm3dlPicaStencilState, WriteMask) == 4U &&
                  offsetof(Sm3dlPicaStencilState, Fail) == 5U &&
                  offsetof(Sm3dlPicaStencilState, DepthFail) == 6U &&
                  offsetof(Sm3dlPicaStencilState, Pass) == 7U);
    static_assert(offsetof(Sm3dlPicaBlendState, ColorEquation) == 1U &&
                  offsetof(Sm3dlPicaBlendState, AlphaEquation) == 2U &&
                  offsetof(Sm3dlPicaBlendState, SourceColor) == 3U &&
                  offsetof(Sm3dlPicaBlendState, DestinationColor) == 4U &&
                  offsetof(Sm3dlPicaBlendState, SourceAlpha) == 5U &&
                  offsetof(Sm3dlPicaBlendState, DestinationAlpha) == 6U);
    static_assert(offsetof(Sm3dlPicaFramebufferState, DepthFormat) ==
                  offsetof(Sm3dlPicaFramebufferState, ColorFormat) + 1U);
    static_assert(offsetof(Sm3dlPicaFramebufferState, Flipped) ==
                  offsetof(Sm3dlPicaFramebufferState, ColorFormat) + 2U);
    static_assert(offsetof(Sm3dlPicaFramebufferState, ColorWriteEnabled) ==
                  offsetof(Sm3dlPicaFramebufferState, ColorFormat) + 3U);
    static_assert(offsetof(Sm3dlPicaTextureState, WrapT) ==
                  offsetof(Sm3dlPicaTextureState, WrapS) + 1U);
    static_assert(offsetof(Sm3dlPicaTextureState, MinLinear) ==
                  offsetof(Sm3dlPicaTextureState, WrapS) + 2U);
    static_assert(offsetof(Sm3dlPicaTextureState, MagLinear) ==
                  offsetof(Sm3dlPicaTextureState, WrapS) + 3U);

    const uint32_t* page8 = packet.Registers.PageData(0x100U >> 5U);
    std::array<uint64_t, 4> regs64;
    std::memcpy(regs64.data(), page8, sizeof(regs64));

    uint64_t om0 = 0U;
    std::memcpy(&om0, &state.OutputMerger.FragmentOperationMode, 8U);
    uint32_t blLo = 0U;
    uint16_t blMid = 0U;
    std::memcpy(&blLo, &state.OutputMerger.Blend.Enabled, 4U);
    std::memcpy(&blMid, &state.OutputMerger.Blend.DestinationColor, 2U);
    uint32_t stLo = 0U;
    std::memcpy(&stLo, &state.OutputMerger.Stencil.CompareMask, 4U);
    uint32_t fbLo = 0U;
    std::memcpy(&fbLo, &state.Framebuffer.ColorFormat, 4U);
    uint32_t t0 = 0U;
    uint32_t t1 = 0U;
    uint32_t t2 = 0U;
    std::memcpy(&t0, &state.Textures[0].WrapS, 4U);
    std::memcpy(&t1, &state.Textures[1].WrapS, 4U);
    std::memcpy(&t2, &state.Textures[2].WrapS, 4U);

    const std::array<uint64_t, 5> scalars{
        om0,
        static_cast<uint64_t>(blLo) |
            (static_cast<uint64_t>(blMid) << 32U) |
            (static_cast<uint64_t>(
                 static_cast<uint8_t>(state.OutputMerger.Blend.DestinationAlpha))
             << 48U) |
            (static_cast<uint64_t>(static_cast<uint8_t>(state.Topology)) << 56U),
        static_cast<uint64_t>(stLo) |
            (static_cast<uint64_t>(
                 static_cast<uint8_t>(state.OutputMerger.Stencil.Pass))
             << 32U) |
            (static_cast<uint64_t>(
                 state.Framebuffer.DepthStencilWriteEnabled ? 1U : 0U)
             << 40U) |
            (static_cast<uint64_t>(state.VertexInput.AttributeCount) << 48U) |
            (static_cast<uint64_t>(static_cast<uint8_t>(state.CullMode)) << 56U),
        static_cast<uint64_t>(fbLo) | (static_cast<uint64_t>(t2) << 32U),
        static_cast<uint64_t>(t0) | (static_cast<uint64_t>(t1) << 32U),
    };

    std::array<uint64_t, 6> attrs64;
    std::memcpy(attrs64.data(), state.VertexInput.Attributes.data(),
                sizeof(attrs64));

    std::array<Sm3dlPicaVulkanCachedRasterState::LoaderWords, 12> activeLoaders;
    uint16_t nonZeroLoaderMask = 0U;
    uint32_t addrNonZeroMask = 0U;
    for (size_t i = 0; i < 12U; ++i) {
        const auto& loader = state.VertexInput.Loaders[i];
        const uint8_t* ptr = &loader.ByteStride;
        uint64_t addrPair = 0U;
        uint64_t lo = 0U;
        uint64_t hi = 0U;
        std::memcpy(&addrPair, &loader.DataOffset, 8U);
        std::memcpy(&lo, ptr, 8U);
        std::memcpy(&hi, ptr + 6U, 8U);
        hi >>= 16U;
        addrNonZeroMask |= static_cast<uint32_t>(addrPair != 0U) << i;
        if ((lo | hi) != 0U) {
            nonZeroLoaderMask |= static_cast<uint16_t>(1U << i);
            activeLoaders[i] = {lo, hi};
        }
    }
    if (fullNonZeroLoaderMaskOut != nullptr) {
        *fullNonZeroLoaderMaskOut =
            static_cast<uint16_t>(nonZeroLoaderMask | addrNonZeroMask);
    }

    const uint64_t meta =
        static_cast<uint64_t>(nonZeroLoaderMask) |
        (static_cast<uint64_t>(state.VertexInput.Indexed ? 1U : 0U) << 16U) |
        (static_cast<uint64_t>(state.VertexInput.IndicesAre16Bit ? 1U : 0U) << 17U) |
        (static_cast<uint64_t>(static_cast<uint8_t>(state.Scissor.Mode)) << 24U);

    const size_t pipelineMask =
        useNewCaches
            ? (Sm3dlPicaVulkanShaderSourceCache::kPipelineIdCacheSlots - 1U)
            : 63U;

    const uint32_t activeRasterSlots = static_cast<uint32_t>(
        useNewCaches ? Sm3dlPicaVulkanShaderSourceCache::kRasterCacheSlots
                     : Sm3dlPicaVulkanShaderSourceCache::kRasterCacheSets);
    if (l1.LastRasterSlot < activeRasterSlots) {
        const auto& lastSlot = l1.RasterStateCache[l1.LastRasterSlot];
        if (MatchesRasterSlot(lastSlot, meta, nonZeroLoaderMask, scalars, regs64,
                              attrs64, activeLoaders)) {
            rasterStateIdOut = lastSlot.RasterStateId;
            pipelineIdOut = ResolvePipelineId(
                l1, pipelineMask, vertexProgramId, fragmentProgramId,
                rasterStateIdOut);
            return;
        }
    }

    constexpr uint64_t kMul = 0x9E3779B97F4A7C15ULL;
    uint64_t h0 = (0x243F6A8885A308D3ULL ^ scalars[0]) * kMul;
    uint64_t h1 = (0x13198A2E03707344ULL ^ scalars[1]) * kMul;
    uint64_t h2 = (0xA4093822299F31D0ULL ^ scalars[2]) * kMul;
    uint64_t h3 = (0x082EFA98EC4E6C89ULL ^ scalars[3]) * kMul;
    h0 = (h0 ^ scalars[4]) * kMul;
    h1 = (h1 ^ regs64[0]) * kMul;
    h2 = (h2 ^ regs64[1]) * kMul;
    h3 = (h3 ^ regs64[2]) * kMul;
    h0 = (h0 ^ regs64[3]) * kMul;
    h1 = (h1 ^ attrs64[0]) * kMul;
    h2 = (h2 ^ attrs64[1]) * kMul;
    h3 = (h3 ^ attrs64[2]) * kMul;
    h0 = (h0 ^ attrs64[3]) * kMul;
    h1 = (h1 ^ attrs64[4]) * kMul;
    h2 = (h2 ^ attrs64[5]) * kMul;
    for (uint32_t m = nonZeroLoaderMask; m != 0U; m &= m - 1U) {
        const size_t i = static_cast<size_t>(std::countr_zero(m));
        h1 = (h1 ^ activeLoaders[i].Lo ^ (static_cast<uint64_t>(i) << 56U)) * kMul;
        h2 = (h2 ^ activeLoaders[i].Hi) * kMul;
    }
    const uint64_t h = (h0 ^ (h1 >> 17U)) ^ (h2 * 0xBF58476D1CE4E5B9ULL) ^
                       ((h3 ^ meta) * 0x94D049BB133111EBULL);

    constexpr size_t kSets = Sm3dlPicaVulkanShaderSourceCache::kRasterCacheSets;
    const size_t setIdx = static_cast<size_t>(MixPlanHash64(h) & (kSets - 1U));
    const uint32_t way0Idx = static_cast<uint32_t>(setIdx);
    auto& slot0 = l1.RasterStateCache[way0Idx];
    if (MatchesRasterSlot(slot0, meta, nonZeroLoaderMask, scalars, regs64,
                          attrs64, activeLoaders)) {
        if (useNewCaches) {
            l1.RasterSetNextVictim[setIdx] = 1U;
        }
        l1.LastRasterSlot = way0Idx;
        rasterStateIdOut = slot0.RasterStateId;
        pipelineIdOut = ResolvePipelineId(l1, pipelineMask, vertexProgramId,
                                          fragmentProgramId, rasterStateIdOut);
        return;
    }
    uint32_t slotIdx = way0Idx;
    if (useNewCaches) {
        const uint32_t way1Idx = static_cast<uint32_t>(setIdx + kSets);
        auto& slot1 = l1.RasterStateCache[way1Idx];
        if (MatchesRasterSlot(slot1, meta, nonZeroLoaderMask, scalars, regs64,
                              attrs64, activeLoaders)) {
            l1.RasterSetNextVictim[setIdx] = 0U;
            l1.LastRasterSlot = way1Idx;
            rasterStateIdOut = slot1.RasterStateId;
            pipelineIdOut = ResolvePipelineId(
                l1, pipelineMask, vertexProgramId, fragmentProgramId,
                rasterStateIdOut);
            return;
        }
        const uint32_t victimWay =
            !slot0.Valid ? 0U
            : !slot1.Valid ? 1U
            : static_cast<uint32_t>(l1.RasterSetNextVictim[setIdx] & 1U);
        l1.RasterSetNextVictim[setIdx] = static_cast<uint8_t>(1U - victimWay);
        slotIdx = victimWay == 0U ? way0Idx : way1Idx;
    }
    auto& slot = l1.RasterStateCache[slotIdx];
    rasterStateIdOut = BuildSm3dlPicaCanonicalRasterStateId(packet, state);
    pipelineIdOut = ResolvePipelineId(l1, pipelineMask, vertexProgramId,
                                      fragmentProgramId, rasterStateIdOut);
    slot.Valid = true;
    slot.Meta = meta;
    slot.RasterStateId = rasterStateIdOut;
    slot.Scalars = scalars;
    slot.Regs100To107 = regs64;
    slot.Attributes = attrs64;
    for (uint32_t m = nonZeroLoaderMask; m != 0U; m &= m - 1U) {
        const size_t i = static_cast<size_t>(std::countr_zero(m));
        slot.Loaders[i] = activeLoaders[i];
    }
    l1.LastRasterSlot = slotIdx;
}

bool ResolveTextureContentIdentity(
    Sm3dlPicaVulkanTextureBinding& texture, std::string* error) {
    const auto bytes = texture.ResolvedNativeBytes();
    if (bytes.empty()) {
        SetError(error, "native PICA texture identity has no payload");
        return false;
    }
    if (!texture.CopyReferences.empty()) {
        texture.NativeContentHash = texture.NativeBaseLevelContentHash = 0U;
        texture.NativeContentHashAvailable = texture.NativeBaseLevelContentHashAvailable = false;
        return true;
    }
    if (!texture.NativeContentHashAvailable) {
        texture.NativeContentHash = HashGeometryBytes(bytes);
        texture.NativeContentHashAvailable = true;
    }
    const auto baseLevelBytes =
        Sm3dlPicaTextureMipLevelByteSize(texture.State, 0U);
    if (!baseLevelBytes.has_value() || *baseLevelBytes > bytes.size()) {
        SetError(error, "native PICA texture base mip is truncated");
        return false;
    }
    if (texture.NativeBaseLevelContentHashAvailable) {
        return true;
    }
    // The resource snapshot already owns an authoritative hash for the full
    // native payload.  With a single mip the base level is that same payload,
    // so avoid hashing every texture byte again for every draw plan.
    texture.NativeBaseLevelContentHash =
        *baseLevelBytes == bytes.size()
            ? texture.NativeContentHash
            : HashGeometryBytes(bytes.first(*baseLevelBytes));
    texture.NativeBaseLevelContentHashAvailable = true;
    return true;
}

void FinalizeGeometryContract(
    Sm3dlPicaVulkanDrawPlan &plan,
    Sm3dlPicaPrimitiveTopology topology,
    Sm3dlPicaVulkanShaderSourceCache::L1Tables *l1 = nullptr,
    bool useNewCaches = false) {
  const size_t indexByteSize = plan.Indexed ? plan.ResolvedIndexBytes().size() : 0U;
  auto computeVersion = [&](uint64_t &finalVersionOut, bool &versionAvailableOut) {
    uint64_t version = kGeometryFnvOffset;
    bool versionAvailable = true;
    HashGeometryValue(version, plan.Indexed);
    for (const auto &binding : plan.VertexBindings) {
      if (!binding.ContentVersionAvailable) {
        versionAvailable = false;
      } else {
        HashGeometryValue(version, binding.ContentVersion);
      }
    }
    if (plan.Indexed) {
      if (!plan.IndexContentVersionAvailable) {
        versionAvailable = false;
      } else {
        HashGeometryValue(version, plan.IndexContentVersion);
      }
    }
    finalVersionOut = version == 0U ? 1U : version;
    versionAvailableOut = versionAvailable;
  };

  if (l1 != nullptr && plan.VertexBindings.size() <= 4U &&
      plan.VertexAttributes.size() == 16U) {
    static_assert(16U * sizeof(Sm3dlPicaVulkanVertexAttribute) == 96U);
    uint64_t h = (static_cast<uint64_t>(plan.VertexCount) << 32U) ^
                 static_cast<uint64_t>(static_cast<uint32_t>(plan.BaseVertex)) ^
                 (static_cast<uint64_t>(plan.IndexPhysicalAddress) << 13U) ^
                 (static_cast<uint64_t>(indexByteSize) << 7U) ^
                 (static_cast<uint64_t>(static_cast<uint8_t>(topology)) << 3U) ^
                 (plan.Indexed ? 1ULL : 0ULL) ^
                 (plan.IndicesAre16Bit ? 2ULL : 0ULL);
    size_t bSizes[4];
    uint64_t bVersions[4];
    uint8_t bAvailMask = 0U;
    const size_t bcount = plan.VertexBindings.size();
    constexpr uint64_t kMul = 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < bcount; ++i) {
      const auto &b = plan.VertexBindings[i];
      const size_t bsize = b.ResolvedBytes().size();
      bSizes[i] = bsize;
      if (b.ContentVersionAvailable) {
        bAvailMask |= static_cast<uint8_t>(1U << i);
        bVersions[i] = b.ContentVersion;
      } else {
        bVersions[i] = 0U;
      }
      h = (h ^ ((static_cast<uint64_t>(b.SourcePhysicalAddress) << 32U) ^
                (static_cast<uint64_t>(bsize) << 16U) ^
                (static_cast<uint64_t>(b.ByteStride) << 4U) ^ b.Binding)) *
          kMul;
    }
    const size_t geomMask =
        useNewCaches
            ? (Sm3dlPicaVulkanShaderSourceCache::kGeometryIdentityCacheSlots - 1U)
            : 63U;
    auto &slot = l1->GeometryIdentityCache[MixPlanHash64(h) & geomMask];
    bool hit = slot.Valid &&
               slot.VertexCount == plan.VertexCount &&
               slot.BaseVertex == plan.BaseVertex &&
               slot.BindingCount == bcount &&
               slot.Indexed == plan.Indexed &&
               slot.IndicesAre16Bit == plan.IndicesAre16Bit &&
               slot.Topology == static_cast<uint8_t>(topology) &&
               (!plan.Indexed || (slot.IndexPhysicalAddress == plan.IndexPhysicalAddress &&
                                  slot.IndexByteSize == indexByteSize));
    if (hit) {
      for (size_t i = 0; i < bcount; ++i) {
        const auto &b = plan.VertexBindings[i];
        const auto &sb = slot.Bindings[i];
        if (sb.SourcePhysicalAddress != b.SourcePhysicalAddress ||
            sb.ByteSize != bSizes[i] ||
            sb.ByteStride != b.ByteStride ||
            sb.Binding != b.Binding ||
            sb.InputRate != b.InputRate) {
          hit = false;
          break;
        }
      }
    }
    if (hit && Sm3dlPicaBytesEqualFixed16<96U>(slot.Attributes.data(),
                                               plan.VertexAttributes.data())) {
      bool versionHit =
          slot.LastVersionValid &&
          slot.LastBindingVersionAvailMask == bAvailMask &&
          (!plan.Indexed ||
           (slot.LastIndexVersionAvailable == plan.IndexContentVersionAvailable &&
            (!plan.IndexContentVersionAvailable ||
             slot.LastIndexContentVersion == plan.IndexContentVersion)));
      if (versionHit) {
        uint64_t vDiff = 0U;
        for (size_t i = 0; i < bcount; ++i) {
          if ((bAvailMask & static_cast<uint8_t>(1U << i)) != 0U) {
            vDiff |= slot.LastBindingContentVersions[i] ^ bVersions[i];
          }
        }
        versionHit = vDiff == 0U;
      }
      plan.GeometryIdentity = slot.GeometryIdentity;
      if (versionHit) {
        plan.GeometryContentVersion = slot.LastGeometryContentVersion;
        plan.GeometryIdentityAvailable = slot.LastVersionAvailable;
        return;
      }
      uint64_t finalVersion = 0U;
      bool versionAvailable = false;
      computeVersion(finalVersion, versionAvailable);
      slot.LastVersionValid = true;
      slot.LastVersionAvailable = versionAvailable;
      slot.LastIndexVersionAvailable = plan.IndexContentVersionAvailable;
      slot.LastBindingVersionAvailMask = bAvailMask;
      slot.LastIndexContentVersion = plan.IndexContentVersion;
      for (size_t i = 0; i < bcount; ++i) {
        slot.LastBindingContentVersions[i] = bVersions[i];
      }
      slot.LastGeometryContentVersion = finalVersion;
      plan.GeometryContentVersion = finalVersion;
      plan.GeometryIdentityAvailable = versionAvailable;
      return;
    }

    uint64_t identity = kGeometryFnvOffset;
    HashGeometryValue(identity, plan.Indexed);
    HashGeometryValue(identity, plan.IndicesAre16Bit);
    HashGeometryValue(identity, plan.BaseVertex);
    HashGeometryValue(identity, plan.VertexCount);
    HashGeometryValue(identity, topology);
    for (size_t i = 0; i < bcount; ++i) {
      const auto &b = plan.VertexBindings[i];
      HashGeometryValue(identity, b.Binding);
      HashGeometryValue(identity, b.ByteStride);
      HashGeometryValue(identity, b.InputRate);
      HashGeometryValue(identity, b.SourcePhysicalAddress);
      HashGeometryValue(identity, bSizes[i]);
    }
    for (const auto &attribute : plan.VertexAttributes) {
      identity = (identity ^ attribute.Location) * kGeometryFnvPrime;
      identity = (identity ^ attribute.Binding) * kGeometryFnvPrime;
      identity = (identity ^ static_cast<uint8_t>(attribute.Format)) * kGeometryFnvPrime;
      identity = (identity ^ attribute.ComponentCount) * kGeometryFnvPrime;
      const uint16_t off = attribute.ByteOffset;
      if (off == 0U) {
        identity *= kGeometryFnvPrime2;
      } else {
        identity = (identity ^ static_cast<uint8_t>(off)) * kGeometryFnvPrime;
        identity = (identity ^ static_cast<uint8_t>(off >> 8U)) * kGeometryFnvPrime;
      }
    }
    if (plan.Indexed) {
      HashGeometryValue(identity, plan.IndexPhysicalAddress);
      HashGeometryValue(identity, indexByteSize);
    }
    const uint64_t finalIdentity = identity == 0U ? 1U : identity;
    uint64_t finalVersion = 0U;
    bool versionAvailable = false;
    computeVersion(finalVersion, versionAvailable);
    slot.Valid = true;
    slot.Indexed = plan.Indexed;
    slot.IndicesAre16Bit = plan.IndicesAre16Bit;
    slot.Topology = static_cast<uint8_t>(topology);
    slot.BindingCount = static_cast<uint8_t>(bcount);
    slot.BaseVertex = plan.BaseVertex;
    slot.VertexCount = plan.VertexCount;
    slot.IndexPhysicalAddress = plan.IndexPhysicalAddress;
    slot.IndexByteSize = indexByteSize;
    for (size_t i = 0; i < bcount; ++i) {
      const auto &b = plan.VertexBindings[i];
      slot.Bindings[i] = {b.Binding, b.InputRate, b.ByteStride,
                          b.SourcePhysicalAddress, bSizes[i]};
    }
    std::memcpy(slot.Attributes.data(), plan.VertexAttributes.data(),
                16U * sizeof(Sm3dlPicaVulkanVertexAttribute));
    slot.GeometryIdentity = finalIdentity;
    slot.LastVersionValid = true;
    slot.LastVersionAvailable = versionAvailable;
    slot.LastIndexVersionAvailable = plan.IndexContentVersionAvailable;
    slot.LastBindingVersionAvailMask = bAvailMask;
    slot.LastIndexContentVersion = plan.IndexContentVersion;
    for (size_t i = 0; i < bcount; ++i) {
      slot.LastBindingContentVersions[i] = bVersions[i];
    }
    slot.LastGeometryContentVersion = finalVersion;
    plan.GeometryIdentity = finalIdentity;
    plan.GeometryContentVersion = finalVersion;
    plan.GeometryIdentityAvailable = versionAvailable;
    return;
  }

  uint64_t finalVersion = 0U;
  bool versionAvailable = false;
  computeVersion(finalVersion, versionAvailable);
  uint64_t identity = kGeometryFnvOffset;
  HashGeometryValue(identity, plan.Indexed);
  HashGeometryValue(identity, plan.IndicesAre16Bit);
  HashGeometryValue(identity, plan.BaseVertex);
  HashGeometryValue(identity, plan.VertexCount);
  HashGeometryValue(identity, topology);
  for (const auto &binding : plan.VertexBindings) {
    const auto bytes = binding.ResolvedBytes();
    HashGeometryValue(identity, binding.Binding);
    HashGeometryValue(identity, binding.ByteStride);
    HashGeometryValue(identity, binding.InputRate);
    HashGeometryValue(identity, binding.SourcePhysicalAddress);
    HashGeometryValue(identity, bytes.size());
  }
  for (const auto &attribute : plan.VertexAttributes) {
    identity = (identity ^ attribute.Location) * kGeometryFnvPrime;
    identity = (identity ^ attribute.Binding) * kGeometryFnvPrime;
    identity = (identity ^ static_cast<uint8_t>(attribute.Format)) * kGeometryFnvPrime;
    identity = (identity ^ attribute.ComponentCount) * kGeometryFnvPrime;
    const uint16_t off = attribute.ByteOffset;
    if (off == 0U) {
      identity *= kGeometryFnvPrime2;
    } else {
      identity = (identity ^ static_cast<uint8_t>(off)) * kGeometryFnvPrime;
      identity = (identity ^ static_cast<uint8_t>(off >> 8U)) * kGeometryFnvPrime;
    }
  }
  if (plan.Indexed) {
    HashGeometryValue(identity, plan.IndexPhysicalAddress);
    HashGeometryValue(identity, indexByteSize);
  }
  plan.GeometryIdentity = identity == 0U ? 1U : identity;
  plan.GeometryContentVersion = finalVersion;
  plan.GeometryIdentityAvailable = versionAvailable;
}

template <typename T>
inline void AssignSharedPtr(std::shared_ptr<T>& dst,
                            const std::shared_ptr<T>& src) noexcept {
    if (dst.get() != src.get()) {
        dst = src;
    }
}

template <bool ConsumeResources, bool PreparationOnly = false,
          bool CopyState = true, typename Submission>
bool BuildSm3dlPicaVulkanDrawPlanImpl(
    Submission& submission,
    Sm3dlPicaVulkanDrawPlan& plan, std::string* error,
    Sm3dlPicaVulkanShaderSourceCache* shaderCache) {
    if (!plan.VertexShader.Source.empty()) plan.VertexShader.Source.clear();
    if (!plan.FragmentShader.Source.empty()) plan.FragmentShader.Source.clear();
    if (!plan.VertexBindings.empty()) plan.VertexBindings.clear();
    plan.VertexAttributes.clear();
    if (!plan.IndexBytes.empty()) plan.IndexBytes.clear();
    if (!plan.Textures.empty()) plan.Textures.clear();
    if (plan.Deferred != nullptr) plan.Deferred.reset();
    struct ResetPlanOnFailure {
        Sm3dlPicaVulkanDrawPlan& Plan;
        bool Succeeded = false;
        ~ResetPlanOnFailure() {
            if (!Succeeded) {
                Plan = {};
            }
        }
    } failureGuard{plan};
    const bool geometryShaderEnabled =
        submission.State.ShaderInterface.GeometryShaderEnabled;
    Sm3dlPicaGeometryPipelineConfig gsConfig{};
    if (geometryShaderEnabled) {
        gsConfig = DecodeSm3dlPicaGeometryPipelineConfig(
            submission.Packet.Registers);
    }
    const bool minimalPlan =
        shaderCache != nullptr && shaderCache->MinimalPlan;
    uint16_t activeLoaderMask = 0U;
    uint16_t fullNonZeroLoaderMask = 0x0FFFU;
    if constexpr (ConsumeResources) {
        if (minimalPlan) {
            fullNonZeroLoaderMask = 0U;
        }
    }
    for (size_t i = 0; i < submission.State.VertexInput.Loaders.size(); ++i) {
        const auto& loader = submission.State.VertexInput.Loaders[i];
        if (loader.ComponentCount != 0U && loader.ByteStride != 0U) {
            activeLoaderMask |= static_cast<uint16_t>(1U << i);
            if constexpr (ConsumeResources) {
                if (minimalPlan) {
                    fullNonZeroLoaderMask |= static_cast<uint16_t>(1U << i);
                }
            }
        } else if constexpr (ConsumeResources) {
            if (minimalPlan) {
                uint64_t addrPair = 0U;
                uint64_t lo = 0U;
                uint64_t hi = 0U;
                std::memcpy(&addrPair, &loader.DataOffset, 8U);
                std::memcpy(&lo, &loader.ByteStride, 8U);
                std::memcpy(&hi, &loader.ByteStride + 6U, 8U);
                if ((addrPair | lo | (hi >> 16U)) != 0U) {
                    fullNonZeroLoaderMask |= static_cast<uint16_t>(1U << i);
                }
            }
        }
    }
    plan.VertexBindings.reserve(
        static_cast<size_t>(std::popcount(activeLoaderMask)) + 1U);
    // Only the enabled units: a draw without textures allocates nothing here.
    uint8_t enabledTextureMask = 0U;
    for (size_t i = 0; i < submission.State.Textures.size(); ++i) {
        if (submission.State.Textures[i].Enabled) {
            enabledTextureMask |= static_cast<uint8_t>(1U << i);
        }
    }
    if (enabledTextureMask != 0U) {
        plan.Textures.reserve(
            static_cast<size_t>(std::popcount(enabledTextureMask)));
    }

    uint64_t vertexShaderKey = 0;
    uint64_t canonicalVertexProgramId = 0;
    const auto& packet = submission.Packet;
    const uint64_t regSlabId = packet.Registers.ImmutableSlabId();
    const bool useNewCaches =
        shaderCache != nullptr && Fast::PicaAbCycle::UseNewCaches();
    auto* l1 = shaderCache != nullptr ? &shaderCache->L1.Ensure() : nullptr;
    const bool parametricVertex =
        shaderCache != nullptr &&
        shaderCache->TevMode == Sm3dlPicaTevMode::Parametric;
    const bool canonicalizeNormquat =
        StarboardCtr::GetTitleIdentity().CanonicalizeVertexNormalQuaternion;
    const bool biasTexcoordV =
        StarboardCtr::GetTitleIdentity().ExactPicaBottomUpTexcoordV;
    const uint16_t vertDialectFlags = static_cast<uint16_t>(
        (canonicalizeNormquat ? Fast::Deko3d::kShaderDialectCanonicalizeNormquat : 0U) |
        (biasTexcoordV ? Fast::Deko3d::kShaderDialectBiasTexcoordV : 0U) |
        (parametricVertex ? Fast::Deko3d::kShaderDialectParametric : 0U));
    const uint16_t posOnlyDialectFlags = static_cast<uint16_t>(
        vertDialectFlags | Fast::Deko3d::kShaderDialectPositionOnly);
    const auto clearVertexSpecializationFields = [&]() noexcept {
        plan.VertexShader.PositionOnlyStateKey = 0U;
        plan.VertexShader.PositionOnlyPrewarmedDkshKey = 0U;
        plan.VertexShader.PositionOnlyPrewarmedUsedUniformBytes = 0U;
        plan.VertexShader.PositionOnlyDialectFlags = 0U;
        plan.VertexShader.PositionOnlySourceIdentity = {};
        plan.VertexShader.UsedBoolMask = 0U;
        plan.VertexShader.UsesAddressRegister = false;
        plan.VertexShader.CodeWords = 0U;
        if (plan.VertexShader.Blueprint != nullptr) {
            plan.VertexShader.Blueprint.reset();
        }
        if (plan.SharedPositionOnlyVertexShaderSource != nullptr) {
            plan.SharedPositionOnlyVertexShaderSource.reset();
        }
    };
    Sm3dlPicaVulkanCachedVertexStructuralState* vertexEntry = nullptr;
    if (geometryShaderEnabled) {
        clearVertexSpecializationFields();
        vertexShaderKey = ComputeSm3dlPicaGeometryPassthroughVertexKey(
            gsConfig, canonicalizeNormquat, biasTexcoordV);
        canonicalVertexProgramId = vertexShaderKey;
        const auto cachedVertex =
            shaderCache != nullptr
                ? shaderCache->VertexSources.find(vertexShaderKey)
                : decltype(shaderCache->VertexSources.find(vertexShaderKey)){};
        if (shaderCache != nullptr &&
            cachedVertex != shaderCache->VertexSources.end()) {
            plan.VertexShader.StateKey = vertexShaderKey;
            plan.VertexShader.PrewarmedDkshKey = 0U;
            plan.VertexShader.PrewarmedUsedUniformBytes = 0U;
            plan.VertexShader.DialectFlags = vertDialectFlags;
            AssignSharedPtr(plan.SharedVertexShaderSource,
                            cachedVertex->second.Source);
            AssignSharedPtr(plan.SharedFallbackVertexShaderSource,
                            cachedVertex->second.FallbackSource);
            plan.VertexShader.SourceIdentity = cachedVertex->second.Identity;
            const auto cachedTemporal =
                shaderCache->VertexTemporalPrograms.find(vertexShaderKey);
            if (cachedTemporal != shaderCache->VertexTemporalPrograms.end()) {
                AssignSharedPtr(plan.VertexShader.TemporalProgram,
                                cachedTemporal->second);
            } else if (plan.VertexShader.TemporalProgram != nullptr) {
                plan.VertexShader.TemporalProgram.reset();
            }
            plan.VertexShader.Uniforms = {};
            plan.VertexShader.Uniforms.FlipViewport =
                submission.State.Framebuffer.Flipped ? 1 : 0;
            plan.VertexFloatUniformNonZeroPageMask = 0U;
            ++shaderCache->VertexHits;
        } else {
            GenerateSm3dlPicaGeometryPassthroughVertexShader(
                gsConfig, submission.State.Framebuffer.Flipped,
                plan.VertexShader, canonicalizeNormquat, biasTexcoordV);
            plan.VertexShader.PrewarmedDkshKey = 0U;
            plan.VertexShader.PrewarmedUsedUniformBytes = 0U;
            plan.VertexShader.DialectFlags = vertDialectFlags;
            plan.VertexFloatUniformNonZeroPageMask = 0U;
            std::shared_ptr<const std::string> fallbackSource;
            if (canonicalizeNormquat || biasTexcoordV) {
                std::string fallbackGlsl = plan.VertexShader.Source;
                bool fallbackChanged = false;
                if (biasTexcoordV) {
                    std::string unbiased =
                        BuildSm3dlPicaUnbiasedTexcoordVVertexFallbackSource(
                            fallbackGlsl);
                    if (!unbiased.empty()) {
                        fallbackGlsl = std::move(unbiased);
                        fallbackChanged = true;
                    }
                }
                if (canonicalizeNormquat) {
                    std::string nonCanon =
                        BuildSm3dlPicaNonCanonicalizedVertexFallbackSource(
                            fallbackGlsl);
                    if (!nonCanon.empty()) {
                        fallbackGlsl = std::move(nonCanon);
                        fallbackChanged = true;
                    }
                }
                if (fallbackChanged) {
                    fallbackSource = std::make_shared<const std::string>(
                        std::move(fallbackGlsl));
                }
            }
            if (shaderCache != nullptr) {
                plan.SharedVertexShaderSource =
                    std::make_shared<const std::string>(
                        std::move(plan.VertexShader.Source));
                plan.SharedFallbackVertexShaderSource = fallbackSource;
                shaderCache->VertexSources.emplace(
                    plan.VertexShader.StateKey,
                    Sm3dlPicaVulkanCachedShaderSource{
                        plan.SharedVertexShaderSource,
                        plan.VertexShader.SourceIdentity,
                        fallbackSource,
                        0U,
                        0U,
                        vertDialectFlags,
                        0U,
                        0U});
                shaderCache->VertexTemporalPrograms.emplace(
                    plan.VertexShader.StateKey,
                    plan.VertexShader.TemporalProgram);
                ++shaderCache->VertexMisses;
            } else {
                if (plan.SharedVertexShaderSource != nullptr) {
                    plan.SharedVertexShaderSource.reset();
                }
                plan.SharedFallbackVertexShaderSource = std::move(fallbackSource);
            }
        }
    } else {
    if (shaderCache != nullptr) {
        const auto& geomShader = packet.GeometryShaderView();
        const uint64_t vpMutId = packet.VertexShader.Program.MutationIdentity();
        const uint64_t vsMutId = packet.VertexShader.Swizzles.MutationIdentity();
        const uint64_t gpMutId = geomShader.Program.MutationIdentity();
        const uint64_t gsMutId = geomShader.Swizzles.MutationIdentity();
        const size_t vpWords = packet.VertexShader.ProgramWordCount;
        const size_t vsWords = packet.VertexShader.SwizzleWordCount;
        const size_t gpWords = geomShader.ProgramWordCount;
        const size_t gsWords = geomShader.SwizzleWordCount;
        uint64_t inRegLo = 0U;
        uint64_t inRegHi = 0U;
        std::memcpy(
            &inRegLo,
            submission.State.ShaderInterface.InputRegisterByAttribute.data(), 8U);
        std::memcpy(
            &inRegHi,
            submission.State.ShaderInterface.InputRegisterByAttribute.data() + 8U,
            8U);

        const bool vPageCacheable =
            regSlabId != 0U &&
            ((vpWords | vsWords | gpWords | gsWords) <= 0xFFFFU);
        uint64_t vRegSlots = 0U;
        uint64_t vWordCounts = 0U;
        size_t vPageSlot = 0U;
        Sm3dlPicaVulkanShaderSourceCache::VertexStructuralMap::value_type* vNode =
            nullptr;
        if (vPageCacheable) {
            vRegSlots =
                static_cast<uint64_t>(packet.Registers.PageSlot(0x040U >> 5U)) |
                (static_cast<uint64_t>(packet.Registers.PageSlot(0x220U >> 5U)) << 16U) |
                (static_cast<uint64_t>(packet.Registers.PageSlot(0x2A0U >> 5U)) << 32U);
            vWordCounts =
                static_cast<uint64_t>(vpWords) |
                (static_cast<uint64_t>(vsWords) << 16U) |
                (static_cast<uint64_t>(gpWords) << 32U) |
                (static_cast<uint64_t>(gsWords) << 48U);
            const auto matchesVertexPage =
                [&](const Sm3dlPicaVulkanShaderSourceCache::VertexPageL1Entry& e) noexcept {
                    return e.SlabId == regSlabId &&
                           ((e.RegSlots ^ vRegSlots) |
                            (e.WordCounts ^ vWordCounts) |
                            (e.VertexProgramMutationIdentity ^ vpMutId) |
                            (e.VertexSwizzleMutationIdentity ^ vsMutId) |
                            (e.GeometryProgramMutationIdentity ^ gpMutId) |
                            (e.GeometrySwizzleMutationIdentity ^ gsMutId) |
                            (e.InputRegLo ^ inRegLo) |
                            (e.InputRegHi ^ inRegHi)) == 0U;
                };
            if (matchesVertexPage(l1->LastVertexPage)) {
                vNode = l1->LastVertexPage.Node;
            } else {
                constexpr uint64_t kMul1 = 0x9E3779B97F4A7C15ULL;
                constexpr uint64_t kMul2 = 0xBF58476D1CE4E5B9ULL;
                vPageSlot = static_cast<size_t>(
                    MixPlanHash64(vpMutId ^ (vRegSlots * kMul1) ^ (inRegLo * kMul2)) &
                    (Sm3dlPicaVulkanShaderSourceCache::kVertexPageL1Slots - 1U));
                const auto& vpEntry = l1->VertexPageL1[vPageSlot];
                if (matchesVertexPage(vpEntry)) {
                    vNode = vpEntry.Node;
                    l1->LastVertexPage = vpEntry;
                }
            }
        }
        if (vNode == nullptr) {
            Sm3dlPicaVulkanVertexStructuralStateKey structuralKey(
                kSm3dlPicaUninitialized);
            structuralKey.VertexProgramMutationIdentity = vpMutId;
            structuralKey.VertexSwizzleMutationIdentity = vsMutId;
            structuralKey.GeometryProgramMutationIdentity = gpMutId;
            structuralKey.GeometrySwizzleMutationIdentity = gsMutId;
            structuralKey.VertexProgramWordCount = vpWords;
            structuralKey.VertexSwizzleWordCount = vsWords;
            structuralKey.GeometryProgramWordCount = gpWords;
            structuralKey.GeometrySwizzleWordCount = gsWords;
            const uint32_t* page2 = packet.Registers.PageData(0x040U >> 5U);
            std::memcpy(structuralKey.InterfaceWords.data(), page2 + (0x04FU & 31U),
                        8U * sizeof(uint32_t));
            const uint32_t* page21 = packet.Registers.PageData(0x2A0U >> 5U);
            structuralKey.InterfaceWords[8] = packet.Registers[0x229U];
            structuralKey.InterfaceWords[9] = page21[0x2B9U & 31U];
            structuralKey.InterfaceWords[10] = page21[0x2BAU & 31U];
            structuralKey.InterfaceWords[11] = page21[0x2BDU & 31U];
            std::memcpy(structuralKey.InputRegisterByAttribute.data(), &inRegLo, 8U);
            std::memcpy(structuralKey.InputRegisterByAttribute.data() + 8U, &inRegHi,
                        8U);
            const size_t vL1Mask =
                useNewCaches
                    ? (Sm3dlPicaVulkanShaderSourceCache::kStructuralL1Slots - 1U)
                    : 63U;
            const size_t vL1Slot =
                MixPlanHash64(
                    Sm3dlPicaVulkanVertexStructuralStateKeyHash{}(structuralKey)) &
                vL1Mask;
            vNode = l1->VertexStructuralL1[vL1Slot];
            if (vNode == nullptr || !(vNode->first == structuralKey)) {
                auto cached = shaderCache->VertexStructuralStates.find(structuralKey);
                if (cached == shaderCache->VertexStructuralStates.end()) {
                    Sm3dlPicaVulkanCachedVertexStructuralState cachedState;
                    cachedState.ShaderStateKey =
                        ComputeSm3dlPicaVertexShaderStateKey(
                            submission.Packet, canonicalizeNormquat,
                            biasTexcoordV);
                    cachedState.CanonicalProgramId =
                        BuildSm3dlPicaCanonicalVertexProgramId(
                            submission.Packet, submission.State);
                    cachedState.CanonicalizeNormquat = canonicalizeNormquat;
                    cachedState.BiasTexcoordV = biasTexcoordV;
                    cached = shaderCache->VertexStructuralStates.emplace(
                        std::move(structuralKey), std::move(cachedState)).first;
                }
                vNode = &*cached;
                l1->VertexStructuralL1[vL1Slot] = vNode;
            }
            if (vPageCacheable) {
                const Sm3dlPicaVulkanShaderSourceCache::VertexPageL1Entry entry{
                    regSlabId, vRegSlots, vWordCounts, vpMutId, vsMutId, gpMutId,
                    gsMutId, inRegLo, inRegHi, vNode};
                l1->VertexPageL1[vPageSlot] = entry;
                l1->LastVertexPage = entry;
            }
        }
        vertexEntry = &vNode->second;
        if (vertexEntry->CanonicalizeNormquat != canonicalizeNormquat ||
            vertexEntry->BiasTexcoordV != biasTexcoordV) {
            vertexEntry->ShaderStateKey = ComputeSm3dlPicaVertexShaderStateKey(
                submission.Packet, canonicalizeNormquat, biasTexcoordV);
            vertexEntry->HasSource = false;
            vertexEntry->PrimaryAlphaState.Ptr = nullptr;
            vertexEntry->CanonicalizeNormquat = canonicalizeNormquat;
            vertexEntry->BiasTexcoordV = biasTexcoordV;
        }
        vertexShaderKey = vertexEntry->ShaderStateKey;
        canonicalVertexProgramId = vertexEntry->CanonicalProgramId;
    } else {
        vertexShaderKey = ComputeSm3dlPicaVertexShaderStateKey(
            submission.Packet, canonicalizeNormquat, biasTexcoordV);
    }

    const bool prevFloatPageMaskValid =
        ConsumeResources && plan.DeferredMetaValid.Value;
    if (vertexEntry != nullptr && vertexEntry->HasSource &&
        vertexEntry->ParametricVertex == parametricVertex &&
        vertexEntry->DialectFlags == vertDialectFlags) {
        plan.VertexShader.StateKey = vertexShaderKey;
        plan.VertexShader.PrewarmedDkshKey = vertexEntry->PrewarmedDkshKey;
        plan.VertexShader.PrewarmedUsedUniformBytes =
            vertexEntry->PrewarmedUsedUniformBytes;
        plan.VertexShader.DialectFlags = vertDialectFlags;
        plan.VertexShader.PositionOnlyStateKey = vertexEntry->PositionOnlyStateKey;
        plan.VertexShader.PositionOnlyPrewarmedDkshKey =
            vertexEntry->PositionOnlyPrewarmedDkshKey;
        plan.VertexShader.PositionOnlyPrewarmedUsedUniformBytes =
            vertexEntry->PositionOnlyPrewarmedUsedUniformBytes;
        plan.VertexShader.PositionOnlyDialectFlags =
            vertexEntry->PositionOnlyDialectFlags;
        plan.VertexShader.PositionOnlySourceIdentity =
            vertexEntry->PositionOnlyIdentity;
        plan.VertexShader.UsedBoolMask = vertexEntry->UsedBoolMask;
        plan.VertexShader.UsesAddressRegister = vertexEntry->UsesAddressRegister;
        plan.VertexShader.CodeWords = vertexEntry->CodeWords;
        if (vertexEntry->PrewarmedDkshKey != 0U &&
            !plan.VertexShader.Source.empty()) {
            plan.VertexShader.Source.clear();
        }
        AssignSharedPtr(plan.SharedVertexShaderSource, vertexEntry->Source);
        AssignSharedPtr(plan.SharedFallbackVertexShaderSource,
                        vertexEntry->FallbackSource);
        AssignSharedPtr(plan.SharedPositionOnlyVertexShaderSource,
                        vertexEntry->PositionOnlySource);
        plan.VertexShader.SourceIdentity = vertexEntry->Identity;
        AssignSharedPtr(plan.VertexShader.TemporalProgram,
                        vertexEntry->TemporalProgram);
        AssignSharedPtr(plan.VertexShader.Blueprint, vertexEntry->Blueprint);
        const uint32_t activeVtxUniformBytes =
            (minimalPlan && shaderCache != nullptr &&
             shaderCache->SkipTemporalProgram &&
             plan.VertexShader.PrewarmedUsedUniformBytes != 0U)
                ? std::max(
                      plan.VertexShader.PrewarmedUsedUniformBytes,
                      plan.VertexShader.PositionOnlyPrewarmedUsedUniformBytes)
                : 0U;
        if constexpr (ConsumeResources) {
            PopulateSm3dlPicaVertexUniformState(
                submission.Packet, plan.VertexShader.Uniforms,
                submission.State.Framebuffer.Flipped ? 1 : 0,
                &plan.VertexFloatUniformNonZeroPageMask,
                prevFloatPageMaskValid, activeVtxUniformBytes);
        } else {
            PopulateSm3dlPicaVertexUniformState(
                submission.Packet, plan.VertexShader.Uniforms,
                submission.State.Framebuffer.Flipped ? 1 : 0,
                nullptr, false, activeVtxUniformBytes);
        }
        ++shaderCache->VertexHits;
    } else {
        const auto cachedVertex =
            shaderCache != nullptr
                ? shaderCache->VertexSources.find(vertexShaderKey)
                : decltype(shaderCache->VertexSources.find(vertexShaderKey)){};
        if (shaderCache != nullptr &&
            cachedVertex != shaderCache->VertexSources.end() &&
            cachedVertex->second.DialectFlags == vertDialectFlags) {
            plan.VertexShader.StateKey = vertexShaderKey;
            plan.VertexShader.PrewarmedDkshKey =
                cachedVertex->second.PrewarmedDkshKey;
            plan.VertexShader.PrewarmedUsedUniformBytes =
                cachedVertex->second.PrewarmedUsedUniformBytes;
            plan.VertexShader.DialectFlags = vertDialectFlags;
            plan.VertexShader.PositionOnlyStateKey =
                cachedVertex->second.PositionOnlyStateKey;
            plan.VertexShader.PositionOnlyPrewarmedDkshKey =
                cachedVertex->second.PositionOnlyPrewarmedDkshKey;
            plan.VertexShader.PositionOnlyPrewarmedUsedUniformBytes =
                cachedVertex->second.PositionOnlyPrewarmedUsedUniformBytes;
            plan.VertexShader.PositionOnlyDialectFlags =
                cachedVertex->second.PositionOnlyDialectFlags;
            plan.VertexShader.PositionOnlySourceIdentity =
                cachedVertex->second.PositionOnlyIdentity;
            plan.VertexShader.UsedBoolMask = cachedVertex->second.UsedBoolMask;
            plan.VertexShader.UsesAddressRegister =
                cachedVertex->second.UsesAddressRegister;
            plan.VertexShader.CodeWords = cachedVertex->second.CodeWords;
            if (cachedVertex->second.PrewarmedDkshKey != 0U &&
                !plan.VertexShader.Source.empty()) {
                plan.VertexShader.Source.clear();
            }
            AssignSharedPtr(plan.SharedVertexShaderSource,
                            cachedVertex->second.Source);
            AssignSharedPtr(plan.SharedFallbackVertexShaderSource,
                            cachedVertex->second.FallbackSource);
            AssignSharedPtr(plan.SharedPositionOnlyVertexShaderSource,
                            cachedVertex->second.PositionOnlySource);
            plan.VertexShader.SourceIdentity = cachedVertex->second.Identity;
            AssignSharedPtr(plan.VertexShader.Blueprint,
                            cachedVertex->second.Blueprint);
            const auto cachedTemporalProgram =
                shaderCache->VertexTemporalPrograms.find(vertexShaderKey);
            if (cachedTemporalProgram !=
                shaderCache->VertexTemporalPrograms.end()) {
                AssignSharedPtr(plan.VertexShader.TemporalProgram,
                                cachedTemporalProgram->second);
            } else if (plan.VertexShader.TemporalProgram != nullptr) {
                plan.VertexShader.TemporalProgram.reset();
            }
            if (vertexEntry != nullptr) {
                vertexEntry->HasSource = true;
                vertexEntry->ParametricVertex = parametricVertex;
                vertexEntry->Source = plan.SharedVertexShaderSource;
                vertexEntry->FallbackSource = plan.SharedFallbackVertexShaderSource;
                vertexEntry->PositionOnlySource =
                    plan.SharedPositionOnlyVertexShaderSource;
                vertexEntry->Identity = plan.VertexShader.SourceIdentity;
                vertexEntry->PositionOnlyIdentity =
                    plan.VertexShader.PositionOnlySourceIdentity;
                vertexEntry->TemporalProgram = plan.VertexShader.TemporalProgram;
                vertexEntry->Blueprint = plan.VertexShader.Blueprint;
                vertexEntry->PrewarmedDkshKey = plan.VertexShader.PrewarmedDkshKey;
                vertexEntry->PrewarmedUsedUniformBytes =
                    plan.VertexShader.PrewarmedUsedUniformBytes;
                vertexEntry->DialectFlags = vertDialectFlags;
                vertexEntry->PositionOnlyStateKey =
                    plan.VertexShader.PositionOnlyStateKey;
                vertexEntry->PositionOnlyPrewarmedDkshKey =
                    plan.VertexShader.PositionOnlyPrewarmedDkshKey;
                vertexEntry->PositionOnlyPrewarmedUsedUniformBytes =
                    plan.VertexShader.PositionOnlyPrewarmedUsedUniformBytes;
                vertexEntry->PositionOnlyDialectFlags =
                    plan.VertexShader.PositionOnlyDialectFlags;
                vertexEntry->UsedBoolMask = plan.VertexShader.UsedBoolMask;
                vertexEntry->UsesAddressRegister =
                    plan.VertexShader.UsesAddressRegister;
                vertexEntry->CodeWords = plan.VertexShader.CodeWords;
            }
            const uint32_t activeVtxUniformBytes =
                (minimalPlan && shaderCache != nullptr &&
                 shaderCache->SkipTemporalProgram &&
                 plan.VertexShader.PrewarmedUsedUniformBytes != 0U)
                    ? std::max(
                          plan.VertexShader.PrewarmedUsedUniformBytes,
                          plan.VertexShader
                              .PositionOnlyPrewarmedUsedUniformBytes)
                    : 0U;
            if constexpr (ConsumeResources) {
                PopulateSm3dlPicaVertexUniformState(
                    submission.Packet, plan.VertexShader.Uniforms,
                    submission.State.Framebuffer.Flipped ? 1 : 0,
                    &plan.VertexFloatUniformNonZeroPageMask,
                    prevFloatPageMaskValid, activeVtxUniformBytes);
            } else {
                PopulateSm3dlPicaVertexUniformState(
                    submission.Packet, plan.VertexShader.Uniforms,
                    submission.State.Framebuffer.Flipped ? 1 : 0,
                    nullptr, false, activeVtxUniformBytes);
            }
            ++shaderCache->VertexHits;
        } else {
            Sm3dlPicaVulkanShaderSourceCache::WarmDkshLookupResult warmVtx{};
            const bool warmVtxHit =
                shaderCache != nullptr && minimalPlan &&
                shaderCache->SkipTemporalProgram &&
                shaderCache->WarmDkshLookup != nullptr &&
                shaderCache->WarmDkshLookup(
                    Fast::Deko3d::ShaderStage::Vertex, vertexShaderKey,
                    vertDialectFlags, warmVtx,
                    shaderCache->WarmDkshLookupUserData) &&
                warmVtx.DkshKey != 0U;
            if (warmVtxHit) {
                Sm3dlPicaVulkanShaderSourceCache::WarmDkshLookupResult warmPosVtx{};
                const bool warmPosVtxHit =
                    shaderCache->WarmDkshLookup(
                        Fast::Deko3d::ShaderStage::Vertex, vertexShaderKey,
                        posOnlyDialectFlags, warmPosVtx,
                        shaderCache->WarmDkshLookupUserData) &&
                    warmPosVtx.DkshKey != 0U;
                const auto vtxStats = AnalyzeSm3dlPicaVertexProgramStats(
                    submission.Packet,
                    submission.State.ShaderInterface.VertexMainOffset);
                std::shared_ptr<const Sm3dlPicaVertexShaderBlueprint> blueprint;
                if (!warmPosVtxHit ||
                    (vtxStats.UsedBoolMask != 0U && IsRuntimeVertexBoolSpecEnabled()) ||
                    IsFastVertexMulEnabled() ||
                    IsPositionOnlyVertexSlicingEnabled()) {
                    blueprint = BuildSm3dlPicaVertexShaderBlueprint(
                        submission.Packet, submission.State, vertexShaderKey,
                        vertDialectFlags, canonicalizeNormquat, biasTexcoordV);
                }
                plan.VertexShader.StateKey = vertexShaderKey;
                plan.VertexShader.PrewarmedDkshKey = warmVtx.DkshKey;
                plan.VertexShader.PrewarmedUsedUniformBytes =
                    warmVtx.UsedUniformBytes;
                plan.VertexShader.DialectFlags = vertDialectFlags;
                plan.VertexShader.SourceIdentity =
                    MakePrewarmedPicaShaderSourceIdentity(
                        Fast::Deko3d::ShaderStage::Vertex, vertexShaderKey,
                        vertDialectFlags, warmVtx.DkshKey);
                plan.VertexShader.PositionOnlyStateKey = vertexShaderKey;
                plan.VertexShader.PositionOnlyDialectFlags = posOnlyDialectFlags;
                plan.VertexShader.PositionOnlyPrewarmedDkshKey =
                    warmPosVtxHit ? warmPosVtx.DkshKey : 0U;
                plan.VertexShader.PositionOnlyPrewarmedUsedUniformBytes =
                    warmPosVtxHit ? warmPosVtx.UsedUniformBytes : 0U;
                plan.VertexShader.PositionOnlySourceIdentity =
                    warmPosVtxHit
                        ? MakePrewarmedPicaShaderSourceIdentity(
                              Fast::Deko3d::ShaderStage::Vertex, vertexShaderKey,
                              posOnlyDialectFlags, warmPosVtx.DkshKey)
                        : Sm3dl::Renderer::PicaShaderSourceIdentity{};
                plan.VertexShader.UsedBoolMask = vtxStats.UsedBoolMask;
                plan.VertexShader.UsesAddressRegister =
                    vtxStats.UsesAddressRegister;
                plan.VertexShader.CodeWords = vtxStats.CodeWords;
                plan.VertexShader.Blueprint = blueprint;
                if (!plan.VertexShader.Source.empty()) {
                    plan.VertexShader.Source.clear();
                }
                if (plan.SharedVertexShaderSource != nullptr) {
                    plan.SharedVertexShaderSource.reset();
                }
                if (plan.SharedFallbackVertexShaderSource != nullptr) {
                    plan.SharedFallbackVertexShaderSource.reset();
                }
                if (plan.SharedPositionOnlyVertexShaderSource != nullptr) {
                    plan.SharedPositionOnlyVertexShaderSource.reset();
                }
                if (plan.VertexShader.TemporalProgram != nullptr) {
                    plan.VertexShader.TemporalProgram.reset();
                }
                const uint32_t activeVtxUniformBytes =
                    (minimalPlan && shaderCache != nullptr &&
                     shaderCache->SkipTemporalProgram &&
                     plan.VertexShader.PrewarmedUsedUniformBytes != 0U)
                        ? std::max(
                              plan.VertexShader.PrewarmedUsedUniformBytes,
                              plan.VertexShader
                                  .PositionOnlyPrewarmedUsedUniformBytes)
                        : 0U;
                if constexpr (ConsumeResources) {
                    PopulateSm3dlPicaVertexUniformState(
                        submission.Packet, plan.VertexShader.Uniforms,
                        submission.State.Framebuffer.Flipped ? 1 : 0,
                        &plan.VertexFloatUniformNonZeroPageMask,
                        prevFloatPageMaskValid, activeVtxUniformBytes);
                } else {
                    PopulateSm3dlPicaVertexUniformState(
                        submission.Packet, plan.VertexShader.Uniforms,
                        submission.State.Framebuffer.Flipped ? 1 : 0,
                        nullptr, false, activeVtxUniformBytes);
                }
                Sm3dlPicaVulkanCachedShaderSource cachedVtxEntry{};
                cachedVtxEntry.Identity = plan.VertexShader.SourceIdentity;
                cachedVtxEntry.PrewarmedDkshKey = warmVtx.DkshKey;
                cachedVtxEntry.PrewarmedUsedUniformBytes =
                    warmVtx.UsedUniformBytes;
                cachedVtxEntry.DialectFlags = vertDialectFlags;
                cachedVtxEntry.PositionOnlyStateKey =
                    plan.VertexShader.PositionOnlyStateKey;
                cachedVtxEntry.PositionOnlyPrewarmedDkshKey =
                    plan.VertexShader.PositionOnlyPrewarmedDkshKey;
                cachedVtxEntry.PositionOnlyPrewarmedUsedUniformBytes =
                    plan.VertexShader.PositionOnlyPrewarmedUsedUniformBytes;
                cachedVtxEntry.PositionOnlyDialectFlags = posOnlyDialectFlags;
                cachedVtxEntry.PositionOnlyIdentity =
                    plan.VertexShader.PositionOnlySourceIdentity;
                cachedVtxEntry.UsedBoolMask = vtxStats.UsedBoolMask;
                cachedVtxEntry.UsesAddressRegister =
                    vtxStats.UsesAddressRegister;
                cachedVtxEntry.CodeWords = vtxStats.CodeWords;
                cachedVtxEntry.Blueprint = blueprint;
                shaderCache->VertexSources.insert_or_assign(
                    vertexShaderKey, std::move(cachedVtxEntry));
                if (vertexEntry != nullptr) {
                    vertexEntry->HasSource = true;
                    vertexEntry->ParametricVertex = parametricVertex;
                    vertexEntry->Source.reset();
                    vertexEntry->FallbackSource.reset();
                    vertexEntry->PositionOnlySource.reset();
                    vertexEntry->Identity = plan.VertexShader.SourceIdentity;
                    vertexEntry->PositionOnlyIdentity =
                        plan.VertexShader.PositionOnlySourceIdentity;
                    vertexEntry->TemporalProgram.reset();
                    vertexEntry->Blueprint = std::move(blueprint);
                    vertexEntry->PrewarmedDkshKey = warmVtx.DkshKey;
                    vertexEntry->PrewarmedUsedUniformBytes =
                        warmVtx.UsedUniformBytes;
                    vertexEntry->DialectFlags = vertDialectFlags;
                    vertexEntry->PositionOnlyStateKey =
                        plan.VertexShader.PositionOnlyStateKey;
                    vertexEntry->PositionOnlyPrewarmedDkshKey =
                        plan.VertexShader.PositionOnlyPrewarmedDkshKey;
                    vertexEntry->PositionOnlyPrewarmedUsedUniformBytes =
                        plan.VertexShader.PositionOnlyPrewarmedUsedUniformBytes;
                    vertexEntry->PositionOnlyDialectFlags = posOnlyDialectFlags;
                    vertexEntry->UsedBoolMask = vtxStats.UsedBoolMask;
                    vertexEntry->UsesAddressRegister =
                        vtxStats.UsesAddressRegister;
                    vertexEntry->CodeWords = vtxStats.CodeWords;
                }
                ++shaderCache->WarmDkshVertexHits;
                ++shaderCache->VertexHits;
            } else {
                const auto genStarted = std::chrono::steady_clock::now();
                const bool buildTemporalProgram =
                    !(shaderCache != nullptr && shaderCache->SkipTemporalProgram);
                const bool vtxOk = GenerateSm3dlPicaVertexShader(
                    submission.Packet, submission.State, plan.VertexShader,
                    error, parametricVertex, !minimalPlan, buildTemporalProgram,
                    canonicalizeNormquat, biasTexcoordV);
                RecordShaderGenElapsed(genStarted);
                if (!vtxOk) {
                    return false;
                }
                const auto vtxStats = AnalyzeSm3dlPicaVertexProgramStats(
                    submission.Packet,
                    submission.State.ShaderInterface.VertexMainOffset);
                Sm3dlPicaVulkanShaderSourceCache::WarmDkshLookupResult warmPosVtx{};
                const bool warmPosVtxHit =
                    shaderCache != nullptr && minimalPlan &&
                    shaderCache->SkipTemporalProgram &&
                    shaderCache->WarmDkshLookup != nullptr &&
                    shaderCache->WarmDkshLookup(
                        Fast::Deko3d::ShaderStage::Vertex,
                        plan.VertexShader.StateKey, posOnlyDialectFlags,
                        warmPosVtx, shaderCache->WarmDkshLookupUserData) &&
                    warmPosVtx.DkshKey != 0U;
                std::shared_ptr<const Sm3dlPicaVertexShaderBlueprint> blueprint =
                    BuildSm3dlPicaVertexShaderBlueprint(
                        submission.Packet, submission.State,
                        plan.VertexShader.StateKey, vertDialectFlags,
                        canonicalizeNormquat, biasTexcoordV);
                plan.VertexShader.PrewarmedDkshKey = 0U;
                plan.VertexShader.PrewarmedUsedUniformBytes = 0U;
                plan.VertexShader.DialectFlags = vertDialectFlags;
                plan.VertexShader.PositionOnlyStateKey =
                    plan.VertexShader.StateKey;
                plan.VertexShader.PositionOnlyDialectFlags = posOnlyDialectFlags;
                plan.VertexShader.PositionOnlyPrewarmedDkshKey =
                    warmPosVtxHit ? warmPosVtx.DkshKey : 0U;
                plan.VertexShader.PositionOnlyPrewarmedUsedUniformBytes =
                    warmPosVtxHit ? warmPosVtx.UsedUniformBytes : 0U;
                plan.VertexShader.PositionOnlySourceIdentity =
                    warmPosVtxHit
                        ? MakePrewarmedPicaShaderSourceIdentity(
                              Fast::Deko3d::ShaderStage::Vertex,
                              plan.VertexShader.StateKey, posOnlyDialectFlags,
                              warmPosVtx.DkshKey)
                        : Sm3dl::Renderer::PicaShaderSourceIdentity{};
                plan.VertexShader.UsedBoolMask = vtxStats.UsedBoolMask;
                plan.VertexShader.UsesAddressRegister =
                    vtxStats.UsesAddressRegister;
                plan.VertexShader.CodeWords = vtxStats.CodeWords;
                plan.VertexShader.Blueprint = blueprint;
                if (plan.SharedPositionOnlyVertexShaderSource != nullptr) {
                    plan.SharedPositionOnlyVertexShaderSource.reset();
                }
                if constexpr (ConsumeResources) {
                    plan.VertexFloatUniformNonZeroPageMask =
                        submission.Packet.VertexShader.FloatUniforms
                            .NonZeroPageMask();
                }
                std::shared_ptr<const std::string> fallbackSource;
                if (canonicalizeNormquat || biasTexcoordV) {
                    std::string fallbackGlsl = plan.VertexShader.Source;
                    bool fallbackChanged = false;
                    if (biasTexcoordV) {
                        std::string unbiased =
                            BuildSm3dlPicaUnbiasedTexcoordVVertexFallbackSource(
                                fallbackGlsl);
                        if (!unbiased.empty()) {
                            fallbackGlsl = std::move(unbiased);
                            fallbackChanged = true;
                        }
                    }
                    if (canonicalizeNormquat) {
                        std::string nonCanon =
                            BuildSm3dlPicaNonCanonicalizedVertexFallbackSource(
                                fallbackGlsl);
                        if (!nonCanon.empty()) {
                            fallbackGlsl = std::move(nonCanon);
                            fallbackChanged = true;
                        }
                    }
                    if (fallbackChanged) {
                        fallbackSource = std::make_shared<const std::string>(
                            std::move(fallbackGlsl));
                    }
                }
                if (shaderCache != nullptr) {
                    plan.SharedVertexShaderSource =
                        std::make_shared<const std::string>(
                            std::move(plan.VertexShader.Source));
                    plan.SharedFallbackVertexShaderSource = fallbackSource;
                    Sm3dlPicaVulkanCachedShaderSource cachedVtxEntry{};
                    cachedVtxEntry.Source = plan.SharedVertexShaderSource;
                    cachedVtxEntry.Identity = plan.VertexShader.SourceIdentity;
                    cachedVtxEntry.FallbackSource = fallbackSource;
                    cachedVtxEntry.DialectFlags = vertDialectFlags;
                    cachedVtxEntry.PositionOnlyStateKey =
                        plan.VertexShader.PositionOnlyStateKey;
                    cachedVtxEntry.PositionOnlyPrewarmedDkshKey =
                        plan.VertexShader.PositionOnlyPrewarmedDkshKey;
                    cachedVtxEntry.PositionOnlyPrewarmedUsedUniformBytes =
                        plan.VertexShader.PositionOnlyPrewarmedUsedUniformBytes;
                    cachedVtxEntry.PositionOnlyDialectFlags = posOnlyDialectFlags;
                    cachedVtxEntry.PositionOnlyIdentity =
                        plan.VertexShader.PositionOnlySourceIdentity;
                    cachedVtxEntry.UsedBoolMask = vtxStats.UsedBoolMask;
                    cachedVtxEntry.UsesAddressRegister =
                        vtxStats.UsesAddressRegister;
                    cachedVtxEntry.CodeWords = vtxStats.CodeWords;
                    cachedVtxEntry.Blueprint = blueprint;
                    shaderCache->VertexSources.insert_or_assign(
                        plan.VertexShader.StateKey, std::move(cachedVtxEntry));
                    shaderCache->VertexTemporalPrograms.insert_or_assign(
                        plan.VertexShader.StateKey,
                        plan.VertexShader.TemporalProgram);
                    if (vertexEntry != nullptr) {
                        vertexEntry->HasSource = true;
                        vertexEntry->ParametricVertex = parametricVertex;
                        vertexEntry->Source = plan.SharedVertexShaderSource;
                        vertexEntry->FallbackSource = fallbackSource;
                        vertexEntry->PositionOnlySource.reset();
                        vertexEntry->Identity = plan.VertexShader.SourceIdentity;
                        vertexEntry->PositionOnlyIdentity =
                            plan.VertexShader.PositionOnlySourceIdentity;
                        vertexEntry->TemporalProgram =
                            plan.VertexShader.TemporalProgram;
                        vertexEntry->Blueprint = std::move(blueprint);
                        vertexEntry->PrewarmedDkshKey = 0U;
                        vertexEntry->PrewarmedUsedUniformBytes = 0U;
                        vertexEntry->DialectFlags = vertDialectFlags;
                        vertexEntry->PositionOnlyStateKey =
                            plan.VertexShader.PositionOnlyStateKey;
                        vertexEntry->PositionOnlyPrewarmedDkshKey =
                            plan.VertexShader.PositionOnlyPrewarmedDkshKey;
                        vertexEntry->PositionOnlyPrewarmedUsedUniformBytes =
                            plan.VertexShader.PositionOnlyPrewarmedUsedUniformBytes;
                        vertexEntry->PositionOnlyDialectFlags =
                            posOnlyDialectFlags;
                        vertexEntry->UsedBoolMask = vtxStats.UsedBoolMask;
                        vertexEntry->UsesAddressRegister =
                            vtxStats.UsesAddressRegister;
                        vertexEntry->CodeWords = vtxStats.CodeWords;
                    }
                    ++shaderCache->VertexMisses;
                } else {
                    if (plan.SharedVertexShaderSource != nullptr) {
                        plan.SharedVertexShaderSource.reset();
                    }
                    plan.SharedFallbackVertexShaderSource =
                        std::move(fallbackSource);
                }
            }
        }
    }
    } // !geometryShaderEnabled

    // PrimaryColor.a provenance is only consumed when the draw executes a
    // dynamic PICA alpha test (bit 0 = enable, bits 4..6 = compare func >= 2,
    // excluding Never=0 and Always=1). Skip classification in O(1) otherwise.
    const uint32_t alphaTestReg104 = packet.Registers[0x104U];
    const bool dynamicAlphaTestActive =
        (alphaTestReg104 & 1U) != 0U && (((alphaTestReg104 >> 4U) & 7U) >= 2U);
    if (!dynamicAlphaTestActive) {
        plan.VertexShader.PrimaryColorAlphaProvenance = {};
    } else if (geometryShaderEnabled) {
        plan.VertexShader.PrimaryColorAlphaProvenance = {};
        plan.VertexShader.PrimaryColorAlphaProvenance.UnknownWhy =
            Fast::Renderer3ds::PicaPrimaryColorAlphaUnknownWhy::Gs;
    } else {
        auto decodeSemantic11 = [&](bool& presentOut, uint8_t& regOut, uint8_t& compOut) noexcept {
            if (vertexEntry != nullptr && vertexEntry->Semantic11Decoded) {
                presentOut = vertexEntry->Semantic11Present;
                regOut = vertexEntry->Semantic11Reg;
                compOut = vertexEntry->Semantic11Comp;
                return;
            }
            uint32_t outMapRegs[7];
            for (size_t i = 0U; i < 7U; ++i) {
                outMapRegs[i] = packet.Registers[0x50U + i];
            }
            presentOut = DecodePicaPrimaryColorAlphaOutputSlot(
                submission.State.ShaderInterface.OutputMask, outMapRegs,
                regOut, compOut);
            if (vertexEntry != nullptr) {
                vertexEntry->Semantic11Decoded = true;
                vertexEntry->Semantic11Present = presentOut;
                vertexEntry->Semantic11Reg = regOut;
                vertexEntry->Semantic11Comp = compOut;
            }
        };

        Sm3dlPicaVulkanPrimaryAlphaState* alphaState = nullptr;
        if (vertexEntry != nullptr && shaderCache != nullptr) {
            alphaState = vertexEntry->PrimaryAlphaState.Ptr;
            if (alphaState == nullptr) {
                bool sem11Present = false;
                uint8_t sem11Reg = 0U;
                uint8_t sem11Comp = 0U;
                decodeSemantic11(sem11Present, sem11Reg, sem11Comp);
                const uint8_t sem11Packed = static_cast<uint8_t>(
                    (sem11Present ? 0x80U : 0U) | ((sem11Comp & 3U) << 4U) | (sem11Reg & 0xFU));
                const Sm3dlPicaVulkanPrimaryAlphaKey alphaKey{
                    vertexShaderKey,
                    submission.State.ShaderInterface.VertexMainOffset,
                    sem11Packed,
                    0U,
                };
                alphaState = &shaderCache->PrimaryAlphaStates[alphaKey];
                vertexEntry->PrimaryAlphaState.Ptr = alphaState;
            }
        }

        const uint16_t rawBoolMask = static_cast<uint16_t>(
            plan.VertexShader.Uniforms.BooleanMask & 0xFFFFU);
        uint16_t effBoolMask = static_cast<uint16_t>(
            rawBoolMask & (alphaState != nullptr ? alphaState->UsedBoolMask : 0xFFFFU));
        const auto& intUniforms = packet.VertexShader.IntegerUniforms;
        const auto& floatUniforms = packet.VertexShader.FloatUniforms;
        const auto matchesPrimaryAlphaGuards =
            [&](const Fast::Renderer3ds::PicaPrimaryColorAlphaProvenance& prov) noexcept -> bool {
            if (prov.GuardCount == 0U) {
                return true;
            }
            if (prov.GuardCount > Fast::Renderer3ds::kPicaPrimaryColorAlphaMaxGuards) {
                return false;
            }
            for (uint8_t gi = 0U; gi < prov.GuardCount; ++gi) {
                const auto& g = prov.Guards[gi];
                if (g.RowA >= 96U || g.CompA >= 4U || g.RowB >= 96U || g.CompB >= 4U) {
                    return false;
                }
                float a = floatUniforms[g.RowA][g.CompA];
                float b = floatUniforms[g.RowB][g.CompB];
                if ((g.Flags & 1U) != 0U) a = -a;
                if ((g.Flags & 2U) != 0U) b = -b;
                if (!std::isfinite(a) || !std::isfinite(b)) {
                    return false;
                }
                bool cmp = false;
                switch (g.CmpOp) {
                    case 0U: cmp = (a == b); break;
                    case 1U: cmp = (a != b); break;
                    case 2U: cmp = (a < b); break;
                    case 3U: cmp = (a <= b); break;
                    case 4U: cmp = (a > b); break;
                    case 5U: cmp = (a >= b); break;
                    case 6U:
                    case 7U: cmp = true; break;
                    default: return false;
                }
                if (cmp != ((g.Flags & 4U) != 0U)) {
                    return false;
                }
            }
            return true;
        };
        bool primaryAlphaHit = false;
        if (alphaState != nullptr && alphaState->Cached &&
            alphaState->CacheCount > 0U) {
            if (!alphaState->BoolDependent &&
                !alphaState->LoopIntDependent &&
                !alphaState->FloatGuarded) {
                plan.VertexShader.PrimaryColorAlphaProvenance =
                    alphaState->Cache[0].Provenance;
                primaryAlphaHit = true;
            } else {
                const auto matchesKeys =
                    [&](const Sm3dlPicaVulkanPrimaryAlphaState::CacheEntry& e) noexcept -> bool {
                    return (!alphaState->BoolDependent || e.BoolMask == effBoolMask) &&
                           (!alphaState->LoopIntDependent || e.IntUniforms == intUniforms);
                };
                const auto matchesSpecific =
                    [&](const Sm3dlPicaVulkanPrimaryAlphaState::CacheEntry& e) noexcept -> bool {
                    if (!matchesKeys(e)) return false;
                    if (e.Provenance.Kind != Fast::Renderer3ds::PicaPrimaryColorAlphaKind::Unknown) {
                        return matchesPrimaryAlphaGuards(e.Provenance);
                    }
                    return e.Provenance.GuardCount > 0U && matchesPrimaryAlphaGuards(e.Provenance);
                };
                const uint8_t mruSlot = alphaState->LastSlot;
                if (mruSlot < alphaState->CacheCount &&
                    matchesSpecific(alphaState->Cache[mruSlot])) {
                    plan.VertexShader.PrimaryColorAlphaProvenance =
                        alphaState->Cache[mruSlot].Provenance;
                    primaryAlphaHit = true;
                } else {
                    int wildcardSlot = -1;
                    for (uint8_t i = 0U; i < alphaState->CacheCount; ++i) {
                        const auto& e = alphaState->Cache[i];
                        if (i != mruSlot && matchesSpecific(e)) {
                            plan.VertexShader.PrimaryColorAlphaProvenance = e.Provenance;
                            alphaState->LastSlot = i;
                            primaryAlphaHit = true;
                            break;
                        }
                        if (wildcardSlot < 0 && matchesKeys(e) &&
                            e.Provenance.Kind == Fast::Renderer3ds::PicaPrimaryColorAlphaKind::Unknown &&
                            !e.FloatDependent) {
                            wildcardSlot = static_cast<int>(i);
                        }
                    }
                    if (!primaryAlphaHit && wildcardSlot >= 0) {
                        plan.VertexShader.PrimaryColorAlphaProvenance =
                            alphaState->Cache[static_cast<size_t>(wildcardSlot)].Provenance;
                        alphaState->LastSlot = static_cast<uint8_t>(wildcardSlot);
                        primaryAlphaHit = true;
                    }
                }
            }
        }
        // Circuit breaker: if a shader has never solved to a known
        // PrimaryColor.a across 4+ distinct cache misses, fail closed in O(1)
        // instead of burning render-thread time re-running CFG fixpoint analysis.
        if (!primaryAlphaHit && alphaState != nullptr &&
            !alphaState->EverSolved &&
            alphaState->UnknownMisses >= 4U) {
            plan.VertexShader.PrimaryColorAlphaProvenance = {};
            plan.VertexShader.PrimaryColorAlphaProvenance.UnknownWhy =
                Fast::Renderer3ds::PicaPrimaryColorAlphaUnknownWhy::Branch;
            primaryAlphaHit = true;
        }
        if (!primaryAlphaHit) {
            uint8_t sem11Reg = 0U;
            uint8_t sem11Comp = 0U;
            bool sem11Present = false;
            decodeSemantic11(sem11Present, sem11Reg, sem11Comp);
            bool boolDependent = false;
            bool loopIntDependent = false;
            bool floatGuardDependent = false;
            uint16_t usedBoolMask = 0U;
            std::array<std::array<float, 4>, 96> flatFloatUniforms{};
            floatUniforms.CopyTo(flatFloatUniforms);
            const auto rawProv = ClassifyPicaPrimaryColorAlphaProvenance(
                std::span<const uint32_t>(packet.VertexShader.Program.data(),
                                          packet.VertexShader.ProgramWordCount),
                std::span<const uint32_t>(packet.VertexShader.Swizzles.data(),
                                          packet.VertexShader.SwizzleWordCount),
                submission.State.ShaderInterface.VertexMainOffset, rawBoolMask,
                false, sem11Present, sem11Reg, sem11Comp,
                packet.VertexShader.Program.MutationIdentity(),
                packet.VertexShader.Swizzles.MutationIdentity(), &boolDependent,
                &intUniforms, &loopIntDependent, &flatFloatUniforms, &floatGuardDependent,
                &usedBoolMask);
            Fast::Renderer3ds::PicaPrimaryColorAlphaProvenance provenance{
                static_cast<Fast::Renderer3ds::PicaPrimaryColorAlphaKind>(
                    static_cast<uint8_t>(rawProv.Kind)),
                rawProv.InputReg,
                rawProv.InputComp,
                rawProv.UniformRow,
                rawProv.UniformComp,
                rawProv.Uniform2Row,
                rawProv.Uniform2Comp,
                static_cast<Fast::Renderer3ds::PicaPrimaryColorAlphaKind>(
                    static_cast<uint8_t>(rawProv.Term0Kind)),
                static_cast<Fast::Renderer3ds::PicaPrimaryColorAlphaKind>(
                    static_cast<uint8_t>(rawProv.Term1Kind)),
                rawProv.Term1InputReg,
                rawProv.Term1InputComp,
                rawProv.Term1UniformRow,
                rawProv.Term1UniformComp,
                rawProv.Term1Uniform2Row,
                rawProv.Term1Uniform2Comp,
                rawProv.FloorUniformRow,
                rawProv.FloorUniformComp,
                rawProv.CeilUniformRow,
                rawProv.CeilUniformComp,
                rawProv.HasFloorUniform,
                rawProv.HasCeilUniform,
                rawProv.RequirePositive,
                static_cast<Fast::Renderer3ds::PicaPrimaryColorAlphaUnknownWhy>(
                    static_cast<uint8_t>(rawProv.UnknownWhy)),
                rawProv.GuardCount,
                rawProv.SumTermCount,
                {},
                {},
            };
            for (uint8_t gi = 0U;
                 gi < rawProv.GuardCount && gi < Fast::Renderer3ds::kPicaPrimaryColorAlphaMaxGuards;
                 ++gi) {
                provenance.Guards[gi] = {
                    rawProv.Guards[gi].RowA,
                    rawProv.Guards[gi].CompA,
                    rawProv.Guards[gi].RowB,
                    rawProv.Guards[gi].CompB,
                    rawProv.Guards[gi].CmpOp,
                    rawProv.Guards[gi].Flags,
                };
            }
            for (uint8_t si = 0U;
                 si < rawProv.SumTermCount && si < Fast::Renderer3ds::kPicaPrimaryColorAlphaMaxSumTerms;
                 ++si) {
                provenance.SumTerms[si] = {
                    rawProv.SumTerms[si].Row0,
                    rawProv.SumTerms[si].Comp0,
                    rawProv.SumTerms[si].Row1,
                    rawProv.SumTerms[si].Comp1,
                };
            }
            plan.VertexShader.PrimaryColorAlphaProvenance = provenance;
            if (alphaState != nullptr) {
                alphaState->UsedBoolMask = usedBoolMask;
                effBoolMask = static_cast<uint16_t>(rawBoolMask & usedBoolMask);
                if (provenance.Kind != Fast::Renderer3ds::PicaPrimaryColorAlphaKind::Unknown &&
                    provenance.Kind != Fast::Renderer3ds::PicaPrimaryColorAlphaKind::Unmapped) {
                    alphaState->EverSolved = true;
                } else if (provenance.Kind == Fast::Renderer3ds::PicaPrimaryColorAlphaKind::Unknown) {
                    if (alphaState->UnknownMisses < 0xFFFFU) {
                        ++alphaState->UnknownMisses;
                    }
                }
                alphaState->Cached = true;
                alphaState->BoolDependent = alphaState->BoolDependent || boolDependent;
                alphaState->LoopIntDependent = alphaState->LoopIntDependent || loopIntDependent;
                alphaState->FloatGuarded = alphaState->FloatGuarded || floatGuardDependent;
                uint8_t slot = 0U;
                if (!alphaState->BoolDependent &&
                    !alphaState->LoopIntDependent &&
                    !alphaState->FloatGuarded) {
                    slot = 0U;
                    alphaState->CacheCount = 1U;
                    alphaState->CacheNext = 0U;
                } else if (alphaState->CacheCount <
                           Sm3dlPicaVulkanPrimaryAlphaState::kCacheCapacity) {
                    slot = alphaState->CacheCount++;
                } else {
                    slot = alphaState->CacheNext;
                    alphaState->CacheNext = static_cast<uint8_t>(
                        (slot + 1U) % Sm3dlPicaVulkanPrimaryAlphaState::kCacheCapacity);
                }
                alphaState->Cache[slot] = {
                    effBoolMask, intUniforms, floatGuardDependent, provenance};
                alphaState->LastSlot = slot;
            }
        }
    }

    auto buildFragmentStructuralKey =
        [&](Sm3dlPicaVulkanFragmentStructuralStateKey& key,
            uint32_t flags) -> bool {
        const uint32_t* page4 = packet.Registers.PageData(0x080U >> 5U);
        const uint32_t* page5 = packet.Registers.PageData(0x0A0U >> 5U);
        const uint32_t* page6 = packet.Registers.PageData(0x0C0U >> 5U);
        const uint32_t* page7 = packet.Registers.PageData(0x0E0U >> 5U);
        const uint32_t* page8 = packet.Registers.PageData(0x100U >> 5U);
        const uint32_t* page14 = packet.Registers.PageData(0x1C0U >> 5U);

        const uint32_t reg080 = page4[0x080U & 31U];
        const uint32_t reg08F = page4[0x08FU & 31U] & 1U;
        const uint32_t reg1C6 = page14[0x1C6U & 31U];
        const bool lightingEnabled = (reg08F != 0U) && ((reg1C6 & 1U) == 0U);
        key.StateFlags = flags;
        key.Reg080 = reg080;
        key.Reg08F = reg08F;
        key.Reg0E0 = page7[0x0E0U & 31U] & 0x0001FF07U;
        key.Reg100Low = page8[0x100U & 31U] & 3U;
        key.Reg104Mask = page8[0x104U & 31U] & 0x71U;

        for (size_t s = 0; s < 4U; ++s) {
            const size_t base = s * 8U;
            key.TevWords[s * 4U + 0U] = page6[base];
            key.TevWords[s * 4U + 1U] = page6[base + 1U];
            key.TevWords[s * 4U + 2U] = page6[base + 2U];
            key.TevWords[s * 4U + 3U] = page6[base + 4U];
        }
        for (size_t s = 0; s < 2U; ++s) {
            const size_t base = 0x10U + s * 8U;
            key.TevWords[(4U + s) * 4U + 0U] = page7[base];
            key.TevWords[(4U + s) * 4U + 1U] = page7[base + 1U];
            key.TevWords[(4U + s) * 4U + 2U] = page7[base + 2U];
            key.TevWords[(4U + s) * 4U + 3U] = page7[base + 4U];
        }
        key.LightingWords.fill(0U);
        if (lightingEnabled) {
            const uint32_t reg1C2 = page14[0x1C2U & 31U];
            const uint32_t reg1D9 = page14[0x1D9U & 31U];
            key.LightingWords[0] = reg1C2;
            key.LightingWords[1] = page14[0x1C3U & 31U];
            key.LightingWords[2] = page14[0x1C4U & 31U];
            key.LightingWords[3] = reg1C6;
            key.LightingWords[4] = page14[0x1D0U & 31U];
            key.LightingWords[5] = page14[0x1D1U & 31U];
            key.LightingWords[6] = page14[0x1D2U & 31U];
            key.LightingWords[7] = reg1D9;
            const uint32_t numLights = std::min<uint32_t>((reg1C2 & 7U) + 1U, 8U);
            uint8_t activeLightMask = 0U;
            for (uint32_t slot = 0U; slot < numLights; ++slot) {
                const uint32_t idx = (reg1D9 >> (slot * 4U)) & 7U;
                activeLightMask |= static_cast<uint8_t>(1U << idx);
            }
            for (size_t pageIdx = 0; pageIdx < 4U; ++pageIdx) {
                const bool need0 = (activeLightMask & (1U << (pageIdx * 2U))) != 0U;
                const bool need1 = (activeLightMask & (1U << (pageIdx * 2U + 1U))) != 0U;
                if (!need0 && !need1) {
                    continue;
                }
                const uint32_t* lPage = packet.Registers.PageData((0x140U >> 5U) + pageIdx);
                if (need0) {
                    key.LightingWords[8U + pageIdx * 2U + 0U] = lPage[0x09U];
                }
                if (need1) {
                    key.LightingWords[8U + pageIdx * 2U + 1U] = lPage[0x19U];
                }
            }
        }
        bool procTexReferenced = false;
        if ((reg080 & (1U << 10U)) != 0U) {
            bool shadowProcTexReferenced = false;
            if (lightingEnabled) {
                const auto& lighting =
                    Fast::Sm3dl::DecodePicaFragmentLighting(packet.Registers);
                shadowProcTexReferenced =
                    lighting.ShadowFactorEnabled && lighting.ShadowTextureUnit == 3U;
            }
            procTexReferenced =
                Sm3dlPicaReferencesProceduralTexture(packet) ||
                shadowProcTexReferenced;
        }
        if (procTexReferenced) {
            std::memcpy(key.ProcTexWords.data(), page5 + (0x0A8U & 31U),
                        6U * sizeof(uint32_t));
            key.ProcTexWords[6] = 0U;
            key.ProcTexWords[7] = 0U;
            const auto lutId = [](const auto& lut, uint64_t& out) -> bool {
                if (lut.IsZero()) {
                    out = 0U;
                    return true;
                }
                const uint64_t id = lut.MutationIdentity();
                if (id == 0U) return false;
                out = id;
                return true;
            };
            if (!lutId(packet.ProcTexLuts.Noise, key.ProcTexLutIdentities[0]) ||
                !lutId(packet.ProcTexLuts.ColorMap, key.ProcTexLutIdentities[1]) ||
                !lutId(packet.ProcTexLuts.AlphaMap, key.ProcTexLutIdentities[2]) ||
                !lutId(packet.ProcTexLuts.Color, key.ProcTexLutIdentities[3]) ||
                !lutId(packet.ProcTexLuts.ColorDifference,
                       key.ProcTexLutIdentities[4])) {
                return false;
            }
        } else {
            key.ProcTexWords.fill(0U);
            key.ProcTexLutIdentities.fill(0U);
        }
        return true;
    };

    uint64_t canonicalFragmentProgramId = 0U;
    const auto needsTevProgramForBackendOpt = [&]() noexcept -> bool {
        const auto& om = submission.State.OutputMerger;
        if (om.FragmentOperationMode != 0U) {
            return false;
        }
        // Alpha-tested draws (except Always, which folds out in v8+) need
        // TevProgram to prove AlwaysPass / AlwaysFail in the backend.
        const uint32_t reg104 = packet.Registers[0x104U];
        const bool alphaTestOn = (reg104 & 1U) != 0U;
        const uint8_t alphaFn = static_cast<uint8_t>((reg104 >> 4U) & 7U);
        if (alphaTestOn && alphaFn != 1U) {
            return true;
        }
        // Depth-writing DepthCompare=Always clear-quad candidates need
        // TevProgram to prove constant output RGBA.
        if (om.Depth.WriteEnabled &&
            (!om.Depth.TestEnabled ||
             om.Depth.Compare == Sm3dlPicaCompareFunction::Always)) {
            if (!om.Blend.Enabled) {
                return true;
            }
            using E = Sm3dlPicaBlendEquation;
            using F = Sm3dlPicaBlendFactor;
            const auto& b = om.Blend;
            if (b.ColorEquation == E::Add && b.AlphaEquation == E::Add &&
                b.SourceColor == F::One && b.DestinationColor == F::Zero &&
                b.SourceAlpha == F::One && b.DestinationAlpha == F::Zero) {
                return true;
            }
        }
        // Blended read-only Z/S draws (alpha-zero no-op skip candidates).
        const bool stencilWrites =
            om.Stencil.Enabled && om.Stencil.WriteMask != 0U &&
            !(om.Stencil.Fail == Sm3dlPicaStencilAction::Keep &&
              om.Stencil.DepthFail == Sm3dlPicaStencilAction::Keep &&
              om.Stencil.Pass == Sm3dlPicaStencilAction::Keep);
        return om.Blend.Enabled && !om.Depth.WriteEnabled && !stencilWrites &&
               (om.ColorWriteMask & 0xFU) != 0U;
    };

    const auto isCutoutPrepassSourceCandidate = [&]() noexcept -> bool {
        if (!Fast::Deko3dCutoutPrepassActive()) {
            return false;
        }
        const uint32_t reg104 = packet.Registers[0x104U];
        const bool hasAlphaTest = (reg104 & 1U) != 0U;
        const uint8_t alphaFn = static_cast<uint8_t>((reg104 >> 4U) & 7U);
        const auto& om = submission.State.OutputMerger;
        if (!om.Depth.TestEnabled || !om.Depth.WriteEnabled ||
            om.Stencil.Enabled || om.FragmentOperationMode != 0U ||
            (om.ColorWriteMask & 0xFU) == 0U ||
            submission.State.Viewport.GlyphOutline > 0.0F ||
            !hasAlphaTest || alphaFn < 4U || alphaFn > 7U ||
            !Fast::Sm3dl::IsPicaFragmentLightingEnabled(packet.Registers)) {
            return false;
        }
        if (om.Depth.Compare != Sm3dlPicaCompareFunction::Less &&
            om.Depth.Compare != Sm3dlPicaCompareFunction::LessOrEqual &&
            om.Depth.Compare != Sm3dlPicaCompareFunction::Greater &&
            om.Depth.Compare != Sm3dlPicaCompareFunction::GreaterOrEqual) {
            return false;
        }
        // Match PlanPicaOutputMerger: fold identity blend Add(One, Zero, One, Zero)
        // as non-blended (CTR engines routinely keep reg 0x100 blend bit set with
        // identity factors on opaque and alpha-tested world geometry).
        if (!om.Blend.Enabled) {
            return om.LogicOperation == Sm3dlPicaLogicOperation::Copy;
        }
        using E = Sm3dlPicaBlendEquation;
        using F = Sm3dlPicaBlendFactor;
        const auto& b = om.Blend;
        return b.ColorEquation == E::Add && b.AlphaEquation == E::Add &&
               b.SourceColor == F::One && b.DestinationColor == F::Zero &&
               b.SourceAlpha == F::One && b.DestinationAlpha == F::Zero;
    };

    bool fragmentStructuralHit = false;
    Sm3dlPicaVulkanFragmentStructuralStateKey fragStructuralKey(
        kSm3dlPicaUninitialized);
    size_t fL1Slot = 0U;
    bool fragCacheable = false;
    bool fPageCacheable = false;
    uint64_t fSlots4To7 = 0U;
    uint64_t fSlots10To13 = 0U;
    uint64_t fSlots8_14_Flags = 0U;
    size_t fPageSlot = 0U;
    if (shaderCache != nullptr) {
        const auto& state = submission.State;
        if (state.Textures[0].Type < 16U && state.Textures[1].Type < 16U &&
            state.Textures[2].Type < 16U) {
            const Sm3dlPicaTevMode tevMode = shaderCache->TevMode;
            const bool fastMath = TevExpressions::FragmentFastMath();
            const bool fastMathV8 = TevExpressions::FragmentFastMathV8();
            const bool fastMathV9 = TevExpressions::FragmentFastMathV9();
            const bool fastMathV10 = TevExpressions::FragmentFastMathV10();
            const bool fastMathV11 = TevExpressions::FragmentFastMathV11();
            const bool deko3dHw = TevExpressions::FragmentDeko3dHwFeaturesEnabled();
            const bool useFoldedDepth = fastMathV9 && deko3dHw;
            const bool hasValidLuts =
                packet.LightingLuts != nullptr &&
                packet.LightingLuts->ContentHashAvailable &&
                packet.LightingLuts->ContentHash != 0U;
            uint32_t flags = state.Texture2UsesCoordinate1 ? 1U : 0U;
            if (state.Textures[0].Enabled) flags |= 1U << 1U;
            if (state.Textures[1].Enabled) flags |= 1U << 2U;
            if (state.Textures[2].Enabled) flags |= 1U << 3U;
            flags |= (static_cast<uint32_t>(state.Textures[0].Type) << 4U);
            flags |= (static_cast<uint32_t>(state.Textures[1].Type) << 8U);
            flags |= (static_cast<uint32_t>(state.Textures[2].Type) << 12U);
            const bool specRasterDepth =
                useFoldedDepth
                    ? Sm3dlPicaFragmentDepthCanFoldToViewport(
                          packet, state, Sm3dlPicaTevMode::Specialized)
                    : Sm3dlPicaFragmentDepthIsRasterDepth(
                          state, Sm3dlPicaTevMode::Specialized);
            if (specRasterDepth) {
                flags |= 1U << 16U;
            }
            if (tevMode == Sm3dlPicaTevMode::Specialized
                    ? specRasterDepth
                    : (useFoldedDepth
                           ? Sm3dlPicaFragmentDepthCanFoldToViewport(
                                 packet, state, tevMode)
                           : Sm3dlPicaFragmentDepthIsRasterDepth(state, tevMode))) {
                flags |= 1U << 17U;
            }
            flags |= (static_cast<uint32_t>(tevMode) & 3U) << 18U;
            if (fastMath) flags |= 1U << 20U;
            if (shaderCache->UberFragments) flags |= 1U << 21U;
            if (hasValidLuts) flags |= 1U << 22U;
            if (fastMathV8) flags |= 1U << 23U;
            if (fastMathV9 &&
                Sm3dlPicaFragmentOutputAlphaDead(packet, state, tevMode)) {
                flags |= 1U << 24U;
            }
            if (useFoldedDepth &&
                Sm3dlPicaCanUseRopAlphaTest(packet, state, tevMode)) {
                flags |= 1U << 25U;
            }
            if (fastMathV9) flags |= 1U << 26U;
            if (deko3dHw) flags |= 1U << 27U;
            if (fastMathV10) flags |= 1U << 28U;
            if (fastMathV11) flags |= 1U << 29U;
            if (isCutoutPrepassSourceCandidate() &&
                tevMode == Sm3dlPicaTevMode::Specialized &&
                !Sm3dlPicaCanUseRopAlphaTest(packet, state, tevMode)) {
                flags |= 1U << 30U;
            }

            Sm3dlPicaVulkanShaderSourceCache::FragmentStructuralMap::value_type*
                fNode = nullptr;
            if (regSlabId != 0U) {
                fPageCacheable = true;
                fSlots4To7 =
                    static_cast<uint64_t>(packet.Registers.PageSlot(4U)) |
                    (static_cast<uint64_t>(packet.Registers.PageSlot(5U)) << 16U) |
                    (static_cast<uint64_t>(packet.Registers.PageSlot(6U)) << 32U) |
                    (static_cast<uint64_t>(packet.Registers.PageSlot(7U)) << 48U);
                fSlots10To13 =
                    static_cast<uint64_t>(packet.Registers.PageSlot(10U)) |
                    (static_cast<uint64_t>(packet.Registers.PageSlot(11U)) << 16U) |
                    (static_cast<uint64_t>(packet.Registers.PageSlot(12U)) << 32U) |
                    (static_cast<uint64_t>(packet.Registers.PageSlot(13U)) << 48U);
                fSlots8_14_Flags =
                    static_cast<uint64_t>(packet.Registers.PageSlot(8U)) |
                    (static_cast<uint64_t>(packet.Registers.PageSlot(14U)) << 16U) |
                    (static_cast<uint64_t>(flags) << 32U);
                const auto matchesFragPage =
                    [&](const Sm3dlPicaVulkanShaderSourceCache::FragmentPageL1Entry& e) noexcept {
                        return e.SlabId == regSlabId &&
                               ((e.Slots4To7 ^ fSlots4To7) |
                                (e.Slots10To13 ^ fSlots10To13) |
                                (e.Slots8_14_Flags ^ fSlots8_14_Flags)) == 0U;
                    };
                if (matchesFragPage(l1->LastFragmentPage)) {
                    fNode = l1->LastFragmentPage.Node;
                } else {
                    constexpr uint64_t kMul1 = 0x9E3779B97F4A7C15ULL;
                    constexpr uint64_t kMul2 = 0xBF58476D1CE4E5B9ULL;
                    fPageSlot = static_cast<size_t>(
                        MixPlanHash64(fSlots4To7 ^ (fSlots10To13 * kMul1) ^
                                      (fSlots8_14_Flags * kMul2)) &
                        (Sm3dlPicaVulkanShaderSourceCache::kFragmentPageL1Slots - 1U));
                    const auto& fpEntry = l1->FragmentPageL1[fPageSlot];
                    if (matchesFragPage(fpEntry)) {
                        fNode = fpEntry.Node;
                        l1->LastFragmentPage = fpEntry;
                    }
                }
            }
            if (fNode == nullptr) {
                fragCacheable =
                    buildFragmentStructuralKey(fragStructuralKey, flags);
                if (fragCacheable) {
                    const size_t fL1Mask =
                        useNewCaches
                            ? (Sm3dlPicaVulkanShaderSourceCache::kStructuralL1Slots - 1U)
                            : 63U;
                    fL1Slot =
                        MixPlanHash64(
                            Sm3dlPicaVulkanFragmentStructuralStateKeyHash{}(
                                fragStructuralKey)) &
                        fL1Mask;
                    fNode = l1->FragmentStructuralL1[fL1Slot];
                    if (fNode == nullptr || !(fNode->first == fragStructuralKey)) {
                        const auto fragIt =
                            shaderCache->FragmentStructuralStates.find(
                                fragStructuralKey);
                        if (fragIt != shaderCache->FragmentStructuralStates.end()) {
                            fNode = &*fragIt;
                            l1->FragmentStructuralL1[fL1Slot] = fNode;
                        } else {
                            fNode = nullptr;
                        }
                    }
                    if (fNode != nullptr && fNode->second.HasSource &&
                        fPageCacheable &&
                        (fragStructuralKey.Reg080 & (1U << 10U)) == 0U) {
                        const Sm3dlPicaVulkanShaderSourceCache::FragmentPageL1Entry fp{
                            regSlabId, fSlots4To7, fSlots10To13, fSlots8_14_Flags,
                            fNode};
                        l1->FragmentPageL1[fPageSlot] = fp;
                        l1->LastFragmentPage = fp;
                    }
                }
            }
            if (fNode != nullptr && fNode->second.HasSource) {
                const auto& cached = fNode->second;
                canonicalFragmentProgramId = cached.CanonicalProgramId;
                plan.FragmentFeatures = cached.Features;
                plan.FragmentShader.StateKey = cached.ShaderStateKey;
                plan.FragmentShader.PrewarmedDkshKey = cached.PrewarmedDkshKey;
                plan.FragmentShader.PrewarmedUsedUniformBytes =
                    cached.PrewarmedUsedUniformBytes;
                plan.FragmentShader.DialectFlags = cached.DialectFlags;
                plan.FragmentShader.PrewarmedStageFlags =
                    cached.PrewarmedStageFlags;
                if (cached.PrewarmedDkshKey != 0U &&
                    !plan.FragmentShader.Source.empty()) {
                    plan.FragmentShader.Source.clear();
                }
                AssignSharedPtr(plan.SharedFragmentShaderSource, cached.Source);
                plan.FragmentShader.SourceIdentity = cached.Identity;
                if (!minimalPlan) {
                    plan.FragmentShader.Hooks = cached.Hooks;
                } else if (plan.HasUninitializedLightBinding()) {
                    plan.FragmentShader.Hooks = {};
                }
                if (cached.HasUber && cached.Uber.Available) {
                    plan.UberFragmentShader.StateKey = cached.Uber.StateKey;
                    plan.UberFragmentShader.SourceIdentity = cached.Uber.Identity;
                    if (!minimalPlan) {
                        plan.UberFragmentShader.Hooks = cached.Uber.Hooks;
                    } else if (plan.HasUninitializedLightBinding()) {
                        plan.UberFragmentShader.Hooks = {};
                    }
                    AssignSharedPtr(plan.SharedUberFragmentShaderSource,
                                    cached.Uber.Source);
                } else {
                    if (plan.HasUninitializedLightBinding()) {
                        plan.UberFragmentShader = {};
                    } else if (plan.UberFragmentShader.StateKey != 0U) {
                        if (minimalPlan) {
                            plan.UberFragmentShader.StateKey = 0U;
                            plan.UberFragmentShader.SourceIdentity = {};
                        } else {
                            plan.UberFragmentShader = {};
                        }
                    }
                    if (plan.SharedUberFragmentShaderSource != nullptr) {
                        plan.SharedUberFragmentShaderSource.reset();
                    }
                }
                if (cached.HasNoDiscardVariant) {
                    plan.NoDiscardFragmentShader.StateKey =
                        cached.NoDiscardShaderStateKey;
                    plan.NoDiscardFragmentShader.SourceIdentity =
                        cached.NoDiscardIdentity;
                    plan.NoDiscardFragmentShader.PrewarmedDkshKey =
                        cached.NoDiscardPrewarmedDkshKey;
                    plan.NoDiscardFragmentShader.PrewarmedUsedUniformBytes =
                        cached.NoDiscardPrewarmedUsedUniformBytes;
                    plan.NoDiscardFragmentShader.PrewarmedStageFlags =
                        cached.NoDiscardPrewarmedStageFlags;
                    AssignSharedPtr(plan.SharedNoDiscardFragmentShaderSource,
                                    cached.NoDiscardSource);
                } else {
                    if (plan.HasUninitializedLightBinding() ||
                        plan.NoDiscardFragmentShader.StateKey != 0U) {
                        plan.NoDiscardFragmentShader = {};
                    }
                    if (plan.SharedNoDiscardFragmentShaderSource != nullptr) {
                        plan.SharedNoDiscardFragmentShaderSource.reset();
                    }
                }
                const bool skipDisabledLighting = minimalPlan;
                const bool skipProgramUniforms =
                    minimalPlan && !(cached.HasUber && cached.Uber.Available) &&
                    shaderCache->TevMode == Sm3dlPicaTevMode::Specialized;
                PopulateSm3dlPicaFragmentUniformState(
                    submission.Packet, plan.FragmentShader.Uniforms,
                    &cached.TevProgram, &cached.LightingProgram,
                    cached.ProgramRevision, skipDisabledLighting,
                    skipProgramUniforms);
                if (!skipProgramUniforms) {
                    plan.FragmentShader.TevProgramValid = true;
                } else if (cached.HasTevProgram &&
                           needsTevProgramForBackendOpt()) {
                    plan.FragmentShader.Uniforms.TevProgram = cached.TevProgram;
                    plan.FragmentShader.TevProgramValid = true;
                } else {
                    plan.FragmentShader.TevProgramValid = false;
                }
                ++shaderCache->FragmentHits;
                fragmentStructuralHit = true;
            }
        }
    }

    if (!fragmentStructuralHit) {
        if (shaderCache != nullptr) {
            canonicalFragmentProgramId =
                BuildSm3dlPicaCanonicalFragmentProgramId(
                    submission.Packet, submission.State);
        }
        plan.FragmentFeatures = AnalyzeSm3dlPicaFragmentFeatures(
            submission.Packet, submission.State);
        const Sm3dlPicaTevMode activeTevMode =
            shaderCache != nullptr ? shaderCache->TevMode
                                   : Sm3dlPicaTevMode::Specialized;
        const bool fragFastMath = TevExpressions::FragmentFastMath();
        const bool fragFastMathV8 = TevExpressions::FragmentFastMathV8();
        const bool fragFastMathV9 = TevExpressions::FragmentFastMathV9();
        const bool fragFastMathV10 = TevExpressions::FragmentFastMathV10();
        const bool fragFastMathV11 = TevExpressions::FragmentFastMathV11();
        const uint16_t fragDialectFlags = static_cast<uint16_t>(
            (fragFastMath ? Fast::Deko3d::kShaderDialectFastMath : 0U) |
            ((fragFastMath && fragFastMathV8)
                 ? Fast::Deko3d::kShaderDialectFastMathV8
                 : 0U) |
            ((fragFastMath && fragFastMathV8 && fragFastMathV9)
                 ? Fast::Deko3d::kShaderDialectFastMathV9
                 : 0U) |
            ((fragFastMath && fragFastMathV8 && fragFastMathV9 && fragFastMathV10)
                 ? Fast::Deko3d::kShaderDialectFastMathV10
                 : 0U) |
            ((fragFastMath && fragFastMathV8 && fragFastMathV9 &&
              fragFastMathV10 && fragFastMathV11)
                 ? Fast::Deko3d::kShaderDialectFastMathV11
                 : 0U) |
            (activeTevMode == Sm3dlPicaTevMode::Parametric
                 ? Fast::Deko3d::kShaderDialectParametric
                 : 0U));
        const uint64_t fragmentShaderKey =
            ComputeSm3dlPicaFragmentShaderStateKey(
                submission.Packet, submission.State, activeTevMode);
        // The text depends on the fragment arithmetic mode as well, which the
        // comparison cycle can turn while the game runs: one cache entry per mode.
        const uint64_t fragmentCacheKey =
            fragmentShaderKey ^
            (fragFastMath ? 0x9E3779B97F4A7C15ULL : 0ULL) ^
            (fragFastMathV8 ? 0xD1B54A32D192ED03ULL : 0ULL) ^
            (fragFastMathV9 ? 0x94D049BB133111EBULL : 0ULL) ^
            (fragFastMathV10 ? 0xBF58476D1CE4E5B9ULL : 0ULL) ^
            (fragFastMathV11 ? 0x2545F4914F6CDD1DULL : 0ULL);
        const bool needsCutoutSources =
            isCutoutPrepassSourceCandidate() &&
            activeTevMode == Sm3dlPicaTevMode::Specialized &&
            !Sm3dlPicaCanUseRopAlphaTest(submission.Packet, submission.State,
                                         activeTevMode);
        const auto cachedFragment =
            shaderCache != nullptr
                ? shaderCache->FragmentSources.find(fragmentCacheKey)
                : decltype(shaderCache->FragmentSources.find(fragmentCacheKey)){};
        const bool hasCachedFragment =
            shaderCache != nullptr &&
            cachedFragment != shaderCache->FragmentSources.end() &&
            cachedFragment->second.DialectFlags == fragDialectFlags;
        if (hasCachedFragment &&
            (!needsCutoutSources || cachedFragment->second.Source != nullptr)) {
            plan.FragmentShader.StateKey = fragmentShaderKey;
            plan.FragmentShader.PrewarmedDkshKey =
                cachedFragment->second.PrewarmedDkshKey;
            plan.FragmentShader.PrewarmedUsedUniformBytes =
                cachedFragment->second.PrewarmedUsedUniformBytes;
            plan.FragmentShader.DialectFlags = fragDialectFlags;
            plan.FragmentShader.PrewarmedStageFlags =
                cachedFragment->second.PrewarmedStageFlags;
            if (cachedFragment->second.PrewarmedDkshKey != 0U &&
                !plan.FragmentShader.Source.empty()) {
                plan.FragmentShader.Source.clear();
            }
            AssignSharedPtr(plan.SharedFragmentShaderSource,
                            cachedFragment->second.Source);
            plan.FragmentShader.SourceIdentity = cachedFragment->second.Identity;
            const auto cachedHooks =
                shaderCache->FragmentHooks.find(fragmentCacheKey);
            if (cachedHooks != shaderCache->FragmentHooks.end()) {
                plan.FragmentShader.Hooks = cachedHooks->second;
            } else {
                plan.FragmentShader.Hooks = {};
            }
            const bool skipProgramUniforms =
                minimalPlan && activeTevMode == Sm3dlPicaTevMode::Specialized &&
                plan.FragmentShader.PrewarmedDkshKey != 0U;
            PopulateSm3dlPicaFragmentUniformState(
                submission.Packet, plan.FragmentShader.Uniforms, nullptr,
                nullptr, 0U, minimalPlan, skipProgramUniforms);
            plan.FragmentShader.TevProgramValid = !skipProgramUniforms;
            ++shaderCache->FragmentHits;
        } else {
            Sm3dlPicaVulkanShaderSourceCache::WarmDkshLookupResult warmFrag{};
            bool warmFragHit = false;
            if (hasCachedFragment && cachedFragment->second.PrewarmedDkshKey != 0U) {
                warmFrag.DkshKey = cachedFragment->second.PrewarmedDkshKey;
                warmFrag.UsedUniformBytes =
                    cachedFragment->second.PrewarmedUsedUniformBytes;
                warmFrag.StageFlags =
                    cachedFragment->second.PrewarmedStageFlags;
                warmFragHit = true;
            } else {
                warmFragHit =
                    shaderCache != nullptr && minimalPlan &&
                    submission.State.OutputMerger.FragmentOperationMode != 3U &&
                    shaderCache->WarmDkshLookup != nullptr &&
                    shaderCache->WarmDkshLookup(
                        Fast::Deko3d::ShaderStage::Fragment, fragmentShaderKey,
                        fragDialectFlags, warmFrag,
                        shaderCache->WarmDkshLookupUserData) &&
                    warmFrag.DkshKey != 0U;
            }
            if (warmFragHit) {
                plan.FragmentShader.StateKey = fragmentShaderKey;
                plan.FragmentShader.PrewarmedDkshKey = warmFrag.DkshKey;
                plan.FragmentShader.PrewarmedUsedUniformBytes =
                    warmFrag.UsedUniformBytes;
                plan.FragmentShader.DialectFlags = fragDialectFlags;
                plan.FragmentShader.PrewarmedStageFlags = warmFrag.StageFlags;
                plan.FragmentShader.SourceIdentity =
                    MakePrewarmedPicaShaderSourceIdentity(
                        Fast::Deko3d::ShaderStage::Fragment, fragmentShaderKey,
                        fragDialectFlags, warmFrag.DkshKey);
                if (!plan.FragmentShader.Source.empty()) {
                    plan.FragmentShader.Source.clear();
                }
                if (needsCutoutSources) {
                    auto cutoutFrag =
                        std::make_unique<Sm3dlPicaGeneratedFragmentShader>(
                            kSm3dlPicaUninitialized);
                    const auto cutoutGenStarted =
                        std::chrono::steady_clock::now();
                    const bool cutoutOk = GenerateSm3dlPicaFragmentShader(
                        submission.Packet, submission.State, *cutoutFrag,
                        nullptr, Sm3dlPicaShaderBuildPurpose::RuntimeDraw,
                        activeTevMode);
                    RecordShaderGenElapsed(cutoutGenStarted);
                    if (cutoutOk) {
                        plan.SharedFragmentShaderSource =
                            std::make_shared<const std::string>(
                                std::move(cutoutFrag->Source));
                    } else if (plan.SharedFragmentShaderSource != nullptr) {
                        plan.SharedFragmentShaderSource.reset();
                    }
                } else if (plan.SharedFragmentShaderSource != nullptr) {
                    plan.SharedFragmentShaderSource.reset();
                }
                if (plan.HasUninitializedLightBinding()) {
                    plan.FragmentShader.Hooks = {};
                }
                const bool skipProgramUniforms =
                    (activeTevMode == Sm3dlPicaTevMode::Specialized);
                PopulateSm3dlPicaFragmentUniformState(
                    submission.Packet, plan.FragmentShader.Uniforms, nullptr,
                    nullptr, 0U, true, skipProgramUniforms);
                plan.FragmentShader.TevProgramValid = !skipProgramUniforms;
                shaderCache->FragmentSources.insert_or_assign(
                    fragmentCacheKey,
                    Sm3dlPicaVulkanCachedShaderSource{
                        plan.SharedFragmentShaderSource,
                        plan.FragmentShader.SourceIdentity,
                        nullptr,
                        warmFrag.DkshKey,
                        warmFrag.UsedUniformBytes,
                        fragDialectFlags,
                        warmFrag.StageFlags,
                        0U});
                ++shaderCache->WarmDkshFragmentHits;
                ++shaderCache->FragmentHits;
            } else {
                const auto genStarted = std::chrono::steady_clock::now();
                const bool fragOk = GenerateSm3dlPicaFragmentShader(
                    submission.Packet, submission.State, plan.FragmentShader,
                    error, Sm3dlPicaShaderBuildPurpose::RuntimeDraw,
                    activeTevMode);
                RecordShaderGenElapsed(genStarted);
                if (!fragOk) {
                    return false;
                }
                plan.FragmentShader.PrewarmedDkshKey = 0U;
                plan.FragmentShader.PrewarmedUsedUniformBytes = 0U;
                plan.FragmentShader.DialectFlags = fragDialectFlags;
                plan.FragmentShader.PrewarmedStageFlags =
                    Fast::Deko3d::ComputeCanonicalShaderStageFlags(
                        Fast::Deko3d::ShaderStage::Fragment,
                        plan.FragmentShader.Source);
                plan.FragmentShader.TevProgramValid = true;
                if (shaderCache != nullptr) {
                    plan.SharedFragmentShaderSource =
                        std::make_shared<const std::string>(
                            std::move(plan.FragmentShader.Source));
                    shaderCache->FragmentSources.insert_or_assign(
                        fragmentCacheKey,
                        Sm3dlPicaVulkanCachedShaderSource{
                            plan.SharedFragmentShaderSource,
                            plan.FragmentShader.SourceIdentity,
                            nullptr,
                            0U,
                            0U,
                            fragDialectFlags,
                            plan.FragmentShader.PrewarmedStageFlags,
                            0U});
                    shaderCache->FragmentHooks.insert_or_assign(
                        fragmentCacheKey,
                        plan.FragmentShader.Hooks);
                    ++shaderCache->FragmentMisses;
                } else if (plan.SharedFragmentShaderSource != nullptr) {
                    plan.SharedFragmentShaderSource.reset();
                }
            }
        }
        Sm3dlPicaVulkanCachedUberFragment cachedUber;
        bool hasUber = false;
        bool uberAttached = false;
        if (shaderCache != nullptr && shaderCache->UberFragments &&
            plan.FragmentShader.PrewarmedDkshKey == 0U) {
            auto uber = shaderCache->UberFragmentsBySpecializedKey.find(
                fragmentCacheKey);
            if (uber == shaderCache->UberFragmentsBySpecializedKey.end()) {
                Sm3dlPicaVulkanCachedUberFragment entry;
                // A draw the parametric program cannot express keeps only its
                // specialized program; that is reported by the backend.
                std::string uberError;
                const auto uberGenStarted = std::chrono::steady_clock::now();
                entry.Available = BuildSm3dlPicaParametricFragmentShaderCached(
                    submission.Packet, submission.State,
                    shaderCache->ParametricFragmentTemplates,
                    entry.StateKey, entry.Source, entry.Identity, entry.Hooks,
                    &uberError, Sm3dlPicaShaderBuildPurpose::RuntimeDraw);
                RecordShaderGenElapsed(uberGenStarted);
                static const bool diagnostics = [] {
                    const char* value = std::getenv("SM3DL_UBER_DIAGNOSTICS");
                    return value != nullptr && value[0] == '1';
                }();
                if (!entry.Available && diagnostics)
                    std::fprintf(stderr, "SM3DL_UBER_NO_PARAMETRIC key=%016llx error=%s\n",
                                 static_cast<unsigned long long>(fragmentShaderKey), uberError.c_str());
                uber = shaderCache->UberFragmentsBySpecializedKey.emplace(
                    fragmentCacheKey, std::move(entry)).first;
            }
            cachedUber = uber->second;
            hasUber = true;
            if (uber->second.Available) {
                plan.UberFragmentShader.StateKey = uber->second.StateKey;
                plan.UberFragmentShader.SourceIdentity = uber->second.Identity;
                plan.UberFragmentShader.Hooks = uber->second.Hooks;
                AssignSharedPtr(plan.SharedUberFragmentShaderSource,
                                uber->second.Source);
                uberAttached = true;
            }
        }
        if (!uberAttached) {
            if (plan.HasUninitializedLightBinding() ||
                plan.UberFragmentShader.StateKey != 0U) {
                plan.UberFragmentShader = {};
            }
            if (plan.SharedUberFragmentShaderSource != nullptr) {
                plan.SharedUberFragmentShaderSource.reset();
            }
        }
        bool hasNoDiscardVariant = false;
        uint64_t noDiscardStateKey = 0U;
        std::shared_ptr<const std::string> noDiscardSource;
        Sm3dl::Renderer::PicaShaderSourceIdentity noDiscardIdentity{};
        uint64_t noDiscardPrewarmedDkshKey = 0U;
        uint32_t noDiscardPrewarmedUsedUniformBytes = 0U;
        uint8_t noDiscardPrewarmedStageFlags = 0U;
        {
            const bool fragDeko3dHw =
                TevExpressions::FragmentDeko3dHwFeaturesEnabled();
            const bool useFoldedDepth = fragFastMathV9 && fragDeko3dHw;
            const uint32_t reg104 = packet.Registers[0x104U];
            const bool hasAlphaTest = (reg104 & 1U) != 0U;
            const uint8_t alphaFn = static_cast<uint8_t>((reg104 >> 4U) & 7U);
            const auto& om = submission.State.OutputMerger;
            if (activeTevMode == Sm3dlPicaTevMode::Specialized &&
                useFoldedDepth && hasAlphaTest &&
                alphaFn >= 4U && alphaFn <= 7U &&
                om.FragmentOperationMode == 0U &&
                submission.State.Viewport.GlyphOutline <= 0.0F &&
                !Sm3dlPicaCanUseRopAlphaTest(submission.Packet,
                                             submission.State, activeTevMode)) {
                auto altState = submission.State;
                altState.OutputMerger.Depth.WriteEnabled = false;
                altState.OutputMerger.Stencil.Enabled = false;
                altState.OutputMerger.Blend.Enabled = false;
                noDiscardStateKey = ComputeSm3dlPicaFragmentShaderStateKey(
                    submission.Packet, altState, activeTevMode);
                const uint64_t noDiscardCacheKey =
                    noDiscardStateKey ^
                    (fragFastMath ? 0x9E3779B97F4A7C15ULL : 0ULL) ^
                    (fragFastMathV8 ? 0xD1B54A32D192ED03ULL : 0ULL) ^
                    (fragFastMathV9 ? 0x94D049BB133111EBULL : 0ULL) ^
                    (fragFastMathV10 ? 0xBF58476D1CE4E5B9ULL : 0ULL) ^
                    (fragFastMathV11 ? 0x2545F4914F6CDD1DULL : 0ULL);
                bool resolvedNoDiscard = false;
                if (shaderCache != nullptr) {
                    const auto cachedNoDiscard =
                        shaderCache->FragmentSources.find(noDiscardCacheKey);
                    if (cachedNoDiscard != shaderCache->FragmentSources.end() &&
                        cachedNoDiscard->second.DialectFlags == fragDialectFlags) {
                        noDiscardSource = cachedNoDiscard->second.Source;
                        noDiscardIdentity = cachedNoDiscard->second.Identity;
                        noDiscardPrewarmedDkshKey =
                            cachedNoDiscard->second.PrewarmedDkshKey;
                        noDiscardPrewarmedUsedUniformBytes =
                            cachedNoDiscard->second.PrewarmedUsedUniformBytes;
                        noDiscardPrewarmedStageFlags =
                            cachedNoDiscard->second.PrewarmedStageFlags;
                        resolvedNoDiscard =
                            !needsCutoutSources || noDiscardSource != nullptr;
                    }
                }
                if (!resolvedNoDiscard && noDiscardPrewarmedDkshKey == 0U &&
                    shaderCache != nullptr && minimalPlan &&
                    shaderCache->WarmDkshLookup != nullptr) {
                    Sm3dlPicaVulkanShaderSourceCache::WarmDkshLookupResult
                        warmAlt{};
                    if (shaderCache->WarmDkshLookup(
                            Fast::Deko3d::ShaderStage::Fragment,
                            noDiscardStateKey, fragDialectFlags, warmAlt,
                            shaderCache->WarmDkshLookupUserData) &&
                        warmAlt.DkshKey != 0U) {
                        noDiscardPrewarmedDkshKey = warmAlt.DkshKey;
                        noDiscardPrewarmedUsedUniformBytes =
                            warmAlt.UsedUniformBytes;
                        noDiscardPrewarmedStageFlags = warmAlt.StageFlags;
                        noDiscardIdentity = MakePrewarmedPicaShaderSourceIdentity(
                            Fast::Deko3d::ShaderStage::Fragment,
                            noDiscardStateKey, fragDialectFlags,
                            warmAlt.DkshKey);
                        if (!needsCutoutSources) {
                            shaderCache->FragmentSources.insert_or_assign(
                                noDiscardCacheKey,
                                Sm3dlPicaVulkanCachedShaderSource{
                                    nullptr,
                                    noDiscardIdentity,
                                    nullptr,
                                    warmAlt.DkshKey,
                                    warmAlt.UsedUniformBytes,
                                    fragDialectFlags,
                                    warmAlt.StageFlags,
                                    0U});
                            resolvedNoDiscard = true;
                        }
                    }
                }
                if (!resolvedNoDiscard) {
                    auto altFrag =
                        std::make_unique<Sm3dlPicaGeneratedFragmentShader>(
                            kSm3dlPicaUninitialized);
                    const auto altGenStarted = std::chrono::steady_clock::now();
                    const bool altOk = GenerateSm3dlPicaFragmentShader(
                        submission.Packet, altState, *altFrag, nullptr,
                        Sm3dlPicaShaderBuildPurpose::RuntimeDraw, activeTevMode);
                    RecordShaderGenElapsed(altGenStarted);
                    if (altOk) {
                        if (noDiscardPrewarmedDkshKey == 0U) {
                            noDiscardPrewarmedStageFlags =
                                Fast::Deko3d::ComputeCanonicalShaderStageFlags(
                                    Fast::Deko3d::ShaderStage::Fragment,
                                    altFrag->Source);
                            noDiscardIdentity = altFrag->SourceIdentity;
                        }
                        noDiscardSource = std::make_shared<const std::string>(
                            std::move(altFrag->Source));
                        if (shaderCache != nullptr) {
                            shaderCache->FragmentSources.insert_or_assign(
                                noDiscardCacheKey,
                                Sm3dlPicaVulkanCachedShaderSource{
                                    noDiscardSource,
                                    noDiscardIdentity,
                                    nullptr,
                                    noDiscardPrewarmedDkshKey,
                                    noDiscardPrewarmedUsedUniformBytes,
                                    fragDialectFlags,
                                    noDiscardPrewarmedStageFlags,
                                    0U});
                            shaderCache->FragmentHooks.insert_or_assign(
                                noDiscardCacheKey, altFrag->Hooks);
                        }
                        resolvedNoDiscard = true;
                    } else if (noDiscardPrewarmedDkshKey != 0U) {
                        resolvedNoDiscard = true;
                    }
                }
                if (resolvedNoDiscard &&
                    (noDiscardPrewarmedDkshKey != 0U ||
                     noDiscardSource != nullptr)) {
                    hasNoDiscardVariant = true;
                    plan.NoDiscardFragmentShader.StateKey = noDiscardStateKey;
                    plan.NoDiscardFragmentShader.SourceIdentity =
                        noDiscardIdentity;
                    plan.NoDiscardFragmentShader.PrewarmedDkshKey =
                        noDiscardPrewarmedDkshKey;
                    plan.NoDiscardFragmentShader.PrewarmedUsedUniformBytes =
                        noDiscardPrewarmedUsedUniformBytes;
                    plan.NoDiscardFragmentShader.PrewarmedStageFlags =
                        noDiscardPrewarmedStageFlags;
                    AssignSharedPtr(plan.SharedNoDiscardFragmentShaderSource,
                                    noDiscardSource);
                }
            }
            if (!hasNoDiscardVariant) {
                if (plan.HasUninitializedLightBinding() ||
                    plan.NoDiscardFragmentShader.StateKey != 0U) {
                    plan.NoDiscardFragmentShader = {};
                }
                if (plan.SharedNoDiscardFragmentShaderSource != nullptr) {
                    plan.SharedNoDiscardFragmentShaderSource.reset();
                }
            }
        }
        if (fragCacheable) {
            constexpr size_t kMaxFragmentStructuralStates = 4096U;
            if (shaderCache->FragmentStructuralStates.size() >=
                kMaxFragmentStructuralStates) {
                shaderCache->FragmentStructuralStates.clear();
                l1->FragmentStructuralL1.fill(nullptr);
                l1->FragmentPageL1.fill({});
                l1->LastFragmentPage = {};
            }
            Sm3dlPicaVulkanCachedFragmentStructuralState entry;
            entry.CanonicalProgramId = canonicalFragmentProgramId;
            entry.ShaderStateKey = fragmentShaderKey;
            entry.FragmentCacheKey = fragmentCacheKey;
            entry.ProgramRevision = NextGlobalFragmentProgramRevision();
            entry.Features = plan.FragmentFeatures;
            if (plan.FragmentShader.Uniforms.ProgramRevision !=
                kSm3dlPicaProgramUnusedRevision) {
                entry.TevProgram = plan.FragmentShader.Uniforms.TevProgram;
                entry.HasTevProgram = true;
                entry.LightingProgram =
                    plan.FragmentShader.Uniforms.LightingProgram;
            } else {
                entry.HasTevProgram =
                    (Fast::Renderer3ds::DecodePicaTevProgram(
                         submission.Packet.Registers, entry.TevProgram) ==
                     Fast::Renderer3ds::PicaTevDecodeError::None);
                entry.LightingProgram = {};
                if (entry.HasTevProgram && needsTevProgramForBackendOpt()) {
                    plan.FragmentShader.Uniforms.TevProgram = entry.TevProgram;
                    plan.FragmentShader.TevProgramValid = true;
                }
            }
            entry.HasSource = true;
            entry.Source = plan.SharedFragmentShaderSource;
            entry.Identity = plan.FragmentShader.SourceIdentity;
            entry.Hooks = plan.FragmentShader.Hooks;
            entry.PrewarmedDkshKey = plan.FragmentShader.PrewarmedDkshKey;
            entry.PrewarmedUsedUniformBytes =
                plan.FragmentShader.PrewarmedUsedUniformBytes;
            entry.DialectFlags = plan.FragmentShader.DialectFlags;
            entry.PrewarmedStageFlags = plan.FragmentShader.PrewarmedStageFlags;
            entry.HasUber = hasUber;
            entry.Uber = std::move(cachedUber);
            entry.HasNoDiscardVariant = hasNoDiscardVariant;
            entry.NoDiscardShaderStateKey = noDiscardStateKey;
            entry.NoDiscardSource = std::move(noDiscardSource);
            entry.NoDiscardIdentity = noDiscardIdentity;
            entry.NoDiscardPrewarmedDkshKey = noDiscardPrewarmedDkshKey;
            entry.NoDiscardPrewarmedUsedUniformBytes =
                noDiscardPrewarmedUsedUniformBytes;
            entry.NoDiscardPrewarmedStageFlags = noDiscardPrewarmedStageFlags;
            plan.FragmentShader.Uniforms.ProgramRevision =
                (minimalPlan && !uberAttached &&
                 shaderCache->TevMode == Sm3dlPicaTevMode::Specialized)
                    ? kSm3dlPicaProgramUnusedRevision
                    : entry.ProgramRevision;
            if (minimalPlan &&
                !Fast::Sm3dl::IsPicaFragmentLightingEnabled(
                    submission.Packet.Registers)) {
                plan.FragmentShader.Uniforms.LightingRevision =
                    kSm3dlPicaLightingDisabledRevision;
            }
            const bool noProcTex =
                (fragStructuralKey.Reg080 & (1U << 10U)) == 0U;
            if (noProcTex) {
                fragStructuralKey.ProcTexLutIdentities = {};
            }
            auto [inserted, _] = shaderCache->FragmentStructuralStates.insert_or_assign(
                std::move(fragStructuralKey), std::move(entry));
            auto* insertedNode = &*inserted;
            l1->FragmentStructuralL1[fL1Slot] = insertedNode;
            if (fPageCacheable && noProcTex) {
                const Sm3dlPicaVulkanShaderSourceCache::FragmentPageL1Entry fp{
                    regSlabId, fSlots4To7, fSlots10To13, fSlots8_14_Flags,
                    insertedNode};
                l1->FragmentPageL1[fPageSlot] = fp;
                l1->LastFragmentPage = fp;
            }
        } else if (!plan.FragmentShader.TevProgramValid &&
                   needsTevProgramForBackendOpt()) {
            plan.FragmentShader.TevProgramValid =
                (Fast::Renderer3ds::DecodePicaTevProgram(
                     submission.Packet.Registers,
                     plan.FragmentShader.Uniforms.TevProgram) ==
                 Fast::Renderer3ds::PicaTevDecodeError::None);
        }
    }

    plan.VertexShader.Uniforms.CanonicalizeNormquat =
        ShouldCanonicalizePicaVertexNormalQuaternion(
            canonicalizeNormquat, plan.FragmentFeatures,
            plan.FragmentShader.Uniforms)
            ? 1
            : 0;

    if (minimalPlan) {
        if (plan.HasUninitializedLightBinding() ||
            plan.CanonicalIdentity.PipelineId != 0U ||
            plan.CanonicalIdentity.RasterStateId != 0U ||
            plan.CanonicalIdentity.VertexProgramId != 0U ||
            plan.CanonicalIdentity.FragmentProgramId != 0U) {
            plan.CanonicalIdentity = {};
        }
    } else if (l1 != nullptr) {
        uint64_t rasterStateId = 0U;
        uint64_t pipelineId = 0U;
        ResolveRasterAndPipelineIds(
            submission.Packet, submission.State,
            canonicalVertexProgramId, canonicalFragmentProgramId,
            *l1, useNewCaches, rasterStateId, pipelineId,
            ConsumeResources ? &fullNonZeroLoaderMask : nullptr);
        plan.CanonicalIdentity = BuildSm3dlPicaCanonicalDrawIdentity(
            submission.Packet, submission.State,
            canonicalVertexProgramId, canonicalFragmentProgramId,
            rasterStateId, pipelineId);
    } else {
        if constexpr (ConsumeResources) {
            fullNonZeroLoaderMask =
                ComputeFullNonZeroLoaderMask(submission.State.VertexInput.Loaders);
        }
        plan.CanonicalIdentity = BuildSm3dlPicaCanonicalDrawIdentity(
            submission.Packet, submission.State);
    }
    if constexpr (CopyState) {
        plan.SubmissionId = submission.Id;
        plan.CommandListAddress = submission.Packet.CommandListAddress;
        plan.CommandListOffsetWords = submission.Packet.CommandListOffsetWords;
        plan.CompositionDomain = submission.Packet.CompositionDomain;
        plan.Composition = submission.Packet.Composition;
        plan.State = submission.State;
    }
    if (geometryShaderEnabled) {
        plan.State.Topology = Sm3dlPicaPrimitiveTopology::TriangleList;
        plan.State.ShaderInterface.GeometryShaderEnabled = false;
    }
    const bool subLightDefault = submission.Packet.LightBinding.IsDefault();
    if (!subLightDefault) {
        if constexpr (ConsumeResources) {
            plan.LightBinding = submission.Packet.LightBinding.TakeOrCopy();
        } else {
            plan.LightBinding = submission.Packet.LightBinding.Value();
        }
        plan.LightBindingFlags = 0U;
    } else {
        if (plan.HasUninitializedLightBinding() ||
            (!plan.HasKnownDefaultLightBinding() &&
             !plan.LightBinding.IsDefault())) {
            plan.LightBinding = {};
        }
        plan.LightBindingFlags =
            ConsumeResources ? Sm3dlPicaVulkanDrawPlan::kLightBindingDefaultFlag
                             : uint8_t{0U};
    }
    if constexpr (ConsumeResources) {
        plan.NonZeroLoaderMask = fullNonZeroLoaderMask;
        plan.DeferredMetaValid.Value = true;
    } else {
        plan.DeferredMetaValid.Value = false;
        plan.NonZeroLoaderMask = 0x0FFFU;
        plan.VertexFloatUniformNonZeroPageMask = 0x00FFFFFFU;
    }
    if (submission.Packet.LightingLuts != nullptr) {
        if constexpr (ConsumeResources) {
            plan.LightingLuts = std::move(submission.Packet.LightingLuts);
        } else {
            AssignSharedPtr(plan.LightingLuts, submission.Packet.LightingLuts);
        }
    } else if (plan.LightingLuts != nullptr) {
        plan.LightingLuts.reset();
    }
    plan.Indexed = submission.State.VertexInput.Indexed;
    plan.IndicesAre16Bit =
        submission.State.VertexInput.IndicesAre16Bit;
    plan.VertexCount = submission.State.VertexInput.VertexCount;
    if (plan.VertexCount == 0U) {
        plan.PreEvaluatedClipPositionCount = 0U;
        plan.PreEvaluatedPrimaryColorMask = 0U;
        plan.Indexed = false;
        plan.IndicesAre16Bit = false;
        plan.BaseVertex = 0;
        plan.IndexPhysicalAddress = 0U;
        plan.IndexContentVersion = 0U;
        plan.IndexContentVersionAvailable = false;
        if (plan.SharedIndexBytes != nullptr) {
            plan.SharedIndexBytes.reset();
        }
        plan.SharedIndexByteOffset = 0U;
        plan.SharedIndexByteSize = 0U;
        plan.VertexBindings.clear();
        plan.VertexAttributes.clear();
        plan.GeometryIdentity = 0U;
        plan.GeometryContentVersion = 0U;
        plan.GeometryIdentityAvailable = false;
        failureGuard.Succeeded = true;
        return true;
    }
    if (submission.MinimumVertexIndex >
        static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
        SetError(error, "native PICA Vulkan base vertex exceeds signed range");
        return false;
    }
    plan.BaseVertex = plan.Indexed
                          ? -static_cast<int32_t>(
                                submission.MinimumVertexIndex)
                          : 0;
    using ResourcePtr = decltype(submission.Resources.data());
    ResourcePtr indexResource = nullptr;
    std::array<ResourcePtr, 12> loaderResources{};
    std::array<ResourcePtr, 3> textureResources{};
    if constexpr (!PreparationOnly) {
        for (auto& resource : submission.Resources) {
            switch (resource.Kind) {
            case Sm3dlPicaResourceKind::IndexBuffer:
                if (resource.Slot == 0U && indexResource == nullptr) {
                    indexResource = &resource;
                }
                break;
            case Sm3dlPicaResourceKind::VertexLoader:
                if (resource.Slot < loaderResources.size() &&
                    loaderResources[resource.Slot] == nullptr) {
                    loaderResources[resource.Slot] = &resource;
                }
                break;
            case Sm3dlPicaResourceKind::Texture:
                if (resource.Slot < textureResources.size() &&
                    textureResources[resource.Slot] == nullptr) {
                    textureResources[resource.Slot] = &resource;
                }
                break;
            }
        }
    }
    if (geometryShaderEnabled) {
        plan.Indexed = false;
        plan.IndicesAre16Bit = false;
        plan.BaseVertex = 0;
        plan.IndexPhysicalAddress = 0U;
        plan.IndexContentVersion = 0U;
        plan.IndexContentVersionAvailable = false;
        if (plan.SharedIndexBytes != nullptr) {
            plan.SharedIndexBytes.reset();
        }
        plan.SharedIndexByteOffset = 0U;
        plan.SharedIndexByteSize = 0U;
        uint32_t compactOutCount = gsConfig.CompactGsOutputCount();
        std::vector<uint8_t> emittedBytes;
        uint32_t emittedVertexCount = 3U;
        if constexpr (!PreparationOnly) {
            std::span<const uint8_t> idxBytes;
            if (submission.State.VertexInput.Indexed) {
                if (indexResource == nullptr) {
                    SetError(error, "native PICA geometry draw has no index snapshot");
                    return false;
                }
                idxBytes = indexResource->ResolvedBytes();
            }
            std::array<Sm3dlPicaGeometryLoaderSlice, 12> loaderSlices{};
            for (uint32_t loaderBits = activeLoaderMask; loaderBits != 0U;
                 loaderBits &= loaderBits - 1U) {
                const size_t loaderIndex =
                    static_cast<size_t>(std::countr_zero(loaderBits));
                auto* resource = loaderResources[loaderIndex];
                if (resource == nullptr) {
                    SetError(error, "native PICA geometry draw has no vertex snapshot");
                    return false;
                }
                loaderSlices[loaderIndex] = {
                    resource->ResolvedBytes(), resource->FirstElement};
            }
            if (!ExecuteSm3dlPicaGeometryPipelineOnCpu(
                    submission.Packet, submission.State, gsConfig, idxBytes,
                    loaderSlices, emittedBytes, emittedVertexCount,
                    compactOutCount, error)) {
                return false;
            }
        }
        plan.VertexCount = emittedVertexCount;
        auto& emittedBinding = plan.VertexBindings.emplace_back();
        emittedBinding.Binding = 0U;
        emittedBinding.ByteStride =
            static_cast<uint16_t>(compactOutCount * 16U);
        emittedBinding.InputRate = Sm3dlPicaVertexInputRate::PerVertex;
        if constexpr (!PreparationOnly) {
            emittedBinding.ContentVersion = 0U;
            emittedBinding.ContentVersionAvailable = false;
            emittedBinding.Bytes = std::move(emittedBytes);
        }
        auto& defaultBinding = plan.VertexBindings.emplace_back();
        defaultBinding.Binding = 1U;
        defaultBinding.ByteStride = 16U;
        defaultBinding.InputRate = Sm3dlPicaVertexInputRate::PerInstance;
        defaultBinding.ContentVersion = DefaultFixedBindingHash();
        defaultBinding.ContentVersionAvailable = true;
        if (shaderCache != nullptr) {
            defaultBinding.SharedBytes = kDefaultFixedBindingShared;
        } else {
            defaultBinding.Bytes.assign(
                kDefaultFixedBindingShared->begin(),
                kDefaultFixedBindingShared->end());
        }
        plan.VertexAttributes.SetSizeUninitialized(16U);
        for (uint8_t loc = 0U; loc < 16U; ++loc) {
            if (loc < compactOutCount) {
                plan.VertexAttributes[loc] = Sm3dlPicaVulkanVertexAttribute{
                    loc, 0U, Sm3dlPicaVertexFormat::Float, 4U,
                    static_cast<uint16_t>(loc * 16U)};
            } else {
                plan.VertexAttributes[loc] = Sm3dlPicaVulkanVertexAttribute{
                    loc, 1U, Sm3dlPicaVertexFormat::Float, 4U, 0U};
            }
        }
        // Emitted geometry buffers are dynamically produced on CPU per draw;
        // mark them non-persistent so backends stream them without thrashing
        // the static geometry slab cache.
        plan.GeometryIdentity = 0U;
        plan.GeometryContentVersion = 0U;
        plan.GeometryIdentityAvailable = false;
        if constexpr (PreparationOnly) {
            failureGuard.Succeeded = true;
            return true;
        }
    } else {
    if (plan.Indexed && !PreparationOnly) {
        auto* indices = indexResource;
        if (indices == nullptr) {
            SetError(error, "native PICA Vulkan draw has no index snapshot");
            return false;
        }
        plan.IndexPhysicalAddress = indices->PhysicalAddress;
        plan.IndexContentVersion = indices->ContentVersion;
        plan.IndexContentVersionAvailable = indices->ContentVersionAvailable;
        if (indices->SharedBytes != nullptr) {
          if constexpr (ConsumeResources) {
            plan.SharedIndexBytes = std::move(indices->SharedBytes);
          } else {
            AssignSharedPtr(plan.SharedIndexBytes, indices->SharedBytes);
          }
          plan.SharedIndexByteOffset = indices->SharedByteOffset;
          plan.SharedIndexByteSize = indices->SharedByteSize;
        } else {
          if (plan.SharedIndexBytes != nullptr) {
            plan.SharedIndexBytes.reset();
          }
          plan.SharedIndexByteOffset = 0U;
          plan.SharedIndexByteSize = 0U;
          if constexpr (ConsumeResources) {
            plan.IndexBytes = std::move(indices->Bytes);
          } else {
            plan.IndexBytes = indices->Bytes;
          }
        }
    } else {
        plan.IndexPhysicalAddress = 0U;
        plan.IndexContentVersion = 0U;
        plan.IndexContentVersionAvailable = false;
        if (plan.SharedIndexBytes != nullptr) {
            plan.SharedIndexBytes.reset();
        }
        plan.SharedIndexByteOffset = 0U;
        plan.SharedIndexByteSize = 0U;
    }

    plan.VertexAttributes.SetSizeUninitialized(16U);
    uint16_t assignedLocations = 0U;
    const auto& vertex = submission.State.VertexInput;
    for (uint32_t loaderBits = activeLoaderMask; loaderBits != 0U;
         loaderBits &= loaderBits - 1U) {
        const size_t loaderIndex = static_cast<size_t>(std::countr_zero(loaderBits));
        const auto& loader = vertex.Loaders[loaderIndex];
        auto* resource = loaderResources[loaderIndex];
        if (resource == nullptr && !PreparationOnly) {
            SetError(error, "native PICA Vulkan draw has no vertex snapshot");
            return false;
        }
        if (plan.VertexBindings.size() >= 15U) {
            SetError(error, "native PICA Vulkan draw exceeds binding limit");
            return false;
        }
        const uint8_t binding =
            static_cast<uint8_t>(plan.VertexBindings.size());
        size_t byteOffset = 0;
        bool hasAttribute = false;
        for (size_t component = 0; component < loader.ComponentCount;
             ++component) {
            const uint8_t attributeIndex = loader.Components[component];
            if (attributeIndex < 12U) {
                const auto& attribute = vertex.Attributes[attributeIndex];
                const size_t elementSize = FormatByteSize(attribute.Format);
                if (elementSize == 0U) {
                    SetError(error, "native PICA vertex format is invalid");
                    return false;
                }
                byteOffset = AlignUp(byteOffset, elementSize);
                const uint8_t location = submission.State.ShaderInterface
                                             .InputRegisterByAttribute
                                                 [attributeIndex];
                if (location >= 16U ||
                    byteOffset > std::numeric_limits<uint16_t>::max()) {
                    SetError(error, "native PICA vertex attribute is invalid");
                    return false;
                }
                plan.VertexAttributes[location] =
                    Sm3dlPicaVulkanVertexAttribute{
                        location, binding, attribute.Format,
                        attribute.ComponentCount,
                        static_cast<uint16_t>(byteOffset)};
                assignedLocations |= static_cast<uint16_t>(1U << location);
                byteOffset += elementSize * attribute.ComponentCount;
                hasAttribute = true;
            } else {
                byteOffset = AlignUp(byteOffset, 4U);
                byteOffset += static_cast<size_t>(attributeIndex - 11U) * 4U;
            }
        }
        if (byteOffset > loader.ByteStride) {
            SetError(error, "native PICA vertex loader exceeds its stride");
            return false;
        }
        if (hasAttribute) {
          auto& vertexBinding = plan.VertexBindings.emplace_back();
          vertexBinding.Binding = binding;
          vertexBinding.ByteStride = loader.ByteStride;
          vertexBinding.InputRate = Sm3dlPicaVertexInputRate::PerVertex;
          if constexpr (!PreparationOnly) {
            vertexBinding.SourcePhysicalAddress = resource->PhysicalAddress;
            vertexBinding.ContentVersion = resource->ContentVersion;
            vertexBinding.ContentVersionAvailable = resource->ContentVersionAvailable;
            if (resource->SharedBytes != nullptr) {
              vertexBinding.SharedBackingVersion = resource->SharedBackingVersion;
              vertexBinding.SharedByteOffset = resource->SharedByteOffset;
              vertexBinding.SharedByteSize = resource->SharedByteSize;
              if constexpr (ConsumeResources) {
                vertexBinding.SharedBytes = std::move(resource->SharedBytes);
              } else {
                vertexBinding.SharedBytes = resource->SharedBytes;
              }
            } else if constexpr (ConsumeResources) {
              vertexBinding.Bytes = std::move(resource->Bytes);
            } else {
              vertexBinding.Bytes = resource->Bytes;
            }
          }
        }
    }

    if (plan.VertexBindings.size() >= 16U) {
        SetError(error, "native PICA Vulkan draw has no fixed binding slot");
        return false;
    }
    const uint8_t fixedBindingIndex =
        static_cast<uint8_t>(plan.VertexBindings.size());
    auto& fixedBinding = plan.VertexBindings.emplace_back();
    fixedBinding.Binding = fixedBindingIndex;
    fixedBinding.InputRate = Sm3dlPicaVertexInputRate::PerInstance;
    FixedBindingScratch fixedBytes;
    bool hasCustomDefaults = false;
    for (size_t attributeIndex = 0;
         attributeIndex < vertex.AttributeCount; ++attributeIndex) {
        if (!vertex.Attributes[attributeIndex].Default) {
            continue;
        }
        const uint8_t location = submission.State.ShaderInterface
                                     .InputRegisterByAttribute[attributeIndex];
        if (location >= 16U) {
            SetError(error, "native PICA default attribute location is invalid");
            return false;
        }
        if ((assignedLocations & static_cast<uint16_t>(1U << location)) != 0U) {
            continue;
        }
        if (!hasCustomDefaults) {
            fixedBytes.Append({0.0F, 0.0F, 0.0F, 1.0F});
            hasCustomDefaults = true;
        }
        const size_t byteOffset = fixedBytes.Size;
        if (!fixedBytes.Append(
                submission.Packet.DefaultAttributes.Values()[attributeIndex])) {
            SetError(error, "native PICA default attributes exceed the fixed binding");
            return false;
        }
        plan.VertexAttributes[location] =
            Sm3dlPicaVulkanVertexAttribute{
                location, fixedBindingIndex,
                Sm3dlPicaVertexFormat::Float, 4U,
                static_cast<uint16_t>(byteOffset)};
        assignedLocations |= static_cast<uint16_t>(1U << location);
    }
    if (!hasCustomDefaults && shaderCache != nullptr) {
        fixedBinding.ByteStride = 16U;
        fixedBinding.ContentVersion = DefaultFixedBindingHash();
        fixedBinding.ContentVersionAvailable = true;
        fixedBinding.SharedBytes = kDefaultFixedBindingShared;
    } else {
        if (!hasCustomDefaults) {
            fixedBytes.Append({0.0F, 0.0F, 0.0F, 1.0F});
        }
        fixedBinding.ByteStride = static_cast<uint16_t>(fixedBytes.Size);
        fixedBinding.ContentVersionAvailable = true;
        if (shaderCache != nullptr) {
            bool l1Hit = false;
            size_t l1Slot = 0U;
            if (fixedBytes.Size <= 64U) {
                uint64_t quick = static_cast<uint64_t>(fixedBytes.Size) << 48U;
                for (size_t off = 16U; off + 8U <= fixedBytes.Size; off += 8U) {
                    uint64_t word = 0U;
                    std::memcpy(&word, fixedBytes.Bytes.data() + off, 8U);
                    quick = (quick ^ word) * 0x9E3779B97F4A7C15ULL;
                }
                l1Slot = MixPlanHash64(quick) &
                         (Sm3dlPicaVulkanShaderSourceCache::kCustomFixedBindingL1Slots - 1U);
                const auto& slot = l1->CustomFixedBindingL1[l1Slot];
                if (slot.Size == fixedBytes.Size &&
                    slot.SharedBytes != nullptr &&
                    std::memcmp(slot.Bytes.data(), fixedBytes.Bytes.data(),
                                fixedBytes.Size) == 0) {
                    fixedBinding.ContentVersion = slot.Hash;
                    fixedBinding.SharedBytes = slot.SharedBytes;
                    l1Hit = true;
                }
            }
            if (!l1Hit) {
                fixedBinding.ContentVersion = HashGeometryBytes(fixedBytes.View());
                auto& shared = shaderCache->FixedBindingBytes;
                auto found = shared.find(fixedBinding.ContentVersion);
                // Equal bytes only: a hash collision gets its own copy.
                if (found != shared.end() && std::ranges::equal(*found->second, fixedBytes.View())) {
                    fixedBinding.SharedBytes = found->second;
                } else {
                    if (shared.size() >= kMaxFixedBindingBytes) {
                        shared.clear();
                        l1->CustomFixedBindingL1.fill({});
                    }
                    fixedBinding.SharedBytes = std::make_shared<const std::vector<uint8_t>>(
                        fixedBytes.View().begin(), fixedBytes.View().end());
                    shared.insert_or_assign(fixedBinding.ContentVersion, fixedBinding.SharedBytes);
                }
                if (fixedBytes.Size <= 64U) {
                    auto& dst = l1->CustomFixedBindingL1[l1Slot];
                    dst.Size = static_cast<uint8_t>(fixedBytes.Size);
                    std::memcpy(dst.Bytes.data(), fixedBytes.Bytes.data(), fixedBytes.Size);
                    dst.Hash = fixedBinding.ContentVersion;
                    dst.SharedBytes = fixedBinding.SharedBytes;
                }
            }
        } else {
            fixedBinding.ContentVersion = HashGeometryBytes(fixedBytes.View());
            fixedBinding.Bytes.assign(fixedBytes.View().begin(), fixedBytes.View().end());
        }
    }
    for (uint32_t unassigned = (~static_cast<uint32_t>(assignedLocations)) & 0xFFFFU;
         unassigned != 0U; unassigned &= unassigned - 1U) {
        const uint8_t location = static_cast<uint8_t>(std::countr_zero(unassigned));
        plan.VertexAttributes[location] =
            Sm3dlPicaVulkanVertexAttribute{
                location, fixedBindingIndex,
                Sm3dlPicaVertexFormat::Float, 4U, 0U};
    }
    if constexpr (PreparationOnly) {
        plan.PreEvaluatedClipPositionCount = 0U;
        plan.PreEvaluatedPrimaryColorMask = 0U;
        plan.GeometryIdentity = 0U;
        plan.GeometryContentVersion = 0U;
        plan.GeometryIdentityAvailable = false;
        failureGuard.Succeeded = true;
        return true;
    }
    FinalizeGeometryContract(plan, submission.State.Topology, l1, useNewCaches);
    plan.PreEvaluatedClipPositionCount = 0U;
    plan.PreEvaluatedPrimaryColorMask = 0U;
    {
        // Pre-evaluate PICA clip positions for tiny DepthCompare=Always clear-quad
        // candidates (3..6 vertices) so the backend can promote fullscreen clear
        // quads to hardware fast-clear + ZCULL reset even on 60 Hz titles where
        // SkipTemporalProgram omits TransformProgram and for pass-through VS.
        const auto& om = submission.State.OutputMerger;
        const auto topo = submission.State.Topology;
        const size_t idxBytes = plan.IndicesAre16Bit ? 2U : 1U;
        const auto indexSpan = plan.ResolvedIndexBytes();
        const size_t count =
            plan.Indexed
                ? std::min<size_t>(plan.VertexCount, indexSpan.size() / idxBytes)
                : plan.VertexCount;
        const bool validClearCount =
            (topo == Sm3dlPicaPrimitiveTopology::TriangleList &&
             (count == 3U || count == 6U)) ||
            ((topo == Sm3dlPicaPrimitiveTopology::TriangleStrip ||
              topo == Sm3dlPicaPrimitiveTopology::TriangleFan) &&
             (count == 3U || count == 4U));
        const bool blendAllowsClear = [&]() noexcept -> bool {
            if (!om.Blend.Enabled) {
                return true;
            }
            using E = Sm3dlPicaBlendEquation;
            using F = Sm3dlPicaBlendFactor;
            const auto& b = om.Blend;
            return b.ColorEquation == E::Add && b.AlphaEquation == E::Add &&
                   b.SourceColor == F::One && b.DestinationColor == F::Zero &&
                   b.SourceAlpha == F::One && b.DestinationAlpha == F::Zero;
        }();
        const auto& fb = submission.State.Framebuffer;
        const auto& vp = submission.State.Viewport;
        const uint32_t activeW =
            (fb.Width == 256U) ? 240U : ((fb.Width == 512U) ? 480U : fb.Width);
        const uint32_t activeH =
            (fb.Height == 416U || fb.Height == 512U) ? 400U : fb.Height;
        const bool fullUpperColorClearCandidate =
            enabledTextureMask == 0U &&
            fb.ColorWriteEnabled && (om.ColorWriteMask & 0x7U) == 0x7U &&
            activeW >= 240U && activeH >= 400U &&
            vp.CornerX <= 0 && vp.CornerY <= 0 &&
            static_cast<float>(vp.CornerX) + vp.HalfWidth * 2.0F >=
                static_cast<float>(activeW) - 0.5F &&
            static_cast<float>(vp.CornerY) + vp.HalfHeight * 2.0F >=
                static_cast<float>(activeH) - 0.5F;
        const auto& vs = submission.Packet.VertexShader;
        if (validClearCount && om.FragmentOperationMode == 0U &&
            (om.Depth.WriteEnabled || fullUpperColorClearCandidate) &&
            (!om.Depth.TestEnabled ||
             om.Depth.Compare == Sm3dlPicaCompareFunction::Always) &&
            blendAllowsClear &&
            vs.ProgramWordCount > 0U && vs.ProgramWordCount <= vs.Program.size() &&
            submission.State.ShaderInterface.VertexMainOffset < vs.ProgramWordCount) {
            struct SemSlot {
                bool Present = false;
                uint8_t Reg = 0U;
                uint8_t Comp = 0U;
            };
            std::array<SemSlot, 4> posSem{};
            std::array<SemSlot, 4> colorSem{};
            uint32_t outMask = submission.Packet.Registers[0x2BDU] & 0xFFFFU;
            unsigned mapIndex = 0U;
            while (outMask != 0U && mapIndex < 7U) {
                const unsigned reg = static_cast<unsigned>(std::countr_zero(outMask));
                outMask &= outMask - 1U;
                const uint32_t map = submission.Packet.Registers[0x050U + mapIndex++];
                for (unsigned c = 0U; c < 4U; ++c) {
                    const uint32_t sem = (map >> (c * 8U)) & 0x1FU;
                    if (sem < 4U) {
                        posSem[sem] = {true, static_cast<uint8_t>(reg), static_cast<uint8_t>(c)};
                    } else if (sem >= 8U && sem <= 11U) {
                        colorSem[sem - 8U] = {true, static_cast<uint8_t>(reg), static_cast<uint8_t>(c)};
                    }
                }
            }
            const bool posFound =
                posSem[0].Present && posSem[1].Present && posSem[2].Present && posSem[3].Present &&
                posSem[1].Reg == posSem[0].Reg && posSem[2].Reg == posSem[0].Reg &&
                posSem[3].Reg == posSem[0].Reg;
            if (posFound) {
                const uint8_t posReg = posSem[0].Reg;
                const std::array<uint8_t, 4> posComp{
                    posSem[0].Comp, posSem[1].Comp, posSem[2].Comp, posSem[3].Comp};
                std::array<std::array<float, 4>, 96> vsFloatUniforms{};
                vs.FloatUniforms.CopyTo(vsFloatUniforms);
                PicaVertexProgramCpuInput cpuIn{};
                cpuIn.Program =
                    std::span<const uint32_t>(vs.Program.data(), vs.ProgramWordCount);
                cpuIn.Swizzles = std::span<const uint32_t>(
                    vs.Swizzles.data(),
                    std::min<size_t>(vs.SwizzleWordCount, vs.Swizzles.size()));
                cpuIn.FloatUniforms = &vsFloatUniforms;
                cpuIn.IntegerUniforms = &vs.IntegerUniforms;
                cpuIn.BooleanUniforms = &vs.BooleanUniforms;
                cpuIn.EntryPoint = submission.State.ShaderInterface.VertexMainOffset;
                cpuIn.ProgramIdentity = vs.Program.MutationIdentity();
                cpuIn.SwizzleIdentity = vs.Swizzles.MutationIdentity();
                PicaVertexProgramOutputSession clearSession;
                const bool sessionOk = clearSession.Init(cpuIn, posReg);

                // Only allocate extra VS output sessions for PrimaryColor when color
                // writes are enabled, fragment lighting is off, and TEV reads src 0.
                const bool tevReadsPrimaryColor = [&]() noexcept -> bool {
                    if (!plan.FragmentShader.TevProgramValid) {
                        return true;
                    }
                    const auto& stages = plan.FragmentShader.Uniforms.TevProgram.Stages;
                    for (size_t s = 0U; s < stages.size(); ++s) {
                        const uint32_t srcWord = stages[s][0];
                        for (uint32_t inp = 0U; inp < 3U; ++inp) {
                            if (((srcWord >> (inp * 4U)) & 0xFU) == 0U ||
                                ((srcWord >> (16U + inp * 4U)) & 0xFU) == 0U) {
                                return true;
                            }
                        }
                    }
                    return false;
                }();
                bool evalPrimaryColor =
                    sessionOk && (om.ColorWriteMask & 0xFU) != 0U &&
                    !plan.FragmentFeatures.FragmentLightingEnabled &&
                    tevReadsPrimaryColor;
                std::array<uint8_t, 4> extraColorRegs{};
                size_t extraColorRegCount = 0U;
                std::array<uint8_t, 4> colorRegSlot{0xFFU, 0xFFU, 0xFFU, 0xFFU};
                std::array<PicaVertexProgramOutputSession, 4> extraColorSessions;
                if (evalPrimaryColor) {
                    for (size_t ch = 0U; ch < 4U; ++ch) {
                        if (!colorSem[ch].Present || colorSem[ch].Reg == posReg) {
                            continue;
                        }
                        size_t foundSlot = extraColorRegCount;
                        for (size_t k = 0U; k < extraColorRegCount; ++k) {
                            if (extraColorRegs[k] == colorSem[ch].Reg) {
                                foundSlot = k;
                                break;
                            }
                        }
                        if (foundSlot == extraColorRegCount) {
                            extraColorRegs[extraColorRegCount] = colorSem[ch].Reg;
                            if (!extraColorSessions[extraColorRegCount].Init(cpuIn, colorSem[ch].Reg)) {
                                evalPrimaryColor = false;
                                break;
                            }
                            ++extraColorRegCount;
                        }
                        colorRegSlot[ch] = static_cast<uint8_t>(foundSlot);
                    }
                }
                uint8_t primaryConstMask = evalPrimaryColor ? 0xFU : 0U;
                std::array<float, 4> refPrimaryColor{1.0F, 1.0F, 1.0F, 1.0F};

                bool allOk = sessionOk;
                for (size_t item = 0U; allOk && item < count; ++item) {
                    uint32_t idx = static_cast<uint32_t>(item);
                    if (plan.Indexed) {
                        if (plan.IndicesAre16Bit) {
                            uint16_t raw = 0U;
                            std::memcpy(&raw, indexSpan.data() + item * 2U, sizeof(raw));
                            idx = raw;
                        } else {
                            idx = indexSpan[item];
                        }
                    }
                    const int64_t vertex = int64_t{idx} + plan.BaseVertex;
                    if (vertex < 0) {
                        allOk = false;
                        break;
                    }
                    std::array<std::array<float, 4>, 16> vsInputs{};
                    for (auto& in : vsInputs) {
                        in = {0.0F, 0.0F, 0.0F, 1.0F};
                    }
                    for (const auto& attr : plan.VertexAttributes) {
                        if (attr.Location >= 16U || attr.ComponentCount == 0U ||
                            attr.ComponentCount > 4U) {
                            allOk = false;
                            break;
                        }
                        const Sm3dlPicaVulkanVertexBinding* bind = nullptr;
                        for (const auto& b : plan.VertexBindings) {
                            if (b.Binding == attr.Binding) {
                                bind = &b;
                                break;
                            }
                        }
                        if (bind == nullptr) {
                            allOk = false;
                            break;
                        }
                        const auto bytes = bind->ResolvedBytes();
                        const bool perInst =
                            bind->InputRate == Sm3dlPicaVertexInputRate::PerInstance;
                        const size_t compSize =
                            attr.Format == Sm3dlPicaVertexFormat::Float
                                ? 4U
                                : (attr.Format == Sm3dlPicaVertexFormat::SignedShort
                                       ? 2U
                                       : 1U);
                        const size_t attrBytes =
                            static_cast<size_t>(attr.ComponentCount) * compSize;
                        const uint64_t offset =
                            (perInst ? 0ULL
                                     : (static_cast<uint64_t>(vertex) * bind->ByteStride)) +
                            attr.ByteOffset;
                        if (offset > bytes.size() ||
                            attrBytes > bytes.size() - offset) {
                            allOk = false;
                            break;
                        }
                        const uint8_t* ptr = bytes.data() + offset;
                        std::array<float, 4> val{0.0F, 0.0F, 0.0F, 1.0F};
                        for (uint8_t c = 0U; c < attr.ComponentCount; ++c) {
                            switch (attr.Format) {
                                case Sm3dlPicaVertexFormat::Float: {
                                    float f = 0.0F;
                                    std::memcpy(&f, ptr + size_t{c} * 4U, sizeof(f));
                                    val[c] = f;
                                    break;
                                }
                                case Sm3dlPicaVertexFormat::SignedShort: {
                                    int16_t s = 0;
                                    std::memcpy(&s, ptr + size_t{c} * 2U, sizeof(s));
                                    val[c] = static_cast<float>(s);
                                    break;
                                }
                                case Sm3dlPicaVertexFormat::SignedByte: {
                                    int8_t sb = 0;
                                    std::memcpy(&sb, ptr + size_t{c}, sizeof(sb));
                                    val[c] = static_cast<float>(sb);
                                    break;
                                }
                                case Sm3dlPicaVertexFormat::UnsignedByte: {
                                    val[c] = static_cast<float>(ptr[c]);
                                    break;
                                }
                            }
                        }
                        vsInputs[attr.Location] = val;
                    }
                    if (!allOk) {
                        break;
                    }
                    std::array<float, 4> rawOut{};
                    if (!clearSession.Eval(vsInputs, rawOut)) {
                        allOk = false;
                        break;
                    }
                    plan.PreEvaluatedClipPositions[item] = {
                        rawOut[posComp[0]], rawOut[posComp[1]],
                        rawOut[posComp[2]], rawOut[posComp[3]]};
                    if (evalPrimaryColor && primaryConstMask != 0U) {
                        std::array<std::array<float, 4>, 4> extraColorOuts{};
                        for (size_t k = 0U; k < extraColorRegCount; ++k) {
                            if (!extraColorSessions[k].Eval(vsInputs, extraColorOuts[k])) {
                                evalPrimaryColor = false;
                                primaryConstMask = 0U;
                                break;
                            }
                        }
                        if (evalPrimaryColor) {
                            for (size_t ch = 0U; ch < 4U; ++ch) {
                                if ((primaryConstMask & (1U << ch)) == 0U) {
                                    continue;
                                }
                                float rawC = 1.0F;
                                if (colorSem[ch].Present) {
                                    if (colorSem[ch].Reg == posReg) {
                                        rawC = rawOut[colorSem[ch].Comp];
                                    } else {
                                        rawC = extraColorOuts[colorRegSlot[ch]][colorSem[ch].Comp];
                                    }
                                }
                                if (!std::isfinite(rawC)) {
                                    primaryConstMask &= static_cast<uint8_t>(~(1U << ch));
                                    continue;
                                }
                                // Match PICA VS clamp: pica_primary_color = min(abs(raw), 1.0).
                                const float clampedC = std::min(std::fabs(rawC), 1.0F);
                                if (item == 0U) {
                                    refPrimaryColor[ch] = clampedC;
                                } else if (std::fabs(clampedC - refPrimaryColor[ch]) > 1.0e-5F) {
                                    primaryConstMask &= static_cast<uint8_t>(~(1U << ch));
                                }
                            }
                        }
                    }
                }
                if (allOk) {
                    plan.PreEvaluatedClipPositionCount = static_cast<uint8_t>(count);
                    if (evalPrimaryColor && primaryConstMask != 0U) {
                        plan.PreEvaluatedPrimaryColorMask = primaryConstMask;
                        plan.PreEvaluatedPrimaryColor = refPrimaryColor;
                    }
                }
            }
        }
    }
    } // !geometryShaderEnabled

    for (uint32_t texBits = enabledTextureMask; texBits != 0U;
         texBits &= texBits - 1U) {
        const size_t texture = static_cast<size_t>(std::countr_zero(texBits));
        auto* resource = textureResources[texture];
        if (resource == nullptr) {
            SetError(error, "native PICA Vulkan draw has no texture snapshot");
            return false;
        }
        auto& textureBinding = plan.Textures.emplace_back();
        textureBinding.Slot = static_cast<uint8_t>(texture);
        textureBinding.State = submission.State.Textures[texture];
        if (resource->ReplacementWidth && resource->ReplacementHeight) {
            textureBinding.State.Width = resource->ReplacementWidth;
            textureBinding.State.Height = resource->ReplacementHeight;
        }
        if (resource->SharedBytes != nullptr) {
            if constexpr (ConsumeResources) {
                textureBinding.SharedNativeBytes =
                    std::move(resource->SharedBytes);
            } else {
                textureBinding.SharedNativeBytes = resource->SharedBytes;
            }
        } else if constexpr (ConsumeResources) {
            textureBinding.NativeBytes = std::move(resource->Bytes);
        } else {
            textureBinding.NativeBytes = resource->Bytes;
        }
        if (resource->SharedPageHashes != nullptr) {
            if constexpr (ConsumeResources) {
                textureBinding.SharedNative4KPageHashes =
                    std::move(resource->SharedPageHashes);
            } else {
                textureBinding.SharedNative4KPageHashes =
                    resource->SharedPageHashes;
            }
        }
        textureBinding.NativeContentHash = resource->ContentHash;
        textureBinding.NativeContentHashAvailable =
            resource->ContentHashAvailable;
        textureBinding.NativeBaseLevelContentHash = resource->BaseLevelContentHash;
        textureBinding.NativeBaseLevelContentHashAvailable = resource->BaseLevelContentHashAvailable;
        if constexpr (ConsumeResources) {
            textureBinding.CopyReferences =
                std::move(resource->CopyReferences);
        } else {
            textureBinding.CopyReferences = resource->CopyReferences;
        }
        if (!ResolveTextureContentIdentity(textureBinding, error)) {
            return false;
        }
    }
    failureGuard.Succeeded = true;
    return true;
}

} // namespace

bool ResolveSm3dlPicaTextureContentIdentity(
    Sm3dlPicaVulkanTextureBinding& texture, std::string* error) {
    return ResolveTextureContentIdentity(texture, error);
}

#if defined(__SWITCH__)
static int ReadSwitchBoolConfigOverride(const char* name) noexcept {
    std::ifstream file(
        StarboardCtr::GetTitleIdentity().SwitchConfigPath(name));
    if (!file.is_open()) {
        return -1;
    }
    std::string line;
    if (!std::getline(file, line)) {
        return 1;
    }
    for (const char ch : line) {
        if (ch == '0' || ch == 'f' || ch == 'F' || ch == 'n' || ch == 'N') {
            return 0;
        }
        if (ch == '1' || ch == 't' || ch == 'T' || ch == 'y' || ch == 'Y') {
            return 1;
        }
    }
    return 1;
}
#endif

bool IsRuntimeVertexBoolSpecEnabled() noexcept {
#if defined(__SWITCH__)
    static const int sConfigOverride = ReadSwitchBoolConfigOverride("vs_bool_spec");
    if (sConfigOverride >= 0) {
        return sConfigOverride != 0;
    }
#endif
    return StarboardCtr::GetTitleHooks().EnableRuntimeVertexBoolSpec;
}

bool IsFastVertexMulEnabled() noexcept {
#if defined(__SWITCH__)
    static const int sConfigOverride = ReadSwitchBoolConfigOverride("vs_fast_mul");
    if (sConfigOverride >= 0) {
        return sConfigOverride != 0;
    }
#endif
    return StarboardCtr::GetTitleHooks().EnableFastVertexMul;
}

bool IsPositionOnlyVertexSlicingEnabled() noexcept {
#if defined(__SWITCH__)
    static const int sConfigOverride = ReadSwitchBoolConfigOverride("vs_pos_slice");
    if (sConfigOverride >= 0) {
        return sConfigOverride != 0;
    }
#endif
    return StarboardCtr::GetTitleHooks().EnablePositionOnlyVertexSlicing;
}

uint64_t GetSm3dlPicaShaderGenNanoseconds() noexcept {
    return gShaderGenNanoseconds.load(std::memory_order_relaxed);
}

bool BuildSm3dlPicaVulkanDrawPlan(
    const Sm3dlPicaDrawSubmission& submission,
    Sm3dlPicaVulkanDrawPlan& plan, std::string* error,
    Sm3dlPicaVulkanShaderSourceCache* shaderCache) {
    return BuildSm3dlPicaVulkanDrawPlanImpl<false>(
        submission, plan, error, shaderCache);
}

bool BuildSm3dlPicaVulkanDrawPlanAndConsumeResources(
    Sm3dlPicaDrawSubmission& submission,
    Sm3dlPicaVulkanDrawPlan& plan, std::string* error,
    Sm3dlPicaVulkanShaderSourceCache* shaderCache) {
    CpuPhaseProbe::Scope cpuPlan(CpuPhaseProbe::Phase::PicaPlan);
    return BuildSm3dlPicaVulkanDrawPlanImpl<true>(
        submission, plan, error, shaderCache);
}

bool BuildSm3dlPicaVulkanDrawPlanAndConsumeResourcesKeepingState(
    Sm3dlPicaDrawSubmission& submission,
    Sm3dlPicaVulkanDrawPlan& plan, std::string* error,
    Sm3dlPicaVulkanShaderSourceCache* shaderCache) {
    CpuPhaseProbe::Scope cpuPlan(CpuPhaseProbe::Phase::PicaPlan);
    return BuildSm3dlPicaVulkanDrawPlanImpl<true, false, false>(
        submission, plan, error, shaderCache);
}

void AttachSm3dlPicaRestoredUberFragment(Sm3dlPicaVulkanDrawPlan& plan) {
    struct Base {
        std::shared_ptr<const std::string> Source;
        uint64_t StateKey = 0;
        Sm3dl::Renderer::PicaShaderSourceIdentity Identity;
        Sm3dl::Renderer::PicaShaderHookLayout Hooks;
    };
    // Four immutable programs, generated once on first use.
    static const std::array<Base, 4> bases = [] {
        std::array<Base, 4> result;
        for (unsigned index = 0; index < result.size(); ++index) {
            Sm3dlPicaGeneratedFragmentShader generated;
            if (!GenerateSm3dlPicaParametricBaseFragmentShader((index & 1U) != 0U, (index & 2U) != 0U, generated))
                continue;
            result[index].StateKey = generated.StateKey;
            result[index].Identity = generated.SourceIdentity;
            result[index].Hooks = generated.Hooks;
            result[index].Source = std::make_shared<const std::string>(std::move(generated.Source));
        }
        return result;
    }();
    if (plan.State.OutputMerger.FragmentOperationMode == 3U) return;
    const bool integerTexture0 = plan.State.Textures[0].Type == 2U && plan.State.Textures[0].Enabled;
    const auto& base = bases[(plan.FragmentFeatures.FragmentLightingEnabled ? 1U : 0U) | (integerTexture0 ? 2U : 0U)];
    if (base.Source == nullptr) return;
    plan.UberFragmentShader.StateKey = base.StateKey;
    plan.UberFragmentShader.SourceIdentity = base.Identity;
    plan.UberFragmentShader.Hooks = base.Hooks;
    plan.SharedUberFragmentShaderSource = base.Source;
}

bool BuildSm3dlPicaVulkanPipelinePlan(
    const Sm3dlPicaDrawSubmission& submission,
    Sm3dlPicaVulkanDrawPlan& plan, std::string* error,
    Sm3dlPicaVulkanShaderSourceCache* shaderCache) {
    return BuildSm3dlPicaVulkanDrawPlanImpl<false, true>(
        submission, plan, error, shaderCache);
}

Sm3dlPicaVulkanShaderSourceCache::Sm3dlPicaVulkanShaderSourceCache() = default;
Sm3dlPicaVulkanShaderSourceCache::~Sm3dlPicaVulkanShaderSourceCache() = default;
Sm3dlPicaVulkanShaderSourceCache::Sm3dlPicaVulkanShaderSourceCache(
    const Sm3dlPicaVulkanShaderSourceCache&) = default;
Sm3dlPicaVulkanShaderSourceCache& Sm3dlPicaVulkanShaderSourceCache::operator=(
    const Sm3dlPicaVulkanShaderSourceCache&) = default;
Sm3dlPicaVulkanShaderSourceCache::Sm3dlPicaVulkanShaderSourceCache(
    Sm3dlPicaVulkanShaderSourceCache&&) = default;
Sm3dlPicaVulkanShaderSourceCache& Sm3dlPicaVulkanShaderSourceCache::operator=(
    Sm3dlPicaVulkanShaderSourceCache&&) = default;

} // namespace Sm3dlNativeGame
