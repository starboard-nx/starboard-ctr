#pragma once

// Lightweight types, constants, and incremental decoded draw-state tracker for
// CtrWidescreenFilter. Does NOT include pica_vertex_program_cpu.h or the
// 2,700-line vertex evaluator / memo cache (which live in ctr_widescreen_measure.h
// and compile in ctr_widescreen_measure.cpp only).

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <utility>

namespace Sm3dlNativeGame {

namespace CtrWidescreenMeasureDetail {

inline constexpr uint32_t kMaxMeasuredVertices = 1536U;
inline constexpr uint32_t kMaxContentMemoVertices = 128U;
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
    // True when a requireConstantW probe proved W is not constant across the
    // draw and exited early without computing full NDC bounds. Safe to return
    // on requireConstantW == true cache hits, skipped when requireConstantW == false.
    bool NonConstantW = false;
    // True when shader evaluation succeeded but produced a behind-camera
    // (w <= 1e-6) or non-finite clip coordinate. Unconditionally invalid for
    // both requireConstantW == true and requireConstantW == false, so safe to
    // cache once exact read uniforms are flushed.
    bool InvalidClip = false;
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

inline constexpr uint32_t kMeasurePathProbeNonConstantW = 1U << 0U;
inline constexpr uint32_t kMeasurePathProbeInvalidClip = 1U << 1U;
inline constexpr uint32_t kMeasurePathAffine = 1U << 2U;
inline constexpr uint32_t kMeasurePathFixedAddrAffine = 1U << 3U;
inline constexpr uint32_t kMeasurePathFastDedup3 = 1U << 4U;
inline constexpr uint32_t kMeasurePathStreaming4 = 1U << 5U;

struct MemoStats {
    uint64_t Hits = 0;
    uint64_t VersionHits = 0;
    uint64_t ContentHits = 0;
    uint64_t Misses = 0;
    uint64_t LargeDraws = 0;
    uint64_t LargeDrawEvals = 0;
    uint32_t MaxLargeDrawVerts = 0;
    uint32_t LargeDrawPathMask = 0;
    uint64_t MaxLargeDrawVsHash = 0;
    uint64_t LargeRawHits = 0;
};

class NdcBoundsMemoCache;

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

} // namespace Sm3dlNativeGame
