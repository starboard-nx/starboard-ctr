#pragma once
// deko3d PICA resources (Switch), package 4 (docs/DEKO3D_PROGRESSO.md):
// textures (RGBA8 images from the decoded PICA mips, uploaded through stream
// memory with dkCmdBufCopyBufferToImage), the lighting LUT (R32UI 256x24),
// samplers deduplicated by state, one image + one sampler descriptor array
// for the whole device, and the per-draw vertex/index/uniform streams. The
// decisions (keys, wrap/filter, vertex plan) live in the pure
// fast/backends/gfx_deko3d_pica_plan.h.
//
// Lifetime: everything a frame records reads memory that stays valid until
// that frame's slot fence; evictions (gfx_opengl_pica_residency.h policy,
// never what the last two frames used) run right after BeginFrame waited
// for the slot, so no in-flight frame can still read an evicted image.

#if defined(__SWITCH__)
#include "fast/backends/gfx_deko3d_dirty_atlas_plan.h"
#include "fast/backends/gfx_deko3d_pica_plan.h"
#include "fast/backends/gfx_rendering_api.h"
#include "fast/backends/pica_ab_cycle.h"
#include "fast/sm3dl/pica_geometry_registry.h"
#include "fast/sm3dl/pica_texture_predecode.h"
#include "fast/sm3dl/pica_ui_upscale.h"
#include "gfx_deko3d_device.h"
#include "sm3dl/renderer/azahar_texture_pack.h"
#include "sm3dl/renderer/texture_color_transform.h"

#include <array>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Fast::Deko3d {

struct PicaResourceStats {
    uint64_t TexturesCreated = 0;
    uint64_t TexturesEvicted = 0;
    uint64_t TexturePackUnchangedKeeps = 0; // pack images kept across a pack toggle/reorder (same source file)
    uint64_t TexturePackLegacyFallbackHits = 0; // legacy-named files found in a use_new_hash pack
    uint64_t TextureBytes = 0;     // live
    uint64_t TextureUploadBytes = 0;
    uint64_t TexturesPredecoded = 0; // mips from the plan worker
    uint64_t TexturesEtc2 = 0;       // ETC1 uploaded as ETC2 (config/gl_etc2)
    uint64_t TexturesEtc2Predecoded = 0; // ETC2 blocks consumed from predecode worker
    uint64_t TexturesEtc2Inline = 0;     // ETC2 blocks transcoded inline on render thread
    uint64_t ImageSlabsAdoptedAsync = 0; // spare image slabs adopted non-blocking via PollBlockAsync
    uint64_t ImageSlabsSyncMakeBlock = 0; // fallback synchronous MakeBlock calls for image slabs
    uint64_t TextureFailures = 0;    // decode/allocation failures (fallback used)
    uint64_t ShadowFallbacks = 0;    // Shadow2D textures (not in the first version)
    uint64_t UnsupportedWraps = 0;   // clamp-to-border/asymmetric (clamp to edge used)
    uint64_t LutsCreated = 0;
    uint64_t Samplers = 0;
    uint64_t VertexBytes = 0;
    uint64_t IndexBytes = 0;
    uint64_t UniformBytes = 0;
    uint64_t UniformReuses = 0;
    uint64_t StreamFailures = 0;
    uint64_t TextureReplacements = 0;    // texture pack images uploaded at their own size
    uint64_t TextureReplacementBytes = 0;
    uint64_t GeometryPersistentDraws = 0;
    uint64_t GeometryStreamingDraws = 0;
    uint64_t GeometryPersistentUploads = 0;
    uint64_t GeometryPersistentUploadBytes = 0;
    uint64_t GeometryStreamingUploads = 0;
    uint64_t GeometryStreamingUploadBytes = 0;
    uint64_t UniformUploads = 0;
    uint64_t TextureCreateNanoseconds = 0;      // render thread, new textures (hitch log tex_ms)
    uint64_t TexturesDecodedOnRenderThread = 0; // not predecoded by the plan worker (tex_rt)
    uint64_t ScaleForcePassesQueued = 0;        // GPU single-pass xBRZ Freescale passes recorded
    uint64_t ScaleForceIncrementalPasses = 0;   // scissored dirty-tile incremental xBRZ passes
    uint64_t ScaleForceDirtyNoOps = 0;          // dynamic atlas ticks with 0 dirty tiles (no-op)
    uint64_t ScaleForceSubTileBlits = 0;        // HD pack sub-tile blits composited onto dynamic atlases
    uint64_t ScaleForceCacheHits = 0;           // GPU xBRZ hits that skipped re-rendering
    uint64_t ScaleForceDynamicReuses = 0;       // dynamic atlas mutations reusing an existing GPU slot
    uint64_t ScaleForceStaticEntries = 0;       // live static (<= 512x512) xBRZ targets
    uint64_t ScaleForceBytes = 0;               // live GPU VRAM held by dynamic + static + sub-tile pack images
    uint64_t StripUploadsStarted = 0;           // large HD replacement strip uploads started
    uint64_t StripUploadsCompleted = 0;         // large HD replacement strip uploads published
    uint64_t StripUploadsAbandoned = 0;         // large HD replacement strip uploads canceled/abandoned
    uint64_t StripsRecorded = 0;                // horizontal row strips copied into GPU images
};

[[nodiscard]] inline DkVtxAttribSize DkPicaAttributeSize(PicaAttributeKind kind, uint8_t components) noexcept {
    const uint32_t index = std::clamp<uint32_t>(components, 1U, 4U) - 1U;
    static constexpr DkVtxAttribSize k32[] = {DkVtxAttribSize_1x32, DkVtxAttribSize_2x32, DkVtxAttribSize_3x32,
                                              DkVtxAttribSize_4x32};
    static constexpr DkVtxAttribSize k16[] = {DkVtxAttribSize_1x16, DkVtxAttribSize_2x16, DkVtxAttribSize_3x16,
                                              DkVtxAttribSize_4x16};
    static constexpr DkVtxAttribSize k8[] = {DkVtxAttribSize_1x8, DkVtxAttribSize_2x8, DkVtxAttribSize_3x8,
                                             DkVtxAttribSize_4x8};
    switch (kind) {
        case PicaAttributeKind::SignedByte:
        case PicaAttributeKind::UnsignedByte: return k8[index];
        case PicaAttributeKind::SignedShort: return k16[index];
        case PicaAttributeKind::Float:
        case PicaAttributeKind::Constant: break;
    }
    return k32[index];
}

// glVertexAttribPointer(normalized = GL_FALSE): integers convert to float
// unnormalized (scaled).
[[nodiscard]] inline DkVtxAttribType DkPicaAttributeType(PicaAttributeKind kind) noexcept {
    switch (kind) {
        case PicaAttributeKind::SignedByte:
        case PicaAttributeKind::SignedShort: return DkVtxAttribType_Sscaled;
        case PicaAttributeKind::UnsignedByte: return DkVtxAttribType_Uscaled;
        case PicaAttributeKind::Float:
        case PicaAttributeKind::Constant: break;
    }
    return DkVtxAttribType_Float;
}

inline uint32_t FillDkVertexInputState(const PicaVertexPlan& plan, DkGpuAddr vertexStream, DkGpuAddr constantAttr,
                                       std::array<DkVtxAttribState, kPicaVertexAttributeCount>& attributes,
                                       std::array<DkVtxBufferState, kPicaVertexAttributeCount>& buffers,
                                       std::array<DkBufExtents, kPicaVertexAttributeCount>& extents) noexcept {
    const uint8_t constantSlot = plan.CompactConstantBinding;
    const uint32_t bufferCount = std::clamp<uint32_t>(plan.ActiveBufferCount, 1U, kPicaVertexAttributeCount);
    for (uint32_t location = 0U; location < kPicaVertexAttributeCount; ++location) {
        const PicaAttributePlan& attribute = plan.Attributes[location];
        DkVtxAttribState state{};
        const bool present = (plan.AttributeMask & (1U << location)) != 0U;
        state.bufferId = present ? attribute.Binding : constantSlot;
        state.isFixed = 0;
        state.offset = present ? attribute.Offset : 0U;
        state.size = present ? DkPicaAttributeSize(attribute.Kind, attribute.Components) : DkVtxAttribSize_4x32;
        state.type = present ? DkPicaAttributeType(attribute.Kind) : DkVtxAttribType_Float;
        state.isBgra = 0;
        attributes[location] = state;
    }
    for (uint32_t binding = 0U; binding < bufferCount; ++binding) {
        if (binding == constantSlot && (plan.BindingMask & (1U << binding)) == 0U) {
            buffers[binding] = {16U, 1U};
            extents[binding] = {constantAttr, 16U};
        } else if ((plan.BindingMask & (1U << binding)) != 0U && vertexStream != DK_GPU_ADDR_INVALID) {
            buffers[binding] = {plan.BindingStride[binding], plan.BindingPerInstance[binding] ? 1U : 0U};
            extents[binding] = {vertexStream + plan.BindingOffset[binding],
                                plan.StreamBytes - plan.BindingOffset[binding]};
        } else {
            buffers[binding] = {16U, 1U};
            extents[binding] = {constantAttr, 16U};
        }
    }
    return bufferCount;
}

[[nodiscard]] inline uint64_t ComputeDkVertexInputLayoutHash(
    const std::array<DkVtxAttribState, kPicaVertexAttributeCount>& attribs,
    const std::array<DkVtxBufferState, kPicaVertexAttributeCount>& buffers, uint32_t bufferCount) noexcept {
    static_assert(sizeof(DkVtxAttribState) == 4U && sizeof(DkVtxBufferState) == 8U);
    uint64_t hash = 0x9E3779B97F4A7C15ULL ^ bufferCount;
    const auto mix = [&](uint64_t word) noexcept {
        hash ^= word + 0x9E3779B97F4A7C15ULL + (hash << 6U) + (hash >> 2U);
    };
    const auto* attribBytes = reinterpret_cast<const uint8_t*>(attribs.data());
    for (size_t offset = 0U; offset < sizeof(attribs); offset += 8U) {
        uint64_t word = 0U;
        std::memcpy(&word, attribBytes + offset, 8U);
        mix(word);
    }
    const auto* bufferBytes = reinterpret_cast<const uint8_t*>(buffers.data());
    for (uint32_t index = 0U; index < bufferCount; ++index) {
        uint64_t word = 0U;
        std::memcpy(&word, bufferBytes + static_cast<size_t>(index) * 8U, 8U);
        mix(word);
    }
    return hash == 0U ? 1U : hash;
}

struct PicaColorAttribAlphaMemo {
    uint8_t Binding = 0xFFU;
    uint8_t Format = 0U;
    uint8_t ComponentCount = 0U;
    uint8_t ComponentIndex = 0U;
    uint16_t ByteOffset = 0U;
    bool PerInstance = false;
    bool AllNonNegative = false;
    float MinAbs = 0.0F;
};

struct PicaCachedGeometry {
    uint64_t CacheRevision = 0;
    uint64_t ContentVersion = 0;
    uint64_t StructuralSignature = 0;
    uint64_t DkLayoutHash = 0;
    uint32_t DkLayoutId = 0;
    mutable uint64_t LastTouchedFrame = ~0ULL;
    SlabAllocation Slab;
    DkMemBlock DedicatedMemory = nullptr;
    uint32_t DedicatedBytes = 0;
    DkGpuAddr BaseGpu = DK_GPU_ADDR_INVALID;
    DkGpuAddr IndexBlockBase = DK_GPU_ADDR_INVALID;
    PicaVertexPlan Vertices;
    uint64_t IndexOffset = 0;
    uint32_t IndexBytes = 0;
    bool Indexed = false;
    bool IndicesAre16Bit = false;
    bool FastMatchEligible = false;
    uint32_t VertexCount = 0;
    size_t SourceIndexBytes = 0;
    uint8_t SourceBindingCount = 0;
    uint8_t SourceAttributeCount = 0;
    std::array<uint32_t, kPicaConstantVertexBinding> BindingByteSizes{};
    std::array<Renderer3ds::PicaVertexAttributeView, kPicaVertexAttributeCount> SourceAttributes{};
    std::array<DkVtxAttribState, kPicaVertexAttributeCount> DkAttribs{};
    std::array<DkVtxBufferState, kPicaVertexAttributeCount> DkBuffers{};
    std::array<DkBufExtents, kPicaVertexAttributeCount> DkExtents{};
    uint32_t DkBufferCount = 1;
    std::array<uint64_t, kPicaConstantVertexBinding> SharedVertexBackings{};
    uint8_t SharedVertexBackingCount = 0;
    mutable std::array<PicaColorAttribAlphaMemo, 4> ColorAttribAlphaMemos{};
    mutable uint8_t ColorAttribAlphaMemoCount = 0U;
};

static_assert(sizeof(Renderer3ds::PicaVertexAttributeView) == 6U &&
              std::has_unique_object_representations_v<Renderer3ds::PicaVertexAttributeView>);

// What one draw binds: texture handles for bindings 1..3 and 13, the vertex
// streams and the uniform blocks (vertex binding 0, fragment binding 4).
struct PicaDrawResources {
    std::array<DkResHandle, 3> Textures{};
    std::array<bool, 3> TextureOpaqueAlpha{};
    DkResHandle LightingLut = 0;
    const PicaCachedGeometry* CachedGeometry = nullptr;
    PicaVertexPlan Vertices;
    DkGpuAddr VertexStream = DK_GPU_ADDR_INVALID;
    DkGpuAddr IndexStream = DK_GPU_ADDR_INVALID;
    DkGpuAddr IndexBlockBase = DK_GPU_ADDR_INVALID;
    uint32_t IndexBytes = 0;
    bool IndexIs16Bit = false;
    DkGpuAddr VertexUniforms = DK_GPU_ADDR_INVALID;
    uint32_t VertexUniformBytes = 0;
    DkGpuAddr FragmentUniforms = DK_GPU_ADDR_INVALID;
    uint32_t FragmentUniformBytes = 0;

    [[nodiscard]] const PicaVertexPlan& VertexPlan() const noexcept {
        return CachedGeometry != nullptr ? CachedGeometry->Vertices : Vertices;
    }
};

class PicaResources {
  public:
    static constexpr uint32_t kMaxImages = 4096U;
    static constexpr uint32_t kMaxSamplers = 512U;
    static constexpr uint32_t kImageSlabBytes = 16U << 20;
    static constexpr uint32_t kHugeImageSlabBytes = 24U << 20;
    // Keep >12 MiB images (e.g. 4K texture sheets) on exact-size dedicated
    // DkMemBlocks so a single >12 MiB allocation never strands half a 24 MiB slab.
    static constexpr uint32_t kImageSlabMaxAlloc = kHugeImageSlabBytes / 2U;
    static constexpr uint32_t kLargeImageThreshold = 1U << 20;
    static constexpr uint32_t kHugeImageThreshold = 8U << 20;
    static constexpr uint32_t kGeometrySlabBytes = 16U << 20;
    static constexpr uint32_t kGeometrySlabMaxAlloc = 8U << 20;
    // Fixed image slots.
    static constexpr uint32_t kFallbackColorImage = kPicaFallbackColorImageSlot;         // white RGBA8 1x1
    static constexpr uint32_t kFallbackIntegerImage = kPicaFallbackIntegerImageSlot;     // R32UI 1x1 0xFFFFFFFF
    static constexpr uint32_t kFallbackFloatLutImage = kPicaFallbackFloatLutImageSlot;   // RG16F 1x1 (1.0h, 0.0h)
    static constexpr uint32_t kReservedImages = kPicaReservedImageSlots;
    static constexpr uint32_t kNearestSampler = 0U;

    struct ImageSlabBlock {
        DkMemBlock Memory = nullptr;
        SlabAllocation Slab;
        uint8_t PoolTier = 0U; // 0: small (<1 MiB), 1: large (1..8 MiB), 2: huge (8..12 MiB)
        [[nodiscard]] uint32_t Offset() const noexcept { return Slab.Valid() ? Slab.Offset : 0U; }
        [[nodiscard]] bool Valid() const noexcept { return Memory != nullptr; }
    };

    bool Init(Device& device);
    void Shutdown() noexcept;
    void ClearGeometryCache(bool keepWarmSlab = true) noexcept;
    void FlushDirtyGeometrySlabs() noexcept;

    // After Device::BeginFrame: binds the descriptor arrays for the frame's
    // commands and releases what the policy no longer keeps.
    void BeginFrame(uint64_t frame, uint64_t recentGpuBusyNs = 0U);
    // Uploads a small time/byte-bounded slice of already-predecoded boot-seed
    // (or, during opaque blackouts / curtain drains, all ready scene-prewarm)
    // HD texture pack replacements so the first heavy title/stage reveal adopts
    // them in microseconds instead of stalling on a first-frame upload burst.
    void PreUploadBootReplacements(uint64_t budgetNs = 1'500'000ULL,
                                   uint64_t budgetBytes = 2ULL << 20,
                                   bool includeScenePrewarm = false,
                                   bool bypassStripQueue = false,
                                   bool publishDeferred = true);
    [[nodiscard]] uint64_t LastTrickledScenePrewarmReadyRev() const noexcept {
        return mLastTrickledSceneReadyRev;
    }
    [[nodiscard]] uint64_t PriorFrameUploadNs() const noexcept {
        return mReplacementUploadNsThisFrame + mNativeTexCreateNsThisFrame;
    }
    [[nodiscard]] bool ReplacementUploadDeferredThisFrame() const noexcept {
        return mReplacementUploadDeferredThisFrame;
    }
    [[nodiscard]] size_t PendingStripUploadsCount() const noexcept {
        return mPendingStripUploads.size();
    }
    // Publishes whether any pack resolve or GPU replacement upload remained
    // pending during this frame's PICA draws so the transition curtain sees
    // the exact state of the frame just recorded before swap/present.
    void PublishPendingReplacementUploads() const noexcept {
        const bool liveStripPending = HasLivePendingStripUploads();
        if (mHadPicaDrawThisFrame || mAnyPackPendingThisFrame || mReplacementUploadDeferredThisFrame ||
            mPreUploadCheckedThisFrame || liveStripPending) {
            SetPendingReplacementUploads(mAnyPackPendingThisFrame || mReplacementUploadDeferredThisFrame ||
                                         liveStripPending);
        }
    }
    void SetDrsLodBiasQuarters(int8_t quarters) noexcept {
        mDrsLodBiasQuarters = static_cast<int8_t>(
            std::clamp<int>(quarters, static_cast<int>(kPicaMinDrsLodBiasQuarters), 0));
    }
    [[nodiscard]] bool ToppedUpWarmSlabThisFrame() const noexcept { return mToppedUpWarmSlabThisFrame; }
    void ClearExternalUniformPointers() noexcept {
        mLastVertexUniforms.ClearExternalPointers();
        mLastFragmentUniforms.ClearExternalPointers();
        ++mVertexPtrEpoch;
        ++mDepthPrepassGeoEpoch;
    }

    // Everything a draw reads, recorded into the frame (uploads included).
    // False with an error on a draw the GL backend rejects too.
    bool Prepare(const GfxNativePicaDrawView& draw, PicaDrawResources& out, std::string* error,
                 const std::array<DkResHandle, 3>* preResolvedTextures = nullptr, bool geometryCacheEnabled = true,
                 size_t vertexUsedBytes = static_cast<size_t>(-1),
                 size_t fragmentUsedBytes = static_cast<size_t>(-1), bool need2dUiClass = false,
                 bool* is2dUiOut = nullptr, bool skipFragment = false, bool useFloatLut = false,
                 bool compactFragmentUbo = false,
                 const std::array<bool, 3>* preResolvedTextureOpaque = nullptr);

    // Separated invalidations so steady-state frames without copy-engine image
    // uploads never stall command-list prefetch behind DkBarrier_Full.
    [[nodiscard]] bool HasPendingInvalidation() const noexcept {
        return mBeginFrameInvalidate || mImageUploaded || mDescriptorWritten || mGeometryUploaded;
    }
    bool TakeBeginFrameInvalidate() noexcept {
        const bool pending = mBeginFrameInvalidate;
        mBeginFrameInvalidate = false;
        return pending;
    }
    void NoteImageUploaded() noexcept { mImageUploaded = true; }
    bool TakeImageUploaded() noexcept {
        const bool pending = mImageUploaded;
        mImageUploaded = false;
        return pending;
    }
    bool TakeDescriptorWritten() noexcept {
        const bool pending = mDescriptorWritten;
        mDescriptorWritten = false;
        return pending;
    }
    bool TakeGeometryUploaded() noexcept {
        const bool pending = mGeometryUploaded;
        mGeometryUploaded = false;
        return pending;
    }

    struct PendingSubTilePackKey {
        uint64_t PackHash = 0U;
        uint32_t NativeWidth = 0U;
        uint32_t NativeHeight = 0U;
        uint8_t NativeFormat = 0U;

        bool operator==(const PendingSubTilePackKey&) const noexcept = default;
    };
    struct PendingSubTilePackKeyHash {
        size_t operator()(const PendingSubTilePackKey& key) const noexcept {
            uint64_t h = key.PackHash ^ (static_cast<uint64_t>(key.NativeWidth) << 32U) ^
                         (static_cast<uint64_t>(key.NativeHeight) << 16U) ^ key.NativeFormat;
            h ^= h >> 33U;
            h *= 0xFF51AFD7ED558CCDULL;
            h ^= h >> 33U;
            return static_cast<size_t>(h);
        }
    };
    struct PendingSubTileBlit {
        PendingSubTilePackKey PackKey{};
        DirtyAtlasRect SrcRect{};
        DirtyAtlasRect DstRect{};
        bool UseLinearFilter = false;
    };

    // Value-only descriptor for a pending GPU single-pass xBRZ Freescale job
    // (full target or scissored dirty-tile sub-rects) plus optional sub-tile
    // HD pack blits. Holds NO raw DkImageView or DkImage pointers so queued
    // jobs can never dangle; DkImageViews are built on demand right before
    // dkCmdBufBindRenderTargets / dkCmdBufBlitImage.
    struct PendingScaleForceJob {
        uint32_t SrcImageSlot = 0U;
        uint32_t SrcSamplerSlot = 0U;
        uint32_t SrcNearestMipSamplerSlot = 0U;
        uint32_t SrcWidth = 0U;
        uint32_t SrcHeight = 0U;
        uint32_t DstWidth = 0U;
        uint32_t DstHeight = 0U;
        uint8_t Scale = 1U;
        uint8_t MipLevels = 1U;
        uint8_t SrcMipLevels = 1U;
        bool IsDynamicSlot = false;
        bool SkipUpscale = false;
        bool SeedBlitFromDynamicSource = false;
        bool Smooth2dArtwork = false;
        bool SmoothWorld = false;
        bool HasSrcImageKey = false;
        bool SrcImageCompressed = false;
        size_t DynamicSlotIndex = 0U;
        PicaScaleForceStaticKey StaticKey{};
        PicaImageKey SrcImageKey{};
        DirtyAtlasRect SeedSrcRect{};
        DirtyAtlasRect SeedDstRect{};
        std::vector<DirtyAtlasRect> ScissorRects;
        std::vector<PendingSubTileBlit> SubTileBlits;
    };

    void SetDocked(bool docked) noexcept;
    void SetGpuScaleForceShadersReady(bool ready) noexcept { mGpuScaleForceShadersReady = ready; }
    [[nodiscard]] bool GpuScaleForceActiveThisFrame() const noexcept { return mFrameGpuScaleForceActive; }
    [[nodiscard]] bool HasPendingScaleForceJobs() const noexcept { return !mPendingScaleForceJobs.empty(); }
    [[nodiscard]] std::span<const PendingScaleForceJob> PendingScaleForceJobs() const noexcept {
        return mPendingScaleForceJobs;
    }
    [[nodiscard]] bool BuildPendingScaleForceRenderView(const PendingScaleForceJob& job,
                                                        DkImageView& outView,
                                                        uint32_t mipLevel = 0U) const noexcept;
    [[nodiscard]] bool BuildPendingScaleForceSourceView(const PendingScaleForceJob& job,
                                                        DkImageView& outView,
                                                        uint32_t mipLevel = 0U) const noexcept;
    [[nodiscard]] bool BuildDynamicSourceView(size_t slotIndex, DkImageView& outView) const noexcept;
    [[nodiscard]] bool BuildSubTilePackView(const PendingSubTilePackKey& packKey,
                                            DkImageView& outView) const noexcept;
    void NoteSubTileBlitExecuted() noexcept { ++mStats.ScaleForceSubTileBlits; }
    void InvalidatePendingScaleForceJob(const PendingScaleForceJob& job) noexcept;
    void ClearPendingScaleForceJobs() noexcept { mPendingScaleForceJobs.clear(); }
    void DiscardPendingScaleForceJobs() noexcept;

    [[nodiscard]] const PicaResourceStats& Stats() const noexcept { return mStats; }
    // Image and geometry slabs: made on demand; completely empty slabs beyond
    // the warm reserve are reclaimed after idle hysteresis.
    [[nodiscard]] size_t ImageSlabCount() const noexcept {
        return mImageSlabPool.ActiveSlabCount() + mLargeImageSlabPool.ActiveSlabCount() +
               mHugeImageSlabPool.ActiveSlabCount();
    }
    [[nodiscard]] size_t SmallImageSlabCount() const noexcept { return mImageSlabPool.ActiveSlabCount(); }
    [[nodiscard]] size_t LargeImageSlabCount() const noexcept {
        return mLargeImageSlabPool.ActiveSlabCount() + mHugeImageSlabPool.ActiveSlabCount();
    }
    [[nodiscard]] size_t GeometrySlabCount() const noexcept { return mGeometrySlabPool.ActiveSlabCount(); }
    [[nodiscard]] uint64_t SlabBytes() const noexcept {
        return static_cast<uint64_t>(mImageSlabPool.ActiveSlabCount() + mLargeImageSlabPool.ActiveSlabCount()) *
                   kImageSlabBytes +
               static_cast<uint64_t>(mHugeImageSlabPool.ActiveSlabCount()) * kHugeImageSlabBytes +
               static_cast<uint64_t>(mGeometrySlabPool.ActiveSlabCount()) * kGeometrySlabBytes;
    }
    [[nodiscard]] Sm3dl::PicaGeometryRegistryStats GeometryStats() const { return mGeometryRegistry.Stats(); }
    [[nodiscard]] size_t LiveTextures() const noexcept { return mTextures.size(); }
    [[nodiscard]] size_t LiveLuts() const noexcept { return mLuts.size() + mFloatLuts.size(); }
    [[nodiscard]] uint64_t LutBytes() const noexcept { return mLutBytes + mFloatLutBytes; }
    [[nodiscard]] uint64_t BudgetBytes() const noexcept { return mBudgetBytes; }
    [[nodiscard]] size_t GeometryBuffersLive() const noexcept { return mGeometryGpu.size(); }
    [[nodiscard]] uint64_t GeometryBufferBytes() const noexcept {
        return mGeometrySlabPool.LiveBytes() + mDedicatedGeometryBytes;
    }
    [[nodiscard]] DkGpuAddr ConstantAttribute() const noexcept { return mConstantGpu; }

    ImageSlabBlock AllocateImageBlock(uint32_t bytes, uint32_t alignment, const char* what);
    ImageSlabBlock TryAllocateImageBlockNonBlocking(uint32_t bytes, uint32_t alignment) noexcept;
    void RequestSlabPrewarmIfNeeded() noexcept { NotifySlabPrewarmer(); }
    void PollSlabPrewarms() noexcept { PollAsyncSlabPrewarms(); }
    [[nodiscard]] bool SlabPrewarmFailed() const noexcept {
        return mSmallSlabPrewarmFailed && mHugeSlabPrewarmFailed;
    }
    [[nodiscard]] bool CanWaitOnImageSlabPrewarm(uint32_t bytes) const noexcept {
        if (bytes == 0U || bytes > kImageSlabMaxAlloc) {
            return false;
        }
        const uint8_t tier = bytes > kHugeImageThreshold ? 2U : (bytes >= kLargeImageThreshold ? 1U : 0U);
        return tier < 2U ? (!mSmallSlabPrewarmFailed && EffectiveTargetReadySmallSlabs() > 0U)
                         : (!mHugeSlabPrewarmFailed && EffectiveTargetReadyHugeSlabs() > 0U);
    }
    // Carves a 256-byte-aligned CPU-cached slice from the shared prewarmed
    // strip staging ring (2 MiB/slot) for the current frame. Returns false if
    // the ring is still warming up or this frame's slot cannot fit `bytes`.
    bool TryAcquireStripStagingSlice(uint32_t bytes, uint8_t*& cpuOut, DkGpuAddr& gpuOut, DkMemBlock& blockOut,
                                     uint32_t& blockOffsetOut) noexcept;
    [[nodiscard]] bool StripStagingFailed() const noexcept { return mStripStagingFailed; }
    bool AcquireLargeStaging(uint32_t bytes, const char* what, void*& outCpu, DkGpuAddr& outGpu,
                             DkMemBlock& outBlock, uint32_t* outFlushOffset = nullptr);
    // Destroys the pooled staging blocks no frame in flight can still read;
    // returns how many (AcquireLargeStaging's retry when the heap is full).
    size_t ReleaseGpuFreeLargeStaging();
    void FreeImageBlock(const ImageSlabBlock& block) noexcept;
    void ReleaseMemBlock(DkMemBlock block) noexcept;

    // Image descriptors owned by others (display images of package 5).
    // Allocate returns kMaxImages when full; Free only once no frame in
    // flight can read the slot.
    uint32_t AllocateImageSlot() noexcept { return mImageSlots.Allocate(); }
    void FreeImageSlot(uint32_t slot) noexcept {
        if (slot >= kReservedImages && slot < kMaxImages) {
            mImageSlots.Free(slot);
        }
    }
    void WriteImageDescriptor(uint32_t slot, const DkImage& image, bool forceAlphaOne = false);
    void WriteSamplerDescriptor(uint32_t slot, const PicaSamplerKey& key) noexcept;
    // The descriptor slot of a sampler state (deduplicated).
    uint32_t SamplerSlot(const PicaSamplerKey& key);

  private:
    struct Texture {
        ImageSlabBlock Allocation;
        DkImage Image{};
        DkImageFormat Format = DkImageFormat_None;
        uint16_t Width = 0U;
        uint16_t Height = 0U;
        uint8_t MipLevels = 1U;
        uint32_t ImageSlot = 0;
        uint32_t SamplerSlot = 0;
        uint32_t ReplacementWidth = 0;
        uint32_t ReplacementHeight = 0;
        uint8_t ReplacementLevels = 1;
        uint64_t Bytes = 0;
        uint64_t LastUsedFrame = 0;
        uint32_t DistinctFramesUsed = 1U;
        uint32_t LastPhysicalAddress = 0;
        uint64_t PackHash = 0;          // texture pack identity while its image is still being decoded
        bool PackPending = false;
        bool PackNeedsResolve = false;  // texture arrived before pack index finished scanning
        uint8_t PackPendingWaitFrames = 0U; // distinct frames this entry waited in live-UI sync poll
        uint64_t PackPendingWaitLastFrame = ~0ULL;
        uint64_t PackSourceId = 0;      // AzaharTextureReplacement::SourceId of the pack image held (0 = none)
        uint64_t UpscalePollFrame = ~0ULL; // rate-limit async UI upscale polls to once per frame
        bool UpscaleFailed = false;
        PicaSamplerKey LastSamplerKey{};
        uint32_t LastSamplerSlot = 0;
        bool LastSamplerValid = false;
        bool ColorTransformMatched = false;
        bool OpaqueAlpha = false;
        uint64_t GpuResidentRegisteredHash = 0U;
    };

    // Non-copyable / non-movable in-place GPU ScaleForce render target stored
    // exclusively inside pointer-stable containers (fixed std::array for
    // dynamic slots, node-based std::unordered_map for static entries). Never
    // embeds a self-referential DkImageView.
    struct ScaleForceTarget {
        ScaleForceTarget() = default;
        ScaleForceTarget(const ScaleForceTarget&) = delete;
        ScaleForceTarget& operator=(const ScaleForceTarget&) = delete;
        ScaleForceTarget(ScaleForceTarget&&) = delete;
        ScaleForceTarget& operator=(ScaleForceTarget&&) = delete;

        ImageSlabBlock Allocation;
        DkImage Image{};
        uint32_t ImageSlot = 0U;
        uint32_t DstWidth = 0U;
        uint32_t DstHeight = 0U;
        uint8_t MipLevels = 1U;
        uint64_t Bytes = 0U;
        uint64_t LastUsedFrame = 0U;
        uint32_t BandCount = 0U;
        uint32_t NextBand = 0U;
        uint64_t LastBandFrame = ~0ULL;
        bool ColorTransformMatched = false;
        bool Rendered = false;
    };
    static_assert(!std::is_copy_constructible_v<ScaleForceTarget> && !std::is_copy_assignable_v<ScaleForceTarget> &&
                  !std::is_move_constructible_v<ScaleForceTarget> && !std::is_move_assignable_v<ScaleForceTarget>);

    struct ScaleForceDynamicSource {
        ScaleForceDynamicSource() = default;
        ScaleForceDynamicSource(const ScaleForceDynamicSource&) = delete;
        ScaleForceDynamicSource& operator=(const ScaleForceDynamicSource&) = delete;
        ScaleForceDynamicSource(ScaleForceDynamicSource&&) = delete;
        ScaleForceDynamicSource& operator=(ScaleForceDynamicSource&&) = delete;

        ImageSlabBlock Allocation;
        DkImage Image{};
        uint32_t ImageSlot = 0U;
        uint32_t Width = 0U;
        uint32_t Height = 0U;
        uint8_t Format = 0U;
        uint64_t Bytes = 0U;
        std::vector<uint8_t> LastRawBytes;
        std::vector<uint64_t> Last4KPageHashes;
        bool LastRawValid = false;
        uint64_t LastSubTileRuleRevision = 0U;
        uint64_t LastSubTilePackGeneration = 0U;
        bool PendingSubTilePackRetry = false;
        bool LastSubTileHadMatches = false;
        uint64_t LastDirtyFrame = ~0ULL;
        ProgressiveAtlasRefreshState ProgressiveRefresh{};
        std::vector<DirtyAtlasRect> DeferredDirtyXbrzSrcRects;
    };
    static_assert(!std::is_copy_constructible_v<ScaleForceDynamicSource> &&
                  !std::is_move_constructible_v<ScaleForceDynamicSource>);

    struct SubTilePackGpuImage {
        SubTilePackGpuImage() = default;
        SubTilePackGpuImage(const SubTilePackGpuImage&) = delete;
        SubTilePackGpuImage& operator=(const SubTilePackGpuImage&) = delete;
        SubTilePackGpuImage(SubTilePackGpuImage&&) = delete;
        SubTilePackGpuImage& operator=(SubTilePackGpuImage&&) = delete;

        ImageSlabBlock Allocation;
        DkImage Image{};
        uint32_t Width = 0U;
        uint32_t Height = 0U;
        uint64_t SourceId = 0U;
        uint64_t Bytes = 0U;
        uint64_t LastUsedFrame = 0U;
    };
    static constexpr uint64_t kSubTilePackImageBudgetBytes = 16ULL << 20;
    static constexpr size_t kSubTilePackImageMaxEntries = 32U;

    struct TextureL1Entry {
        bool Valid = false;
        PicaTextureKey Key{};
        DkResHandle Handle = 0;
        Texture* Entry = nullptr;
        uint64_t* ExtraLastUsedFrame = nullptr;
        bool MultiLevel = false;
        int8_t SamplerLodBiasQuarters = 0;
        bool OpaqueAlpha = false;
    };
    static constexpr size_t kTextureL1Ways = 4U;
    static constexpr size_t kTextureL1Sets = 256U;
    static constexpr size_t kTextureL1LegacySets = 16U;
    struct alignas(64) TextureL1Set {
        std::array<uint64_t, kTextureL1Ways> Hashes{};
        std::array<TextureL1Entry, kTextureL1Ways> Ways{};
    };
    size_t TextureL1Index(uint64_t contentHash, const PicaTextureKey& key) const noexcept {
        uint64_t h = contentHash ^ (contentHash >> 16U) ^
                     (static_cast<uint64_t>(key.PhysicalAddress) * 0x9E3779B97F4A7C15ULL) ^
                     (static_cast<uint64_t>(key.WrapS) << 2U) ^ key.WrapT;
        h = (h ^ (h >> 29U)) * 0x9E3779B97F4A7C15ULL;
        const size_t mask = mFrameUseNewCaches ? (kTextureL1Sets - 1U) : (kTextureL1LegacySets - 1U);
        return static_cast<size_t>((h >> 54U) & mask);
    }
    void InsertTextureL1(size_t setIdx, uint64_t contentHash, const PicaTextureKey& key, DkResHandle handle,
                         Texture* entry, uint64_t* extraLastUsedFrame = nullptr,
                         bool multiLevel = false, int8_t samplerLodBiasQuarters = 0) noexcept {
        TextureL1Set& set = mTextureL1[setIdx];
        size_t pos = kTextureL1Ways - 1U;
        for (size_t w = 0U; w < kTextureL1Ways; ++w) {
            if (!set.Ways[w].Valid || (set.Hashes[w] == contentHash && set.Ways[w].Key == key)) {
                pos = w;
                break;
            }
        }
        for (size_t j = pos; j > 0U; --j) {
            set.Hashes[j] = set.Hashes[j - 1U];
            set.Ways[j] = set.Ways[j - 1U];
        }
        set.Hashes[0] = contentHash;
        set.Ways[0] = {true, key, handle, entry, extraLastUsedFrame, multiLevel, samplerLodBiasQuarters,
                       entry != nullptr && entry->OpaqueAlpha};
    }

    struct LutL1Entry {
        bool Valid = false;
        uint64_t Hash = 0;
        DkResHandle Handle = 0;
        Texture* Entry = nullptr;
    };
    static constexpr size_t kLutL1Ways = 4U;
    static constexpr size_t kLutL1Sets = 16U;
    struct LutL1Set {
        std::array<LutL1Entry, kLutL1Ways> Ways{};
    };
    static size_t LutL1Index(uint64_t hash) noexcept {
        return static_cast<size_t>((hash ^ (hash >> 16U) ^ (hash >> 32U)) & (kLutL1Sets - 1U));
    }

    using GeometryGpuEntry = PicaCachedGeometry;

    struct GeometryL1Entry {
        uint64_t Identity = 0U;
        const GeometryGpuEntry* Entry = nullptr;
    };
    static constexpr size_t kGeometryL1Ways = 4U;
    static constexpr size_t kGeometryL1Sets = 256U;
    static constexpr size_t kGeometryL1LegacySets = 64U;
    struct alignas(64) GeometryL1Set {
        std::array<GeometryL1Entry, kGeometryL1Ways> Ways{};
    };
    static_assert(sizeof(GeometryL1Set) == 64U);
    static size_t GeometryL1RawHash(uint64_t identity) noexcept {
        return static_cast<size_t>(identity ^ (identity >> 16U) ^ (identity >> 32U));
    }
    size_t GeometryL1Index(uint64_t identity) const noexcept {
        const size_t mask = mFrameUseNewCaches ? (kGeometryL1Sets - 1U) : (kGeometryL1LegacySets - 1U);
        return GeometryL1RawHash(identity) & mask;
    }
    void InsertGeometryL1(size_t setIdx, uint64_t identity, const GeometryGpuEntry* entry) noexcept {
        GeometryL1Set& set = mGeometryL1[setIdx];
        size_t pos = kGeometryL1Ways - 1U;
        for (size_t w = 0U; w < kGeometryL1Ways; ++w) {
            if (set.Ways[w].Identity == 0U || set.Ways[w].Identity == identity) {
                pos = w;
                break;
            }
        }
        for (size_t j = pos; j > 0U; --j) {
            set.Ways[j] = set.Ways[j - 1U];
        }
        set.Ways[0] = {identity, entry};
    }
    void InvalidateGeometryL1Entry(uint64_t identity) noexcept {
        const size_t h = GeometryL1RawHash(identity);
        auto clearSet = [&](size_t idx) noexcept {
            GeometryL1Set& set = mGeometryL1[idx];
            for (size_t w = 0U; w < kGeometryL1Ways; ++w) {
                if (set.Ways[w].Identity == identity) {
                    for (size_t j = w + 1U; j < kGeometryL1Ways; ++j) {
                        set.Ways[j - 1U] = set.Ways[j];
                    }
                    set.Ways[kGeometryL1Ways - 1U] = {};
                    break;
                }
            }
        };
        clearSet(h & (kGeometryL1Sets - 1U));
        clearSet(h & (kGeometryL1LegacySets - 1U));
    }

    struct RetiredGeometry {
        SlabAllocation Slab;
        DkMemBlock DedicatedMemory = nullptr;
        uint32_t DedicatedBytes = 0;
        uint64_t Frame = 0;
    };

    struct RetiredImage {
        ImageSlabBlock Allocation;
        uint32_t ImageSlot = 0;
        uint64_t Frame = 0;
    };

    struct LargeStagingEntry {
        DkMemBlock Block = nullptr;
        uint32_t Bytes = 0;
        uint64_t LastUsedFrame = 0;
        uint32_t UsedBytes = 0;
    };
    static constexpr size_t kMaxLargeStagingBlocks = kFramesInFlight * 2U;

    void InvalidateGeometryL1() noexcept {
        mGeometryL1.fill({});
    }

    void InvalidateTextureL1() noexcept {
        for (auto& set : mTextureL1) {
            set.Hashes.fill(0U);
            for (auto& entry : set.Ways) {
                entry.Valid = false;
                entry.Entry = nullptr;
                entry.ExtraLastUsedFrame = nullptr;
            }
        }
    }

    void InvalidateTextureL1ForEntry(const Texture* target) noexcept {
        if (target == nullptr) {
            return;
        }
        for (auto& set : mTextureL1) {
            for (size_t w = 0U; w < kTextureL1Ways; ++w) {
                if (set.Ways[w].Entry == target) {
                    set.Hashes[w] = 0U;
                    set.Ways[w].Valid = false;
                    set.Ways[w].Entry = nullptr;
                    set.Ways[w].ExtraLastUsedFrame = nullptr;
                }
            }
        }
    }

    void InvalidateTextureL1ForExtraFrame(const uint64_t* extraLastUsedFrame) noexcept {
        if (extraLastUsedFrame == nullptr) {
            return;
        }
        for (auto& set : mTextureL1) {
            for (size_t w = 0U; w < kTextureL1Ways; ++w) {
                if (set.Ways[w].ExtraLastUsedFrame == extraLastUsedFrame) {
                    set.Hashes[w] = 0U;
                    set.Ways[w].Valid = false;
                    set.Ways[w].Entry = nullptr;
                    set.Ways[w].ExtraLastUsedFrame = nullptr;
                }
            }
        }
    }

    void InvalidateLutL1() noexcept {
        for (auto& set : mLutL1) {
            for (auto& entry : set.Ways) {
                entry.Valid = false;
                entry.Entry = nullptr;
            }
        }
        mLastFloatLutValid = false;
        mLastFloatLutEntry = nullptr;
        mLastFloatLutFogHashValid = false;
        mLastFloatLutFogPtr = nullptr;
    }

    void InvalidateL1Caches() noexcept {
        InvalidateTextureL1();
        mGeometryL1.fill({});
        InvalidateLutL1();
    }

    DkResHandle TextureHandle(const Renderer3ds::PicaTextureView& texture, bool is2dUi = false,
                              bool allowWorldUpscale = false, bool* multiLevelReplacementOut = nullptr,
                              bool isBumpMap = false, bool isSoftTranslucentVfx = false,
                              bool isAlphaTestDissolve = false,
                              int8_t* samplerLodBiasQuartersOut = nullptr,
                              bool* opaqueAlphaOut = nullptr);
    DkResHandle LightingLutHandle(const Renderer3ds::PicaLightingLutView& lut);
    DkResHandle FloatLutHandle(const Renderer3ds::PicaLightingLutView& lighting,
                               const Renderer3ds::PicaFogLutView& fog);
    // A sampled 2D image sub-allocated from image slabs (or its own block if oversized).
    void BuildImageLayout(DkImageFormat format, uint32_t width, uint32_t height, uint32_t levels,
                          DkImageLayout& layoutOut) const noexcept;
    void WriteReplacementImageDescriptor(const Texture& texture,
                                         ::Sm3dl::Renderer::AzaharTexturePixelFormat format,
                                         bool expandToRgba8 = false) noexcept;
    bool CreateImage(Texture& texture, DkImageFormat format, uint32_t width, uint32_t height, uint32_t levels);
    void UploadLevel(const Texture& texture, uint32_t level, uint32_t width, uint32_t height, DkGpuAddr source);
    void UploadLevelRect(const Texture& texture, uint32_t level, uint32_t xOffset, uint32_t yOffset,
                         uint32_t width, uint32_t height, DkGpuAddr source);
    void Destroy(Texture& texture) noexcept;
    void RetireImage(Texture& texture, uint64_t retiredFrame);
    static void MarkReplacementGpuResident(Texture& texture) noexcept {
        const uint64_t desired = (texture.ReplacementWidth != 0U) ? texture.PackHash : 0U;
        if (texture.GpuResidentRegisteredHash == desired) {
            return;
        }
        if (texture.GpuResidentRegisteredHash != 0U) {
            ReleaseReplacementHashGpuResident(texture.GpuResidentRegisteredHash);
            texture.GpuResidentRegisteredHash = 0U;
        }
        if (desired != 0U) {
            NoteReplacementHashGpuResident(desired);
            texture.GpuResidentRegisteredHash = desired;
        }
    }
    static void ReleaseReplacementGpuResident(Texture& texture) noexcept {
        if (texture.GpuResidentRegisteredHash != 0U) {
            ReleaseReplacementHashGpuResident(texture.GpuResidentRegisteredHash);
            texture.GpuResidentRegisteredHash = 0U;
        }
    }
    void CollectRetiredImages(uint64_t frame);
    bool TryPrepareCachedGeometryFast(const GfxNativePicaDrawView& draw, PicaDrawResources& out);
    bool PrepareCachedGeometry(const GfxNativePicaDrawView& draw, PicaDrawResources& out);
    void RetireGeometryEntry(GeometryGpuEntry& entry);
    void CollectRetiredGeometry(uint64_t frame);
    // The texture pack image (larger than the native one) under the replacement key; 0 when not now.
    // config/gl_etc2: ETC1 (and fully opaque ETC1A4) uploaded as ETC2 blocks,
    // every level or none (0: not taken, the RGBA8 path follows).
    DkResHandle UploadEtc2(const Renderer3ds::PicaTextureView& view, const PicaImageKey& key,
                           const PicaSamplerKey& samplerKey, uint32_t levels, Texture** storedOut = nullptr,
                           const Sm3dl::PicaPredecodeKey* predecodeKey = nullptr,
                           std::shared_ptr<Sm3dl::PicaPredecodedTexture>* predecodedInOut = nullptr,
                           bool* predecodeTakenInOut = nullptr);
    DkResHandle UploadReplacement(const Renderer3ds::PicaTextureView& view, const PicaImageKey& key,
                                  std::shared_ptr<const ::Sm3dl::Renderer::AzaharTextureReplacement>& replacement,
                                  bool is2dUi, bool alreadyTimed = false, bool upgradePending = false,
                                  Texture** storedOut = nullptr, bool alphaTestCutout = false,
                                  PicaAnisoClass anisoClass = PicaAnisoClass::Primary,
                                  bool* deferredOut = nullptr);
    DkResHandle UploadUpscaledResult(const Renderer3ds::PicaTextureView& view, const PicaImageKey& key,
                                     const Sm3dl::PicaUiUpscaleResult& upscaled, Texture** storedOut = nullptr,
                                     bool alphaTestCutout = false, bool is2dUi = false,
                                     PicaAnisoClass anisoClass = PicaAnisoClass::Primary);
    bool CreateScaleForceTarget(ScaleForceTarget& target, uint32_t dstWidth, uint32_t dstHeight,
                                uint32_t mipLevels = 1U);
    void DestroyScaleForceTarget(ScaleForceTarget& target) noexcept;
    void RetireScaleForceTarget(ScaleForceTarget& target, uint64_t retiredFrame);
    bool CreateDynamicSourceImage(ScaleForceDynamicSource& source, uint32_t srcWidth, uint32_t srcHeight);
    void DestroyDynamicSourceImage(ScaleForceDynamicSource& source) noexcept;
    void RetireDynamicSourceImage(ScaleForceDynamicSource& source, uint64_t retiredFrame);
    void ClearSubTilePackImages(bool retireForGpu);
    void RefreshSubTileRuleIndex();
    bool AcquireSubTilePackImage(const DynamicAtlasSubTileReplacement& rule, uint32_t targetScale, uint32_t& outPackW,
                                 uint32_t& outPackH, bool& outPending);
    void CollectSubTileBlits(uint32_t atlasW, uint32_t atlasH, uint8_t atlasFormat, uint32_t targetScale,
                             uint32_t dstW, uint32_t dstH, std::span<const uint8_t> rawSpan,
                             std::span<const DirtyAtlasRect> touchedSourceRects,
                             std::vector<PendingSubTileBlit>& outBlits, bool& outAnyPending, bool& outAnyMatched,
                             bool clipToTouchedRects = false, bool appendToOutBlits = false,
                             std::span<const DirtyAtlasRect> skipFullCells = {});
    void EvictScaleForceStatic();
    DkResHandle TryResolveDirtyTileDynamicAtlas(const Renderer3ds::PicaTextureView& view, uint64_t contentHash,
                                                size_t l1Slot, const PicaTextureKey& l1Key,
                                                bool allowColdPackProbe = false,
                                                bool* multiLevelOut = nullptr,
                                                int8_t* samplerLodBiasQuartersOut = nullptr,
                                                PicaAnisoClass anisoClass = PicaAnisoClass::Primary);
    DkResHandle TryResolveGpuScaleForce(const Renderer3ds::PicaTextureView& view, uint64_t contentHash,
                                        uint32_t srcImageSlot, uint64_t packSourceId, bool colorTransformMatched,
                                        bool isReplacement, bool addrDynamic, uint64_t** outLastUsedFrame,
                                        bool* outDeferred = nullptr, bool is2dUi = false,
                                        bool* multiLevelOut = nullptr, bool smooth2dArtwork = false,
                                        int8_t* samplerLodBiasQuartersOut = nullptr,
                                        const PicaImageKey* srcImageKey = nullptr, uint8_t srcMipLevels = 1U,
                                        bool srcImageCompressed = false, bool alphaTestCutout = false,
                                        PicaAnisoClass anisoClass = PicaAnisoClass::Primary);
    void TrackAndSupersedeDynamicAddress(const PicaTextureAddressKey& addrKey, const PicaImageKey& imageKey,
                                         uint64_t entryBytes);
    void Evict();
    [[nodiscard]] bool TexturePackActive() const noexcept {
        return mTexturePack && (mTexturePackConfigured != Fast::PicaAbCycle::Toggled(Fast::PicaAbCycle::kHdTextures));
    }
    void EnsureTexturePackConfigured();

    Device* mDevice = nullptr;
    DkMemBlock mDescriptors = nullptr; // image descriptors, then sampler descriptors
    DkImageDescriptor* mImageDescriptors = nullptr;
    DkSamplerDescriptor* mSamplerDescriptors = nullptr;
    DkGpuAddr mImageDescriptorsGpu = DK_GPU_ADDR_INVALID;
    DkGpuAddr mSamplerDescriptorsGpu = DK_GPU_ADDR_INVALID;
    DkMemBlock mFixed = nullptr; // fallback images
    DkImage mFallbackColor{};
    DkImage mFallbackInteger{};
    DkImage mFallbackFloatLut{};
    DkMemBlock mConstant = nullptr; // (0, 0, 0, 1) floats, CPU-visible
    DkGpuAddr mConstantGpu = DK_GPU_ADDR_INVALID;
    DescriptorSlots<kMaxImages> mImageSlots{kReservedImages};
    std::unordered_map<PicaSamplerKey, uint32_t, PicaSamplerKeyHash> mSamplers;
    bool mLastSamplerValid = false;
    PicaSamplerKey mLastSamplerKey{};
    uint32_t mLastSamplerSlot = kNearestSampler;
    std::vector<DkMemBlock> mImageSlabs;
    std::vector<uint64_t> mImageSlabEmptySince;
    SlabPool mImageSlabPool{kImageSlabBytes};
    size_t mWarmImageSlabs = 2U;
    std::vector<DkMemBlock> mLargeImageSlabs;
    std::vector<uint64_t> mLargeImageSlabEmptySince;
    SlabPool mLargeImageSlabPool{kImageSlabBytes};
    size_t mWarmLargeImageSlabs = 1U;
    std::vector<DkMemBlock> mHugeImageSlabs;
    std::vector<uint64_t> mHugeImageSlabEmptySince;
    SlabPool mHugeImageSlabPool{kHugeImageSlabBytes};
    size_t mWarmHugeImageSlabs = 0U;
    static void PreSubmitFlushCallback(void* user) noexcept;
    struct GeometrySlabInfo {
        DkMemBlock Block = nullptr;
        uint8_t* Cpu = nullptr;
        DkGpuAddr Gpu = DK_GPU_ADDR_INVALID;
        uint64_t EmptySinceFrame = ~0ULL;
        SlabDirtyTracker<kGeometrySlabBytes> Dirty{};
    };
    std::vector<GeometrySlabInfo> mGeometrySlabs;
    SlabPool mGeometrySlabPool{kGeometrySlabBytes};
    size_t mWarmGeometrySlabs = 1U;
    bool mAnyGeometrySlabDirty = false;
    Sm3dl::PicaGeometryRegistry mGeometryRegistry{8192U};
    struct VertexLayoutEntry {
        uint64_t Hash = 0;
        uint32_t BufferCount = 0;
        std::array<DkVtxAttribState, kPicaVertexAttributeCount> Attribs{};
        std::array<DkVtxBufferState, kPicaVertexAttributeCount> Buffers{};
    };
    uint32_t InternVertexLayoutId(uint64_t hash,
                                  const std::array<DkVtxAttribState, kPicaVertexAttributeCount>& attribs,
                                  const std::array<DkVtxBufferState, kPicaVertexAttributeCount>& buffers,
                                  uint32_t bufferCount);
    std::vector<VertexLayoutEntry> mVertexLayouts;
    struct SharedVertexGpuEntry {
        SlabAllocation Slab;
        DkMemBlock DedicatedMemory = nullptr;
        uint32_t DedicatedBytes = 0;
        DkGpuAddr BaseGpu = DK_GPU_ADDR_INVALID;
        uint32_t ByteSize = 0;
        uint32_t RefCount = 0;
    };
    bool AllocateGeometryStorage(uint32_t byteSize, SlabAllocation& slabOut, DkMemBlock& dedicatedOut,
                                 uint32_t& dedicatedBytesOut, uint8_t*& cpuOut, DkGpuAddr& gpuOut,
                                 DkMemBlock& blockOut, uint32_t& offsetOut, uint32_t& blockBytesOut);
    void FlushGeometryStorage(const SlabAllocation& slab, DkMemBlock block, uint32_t offset, uint32_t blockBytes,
                              uint32_t byteSize) noexcept;
    void ReleaseSharedVertexBackings(GeometryGpuEntry& entry) noexcept;
    std::unordered_map<uint64_t, SharedVertexGpuEntry> mSharedVertexGpu;
    std::unordered_map<uint64_t, GeometryGpuEntry> mGeometryGpu;
    std::array<GeometryL1Set, kGeometryL1Sets> mGeometryL1{};
    uint64_t mNextGeometryRevision = 1U;
    std::vector<RetiredGeometry> mRetiredGeometry;
    std::vector<RetiredImage> mRetiredImages;
    std::vector<LargeStagingEntry> mLargeStagingPool;
    std::vector<uint32_t> mPendingWarmStagingBytes;
    uint64_t mWarmTopUpToken = 0U;
    uint8_t mWarmTopUpKind = 0U; // 0=none, 1=staging, 2=imageSlab, 3=largeImageSlab, 4=geomSlab
    uint32_t mWarmTopUpBytes = 0U;
    bool mWarmTopUpExhausted = false;
    bool mToppedUpWarmSlabThisFrame = false;
    bool mShuttingDown = false;
    bool TopUpOneWarmSlab() noexcept;
    void StartSlabPrewarmer(bool fullRam) noexcept;
    void StopSlabPrewarmer() noexcept;
    void NotifySlabPrewarmer() noexcept;
    void PollAsyncSlabPrewarms() noexcept;
    [[nodiscard]] size_t EffectiveTargetReadySmallSlabs() const noexcept {
        const bool smallLow = ShouldPreRequestSpareImageSlab(
            mImageSlabPool.TotalCapacityBytes(), mImageSlabPool.LiveBytes());
        const bool largeLow = ShouldPreRequestSpareImageSlab(
            mLargeImageSlabPool.TotalCapacityBytes(), mLargeImageSlabPool.LiveBytes());
        const size_t lowWaterNeed = (smallLow || largeLow) ? 1U : 0U;
        return std::max<size_t>(mTargetReadySmallSlabs, lowWaterNeed);
    }
    [[nodiscard]] size_t EffectiveTargetReadyHugeSlabs() const noexcept {
        const bool hugeLow = ShouldPreRequestSpareImageSlab(
            mHugeImageSlabPool.TotalCapacityBytes(), mHugeImageSlabPool.LiveBytes());
        const size_t lowWaterNeed = hugeLow ? 1U : 0U;
        return std::max<size_t>(mTargetReadyHugeSlabs, lowWaterNeed);
    }
    DkMemBlock TryTakePrewarmedImageSlab(uint8_t tier) noexcept;
    DkMemBlock TryTakePrewarmedGeometrySlab() noexcept;
    std::vector<DkMemBlock> mReadySmallImageSlabs;
    std::vector<DkMemBlock> mReadyHugeImageSlabs;
    std::vector<DkMemBlock> mReadyGeometrySlabs;
    uint64_t mSmallSlabPrewarmToken = 0U;
    uint64_t mHugeSlabPrewarmToken = 0U;
    uint64_t mGeomSlabPrewarmToken = 0U;
    size_t mTargetReadySmallSlabs = 0U;
    size_t mTargetReadyHugeSlabs = 0U;
    size_t mTargetReadyGeomSlabs = 0U;
    bool mSmallSlabPrewarmFailed = false;
    bool mHugeSlabPrewarmFailed = false;
    bool mGeomSlabPrewarmFailed = false;
    std::vector<PicaLargeStagingSlotMeta> mLargeStagingMetaScratch;
    std::array<std::vector<uint8_t>, kMaxPicaMipLevels> mEtc2Scratch;
    std::vector<uint8_t> mColorTransformScratchA;
    std::vector<uint8_t> mColorTransformScratchB;
    std::vector<uint8_t> mClampedFragmentUniformScratch;
    std::array<uint8_t, Sm3dl::kPicaPackedFragmentCompactUniformSize> mCompactFragmentUniformScratch{};
    uint64_t mDedicatedGeometryBytes = 0;
    std::vector<Sm3dl::PicaNriSourceVertexStream> mScratchStreams;
    std::vector<Sm3dl::PicaNriSourceVertexAttribute> mScratchAttributes;
    bool mTexturePack = false;                 // custom texture pack directory detected
    bool mTexturePackConfigured = true;        // config/hd_textures ("0" disables)
    bool mTexturePackRuntimeConfigured = false;
    bool mLastTexturePackActive = false;
    bool mFrameUseNewCaches = true;            // per-frame snapshot of PicaAbCycle::UseNewCaches()
    bool mFrameUiUpscaleActive = false;        // per-frame snapshot of UiUpscaleActive()
    bool mFrameWorldUpscaleActive = false;     // per-frame snapshot of mFrameUiUpscaleActive && title opt-in
    bool mFrameGpuScaleForceActive = false;    // per-frame snapshot of GPU 2-pass ScaleForce world texture upscaling
    bool mFrameGpuScaleForceLarge2dActive = false; // per-frame snapshot of static GPU ScaleForce on large 2D art
    bool mGpuScaleForceShadersReady = false;   // scanout_vsh + scaleforce force/apply loaded in ShaderStore
    bool mGpuScaleForceConfigPresent = false;  // config/gpu_scaleforce file exists
    bool mGpuScaleForceConfigValue = false;    // parsed config/gpu_scaleforce override ("0"/"1")
    bool mGpuScaleForceLarge2dConfigPresent = false; // config/gpu_scaleforce_2d file exists
    bool mGpuScaleForceLarge2dConfigValue = false;   // parsed config/gpu_scaleforce_2d override ("0"/"1")
    uint32_t mGpuScaleForceScaleOverride = 0U; // config/gpu_scaleforce_scale override (0=auto, 2, 4)
    bool mDocked = false;                      // Switch docked vs handheld mode for ScaleForce scale selection
    bool mFrameTexturePackActive = false;      // per-frame snapshot of TexturePackActive()
    uint8_t mLastTexturePackDownscaleShift = 0U;
    uint64_t mLastTexturePackGeneration = 0U;
    uint64_t mLastColorTransformRevision = 0U;
    std::filesystem::path mTexturePackDir;
    bool mUniformTrim = true;                  // config/gl_uniform_trim ("0" disables)
    float mMaxAnisotropy = kPicaDefaultMaxAnisotropy; // config/deko3d_aniso ("0" off, "2"/"4"/"8"/"16")
    PicaSamplerPolicy mSamplerPolicy{};        // per-class aniso caps + world LOD bias quarters
    int8_t mDrsLodBiasQuarters = 0;            // per-draw DRS mip LOD bias in 1/4-mip steps ([-3..0])
    void TraceTexturePackResolve(const Renderer3ds::PicaTextureView& view, bool ui,
                                 const ::Sm3dl::Renderer::AzaharTextureResolveResult& resolved);
    // Dev diagnostics: config/texture_pack_trace logs one line per native
    // texture hash (size, format, UI class, pack hit/miss, replacement size);
    // config/dump_textures writes Azahar-compatible native dumps.
    bool mTexturePackTrace = false;
    bool mDumpTextures = false;
    // config/texture_pack_legacy_fallback ("0": off): after a modern-hash
    // miss, also try the legacy hash in use_new_hash packs (some 4K packs
    // name UI files that way). One extra lookup per missed
    // texture; formats >= 5 need the base level decoded on the CPU, done only
    // for 2D UI textures and textures of at most kPackLegacyFallbackMaxTexels.
    bool mTexturePackLegacyFallback = true;
    ::Sm3dl::Renderer::AzaharTextureResolveResult RetryPackWithLegacyHash(
        ::Sm3dl::Renderer::AzaharTexturePackRuntime& packRuntime,
        const ::Sm3dl::Renderer::AzaharTextureRequest& firstRequest, const Renderer3ds::PicaTextureView& view,
        bool uiTexture, std::span<const uint8_t> decodedBaseRgba8,
        const ::Sm3dl::Renderer::AzaharTextureResolveResult& missed,
        bool deferLargeNonUiDecode = false, bool* outDeferred = nullptr);
    std::unordered_set<uint64_t> mTexturePackTraced;
    std::unordered_set<uint64_t> mTexturePackUploadTraced;
    uint64_t mReplacementBytesThisFrame = 0;   // pack uploads are spread over frames
    uint64_t mUpscaleBytesThisFrame = 0;       // built-in 2D UI upscales are spread over frames
    uint64_t mReplacementUploadNsThisFrame = 0; // cumulative render-thread upload ns this frame
    uint64_t mSyncPackWaitUsedNsThisFrame = 0;  // cumulative preferSyncPack wait ns this frame
    uint64_t mNativeTexCreateNsThisFrame = 0;   // mandatory native texture decode/create ns this frame
    uint64_t mGeometryUploadBytesThisFrame = 0; // mandatory persistent geometry upload bytes this frame
    uint32_t mConsecutiveOptionalDeferFrames = 0;
    void NotePackPendingThisFrame() noexcept {
        mAnyPackPendingThisFrame = true;
        SetPendingReplacementUploads(true);
    }
    void NoteReplacementUploadDeferredThisFrame() noexcept {
        mReplacementUploadDeferredThisFrame = true;
        SetPendingReplacementUploads(true);
    }
    bool mOptionalUploadDeferredThisFrame = false;
    bool mHadPicaDrawThisFrame = false;
    bool mAnyPackPendingThisFrame = false;
    bool mReplacementUploadDeferredThisFrame = false;
    bool mPreUploadCheckedThisFrame = false;
    uint32_t mPackResolvesThisFrame = 0;       // deferred texture-pack hashes are paced across frames
    struct PreUploadedReplacement {
        Texture Tex{};
        uint64_t Generation = 0U;
        uint8_t Format = 0U;
        bool ColorTransformApplied = false;
        uint64_t ScenePrewarmEpoch = 0U;
        bool FromScenePrewarm = false;
    };
    struct PendingStripUpload {
        uint64_t SourceId = 0U;
        uint64_t Generation = 0U;
        uint64_t NativeHash = 0U;
        std::shared_ptr<const ::Sm3dl::Renderer::AzaharTextureReplacement> Replacement;
        DkImageFormat DkFormat = DkImageFormat_RGBA8_Unorm;
        DkImageLayout Layout{};
        uint32_t ImageBytes = 0U;
        uint32_t ImageAlignment = 256U;
        uint32_t Width = 0U;
        uint32_t Height = 0U;
        uint32_t Levels = 1U;
        uint8_t ReplacementFormat = 0U;
        bool IsBlockCompressed = false;
        bool IsBootPreUpload = false;
        bool FromScenePrewarm = false;
        uint64_t ScenePrewarmEpoch = 0U;
        bool ColorTransformApplied = false;
        bool OpaqueAlpha = false;
        bool DedicatedBlock = false;
        uint8_t SlabTier = 0U;
        PicaStripUploadPhase Phase = PicaStripUploadPhase::WaitingForBlock;
        uint64_t BlockToken = 0U;
        uint64_t FirstRequestedFrame = 0U;
        uint64_t LastRequestedFrame = 0U;
        Texture Tex{};
        PicaStripUploadCursor Cursor{};
    };
    [[nodiscard]] bool HasLivePendingStripUploads() const noexcept {
        for (const PendingStripUpload& entry : mPendingStripUploads) {
            if (!entry.IsBootPreUpload) {
                return true;
            }
        }
        return false;
    }
    [[nodiscard]] bool HasPendingStripUploadSourceId(uint64_t sourceId) const noexcept {
        if (sourceId == 0U) {
            return false;
        }
        for (const PendingStripUpload& entry : mPendingStripUploads) {
            if (entry.SourceId == sourceId) {
                return true;
            }
        }
        return false;
    }
    void PollStripStagingRing() noexcept;
    void AbandonPendingStripUpload(PendingStripUpload& entry, bool retireForGpu) noexcept;
    void AbandonPendingStripUploadBySourceId(uint64_t sourceId, bool retireForGpu) noexcept;
    void ClearPendingStripUploads(bool retireForGpu) noexcept;
    bool EnqueuePendingStripUpload(
        const std::shared_ptr<const ::Sm3dl::Renderer::AzaharTextureReplacement>& replacementPtr,
        DkImageFormat dkFormat, uint32_t levels, uint32_t elemBytes, bool isBootPreUpload,
        bool fromScenePrewarm = false, uint64_t scenePrewarmEpoch = 0U);
    void AdvancePendingStripUploads(uint64_t budgetNs, uint32_t maxLargeStrips, bool allowBootEntries,
                                    bool boosted = false);
    void PruneStaleScenePreUploadedReplacements(uint64_t currentSceneEpoch) noexcept;
    uint64_t MakePreUploadVramRoom(const PreUploadVramHeadroomPlan& plan,
                                   const ::Sm3dl::Renderer::AzaharTexturePackRuntime& packRuntime);
    bool EvictOldestUnusedBootPreUploadedReplacement() noexcept;
    void ClearPreUploadedReplacements(bool retireForGpu) noexcept;
    std::unordered_map<uint64_t, PreUploadedReplacement> mPreUploadedReplacements;
    std::unordered_set<uint64_t> mPreUploadAttemptedSourceIds;
    uint64_t mPreUploadGeneration = 0U;
    uint64_t mLastPrunedPreUploadEpoch = 0U;
    uint64_t mLastTrickledSceneReadyRev = 0U;
    std::vector<std::shared_ptr<const ::Sm3dl::Renderer::AzaharTextureReplacement>> mPreUploadedReplacementScratch;
    DkMemBlock mStripStagingBlock = nullptr;
    uint8_t* mStripStagingCpu = nullptr;
    DkGpuAddr mStripStagingGpu = DK_GPU_ADDR_INVALID;
    uint32_t mStripStagingTotalBytes = 0U;
    uint64_t mStripStagingToken = 0U;
    bool mStripStagingFailed = false;
    PicaStripStagingRingTracker<kPicaStripStagingRingSlots> mStripStagingTracker{};
    std::vector<PendingStripUpload> mPendingStripUploads;
    std::unordered_map<PicaImageKey, Texture, PicaImageKeyHash> mTextures;
    std::array<ScaleForceTarget, kPicaScaleForceDynamicMaxSlots> mScaleForceDynamicSlots{};
    std::array<ScaleForceDynamicSource, kPicaScaleForceDynamicMaxSlots> mScaleForceDynamicSources{};
    PicaScaleForceDynamicSlotPool mScaleForceDynamicPool{};
    PicaScaleForceFrameBudget mScaleForceBudget{};
    std::unordered_map<PicaScaleForceStaticKey, ScaleForceTarget, PicaScaleForceStaticKeyHash> mScaleForceStatic;
    std::vector<PicaScaleForceStaticKey> mScaleForceStaticEvictions;
    std::vector<PendingScaleForceJob> mPendingScaleForceJobs;
    DirtyAtlasUpdatePlan mDirtyAtlasPlanScratch;
    std::vector<const DynamicAtlasSubTileReplacement*> mSubTileMatchScratch;
    DynamicAtlasSubTileIndex mSubTileIndex;
    uint64_t mSubTileRuleRevision = 0U;
    std::unordered_map<PendingSubTilePackKey, SubTilePackGpuImage, PendingSubTilePackKeyHash> mSubTilePackImages;
    uint64_t mSubTilePackImageBytes = 0U;
    uint64_t mScaleForceDynamicBytes = 0U;
    uint64_t mScaleForceDynamicSourceBytes = 0U;
    uint64_t mScaleForceStaticBytes = 0U;
    std::unordered_map<PicaTextureAddressKey, std::vector<PicaImageKey>, PicaTextureAddressKeyHash> mAddressVersions;
    std::unordered_map<PicaTextureAddressKey, PicaAddressStability, PicaTextureAddressKeyHash> mAddressStability;
    PicaPackMissQuarantine mPackMissQuarantine{};
    bool mLastSceneTransitionSync = false;
    std::unordered_map<uint64_t, Texture> mLuts;
    std::unordered_map<uint64_t, Texture> mFloatLuts;
    bool mLastFloatLutValid = false;
    uint64_t mLastFloatLutKey = 0U;
    DkResHandle mLastFloatLutHandle = 0U;
    Texture* mLastFloatLutEntry = nullptr;
    std::array<TextureL1Set, kTextureL1Sets> mTextureL1{};
    std::array<LutL1Set, kLutL1Sets> mLutL1{};
    std::vector<PicaImageKey> mTextureEvictions;
    std::vector<uint64_t> mLutEvictions;
    std::vector<uint64_t> mFloatLutEvictions;
    std::vector<PicaFloatLutSlotMeta> mFloatLutRecycleMetaScratch;
    std::vector<uint64_t> mFloatLutRecycleKeyScratch;
    const float* mLastFloatLutFogPtr = nullptr;
    uint64_t mLastFloatLutFogRawIdentity = 0U;
    uint64_t mLastFloatLutFogContentHash = 0U;
    bool mLastFloatLutFogHashValid = false;
    uint64_t mTextureBytes = 0;
    uint64_t mLutBytes = 0;
    uint64_t mFloatLutBytes = 0;
    uint64_t mFrame = 0;
    uint64_t mBudgetBytes = 0;
    bool mBeginFrameInvalidate = false;
    bool mImageUploaded = false;
    bool mDescriptorWritten = false;
    bool mGeometryUploaded = false;
    bool mFallbacksUploaded = false;
    bool mTextureCreateTimerActive = false;
    PicaVertexUniform2WayCache<32U> mLastVertexUniforms;
    // Vertex blocks streamed without a frame-stable pointer (Wave C5): owned
    // copies, compared byte for byte, forgotten at every frame start.
    PicaUniformStreamReuseCache<1664U, 8U> mLastStreamedVertexUniforms;
    PicaUniformDedupCache<64U, 2560U, 6144U> mLastFragmentUniforms;
    struct FragmentGenFastEntry {
        uint64_t Frame = ~0ULL;
        uint64_t Generation = 0U;
        DkGpuAddr Address = DK_GPU_ADDR_INVALID;
        size_t BlockBytes = 0U;
        uint32_t SentBytes = 0U;
        uint32_t BoundSize = 0U;
        uint16_t ReplacementLodKey = 0U;
        bool Compact = false;
    };
    static constexpr size_t kFragmentGenFastSlots = 256U;
    std::array<FragmentGenFastEntry, kFragmentGenFastSlots> mFragmentGenFast{};
    struct VertexPtrFastEntry {
        uint64_t Frame = ~0ULL;
        uint64_t Epoch = 0U;
        const uint8_t* Data = nullptr;
        DkGpuAddr Address = DK_GPU_ADDR_INVALID;
        size_t BlockBytes = 0U;
        uint32_t SentBytes = 0U;
        uint32_t BoundSize = 0U;
    };
    static constexpr size_t kVertexPtrFastSlots = 512U;
    uint64_t mVertexPtrEpoch = 1U;
    std::array<VertexPtrFastEntry, kVertexPtrFastSlots> mVertexPtrFast{};
    uint64_t mDepthPrepassGeoEpoch = 1U;
    PicaDepthPrepassGeoReuseCache mDepthPrepassGeoReuse{};
    PicaResourceStats mStats{};
};

[[nodiscard]] bool IsPica2dUiOrArtworkDraw(const GfxNativePicaDrawView& draw) noexcept;

} // namespace Fast::Deko3d
#endif
