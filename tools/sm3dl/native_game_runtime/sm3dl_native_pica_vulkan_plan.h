#pragma once

#include "sm3dl_native_pica_fragment_shader_gen.h"
#include "sm3dl_native_pica_program_descriptor.h"
#include "sm3dl_native_pica_shader_gen.h"
#include "sm3dl_native_pica_submission.h"
#include "fast/backends/gfx_deko3d_shader_pack.h"
#include "fast/sm3dl/pica_fragment_lighting.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace Sm3dlNativeGame {

template <size_t Bytes>
inline bool Sm3dlPicaBytesEqualFixed16(const void* a, const void* b) noexcept {
    static_assert(Bytes > 0U && (Bytes % 16U) == 0U);
    const auto* pa = static_cast<const uint8_t*>(a);
    const auto* pb = static_cast<const uint8_t*>(b);
#if defined(__ARM_NEON) || defined(__aarch64__)
    uint8x16_t diff = vdupq_n_u8(0U);
    for (size_t offset = 0; offset < Bytes; offset += 16U) {
        diff = vorrq_u8(diff,
                        veorq_u8(vld1q_u8(pa + offset), vld1q_u8(pb + offset)));
    }
    return vmaxvq_u32(vreinterpretq_u32_u8(diff)) == 0U;
#elif defined(__SSE2__)
    __m128i diff = _mm_setzero_si128();
    for (size_t offset = 0; offset < Bytes; offset += 16U) {
        const __m128i va =
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(pa + offset));
        const __m128i vb =
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(pb + offset));
        diff = _mm_or_si128(diff, _mm_xor_si128(va, vb));
    }
    return _mm_movemask_epi8(_mm_cmpeq_epi8(diff, _mm_setzero_si128())) ==
           0xFFFF;
#else
    return std::memcmp(pa, pb, Bytes) == 0;
#endif
}

// Small inline-storage vector for trivially copyable plan elements (e.g. the
// 16 PICA vertex attributes), avoiding a heap allocation on every draw while
// spilling transparently to std::vector if capacity exceeds InlineCapacity.
template <typename T, size_t InlineCapacity>
class Sm3dlPicaSmallTrivialVector {
    static_assert(std::is_trivially_copyable_v<T>);

  public:
    using value_type = T;
    using size_type = size_t;
    using iterator = T*;
    using const_iterator = const T*;

    Sm3dlPicaSmallTrivialVector() noexcept : mSize(0U) {}

    Sm3dlPicaSmallTrivialVector(const Sm3dlPicaSmallTrivialVector& other)
        : mSize(other.mSize) {
        if (other.mHeap != nullptr) {
            mHeap = std::make_unique<std::vector<T>>(*other.mHeap);
        } else if (mSize != 0U) {
            std::memcpy(mInlineStorage, other.mInlineStorage,
                        static_cast<size_t>(mSize) * sizeof(T));
        }
    }

    Sm3dlPicaSmallTrivialVector& operator=(
        const Sm3dlPicaSmallTrivialVector& other) {
        if (this == &other) {
            return *this;
        }
        mSize = other.mSize;
        if (other.mHeap != nullptr) {
            if (mHeap != nullptr) {
                *mHeap = *other.mHeap;
            } else {
                mHeap = std::make_unique<std::vector<T>>(*other.mHeap);
            }
        } else {
            mHeap.reset();
            if (mSize != 0U) {
                std::memcpy(mInlineStorage, other.mInlineStorage,
                            static_cast<size_t>(mSize) * sizeof(T));
            }
        }
        return *this;
    }

    Sm3dlPicaSmallTrivialVector(Sm3dlPicaSmallTrivialVector&& other) noexcept
        : mSize(other.mSize), mHeap(std::move(other.mHeap)) {
        if (mHeap == nullptr && mSize != 0U) {
            std::memcpy(mInlineStorage, other.mInlineStorage,
                        static_cast<size_t>(mSize) * sizeof(T));
        }
        other.mSize = 0U;
    }

    Sm3dlPicaSmallTrivialVector& operator=(
        Sm3dlPicaSmallTrivialVector&& other) noexcept {
        if (this == &other) {
            return *this;
        }
        mSize = other.mSize;
        mHeap = std::move(other.mHeap);
        if (mHeap == nullptr && mSize != 0U) {
            std::memcpy(mInlineStorage, other.mInlineStorage,
                        static_cast<size_t>(mSize) * sizeof(T));
        }
        other.mSize = 0U;
        return *this;
    }

    [[nodiscard]] size_t size() const noexcept { return mSize; }
    [[nodiscard]] bool empty() const noexcept { return mSize == 0U; }

    [[nodiscard]] T* data() noexcept {
        return mHeap != nullptr ? mHeap->data() : InlinePtr();
    }
    [[nodiscard]] const T* data() const noexcept {
        return mHeap != nullptr ? mHeap->data() : InlinePtr();
    }

    [[nodiscard]] iterator begin() noexcept { return data(); }
    [[nodiscard]] iterator end() noexcept { return data() + mSize; }
    [[nodiscard]] const_iterator begin() const noexcept { return data(); }
    [[nodiscard]] const_iterator end() const noexcept { return data() + mSize; }
    [[nodiscard]] const_iterator cbegin() const noexcept { return data(); }
    [[nodiscard]] const_iterator cend() const noexcept { return data() + mSize; }

    [[nodiscard]] T& operator[](size_t index) noexcept { return data()[index]; }
    [[nodiscard]] const T& operator[](size_t index) const noexcept {
        return data()[index];
    }

    void clear() noexcept {
        if (mHeap != nullptr) {
            mHeap->clear();
        }
        mSize = 0U;
    }

    void reserve(size_t count) {
        if (count <= InlineCapacity && mHeap == nullptr) {
            return;
        }
        EnsureHeap().reserve(count);
    }

    void resize(size_t count) {
        if (mHeap == nullptr && count <= InlineCapacity) {
            T* ptr = InlinePtr();
            for (size_t i = mSize; i < count; ++i) {
                std::construct_at(ptr + i);
            }
            mSize = static_cast<uint32_t>(count);
            return;
        }
        auto& heap = EnsureHeap();
        heap.resize(count);
        mSize = static_cast<uint32_t>(count);
    }

    void SetSizeUninitialized(size_t count) {
        if (count <= InlineCapacity) {
            if (mHeap != nullptr) {
                mHeap.reset();
            }
            mSize = static_cast<uint32_t>(count);
            return;
        }
        resize(count);
    }

    void push_back(const T& value) {
        if (mHeap == nullptr && mSize < InlineCapacity) {
            std::construct_at(InlinePtr() + mSize, value);
            ++mSize;
            return;
        }
        auto& heap = EnsureHeap();
        heap.push_back(value);
        mSize = static_cast<uint32_t>(heap.size());
    }

    template <typename... Args>
    T& emplace_back(Args&&... args) {
        if (mHeap == nullptr && mSize < InlineCapacity) {
            T* slot = std::construct_at(InlinePtr() + mSize,
                                        std::forward<Args>(args)...);
            ++mSize;
            return *slot;
        }
        auto& heap = EnsureHeap();
        T& slot = heap.emplace_back(std::forward<Args>(args)...);
        mSize = static_cast<uint32_t>(heap.size());
        return slot;
    }

  private:
    [[nodiscard]] T* InlinePtr() noexcept {
        return std::launder(reinterpret_cast<T*>(mInlineStorage));
    }
    [[nodiscard]] const T* InlinePtr() const noexcept {
        return std::launder(reinterpret_cast<const T*>(mInlineStorage));
    }

    std::vector<T>& EnsureHeap() {
        if (mHeap == nullptr) {
            const T* ptr = InlinePtr();
            mHeap = std::make_unique<std::vector<T>>(ptr, ptr + mSize);
        }
        return *mHeap;
    }

    uint32_t mSize = 0U;
    std::unique_ptr<std::vector<T>> mHeap;
    alignas(T) std::byte mInlineStorage[sizeof(T) * InlineCapacity];
};

enum class Sm3dlPicaVertexInputRate : uint8_t {
    PerVertex,
    PerInstance,
};

struct Sm3dlPicaVulkanVertexBinding {
    uint8_t Binding = 0;
    uint16_t ByteStride = 0;
    Sm3dlPicaVertexInputRate InputRate =
        Sm3dlPicaVertexInputRate::PerVertex;
    std::vector<uint8_t> Bytes;
    std::shared_ptr<const std::vector<uint8_t>> SharedBytes;
    uint64_t SharedBackingVersion = 0;
    uint32_t SharedByteOffset = 0;
    uint32_t SharedByteSize = 0;
    uint64_t ContentVersion = 0;
    uint32_t SourcePhysicalAddress = 0;
    bool ContentVersionAvailable = false;

    [[nodiscard]] std::span<const uint8_t> ResolvedBytes() const noexcept {
      if (SharedBytes != nullptr) {
        if (SharedByteSize != 0U) {
          return std::span<const uint8_t>(
              SharedBytes->data() + SharedByteOffset, SharedByteSize);
        }
        return std::span<const uint8_t>(*SharedBytes);
      }
      return std::span<const uint8_t>(Bytes);
    }

    std::vector<uint8_t> &MutableBytes() {
      if (SharedBytes != nullptr) {
        const auto view = ResolvedBytes();
        Bytes.assign(view.begin(), view.end());
        SharedBytes.reset();
        SharedBackingVersion = 0;
        SharedByteOffset = 0;
        SharedByteSize = 0;
      }
      ContentVersion = 0;
      ContentVersionAvailable = false;
      return Bytes;
    }
};

struct Sm3dlPicaVulkanVertexAttribute {
    uint8_t Location = 0;
    uint8_t Binding = 0;
    Sm3dlPicaVertexFormat Format = Sm3dlPicaVertexFormat::Float;
    uint8_t ComponentCount = 4;
    uint16_t ByteOffset = 0;
};

struct Sm3dlPicaVulkanTextureBinding {
    uint8_t Slot = 0;
    Sm3dlPicaTextureState State;
    bool NativeContentHashAvailable = false;
    bool NativeBaseLevelContentHashAvailable = false;
    std::vector<uint8_t> NativeBytes;
    std::shared_ptr<const std::vector<uint8_t>> SharedNativeBytes;
    std::shared_ptr<const std::vector<uint64_t>> SharedNative4KPageHashes;
    uint64_t NativeContentHash = 0;
    uint64_t NativeBaseLevelContentHash = 0;
    // Explicit producers of this binding's bytes, carried from the immutable
    // draw snapshot. Empty for an ordinary CPU-owned texture; never derived
    // from a hash or from an absent hash.
    std::vector<Fast::Renderer3ds::PicaTextureCopyReference> CopyReferences;

    [[nodiscard]] std::span<const uint8_t> ResolvedNativeBytes() const {
        return SharedNativeBytes != nullptr
                   ? std::span<const uint8_t>(*SharedNativeBytes)
                   : std::span<const uint8_t>(NativeBytes);
    }

    [[nodiscard]] std::span<const uint64_t> ResolvedNative4KPageHashes() const noexcept {
        return SharedNative4KPageHashes != nullptr
                   ? std::span<const uint64_t>(*SharedNative4KPageHashes)
                   : std::span<const uint64_t>{};
    }
};

bool ResolveSm3dlPicaTextureContentIdentity(
    Sm3dlPicaVulkanTextureBinding& texture, std::string* error = nullptr);

struct Sm3dlPicaDeferredPlanBatch;

// Where a placeholder plan is built later (sm3dl_native_pica_deferred_plan.h).
// Immutable once the plan exists; CopyReferences are the producers the built
// plan's textures will reference, readable while the build is pending.
struct Sm3dlPicaDeferredPlanSlot {
    Sm3dlPicaDeferredPlanBatch* Batch = nullptr;
    uint32_t Index = 0;
    std::vector<Fast::Renderer3ds::PicaTextureCopyReference> CopyReferences;
};

// What a plan keeps of its parametric (uber) program: the key, identity and
// hooks; the source is SharedUberFragmentShaderSource. A whole
// Sm3dlPicaGeneratedFragmentShader here carried a 6,112-byte uniform state
// nobody read, copied with every move of every plan (guia 4.8).
struct Sm3dlPicaPlanUberFragmentShader {
    Sm3dlPicaPlanUberFragmentShader()
        : StateKey(0), SourceIdentity(), Hooks() {}
    explicit Sm3dlPicaPlanUberFragmentShader(Sm3dlPicaUninitializedTag) noexcept
        : SourceIdentity(
              Sm3dl::Renderer::PicaShaderSourceIdentity::UninitializedTag{}),
          Hooks(Sm3dl::Renderer::PicaShaderHookLayout::UninitializedTag{}) {}
    uint64_t StateKey;
    Sm3dl::Renderer::PicaShaderSourceIdentity SourceIdentity;
    Sm3dl::Renderer::PicaShaderHookLayout Hooks;
};

// Optional precompiled Early-Z no-discard fragment variant (ropAlphaTestHandled = true)
// for depth-writing alpha-tested draws whose alpha test is provably always-pass.
struct Sm3dlPicaPlanNoDiscardFragmentShader {
    Sm3dlPicaPlanNoDiscardFragmentShader()
        : StateKey(0U),
          SourceIdentity(),
          PrewarmedDkshKey(0U),
          PrewarmedUsedUniformBytes(0U),
          PrewarmedStageFlags(0U) {}
    explicit Sm3dlPicaPlanNoDiscardFragmentShader(
        Sm3dlPicaUninitializedTag) noexcept
        : SourceIdentity(
              Sm3dl::Renderer::PicaShaderSourceIdentity::UninitializedTag{}) {}
    uint64_t StateKey;
    Sm3dl::Renderer::PicaShaderSourceIdentity SourceIdentity;
    uint64_t PrewarmedDkshKey;
    uint32_t PrewarmedUsedUniformBytes;
    uint8_t PrewarmedStageFlags;
};

// 1-byte validity flag automatically invalidated on copy so callers that copy
// a built plan and mutate its uniform/loader arrays directly fall back to full
// scans, while moves and warm-plan recycling preserve tracked bitmasks.
struct Sm3dlPicaInvalidatedOnCopyBool {
    bool Value = false;
    Sm3dlPicaInvalidatedOnCopyBool() = default;
    Sm3dlPicaInvalidatedOnCopyBool(const Sm3dlPicaInvalidatedOnCopyBool&) noexcept
        : Value(false) {}
    Sm3dlPicaInvalidatedOnCopyBool& operator=(
        const Sm3dlPicaInvalidatedOnCopyBool&) noexcept {
        Value = false;
        return *this;
    }
    Sm3dlPicaInvalidatedOnCopyBool(
        Sm3dlPicaInvalidatedOnCopyBool&& other) noexcept
        : Value(other.Value) {
        other.Value = false;
    }
    Sm3dlPicaInvalidatedOnCopyBool& operator=(
        Sm3dlPicaInvalidatedOnCopyBool&& other) noexcept {
        if (this != &other) {
            Value = other.Value;
            other.Value = false;
        }
        return *this;
    }
};

// Exact linear HUD-size viewport parameterization attached to HUD-scaled draws
// so changing HUD size or Hide HUD while Settings holds the game refreshes the
// paused frame live in one replay pass with zero guest CPU ticks.
// Evaluated over effScale = min(clamp(hudScale, 0.75, 1.35), MaxScale):
//   HalfWidth  = RefHalfWidth  + SlopeHalfWidth  * (effScale - 1.0F)
//   HalfHeight = RefHalfHeight + SlopeHalfHeight * (effScale - 1.0F)
//   CornerX    = lround(RefCornerX + SlopeCornerX * (effScale - 1.0F))
//   CornerY    = lround(RefCornerY + SlopeCornerY * (effScale - 1.0F))
struct Sm3dlPicaHudViewportLinear {
    bool Active = false;
    bool Hideable = false;
    float MaxScale = 1.35F;
    float RefHalfWidth = 0.0F;
    float RefHalfHeight = 0.0F;
    float RefCornerX = 0.0F;
    float RefCornerY = 0.0F;
    float SlopeHalfWidth = 0.0F;
    float SlopeHalfHeight = 0.0F;
    float SlopeCornerX = 0.0F;
    float SlopeCornerY = 0.0F;

    [[nodiscard]] Sm3dlPicaViewportState Evaluate(
        const Sm3dlPicaViewportState& base, float hudScale) const noexcept {
        Sm3dlPicaViewportState out = base;
        if (!Active) {
            return out;
        }
        const auto isPlainFloat = [](float v) noexcept {
            uint32_t bits = 0U;
            std::memcpy(&bits, &v, sizeof(bits));
            return (bits & 0x7F800000U) != 0x7F800000U;
        };
        float clamped = isPlainFloat(hudScale) ? hudScale : 1.0F;
        if (clamped < 0.75F) clamped = 0.75F;
        if (clamped > 1.35F) clamped = 1.35F;
        const float eff = clamped < MaxScale ? clamped : MaxScale;
        const float delta = eff - 1.0F;
        out.HalfWidth = RefHalfWidth + SlopeHalfWidth * delta;
        out.HalfHeight = RefHalfHeight + SlopeHalfHeight * delta;
        out.CornerX = static_cast<int16_t>(std::lround(RefCornerX + SlopeCornerX * delta));
        out.CornerY = static_cast<int16_t>(std::lround(RefCornerY + SlopeCornerY * delta));
        return out;
    }
};

struct Sm3dlPicaVulkanDrawPlan {
    static constexpr uint8_t kLightBindingDefaultFlag = 1U << 0U;
    static constexpr uint8_t kLightBindingUninitializedFlag = 1U << 1U;

    Sm3dlPicaVulkanDrawPlan()
        : IndexPhysicalAddress(0),
          IndexContentVersion(0),
          GeometryIdentity(0),
          GeometryContentVersion(0),
          BaseVertex(0),
          VertexCount(0),
          IndexContentVersionAvailable(false),
          Indexed(false),
          IndicesAre16Bit(false),
          GeometryIdentityAvailable(false),
          PreEvaluatedClipPositionCount(0U),
          PreEvaluatedPrimaryColorMask(0U) {}
    explicit Sm3dlPicaVulkanDrawPlan(Sm3dlPicaUninitializedTag tag)
        : HudViewportLinear(),
          LightBindingFlags(kLightBindingUninitializedFlag),
          State(tag),
          CanonicalIdentity(tag),
          FragmentFeatures(tag),
          UberFragmentShader(tag),
          NoDiscardFragmentShader(tag),
          LightBinding(Fast::Renderer3ds::PicaNativeLightBinding::UninitializedTag{}),
          VertexShader(tag),
          FragmentShader(tag) {}

    Sm3dlPicaVulkanDrawPlan(const Sm3dlPicaVulkanDrawPlan& other)
        : SubmissionId(other.SubmissionId),
          CommandListAddress(other.CommandListAddress),
          CommandListOffsetWords(other.CommandListOffsetWords),
          CompositionDomain(other.CompositionDomain),
          Composition(other.Composition),
          HudViewportLinear(other.HudViewportLinear),
          Deferred(other.Deferred),
          DeferredMetaValid(),
          LightBindingFlags(
              (other.Deferred != nullptr || other.HasUninitializedLightBinding())
                  ? kLightBindingUninitializedFlag
                  : uint8_t{0U}),
          NonZeroLoaderMask(0x0FFFU),
          VertexFloatUniformNonZeroPageMask(0x00FFFFFFU),
          State(Sm3dlPicaUninitializedTag{}),
          CanonicalIdentity(Sm3dlPicaUninitializedTag{}),
          FragmentFeatures(Sm3dlPicaUninitializedTag{}),
          UberFragmentShader(Sm3dlPicaUninitializedTag{}),
          NoDiscardFragmentShader(Sm3dlPicaUninitializedTag{}),
          LightBinding(Fast::Renderer3ds::PicaNativeLightBinding::UninitializedTag{}),
          VertexShader(Sm3dlPicaUninitializedTag{}),
          FragmentShader(Sm3dlPicaUninitializedTag{}) {
        if (Deferred != nullptr || !other.HasUninitializedLightBinding()) {
            State = other.State;
        }
        if (Deferred == nullptr && !other.HasUninitializedLightBinding()) {
            SharedVertexShaderSource = other.SharedVertexShaderSource;
            SharedFallbackVertexShaderSource = other.SharedFallbackVertexShaderSource;
            SharedPositionOnlyVertexShaderSource =
                other.SharedPositionOnlyVertexShaderSource;
            SharedFragmentShaderSource = other.SharedFragmentShaderSource;
            SharedNoDiscardFragmentShaderSource =
                other.SharedNoDiscardFragmentShaderSource;
            SharedUberFragmentShaderSource = other.SharedUberFragmentShaderSource;
            SharedIndexBytes = other.SharedIndexBytes;
            SharedIndexByteOffset = other.SharedIndexByteOffset;
            SharedIndexByteSize = other.SharedIndexByteSize;
            LightingLuts = other.LightingLuts;
            VertexBindings = other.VertexBindings;
            IndexBytes = other.IndexBytes;
            Textures = other.Textures;
            VertexAttributes = other.VertexAttributes;
            LightBinding = other.LightBinding;
            CanonicalIdentity = other.CanonicalIdentity;
            FragmentFeatures = other.FragmentFeatures;
            UberFragmentShader = other.UberFragmentShader;
            NoDiscardFragmentShader = other.NoDiscardFragmentShader;
            IndexPhysicalAddress = other.IndexPhysicalAddress;
            IndexContentVersion = other.IndexContentVersion;
            IndexContentVersionAvailable = other.IndexContentVersionAvailable;
            Indexed = other.Indexed;
            IndicesAre16Bit = other.IndicesAre16Bit;
            BaseVertex = other.BaseVertex;
            VertexCount = other.VertexCount;
            GeometryIdentity = other.GeometryIdentity;
            GeometryContentVersion = other.GeometryContentVersion;
            GeometryIdentityAvailable = other.GeometryIdentityAvailable;
            PreEvaluatedClipPositionCount = other.PreEvaluatedClipPositionCount;
            if (PreEvaluatedClipPositionCount != 0U) {
                PreEvaluatedClipPositions = other.PreEvaluatedClipPositions;
            }
            PreEvaluatedPrimaryColorMask = other.PreEvaluatedPrimaryColorMask;
            if (PreEvaluatedPrimaryColorMask != 0U) {
                PreEvaluatedPrimaryColor = other.PreEvaluatedPrimaryColor;
            }
            VertexShader = other.VertexShader;
            FragmentShader = other.FragmentShader;
        }
    }

    Sm3dlPicaVulkanDrawPlan& operator=(const Sm3dlPicaVulkanDrawPlan& other) {
        if (this == &other) {
            return *this;
        }
        SubmissionId = other.SubmissionId;
        CommandListAddress = other.CommandListAddress;
        CommandListOffsetWords = other.CommandListOffsetWords;
        CompositionDomain = other.CompositionDomain;
        Composition = other.Composition;
        HudViewportLinear = other.HudViewportLinear;
        if (other.Deferred != nullptr || !other.HasUninitializedLightBinding()) {
            State = other.State;
        }
        if (other.Deferred != nullptr || other.HasUninitializedLightBinding()) {
            ReleasePayloads();
            Deferred = other.Deferred;
            DeferredMetaValid.Value = false;
            LightBindingFlags = kLightBindingUninitializedFlag;
            NonZeroLoaderMask = 0x0FFFU;
            VertexFloatUniformNonZeroPageMask = 0x00FFFFFFU;
            return *this;
        }
        Deferred.reset();
        DeferredMetaValid.Value = false;
        LightBindingFlags = 0U;
        NonZeroLoaderMask = 0x0FFFU;
        VertexFloatUniformNonZeroPageMask = 0x00FFFFFFU;
        SharedVertexShaderSource = other.SharedVertexShaderSource;
        SharedFallbackVertexShaderSource = other.SharedFallbackVertexShaderSource;
        SharedPositionOnlyVertexShaderSource =
            other.SharedPositionOnlyVertexShaderSource;
        SharedFragmentShaderSource = other.SharedFragmentShaderSource;
        SharedNoDiscardFragmentShaderSource =
            other.SharedNoDiscardFragmentShaderSource;
        SharedUberFragmentShaderSource = other.SharedUberFragmentShaderSource;
        SharedIndexBytes = other.SharedIndexBytes;
        SharedIndexByteOffset = other.SharedIndexByteOffset;
        SharedIndexByteSize = other.SharedIndexByteSize;
        LightingLuts = other.LightingLuts;
        VertexBindings = other.VertexBindings;
        IndexBytes = other.IndexBytes;
        Textures = other.Textures;
        VertexAttributes = other.VertexAttributes;
        LightBinding = other.LightBinding;
        CanonicalIdentity = other.CanonicalIdentity;
        FragmentFeatures = other.FragmentFeatures;
        UberFragmentShader = other.UberFragmentShader;
        NoDiscardFragmentShader = other.NoDiscardFragmentShader;
        IndexPhysicalAddress = other.IndexPhysicalAddress;
        IndexContentVersion = other.IndexContentVersion;
        IndexContentVersionAvailable = other.IndexContentVersionAvailable;
        Indexed = other.Indexed;
        IndicesAre16Bit = other.IndicesAre16Bit;
        BaseVertex = other.BaseVertex;
        VertexCount = other.VertexCount;
        GeometryIdentity = other.GeometryIdentity;
        GeometryContentVersion = other.GeometryContentVersion;
        GeometryIdentityAvailable = other.GeometryIdentityAvailable;
        PreEvaluatedClipPositionCount = other.PreEvaluatedClipPositionCount;
        if (PreEvaluatedClipPositionCount != 0U) {
            PreEvaluatedClipPositions = other.PreEvaluatedClipPositions;
        }
        PreEvaluatedPrimaryColorMask = other.PreEvaluatedPrimaryColorMask;
        if (PreEvaluatedPrimaryColorMask != 0U) {
            PreEvaluatedPrimaryColor = other.PreEvaluatedPrimaryColor;
        }
        VertexShader = other.VertexShader;
        FragmentShader = other.FragmentShader;
        return *this;
    }

    Sm3dlPicaVulkanDrawPlan(Sm3dlPicaVulkanDrawPlan&& other) noexcept
        : SubmissionId(other.SubmissionId),
          CommandListAddress(other.CommandListAddress),
          CommandListOffsetWords(other.CommandListOffsetWords),
          CompositionDomain(other.CompositionDomain),
          Composition(std::move(other.Composition)),
          HudViewportLinear(other.HudViewportLinear),
          Deferred(std::move(other.Deferred)),
          LightBindingFlags(kLightBindingUninitializedFlag),
          State(Sm3dlPicaUninitializedTag{}),
          CanonicalIdentity(Sm3dlPicaUninitializedTag{}),
          FragmentFeatures(Sm3dlPicaUninitializedTag{}),
          UberFragmentShader(Sm3dlPicaUninitializedTag{}),
          NoDiscardFragmentShader(Sm3dlPicaUninitializedTag{}),
          LightBinding(Fast::Renderer3ds::PicaNativeLightBinding::UninitializedTag{}),
          VertexShader(Sm3dlPicaUninitializedTag{}),
          FragmentShader(Sm3dlPicaUninitializedTag{}) {
        if (Deferred != nullptr || !other.HasUninitializedLightBinding()) {
            State = other.State;
        }
        if (Deferred == nullptr && !other.HasUninitializedLightBinding()) {
            const bool otherDefaultLight =
                other.HasKnownDefaultLightBinding() || other.LightBinding.IsDefault();
            if (!otherDefaultLight) {
                LightBinding = std::move(other.LightBinding);
            } else {
                LightBinding = {};
            }
            CanonicalIdentity = other.CanonicalIdentity;
            FragmentFeatures = other.FragmentFeatures;
            VertexShader = std::move(other.VertexShader);
            FragmentShader = std::move(other.FragmentShader);
            SharedVertexShaderSource = std::move(other.SharedVertexShaderSource);
            SharedFallbackVertexShaderSource =
                std::move(other.SharedFallbackVertexShaderSource);
            SharedPositionOnlyVertexShaderSource =
                std::move(other.SharedPositionOnlyVertexShaderSource);
            SharedFragmentShaderSource =
                std::move(other.SharedFragmentShaderSource);
            NoDiscardFragmentShader = other.NoDiscardFragmentShader;
            SharedNoDiscardFragmentShaderSource =
                std::move(other.SharedNoDiscardFragmentShaderSource);
            UberFragmentShader = other.UberFragmentShader;
            SharedUberFragmentShaderSource =
                std::move(other.SharedUberFragmentShaderSource);
            VertexBindings = std::move(other.VertexBindings);
            VertexAttributes = std::move(other.VertexAttributes);
            IndexBytes = std::move(other.IndexBytes);
            SharedIndexBytes = std::move(other.SharedIndexBytes);
            SharedIndexByteOffset = other.SharedIndexByteOffset;
            SharedIndexByteSize = other.SharedIndexByteSize;
            IndexPhysicalAddress = other.IndexPhysicalAddress;
            IndexContentVersion = other.IndexContentVersion;
            IndexContentVersionAvailable = other.IndexContentVersionAvailable;
            Indexed = other.Indexed;
            IndicesAre16Bit = other.IndicesAre16Bit;
            BaseVertex = other.BaseVertex;
            VertexCount = other.VertexCount;
            Textures = std::move(other.Textures);
            LightingLuts = std::move(other.LightingLuts);
            GeometryIdentity = other.GeometryIdentity;
            GeometryContentVersion = other.GeometryContentVersion;
            GeometryIdentityAvailable = other.GeometryIdentityAvailable;
            PreEvaluatedClipPositionCount = other.PreEvaluatedClipPositionCount;
            if (PreEvaluatedClipPositionCount != 0U) {
                PreEvaluatedClipPositions = other.PreEvaluatedClipPositions;
            }
            PreEvaluatedPrimaryColorMask = other.PreEvaluatedPrimaryColorMask;
            if (PreEvaluatedPrimaryColorMask != 0U) {
                PreEvaluatedPrimaryColor = other.PreEvaluatedPrimaryColor;
            }
            DeferredMetaValid = std::move(other.DeferredMetaValid);
            LightBindingFlags =
                other.LightBindingFlags & ~kLightBindingUninitializedFlag;
            NonZeroLoaderMask = other.NonZeroLoaderMask;
            VertexFloatUniformNonZeroPageMask =
                other.VertexFloatUniformNonZeroPageMask;
        }
    }

    Sm3dlPicaVulkanDrawPlan& operator=(Sm3dlPicaVulkanDrawPlan&& other) noexcept {
        if (this == &other) {
            return *this;
        }
        SubmissionId = other.SubmissionId;
        CommandListAddress = other.CommandListAddress;
        CommandListOffsetWords = other.CommandListOffsetWords;
        CompositionDomain = other.CompositionDomain;
        Composition = std::move(other.Composition);
        HudViewportLinear = other.HudViewportLinear;
        if (other.Deferred != nullptr || !other.HasUninitializedLightBinding()) {
            State = other.State;
        }
        if (other.Deferred != nullptr || other.HasUninitializedLightBinding()) {
            ReleasePayloads();
            Deferred = std::move(other.Deferred);
            DeferredMetaValid.Value = false;
            LightBindingFlags = kLightBindingUninitializedFlag;
            NonZeroLoaderMask = 0x0FFFU;
            VertexFloatUniformNonZeroPageMask = 0x00FFFFFFU;
            return *this;
        }
        MoveResolvedPayloadFrom(std::move(other));
        return *this;
    }

    // Moves all builder-populated fields from `other` while keeping the header
    // fields and decoded State already written by FillDeferredPlan.
    void MoveResolvedPayloadFrom(Sm3dlPicaVulkanDrawPlan&& other) noexcept {
        const bool otherDefaultLight =
            other.HasKnownDefaultLightBinding() ||
            (!other.HasUninitializedLightBinding() && other.LightBinding.IsDefault());
        if (!otherDefaultLight) {
            LightBinding = std::move(other.LightBinding);
        } else if (HasUninitializedLightBinding() ||
                   (!HasKnownDefaultLightBinding() && !LightBinding.IsDefault())) {
            LightBinding = {};
        }
        CanonicalIdentity = other.CanonicalIdentity;
        FragmentFeatures = other.FragmentFeatures;
        VertexShader = std::move(other.VertexShader);
        FragmentShader = std::move(other.FragmentShader);
        SharedVertexShaderSource = std::move(other.SharedVertexShaderSource);
        SharedFallbackVertexShaderSource =
            std::move(other.SharedFallbackVertexShaderSource);
        SharedPositionOnlyVertexShaderSource =
            std::move(other.SharedPositionOnlyVertexShaderSource);
        SharedFragmentShaderSource =
            std::move(other.SharedFragmentShaderSource);
        NoDiscardFragmentShader = other.NoDiscardFragmentShader;
        SharedNoDiscardFragmentShaderSource =
            std::move(other.SharedNoDiscardFragmentShaderSource);
        UberFragmentShader = other.UberFragmentShader;
        SharedUberFragmentShaderSource =
            std::move(other.SharedUberFragmentShaderSource);
        VertexBindings = std::move(other.VertexBindings);
        VertexAttributes = std::move(other.VertexAttributes);
        IndexBytes = std::move(other.IndexBytes);
        SharedIndexBytes = std::move(other.SharedIndexBytes);
        SharedIndexByteOffset = other.SharedIndexByteOffset;
        SharedIndexByteSize = other.SharedIndexByteSize;
        IndexPhysicalAddress = other.IndexPhysicalAddress;
        IndexContentVersion = other.IndexContentVersion;
        IndexContentVersionAvailable = other.IndexContentVersionAvailable;
        Indexed = other.Indexed;
        IndicesAre16Bit = other.IndicesAre16Bit;
        BaseVertex = other.BaseVertex;
        VertexCount = other.VertexCount;
        Textures = std::move(other.Textures);
        LightingLuts = std::move(other.LightingLuts);
        GeometryIdentity = other.GeometryIdentity;
        GeometryContentVersion = other.GeometryContentVersion;
        GeometryIdentityAvailable = other.GeometryIdentityAvailable;
        PreEvaluatedClipPositionCount = other.PreEvaluatedClipPositionCount;
        if (PreEvaluatedClipPositionCount != 0U) {
            PreEvaluatedClipPositions = other.PreEvaluatedClipPositions;
        }
        PreEvaluatedPrimaryColorMask = other.PreEvaluatedPrimaryColorMask;
        if (PreEvaluatedPrimaryColorMask != 0U) {
            PreEvaluatedPrimaryColor = other.PreEvaluatedPrimaryColor;
        }
        DeferredMetaValid = std::move(other.DeferredMetaValid);
        LightBindingFlags =
            other.LightBindingFlags & ~kLightBindingUninitializedFlag;
        NonZeroLoaderMask = other.NonZeroLoaderMask;
        VertexFloatUniformNonZeroPageMask =
            other.VertexFloatUniformNonZeroPageMask;
        Deferred.reset();
    }

    void ReleasePayloads() noexcept {
        if (Deferred != nullptr) Deferred.reset();
        if (SharedVertexShaderSource != nullptr) SharedVertexShaderSource.reset();
        if (SharedFallbackVertexShaderSource != nullptr) SharedFallbackVertexShaderSource.reset();
        if (SharedPositionOnlyVertexShaderSource != nullptr) SharedPositionOnlyVertexShaderSource.reset();
        if (SharedFragmentShaderSource != nullptr) SharedFragmentShaderSource.reset();
        if (SharedNoDiscardFragmentShaderSource != nullptr) {
            SharedNoDiscardFragmentShaderSource.reset();
        }
        if (SharedUberFragmentShaderSource != nullptr) SharedUberFragmentShaderSource.reset();
        if (SharedIndexBytes != nullptr) SharedIndexBytes.reset();
        SharedIndexByteOffset = 0U;
        SharedIndexByteSize = 0U;
        if (LightingLuts != nullptr) LightingLuts.reset();
        if (!VertexBindings.empty()) VertexBindings.clear();
        VertexBindings.shrink_to_fit();
        if (IndexBytes.capacity() != 0U) {
            IndexBytes.clear();
            IndexBytes.shrink_to_fit();
        }
        if (!Textures.empty()) Textures.clear();
        Textures.shrink_to_fit();
        VertexAttributes.clear();
        if (!HasKnownDefaultLightBinding() && !HasUninitializedLightBinding()) {
            if (LightBinding.ScenePoints != nullptr) LightBinding.ScenePoints.reset();
            if (LightBinding.SceneDirectionals != nullptr) LightBinding.SceneDirectionals.reset();
            if (LightBinding.Water != nullptr) LightBinding.Water.reset();
            if (LightBinding.RoomShadows != nullptr) LightBinding.RoomShadows.reset();
        }
        if (!VertexShader.Source.empty()) {
            VertexShader.Source.clear();
            VertexShader.Source.shrink_to_fit();
        }
        VertexShader.PrewarmedDkshKey = 0U;
        VertexShader.PrewarmedUsedUniformBytes = 0U;
        VertexShader.DialectFlags = 0U;
        VertexShader.PositionOnlyStateKey = 0U;
        VertexShader.PositionOnlyPrewarmedDkshKey = 0U;
        VertexShader.PositionOnlyPrewarmedUsedUniformBytes = 0U;
        VertexShader.PositionOnlyDialectFlags = 0U;
        VertexShader.PositionOnlySourceIdentity = {};
        VertexShader.UsedBoolMask = 0U;
        VertexShader.UsesAddressRegister = false;
        VertexShader.CodeWords = 0U;
        if (VertexShader.TemporalProgram != nullptr) VertexShader.TemporalProgram.reset();
        if (VertexShader.Blueprint != nullptr) VertexShader.Blueprint.reset();
        if (!FragmentShader.Source.empty()) {
            FragmentShader.Source.clear();
            FragmentShader.Source.shrink_to_fit();
        }
        FragmentShader.PrewarmedDkshKey = 0U;
        FragmentShader.PrewarmedUsedUniformBytes = 0U;
        FragmentShader.DialectFlags = 0U;
        FragmentShader.PrewarmedStageFlags = 0U;
        FragmentShader.TevProgramValid = false;
        NoDiscardFragmentShader = {};
        PreEvaluatedClipPositionCount = 0U;
        PreEvaluatedPrimaryColorMask = 0U;
        FragmentShader.Uniforms.FogLut.ResetToZero();
        FragmentShader.Uniforms.ProcTexProgram.Lut.ResetToZero();
        SkinnedAnchorCache.Reset();
    }

    [[nodiscard]] bool HasKnownDefaultLightBinding() const noexcept {
        return DeferredMetaValid.Value &&
               (LightBindingFlags & kLightBindingDefaultFlag) != 0U;
    }

    [[nodiscard]] bool HasUninitializedLightBinding() const noexcept {
        return (LightBindingFlags & kLightBindingUninitializedFlag) != 0U;
    }

    // Block 1: placeholder header, Deferred handle, and tracked metadata packed
    // into contiguous leading cache lines touched by EmplaceDraw/FillDeferredPlan.
    uint64_t SubmissionId = 0;
    uint32_t CommandListAddress = 0;
    uint32_t CommandListOffsetWords = 0;
    Sm3dlPicaCompositionDomain CompositionDomain =
        Sm3dlPicaCompositionDomain::Unknown;
    Sm3dlPicaCompositionAttribution Composition;
    Sm3dlPicaHudViewportLinear HudViewportLinear;
    // Set on a placeholder whose build is deferred: only SubmissionId, the
    // command-list fields, the composition fields and State are valid until
    // ResolveSm3dlPicaDeferredDrawPlan replaces it with the built plan.
    std::shared_ptr<const Sm3dlPicaDeferredPlanSlot> Deferred;
    // When DeferredMetaValid.Value is true, a 0 bit in page p of
    // VertexFloatUniformNonZeroPageMask guarantees rows [p*4..p*4+3] are +0.0f,
    // a 0 bit in loader i of NonZeroLoaderMask guarantees all 22 bytes of
    // State.VertexInput.Loaders[i] are zero, and kLightBindingDefaultFlag in
    // LightBindingFlags guarantees LightBinding.IsDefault().
    Sm3dlPicaInvalidatedOnCopyBool DeferredMetaValid;
    uint8_t LightBindingFlags = 0U;
    uint16_t NonZeroLoaderMask = 0x0FFFU;
    uint32_t VertexFloatUniformNonZeroPageMask = 0x00FFFFFFU;

    // Block 2: ref-counted handles and containers touched by EmplaceDraw,
    // ReleasePayloads, and destruction.
    std::shared_ptr<const std::string> SharedVertexShaderSource;
    std::shared_ptr<const std::string> SharedFallbackVertexShaderSource;
    std::shared_ptr<const std::string> SharedPositionOnlyVertexShaderSource;
    std::shared_ptr<const std::string> SharedFragmentShaderSource;
    std::shared_ptr<const std::string> SharedNoDiscardFragmentShaderSource;
    std::shared_ptr<const std::string> SharedUberFragmentShaderSource;
    std::shared_ptr<const std::vector<uint8_t>> SharedIndexBytes;
    uint32_t SharedIndexByteOffset = 0U;
    uint32_t SharedIndexByteSize = 0U;
    std::shared_ptr<const Sm3dlPicaLightingLutState> LightingLuts;
    std::vector<uint8_t> IndexBytes;
    Sm3dlPicaSmallVector<Sm3dlPicaVulkanVertexBinding, 2> VertexBindings;
    Sm3dlPicaSmallVector<Sm3dlPicaVulkanTextureBinding, 2> Textures;

    // Block 3: decoded PICA draw state written by FillDeferredPlan.
    Sm3dlPicaDecodedDrawState State;

    // Block 4: built-only fields ordered so non-trivial tails/heads coalesce
    // into minimal cache lines for EmplaceDraw, ReleasePayloads, and ~Plan:
    // (a) pure PODs untouched by EmplaceDraw,
    // (b) LightBinding (initialized ptrs at tail) abutting VertexAttributes (header at head),
    // (c) VertexShader (Source/TemporalProgram at tail) abutting FragmentShader (Source/FogLut/ProcTex.Lut at head).
    Sm3dlPicaCanonicalDrawIdentity CanonicalIdentity;
    Sm3dlPicaFragmentFeatureSet FragmentFeatures;
    // The parametric program of the same draw (hybrid preparation); no source
    // when the draw has none or the specialized program is already parametric.
    Sm3dlPicaPlanUberFragmentShader UberFragmentShader;
    Sm3dlPicaPlanNoDiscardFragmentShader NoDiscardFragmentShader;
    uint32_t IndexPhysicalAddress;
    uint64_t IndexContentVersion;
    uint64_t GeometryIdentity;
    uint64_t GeometryContentVersion;
    int32_t BaseVertex;
    uint32_t VertexCount;
    bool IndexContentVersionAvailable;
    bool Indexed;
    bool IndicesAre16Bit;
    bool GeometryIdentityAvailable;
    uint8_t PreEvaluatedClipPositionCount;
    uint8_t PreEvaluatedPrimaryColorMask;
    std::array<std::array<float, 4>, 6> PreEvaluatedClipPositions;
    std::array<float, 4> PreEvaluatedPrimaryColor;
    Fast::Renderer3ds::PicaNativeLightBinding LightBinding;
    Sm3dlPicaSmallTrivialVector<Sm3dlPicaVulkanVertexAttribute, 16> VertexAttributes;
    Sm3dlPicaGeneratedVertexShader VertexShader;
    Sm3dlPicaGeneratedFragmentShader FragmentShader;

    struct SkinnedVertexAnchorCache {
        bool Computed = false;
        bool HasValue = false;
        uint16_t TargetSlot = 0U;
        std::array<float, 3> Anchor{0.0F, 0.0F, 0.0F};

        constexpr SkinnedVertexAnchorCache() noexcept = default;
        constexpr SkinnedVertexAnchorCache(const SkinnedVertexAnchorCache&) noexcept {}
        constexpr SkinnedVertexAnchorCache(SkinnedVertexAnchorCache&&) noexcept {}
        constexpr SkinnedVertexAnchorCache& operator=(const SkinnedVertexAnchorCache&) noexcept {
            Reset();
            return *this;
        }
        constexpr SkinnedVertexAnchorCache& operator=(SkinnedVertexAnchorCache&&) noexcept {
            Reset();
            return *this;
        }
        constexpr void Reset() noexcept {
            Computed = false;
            HasValue = false;
            TargetSlot = 0U;
            Anchor = {0.0F, 0.0F, 0.0F};
        }
    };
    mutable SkinnedVertexAnchorCache SkinnedAnchorCache;

    [[nodiscard]]
    std::span<const uint8_t> ResolvedIndexBytes() const {
      if (SharedIndexBytes != nullptr) {
        if (SharedIndexByteSize != 0U) {
          return std::span<const uint8_t>(
              SharedIndexBytes->data() + SharedIndexByteOffset,
              SharedIndexByteSize);
        }
        return std::span<const uint8_t>(*SharedIndexBytes);
      }
      return std::span<const uint8_t>(IndexBytes);
    }

    std::string_view ResolvedVertexShaderSource() const {
      return SharedVertexShaderSource != nullptr
                 ? std::string_view(*SharedVertexShaderSource)
                 : std::string_view(VertexShader.Source);
    }

    std::string_view ResolvedFallbackVertexShaderSource() const {
      return SharedFallbackVertexShaderSource != nullptr
                 ? std::string_view(*SharedFallbackVertexShaderSource)
                 : std::string_view{};
    }

    std::string_view ResolvedPositionOnlyVertexShaderSource() const {
      return SharedPositionOnlyVertexShaderSource != nullptr
                 ? std::string_view(*SharedPositionOnlyVertexShaderSource)
                 : std::string_view{};
    }

    std::string_view ResolvedFragmentShaderSource() const {
        return SharedFragmentShaderSource != nullptr
                   ? std::string_view(*SharedFragmentShaderSource)
                   : std::string_view(FragmentShader.Source);
    }

    std::string_view ResolvedNoDiscardFragmentShaderSource() const {
        return SharedNoDiscardFragmentShaderSource != nullptr
                   ? std::string_view(*SharedNoDiscardFragmentShaderSource)
                   : std::string_view{};
    }
};

struct Sm3dlPicaVulkanDrawOverrides {
    const Sm3dlPicaVertexUniformState* VertexUniforms = nullptr;
    const Sm3dlPicaFragmentUniformState* FragmentUniforms = nullptr;
    const Fast::Renderer3ds::PicaNativeLightBinding* LightBinding = nullptr;
    const Sm3dlPicaViewportState* Viewport = nullptr;
    const Sm3dlPicaScissorState* Scissor = nullptr;
    const std::array<float, 4>* BlendConstantColor = nullptr;
    const std::vector<Sm3dlPicaVulkanVertexBinding>* VertexBindings = nullptr;
    // The depth-only copy of the draw (PicaDrawView::DepthOnly).
    bool DepthOnly = false;
    // Caller guarantees vertex uniform bytes stay immutable until the backend's
    // ReleaseFrameStableUniformPointers() / FinishRender() boundary.
    bool FrameStableVertexUniforms = false;
};

[[nodiscard]] inline Sm3dl::Renderer::PicaShaderSourceIdentity
MakePrewarmedPicaShaderSourceIdentity(Fast::Deko3d::ShaderStage stage,
                                      uint64_t stateKey,
                                      uint16_t dialectFlags,
                                      uint64_t dkshKey) noexcept {
    Sm3dl::Renderer::PicaShaderSourceIdentity id;
    id.Id = dkshKey != 0U ? dkshKey : 1U;
    const uint64_t secondary =
        stateKey ^ (static_cast<uint64_t>(dialectFlags) << 48U) ^
        (static_cast<uint64_t>(stage) << 63U) ^ 0x5052455741524D31ULL;
    id.SecondaryHash = secondary != 0U ? secondary : 1U;
    id.Size = 1U;
    return id;
}

struct Sm3dlPicaVulkanCachedShaderSource {
    std::shared_ptr<const std::string> Source;
    Sm3dl::Renderer::PicaShaderSourceIdentity Identity;
    std::shared_ptr<const std::string> FallbackSource;
    uint64_t PrewarmedDkshKey = 0U;
    uint32_t PrewarmedUsedUniformBytes = 0U;
    uint16_t DialectFlags = 0U;
    uint8_t PrewarmedStageFlags = 0U;
    uint64_t PositionOnlyStateKey = 0U;
    uint64_t PositionOnlyPrewarmedDkshKey = 0U;
    uint32_t PositionOnlyPrewarmedUsedUniformBytes = 0U;
    uint16_t PositionOnlyDialectFlags = 0U;
    Sm3dl::Renderer::PicaShaderSourceIdentity PositionOnlyIdentity;
    std::shared_ptr<const std::string> PositionOnlySource;
    uint16_t UsedBoolMask = 0U;
    bool UsesAddressRegister = false;
    uint32_t CodeWords = 0U;
    std::shared_ptr<const Sm3dlPicaVertexShaderBlueprint> Blueprint;
};

struct Sm3dlPicaVulkanVertexStructuralStateKey {
    Sm3dlPicaVulkanVertexStructuralStateKey() noexcept
        : VertexProgramMutationIdentity(0),
          VertexSwizzleMutationIdentity(0),
          GeometryProgramMutationIdentity(0),
          GeometrySwizzleMutationIdentity(0),
          VertexProgramWordCount(0),
          VertexSwizzleWordCount(0),
          GeometryProgramWordCount(0),
          GeometrySwizzleWordCount(0),
          InterfaceWords{},
          InputRegisterByAttribute{} {}
    explicit Sm3dlPicaVulkanVertexStructuralStateKey(
        Sm3dlPicaUninitializedTag) noexcept {}

    uint64_t VertexProgramMutationIdentity;
    uint64_t VertexSwizzleMutationIdentity;
    uint64_t GeometryProgramMutationIdentity;
    uint64_t GeometrySwizzleMutationIdentity;
    size_t VertexProgramWordCount;
    size_t VertexSwizzleWordCount;
    size_t GeometryProgramWordCount;
    size_t GeometrySwizzleWordCount;
    // 0x04f..0x056 plus shader-mode/input-map registers 0x229,
    // 0x2b9, 0x2ba and 0x2bd, plus decoded InputRegisterByAttribute
    // (0x2bb..0x2bc). These are the complete non-bytecode inputs
    // used by the canonical vertex-program identity.
    std::array<uint32_t, 12> InterfaceWords;
    std::array<uint8_t, 16> InputRegisterByAttribute;

    bool operator==(
        const Sm3dlPicaVulkanVertexStructuralStateKey& other) const noexcept {
        static_assert(sizeof(Sm3dlPicaVulkanVertexStructuralStateKey) == 128U);
        return VertexProgramMutationIdentity ==
                   other.VertexProgramMutationIdentity &&
               Sm3dlPicaBytesEqualFixed16<128U>(this, &other);
    }
};

struct Sm3dlPicaVulkanVertexStructuralStateKeyHash {
    size_t operator()(
        const Sm3dlPicaVulkanVertexStructuralStateKey& key) const noexcept {
        static_assert(sizeof(Sm3dlPicaVulkanVertexStructuralStateKey) == 128U);
        uint64_t words[16];
        std::memcpy(words, &key, sizeof(words));
        constexpr uint64_t kMul = 0x9E3779B97F4A7C15ULL;
        uint64_t h0 = 0x243F6A8885A308D3ULL;
        uint64_t h1 = 0x13198A2E03707344ULL;
        uint64_t h2 = 0xA4093822299F31D0ULL;
        uint64_t h3 = 0x082EFA98EC4E6C89ULL;
        for (size_t i = 0; i < 16U; i += 4U) {
            h0 = (h0 ^ words[i + 0U]) * kMul;
            h1 = (h1 ^ words[i + 1U]) * kMul;
            h2 = (h2 ^ words[i + 2U]) * kMul;
            h3 = (h3 ^ words[i + 3U]) * kMul;
        }
        uint64_t h = (h0 ^ (h1 >> 17U)) ^ (h2 * 0xBF58476D1CE4E5B9ULL) ^
                     (h3 * 0x94D049BB133111EBULL);
        h ^= h >> 30U;
        h *= 0xBF58476D1CE4E5B9ULL;
        h ^= h >> 27U;
        return static_cast<size_t>(h);
    }
};

struct Sm3dlPicaVulkanPrimaryAlphaKey {
    uint64_t VertexShaderStateKey = 0U;
    uint16_t VertexMainOffset = 0U;
    uint8_t Semantic11Packed = 0U;
    uint8_t Padding = 0U;

    bool operator==(const Sm3dlPicaVulkanPrimaryAlphaKey&) const noexcept = default;
};

struct Sm3dlPicaVulkanPrimaryAlphaKeyHash {
    size_t operator()(const Sm3dlPicaVulkanPrimaryAlphaKey& k) const noexcept {
        uint64_t h =
            k.VertexShaderStateKey ^
            (static_cast<uint64_t>(k.VertexMainOffset) * 0x9e3779b97f4a7c15ULL) ^
            (static_cast<uint64_t>(k.Semantic11Packed) * 0xbf58476d1ce4e5b9ULL);
        h ^= h >> 30U;
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 27U;
        h *= 0x94d049bb133111ebULL;
        return static_cast<size_t>(h ^ (h >> 31U));
    }
};

struct Sm3dlPicaVulkanPrimaryAlphaState {
    struct CacheEntry {
        uint16_t BoolMask = 0U;
        std::array<std::array<uint8_t, 4>, 4> IntUniforms{};
        bool FloatDependent = false;
        Fast::Renderer3ds::PicaPrimaryColorAlphaProvenance Provenance{};
    };
    static constexpr uint8_t kCacheCapacity = 64U;
    bool Cached = false;
    bool BoolDependent = false;
    bool LoopIntDependent = false;
    bool FloatGuarded = false;
    bool EverSolved = false;
    uint16_t UsedBoolMask = 0xFFFFU;
    uint16_t UnknownMisses = 0U;
    uint8_t CacheCount = 0U;
    uint8_t CacheNext = 0U;
    uint8_t LastSlot = 0U;
    std::array<CacheEntry, kCacheCapacity> Cache{};
};

// Non-copying pointer to a content-keyed PrimaryAlphaStates entry owned by the
// enclosing Sm3dlPicaVulkanShaderSourceCache. Resets to nullptr on copy so
// copied caches lazily re-bind into their own PrimaryAlphaStates map, while
// move transfers preserve node addresses in O(1).
struct Sm3dlPicaNonCopyingPrimaryAlphaRef {
    Sm3dlPicaVulkanPrimaryAlphaState* Ptr = nullptr;

    Sm3dlPicaNonCopyingPrimaryAlphaRef() noexcept = default;
    explicit Sm3dlPicaNonCopyingPrimaryAlphaRef(
        Sm3dlPicaVulkanPrimaryAlphaState* ptr) noexcept
        : Ptr(ptr) {}
    Sm3dlPicaNonCopyingPrimaryAlphaRef(
        const Sm3dlPicaNonCopyingPrimaryAlphaRef&) noexcept
        : Ptr(nullptr) {}
    Sm3dlPicaNonCopyingPrimaryAlphaRef& operator=(
        const Sm3dlPicaNonCopyingPrimaryAlphaRef&) noexcept {
        Ptr = nullptr;
        return *this;
    }
    Sm3dlPicaNonCopyingPrimaryAlphaRef(
        Sm3dlPicaNonCopyingPrimaryAlphaRef&& other) noexcept
        : Ptr(other.Ptr) {
        other.Ptr = nullptr;
    }
    Sm3dlPicaNonCopyingPrimaryAlphaRef& operator=(
        Sm3dlPicaNonCopyingPrimaryAlphaRef&& other) noexcept {
        if (this != &other) {
            Ptr = other.Ptr;
            other.Ptr = nullptr;
        }
        return *this;
    }
};

struct Sm3dlPicaVulkanCachedVertexStructuralState {
    uint64_t ShaderStateKey = 0;
    uint64_t CanonicalProgramId = 0;
    bool HasSource = false;
    bool ParametricVertex = false;
    bool CanonicalizeNormquat = false;
    bool BiasTexcoordV = false;
    std::shared_ptr<const std::string> Source;
    Sm3dl::Renderer::PicaShaderSourceIdentity Identity;
    std::shared_ptr<const std::string> FallbackSource;
    std::shared_ptr<const Sm3dlPicaTemporalVertexProgram> TemporalProgram;
    uint64_t PrewarmedDkshKey = 0U;
    uint32_t PrewarmedUsedUniformBytes = 0U;
    uint16_t DialectFlags = 0U;
    uint64_t PositionOnlyStateKey = 0U;
    uint64_t PositionOnlyPrewarmedDkshKey = 0U;
    uint32_t PositionOnlyPrewarmedUsedUniformBytes = 0U;
    uint16_t PositionOnlyDialectFlags = 0U;
    Sm3dl::Renderer::PicaShaderSourceIdentity PositionOnlyIdentity;
    std::shared_ptr<const std::string> PositionOnlySource;
    uint16_t UsedBoolMask = 0U;
    bool UsesAddressRegister = false;
    uint32_t CodeWords = 0U;
    bool Semantic11Decoded = false;
    bool Semantic11Present = false;
    uint8_t Semantic11Reg = 0U;
    uint8_t Semantic11Comp = 0U;
    Sm3dlPicaNonCopyingPrimaryAlphaRef PrimaryAlphaState;
    std::shared_ptr<const Sm3dlPicaVertexShaderBlueprint> Blueprint;
};

struct Sm3dlPicaVulkanCachedUberFragment {
    bool Available = false;
    uint64_t StateKey = 0;
    std::shared_ptr<const std::string> Source;
    Sm3dl::Renderer::PicaShaderSourceIdentity Identity;
    Sm3dl::Renderer::PicaShaderHookLayout Hooks;
};

struct Sm3dlPicaVulkanFragmentStructuralStateKey {
    Sm3dlPicaVulkanFragmentStructuralStateKey() noexcept
        : StateFlags(0),
          Reg080(0),
          Reg08F(0),
          Reg0E0(0),
          Reg100Low(0),
          Reg104Mask(0),
          TevWords{},
          LightingWords{},
          ProcTexWords{},
          ProcTexLutIdentities{} {}
    explicit Sm3dlPicaVulkanFragmentStructuralStateKey(
        Sm3dlPicaUninitializedTag) noexcept {}

    // Bit-packed non-register structural inputs:
    //   bit 0      : Texture2UsesCoordinate1
    //   bits 1..3  : Textures[0..2].Enabled
    //   bits 4..15 : Textures[0..2].Type (4 bits each)
    //   bit 16     : Specialized raster/folded depth
    //   bit 17     : TevMode raster/folded depth
    //   bits 18..19: TevMode
    //   bit 20     : FragmentFastMath
    //   bit 21     : UberFragments
    //   bit 22     : HasValidLightingLuts
    //   bit 23     : FragmentFastMathV8
    //   bit 24     : DeadOpaqueAlpha (v9)
    //   bit 25     : RopAlphaTestHandled (v9 Deko3D)
    //   bit 26     : FragmentFastMathV9
    //   bit 27     : Deko3dHwFeaturesEnabled
    //   bit 28     : FragmentFastMathV10
    //   bit 29     : FragmentFastMathV11
    uint32_t StateFlags;
    uint32_t Reg080;
    uint32_t Reg08F;
    uint32_t Reg0E0;
    uint32_t Reg100Low;
    uint32_t Reg104Mask;
    // 6 TEV stages x 4 words (base, base+1, base+2, base+4).
    std::array<uint32_t, 24> TevWords;
    // Structural lighting registers (0x1C2, 0x1C3, 0x1C4, 0x1C6, 0x1D0, 0x1D1,
    // 0x1D2, 0x1D9 and light[0..7] config 0x149 + light*0x10).
    std::array<uint32_t, 16> LightingWords;
    // Procedural texture control registers 0x0A8..0x0AF.
    std::array<uint32_t, 8> ProcTexWords;
    // Mutation identities of the 5 ProcTex LUTs when (Reg080 & (1<<10)) != 0.
    std::array<uint64_t, 5> ProcTexLutIdentities;

    bool operator==(
        const Sm3dlPicaVulkanFragmentStructuralStateKey& other) const noexcept {
        static_assert(sizeof(Sm3dlPicaVulkanFragmentStructuralStateKey) == 256U);
        static_assert(
            offsetof(Sm3dlPicaVulkanFragmentStructuralStateKey, Reg08F) == 8U);
        static_assert(
            offsetof(Sm3dlPicaVulkanFragmentStructuralStateKey,
                     ProcTexLutIdentities) == 216U);
        if (StateFlags != other.StateFlags || Reg080 != other.Reg080) {
            return false;
        }
        if ((Reg080 & (1U << 10U)) != 0U) {
            return Sm3dlPicaBytesEqualFixed16<256U>(this, &other);
        }
        return Sm3dlPicaBytesEqualFixed16<208U>(&Reg08F, &other.Reg08F);
    }
};

struct Sm3dlPicaVulkanFragmentStructuralStateKeyHash {
    size_t operator()(
        const Sm3dlPicaVulkanFragmentStructuralStateKey& key) const noexcept {
        static_assert(sizeof(Sm3dlPicaVulkanFragmentStructuralStateKey) == 256U);
        static_assert(
            offsetof(Sm3dlPicaVulkanFragmentStructuralStateKey,
                     ProcTexLutIdentities) == 216U);
        uint64_t words[27];
        std::memcpy(words, &key, sizeof(words));
        constexpr uint64_t kMul = 0x9E3779B97F4A7C15ULL;
        uint64_t h0 = 0x243F6A8885A308D3ULL;
        uint64_t h1 = 0x13198A2E03707344ULL;
        uint64_t h2 = 0xA4093822299F31D0ULL;
        uint64_t h3 = 0x082EFA98EC4E6C89ULL;
        for (size_t i = 0; i < 24U; i += 4U) {
            h0 = (h0 ^ words[i + 0U]) * kMul;
            h1 = (h1 ^ words[i + 1U]) * kMul;
            h2 = (h2 ^ words[i + 2U]) * kMul;
            h3 = (h3 ^ words[i + 3U]) * kMul;
        }
        h0 = (h0 ^ words[24U]) * kMul;
        h1 = (h1 ^ words[25U]) * kMul;
        h2 = (h2 ^ words[26U]) * kMul;
        if ((key.Reg080 & (1U << 10U)) != 0U) {
            h3 = (h3 ^ key.ProcTexLutIdentities[0]) * kMul;
            h0 = (h0 ^ key.ProcTexLutIdentities[1]) * kMul;
            h1 = (h1 ^ key.ProcTexLutIdentities[2]) * kMul;
            h2 = (h2 ^ key.ProcTexLutIdentities[3]) * kMul;
            h3 = (h3 ^ key.ProcTexLutIdentities[4]) * kMul;
        }
        uint64_t h = (h0 ^ (h1 >> 17U)) ^ (h2 * 0xBF58476D1CE4E5B9ULL) ^
                     (h3 * 0x94D049BB133111EBULL);
        h ^= h >> 30U;
        h *= 0xBF58476D1CE4E5B9ULL;
        h ^= h >> 27U;
        return static_cast<size_t>(h);
    }
};

struct Sm3dlPicaVulkanCachedFragmentStructuralState {
    uint64_t CanonicalProgramId = 0;
    uint64_t ShaderStateKey = 0;
    uint64_t FragmentCacheKey = 0;
    uint64_t ProgramRevision = 0;
    Sm3dlPicaFragmentFeatureSet Features;
    Fast::Renderer3ds::PicaTevProgram TevProgram;
    Fast::Renderer3ds::PicaLightingProgram LightingProgram;
    bool HasSource = false;
    std::shared_ptr<const std::string> Source;
    Sm3dl::Renderer::PicaShaderSourceIdentity Identity;
    Sm3dl::Renderer::PicaShaderHookLayout Hooks;
    uint64_t PrewarmedDkshKey = 0U;
    uint32_t PrewarmedUsedUniformBytes = 0U;
    uint16_t DialectFlags = 0U;
    uint8_t PrewarmedStageFlags = 0U;
    bool HasTevProgram = false;
    bool HasUber = false;
    Sm3dlPicaVulkanCachedUberFragment Uber;
    bool HasNoDiscardVariant = false;
    uint64_t NoDiscardShaderStateKey = 0U;
    std::shared_ptr<const std::string> NoDiscardSource;
    Sm3dl::Renderer::PicaShaderSourceIdentity NoDiscardIdentity;
    uint64_t NoDiscardPrewarmedDkshKey = 0U;
    uint32_t NoDiscardPrewarmedUsedUniformBytes = 0U;
    uint8_t NoDiscardPrewarmedStageFlags = 0U;
};

template <typename T>
struct Sm3dlPicaNonCopyingBox {
    std::unique_ptr<T> Value;

    Sm3dlPicaNonCopyingBox() = default;
    Sm3dlPicaNonCopyingBox(const Sm3dlPicaNonCopyingBox&) noexcept {}
    Sm3dlPicaNonCopyingBox(Sm3dlPicaNonCopyingBox&&) noexcept {}
    Sm3dlPicaNonCopyingBox& operator=(const Sm3dlPicaNonCopyingBox&) noexcept {
        Value.reset();
        return *this;
    }
    Sm3dlPicaNonCopyingBox& operator=(Sm3dlPicaNonCopyingBox&&) noexcept {
        Value.reset();
        return *this;
    }

    T& Ensure() {
        if (Value == nullptr) [[unlikely]] {
            Value = std::make_unique<T>();
        }
        return *Value;
    }
};

struct Sm3dlPicaVulkanCachedRasterState {
    struct LoaderWords {
        uint64_t Lo = 0U;
        uint64_t Hi = 0U;
    };
    bool Valid = false;
    uint64_t Meta = 0U;
    uint64_t RasterStateId = 0U;
    std::array<uint64_t, 5> Scalars{};
    std::array<uint64_t, 4> Regs100To107{};
    // All 16 Sm3dlPicaVertexAttributeState entries packed as 6x64-bit words.
    std::array<uint64_t, 6> Attributes{};
    std::array<LoaderWords, 12> Loaders{};
};

struct Sm3dlPicaVulkanCachedPipelineId {
    uint64_t VertexProgramId = 0U;
    uint64_t FragmentProgramId = 0U;
    uint64_t RasterStateId = 0U;
    uint64_t PipelineId = 0U;
};

struct Sm3dlPicaVulkanCachedGeometryIdentity {
    struct BindingKey {
        uint8_t Binding = 0U;
        Sm3dlPicaVertexInputRate InputRate = Sm3dlPicaVertexInputRate::PerVertex;
        uint16_t ByteStride = 0U;
        uint32_t SourcePhysicalAddress = 0U;
        size_t ByteSize = 0U;
        bool operator==(const BindingKey&) const = default;
    };
    bool Valid = false;
    bool Indexed = false;
    bool IndicesAre16Bit = false;
    uint8_t Topology = 0U;
    uint8_t BindingCount = 0U;
    int32_t BaseVertex = 0;
    uint32_t VertexCount = 0U;
    uint32_t IndexPhysicalAddress = 0U;
    size_t IndexByteSize = 0U;
    std::array<BindingKey, 4> Bindings{};
    std::array<Sm3dlPicaVulkanVertexAttribute, 16> Attributes{};
    uint64_t GeometryIdentity = 0U;
    bool LastVersionValid = false;
    bool LastVersionAvailable = false;
    bool LastIndexVersionAvailable = false;
    uint8_t LastBindingVersionAvailMask = 0U;
    uint64_t LastIndexContentVersion = 0U;
    std::array<uint64_t, 4> LastBindingContentVersions{};
    uint64_t LastGeometryContentVersion = 0U;
};

struct Sm3dlPicaVulkanCachedFixedBinding {
    uint8_t Size = 0U;
    std::array<uint8_t, 64> Bytes{};
    uint64_t Hash = 0U;
    std::shared_ptr<const std::vector<uint8_t>> SharedBytes;
};

struct Sm3dlPicaVulkanShaderSourceCache {
    Sm3dlPicaVulkanShaderSourceCache();
    ~Sm3dlPicaVulkanShaderSourceCache();
    Sm3dlPicaVulkanShaderSourceCache(const Sm3dlPicaVulkanShaderSourceCache&);
    Sm3dlPicaVulkanShaderSourceCache& operator=(const Sm3dlPicaVulkanShaderSourceCache&);
    Sm3dlPicaVulkanShaderSourceCache(Sm3dlPicaVulkanShaderSourceCache&&);
    Sm3dlPicaVulkanShaderSourceCache& operator=(Sm3dlPicaVulkanShaderSourceCache&&);

    static constexpr size_t kStructuralL1Slots = 256U;
    static constexpr size_t kVertexPageL1Slots = 32U;
    static constexpr size_t kFragmentPageL1Slots = 64U;
    static constexpr size_t kRasterCacheSets = 64U;
    static constexpr size_t kRasterCacheWays = 2U;
    static constexpr size_t kRasterCacheSlots = kRasterCacheSets * kRasterCacheWays;
    static constexpr size_t kPipelineIdCacheSlots = 256U;
    static constexpr size_t kGeometryIdentityCacheSlots = 256U;
    static constexpr size_t kCustomFixedBindingL1Slots = 32U;
    using VertexStructuralMap = std::unordered_map<
        Sm3dlPicaVulkanVertexStructuralStateKey,
        Sm3dlPicaVulkanCachedVertexStructuralState,
        Sm3dlPicaVulkanVertexStructuralStateKeyHash>;
    using FragmentStructuralMap = std::unordered_map<
        Sm3dlPicaVulkanFragmentStructuralStateKey,
        Sm3dlPicaVulkanCachedFragmentStructuralState,
        Sm3dlPicaVulkanFragmentStructuralStateKeyHash>;

    struct VertexPageL1Entry {
        uint64_t SlabId = 0U;
        uint64_t RegSlots = 0U;
        uint64_t WordCounts = 0U;
        uint64_t VertexProgramMutationIdentity = 0U;
        uint64_t VertexSwizzleMutationIdentity = 0U;
        uint64_t GeometryProgramMutationIdentity = 0U;
        uint64_t GeometrySwizzleMutationIdentity = 0U;
        uint64_t InputRegLo = 0U;
        uint64_t InputRegHi = 0U;
        VertexStructuralMap::value_type* Node = nullptr;
    };

    struct FragmentPageL1Entry {
        uint64_t SlabId = 0U;
        uint64_t Slots4To7 = 0U;
        uint64_t Slots10To13 = 0U;
        uint64_t Slots8_14_Flags = 0U;
        FragmentStructuralMap::value_type* Node = nullptr;
    };

    struct L1Tables {
        VertexPageL1Entry LastVertexPage{};
        FragmentPageL1Entry LastFragmentPage{};
        alignas(64) std::array<VertexPageL1Entry, kVertexPageL1Slots>
            VertexPageL1{};
        alignas(64) std::array<FragmentPageL1Entry, kFragmentPageL1Slots>
            FragmentPageL1{};
        alignas(64) std::array<VertexStructuralMap::value_type*, kStructuralL1Slots>
            VertexStructuralL1{};
        alignas(64) std::array<FragmentStructuralMap::value_type*, kStructuralL1Slots>
            FragmentStructuralL1{};
        alignas(64) std::array<Sm3dlPicaVulkanCachedPipelineId, kPipelineIdCacheSlots>
            PipelineIdCache{};
        alignas(64) std::array<Sm3dlPicaVulkanCachedRasterState, kRasterCacheSlots>
            RasterStateCache{};
        alignas(64) std::array<Sm3dlPicaVulkanCachedGeometryIdentity,
                               kGeometryIdentityCacheSlots>
            GeometryIdentityCache{};
        alignas(64) std::array<Sm3dlPicaVulkanCachedFixedBinding,
                               kCustomFixedBindingL1Slots>
            CustomFixedBindingL1{};
        alignas(64) std::array<uint8_t, kRasterCacheSets> RasterSetNextVictim{};
        uint32_t LastRasterSlot = ~0U;
    };

    Sm3dlPicaTevMode TevMode = Sm3dlPicaTevMode::Specialized;
    // Generate each specialized fragment program's parametric pair. The
    // specialized state key determines every input of the parametric program.
    bool UberFragments = false;
    // Skip per-draw canonical raster/pipeline IDs and fragment hook layout
    // copies for backends that never read them (UsesMinimalPicaDrawView()).
    bool MinimalPlan = false;
    // Skip TemporalProgram analysis (affine/CMB/reachability) for native 60 Hz
    // titles where visual interpolation can never run.
    bool SkipTemporalProgram = false;
    std::unordered_map<uint64_t, Sm3dlPicaVulkanCachedUberFragment>
        UberFragmentsBySpecializedKey;
    std::array<Sm3dlPicaParametricFragmentTemplate, 128>
        ParametricFragmentTemplates{};
    std::unordered_map<uint64_t, Sm3dlPicaVulkanCachedShaderSource>
        VertexSources;
    std::unordered_map<uint64_t, Sm3dlPicaVulkanCachedShaderSource>
        FragmentSources;
    std::unordered_map<
        uint64_t,
        std::shared_ptr<const Sm3dlPicaTemporalVertexProgram>>
        VertexTemporalPrograms;
    std::unordered_map<uint64_t, Sm3dl::Renderer::PicaShaderHookLayout>
        FragmentHooks;
    // Exact key equality makes the shortcut collision-safe; the public
    // deterministic FNV identities remain unchanged even if the host hash
    // function collides.
    VertexStructuralMap VertexStructuralStates;
    FragmentStructuralMap FragmentStructuralStates;
    // Content-keyed PrimaryColor.a provenance state surviving vertex program
    // RAM reloads (mutation-identity bumps and unreachable code-RAM writes).
    std::unordered_map<Sm3dlPicaVulkanPrimaryAlphaKey,
                       Sm3dlPicaVulkanPrimaryAlphaState,
                       Sm3dlPicaVulkanPrimaryAlphaKeyHash>
        PrimaryAlphaStates;
    Sm3dlPicaNonCopyingBox<L1Tables> L1;
    // Fixed (default attribute) bindings by content hash. The defaults barely
    // change, so a warm build shares these bytes instead of allocating them:
    // the console's malloc has one lock for every thread.
    std::unordered_map<uint64_t, std::shared_ptr<const std::vector<uint8_t>>>
        FixedBindingBytes;
    // Optional lock-free warm DKSH lookup from persisted shader_state_map:
    // when MinimalPlan is enabled and the backend already has the precompiled
    // DKSH binary ready in its pack/cache, skips CPU GLSL string generation.
    struct WarmDkshLookupResult {
        uint64_t DkshKey = 0U;
        uint32_t UsedUniformBytes = 0U;
        uint8_t StageFlags = 0U;
    };
    using WarmDkshLookupFn = bool (*)(Fast::Deko3d::ShaderStage stage,
                                      uint64_t stateKey,
                                      uint16_t dialectFlags,
                                      WarmDkshLookupResult& outResult,
                                      void* userData) noexcept;
    WarmDkshLookupFn WarmDkshLookup = nullptr;
    void* WarmDkshLookupUserData = nullptr;
    uint64_t VertexHits = 0;
    uint64_t VertexMisses = 0;
    uint64_t FragmentHits = 0;
    uint64_t FragmentMisses = 0;
    uint64_t WarmDkshVertexHits = 0;
    uint64_t WarmDkshFragmentHits = 0;
};

struct Sm3dlPicaVertexSemanticLocations {
    uint8_t Position = 0xff;
    uint8_t TexCoord0 = 0xff;
};

// CMB SEPD/VATR stores position first and UV0 after the optional normal and
// color streams. Resolve those asset semantics through the live PICA
// attribute-to-input map instead of assuming fixed shader input locations.
inline Sm3dlPicaVertexSemanticLocations ResolveSm3dlCmbVertexSemanticLocations(
    const Sm3dlPicaDecodedDrawState& state) noexcept {
    Sm3dlPicaVertexSemanticLocations result;
    const auto& vertex = state.VertexInput;
    if (vertex.AttributeCount == 0U ||
        vertex.Attributes[0].ComponentCount < 3U) {
        return result;
    }

    const uint8_t position =
        state.ShaderInterface.InputRegisterByAttribute[0];
    if (position >= 16U) {
        return result;
    }
    result.Position = position;

    // UV0 is the first two-component CMB stream following position. Normal
    // and color have three and four components respectively; later
    // two-component streams are secondary UVs.
    for (uint8_t attribute = 1U; attribute < vertex.AttributeCount;
         ++attribute) {
        if (vertex.Attributes[attribute].ComponentCount != 2U) {
            continue;
        }
        const uint8_t location =
            state.ShaderInterface.InputRegisterByAttribute[attribute];
        if (location < 16U) {
            result.TexCoord0 = location;
        }
        break;
    }
    return result;
}

// True when the vertex shader should canonicalize pica_normquat into a
// single-hemisphere normal-only quaternion for this draw:
//   - title identity enables CanonicalizeVertexNormalQuaternion
//   - fragment lighting is enabled
//   - bump mapping is disabled (bumpMode == None)
//   - lighting does not consume the interpolated tangent vector
[[nodiscard]] inline bool ShouldCanonicalizePicaVertexNormalQuaternion(
    bool titleEnabled,
    const Sm3dlPicaFragmentFeatureSet& features,
    const Sm3dlPicaFragmentUniformState& fragmentUniforms) noexcept {
    if (!titleEnabled || !features.FragmentLightingEnabled) {
        return false;
    }
    if (features.FragmentLighting.Available() &&
        features.FragmentLighting.BumpMode !=
            Sm3dl::Renderer::PicaFragmentLightingBumpMode::None) {
        return false;
    }
    if (fragmentUniforms.ProgramRevision != kSm3dlPicaProgramUnusedRevision) {
        const auto& prog = fragmentUniforms.LightingProgram;
        const uint32_t bumpMode = (prog.Control[3] >> 4U) & 3U;
        if (bumpMode != 0U) {
            return false;
        }
        return !Fast::Sm3dl::PicaLightingProgramNeedsTangent(prog);
    }
    if (!features.FragmentLighting.Available()) {
        return false;
    }
    if (features.FragmentLighting.EnvironmentConfiguration == 8U &&
        features.FragmentLighting.ActiveLightCount > 0U) {
        for (const auto& sampler : features.FragmentLighting.LutSamplers) {
            if (sampler.Input ==
                Sm3dl::Renderer::PicaFragmentLightingLutInput::CosinePhi) {
                return false;
            }
        }
    }
    return true;
}

// Returns whether runtime PICA vertex-shader boolean specialization is active
// (TitleHooks::EnableRuntimeVertexBoolSpec, overridden on Switch by config/vs_bool_spec).
[[nodiscard]] bool IsRuntimeVertexBoolSpecEnabled() noexcept;

// Returns whether opt-in fast IEEE vertex multiplication is active
// (TitleHooks::EnableFastVertexMul, overridden on Switch by config/vs_fast_mul).
[[nodiscard]] bool IsFastVertexMulEnabled() noexcept;

// Returns whether opt-in CFG backward-sliced PositionOnly vertex shaders are active
// (TitleHooks::EnablePositionOnlyVertexSlicing, overridden on Switch by config/vs_pos_slice).
[[nodiscard]] bool IsPositionOnlyVertexSlicingEnabled() noexcept;

// Advances the per-frame epoch used by VertexSpecTracker for frame-based
// admission and prepass/main family pairing (called once per visual frame).
void AdvanceSm3dlPicaVertexSpecFrame() noexcept;

// Clears the thread-local VertexSpecializationCache (used by host unit tests).
void ResetSm3dlPicaVertexSpecCache() noexcept;

// Monotonic time spent generating vertex and fragment GLSL on shader cache
// misses (0 on hits; sampled only when a hitch line is formatted).
[[nodiscard]] uint64_t GetSm3dlPicaShaderGenNanoseconds() noexcept;

bool BuildSm3dlPicaVulkanDrawPlan(
    const Sm3dlPicaDrawSubmission& submission,
    Sm3dlPicaVulkanDrawPlan& plan,
    std::string* error = nullptr,
    Sm3dlPicaVulkanShaderSourceCache* shaderCache = nullptr);

bool BuildSm3dlPicaVulkanDrawPlanAndConsumeResources(
    Sm3dlPicaDrawSubmission& submission,
    Sm3dlPicaVulkanDrawPlan& plan,
    std::string* error = nullptr,
    Sm3dlPicaVulkanShaderSourceCache* shaderCache = nullptr);

// Same as BuildSm3dlPicaVulkanDrawPlanAndConsumeResources, except header
// fields (SubmissionId, CommandList*, Composition*) and decoded State are left
// untouched on `plan` (already copied into deferred placeholders by
// FillDeferredPlan, or never read from worker scratch slots).
bool BuildSm3dlPicaVulkanDrawPlanAndConsumeResourcesKeepingState(
    Sm3dlPicaDrawSubmission& submission,
    Sm3dlPicaVulkanDrawPlan& plan,
    std::string* error = nullptr,
    Sm3dlPicaVulkanShaderSourceCache* shaderCache = nullptr);

// A plan restored from a visual savestate keeps its specialized program but
// not its register packet. Its always-available pair is the parametric
// program of its structural configuration (which the decisions of the
// specialized program drive like any other). Plans without typed fragment
// features (old savestates) or with a shadow-producing output keep no pair.
void AttachSm3dlPicaRestoredUberFragment(Sm3dlPicaVulkanDrawPlan& plan);

// Offline pipeline metadata only. Shares the exact live vertex-layout planner;
// no texture/index/vertex payload is needed or fabricated. Not a drawable plan.
bool BuildSm3dlPicaVulkanPipelinePlan(
    const Sm3dlPicaDrawSubmission& submission,
    Sm3dlPicaVulkanDrawPlan& plan,
    std::string* error = nullptr,
    Sm3dlPicaVulkanShaderSourceCache* shaderCache = nullptr);

} // namespace Sm3dlNativeGame
