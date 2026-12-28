#pragma once

#include "fast/renderer3ds/pica_light_binding.h"
#include "fast/renderer3ds/pica_paged_register_view.h"
#include "fast/renderer3ds/pica_temporal_identity.h"

#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include <nlohmann/json_fwd.hpp>

namespace Sm3dlNativeGame {

struct Sm3dlPicaUninitializedTag final {};

// Intrusive reference-counted pointer for copy-on-write PICA snapshots.
// Unlike std::shared_ptr::use_count() (relaxed), IsUnique() performs an
// acquire load paired with Release()'s acq_rel decrement so in-place COW
// mutation formally synchronizes-with prior concurrent readers on AArch64 and
// under ThreadSanitizer, while halving pointer size and removing control blocks.
template <typename T, typename Destroyer>
class Sm3dlPicaIntrusiveRefPtr final {
  public:
    Sm3dlPicaIntrusiveRefPtr() = default;
    explicit Sm3dlPicaIntrusiveRefPtr(T* ptr) noexcept : mPtr(ptr) {}
    Sm3dlPicaIntrusiveRefPtr(const Sm3dlPicaIntrusiveRefPtr& other) noexcept
        : mPtr(other.mPtr) {
        if (mPtr != nullptr) {
            mPtr->RefCount.fetch_add(1U, std::memory_order_relaxed);
        }
    }
    Sm3dlPicaIntrusiveRefPtr(Sm3dlPicaIntrusiveRefPtr&& other) noexcept
        : mPtr(std::exchange(other.mPtr, nullptr)) {}
    Sm3dlPicaIntrusiveRefPtr& operator=(
        const Sm3dlPicaIntrusiveRefPtr& other) noexcept {
        if (mPtr != other.mPtr) {
            if (other.mPtr != nullptr) {
                other.mPtr->RefCount.fetch_add(1U, std::memory_order_relaxed);
            }
            reset(other.mPtr);
        }
        return *this;
    }
    Sm3dlPicaIntrusiveRefPtr& operator=(
        Sm3dlPicaIntrusiveRefPtr&& other) noexcept {
        if (this != &other) {
            reset();
            mPtr = std::exchange(other.mPtr, nullptr);
        }
        return *this;
    }
    ~Sm3dlPicaIntrusiveRefPtr() noexcept { reset(); }

    void reset(T* ptr = nullptr) noexcept {
        T* const old = std::exchange(mPtr, ptr);
        if (old != nullptr &&
            old->RefCount.fetch_sub(1U, std::memory_order_acq_rel) == 1U) {
            Destroyer{}(old);
        }
    }
    [[nodiscard]] bool IsUnique() const noexcept {
        return mPtr != nullptr &&
               mPtr->RefCount.load(std::memory_order_acquire) == 1U;
    }
    [[nodiscard]] T* get() const noexcept { return mPtr; }
    [[nodiscard]] T* operator->() const noexcept { return mPtr; }
    [[nodiscard]] bool operator==(std::nullptr_t) const noexcept {
        return mPtr == nullptr;
    }
    [[nodiscard]] bool operator!=(std::nullptr_t) const noexcept {
        return mPtr != nullptr;
    }
    [[nodiscard]] bool operator==(
        const Sm3dlPicaIntrusiveRefPtr& other) const noexcept {
        return mPtr == other.mPtr;
    }

  private:
    T* mPtr = nullptr;
};

template <typename T>
struct Sm3dlPicaDefaultDelete final {
    void operator()(T* ptr) const noexcept { delete ptr; }
};

// Shader programs are uploaded rarely and then referenced by every draw.
// Copy-on-write storage keeps each submitted packet as an immutable snapshot
// without copying the complete 16 KiB backing array on the hot draw path.
template <typename Value, size_t Size>
class Sm3dlPicaSharedArray final {
  public:
    using Array = std::array<Value, Size>;

    Sm3dlPicaSharedArray() : mStorage(new Storage()) {}

    explicit Sm3dlPicaSharedArray(Array values)
        : mStorage(new Storage(std::move(values))) {}

    Sm3dlPicaSharedArray& operator=(Array values) {
        mStorage.reset(new Storage(std::move(values)));
        return *this;
    }

    [[nodiscard]] constexpr size_t size() const noexcept { return Size; }

    [[nodiscard]] const Value* data() const noexcept {
        return mStorage->Values.data();
    }

    [[nodiscard]] Value* data() {
        MakeMutable();
        return mStorage->Values.data();
    }

    [[nodiscard]] const Value& operator[](size_t index) const noexcept {
        return mStorage->Values[index];
    }

    [[nodiscard]] Value& operator[](size_t index) {
        MakeMutable();
        return mStorage->Values[index];
    }

    [[nodiscard]] const Array& Values() const noexcept {
        return mStorage->Values;
    }

    // Monotonic within the process and changed before every possible write.
    // It is an exact mutation identity, not a content hash.
    [[nodiscard]] uint64_t MutationIdentity() const noexcept {
        return mStorage->MutationIdentity;
    }

  private:
    struct Storage final {
        std::atomic<uint32_t> RefCount{1U};
        uint64_t MutationIdentity = NextMutationIdentity();
        Array Values{};

        Storage() = default;
        explicit Storage(Array values) : Values(std::move(values)) {}
    };

    static uint64_t NextMutationIdentity() noexcept {
        static std::atomic<uint64_t> next{1U};
        return next.fetch_add(1U, std::memory_order_relaxed);
    }

    void MakeMutable() {
        if (!mStorage.IsUnique()) {
            mStorage.reset(new Storage(mStorage->Values));
        } else {
            mStorage->MutationIdentity = NextMutationIdentity();
        }
    }

    Sm3dlPicaIntrusiveRefPtr<Storage, Sm3dlPicaDefaultDelete<Storage>> mStorage;
};

struct Sm3dlPicaHardwareRegisterWrite {
    uint32_t Offset = 0;
    uint32_t PhysicalAddress = 0;
    uint32_t Value = 0;
};

enum class Sm3dlGspCommandId : uint8_t {
    RequestDma = 0,
    SubmitCommandList = 1,
    MemoryFill = 2,
    DisplayTransfer = 3,
    TextureCopy = 4,
    CacheFlush = 5,
};

enum class Sm3dlPicaInterruptId : uint8_t {
    Psc0 = 0,
    Psc1 = 1,
    Pdc0 = 2,
    Pdc1 = 3,
    Ppf = 4,
    P3d = 5,
    Dma = 6,
};

// Composition ownership is supplied by the native runtime at command-list
// submission time. It is intentionally independent from shaders, textures,
// and render-target addresses so renderer extensions can respect the native
// scene/UI boundary without asset-specific classification.
enum class Sm3dlPicaCompositionDomain : uint8_t {
    Unknown = 0,
    Scene = 1,
    Ui = 2,
};

// Draw ordering inside the scene remains a native composition concern, not a
// material heuristic. Unknown is a first-class value for native paths whose
// ownership boundary has not been demonstrated yet.
enum class Sm3dlPicaCompositionLayer : uint8_t {
    Unknown = 0,
    OpaqueWorld = 1,
    TransparentWorld = 2,
    Atmosphere = 3,
    Ui = 4,
};

enum class Sm3dlPicaCompositionProvenance : uint8_t {
    Unknown = 0,
    NativeCmbDrawPass = 1,
    NativeControlFlow = 2,
    NativeUiLifecycle = 3,
};

struct Sm3dlPicaCompositionAttribution {
    Sm3dlPicaCompositionLayer Layer =
        Sm3dlPicaCompositionLayer::Unknown;
    Sm3dlPicaCompositionProvenance Provenance =
        Sm3dlPicaCompositionProvenance::Unknown;
    uint32_t SourcePc = 0;
    uint32_t NativeValue = 0;
    bool NativeProjectedShadow = false;
    bool NativeActorGeometry = false;
    uint64_t NativeActorIdentity = 0;
    // Renderer3ds::PicaCompositionAttribution::IsolatedLighting.
    bool IsolatedLighting = false;
    Fast::Renderer3ds::PicaTemporalIdentity TemporalIdentity;
    // Transient command destination, used ONLY to derive the source-relative
    // trigger offset. Cleared before publishing a draw packet.
    uint32_t TemporalPacketBeginAddress = 0;

    bool operator==(const Sm3dlPicaCompositionAttribution&) const = default;
};

// Absolute guest-memory byte range emitted by one demonstrated native pass.
// The end is exclusive. Ranges are attached to exactly one subsequent GSP
// command-list submission and never inferred from the resulting PICA state.
struct Sm3dlPicaCommandListCompositionSpan {
    uint32_t BeginAddress = 0;
    uint32_t EndAddress = 0;
    Sm3dlPicaCompositionAttribution Attribution;
    Fast::Renderer3ds::PicaNativeLightBinding LightBinding;
};

class Sm3dlPicaCommandListCompositionProvider {
  public:
    virtual ~Sm3dlPicaCommandListCompositionProvider() = default;
    virtual bool TakeCommandListCompositionSpans(
        uint32_t commandListAddress, uint32_t commandListSize,
        std::vector<Sm3dlPicaCommandListCompositionSpan>& spans,
        std::string* error = nullptr) = 0;
};

struct Sm3dlGspCommandPacket {
    uint32_t Control = 0;
    std::array<uint32_t, 7> Parameters{};
};

struct Sm3dlPicaDisplayTransfer {
    uint32_t InputAddress = 0;
    uint32_t OutputAddress = 0;
    uint32_t InputSize = 0;
    uint32_t OutputSize = 0;
    uint32_t Flags = 0;
    // Nonzero selects the raw TextureCopy operation of the same GSP engine.
    // InputSize/OutputSize then contain native width/gap pairs, not extents.
    uint32_t TextureCopyBytes = 0;
};

struct Sm3dlPicaMemoryFill {
    uint32_t StartAddress = 0;
    uint32_t EndAddress = 0;
    uint32_t Value = 0;
    uint16_t Control = 0;
};

struct Sm3dlPicaMemoryFillCommand {
    std::array<Sm3dlPicaMemoryFill, 2> Fills{};
};

struct Sm3dlPicaRegisterWrite {
    uint32_t CommandListAddress = 0;
    uint32_t CommandListOffsetWords = 0;
    uint16_t RegisterId = 0;
    uint8_t ParameterMask = 0;
    bool RegisterSupported = false;
    uint32_t Value = 0;
    uint32_t FinalValue = 0;
};

// Pooled bump-allocated copy-on-write paged array for per-draw PICA state
// (register file: 24 pages x 32 words = 128 B/page; float uniforms: 24 pages
// x 4 rows = 64 B/page).
//
// Each draw packet holds a 72-byte handle (base pointer, one shared_ptr to the
// backing slab, and 24 uint16_t slot indices). Slot 0 of every slab is
// permanently all-zero, so default-constructed handles point to a static zero
// page with zero allocations and branchless reads:
//   mBase[(mSlots[index >> PageShift] << PageShift) | (index & PageMask)].
//
// Pooled slabs (1024 pages each) are recycled through a thread-safe free list
// when their last draw packet is destroyed. Slots inside a pooled slab are
// written once before publication and never mutated afterward; mutating a page
// on a pooled handle allocates a new disjoint slot atomically via CAS.
template <typename Value, size_t Size, size_t PageSize>
class Sm3dlPicaPagedArray final {
  public:
    static_assert((Size % PageSize) == 0U);
    static_assert((PageSize & (PageSize - 1U)) == 0U);
    static_assert(std::is_trivially_copyable_v<Value>);

    static constexpr size_t ElementCount = Size;
    static constexpr size_t PageElements = PageSize;
    static constexpr size_t PageCount = Size / PageSize;
    static constexpr size_t PageShift = static_cast<size_t>(std::countr_zero(PageSize));
    static constexpr size_t PageMask = PageSize - 1U;
    static constexpr uint32_t PoolSlabCapacity = 1024U;
    static constexpr uint32_t PrivateSlabCapacity = static_cast<uint32_t>(PageCount + 1U);

    using Array = std::array<Value, Size>;
    using Page = std::array<Value, PageSize>;

  private:
    struct Slab {
        alignas(64) std::atomic<uint32_t> RefCount{1U};
        alignas(64) std::atomic<uint32_t> NextSlot{1U};
        alignas(64) Page* Pages = nullptr;
        uint64_t Id = 0;
        uint32_t Capacity = 0;
        bool Pooled = false;

        [[nodiscard]] uint32_t TryAllocateSlots(uint32_t count) noexcept {
            uint32_t current = NextSlot.load(std::memory_order_relaxed);
            while (current + count <= Capacity) {
                if (NextSlot.compare_exchange_weak(
                        current, current + count, std::memory_order_relaxed)) {
                    return current;
                }
            }
            return Capacity;
        }

        [[nodiscard]] uint32_t TryAllocateSlot() noexcept {
            return TryAllocateSlots(1U);
        }
    };

    static constexpr uint32_t Popcount24(uint32_t x) noexcept {
        return static_cast<uint32_t>(std::popcount(x));
    }

    static bool IsZeroPage(const Value* src) noexcept {
        static_assert(sizeof(Page) % sizeof(uint64_t) == 0U);
        constexpr size_t kWords = sizeof(Page) / sizeof(uint64_t);
        const auto* bytes = reinterpret_cast<const uint8_t*>(src);
        uint64_t acc0 = 0U;
        uint64_t acc1 = 0U;
        size_t i = 0U;
        for (; i + 1U < kWords; i += 2U) {
            uint64_t w0 = 0U;
            uint64_t w1 = 0U;
            std::memcpy(&w0, bytes + i * 8U, 8U);
            std::memcpy(&w1, bytes + (i + 1U) * 8U, 8U);
            acc0 |= w0;
            acc1 |= w1;
        }
        if (i < kWords) {
            uint64_t w0 = 0U;
            std::memcpy(&w0, bytes + i * 8U, 8U);
            acc0 |= w0;
        }
        return (acc0 | acc1) == 0U;
    }

    struct SlabPool;

    struct PooledSlab final : Slab {
        std::weak_ptr<SlabPool> Pool;
        alignas(64) Page Storage[PoolSlabCapacity];
        PooledSlab() {
            this->Capacity = PoolSlabCapacity;
            this->Pooled = true;
            this->Pages = Storage;
            std::memset(Storage[0].data(), 0, sizeof(Page));
        }
    };

    struct PrivateSlab final : Slab {
        alignas(64) Page Storage[PrivateSlabCapacity];
        PrivateSlab() {
            this->Capacity = PrivateSlabCapacity;
            this->Pooled = false;
            this->Pages = Storage;
            std::memset(Storage[0].data(), 0, sizeof(Page));
        }
    };

    struct SlabPool final {
        std::mutex Mutex;
        std::vector<std::unique_ptr<PooledSlab>> Free;
        static constexpr size_t kMaximumPooled = 16U;

        static std::shared_ptr<SlabPool> Instance() {
            static auto pool = std::make_shared<SlabPool>();
            return pool;
        }
    };

    struct SlabDestroyer final {
        void operator()(Slab* base) const noexcept {
            if (base->Pooled) {
                auto* pooled = static_cast<PooledSlab*>(base);
                if (auto livePool = pooled->Pool.lock()) {
                    std::lock_guard guard(livePool->Mutex);
                    if (livePool->Free.size() < SlabPool::kMaximumPooled) {
                        livePool->Free.emplace_back(pooled);
                        return;
                    }
                }
                delete pooled;
            } else {
                delete static_cast<PrivateSlab*>(base);
            }
        }
    };

    using SlabPtr = Sm3dlPicaIntrusiveRefPtr<Slab, SlabDestroyer>;

    static uint64_t NextSlabId() noexcept {
        static std::atomic<uint64_t> next{1U};
        return next.fetch_add(1U, std::memory_order_relaxed);
    }

    static SlabPtr AcquirePooledSlab() {
        auto pool = SlabPool::Instance();
        PooledSlab* raw = nullptr;
        {
            std::lock_guard guard(pool->Mutex);
            if (!pool->Free.empty()) {
                raw = pool->Free.back().release();
                pool->Free.pop_back();
            }
        }
        if (raw == nullptr) {
            raw = new PooledSlab();
            raw->Pool = pool;
        }
        raw->RefCount.store(1U, std::memory_order_relaxed);
        raw->Id = NextSlabId();
        raw->NextSlot.store(1U, std::memory_order_relaxed);
        return SlabPtr(raw);
    }

    static SlabPtr AcquirePrivateSlab() {
        return SlabPtr(new PrivateSlab());
    }

    inline static constexpr Page kZeroPage{};

  public:
    class const_iterator final {
      public:
        using value_type = Value;
        using difference_type = std::ptrdiff_t;
        using reference = const Value&;
        using pointer = const Value*;
        using iterator_category = std::forward_iterator_tag;

        const_iterator() = default;
        const_iterator(const Sm3dlPicaPagedArray* owner, size_t index) noexcept
            : mOwner(owner), mIndex(index) {}

        [[nodiscard]] const Value& operator*() const noexcept { return (*mOwner)[mIndex]; }
        const_iterator& operator++() noexcept {
            ++mIndex;
            return *this;
        }
        const_iterator operator++(int) noexcept {
            const_iterator copy = *this;
            ++mIndex;
            return copy;
        }
        [[nodiscard]] bool operator==(const const_iterator& other) const noexcept {
            return mIndex == other.mIndex && mOwner == other.mOwner;
        }

      private:
        const Sm3dlPicaPagedArray* mOwner = nullptr;
        size_t mIndex = 0;
    };

    // Read-transparent element proxy returned by non-const operator[].
    // Reading from a non-const draw packet never detaches or allocates a slab;
    // only mutating operations allocate a copy-on-write page.
    class MutableElement final {
      public:
        MutableElement(Sm3dlPicaPagedArray& owner, size_t index) noexcept
            : mOwner(owner), mIndex(index) {}

        operator const Value&() const noexcept {
            return std::as_const(mOwner)[mIndex];
        }

        const Value& operator=(const Value& value) {
            Value& slot = mOwner.MutablePage(mIndex >> PageShift)[mIndex & PageMask];
            slot = value;
            return slot;
        }

        const Value& operator=(const MutableElement& other) {
            return *this = static_cast<const Value&>(other);
        }

        const Value& operator|=(const Value& value)
            requires std::is_integral_v<Value> {
            Value& slot = mOwner.MutablePage(mIndex >> PageShift)[mIndex & PageMask];
            slot |= value;
            return slot;
        }

        const Value& operator&=(const Value& value)
            requires std::is_integral_v<Value> {
            Value& slot = mOwner.MutablePage(mIndex >> PageShift)[mIndex & PageMask];
            slot &= value;
            return slot;
        }

        const Value& operator^=(const Value& value)
            requires std::is_integral_v<Value> {
            Value& slot = mOwner.MutablePage(mIndex >> PageShift)[mIndex & PageMask];
            slot ^= value;
            return slot;
        }

        const Value& operator+=(const Value& value)
            requires std::is_integral_v<Value> {
            Value& slot = mOwner.MutablePage(mIndex >> PageShift)[mIndex & PageMask];
            slot += value;
            return slot;
        }

        const Value& operator-=(const Value& value)
            requires std::is_integral_v<Value> {
            Value& slot = mOwner.MutablePage(mIndex >> PageShift)[mIndex & PageMask];
            slot -= value;
            return slot;
        }

        class MutableComponent final {
          public:
            MutableComponent(Sm3dlPicaPagedArray& owner, size_t index, size_t sub) noexcept
                : mOwner(owner), mIndex(index), mSub(sub) {}

            operator float() const noexcept
                requires (!std::is_integral_v<Value>) {
                return std::as_const(mOwner)[mIndex][mSub];
            }

            float operator=(float value)
                requires (!std::is_integral_v<Value>) {
                float& slot =
                    mOwner.MutablePage(mIndex >> PageShift)[mIndex & PageMask][mSub];
                slot = value;
                return slot;
            }

            float operator=(const MutableComponent& other)
                requires (!std::is_integral_v<Value>) {
                return *this = static_cast<float>(other);
            }

            float operator*=(float value)
                requires (!std::is_integral_v<Value>) {
                float& slot =
                    mOwner.MutablePage(mIndex >> PageShift)[mIndex & PageMask][mSub];
                slot *= value;
                return slot;
            }

            float operator+=(float value)
                requires (!std::is_integral_v<Value>) {
                float& slot =
                    mOwner.MutablePage(mIndex >> PageShift)[mIndex & PageMask][mSub];
                slot += value;
                return slot;
            }

          private:
            Sm3dlPicaPagedArray& mOwner;
            size_t mIndex = 0;
            size_t mSub = 0;
        };

        [[nodiscard]] MutableComponent operator[](size_t sub) noexcept
            requires (!std::is_integral_v<Value>) {
            return {mOwner, mIndex, sub};
        }

        [[nodiscard]] const auto& operator[](size_t sub) const noexcept
            requires (!std::is_integral_v<Value>) {
            return std::as_const(mOwner)[mIndex][sub];
        }

        [[nodiscard]] const auto* data() const noexcept
            requires (!std::is_integral_v<Value>) {
            return std::as_const(mOwner)[mIndex].data();
        }

        [[nodiscard]] constexpr size_t size() const noexcept
            requires (!std::is_integral_v<Value>) {
            return std::tuple_size_v<Value>;
        }

        [[nodiscard]] friend bool operator==(const MutableElement& lhs,
                                             const Value& rhs) noexcept {
            return static_cast<const Value&>(lhs) == rhs;
        }
        [[nodiscard]] friend bool operator==(const Value& lhs,
                                             const MutableElement& rhs) noexcept {
            return lhs == static_cast<const Value&>(rhs);
        }
        [[nodiscard]] friend bool operator==(const MutableElement& lhs,
                                             const MutableElement& rhs) noexcept {
            return static_cast<const Value&>(lhs) == static_cast<const Value&>(rhs);
        }

      private:
        Sm3dlPicaPagedArray& mOwner;
        size_t mIndex = 0;
    };

    class Writer final {
      public:
        // Updates `target` in place to hold an immutable snapshot matching
        // `flat`, copying only the pages flagged in `dirtyMask` (cleared on
        // return) into the active pooled slab with one slot reservation per
        // draw. Reuses `target.mSlab` without refcount traffic when the active
        // slab did not roll over.
        void SnapshotInto(const Array& flat, uint32_t& dirtyMask,
                          Sm3dlPicaPagedArray& target) {
            if (mSlab == nullptr) {
                ResetToNewSlab(flat);
                dirtyMask = 0U;
            } else if (dirtyMask != 0U) {
                const uint32_t needed = Popcount24(dirtyMask);
                uint32_t slot = mSlab->TryAllocateSlots(needed);
                if (slot >= mSlab->Capacity) {
                    ResetToNewSlab(flat);
                } else {
                    uint32_t mask = dirtyMask;
                    Page* const pages = mSlab->Pages;
                    const Value* const flatData = flat.data();
                    while (mask != 0U) {
                        const size_t page =
                            static_cast<size_t>(std::countr_zero(mask));
                        mask &= mask - 1U;
                        std::memcpy(pages[slot].data(),
                                    flatData + (page << PageShift),
                                    sizeof(Page));
                        mSlots[page] = static_cast<uint16_t>(slot);
                        ++slot;
                    }
                    mPagesCopied += needed;
                }
                dirtyMask = 0U;
            }
            if (target.mSlab.get() != mSlab.get()) {
                target.mBase = mSlab->Pages[0].data();
                target.mSlab = mSlab;
            }
            target.mSlots = mSlots;
        }

        [[nodiscard]] Sm3dlPicaPagedArray Snapshot(const Array& flat,
                                                   uint32_t& dirtyMask) {
            Sm3dlPicaPagedArray out;
            SnapshotInto(flat, dirtyMask, out);
            return out;
        }

        void Invalidate() noexcept {
            mSlab.reset();
            mSlots.fill(0U);
        }

        [[nodiscard]] uint64_t BytesCopied() const noexcept {
            return mPagesCopied * sizeof(Page);
        }

        void ResetBytesCopied() noexcept { mPagesCopied = 0U; }

      private:
        void ResetToNewSlab(const Array& flat) {
            mSlab = AcquirePooledSlab();
            mSlots.fill(0U);
            uint32_t nextSlot = 1U;
            Page* const pages = mSlab->Pages;
            const Value* const flatData = flat.data();
            for (size_t page = 0; page < PageCount; ++page) {
                const Value* src = flatData + (page << PageShift);
                if (!IsZeroPage(src)) {
                    std::memcpy(pages[nextSlot].data(), src, sizeof(Page));
                    mSlots[page] = static_cast<uint16_t>(nextSlot);
                    ++nextSlot;
                }
            }
            mSlab->NextSlot.store(nextSlot, std::memory_order_relaxed);
            mPagesCopied += static_cast<uint64_t>(nextSlot - 1U);
        }

        SlabPtr mSlab;
        std::array<uint16_t, PageCount> mSlots{};
        uint64_t mPagesCopied = 0U;
    };

    Sm3dlPicaPagedArray() = default;

    Sm3dlPicaPagedArray(const Array& values) { *this = values; }

    Sm3dlPicaPagedArray& operator=(const Array& values) {
        SlabPtr slab;
        std::array<uint16_t, PageCount> slots{};
        for (size_t page = 0; page < PageCount; ++page) {
            const Value* src = values.data() + (page << PageShift);
            if (!IsZeroPage(src)) {
                if (slab == nullptr) {
                    slab = AcquirePrivateSlab();
                }
                const uint32_t slot = slab->NextSlot.fetch_add(1U, std::memory_order_relaxed);
                std::memcpy(slab->Pages[slot].data(), src, sizeof(Page));
                slots[page] = static_cast<uint16_t>(slot);
            }
        }
        if (slab == nullptr) {
            mBase = kZeroPage.data();
            mSlab.reset();
            mSlots.fill(0U);
        } else {
            mBase = slab->Pages[0].data();
            mSlab = std::move(slab);
            mSlots = slots;
        }
        return *this;
    }

    [[nodiscard]] constexpr size_t size() const noexcept { return Size; }
    [[nodiscard]] const_iterator begin() const noexcept { return {this, 0U}; }
    [[nodiscard]] const_iterator end() const noexcept { return {this, Size}; }

    [[nodiscard]] const Value& operator[](size_t index) const noexcept {
        return mBase[(size_t{mSlots[index >> PageShift]} << PageShift) |
                     (index & PageMask)];
    }

    [[nodiscard]] MutableElement operator[](size_t index) noexcept {
        return {*this, index};
    }

    [[nodiscard]] const Value& back() const noexcept { return (*this)[Size - 1U]; }
    [[nodiscard]] MutableElement back() noexcept { return {*this, Size - 1U}; }

    [[nodiscard]] const Value* PageData(size_t page) const noexcept {
        return mBase + (size_t{mSlots[page]} << PageShift);
    }

    [[nodiscard]] std::span<const Value, PageSize> PageSpan(size_t page) const noexcept {
        return std::span<const Value, PageSize>(PageData(page), PageSize);
    }

    [[nodiscard]] uint16_t PageSlot(size_t page) const noexcept { return mSlots[page]; }

    [[nodiscard]] uint64_t ImmutableSlabId() const noexcept {
        return (mSlab != nullptr && mSlab->Pooled) ? mSlab->Id : 0U;
    }

    [[nodiscard]] uint64_t PageIdentity(size_t page) const noexcept {
        const uint16_t slot = mSlots[page];
        if (slot == 0U) return 0U;
        return (mSlab != nullptr && mSlab->Pooled)
                   ? ((mSlab->Id << 16U) | uint64_t{slot})
                   : Fast::Renderer3ds::PicaPagedRegisterView::UncacheablePageIdentity;
    }

    // Reuses an already-allocated slot from the same immutable pooled slab
    // (for example, the submission queue's widescreen c87 row scale cache).
    void SetSameSlabSlot(size_t page, uint16_t slot) noexcept { mSlots[page] = slot; }

    [[nodiscard]] Page& MutablePage(size_t page) {
        if (mSlab != nullptr && !mSlab->Pooled && mSlab.IsUnique()) {
            uint16_t slot = mSlots[page];
            if (slot == 0U) {
                slot = static_cast<uint16_t>(
                    mSlab->NextSlot.fetch_add(1U, std::memory_order_relaxed));
                std::memset(mSlab->Pages[slot].data(), 0, sizeof(Page));
                mSlots[page] = slot;
            }
            return mSlab->Pages[slot];
        }
        if (mSlab != nullptr && mSlab->Pooled) {
            const uint32_t slot = mSlab->TryAllocateSlot();
            if (slot < mSlab->Capacity) {
                std::memcpy(mSlab->Pages[slot].data(), PageData(page), sizeof(Page));
                mSlots[page] = static_cast<uint16_t>(slot);
                return mSlab->Pages[slot];
            }
        }
        // Detach into a fresh private slab so subsequent writes are in-place.
        SlabPtr fresh = AcquirePrivateSlab();
        std::array<uint16_t, PageCount> newSlots{};
        for (size_t p = 0; p < PageCount; ++p) {
            if (mSlots[p] != 0U) {
                const uint32_t s = fresh->NextSlot.fetch_add(1U, std::memory_order_relaxed);
                std::memcpy(fresh->Pages[s].data(), PageData(p), sizeof(Page));
                newSlots[p] = static_cast<uint16_t>(s);
            }
        }
        if (newSlots[page] == 0U) {
            const uint32_t s = fresh->NextSlot.fetch_add(1U, std::memory_order_relaxed);
            std::memset(fresh->Pages[s].data(), 0, sizeof(Page));
            newSlots[page] = static_cast<uint16_t>(s);
        }
        mBase = fresh->Pages[0].data();
        mSlab = std::move(fresh);
        mSlots = newSlots;
        return mSlab->Pages[mSlots[page]];
    }

    void CopyTo(Array& out) const noexcept {
        const Value* const base = mBase;
        const uint16_t* const slots = mSlots.data();
        Value* const dst = out.data();
        for (size_t page = 0; page < PageCount; ++page) {
            std::memcpy(dst + (page << PageShift),
                        base + (size_t{slots[page]} << PageShift),
                        sizeof(Page));
        }
    }

    // Copies all pages into `out` and records the bitmask of non-zero pages
    // (slot != 0) in `nonZeroPageMask`. When `prevMaskValid` is true, pages
    // whose slot is 0 in both source and `out` skip memset without dirtying
    // `out`'s cache lines.
    void CopyToTrackingZeroPages(Array& out, uint32_t& nonZeroPageMask,
                                 bool prevMaskValid) const noexcept
        requires(PageCount <= 32U) {
        const Value* const base = mBase;
        const uint16_t* const slots = mSlots.data();
        Value* const dst = out.data();
        const uint32_t clearMask = prevMaskValid ? nonZeroPageMask : ~0U;
        uint32_t newMask = 0U;
        for (size_t page = 0; page < PageCount; ++page) {
            const uint16_t slot = slots[page];
            const uint32_t bit = uint32_t{1U} << page;
            if (slot != 0U) {
                newMask |= bit;
                std::memcpy(dst + (page << PageShift),
                            base + (size_t{slot} << PageShift),
                            sizeof(Page));
            } else if ((clearMask & bit) != 0U) {
                std::memset(dst + (page << PageShift), 0, sizeof(Page));
            }
        }
        nonZeroPageMask = newMask;
    }

    [[nodiscard]] uint32_t NonZeroPageMask() const noexcept
        requires(PageCount <= 32U) {
        const uint16_t* const slots = mSlots.data();
        uint32_t mask = 0U;
        for (size_t page = 0; page < PageCount; ++page) {
            if (slots[page] != 0U) {
                mask |= uint32_t{1U} << page;
            }
        }
        return mask;
    }

    [[nodiscard]] Array ToArray() const noexcept {
        Array out;
        CopyTo(out);
        return out;
    }

    [[nodiscard]] bool BitEquals(const Sm3dlPicaPagedArray& other) const noexcept {
        for (size_t page = 0; page < PageCount; ++page) {
            const Value* a = PageData(page);
            const Value* b = other.PageData(page);
            if (a != b && std::memcmp(a, b, sizeof(Page)) != 0) {
                return false;
            }
        }
        return true;
    }

    [[nodiscard]] bool operator==(const Sm3dlPicaPagedArray& other) const noexcept {
        for (size_t page = 0; page < PageCount; ++page) {
            const Value* a = PageData(page);
            const Value* b = other.PageData(page);
            if constexpr (std::is_integral_v<Value>) {
                if (a == b) continue;
                if (std::memcmp(a, b, sizeof(Page)) != 0) return false;
            } else {
                for (size_t i = 0; i < PageSize; ++i) {
                    if (!(a[i] == b[i])) return false;
                }
            }
        }
        return true;
    }

    [[nodiscard]] bool operator==(const Array& other) const noexcept {
        for (size_t page = 0; page < PageCount; ++page) {
            const Value* a = PageData(page);
            const Value* b = other.data() + (page << PageShift);
            if constexpr (std::is_integral_v<Value>) {
                if (std::memcmp(a, b, sizeof(Page)) != 0) return false;
            } else {
                for (size_t i = 0; i < PageSize; ++i) {
                    if (!(a[i] == b[i])) return false;
                }
            }
        }
        return true;
    }

    [[nodiscard]] friend bool operator==(const Array& lhs,
                                         const Sm3dlPicaPagedArray& rhs) noexcept {
        return rhs == lhs;
    }

    operator Fast::Renderer3ds::PicaPagedRegisterView() const noexcept
        requires(std::is_same_v<Value, uint32_t> && Size == 0x300U && PageSize == 32U) {
        return {mBase, mSlots.data(), ImmutableSlabId()};
    }

  private:
    const Value* mBase = kZeroPage.data();
    SlabPtr mSlab;
    std::array<uint16_t, PageCount> mSlots{};
};

using Sm3dlPicaRegisterFile = Sm3dlPicaPagedArray<uint32_t, 0x300, 32>;
using Sm3dlPicaFloatUniformTable =
    Sm3dlPicaPagedArray<std::array<float, 4>, 96, 4>;

struct Sm3dlPicaShaderState {
    static constexpr size_t MaximumProgramWords = 4096;
    static constexpr size_t MaximumSwizzleWords = 4096;
    static constexpr size_t FloatUniformCount = 96;

    Sm3dlPicaSharedArray<uint32_t, MaximumProgramWords> Program;
    Sm3dlPicaSharedArray<uint32_t, MaximumSwizzleWords> Swizzles;
    Sm3dlPicaFloatUniformTable FloatUniforms;
    std::array<std::array<uint8_t, 4>, 4> IntegerUniforms{};
    std::array<bool, 16> BooleanUniforms{};
    size_t ProgramWordCount = 0;
    size_t SwizzleWordCount = 0;
};

// Copy-on-write fixed-size array whose default state is a shared all-zero
// table represented by nullptr (no allocation, memset or refcount traffic
// while untouched).
template <typename Value, size_t Size>
class Sm3dlPicaZeroDefaultArray final {
  public:
    using Array = std::array<Value, Size>;
    static_assert(std::is_trivially_copyable_v<Array>);

    Sm3dlPicaZeroDefaultArray() = default;

    Sm3dlPicaZeroDefaultArray(const Array& values) {
        *this = values;
    }

    Sm3dlPicaZeroDefaultArray& operator=(const Array& values) {
        if (std::memcmp(&values, &kZero, sizeof(Array)) == 0) {
            if (mStorage != nullptr) {
                mStorage.reset();
            }
        } else if (mStorage == nullptr || !mStorage.IsUnique()) {
            mStorage.reset(new Storage(values));
        } else {
            mStorage->CleanFinite = false;
            mStorage->MutationIdentity = NextMutationIdentity();
            mStorage->Values = values;
        }
        return *this;
    }

    void ResetToZero() noexcept {
        if (mStorage != nullptr) {
            mStorage.reset();
        }
    }
    [[nodiscard]] bool IsZero() const noexcept { return mStorage == nullptr; }
    [[nodiscard]] bool SameStorage(
        const Sm3dlPicaZeroDefaultArray& other) const noexcept {
        return mStorage == other.mStorage;
    }
    // Marks the current unique backing array as free of NaN and -0.0f so
    // callers sharing Storage can short-circuit float equality/interpolation.
    // Automatically cleared before any subsequent Mutable() write.
    void MarkCleanFinite() noexcept {
        if (mStorage != nullptr && mStorage.IsUnique()) {
            mStorage->CleanFinite = true;
        }
    }
    [[nodiscard]] bool IsCleanFinite() const noexcept {
        return mStorage == nullptr || mStorage->CleanFinite;
    }
    // 0 when untouched/zero; otherwise a monotonic process-wide identity
    // bumped before every mutable access.
    [[nodiscard]] uint64_t MutationIdentity() const noexcept {
        return mStorage != nullptr ? mStorage->MutationIdentity : 0U;
    }
    [[nodiscard]] static constexpr const Array& ZeroArray() noexcept {
        return kZero;
    }
    [[nodiscard]] constexpr size_t size() const noexcept { return Size; }

    [[nodiscard]] const Array& Values() const noexcept {
        return mStorage != nullptr ? mStorage->Values : kZero;
    }

    operator const Array&() const noexcept { return Values(); }

    [[nodiscard]] Array& Mutable() {
        if (mStorage == nullptr) {
            mStorage.reset(new Storage());
        } else if (!mStorage.IsUnique()) {
            mStorage.reset(new Storage(mStorage->Values));
        } else {
            mStorage->CleanFinite = false;
            mStorage->MutationIdentity = NextMutationIdentity();
        }
        return mStorage->Values;
    }

    [[nodiscard]] const Value* data() const noexcept { return Values().data(); }
    [[nodiscard]] Value* data() { return Mutable().data(); }
    [[nodiscard]] auto begin() const noexcept { return Values().begin(); }
    [[nodiscard]] auto end() const noexcept { return Values().end(); }
    [[nodiscard]] auto begin() { return Mutable().begin(); }
    [[nodiscard]] auto end() { return Mutable().end(); }

    [[nodiscard]] const Value& operator[](size_t index) const noexcept {
        return Values()[index];
    }

    [[nodiscard]] Value& operator[](size_t index) {
        return Mutable()[index];
    }

    [[nodiscard]] bool operator==(
        const Sm3dlPicaZeroDefaultArray& other) const noexcept {
        if (mStorage == nullptr && other.mStorage == nullptr) {
            return true;
        }
        if constexpr (std::is_integral_v<Value>) {
            if (mStorage == other.mStorage) {
                return true;
            }
        }
        return Values() == other.Values();
    }

    [[nodiscard]] bool operator==(const Array& other) const noexcept {
        return Values() == other;
    }

    [[nodiscard]] friend bool operator==(
        const Array& lhs, const Sm3dlPicaZeroDefaultArray& rhs) noexcept {
        return lhs == rhs.Values();
    }

  private:
    struct Storage final {
        std::atomic<uint32_t> RefCount{1U};
        bool CleanFinite = false;
        uint64_t MutationIdentity = NextMutationIdentity();
        Array Values{};

        Storage() = default;
        explicit Storage(const Array& values) : Values(values) {}
    };

    static uint64_t NextMutationIdentity() noexcept {
        static std::atomic<uint64_t> next{1U};
        return next.fetch_add(1U, std::memory_order_relaxed);
    }

    inline static constexpr Array kZero{};
    Sm3dlPicaIntrusiveRefPtr<Storage, Sm3dlPicaDefaultDelete<Storage>> mStorage;
};

using Sm3dlPicaFogLutState = Sm3dlPicaZeroDefaultArray<uint32_t, 128>;
using Sm3dlPicaDefaultAttributesState =
    Sm3dlPicaZeroDefaultArray<std::array<float, 4>, 16>;

// Copy-on-write light binding whose default state is nullptr: avoids zeroing
// 312 B on every draw packet and makes IsDefault() O(1) on the plan worker.
class Sm3dlPicaSharedLightBinding final {
  public:
    Sm3dlPicaSharedLightBinding() = default;

    Sm3dlPicaSharedLightBinding(
        const Fast::Renderer3ds::PicaNativeLightBinding& value) {
        *this = value;
    }

    Sm3dlPicaSharedLightBinding& operator=(
        const Fast::Renderer3ds::PicaNativeLightBinding& value) {
        if (value.IsDefault()) {
            Reset();
        } else if (mStorage != nullptr && mStorage.IsUnique()) {
            mStorage->Value = value;
            mStorage->KnownNonDefault = true;
        } else {
            mStorage.reset(new Storage(value, true));
        }
        return *this;
    }

    void Reset() noexcept {
        if (mStorage != nullptr) [[unlikely]] {
            mStorage.reset();
        }
    }
    [[nodiscard]] bool HasValue() const noexcept { return mStorage != nullptr; }

    [[nodiscard]] bool IsDefault() const noexcept {
        if (mStorage == nullptr) {
            return true;
        }
        if (mStorage->KnownNonDefault) {
            return false;
        }
        return mStorage->Value.IsDefault();
    }

    [[nodiscard]] const Fast::Renderer3ds::PicaNativeLightBinding& Value()
        const noexcept {
        return mStorage != nullptr ? mStorage->Value : DefaultValue();
    }

    operator const Fast::Renderer3ds::PicaNativeLightBinding&() const noexcept {
        return Value();
    }

    [[nodiscard]] Fast::Renderer3ds::PicaNativeLightBinding& Mutable() {
        if (mStorage == nullptr) {
            mStorage.reset(new Storage());
        } else if (!mStorage.IsUnique()) {
            mStorage.reset(new Storage(mStorage->Value, false));
        } else {
            mStorage->KnownNonDefault = false;
        }
        return mStorage->Value;
    }

    [[nodiscard]] Fast::Renderer3ds::PicaNativeLightBinding TakeOrCopy() {
        if (mStorage == nullptr) {
            return {};
        }
        if (mStorage.IsUnique()) {
            auto out = std::move(mStorage->Value);
            mStorage.reset();
            return out;
        }
        return mStorage->Value;
    }

    [[nodiscard]] bool operator==(
        const Sm3dlPicaSharedLightBinding& other) const noexcept {
        if (mStorage == other.mStorage) {
            return true;
        }
        if (IsDefault() && other.IsDefault()) {
            return true;
        }
        return Value() == other.Value();
    }

    [[nodiscard]] bool operator==(
        const Fast::Renderer3ds::PicaNativeLightBinding& other) const noexcept {
        if (mStorage == nullptr) {
            return other.IsDefault();
        }
        return mStorage->Value == other;
    }

    [[nodiscard]] friend bool operator==(
        const Fast::Renderer3ds::PicaNativeLightBinding& lhs,
        const Sm3dlPicaSharedLightBinding& rhs) noexcept {
        return rhs == lhs;
    }

  private:
    struct Storage final {
        std::atomic<uint32_t> RefCount{1U};
        bool KnownNonDefault = false;
        Fast::Renderer3ds::PicaNativeLightBinding Value;

        Storage() = default;
        Storage(const Fast::Renderer3ds::PicaNativeLightBinding& value,
                bool knownNonDefault)
            : KnownNonDefault(knownNonDefault), Value(value) {}
    };

    static const Fast::Renderer3ds::PicaNativeLightBinding&
    DefaultValue() noexcept {
        static const Fast::Renderer3ds::PicaNativeLightBinding kDefault{};
        return kDefault;
    }

    Sm3dlPicaIntrusiveRefPtr<Storage, Sm3dlPicaDefaultDelete<Storage>> mStorage;
};

// Copy-on-write box for an independent (non-mirrored) geometry shader state.
class Sm3dlPicaSharedShaderState final {
  public:
    Sm3dlPicaSharedShaderState() = default;
    explicit Sm3dlPicaSharedShaderState(const Sm3dlPicaShaderState& value)
        : mStorage(new Storage(value)) {}

    void Reset() noexcept { mStorage.reset(); }
    [[nodiscard]] bool HasValue() const noexcept { return mStorage != nullptr; }

    [[nodiscard]] const Sm3dlPicaShaderState& Value() const noexcept {
        return mStorage != nullptr ? mStorage->Value : DefaultValue();
    }

    [[nodiscard]] Sm3dlPicaShaderState& Mutable(
        const Sm3dlPicaShaderState& seed) {
        if (mStorage == nullptr) {
            mStorage.reset(new Storage(seed));
        } else if (!mStorage.IsUnique()) {
            mStorage.reset(new Storage(mStorage->Value));
        }
        return mStorage->Value;
    }

    [[nodiscard]] static const Sm3dlPicaShaderState& DefaultValue() noexcept {
        static const Sm3dlPicaShaderState kDefault{};
        return kDefault;
    }

  private:
    struct Storage final {
        std::atomic<uint32_t> RefCount{1U};
        Sm3dlPicaShaderState Value;

        Storage() = default;
        explicit Storage(const Sm3dlPicaShaderState& value) : Value(value) {}
    };

    Sm3dlPicaIntrusiveRefPtr<Storage, Sm3dlPicaDefaultDelete<Storage>> mStorage;
};

struct Sm3dlPicaProcTexLutState {
    Sm3dlPicaZeroDefaultArray<uint32_t, 128> Noise;
    Sm3dlPicaZeroDefaultArray<uint32_t, 128> ColorMap;
    Sm3dlPicaZeroDefaultArray<uint32_t, 128> AlphaMap;
    Sm3dlPicaZeroDefaultArray<uint32_t, 256> Color;
    Sm3dlPicaZeroDefaultArray<uint32_t, 256> ColorDifference;

    [[nodiscard]] bool IsAllZero() const noexcept {
        return Noise.IsZero() && ColorMap.IsZero() && AlphaMap.IsZero() &&
               Color.IsZero() && ColorDifference.IsZero();
    }
};

struct Sm3dlPicaLightingLutState {
    static constexpr size_t TableCount = 24U;
    static constexpr size_t EntryCount = 256U;
    static constexpr size_t PackedEntryCount = TableCount * EntryCount;

    std::array<uint32_t, PackedEntryCount> PackedEntries{};
    uint64_t ContentHash = 0;
    bool ContentHashAvailable = false;

    [[nodiscard]] uint32_t& Entry(size_t table, size_t index) {
        return PackedEntries[table * EntryCount + index];
    }

    [[nodiscard]] const uint32_t& Entry(size_t table, size_t index) const {
        return PackedEntries[table * EntryCount + index];
    }
};

[[nodiscard]] uint64_t ComputeSm3dlPicaLightingLutContentHash(
    const Sm3dlPicaLightingLutState& state);

// The frontend state a draw packet is made of, by reference: a sink that
// keeps packets constructs one directly where it stores it.
struct Sm3dlPicaDrawPacketSource {
    uint32_t CommandListAddress = 0;
    uint32_t CommandListOffsetWords = 0;
    Sm3dlPicaCompositionDomain CompositionDomain =
        Sm3dlPicaCompositionDomain::Unknown;
    Sm3dlPicaCompositionAttribution Composition;
    // nullptr: the packet keeps its default light binding.
    const Fast::Renderer3ds::PicaNativeLightBinding* LightBinding = nullptr;
    // Optional pre-wrapped COW light binding shared across draws in a span.
    const Sm3dlPicaSharedLightBinding* SharedLightBinding = nullptr;
    bool Indexed = false;
    // Flat register file (owned by the frontend during SubmitDrawPacketSource)
    // for zero-copy composer reads; optional when PagedRegisters is set.
    const std::array<uint32_t, 0x300>* Registers = nullptr;
    // Pre-snapped paged register file (copied into the queued packet in 72 B).
    const Sm3dlPicaRegisterFile* PagedRegisters = nullptr;
    const Sm3dlPicaShaderState* VertexShader = nullptr;
    // Optional flat vertex float uniforms for zero-copy composer reads.
    const std::array<std::array<float, 4>, 96>* VertexFloatUniforms = nullptr;
    // When equal to VertexShader (or nullptr), the packet records mirrored
    // geometry shader state without copying 128 B or touching refcounts.
    const Sm3dlPicaShaderState* GeometryShader = nullptr;
    const Sm3dlPicaFogLutState* FogLut = nullptr;
    const Sm3dlPicaProcTexLutState* ProcTexLuts = nullptr;
    std::shared_ptr<const Sm3dlPicaLightingLutState> LightingLuts;
    // Optional non-owning reference to the frontend's shared LightingLuts slot,
    // avoiding a redundant refcount inc/dec pair per draw trigger.
    const std::shared_ptr<Sm3dlPicaLightingLutState>* LightingLutsRef = nullptr;
    const std::array<std::array<float, 4>, 16>* DefaultAttributes = nullptr;
    // Optional pre-snapped COW default attributes (8 B copy when unchanged).
    const Sm3dlPicaDefaultAttributesState* DefaultAttributesSnapshot = nullptr;
};

// Lightweight pre-snapshot draw view passed to SubmitLazyDrawPacketSource so a
// filtering sink (e.g. widescreen / single-screen composer) can measure and
// drop draws before the frontend snapshots dirty float uniform pages, hashes
// lighting LUTs, snapshots default attributes, or resolves composition spans.
struct Sm3dlPicaLazyDrawSource {
    bool Indexed = false;
    const std::array<uint32_t, 0x300>* Registers = nullptr;
    const Sm3dlPicaRegisterFile* PagedRegisters = nullptr;
    const Sm3dlPicaShaderState* VertexShader = nullptr;
    const std::array<std::array<float, 4>, 96>* VertexFloatUniforms = nullptr;
    const std::array<std::array<float, 4>, 16>* DefaultAttributes = nullptr;
    const Sm3dlPicaDrawPacketSource& (*Materialize)(void* context) = nullptr;
    void* Context = nullptr;

    [[nodiscard]] const Sm3dlPicaDrawPacketSource& MaterializeSource() const {
        return Materialize(Context);
    }
};

struct Sm3dlPicaDrawPacket {
    Sm3dlPicaDrawPacket() = default;

    explicit Sm3dlPicaDrawPacket(const Sm3dlPicaDrawPacketSource& source)
        : CommandListAddress(source.CommandListAddress),
          CommandListOffsetWords(source.CommandListOffsetWords),
          CompositionDomain(source.CompositionDomain),
          Indexed(source.Indexed),
          mGeometryShaderMirrorsVertex(
              source.GeometryShader == nullptr ||
              source.GeometryShader == source.VertexShader),
          Composition(source.Composition),
          Registers(source.PagedRegisters != nullptr
                        ? *source.PagedRegisters
                        : Sm3dlPicaRegisterFile(*source.Registers)),
          VertexShader(*source.VertexShader),
          FogLut(*source.FogLut),
          ProcTexLuts(*source.ProcTexLuts),
          LightingLuts(source.LightingLutsRef != nullptr
                           ? *source.LightingLutsRef
                           : source.LightingLuts),
          DefaultAttributes(
              source.DefaultAttributesSnapshot != nullptr
                  ? *source.DefaultAttributesSnapshot
                  : (source.DefaultAttributes != nullptr
                         ? Sm3dlPicaDefaultAttributesState(
                               *source.DefaultAttributes)
                         : Sm3dlPicaDefaultAttributesState{})) {
        if (source.SharedLightBinding != nullptr) {
            LightBinding = *source.SharedLightBinding;
        } else if (source.LightBinding != nullptr) [[unlikely]] {
            LightBinding = *source.LightBinding;
        }
        if (!mGeometryShaderMirrorsVertex) [[unlikely]] {
            mCustomGeometryShader =
                Sm3dlPicaSharedShaderState(*source.GeometryShader);
        }
    }

    Sm3dlPicaDrawPacket(
        uint32_t commandListAddress, uint32_t commandListOffsetWords,
        Sm3dlPicaCompositionDomain compositionDomain,
        Sm3dlPicaCompositionAttribution composition, bool indexed,
        const Sm3dlPicaRegisterFile& registers,
        const Sm3dlPicaShaderState& vertexShader,
        const Sm3dlPicaShaderState& geometryShader,
        const Sm3dlPicaFogLutState& fogLut,
        const Sm3dlPicaProcTexLutState& procTexLuts,
        std::shared_ptr<const Sm3dlPicaLightingLutState> lightingLuts,
        const Sm3dlPicaDefaultAttributesState& defaultAttributes)
        : CommandListAddress(commandListAddress),
          CommandListOffsetWords(commandListOffsetWords),
          CompositionDomain(compositionDomain),
          Indexed(indexed),
          mGeometryShaderMirrorsVertex(&geometryShader == &vertexShader),
          Composition(composition),
          Registers(registers),
          VertexShader(vertexShader),
          FogLut(fogLut),
          ProcTexLuts(procTexLuts),
          LightingLuts(std::move(lightingLuts)),
          DefaultAttributes(defaultAttributes) {
        if (!mGeometryShaderMirrorsVertex) {
            mCustomGeometryShader = Sm3dlPicaSharedShaderState(geometryShader);
        }
    }

    Sm3dlPicaDrawPacket(
        uint32_t commandListAddress, uint32_t commandListOffsetWords,
        Sm3dlPicaCompositionDomain compositionDomain,
        Sm3dlPicaCompositionAttribution composition, bool indexed,
        const std::array<uint32_t, 0x300>& registers,
        const Sm3dlPicaShaderState& vertexShader,
        const Sm3dlPicaShaderState& geometryShader,
        const Sm3dlPicaFogLutState& fogLut,
        const Sm3dlPicaProcTexLutState& procTexLuts,
        std::shared_ptr<const Sm3dlPicaLightingLutState> lightingLuts,
        const Sm3dlPicaDefaultAttributesState& defaultAttributes)
        : CommandListAddress(commandListAddress),
          CommandListOffsetWords(commandListOffsetWords),
          CompositionDomain(compositionDomain),
          Indexed(indexed),
          mGeometryShaderMirrorsVertex(&geometryShader == &vertexShader),
          Composition(composition),
          Registers(registers),
          VertexShader(vertexShader),
          FogLut(fogLut),
          ProcTexLuts(procTexLuts),
          LightingLuts(std::move(lightingLuts)),
          DefaultAttributes(defaultAttributes) {
        if (!mGeometryShaderMirrorsVertex) {
            mCustomGeometryShader = Sm3dlPicaSharedShaderState(geometryShader);
        }
    }

    [[nodiscard]] bool GeometryShaderMirrorsVertex() const noexcept {
        return mGeometryShaderMirrorsVertex &&
               !mCustomGeometryShader.HasValue();
    }

    [[nodiscard]] const Sm3dlPicaShaderState& GeometryShaderView()
        const noexcept {
        if (mCustomGeometryShader.HasValue()) {
            return mCustomGeometryShader.Value();
        }
        return mGeometryShaderMirrorsVertex
                   ? VertexShader
                   : Sm3dlPicaSharedShaderState::DefaultValue();
    }

    [[nodiscard]] Sm3dlPicaShaderState& MutableGeometryShader() {
        const Sm3dlPicaShaderState& seed =
            mGeometryShaderMirrorsVertex
                ? VertexShader
                : Sm3dlPicaSharedShaderState::DefaultValue();
        mGeometryShaderMirrorsVertex = false;
        return mCustomGeometryShader.Mutable(seed);
    }

    void SetGeometryShader(const Sm3dlPicaShaderState& shader) {
        if (&shader == &VertexShader) {
            mCustomGeometryShader.Reset();
            mGeometryShaderMirrorsVertex = true;
            return;
        }
        mGeometryShaderMirrorsVertex = false;
        mCustomGeometryShader = Sm3dlPicaSharedShaderState(shader);
    }

    uint32_t CommandListAddress = 0;
    uint32_t CommandListOffsetWords = 0;
    Sm3dlPicaCompositionDomain CompositionDomain =
        Sm3dlPicaCompositionDomain::Unknown;
    bool Indexed = false;
    bool mGeometryShaderMirrorsVertex = false;
    Sm3dlPicaCompositionAttribution Composition;
    Sm3dlPicaSharedLightBinding LightBinding;
    Sm3dlPicaRegisterFile Registers;
    Sm3dlPicaShaderState VertexShader;
    Sm3dlPicaSharedShaderState mCustomGeometryShader;
    Sm3dlPicaFogLutState FogLut;
    Sm3dlPicaProcTexLutState ProcTexLuts;
    std::shared_ptr<const Sm3dlPicaLightingLutState> LightingLuts;
    Sm3dlPicaDefaultAttributesState DefaultAttributes;
};

class Sm3dlPicaPacketSink {
  public:
    virtual ~Sm3dlPicaPacketSink() = default;
    virtual bool SubmitHardwareRegisterWrite(
        const Sm3dlPicaHardwareRegisterWrite& write,
        std::string* error = nullptr) = 0;
    virtual bool SubmitDrawPacket(const Sm3dlPicaDrawPacket& packet,
                                  std::string* error = nullptr) = 0;
    // The same draw from the frontend state itself; a sink that stores
    // packets may construct it in place (one copy less per draw).
    virtual bool SubmitDrawPacketSource(const Sm3dlPicaDrawPacketSource& source,
                                        std::string* error = nullptr) {
        const Sm3dlPicaDrawPacket packet(source);
        return SubmitDrawPacket(packet, error);
    }
    // Same draw before vertex/geometry float uniform page snapshotting,
    // lighting LUT hashing, default attribute snapshotting, and composition
    // span lookup. Sinks that drop draws can return true without calling
    // lazy.MaterializeSource().
    virtual bool SubmitLazyDrawPacketSource(const Sm3dlPicaLazyDrawSource& lazy,
                                            std::string* error = nullptr) {
        return SubmitDrawPacketSource(lazy.MaterializeSource(), error);
    }
    virtual bool QueuesInterruptsAfterGpuWork() const noexcept {
        return false;
    }
    virtual bool SubmitInterruptAfterGpuWork(
        Sm3dlPicaInterruptId interrupt, std::string* error = nullptr) {
        (void)interrupt;
        (void)error;
        return true;
    }
    virtual bool SubmitDisplayTransfer(
        const Sm3dlPicaDisplayTransfer&, bool* deferredToGpu,
        std::string* error = nullptr,
        bool* cpuCopySuppressed = nullptr) {
        if (deferredToGpu != nullptr) {
            *deferredToGpu = false;
        }
        if (cpuCopySuppressed != nullptr) {
            *cpuCopySuppressed = false;
        }
        (void)error;
        return true;
    }
    virtual bool SubmitMemoryFill(
        const Sm3dlPicaMemoryFillCommand&, bool* deferredToGpu,
        std::string* error = nullptr) {
        if (deferredToGpu != nullptr) {
            *deferredToGpu = false;
        }
        (void)error;
        return true;
    }
    // Optional fast check before SubmitDrawTriggerFast snapshots register/uniform
    // pages and hashes lighting LUTs. Returning true drops the draw immediately
    // with zero page-slab or LUT work.
    virtual bool ShouldDropDrawEarly(
        const std::array<uint32_t, 0x300>& registers) noexcept {
        (void)registers;
        return false;
    }
    // Optional scope around a single SubmitCommandList execution so a sink can
    // coalesce per-target bookkeeping across consecutive draws in one list.
    virtual void BeginCommandListBatch() {}
    virtual void EndCommandListBatch() {}
    // Marks the next raw-copy transfer as already having its guest destination
    // ranges observed on the guest thread (so an async GX worker need not
    // mutate guest memory write-observation tables).
    virtual void SetNextRawCopyPreObserved(bool preObserved) noexcept {
        (void)preObserved;
    }
};

// Reads a PICA command buffer by its PHYSICAL address (CMDBUF_ADDRn * 8) for
// CMDBUF_JUMP0/1: returns the words and the guest address where the buffer is
// mapped (attribution of the writes). False = unmapped range.
using Sm3dlPicaCommandBufferReader = std::function<bool(
    uint32_t physicalAddress, uint32_t byteSize, std::vector<uint32_t>& words,
    uint32_t& guestAddress)>;

using Sm3dlPicaCommandBufferViewReader = std::function<bool(
    uint32_t physicalAddress, uint32_t byteSize,
    std::span<const uint32_t>& words, uint32_t& guestAddress)>;

class Sm3dlNativePicaFrontend {
  public:
    explicit Sm3dlNativePicaFrontend(
        Sm3dlPicaPacketSink* packetSink = nullptr);
    void SetPacketSink(Sm3dlPicaPacketSink* packetSink);
    void SetNextRawCopyPreObserved(bool preObserved) noexcept {
        if (mPacketSink != nullptr) {
            mPacketSink->SetNextRawCopyPreObserved(preObserved);
        }
    }
    void SetDiagnosticHistoryEnabled(bool enabled);
    [[nodiscard]] bool DiagnosticHistoryEnabled() const noexcept {
        return mDiagnosticHistoryEnabled;
    }
    // config/offload_capture: without diagnostic history, draws reach the
    // sink as SubmitDrawPacketSource (built in place by the queue).
    void SetInPlaceDrawPackets(bool enabled) noexcept {
        mInPlaceDrawPackets = enabled;
    }
    void SetCommandBufferReader(Sm3dlPicaCommandBufferReader reader) {
        mCommandBufferReader = std::move(reader);
    }
    void SetCommandBufferViewReader(Sm3dlPicaCommandBufferViewReader reader) {
        mCommandBufferViewReader = std::move(reader);
    }
    void SetCommandListCompositionDomain(
        Sm3dlPicaCompositionDomain domain) noexcept;
    bool SetNextCommandListCompositionSpans(
        uint32_t commandListAddress, uint32_t commandListSize,
        std::span<const Sm3dlPicaCommandListCompositionSpan> spans,
        std::string* error = nullptr);

    bool WriteHardwareRegisters(uint32_t baseOffset,
                                std::span<const uint32_t> values,
                                std::string* error = nullptr);
    bool WriteHardwareRegistersWithMask(
        uint32_t baseOffset, std::span<const uint32_t> values,
        std::span<const uint32_t> masks, std::string* error = nullptr);
    bool SubmitGspCommand(const Sm3dlGspCommandPacket& command,
                          std::span<const uint32_t> commandListWords = {},
                          std::string* error = nullptr,
                          bool* displayTransferDeferredToGpu = nullptr,
                          bool* memoryFillDeferredToGpu = nullptr,
                          bool* displayTransferCpuCopySuppressed = nullptr);
    std::optional<uint32_t> ReadHardwareRegister(uint32_t offset) const;
    size_t HardwareWriteCount() const;
    std::span<const Sm3dlPicaHardwareRegisterWrite> PendingWrites() const;
    std::vector<Sm3dlPicaHardwareRegisterWrite> TakePendingWrites();
    std::optional<uint32_t> ReadPicaRegister(uint16_t registerId) const;
    std::span<const Sm3dlGspCommandPacket> PendingGspCommands() const;
    std::span<const Sm3dlPicaRegisterWrite> PendingRegisterWrites() const;
    std::span<const Sm3dlPicaDrawPacket> PendingDrawPackets() const;
    std::vector<Sm3dlPicaInterruptId> TakePendingInterrupts();
    size_t DrainPendingInterrupts(uint8_t* inlineOut, size_t inlineCapacity,
                                  std::vector<uint8_t>* overflowOut = nullptr);
    struct RawStateSnapshot;
    std::shared_ptr<const RawStateSnapshot> CaptureRawStateSnapshot() const;
    bool RestoreRawStateSnapshot(const RawStateSnapshot& raw);
    static nlohmann::json EncodeRawStateSnapshot(const RawStateSnapshot& raw);
    nlohmann::json CaptureState() const;
    bool RestoreState(const nlohmann::json& state,
                      std::string* error = nullptr);
    [[nodiscard]] uint64_t PagedRegisterCopyBytes() const noexcept {
        return mRegisterWriter.BytesCopied();
    }
    [[nodiscard]] uint64_t PagedVertexFloatCopyBytes() const noexcept {
        return mVertexFloatWriter.BytesCopied();
    }
    [[nodiscard]] uint64_t PagedGeometryFloatCopyBytes() const noexcept {
        return mGeometryFloatWriter.BytesCopied();
    }
    [[nodiscard]] uint64_t PagedStateCopyBytes() const noexcept {
        return PagedRegisterCopyBytes() + PagedVertexFloatCopyBytes() +
               PagedGeometryFloatCopyBytes();
    }
    void ResetPagedStateCopyBytes() noexcept {
        mRegisterWriter.ResetBytesCopied();
        mVertexFloatWriter.ResetBytesCopied();
        mGeometryFloatWriter.ResetBytesCopied();
    }

  private:
    struct PackedAttributeQueue {
        std::array<uint32_t, 4> Words{};
        size_t Count = 0;
    };

    void SetPicaRegister(size_t id, uint32_t value) noexcept {
        const uint32_t old = mPicaRegisters[id];
        mPicaRegisters[id] = value;
        mDirtyRegisterPagesMask |=
            static_cast<uint32_t>(value != old) << (id >> Sm3dlPicaRegisterFile::PageShift);
    }
    void SetVertexFloatUniform(size_t index,
                               const std::array<float, 4>& value) noexcept {
        const auto oldBits =
            std::bit_cast<std::array<uint64_t, 2>>(mVertexFloatUniforms[index]);
        const auto newBits = std::bit_cast<std::array<uint64_t, 2>>(value);
        mVertexFloatUniforms[index] = value;
        const bool changed =
            ((oldBits[0] ^ newBits[0]) | (oldBits[1] ^ newBits[1])) != 0U;
        mDirtyVertexFloatPagesMask |=
            static_cast<uint32_t>(changed) << (index >> Sm3dlPicaFloatUniformTable::PageShift);
    }
    void SetGeometryFloatUniform(size_t index,
                                 const std::array<float, 4>& value) noexcept {
        const auto oldBits =
            std::bit_cast<std::array<uint64_t, 2>>(mGeometryFloatUniforms[index]);
        const auto newBits = std::bit_cast<std::array<uint64_t, 2>>(value);
        mGeometryFloatUniforms[index] = value;
        const bool changed =
            ((oldBits[0] ^ newBits[0]) | (oldBits[1] ^ newBits[1])) != 0U;
        mDirtyGeometryFloatPagesMask |=
            static_cast<uint32_t>(changed) << (index >> Sm3dlPicaFloatUniformTable::PageShift);
    }
    void MaterializeGeometryShaderIfMirrored();

    // Gives mLightingLuts its ContentHash: taken from a recently hashed
    // snapshot with the same tables when there is one (the full hash is a
    // byte-serial FNV-1a over 24 KiB, about 2.5% of the game thread).
    void HashLightingLuts();
    // A command's extra words when they all go to the vertex shader's float
    // uniform data registers (matrices: hundreds of words per draw): the
    // effects of applying each word on its own, in one loop. False (nothing
    // done) for any other command, or with diagnostic history on.
    bool ApplyVertexFloatUniformRun(uint16_t registerId, bool grouped,
                                    uint8_t parameterMask,
                                    std::span<const uint32_t> values);
    // A whole command that starts at a float uniform data register (first
    // word included), and the words themselves (`head`: no word or one).
    bool ApplyVertexFloatUniformCommand(uint16_t registerId, bool grouped,
                                        uint8_t parameterMask, uint32_t value,
                                        std::span<const uint32_t> extraWords);
    void WriteVertexFloatUniformWords(std::span<const uint32_t> head,
                                      std::span<const uint32_t> values);
    // The fixed-attribute index register with its three data words.
    bool ApplyDefaultAttributeCommand(uint16_t registerId, bool grouped,
                                      uint8_t parameterMask, uint32_t value,
                                      std::span<const uint32_t> extraWords);
    // The same for the vertex shader's program and operand-descriptor data
    // registers. SM3DL uploads a program about ten times per frame and goes
    // round a few programs: words that are already there are only compared,
    // and a change seen before takes the table it gave then (see
    // ApplyProgramTableWords).
    bool ApplyVertexProgramRun(uint16_t registerId, bool grouped,
                               uint8_t parameterMask,
                               std::span<const uint32_t> values);
    // A whole command whose first word and extra words all go to those data
    // registers: the effects of applying each word on its own. False
    // (nothing done) for any other command, or with diagnostic history on.
    bool ApplyVertexProgramCommand(uint16_t registerId, bool grouped,
                                   uint8_t parameterMask, uint32_t value,
                                   std::span<const uint32_t> extraWords);
    // `head` (no word or one) then `extras` into the program table (or the
    // operand-descriptor table) at the offset register's position, which
    // advances; the geometry shader's table too when it mirrors.
    void ApplyProgramTableWords(bool program, std::span<const uint32_t> head,
                                std::span<const uint32_t> extras);
    using ProgramTable = Sm3dlPicaSharedArray<uint32_t, 4096>;
    void ApplyProgramTableRun(ProgramTable& table, size_t index,
                              std::span<const uint32_t> head,
                              std::span<const uint32_t> extras);
    // The same for the lighting lookup-table data registers (tables are
    // re-sent per material: about 175 words per SM3DL draw).
    bool ApplyLightingLutRun(uint16_t registerId, bool grouped,
                             uint8_t parameterMask,
                             std::span<const uint32_t> values);
    bool ApplyLightingLutCommand(uint16_t registerId, bool grouped,
                                 uint8_t parameterMask, uint32_t value,
                                 std::span<const uint32_t> extraWords);
    // One word into the lighting tables at the config register's position
    // (and the position advances), as the hardware does.
    void WriteLightingLutWord(uint32_t writeValue);
    void WriteLightingLutWords(std::span<const uint32_t> head,
                               std::span<const uint32_t> values);
    void ApplyLightingLutWordsNow(size_t table, size_t index,
                                  std::span<const uint32_t> values);
    void FlushPendingLightingLutRuns();
    [[nodiscard]] std::array<uint32_t, Sm3dlPicaLightingLutState::PackedEntryCount>
    LightingLutEntriesWithPending() const;
    void ApplyShaderRegisterSideEffects(uint16_t registerId,
                                        uint32_t writeValue);
    void ApplyShaderStageRegisterSideEffects(
        uint16_t registerId, uint32_t writeValue, uint16_t stageBase,
        Sm3dlPicaShaderState& shader, PackedAttributeQueue& uniformQueue,
        bool mirrorToGeometryShader);
    bool PerformCommandBufferJump(uint32_t channel, uint32_t& jumpCount,
                                  std::span<const uint32_t>& commandListWords,
                                  uint32_t& commandListAddress,
                                  std::string* error);
    void MaterializeDrawPacketSource(
        uint32_t commandListAddress, uint32_t valueOffset, bool indexed,
        std::span<const Sm3dlPicaCommandListCompositionSpan> compositionSpans,
        Sm3dlPicaDrawPacketSource& outSource);
    bool SubmitDrawTriggerFast(
        uint32_t commandListAddress, uint32_t valueOffset, bool indexed,
        std::span<const Sm3dlPicaCommandListCompositionSpan> compositionSpans,
        std::string* error);
    bool ExecuteCommandListFast(
        uint32_t commandListAddress,
        std::span<const uint32_t> commandListWords,
        std::span<const Sm3dlPicaCommandListCompositionSpan> compositionSpans,
        std::string* error);
    bool ExecuteCommandListSlowCommand(
        uint32_t& commandListAddress,
        std::span<const uint32_t>& commandListWords, size_t& cursor,
        uint32_t& jumpCount, uint32_t valueOffset, uint32_t value,
        uint32_t header, uint16_t registerId, bool& drawSubmitted,
        bool& stopRequested,
        std::span<const Sm3dlPicaCommandListCompositionSpan> compositionSpans,
        std::string* error);

    Sm3dlPicaPacketSink* mPacketSink = nullptr;
    Sm3dlPicaCommandBufferReader mCommandBufferReader;
    Sm3dlPicaCommandBufferViewReader mCommandBufferViewReader;
    std::unordered_map<uint32_t, uint32_t> mHardwareRegisters;
    std::vector<Sm3dlPicaHardwareRegisterWrite> mPendingWrites;
    std::array<uint32_t, 0x300> mPicaRegisters{};
    Sm3dlPicaRegisterFile::Writer mRegisterWriter;
    Sm3dlPicaRegisterFile mPagedRegisters;
    uint32_t mDirtyRegisterPagesMask = 0xFFFFFFU;
    std::vector<Sm3dlGspCommandPacket> mPendingGspCommands;
    std::vector<Sm3dlPicaRegisterWrite> mPendingRegisterWrites;
    std::vector<Sm3dlPicaDrawPacket> mPendingDrawPackets;
    std::vector<Sm3dlPicaInterruptId> mPendingInterrupts;
    // Command lists reached through CMDBUF_JUMP (SubmitGspCommand).
    std::array<std::vector<uint32_t>, 2> mJumpListWords;
    uint32_t mJumpListNext = 0;
    Sm3dlPicaShaderState mVertexShader;
    Sm3dlPicaShaderState mGeometryShader;
    std::array<std::array<float, 4>, 96> mVertexFloatUniforms{};
    Sm3dlPicaFloatUniformTable::Writer mVertexFloatWriter;
    uint32_t mDirtyVertexFloatPagesMask = 0U;
    std::array<std::array<float, 4>, 96> mGeometryFloatUniforms{};
    Sm3dlPicaFloatUniformTable::Writer mGeometryFloatWriter;
    uint32_t mDirtyGeometryFloatPagesMask = 0U;
    // True while mGeometryShader is logically identical to mVertexShader
    // (100% of draws when the geometry shader is not configured separately).
    bool mGeometryShaderMirrored = true;
    Sm3dlPicaFogLutState mFogLut;
    Sm3dlPicaProcTexLutState mProcTexLuts;
    std::shared_ptr<Sm3dlPicaLightingLutState> mLightingLuts =
        std::make_shared<Sm3dlPicaLightingLutState>();
    // Snapshots hashed recently, immutable while held here (a write to the
    // tables copies a snapshot that anything else holds).
    struct LightingLutHashMemo {
        uint64_t Prefilter = 0;
        std::shared_ptr<const Sm3dlPicaLightingLutState> State;
    };
    std::array<LightingLutHashMemo, 16> mLightingLutHashMemo{};
    size_t mLightingLutHashMemoNext = 0;
    // Uploads kept instead of applied while *mLightingLuts is a snapshot of
    // known hash (mLightingLutsCanonical): table, start position and word
    // count of each, and their words in order.
    struct LightingLutRun {
        uint32_t Table = 0;
        uint32_t Index = 0;
        uint32_t Count = 0;
        bool operator==(const LightingLutRun&) const = default;
    };
    std::vector<LightingLutRun> mPendingLutRuns;
    std::vector<uint32_t> mPendingLutWords;
    uint32_t mPendingLutTablesMask = 0U;
    std::vector<LightingLutRun> mFlushingLutRuns;
    std::vector<uint32_t> mFlushingLutWords;
    bool mLightingLutsCanonical = false;
    // From a snapshot, a sequence of uploads, to the snapshot it gives.
    struct LightingLutTransition {
        std::shared_ptr<const Sm3dlPicaLightingLutState> From;
        uint64_t Key = 0;
        uint64_t BucketHash = 0;
        std::vector<LightingLutRun> Runs;
        std::vector<uint32_t> Words;
        std::shared_ptr<Sm3dlPicaLightingLutState> To;
        std::array<uint64_t, 4> ToLanes{};
    };
    static constexpr size_t kLutTransitionBuckets = 128U;
    std::array<LightingLutTransition, 48> mLutTransitions{};
    std::array<uint8_t, kLutTransitionBuckets> mLutTransitionIndex{};
    size_t mLutTransitionNext = 0;
    // Program and operand-descriptor tables seen (one table per content, so
    // a content has one mutation identity while it is kept here), and from
    // a table (by its mutation identity) and the words written at an
    // offset, the table that gave. A table kept here is shared, so a later
    // write goes to a copy and the kept one stays as it is.
    struct ProgramTableContent {
        uint64_t Hash = 0;
        ProgramTable Table;
    };
    struct ProgramTableTransition {
        uint64_t From = 0;
        size_t Index = 0;
        uint64_t BucketHash = 0;
        std::vector<uint32_t> Words;
        ProgramTable To;
    };
    static constexpr size_t kMaximumProgramTableContents = 64U;
    static constexpr size_t kMaximumProgramTableTransitions = 192U;
    static constexpr size_t kProgramTableTransitionBuckets = 512U;
    std::vector<ProgramTableContent> mProgramTableContents;
    size_t mProgramTableContentNext = 0;
    std::vector<ProgramTableTransition> mProgramTableTransitions;
    std::array<uint16_t, kProgramTableTransitionBuckets>
        mProgramTableTransitionIndex{};
    size_t mProgramTableTransitionNext = 0;
    uint64_t mProgramTableTransitionHits = 0;
    uint64_t mProgramTableTransitionMisses = 0;
    uint64_t mLutTransitionHits = 0;
    uint64_t mLutTransitionMisses = 0;
    // The quick hash's lanes for *mLightingLuts, updated on each write.
    std::array<uint64_t, 4> mLightingLutPrefilterLanes{};
    bool mLightingLutPrefilterValid = false;
    uint64_t mLightingLutHashLookups = 0;
    uint64_t mLightingLutHashHits = 0;
    [[nodiscard]] const Sm3dlPicaDefaultAttributesState&
    SnapshotDefaultAttributes() {
        if (mDefaultAttributesDirty) [[unlikely]] {
            mDefaultAttributesSnapshot = mDefaultAttributes;
            mDefaultAttributesDirty = false;
        }
        return mDefaultAttributesSnapshot;
    }

    [[nodiscard]] const Sm3dlPicaSharedLightBinding* ResolveSpanLightBinding(
        const Sm3dlPicaCommandListCompositionSpan* metadata) {
        if (metadata == nullptr) {
            return nullptr;
        }
        if (metadata != mCachedSpanMetadata) {
            if (metadata->LightBinding.IsDefault()) {
                mCachedSpanLightBinding.Reset();
            } else if (!mCachedSpanLightBinding.HasValue() ||
                       !(mCachedSpanLightBinding.Value() ==
                         metadata->LightBinding)) {
                mCachedSpanLightBinding = metadata->LightBinding;
            }
            mCachedSpanMetadata = metadata;
        }
        return mCachedSpanLightBinding.HasValue() ? &mCachedSpanLightBinding
                                                  : nullptr;
    }

    std::array<std::array<float, 4>, 16> mDefaultAttributes{};
    Sm3dlPicaDefaultAttributesState mDefaultAttributesSnapshot;
    bool mDefaultAttributesDirty = false;
    const Sm3dlPicaCommandListCompositionSpan* mCachedSpanLookup = nullptr;
    const Sm3dlPicaCommandListCompositionSpan* mCachedSpanMetadata = nullptr;
    Sm3dlPicaSharedLightBinding mCachedSpanLightBinding;
    PackedAttributeQueue mVertexUniformQueue;
    PackedAttributeQueue mGeometryUniformQueue;
    PackedAttributeQueue mDefaultAttributeQueue;
    size_t mHardwareWriteCount = 0;
    bool mDiagnosticHistoryEnabled = true;
    bool mInPlaceDrawPackets = false;
    Sm3dlPicaCompositionDomain mCommandListCompositionDomain =
        Sm3dlPicaCompositionDomain::Unknown;
    uint32_t mCompositionSpanCommandListAddress = 0;
    uint32_t mCompositionSpanCommandListSize = 0;
    uint32_t mSubmittedCommandListAddress = 0;
    uint32_t mSubmittedResumeFloorAddress = 0;
    std::span<const uint32_t> mSubmittedCommandListWords;
    std::vector<Sm3dlPicaCommandListCompositionSpan>
        mNextCommandListCompositionSpans;
    std::vector<Sm3dlPicaCommandListCompositionSpan>
        mActiveCommandListCompositionSpans;
};

} // namespace Sm3dlNativeGame

template <typename Value, size_t Size, size_t PageSize>
struct std::tuple_size<
    Sm3dlNativeGame::Sm3dlPicaPagedArray<Value, Size, PageSize>>
    : std::integral_constant<size_t, Size> {};
