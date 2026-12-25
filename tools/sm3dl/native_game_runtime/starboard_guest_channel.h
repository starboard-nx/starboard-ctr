#pragma once

// Reusable header-only, zero-allocation lock-free concurrency primitives for
// guest-thread <-> host-UI-thread state exchange in starboard-ctr:
//   - DoubleBufferedSnapshotChannel<SnapshotT>: single-writer, multi-reader
//     tear-free, monotonically linearizable double-buffered snapshot channel
//     with per-slot sequence guards and strict C++20 data-race-free atomic
//     word storage.
//   - SpscRingQueue<ActionT, Capacity>: bounded power-of-two single-producer,
//     single-consumer ring queue with acquire/release memory ordering.
//
// Pure 7-bit ASCII, C++20, standard library only.

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace StarboardCtr {

namespace detail {
inline constexpr size_t kGuestChannelCacheLineBytes = 64U;
} // namespace detail

// Lock-free single-writer / multi-reader double-buffered snapshot channel.
//
// Design notes:
// - Generations 1, 2, 3, ... strictly alternate between slot 1 and slot 0
//   (`idx = generation & 1`). The single writer always writes into the
//   inactive slot, so a concurrent reader reading the active slot succeeds on
//   the first attempt with zero contention.
// - Each slot also carries an even/odd sequence counter and stores the
//   trivially-copyable snapshot representation as relaxed std::atomic<uint64_t>
//   words (Boehm C++11/20 seqlock protocol). Even if the writer laps a slow
//   reader twice, the reader detects the sequence mismatch via release/acquire
//   fences without C++ data-race UB and retries cleanly.
// - If a lapped reader reads a newer generation from the same slot before
//   `mPublishedGen` advances to match, it verifies `mPublishedGen >= gen`
//   before returning, guaranteeing monotonically non-decreasing generations
//   per reader thread.
// - Before the first Publish(), TryRead()/TryLoad() returns false without
//   modifying `out`, and Load() returns a value-initialized SnapshotT{}
//   (preserving any non-zero default member initializers).
template <typename SnapshotT>
class DoubleBufferedSnapshotChannel {
    static_assert(std::is_trivially_copyable_v<SnapshotT>,
                  "DoubleBufferedSnapshotChannel requires a trivially copyable SnapshotT");
    static_assert(std::is_default_constructible_v<SnapshotT>,
                  "DoubleBufferedSnapshotChannel requires a default-constructible SnapshotT");

  public:
    using ValueType = SnapshotT;

    DoubleBufferedSnapshotChannel() noexcept = default;
    DoubleBufferedSnapshotChannel(const DoubleBufferedSnapshotChannel&) = delete;
    DoubleBufferedSnapshotChannel& operator=(const DoubleBufferedSnapshotChannel&) = delete;
    DoubleBufferedSnapshotChannel(DoubleBufferedSnapshotChannel&&) = delete;
    DoubleBufferedSnapshotChannel& operator=(DoubleBufferedSnapshotChannel&&) = delete;

    // Single-writer publish into the inactive slot. Returns the new monotonic
    // generation counter (>= 1).
    uint64_t Publish(const SnapshotT& snapshot) noexcept {
        const uint64_t nextGen = mPublishedGen.load(std::memory_order_relaxed) + 1U;
        const uint32_t nextIdx = static_cast<uint32_t>(nextGen & 1U);
        Slot& slot = mSlots[nextIdx];
        const uint64_t seq = slot.Seq.load(std::memory_order_relaxed);

        // Mark slot odd (write in progress). Release fence ensures any reader
        // that observes a payload word from this write also observes seq + 1
        // after its matching acquire fence.
        slot.Seq.store(seq + 1U, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);

        std::array<uint64_t, kWordCount> words{};
        std::memcpy(words.data(), &snapshot, sizeof(SnapshotT));
        for (size_t i = 0U; i < kWordCount; ++i) {
            slot.Words[i].store(words[i], std::memory_order_relaxed);
        }
        slot.Gen.store(nextGen, std::memory_order_relaxed);

        // Publish stable even sequence, then publish the new generation/slot.
        slot.Seq.store(seq + 2U, std::memory_order_release);
        mPublishedGen.store(nextGen, std::memory_order_release);
        return nextGen;
    }

    // Thread-safe reset: publishes a default-constructed SnapshotT{} so readers
    // observe a clean reset state and a bumped generation counter.
    void Reset() noexcept {
        (void)Publish(SnapshotT{});
    }

    // Bounded lock-free read. Returns true and writes `out` (and optional
    // `*outGeneration`) when a consistent published snapshot is read. Returns
    // false without modifying `out` if nothing has been published yet or if
    // writer contention exceeded `maxAttempts`.
    [[nodiscard]] bool TryRead(SnapshotT& out, uint32_t maxAttempts = 8U,
                               uint64_t* outGeneration = nullptr) const noexcept {
        for (uint32_t attempt = 0U; attempt < maxAttempts; ++attempt) {
            const uint64_t pubGen = mPublishedGen.load(std::memory_order_acquire);
            if (pubGen == 0U) {
                return false;
            }
            const Slot& slot = mSlots[static_cast<size_t>(pubGen & 1U)];
            const uint64_t s0 = slot.Seq.load(std::memory_order_acquire);
            if ((s0 & 1U) != 0U) {
                continue;
            }

            std::array<uint64_t, kWordCount> words{};
            for (size_t i = 0U; i < kWordCount; ++i) {
                words[i] = slot.Words[i].load(std::memory_order_relaxed);
            }
            const uint64_t gen = slot.Gen.load(std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint64_t s1 = slot.Seq.load(std::memory_order_relaxed);
            if (s0 != s1) {
                continue;
            }
            if (gen > pubGen && mPublishedGen.load(std::memory_order_acquire) < gen) {
                continue;
            }

            std::memcpy(&out, words.data(), sizeof(SnapshotT));
            if (outGeneration != nullptr) {
                *outGeneration = gen;
            }
            return true;
        }
        return false;
    }

    // Alias for TryRead() matching Load() naming conventions.
    [[nodiscard]] bool TryLoad(SnapshotT& out, uint32_t maxAttempts = 8U,
                               uint64_t* outGeneration = nullptr) const noexcept {
        return TryRead(out, maxAttempts, outGeneration);
    }

    // Always returns a consistent snapshot. Before the first Publish(), returns
    // a value-initialized SnapshotT{} (and sets *outGeneration = 0 if provided).
    [[nodiscard]] SnapshotT Load(uint64_t* outGeneration = nullptr) const noexcept {
        for (;;) {
            const uint64_t pubGen = mPublishedGen.load(std::memory_order_acquire);
            if (pubGen == 0U) {
                if (outGeneration != nullptr) {
                    *outGeneration = 0U;
                }
                return SnapshotT{};
            }
            const Slot& slot = mSlots[static_cast<size_t>(pubGen & 1U)];
            const uint64_t s0 = slot.Seq.load(std::memory_order_acquire);
            if ((s0 & 1U) != 0U) {
                continue;
            }

            std::array<uint64_t, kWordCount> words{};
            for (size_t i = 0U; i < kWordCount; ++i) {
                words[i] = slot.Words[i].load(std::memory_order_relaxed);
            }
            const uint64_t gen = slot.Gen.load(std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint64_t s1 = slot.Seq.load(std::memory_order_relaxed);
            if (s0 != s1) {
                continue;
            }
            if (gen > pubGen && mPublishedGen.load(std::memory_order_acquire) < gen) {
                continue;
            }

            SnapshotT out{};
            std::memcpy(&out, words.data(), sizeof(SnapshotT));
            if (outGeneration != nullptr) {
                *outGeneration = gen;
            }
            return out;
        }
    }

    [[nodiscard]] uint64_t Generation() const noexcept {
        return mPublishedGen.load(std::memory_order_acquire);
    }

    [[nodiscard]] bool HasValue() const noexcept {
        return Generation() != 0U;
    }

  private:
    static constexpr size_t kWordCount = (sizeof(SnapshotT) + sizeof(uint64_t) - 1U) / sizeof(uint64_t);

    struct alignas(detail::kGuestChannelCacheLineBytes) Slot {
        std::atomic<uint64_t> Seq{0U};
        std::atomic<uint64_t> Gen{0U};
        std::array<std::atomic<uint64_t>, kWordCount> Words{};
    };

    std::array<Slot, 2U> mSlots{};
    alignas(detail::kGuestChannelCacheLineBytes) std::atomic<uint64_t> mPublishedGen{0U};
};

// Bounded power-of-two lock-free single-producer / single-consumer ring queue.
//
// Uses monotonic wrapping size_t head/tail indices so all `Capacity` slots are
// usable (no wasted sentinel slot) with strict acquire/release ordering and
// zero heap allocation.
//
// Thread contract:
// - Producer thread: Push().
// - Consumer thread: Pop(), Clear(), Drain().
// - Either thread: Empty(), Full(), Size() (exact when quiescent; consistent
//   bounded snapshot when called concurrently).
template <typename ActionT, size_t Capacity = 32U>
class SpscRingQueue {
    static_assert((Capacity & (Capacity - 1U)) == 0U && Capacity >= 2U,
                  "SpscRingQueue Capacity must be a power of two >= 2");
    static_assert(std::is_trivially_copyable_v<ActionT>,
                  "SpscRingQueue requires a trivially copyable ActionT");
    static_assert(std::is_default_constructible_v<ActionT>,
                  "SpscRingQueue requires a default-constructible ActionT");

  public:
    using ValueType = ActionT;
    static constexpr size_t kCapacity = Capacity;

    SpscRingQueue() noexcept = default;
    SpscRingQueue(const SpscRingQueue&) = delete;
    SpscRingQueue& operator=(const SpscRingQueue&) = delete;
    SpscRingQueue(SpscRingQueue&&) = delete;
    SpscRingQueue& operator=(SpscRingQueue&&) = delete;

    // Producer-only: enqueues `item`, returning false if the ring is full.
    [[nodiscard]] bool Push(const ActionT& item) noexcept {
        const size_t head = mHead.load(std::memory_order_relaxed);
        const size_t tail = mTail.load(std::memory_order_acquire);
        if (static_cast<size_t>(head - tail) >= Capacity) {
            return false;
        }
        mRing[head & kMask] = item;
        mHead.store(head + 1U, std::memory_order_release);
        return true;
    }

    // Consumer-only: dequeues the oldest item into `out`, returning false if
    // empty (leaving `out` untouched).
    [[nodiscard]] bool Pop(ActionT& out) noexcept {
        const size_t tail = mTail.load(std::memory_order_relaxed);
        const size_t head = mHead.load(std::memory_order_acquire);
        if (tail == head) {
            return false;
        }
        out = mRing[tail & kMask];
        mTail.store(tail + 1U, std::memory_order_release);
        return true;
    }

    // Consumer-only: pops up to `maxItems` entries and invokes `fn(item)` on each.
    // Returns the number of drained entries.
    template <typename Fn>
    size_t Drain(Fn&& fn, size_t maxItems = Capacity) noexcept(
        noexcept(fn(std::declval<const ActionT&>()))) {
        size_t drained = 0U;
        ActionT item{};
        while (drained < maxItems && Pop(item)) {
            fn(item);
            ++drained;
        }
        return drained;
    }

    // Consumer-only (or quiescent): drops all currently queued entries.
    void Clear() noexcept {
        const size_t head = mHead.load(std::memory_order_acquire);
        mTail.store(head, std::memory_order_release);
    }

    [[nodiscard]] bool Empty() const noexcept {
        const size_t tail = mTail.load(std::memory_order_acquire);
        const size_t head = mHead.load(std::memory_order_acquire);
        return tail == head;
    }

    [[nodiscard]] bool Full() const noexcept {
        return Size() >= Capacity;
    }

    [[nodiscard]] size_t Size() const noexcept {
        const size_t tail = mTail.load(std::memory_order_acquire);
        const size_t head = mHead.load(std::memory_order_acquire);
        const size_t diff = static_cast<size_t>(head - tail);
        return diff > Capacity ? Capacity : diff;
    }

    [[nodiscard]] static constexpr size_t MaxCapacity() noexcept {
        return Capacity;
    }

  private:
    static constexpr size_t kMask = Capacity - 1U;

    alignas(detail::kGuestChannelCacheLineBytes) std::atomic<size_t> mHead{0U};
    alignas(detail::kGuestChannelCacheLineBytes) std::atomic<size_t> mTail{0U};
    alignas(detail::kGuestChannelCacheLineBytes) std::array<ActionT, Capacity> mRing{};
};

} // namespace StarboardCtr
