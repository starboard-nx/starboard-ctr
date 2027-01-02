#include "sm3dl_native_pica_submission.h"
#include "fast/backends/pica_ab_cycle.h"
#include "sm3dl_cpu_phase_probe.h"
#include "sm3dl_native_pica_transfer.h"
#include "starboard_title_identity.h"
#include "fast/renderer3ds/pica_framebuffer_encode.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <utility>

#include <nlohmann/json.hpp>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

#if defined(__SWITCH__)
#include <switch/arm/counter.h>
#endif

namespace Sm3dlNativeGame {
namespace {

using RuntimeProfileClock = std::chrono::steady_clock;
thread_local const Sm3dlNativePicaSubmissionQueue* gBatchLockedQueue = nullptr;
thread_local const Sm3dlNativePicaSubmissionQueue* gHeldQueueLock = nullptr;

class BatchAwareQueueLock {
  public:
    BatchAwareQueueLock(const Sm3dlNativePicaSubmissionQueue* self,
                        std::mutex& mutex)
        : mMutex((gBatchLockedQueue == self || gHeldQueueLock == self) ? nullptr : &mutex),
          mPrevHeld(gHeldQueueLock) {
        if (mMutex != nullptr) {
            mMutex->lock();
        }
        gHeldQueueLock = self;
    }
    ~BatchAwareQueueLock() {
        gHeldQueueLock = mPrevHeld;
        if (mMutex != nullptr) {
            mMutex->unlock();
        }
    }
    BatchAwareQueueLock(const BatchAwareQueueLock&) = delete;
    BatchAwareQueueLock& operator=(const BatchAwareQueueLock&) = delete;

  private:
    std::mutex* mMutex = nullptr;
    const Sm3dlNativePicaSubmissionQueue* mPrevHeld = nullptr;
};
constexpr size_t kGeometrySnapshotCacheLimit = 12288U;
constexpr size_t kMaximumTextureSnapshotCacheEntries = 65536U;
constexpr size_t kMaximumSnapshotResourceBytes = 64U << 20U;
// Bound the persisted raw-copy ownership ledger. Producers accumulate only
// until a newer copy takes their bytes back, so the live count tracks distinct
// copy destinations rather than elapsed frames.
constexpr size_t kMaximumRawCopyProducers = 1024U;
constexpr size_t kMaximumRawCopySpansPerProducer = 4096U;

uint64_t RuntimeProfileElapsedNanoseconds(
    RuntimeProfileClock::time_point start) {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            RuntimeProfileClock::now() - start).count());
}

void SetError(std::string* error, const char* message) {
    if (error != nullptr) {
        *error = message;
    }
}

void ScanIndexRange16(const uint8_t* ptr, size_t count,
                      uint32_t& minOut, uint32_t& maxOut) noexcept {
    uint16_t minV = std::numeric_limits<uint16_t>::max();
    uint16_t maxV = 0U;
    size_t index = 0U;
#if defined(__aarch64__) && defined(__ARM_NEON)
    if (count >= 8U) {
        uint16x8_t vmin = vdupq_n_u16(0xFFFFU);
        uint16x8_t vmax = vdupq_n_u16(0U);
        for (; index + 8U <= count; index += 8U) {
            const uint16x8_t v =
                vreinterpretq_u16_u8(vld1q_u8(ptr + index * 2U));
            vmin = vminq_u16(vmin, v);
            vmax = vmaxq_u16(vmax, v);
        }
        minV = vminvq_u16(vmin);
        maxV = vmaxvq_u16(vmax);
    }
#elif defined(__SSE2__)
    if constexpr (std::endian::native == std::endian::little) {
        if (count >= 8U) {
            const __m128i bias = _mm_set1_epi16(static_cast<short>(-32768));
            __m128i vmin = _mm_set1_epi16(32767);
            __m128i vmax = _mm_set1_epi16(static_cast<short>(-32768));
            for (; index + 8U <= count; index += 8U) {
                const __m128i v = _mm_xor_si128(
                    _mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(ptr + index * 2U)),
                    bias);
                vmin = _mm_min_epi16(vmin, v);
                vmax = _mm_max_epi16(vmax, v);
            }
            vmin = _mm_min_epi16(vmin, _mm_srli_si128(vmin, 8));
            vmin = _mm_min_epi16(vmin, _mm_srli_si128(vmin, 4));
            vmin = _mm_min_epi16(vmin, _mm_srli_si128(vmin, 2));
            vmax = _mm_max_epi16(vmax, _mm_srli_si128(vmax, 8));
            vmax = _mm_max_epi16(vmax, _mm_srli_si128(vmax, 4));
            vmax = _mm_max_epi16(vmax, _mm_srli_si128(vmax, 2));
            minV = static_cast<uint16_t>(
                static_cast<uint16_t>(_mm_cvtsi128_si32(vmin)) ^ 0x8000U);
            maxV = static_cast<uint16_t>(
                static_cast<uint16_t>(_mm_cvtsi128_si32(vmax)) ^ 0x8000U);
        }
    }
#endif
    for (; index < count; ++index) {
        uint16_t value = 0U;
        std::memcpy(&value, ptr + index * 2U, sizeof(value));
        if (value < minV) minV = value;
        if (value > maxV) maxV = value;
    }
    minOut = minV;
    maxOut = maxV;
}

void ScanIndexRange8(const uint8_t* ptr, size_t count,
                     uint32_t& minOut, uint32_t& maxOut) noexcept {
    uint8_t minV = std::numeric_limits<uint8_t>::max();
    uint8_t maxV = 0U;
    size_t index = 0U;
#if defined(__aarch64__) && defined(__ARM_NEON)
    if (count >= 16U) {
        uint8x16_t vmin = vdupq_n_u8(0xFFU);
        uint8x16_t vmax = vdupq_n_u8(0U);
        for (; index + 16U <= count; index += 16U) {
            const uint8x16_t v = vld1q_u8(ptr + index);
            vmin = vminq_u8(vmin, v);
            vmax = vmaxq_u8(vmax, v);
        }
        minV = vminvq_u8(vmin);
        maxV = vmaxvq_u8(vmax);
    }
#elif defined(__SSE2__)
    if (count >= 16U) {
        __m128i vmin = _mm_set1_epi8(static_cast<char>(0xFF));
        __m128i vmax = _mm_setzero_si128();
        for (; index + 16U <= count; index += 16U) {
            const __m128i v =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr + index));
            vmin = _mm_min_epu8(vmin, v);
            vmax = _mm_max_epu8(vmax, v);
        }
        vmin = _mm_min_epu8(vmin, _mm_srli_si128(vmin, 8));
        vmin = _mm_min_epu8(vmin, _mm_srli_si128(vmin, 4));
        vmin = _mm_min_epu8(vmin, _mm_srli_si128(vmin, 2));
        vmin = _mm_min_epu8(vmin, _mm_srli_si128(vmin, 1));
        vmax = _mm_max_epu8(vmax, _mm_srli_si128(vmax, 8));
        vmax = _mm_max_epu8(vmax, _mm_srli_si128(vmax, 4));
        vmax = _mm_max_epu8(vmax, _mm_srli_si128(vmax, 2));
        vmax = _mm_max_epu8(vmax, _mm_srli_si128(vmax, 1));
        minV = static_cast<uint8_t>(_mm_cvtsi128_si32(vmin));
        maxV = static_cast<uint8_t>(_mm_cvtsi128_si32(vmax));
    }
#endif
    for (; index < count; ++index) {
        const uint8_t value = ptr[index];
        if (value < minV) minV = value;
        if (value > maxV) maxV = value;
    }
    minOut = minV;
    maxOut = maxV;
}

bool RangeFits(uint32_t baseAddress, size_t size) {
    return size != 0U &&
           static_cast<uint64_t>(baseAddress) + size <=
               static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) +
                   1U;
}

uint64_t HashSnapshotBytes(std::span<const uint8_t> bytes) {
    return HashSm3dlPicaSnapshot(bytes);
}

// CRC32 + CRC32C continued from `hash`: HashSm3dlPicaSnapshot(a ++ b) equals
// ContinueSnapshotHash(HashSm3dlPicaSnapshot(a), b).
uint64_t ContinueSnapshotHash(uint64_t hash, std::span<const uint8_t> bytes) {
    return ContinueSm3dlPicaSnapshotHash(hash, bytes);
}

inline uint64_t MixSnapshotKey64(uint64_t x) noexcept {
    x ^= x >> 30U;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27U;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31U);
}

} // namespace

Sm3dlPicaPhysicalMemoryView::Sm3dlPicaPhysicalMemoryView(
    std::vector<Sm3dlPicaPhysicalMemoryRegion> regions, ReadView readView,
    WriteGeneration writeGeneration, MappingCheck mappingCheck,
    bool stableViews)
    : mRegions(std::move(regions)), mReadView(std::move(readView)),
      mWriteGeneration(std::move(writeGeneration)),
      mMappingCheck(std::move(mappingCheck)),
      mStableViews(stableViews) {
    if (!mReadView) {
        throw std::invalid_argument("PICA memory view requires a read callback");
    }
    // FCRAM's linear window covers all 128 MiB: physical 0x20000000 + n is
    // guest 0x14000000 + n past the application's heap too. The shared font is
    // there (APT:GetSharedFont maps it at 0x18000000), and some titles convert
    // glyph sheets with that rule (for example, sampling physical 0x24005880).
    // Translate and the reads still need the guest bytes mapped.
    for (auto& region : mRegions) {
        if (region.PhysicalBaseAddress == kPicaFcramPhysicalAddress &&
            region.GuestBaseAddress == kPicaLinearWindowGuestAddress &&
            region.Size < kPicaLinearWindowSize) {
            region.Size = kPicaLinearWindowSize;
        }
    }
    mValidRegions.reserve(mRegions.size());
    for (const auto& region : mRegions) {
        if (RangeFits(region.PhysicalBaseAddress, region.Size) &&
            RangeFits(region.GuestBaseAddress, region.Size)) {
            mValidRegions.push_back(region);
        }
    }
    for (size_t i = 0; i < mValidRegions.size() && !mHasPhysicalAliases; ++i) {
        const auto& a = mValidRegions[i];
        const uint64_t aLow = a.PhysicalBaseAddress;
        const uint64_t aHigh = aLow + a.Size;
        for (size_t j = i + 1U; j < mValidRegions.size(); ++j) {
            const auto& b = mValidRegions[j];
            const uint64_t bLow = b.PhysicalBaseAddress;
            const uint64_t bHigh = bLow + b.Size;
            if (aLow < bHigh && bLow < aHigh) {
                mHasPhysicalAliases = true;
                break;
            }
        }
    }
}

std::optional<uint32_t> Sm3dlPicaPhysicalMemoryView::Translate(
    uint32_t physicalAddress, size_t size) const {
    if (!RangeFits(physicalAddress, size)) {
        return std::nullopt;
    }
    for (const auto& region : mValidRegions) {
        if (physicalAddress < region.PhysicalBaseAddress) {
            continue;
        }
        const uint64_t offset =
            static_cast<uint64_t>(physicalAddress) -
            region.PhysicalBaseAddress;
        if (offset + size <= region.Size) {
            const uint32_t guestAddress =
                region.GuestBaseAddress + static_cast<uint32_t>(offset);
            const bool mapped =
                mNativeMemory != nullptr
                    ? NativeIsMapped(guestAddress, size)
                    : (mMappingCheck ? mMappingCheck(guestAddress, size)
                                     : mReadView(guestAddress, size).size() == size);
            if (mapped) {
                return guestAddress;
            }
        }
    }
    return std::nullopt;
}

std::optional<uint32_t> Sm3dlPicaPhysicalMemoryView::TranslateGuest(
    uint32_t guestAddress, size_t size) const {
    if (!RangeFits(guestAddress, size)) {
        return std::nullopt;
    }
    for (const auto& region : mValidRegions) {
        if (guestAddress < region.GuestBaseAddress) {
            continue;
        }
        const uint64_t offset =
            static_cast<uint64_t>(guestAddress) - region.GuestBaseAddress;
        if (offset + size <= region.Size) {
            return region.PhysicalBaseAddress + static_cast<uint32_t>(offset);
        }
    }
    return std::nullopt;
}

bool Sm3dlPicaPhysicalMemoryView::ForEachGuestAlias(
    uint32_t physicalAddress, size_t size, const GuestAliasVisitor& visitor) const {
    bool found = false;
    if (!RangeFits(physicalAddress, size)) return false;
    for (const auto& region : mValidRegions) {
        if (physicalAddress < region.PhysicalBaseAddress) {
            continue;
        }
        const uint64_t offset =
            static_cast<uint64_t>(physicalAddress) -
            region.PhysicalBaseAddress;
        if (offset + size > region.Size) {
            continue;
        }
        const uint32_t guestAddress =
            region.GuestBaseAddress + static_cast<uint32_t>(offset);
        const bool mapped =
            mNativeMemory != nullptr
                ? NativeIsMapped(guestAddress, size)
                : (mMappingCheck ? mMappingCheck(guestAddress, size)
                                 : mReadView(guestAddress, size).size() == size);
        if (mapped) {
            found = true;
            if (!visitor(guestAddress, size)) return false;
        }
    }
    return found;
}

std::optional<std::pair<uint32_t, size_t>>
Sm3dlPicaPhysicalMemoryView::GuestSegment(uint32_t guestAddress,
                                          size_t size) const {
    if (size == 0U) {
        return std::nullopt;
    }
    for (const auto& region : mRegions) {
        if (!RangeFits(region.GuestBaseAddress, region.Size) ||
            guestAddress < region.GuestBaseAddress) {
            continue;
        }
        const uint64_t offset =
            static_cast<uint64_t>(guestAddress) - region.GuestBaseAddress;
        if (offset >= region.Size) {
            continue;
        }
        const size_t available = region.Size - static_cast<size_t>(offset);
        return std::pair{guestAddress, std::min(size, available)};
    }
    return std::nullopt;
}

std::optional<std::span<const uint8_t>> Sm3dlPicaPhysicalMemoryView::View(
    uint32_t physicalAddress, size_t size) const {
    if (mNativeMemory != nullptr && !mHasPhysicalAliases) [[likely]] {
        if (size == 0U) [[unlikely]] {
            return std::nullopt;
        }
        for (const auto& region : mValidRegions) {
            const uint32_t offset =
                physicalAddress - region.PhysicalBaseAddress;
            if (offset < region.Size && size <= region.Size - offset) {
                const uint32_t guestAddress = region.GuestBaseAddress + offset;
                const auto bytes = NativeReadView(guestAddress, size);
                return bytes.size() == size
                           ? std::optional<std::span<const uint8_t>>(bytes)
                           : std::nullopt;
            }
        }
        return std::nullopt;
    }
    const auto guestAddress = Translate(physicalAddress, size);
    if (!guestAddress.has_value()) {
        return std::nullopt;
    }
    const auto bytes = mNativeMemory != nullptr
                           ? NativeReadView(*guestAddress, size)
                           : mReadView(*guestAddress, size);
    if (bytes.size() != size) {
        return std::nullopt;
    }
    return bytes;
}

std::optional<std::pair<std::span<const uint8_t>, uint32_t>>
Sm3dlPicaPhysicalMemoryView::ViewWithGuest(uint32_t physicalAddress,
                                           size_t size) const {
    if (mNativeMemory != nullptr && !mHasPhysicalAliases) [[likely]] {
        if (size == 0U) [[unlikely]] {
            return std::nullopt;
        }
        for (const auto& region : mValidRegions) {
            const uint32_t offset =
                physicalAddress - region.PhysicalBaseAddress;
            if (offset < region.Size && size <= region.Size - offset) {
                const uint32_t guestAddress = region.GuestBaseAddress + offset;
                const auto bytes = NativeReadView(guestAddress, size);
                if (bytes.size() != size) {
                    return std::nullopt;
                }
                return std::pair<std::span<const uint8_t>, uint32_t>{
                    bytes, guestAddress};
            }
        }
        return std::nullopt;
    }
    const auto guestAddress = Translate(physicalAddress, size);
    if (!guestAddress.has_value()) {
        return std::nullopt;
    }
    const auto bytes = mNativeMemory != nullptr
                           ? NativeReadView(*guestAddress, size)
                           : mReadView(*guestAddress, size);
    if (bytes.size() != size) {
        return std::nullopt;
    }
    return std::pair<std::span<const uint8_t>, uint32_t>{bytes, *guestAddress};
}

bool Sm3dlPicaPhysicalMemoryView::ReadWithGuest(
    uint32_t physicalAddress, std::span<uint8_t> output,
    uint32_t& guestAddressOut) const {
    if (output.empty()) {
        guestAddressOut = 0U;
        return true;
    }
    const auto resolved = ViewWithGuest(physicalAddress, output.size());
    if (resolved.has_value()) {
        std::memcpy(output.data(), resolved->first.data(), output.size());
        guestAddressOut = resolved->second;
        return true;
    }
    if (mNativeMemory != nullptr) {
        if (const auto guestAddress = Translate(physicalAddress, output.size());
            guestAddress.has_value() && NativeReadBytes(*guestAddress, output)) {
            guestAddressOut = *guestAddress;
            return true;
        }
        // Cold fallback: when a physical range spans adjacent NativeA32Memory
        // regions or adjacent physical mappings, read page-by-page so each chunk
        // lies within a single mapped page.
        size_t offset = 0U;
        uint32_t firstGuest = 0U;
        bool ok = true;
        while (offset < output.size()) {
            const uint32_t curPhys =
                physicalAddress + static_cast<uint32_t>(offset);
            const size_t pageRem = 0x1000U - static_cast<size_t>(curPhys & 0xFFFU);
            const size_t chunk = std::min(output.size() - offset, pageRem);
            const auto chunkGuest = Translate(curPhys, chunk);
            if (!chunkGuest.has_value() ||
                !NativeReadBytes(*chunkGuest, output.subspan(offset, chunk))) {
                ok = false;
                break;
            }
            if (offset == 0U) {
                firstGuest = *chunkGuest;
            }
            offset += chunk;
        }
        if (ok) {
            guestAddressOut = firstGuest;
            return true;
        }
    }
    return false;
}

bool Sm3dlPicaPhysicalMemoryView::Read(
    uint32_t physicalAddress, std::span<uint8_t> output) const {
    uint32_t ignoredGuest = 0U;
    return ReadWithGuest(physicalAddress, output, ignoredGuest);
}

Sm3dlPicaCommandBufferReader MakeSm3dlPicaCommandBufferReader(
    const Sm3dlPicaPhysicalMemoryView& view) {
    return [&view](uint32_t physicalAddress, uint32_t byteSize,
                   std::vector<uint32_t>& words, uint32_t& guestAddress) {
        if ((byteSize & 3U) != 0U) return false;
        const size_t wordCount = byteSize / 4U;
        const auto resolved = view.ViewWithGuest(physicalAddress, byteSize);
        if (resolved.has_value()) {
            const auto source = resolved->first;
            if ((reinterpret_cast<uintptr_t>(source.data()) &
                 (alignof(uint32_t) - 1U)) == 0U) {
                const auto* wordPtr =
                    reinterpret_cast<const uint32_t*>(source.data());
                words.assign(wordPtr, wordPtr + wordCount);
            } else {
                words.resize(wordCount);
                std::memcpy(words.data(), source.data(), byteSize);
            }
            guestAddress = resolved->second;
            return true;
        }
        words.resize(wordCount);
        if (view.ReadWithGuest(
                physicalAddress,
                std::span<uint8_t>(reinterpret_cast<uint8_t*>(words.data()),
                                   byteSize),
                guestAddress)) {
            return true;
        }
        words.clear();
        return false;
    };
}

Sm3dlPicaCommandBufferViewReader MakeSm3dlPicaCommandBufferViewReader(
    const Sm3dlPicaPhysicalMemoryView& view) {
    return [&view](uint32_t physicalAddress, uint32_t byteSize,
                   std::span<const uint32_t>& words, uint32_t& guestAddress) {
        if (!view.HasStableViews() || (byteSize & 3U) != 0U) return false;
        const auto resolved = view.ViewWithGuest(physicalAddress, byteSize);
        if (!resolved.has_value()) return false;
        const auto source = resolved->first;
        if ((reinterpret_cast<uintptr_t>(source.data()) &
             (alignof(uint32_t) - 1U)) != 0U) {
            return false;
        }
        words = std::span<const uint32_t>(
            reinterpret_cast<const uint32_t*>(source.data()), byteSize / 4U);
        guestAddress = resolved->second;
        return true;
    };
}

bool Sm3dlPicaPhysicalMemoryView::ReadGuest(
    uint32_t guestAddress, std::span<uint8_t> output) const {
    if (output.empty()) return true;
    const auto source = ViewGuest(guestAddress, output.size());
    if (source.size() == output.size()) {
        std::memcpy(output.data(), source.data(), output.size());
        return true;
    }
    return mNativeMemory != nullptr && NativeReadBytes(guestAddress, output);
}

Sm3dlNativePicaSubmissionQueue::Sm3dlNativePicaSubmissionQueue(
    Sm3dlPicaPhysicalMemoryView memory,
    bool deferGpuBackedDisplayTransfers)
    : mMemory(std::move(memory)),
      mDeferGpuBackedDisplayTransfers(deferGpuBackedDisplayTransfers) {}

Sm3dlNativePicaSubmissionQueue::~Sm3dlNativePicaSubmissionQueue() {
    if (mCommandListBatchDepth > 0U && gBatchLockedQueue == this) {
        mCommandListBatchDepth = 0U;
        gBatchLockedQueue = mPrevBatchLockedQueue;
        mPrevBatchLockedQueue = nullptr;
        mQueueMutex.unlock();
    }
}

void Sm3dlNativePicaSubmissionQueue::SetRuntimeProfilingEnabled(
    bool enabled) {
    BatchAwareQueueLock guard(this, mQueueMutex);
    mRuntimeProfilingEnabled = enabled;
}

void Sm3dlNativePicaSubmissionQueue::SetTexturePayloadTransform(
    TexturePayloadTransform transform) {
    BatchAwareQueueLock guard(this, mQueueMutex);
    mTexturePayloadTransform = std::move(transform);
    mTextureSnapshotCache.clear();
    mTextureSnapshotCacheBytes = 0U;
    mTextureSnapshotL1.clear();
    ClearTextureContentIndexLocked();
}

void Sm3dlNativePicaSubmissionQueue::PublishCountersLocked() noexcept {
    mAtomicCounters.Draws.store(mCounters.Draws, std::memory_order_relaxed);
#if defined(__SWITCH__)
    mAtomicCounters.NanosecondsOrTicks.store(mCountersTicks, std::memory_order_relaxed);
#else
    mAtomicCounters.NanosecondsOrTicks.store(mCounters.Nanoseconds, std::memory_order_relaxed);
#endif
    mAtomicCounters.CopiedBytes.store(mCounters.CopiedBytes, std::memory_order_relaxed);
    mAtomicCounters.HashedBytes.store(mCounters.HashedBytes, std::memory_order_relaxed);
    mAtomicCounters.IndexRangeReuses.store(mCounters.IndexRangeReuses, std::memory_order_relaxed);
}

bool Sm3dlNativePicaSubmissionQueue::IsLockedByCurrentThread() const noexcept {
    return gBatchLockedQueue == this || gHeldQueueLock == this;
}

Sm3dlNativePicaSubmissionQueue::CaptureCounters
Sm3dlNativePicaSubmissionQueue::Counters() const noexcept {
    CaptureCounters counters;
    counters.Draws = mAtomicCounters.Draws.load(std::memory_order_relaxed);
#if defined(__SWITCH__)
    counters.Nanoseconds =
        armTicksToNs(mAtomicCounters.NanosecondsOrTicks.load(std::memory_order_relaxed));
#else
    counters.Nanoseconds =
        mAtomicCounters.NanosecondsOrTicks.load(std::memory_order_relaxed);
#endif
    counters.CopiedBytes = mAtomicCounters.CopiedBytes.load(std::memory_order_relaxed);
    counters.HashedBytes = mAtomicCounters.HashedBytes.load(std::memory_order_relaxed);
    counters.IndexRangeReuses = mAtomicCounters.IndexRangeReuses.load(std::memory_order_relaxed);
    return counters;
}

bool Sm3dlNativePicaSubmissionQueue::IsDynamicVertexBase(uint32_t baseAddress) {
    BatchAwareQueueLock guard(this, mQueueMutex);
    return IsDynamicVertexBaseLocked(baseAddress);
}

Sm3dlPicaSubmissionRuntimeProfile
Sm3dlNativePicaSubmissionQueue::RuntimeProfile() const noexcept {
    BatchAwareQueueLock guard(this, mQueueMutex);
    return mRuntimeProfile;
}

bool Sm3dlNativePicaSubmissionQueue::SubmitHardwareRegisterWrite(
    const Sm3dlPicaHardwareRegisterWrite& write, std::string*) {
    BatchAwareQueueLock guard(this, mQueueMutex);
    mHardwareWrites.push_back(write);
    return true;
}

bool Sm3dlNativePicaSubmissionQueue::ConfirmGlobalCert(
    uint64_t& drawGlobalCert) noexcept {
  return mGlobalCertProbe.Confirm(mMemory, drawGlobalCert);
}

void Sm3dlNativePicaSubmissionQueue::UnlinkGeometryLru(
    GeometrySnapshotCacheMap::value_type* node) noexcept {
  auto* prev = static_cast<GeometrySnapshotCacheMap::value_type*>(
      node->second.LruPrev);
  auto* next = static_cast<GeometrySnapshotCacheMap::value_type*>(
      node->second.LruNext);
  if (prev != nullptr) {
    prev->second.LruNext = next;
  } else if (mGeometryLruHead == node) {
    mGeometryLruHead = next;
  }
  if (next != nullptr) {
    next->second.LruPrev = prev;
  } else if (mGeometryLruTail == node) {
    mGeometryLruTail = prev;
  }
  node->second.LruPrev = nullptr;
  node->second.LruNext = nullptr;
}

void Sm3dlNativePicaSubmissionQueue::AppendGeometryLruTail(
    GeometrySnapshotCacheMap::value_type* node) noexcept {
  node->second.LruPrev = mGeometryLruTail;
  node->second.LruNext = nullptr;
  if (mGeometryLruTail != nullptr) {
    mGeometryLruTail->second.LruNext = node;
  } else {
    mGeometryLruHead = node;
  }
  mGeometryLruTail = node;
}

void Sm3dlNativePicaSubmissionQueue::TouchGeometryLru(
    GeometrySnapshotCacheMap::value_type* node) noexcept {
  if (node->second.LastTouchEpoch == mSubmitEpoch) [[likely]] {
    return;
  }
  node->second.LastTouchEpoch = mSubmitEpoch;
  node->second.LastUsedSequence = ++mGeometrySnapshotSequence;
  // While below the eviction limit (typical gameplay holds a few hundred
  // entries vs the 12,288 cap), avoid relinking doubly-linked LRU pointers
  // across four cache lines on every geometry hit. If the cache ever reaches
  // the limit, RebuildGeometryLru restores exact LastUsedSequence order once
  // before the first eviction.
  if (mGeometrySnapshotCache.size() < kGeometrySnapshotCacheLimit) [[likely]] {
    mGeometryLruDirty = true;
    return;
  }
  if (mGeometryLruDirty) [[unlikely]] {
    RebuildGeometryLru();
    return;
  }
  if (mGeometryLruTail == node) {
    return;
  }
  UnlinkGeometryLru(node);
  AppendGeometryLruTail(node);
}

void Sm3dlNativePicaSubmissionQueue::RebuildGeometryLru() {
  mGeometryLruHead = nullptr;
  mGeometryLruTail = nullptr;
  mGeometryLruDirty = false;
  if (mGeometrySnapshotCache.empty()) {
    return;
  }
  std::vector<GeometrySnapshotCacheMap::value_type*> nodes;
  nodes.reserve(mGeometrySnapshotCache.size());
  for (auto& kv : mGeometrySnapshotCache) {
    kv.second.LruPrev = nullptr;
    kv.second.LruNext = nullptr;
    nodes.push_back(&kv);
  }
  std::sort(nodes.begin(), nodes.end(),
            [](const GeometrySnapshotCacheMap::value_type* left,
               const GeometrySnapshotCacheMap::value_type* right) {
              return left->second.LastUsedSequence <
                     right->second.LastUsedSequence;
            });
  for (auto* node : nodes) {
    AppendGeometryLruTail(node);
  }
}

void Sm3dlNativePicaSubmissionQueue::EvictTextureSnapshotCacheIfNeeded() {
  constexpr size_t kTargetBytes = (kTextureSnapshotCacheMaxBytes * 3U) / 4U;
  constexpr size_t kTargetEntries = (kTextureSnapshotCacheMaxEntries * 3U) / 4U;
  if ((mTextureSnapshotCacheBytes <= kTextureSnapshotCacheMaxBytes &&
       mTextureSnapshotCache.size() <= kTextureSnapshotCacheMaxEntries) ||
      mTextureSnapshotCache.empty()) {
    return;
  }
  struct Candidate {
    uint64_t LastUsedSequence = 0U;
    size_t Bytes = 0U;
    TextureSnapshotCacheMap::iterator Iterator;
  };
  std::vector<Candidate> candidates;
  candidates.reserve(mTextureSnapshotCache.size());
  size_t totalBytes = 0U;
  for (auto it = mTextureSnapshotCache.begin();
       it != mTextureSnapshotCache.end(); ++it) {
    size_t bytes =
        it->second.SourceBytes != nullptr ? it->second.SourceBytes->size() : 0U;
    if (it->second.ResolvedBytes != nullptr &&
        it->second.ResolvedBytes != it->second.SourceBytes) {
      bytes += it->second.ResolvedBytes->size();
    }
    for (const auto& slot : it->second.RecycledPool) {
      if (slot.Bytes != nullptr &&
          slot.Bytes.get() != it->second.SourceBytes.get() &&
          slot.Bytes.get() != it->second.ResolvedBytes.get()) {
        bytes += slot.Bytes->size();
      }
    }
    totalBytes += bytes;
    candidates.push_back({it->second.LastUsedSequence, bytes, it});
  }
  mTextureSnapshotCacheBytes = totalBytes;
  if (mTextureSnapshotCacheBytes <= kTextureSnapshotCacheMaxBytes &&
      mTextureSnapshotCache.size() <= kTextureSnapshotCacheMaxEntries) {
    return;
  }
  std::sort(candidates.begin(), candidates.end(),
            [](const Candidate& lhs, const Candidate& rhs) {
              return lhs.LastUsedSequence < rhs.LastUsedSequence;
            });
  for (const Candidate& candidate : candidates) {
    if (mTextureSnapshotCacheBytes <= kTargetBytes &&
        mTextureSnapshotCache.size() <= kTargetEntries) {
      break;
    }
    const size_t hash = TextureSnapshotKeyHash{}(candidate.Iterator->first);
    mTextureSnapshotL1.Erase(hash, &*candidate.Iterator);
    if (mTextureSnapshotCacheBytes >= candidate.Bytes) {
      mTextureSnapshotCacheBytes -= candidate.Bytes;
    } else {
      mTextureSnapshotCacheBytes = 0U;
    }
    mTextureSnapshotCache.erase(candidate.Iterator);
  }
}

void Sm3dlNativePicaSubmissionQueue::ClearGeometryContentIndexLocked() noexcept {
  mGeometryContentIndex.clear();
  mGeometryContentIndexEntries = 0U;
  mGeometryContentIndexBytes = 0U;
}

void Sm3dlNativePicaSubmissionQueue::ClearTextureContentIndexLocked() noexcept {
  mTextureContentIndex.clear();
  mTextureContentIndexEntries = 0U;
  mTextureContentIndexBytes = 0U;
}

void Sm3dlNativePicaSubmissionQueue::EvictGeometryContentIndexIfNeededLocked() noexcept {
  if ((mGeometryContentIndexEntries <= kGeometryContentIndexMaxEntries &&
       mGeometryContentIndexBytes <= kGeometryContentIndexMaxBytes) ||
      mGeometryContentIndex.empty()) {
    return;
  }
  const size_t targetEntries = (kGeometryContentIndexMaxEntries * 3U) / 4U;
  const size_t targetBytes = (kGeometryContentIndexMaxBytes * 3U) / 4U;
  struct EvictRef {
    uint64_t LastUsedSequence = 0U;
    GeometryContentIndexKey Key{};
    const uint8_t* DataPtr = nullptr;
    size_t Size = 0U;
  };
  std::vector<EvictRef> refs;
  refs.reserve(mGeometryContentIndexEntries);
  for (const auto& [k, vec] : mGeometryContentIndex) {
    for (const auto& entry : vec) {
      const auto span = entry.ResolvedSpan();
      refs.push_back({entry.LastUsedSequence, k, span.data(), span.size()});
    }
  }
  std::sort(refs.begin(), refs.end(),
            [](const EvictRef& a, const EvictRef& b) {
              return a.LastUsedSequence < b.LastUsedSequence;
            });
  for (const auto& ref : refs) {
    if (mGeometryContentIndexEntries <= targetEntries &&
        mGeometryContentIndexBytes <= targetBytes) {
      break;
    }
    auto it = mGeometryContentIndex.find(ref.Key);
    if (it == mGeometryContentIndex.end()) {
      continue;
    }
    auto& vec = it->second;
    for (size_t i = 0U; i < vec.size(); ++i) {
      const auto span = vec[i].ResolvedSpan();
      if (span.data() == ref.DataPtr && span.size() == ref.Size) {
        if (mGeometryContentIndexEntries > 0U) --mGeometryContentIndexEntries;
        mGeometryContentIndexBytes =
            mGeometryContentIndexBytes >= span.size()
                ? (mGeometryContentIndexBytes - span.size())
                : 0U;
        vec[i] = std::move(vec.back());
        vec.pop_back();
        break;
      }
    }
    if (vec.empty()) {
      mGeometryContentIndex.erase(it);
    }
  }
}

Sm3dlNativePicaSubmissionQueue::GeometryContentAlias*
Sm3dlNativePicaSubmissionQueue::FindGeometryContentAliasLocked(
    std::span<const uint8_t> source) noexcept {
  if (source.empty() || mGeometryContentIndex.empty()) {
    return nullptr;
  }
  const GeometryContentIndexKey key{
      source.size(), ComputeSm3dlPicaContentFingerprint(source)};
  const auto it = mGeometryContentIndex.find(key);
  if (it == mGeometryContentIndex.end()) {
    return nullptr;
  }
  for (auto& candidate : it->second) {
    const auto candSpan = candidate.ResolvedSpan();
    if (candSpan.size() == source.size() &&
        std::memcmp(candSpan.data(), source.data(), source.size()) == 0) {
      candidate.LastUsedSequence = ++mGeometryContentIndexSequence;
      return &candidate;
    }
  }
  return nullptr;
}

void Sm3dlNativePicaSubmissionQueue::RecordGeometryContentAliasLocked(
    const GeometryContentAlias& alias) {
  const auto span = alias.ResolvedSpan();
  if (span.empty() || span.size() > kGeometryContentIndexMaxBytes / 2U) {
    return;
  }
  const GeometryContentIndexKey key{
      span.size(), ComputeSm3dlPicaContentFingerprint(span)};
  auto& vec = mGeometryContentIndex[key];
  for (auto& existing : vec) {
    const auto exSpan = existing.ResolvedSpan();
    if (exSpan.size() == span.size() &&
        std::memcmp(exSpan.data(), span.data(), span.size()) == 0) {
      existing.LastUsedSequence = ++mGeometryContentIndexSequence;
      if (alias.ContentHashValid && !existing.ContentHashValid) {
        existing.ContentHash = alias.ContentHash;
        existing.ContentHashValid = true;
      }
      if (alias.IndexRangeKind != 0U && existing.IndexRangeKind == 0U) {
        existing.IndexRangeKind = alias.IndexRangeKind;
        existing.IndexMinimum = alias.IndexMinimum;
        existing.IndexMaximum = alias.IndexMaximum;
      }
      if (alias.SharedBackingVersion != 0U &&
          existing.SharedBackingVersion == 0U &&
          alias.ContentVersion == existing.ContentVersion) {
        existing.Bytes = alias.Bytes;
        existing.SharedByteOffset = alias.SharedByteOffset;
        existing.SharedByteSize = alias.SharedByteSize;
        existing.SharedBackingVersion = alias.SharedBackingVersion;
      }
      return;
    }
  }
  GeometryContentAlias stored = alias;
  stored.LastUsedSequence = ++mGeometryContentIndexSequence;
  if (vec.size() >= kGeometryContentIndexMaxBucketEntries) {
    size_t oldestIdx = 0U;
    for (size_t i = 1U; i < vec.size(); ++i) {
      if (vec[i].LastUsedSequence < vec[oldestIdx].LastUsedSequence) {
        oldestIdx = i;
      }
    }
    const size_t oldSize = vec[oldestIdx].ResolvedSpan().size();
    mGeometryContentIndexBytes =
        mGeometryContentIndexBytes >= oldSize
            ? (mGeometryContentIndexBytes - oldSize)
            : 0U;
    mGeometryContentIndexBytes += span.size();
    vec[oldestIdx] = std::move(stored);
  } else {
    vec.push_back(std::move(stored));
    ++mGeometryContentIndexEntries;
    mGeometryContentIndexBytes += span.size();
  }
  EvictGeometryContentIndexIfNeededLocked();
}

void Sm3dlNativePicaSubmissionQueue::UpdateGeometryContentAliasIndexRangeLocked(
    std::span<const uint8_t> bytes, uint8_t rangeKind, uint32_t minIdx,
    uint32_t maxIdx) noexcept {
  if (bytes.empty() || rangeKind == 0U || mGeometryContentIndex.empty()) {
    return;
  }
  const GeometryContentIndexKey key{
      bytes.size(), ComputeSm3dlPicaContentFingerprint(bytes)};
  const auto it = mGeometryContentIndex.find(key);
  if (it == mGeometryContentIndex.end()) {
    return;
  }
  for (auto& candidate : it->second) {
    const auto candSpan = candidate.ResolvedSpan();
    if (candSpan.size() == bytes.size() &&
        (candSpan.data() == bytes.data() ||
         std::memcmp(candSpan.data(), bytes.data(), bytes.size()) == 0)) {
      candidate.IndexRangeKind = rangeKind;
      candidate.IndexMinimum = minIdx;
      candidate.IndexMaximum = maxIdx;
      return;
    }
  }
}

uint64_t Sm3dlNativePicaSubmissionQueue::ResolveSpanSliceContentVersionLocked(
    const VertexSpanEntry& span, uint32_t sliceOffset, uint32_t byteSize) {
  if (sliceOffset == 0U && byteSize == span.ByteSize) {
    return span.ContentVersion;
  }
  const uint32_t backingOffset = span.BackingOffset + sliceOffset;
  if (span.Bytes == nullptr || byteSize == 0U ||
      uint64_t{backingOffset} + byteSize > span.Bytes->size()) {
    return span.ContentVersion;
  }
  const std::span<const uint8_t> sliceSpan(span.Bytes->data() + backingOffset,
                                           byteSize);
  if (GeometryContentAlias* alias = FindGeometryContentAliasLocked(sliceSpan)) {
    return alias->ContentVersion;
  }
  uint64_t sliceVersion = mNextGeometryContentVersion++;
  if (mNextGeometryContentVersion == 0U) {
    mNextGeometryContentVersion = 1U;
  }
  GeometryContentAlias sliceAlias;
  sliceAlias.Bytes = span.Bytes;
  sliceAlias.SharedByteOffset = backingOffset;
  sliceAlias.SharedByteSize = byteSize;
  sliceAlias.SharedBackingVersion = span.SharedBackingVersion;
  sliceAlias.ContentVersion = sliceVersion;
  RecordGeometryContentAliasLocked(sliceAlias);
  return sliceVersion;
}

bool Sm3dlNativePicaSubmissionQueue::FindVertexSpanRelocationLocked(
    uint32_t baseAddr, uint32_t spanStart, std::span<const uint8_t> source,
    VertexSpanEntry& outSpan) {
  if (source.empty()) {
    return false;
  }
  if (GeometryContentAlias* alias = FindGeometryContentAliasLocked(source)) {
    outSpan.Bytes = alias->Bytes;
    outSpan.BackingOffset = alias->SharedByteOffset;
    outSpan.ByteSize = static_cast<uint32_t>(source.size());
    outSpan.ContentVersion = alias->ContentVersion;
    outSpan.SharedBackingVersion = alias->SharedBackingVersion;
    return true;
  }
  if (mVertexSpanCache.empty() || spanStart < baseAddr) {
    return false;
  }
  const uint32_t relOffset = spanStart - baseAddr;
  size_t scanned = 0U;
  constexpr size_t kMaxSpansToScan = 64U;
  for (const auto& [otherBase, spans] : mVertexSpanCache) {
    (void)otherBase;
    for (const auto& other : spans) {
      if (++scanned > kMaxSpansToScan) {
        return false;
      }
      if (other.Bytes == nullptr || other.ByteSize < source.size() ||
          relOffset < other.BaseRelativeOffset) {
        continue;
      }
      const uint64_t delta = relOffset - other.BaseRelativeOffset;
      if (delta + source.size() > other.ByteSize) {
        continue;
      }
      const uint32_t subOffset =
          other.BackingOffset + static_cast<uint32_t>(delta);
      if (uint64_t{subOffset} + source.size() > other.Bytes->size()) {
        continue;
      }
      const uint8_t* const candPtr = other.Bytes->data() + subOffset;
      if (source.size() >= 8U) {
        uint64_t wCand = 0U;
        uint64_t wSrc = 0U;
        std::memcpy(&wCand, candPtr, 8U);
        std::memcpy(&wSrc, source.data(), 8U);
        if (wCand != wSrc) {
          continue;
        }
      }
      if (std::memcmp(candPtr, source.data(), source.size()) != 0) {
        continue;
      }
      outSpan.Bytes = other.Bytes;
      outSpan.BackingOffset = subOffset;
      outSpan.ByteSize = static_cast<uint32_t>(source.size());
      outSpan.SharedBackingVersion = other.SharedBackingVersion;
      if (subOffset == other.BackingOffset &&
          source.size() == other.ByteSize) {
        outSpan.ContentVersion = other.ContentVersion;
      } else {
        outSpan.ContentVersion = mNextGeometryContentVersion++;
        if (mNextGeometryContentVersion == 0U) {
          mNextGeometryContentVersion = 1U;
        }
      }
      GeometryContentAlias subAlias;
      subAlias.Bytes = outSpan.Bytes;
      subAlias.SharedByteOffset = outSpan.BackingOffset;
      subAlias.SharedByteSize = outSpan.ByteSize;
      subAlias.SharedBackingVersion = outSpan.SharedBackingVersion;
      subAlias.ContentVersion = outSpan.ContentVersion;
      RecordGeometryContentAliasLocked(subAlias);
      return true;
    }
  }
  return false;
}

void Sm3dlNativePicaSubmissionQueue::EvictTextureContentIndexIfNeededLocked() noexcept {
  if ((mTextureContentIndexEntries <= kTextureContentIndexMaxEntries &&
       mTextureContentIndexBytes <= kTextureContentIndexMaxBytes) ||
      mTextureContentIndex.empty()) {
    return;
  }
  const size_t targetEntries = (kTextureContentIndexMaxEntries * 3U) / 4U;
  const size_t targetBytes = (kTextureContentIndexMaxBytes * 3U) / 4U;
  struct EvictRef {
    uint64_t LastUsedSequence = 0U;
    TextureContentIndexKey Key{};
    const uint8_t* DataPtr = nullptr;
    size_t Size = 0U;
  };
  std::vector<EvictRef> refs;
  refs.reserve(mTextureContentIndexEntries);
  for (const auto& [k, vec] : mTextureContentIndex) {
    for (const auto& entry : vec) {
      if (entry.Bytes != nullptr) {
        refs.push_back({entry.LastUsedSequence, k, entry.Bytes->data(),
                        entry.Bytes->size()});
      }
    }
  }
  std::sort(refs.begin(), refs.end(),
            [](const EvictRef& a, const EvictRef& b) {
              return a.LastUsedSequence < b.LastUsedSequence;
            });
  for (const auto& ref : refs) {
    if (mTextureContentIndexEntries <= targetEntries &&
        mTextureContentIndexBytes <= targetBytes) {
      break;
    }
    auto it = mTextureContentIndex.find(ref.Key);
    if (it == mTextureContentIndex.end()) {
      continue;
    }
    auto& vec = it->second;
    for (size_t i = 0U; i < vec.size(); ++i) {
      if (vec[i].Bytes != nullptr &&
          vec[i].Bytes->data() == ref.DataPtr &&
          vec[i].Bytes->size() == ref.Size) {
        if (mTextureContentIndexEntries > 0U) --mTextureContentIndexEntries;
        mTextureContentIndexBytes =
            mTextureContentIndexBytes >= ref.Size
                ? (mTextureContentIndexBytes - ref.Size)
                : 0U;
        vec[i] = std::move(vec.back());
        vec.pop_back();
        break;
      }
    }
    if (vec.empty()) {
      mTextureContentIndex.erase(it);
    }
  }
}

Sm3dlNativePicaSubmissionQueue::TextureContentAlias*
Sm3dlNativePicaSubmissionQueue::FindTextureContentAliasLocked(
    uint8_t format, size_t baseLevelBytes,
    std::span<const uint8_t> source) noexcept {
  if (source.empty() || mTextureContentIndex.empty()) {
    return nullptr;
  }
  const TextureContentIndexKey key{
      source.size(), baseLevelBytes,
      ComputeSm3dlPicaContentFingerprint(source), format};
  const auto it = mTextureContentIndex.find(key);
  if (it == mTextureContentIndex.end()) {
    return nullptr;
  }
  for (auto& candidate : it->second) {
    if (candidate.Bytes != nullptr &&
        candidate.Bytes->size() == source.size() &&
        std::memcmp(candidate.Bytes->data(), source.data(),
                    source.size()) == 0) {
      candidate.LastUsedSequence = ++mTextureContentIndexSequence;
      return &candidate;
    }
  }
  return nullptr;
}

void Sm3dlNativePicaSubmissionQueue::RecordTextureContentAliasLocked(
    uint8_t format, size_t baseLevelBytes, const TextureContentAlias& alias) {
  if (alias.Bytes == nullptr || alias.Bytes->empty() ||
      alias.Bytes->size() > kTextureContentIndexMaxBytes / 2U) {
    return;
  }
  const std::span<const uint8_t> span(*alias.Bytes);
  const TextureContentIndexKey key{
      span.size(), baseLevelBytes,
      ComputeSm3dlPicaContentFingerprint(span), format};
  auto& vec = mTextureContentIndex[key];
  for (auto& existing : vec) {
    if (existing.Bytes != nullptr &&
        existing.Bytes->size() == span.size() &&
        std::memcmp(existing.Bytes->data(), span.data(), span.size()) == 0) {
      existing.LastUsedSequence = ++mTextureContentIndexSequence;
      if (existing.PageHashes == nullptr && alias.PageHashes != nullptr) {
        existing.PageHashes = alias.PageHashes;
      }
      return;
    }
  }
  TextureContentAlias stored = alias;
  stored.LastUsedSequence = ++mTextureContentIndexSequence;
  if (vec.size() >= kTextureContentIndexMaxBucketEntries) {
    size_t oldestIdx = 0U;
    for (size_t i = 1U; i < vec.size(); ++i) {
      if (vec[i].LastUsedSequence < vec[oldestIdx].LastUsedSequence) {
        oldestIdx = i;
      }
    }
    const size_t oldSize =
        vec[oldestIdx].Bytes != nullptr ? vec[oldestIdx].Bytes->size() : 0U;
    mTextureContentIndexBytes =
        mTextureContentIndexBytes >= oldSize
            ? (mTextureContentIndexBytes - oldSize)
            : 0U;
    mTextureContentIndexBytes += span.size();
    vec[oldestIdx] = std::move(stored);
  } else {
    vec.push_back(std::move(stored));
    ++mTextureContentIndexEntries;
    mTextureContentIndexBytes += span.size();
  }
  EvictTextureContentIndexIfNeededLocked();
}

void Sm3dlNativePicaSubmissionQueue::EraseTextureContentAliasByBytesLocked(
    uint8_t format, size_t baseLevelBytes,
    const std::vector<uint8_t>& bytes) noexcept {
  if (bytes.empty() || mTextureContentIndex.empty()) {
    return;
  }
  const std::span<const uint8_t> span(bytes);
  const TextureContentIndexKey key{
      span.size(), baseLevelBytes,
      ComputeSm3dlPicaContentFingerprint(span), format};
  auto it = mTextureContentIndex.find(key);
  if (it == mTextureContentIndex.end()) {
    return;
  }
  auto& vec = it->second;
  for (size_t i = 0U; i < vec.size(); ++i) {
    if (vec[i].Bytes != nullptr &&
        vec[i].Bytes->data() == bytes.data()) {
      if (mTextureContentIndexEntries > 0U) {
        --mTextureContentIndexEntries;
      }
      mTextureContentIndexBytes =
          mTextureContentIndexBytes >= bytes.size()
              ? (mTextureContentIndexBytes - bytes.size())
              : 0U;
      vec[i] = std::move(vec.back());
      vec.pop_back();
      break;
    }
  }
  if (vec.empty()) {
    mTextureContentIndex.erase(it);
  }
}

bool Sm3dlNativePicaSubmissionQueue::CaptureGeometryResource(
    Sm3dlPicaResourceKind kind, uint8_t slot, uint32_t physicalAddress,
    uint32_t firstElement, size_t byteCount, uint64_t &drawGlobalCert,
    size_t l1SetMask, CertStampBatch &certStamps,
    Sm3dlPicaSmallVector<Sm3dlPicaResourceSnapshot, 8> &resources,
    std::string *error, GeometrySnapshotCacheEntry **entryOut,
    uint32_t vertexBaseAddress, bool allowDefer, size_t stagedDrawIndex) {
  const GeometrySnapshotKey key{kind, slot, physicalAddress, byteCount};
  const size_t l1Set = GeometrySnapshotKeyHash{}(key) & l1SetMask;
  GeometrySnapshotCacheMap::value_type* cachedNode =
      mGeometrySnapshotL1.Find(l1Set, key);
  if (cachedNode == nullptr) {
    auto cached = mGeometrySnapshotCache.find(key);
    if (cached != mGeometrySnapshotCache.end()) {
      cachedNode = &*cached;
      mGeometrySnapshotL1.Insert(l1Set, cachedNode);
    }
  }
  const uint64_t certBefore = byteCount > 0U ? drawGlobalCert : 0U;
  if (certBefore != 0U && cachedNode != nullptr &&
      cachedNode->second.Bytes != nullptr &&
      cachedNode->second.ResolvedSpan().size() == byteCount &&
      cachedNode->second.LastVerifiedGlobalCert == certBefore) [[likely]] {
    if (mRuntimeProfilingEnabled) {
      ++mRuntimeProfile.GeometrySnapshotVersionHits;
      ++mRuntimeProfile.GeometrySnapshotCacheHits;
    }
    TouchGeometryLru(cachedNode);
    if (entryOut != nullptr) *entryOut = &cachedNode->second;

    resources.emplace_back(kind, slot, physicalAddress, firstElement,
                           cachedNode->second.Bytes,
                           cachedNode->second.ContentVersion,
                           cachedNode->second.SharedByteOffset,
                           cachedNode->second.SharedByteSize,
                           cachedNode->second.SharedBackingVersion);
    return true;
  }
  uint32_t resolvedGuestAddr = 0U;
  bool hasResolvedGuestAddr = false;
  std::optional<uint64_t> sourceWriteGeneration;
  if (byteCount > 0U && !mMemory.HasPhysicalAliases()) {
    if (cachedNode != nullptr && cachedNode->second.HasCachedGuestAddress) {
      resolvedGuestAddr = cachedNode->second.CachedGuestAddress;
      hasResolvedGuestAddr = true;
      sourceWriteGeneration =
          mMemory.RangeWriteGenerationGuest(resolvedGuestAddr, byteCount);
    } else if (mMemory.TranslateSingleGuest(physicalAddress, byteCount,
                                            resolvedGuestAddr)) {
      hasResolvedGuestAddr = true;
      if (cachedNode != nullptr) {
        cachedNode->second.CachedGuestAddress = resolvedGuestAddr;
        cachedNode->second.HasCachedGuestAddress = true;
      }
      sourceWriteGeneration =
          mMemory.RangeWriteGenerationGuest(resolvedGuestAddr, byteCount);
    } else {
      sourceWriteGeneration =
          mMemory.RangeWriteGeneration(physicalAddress, byteCount);
    }
  } else {
    sourceWriteGeneration = SnapshotWriteGeneration(physicalAddress, byteCount);
  }
  if (mMemory.HasNativeMemory() && byteCount > 0U &&
      cachedNode != nullptr && cachedNode->second.Bytes != nullptr &&
      cachedNode->second.ResolvedSpan().size() == byteCount &&
      sourceWriteGeneration.has_value() &&
      cachedNode->second.SourceWriteGeneration == *sourceWriteGeneration) {
    const bool isDynamicBase =
        kind == Sm3dlPicaResourceKind::VertexLoader &&
        vertexBaseAddress != 0U &&
        IsDynamicVertexBaseLocked(vertexBaseAddress);
    const bool isFalseSharing = IsCertFalseSharingLocked(
        cachedNode->second.LastFalseShareEpoch,
        cachedNode->second.RecentFalseShares);
    if (certBefore != 0U && !isDynamicBase && !isFalseSharing &&
        RegisterGpuCertPagesLocked(physicalAddress, byteCount,
                                   hasResolvedGuestAddr, resolvedGuestAddr)) {
      certStamps.Add(&cachedNode->second.LastVerifiedGlobalCert);
    }
    if (mRuntimeProfilingEnabled) {
      ++mRuntimeProfile.GeometrySnapshotVersionHits;
      ++mRuntimeProfile.GeometrySnapshotCacheHits;
    }
    TouchGeometryLru(cachedNode);
    if (entryOut != nullptr) *entryOut = &cachedNode->second;

    resources.emplace_back(kind, slot, physicalAddress, firstElement,
                           cachedNode->second.Bytes,
                           cachedNode->second.ContentVersion,
                           cachedNode->second.SharedByteOffset,
                           cachedNode->second.SharedByteSize,
                           cachedNode->second.SharedBackingVersion);
    return true;
  }

  // First-time VertexLoader cache miss: try zero-copy hit against an already
  // coalesced backing vertex buffer, or defer into batch coalescing when inside
  // a PICA command list so overlapping sub-meshes share one copy and one GPU upload.
  if (cachedNode == nullptr && kind == Sm3dlPicaResourceKind::VertexLoader &&
      byteCount > 0U && byteCount <= kMaxVertexSpanBytes &&
      vertexBaseAddress != 0U) {
    const bool isDynamic = IsDynamicVertexBaseLocked(vertexBaseAddress);
    if (!isDynamic) {
      if (TryHitVertexSpanCacheLocked(vertexBaseAddress, slot, physicalAddress,
                                      firstElement, byteCount, l1SetMask,
                                      resources)) {
        return true;
      }
      if (allowDefer) {
        std::optional<std::span<const uint8_t>> mapped;
        if (hasResolvedGuestAddr && mMemory.HasNativeMemory() &&
            !mMemory.HasPhysicalAliases()) {
          const auto span = mMemory.ViewGuest(resolvedGuestAddr, byteCount);
          if (span.size() == byteCount) {
            mapped = span;
          }
        } else {
          mapped = mMemory.View(physicalAddress, byteCount);
        }
        if (!mapped.has_value()) {
          SetError(error, "PICA vertex loader is outside mapped guest memory");
          return false;
        }
        const size_t resourceIndex = resources.size();
        auto &placeholder = resources.emplace_back();
        placeholder.Kind = kind;
        placeholder.Slot = slot;
        placeholder.PhysicalAddress = physicalAddress;
        placeholder.FirstElement = firstElement;
        mDeferredVertexCaptures.push_back(DeferredVertexCapture{
            stagedDrawIndex,
            resourceIndex,
            vertexBaseAddress,
            physicalAddress,
            static_cast<uint32_t>(byteCount),
            firstElement,
            slot,
        });
        return true;
      }
    }
  }

  std::optional<std::span<const uint8_t>> source;
  if (hasResolvedGuestAddr && byteCount > 0U && mMemory.HasNativeMemory() &&
      !mMemory.HasPhysicalAliases()) {
    const auto span = mMemory.ViewGuest(resolvedGuestAddr, byteCount);
    if (span.size() == byteCount) {
      source = span;
    }
  } else {
    source = mMemory.View(physicalAddress, byteCount);
  }
  if (!source.has_value()) {
    SetError(error, kind == Sm3dlPicaResourceKind::IndexBuffer
                        ? "PICA index buffer is outside mapped guest memory"
                        : "PICA vertex loader is outside mapped guest memory");
    return false;
  }

  const bool cacheEntryAvailable = cachedNode != nullptr;
  const std::span<const uint8_t> cachedSpan =
      cacheEntryAvailable ? cachedNode->second.ResolvedSpan()
                          : std::span<const uint8_t>{};
  const bool versionHit =
      cacheEntryAvailable && cachedNode->second.Bytes != nullptr &&
      cachedSpan.size() == source->size() &&
      sourceWriteGeneration.has_value() &&
      cachedNode->second.SourceWriteGeneration == *sourceWriteGeneration;
  const bool compared = cacheEntryAvailable && !versionHit;
  const bool contentMatch =
      compared &&
      ((cachedNode->second.Bytes != nullptr &&
        cachedSpan.size() == source->size() &&
        std::memcmp(cachedSpan.data(), source->data(),
                    source->size()) == 0) ||
       (cachedNode->second.Bytes == nullptr &&
        cachedNode->second.ContentHash == HashSnapshotBytes(*source)));
  const bool cacheHit =
      versionHit || contentMatch;
  if (compared && cachedNode->second.Bytes == nullptr) mCounters.HashedBytes += source->size();
  if (mRuntimeProfilingEnabled) {
    if (versionHit) {
      ++mRuntimeProfile.GeometrySnapshotVersionHits;
    } else {
      ++mRuntimeProfile.GeometrySnapshotVersionMisses;
    }
    if (compared) {
      mRuntimeProfile.GeometrySnapshotComparedBytes += source->size();
    }
    if (cacheHit) {
      ++mRuntimeProfile.GeometrySnapshotCacheHits;
    }
  }
  if (!cacheHit) {
    GeometryContentAlias* relocationAlias =
        !source->empty() ? FindGeometryContentAliasLocked(*source) : nullptr;
    // A previously cached VertexLoader whose bytes actually mutated indicates
    // either an occasional area-swap heap reuse (re-coalesce cleanly) or a
    // per-frame streaming vertex buffer (demote while mutating frequently).
    // When the bytes resolve cleanly via a memcmp-verified relocation alias of
    // known static content, skip RecordVertexBaseMutationLocked so ping-pong
    // stage heaps never trip dynamic demotion.
    if (cacheEntryAvailable && kind == Sm3dlPicaResourceKind::VertexLoader) {
      const uint32_t dynBase = vertexBaseAddress != 0U
                                   ? vertexBaseAddress
                                   : cachedNode->second.VertexBaseAddress;
      if (dynBase != 0U) {
        if (relocationAlias == nullptr) {
          RecordVertexBaseMutationLocked(dynBase);
        }
        InvalidateVertexSpanForRangeLocked(dynBase, physicalAddress, byteCount);
        if (relocationAlias == nullptr && allowDefer && entryOut == nullptr &&
            vertexBaseAddress != 0U && byteCount > 0U &&
            byteCount <= kMaxVertexSpanBytes &&
            !IsDynamicVertexBaseLocked(dynBase)) {
          const size_t resourceIndex = resources.size();
          auto &placeholder = resources.emplace_back();
          placeholder.Kind = kind;
          placeholder.Slot = slot;
          placeholder.PhysicalAddress = physicalAddress;
          placeholder.FirstElement = firstElement;
          mDeferredVertexCaptures.push_back(DeferredVertexCapture{
              stagedDrawIndex,
              resourceIndex,
              vertexBaseAddress,
              physicalAddress,
              static_cast<uint32_t>(byteCount),
              firstElement,
              slot,
          });
          return true;
        }
      }
    }
    if (mRuntimeProfilingEnabled) {
      if (relocationAlias != nullptr) {
        ++mRuntimeProfile.GeometrySnapshotCacheHits;
        mRuntimeProfile.GeometrySnapshotComparedBytes += source->size();
      } else {
        ++mRuntimeProfile.GeometrySnapshotCacheMisses;
        mRuntimeProfile.GeometrySnapshotCopiedBytes += source->size();
      }
    }
    if (cachedNode == nullptr &&
        mGeometrySnapshotCache.size() >= kGeometrySnapshotCacheLimit) {
      if (mGeometryLruDirty) {
        RebuildGeometryLru();
      }
      if (mGeometryLruHead != nullptr) {
        auto* oldestNode = mGeometryLruHead;
        const GeometrySnapshotKey evictedKey = oldestNode->first;
        const size_t evictedHash = GeometrySnapshotKeyHash{}(evictedKey);
        UnlinkGeometryLru(oldestNode);
        mGeometrySnapshotL1.Erase(evictedHash, oldestNode);
        mGeometrySnapshotCache.erase(evictedKey);
      }
    }
    const bool isDynamicBase =
        kind == Sm3dlPicaResourceKind::VertexLoader &&
        vertexBaseAddress != 0U &&
        IsDynamicVertexBaseLocked(vertexBaseAddress);
    const bool isDynamicMiss =
        relocationAlias == nullptr && (cacheEntryAvailable || isDynamicBase);
    GeometrySnapshotCacheEntry entry;
    if (relocationAlias != nullptr) {
      entry.Bytes = relocationAlias->Bytes;
      entry.SharedByteOffset = relocationAlias->SharedByteOffset;
      entry.SharedByteSize = relocationAlias->SharedByteSize;
      entry.SharedBackingVersion = relocationAlias->SharedBackingVersion;
      entry.ContentVersion = relocationAlias->ContentVersion;
      entry.IndexRangeKind = relocationAlias->IndexRangeKind;
      entry.IndexMinimum = relocationAlias->IndexMinimum;
      entry.IndexMaximum = relocationAlias->IndexMaximum;
      if (relocationAlias->ContentHashValid) {
        entry.ContentHash = relocationAlias->ContentHash;
        entry.ContentHashValid = true;
      } else if (mLeanCapture) {
        entry.ContentHashValid = false;
      } else {
        entry.ContentHash = HashSnapshotBytes(*source);
        entry.ContentHashValid = true;
        mCounters.HashedBytes += source->size();
        relocationAlias->ContentHash = entry.ContentHash;
        relocationAlias->ContentHashValid = true;
      }
    } else {
      {
        auto alloc = (isDynamicMiss ? mDynamicGeometryArena : mStaticGeometryArena)
                         .Allocate(*source);
        entry.Bytes = std::move(alloc.Bytes);
        entry.SharedByteOffset = alloc.Offset;
        entry.SharedByteSize = alloc.Size;
        entry.SharedBackingVersion = 0U;
      }
      mCounters.CopiedBytes += source->size();
      if (mLeanCapture) {
        // Only a savestate reads it (CaptureState hashes the bytes then).
        entry.ContentHashValid = false;
      } else {
        entry.ContentHash = HashSnapshotBytes(*source);
        mCounters.HashedBytes += source->size();
      }
      entry.ContentVersion = mNextGeometryContentVersion++;
      if (mNextGeometryContentVersion == 0U) {
        mNextGeometryContentVersion = 1U;
      }
      if (!isDynamicBase && !source->empty()) {
        GeometryContentAlias freshAlias;
        freshAlias.Bytes = entry.Bytes;
        freshAlias.SharedByteOffset = entry.SharedByteOffset;
        freshAlias.SharedByteSize = entry.SharedByteSize;
        freshAlias.SharedBackingVersion = entry.SharedBackingVersion;
        freshAlias.ContentVersion = entry.ContentVersion;
        freshAlias.ContentHash = entry.ContentHash;
        freshAlias.ContentHashValid = entry.ContentHashValid;
        RecordGeometryContentAliasLocked(freshAlias);
      }
    }
    entry.VertexBaseAddress = vertexBaseAddress;
    entry.SourceWriteGeneration = sourceWriteGeneration.value_or(0U);
    entry.LastVerifiedGlobalCert = 0U;
    if (hasResolvedGuestAddr) {
      entry.CachedGuestAddress = resolvedGuestAddr;
      entry.HasCachedGuestAddress = true;
    } else {
      uint32_t guestAddr = 0U;
      if (mMemory.TranslateSingleGuest(physicalAddress, byteCount, guestAddr)) {
        entry.CachedGuestAddress = guestAddr;
        entry.HasCachedGuestAddress = true;
        resolvedGuestAddr = guestAddr;
        hasResolvedGuestAddr = true;
      }
    }
    if (cachedNode != nullptr) {
      if (!mGeometryLruDirty) {
        UnlinkGeometryLru(cachedNode);
        cachedNode->second = std::move(entry);
        AppendGeometryLruTail(cachedNode);
      } else {
        cachedNode->second = std::move(entry);
      }
    } else {
      auto [inserted, _] =
          mGeometrySnapshotCache.emplace(key, std::move(entry));
      cachedNode = &*inserted;
      if (!mGeometryLruDirty) {
        AppendGeometryLruTail(cachedNode);
      }
      mGeometrySnapshotL1.Insert(l1Set, cachedNode);
    }
    // Never register pages for a dynamic mutation miss: keeping streaming
    // vertex/index buffers untracked lets Core 0 write them at full speed
    // without triggering one-shot traps that invalidate static GPU certs.
    if (certBefore != 0U && sourceWriteGeneration.has_value() &&
        !isDynamicMiss &&
        RegisterGpuCertPagesLocked(physicalAddress, byteCount,
                                   hasResolvedGuestAddr, resolvedGuestAddr)) {
      certStamps.Add(&cachedNode->second.LastVerifiedGlobalCert);
    }
  } else {
    if (cachedNode->second.Bytes == nullptr) {
      auto alloc = mStaticGeometryArena.Allocate(*source);
      cachedNode->second.Bytes = std::move(alloc.Bytes);
      cachedNode->second.SharedByteOffset = alloc.Offset;
      cachedNode->second.SharedByteSize = alloc.Size;
      cachedNode->second.SharedBackingVersion = 0U;
      mCounters.CopiedBytes += source->size();
    }
    if (cachedNode->second.VertexBaseAddress == 0U && vertexBaseAddress != 0U) {
      cachedNode->second.VertexBaseAddress = vertexBaseAddress;
    }
    if (compared && contentMatch) {
      RecordCertFalseShareLocked(cachedNode->second.LastFalseShareEpoch,
                                 cachedNode->second.RecentFalseShares);
    }
    cachedNode->second.SourceWriteGeneration = sourceWriteGeneration.value_or(0U);
    cachedNode->second.LastVerifiedGlobalCert = 0U;
    const bool isDynamicBase =
        kind == Sm3dlPicaResourceKind::VertexLoader &&
        vertexBaseAddress != 0U &&
        IsDynamicVertexBaseLocked(vertexBaseAddress);
    const bool isFalseSharing = IsCertFalseSharingLocked(
        cachedNode->second.LastFalseShareEpoch,
        cachedNode->second.RecentFalseShares);
    if (certBefore != 0U && sourceWriteGeneration.has_value() &&
        !isDynamicBase && !isFalseSharing &&
        RegisterGpuCertPagesLocked(physicalAddress, byteCount,
                                   hasResolvedGuestAddr, resolvedGuestAddr)) {
      certStamps.Add(&cachedNode->second.LastVerifiedGlobalCert);
    }
  }
  TouchGeometryLru(cachedNode);
  if (entryOut != nullptr) *entryOut = &cachedNode->second;

  resources.emplace_back(kind, slot, physicalAddress, firstElement,
                         cachedNode->second.Bytes,
                         cachedNode->second.ContentVersion,
                         cachedNode->second.SharedByteOffset,
                         cachedNode->second.SharedByteSize,
                         cachedNode->second.SharedBackingVersion);
  return true;
}

bool Sm3dlNativePicaSubmissionQueue::IsDynamicVertexBaseLocked(
    uint32_t baseAddress) noexcept {
  const auto it = mDynamicVertexBases.find(baseAddress);
  if (it == mDynamicVertexBases.end()) {
    return false;
  }
  const uint64_t elapsed = mSubmitEpoch >= it->second.LastMutationEpoch
                               ? (mSubmitEpoch - it->second.LastMutationEpoch)
                               : 0U;
  if (elapsed > kDynamicVertexRecoveryEpochs) {
    mDynamicVertexBases.erase(it);
    return false;
  }
  return it->second.RecentMutations >= kDynamicVertexBaseThreshold;
}

void Sm3dlNativePicaSubmissionQueue::RecordVertexBaseMutationLocked(
    uint32_t baseAddress) {
  mSeenStaticVertexBounds.erase(baseAddress);
  auto &state = mDynamicVertexBases[baseAddress];
  if (state.RecentMutations == 0U) {
    state.LastMutationEpoch = mSubmitEpoch;
    state.RecentMutations = 1U;
    return;
  }
  if (mSubmitEpoch == state.LastMutationEpoch) {
    return;
  }
  const uint64_t elapsed = mSubmitEpoch > state.LastMutationEpoch
                               ? (mSubmitEpoch - state.LastMutationEpoch)
                               : 0U;
  if (elapsed > kDynamicVertexMutationWindowEpochs) {
    state.RecentMutations = 1U;
  } else if (state.RecentMutations < kDynamicVertexBaseThreshold) {
    ++state.RecentMutations;
  }
  state.LastMutationEpoch = mSubmitEpoch;
}

bool Sm3dlNativePicaSubmissionQueue::IsCertFalseSharingLocked(
    uint64_t lastEpoch, uint8_t recentCount) const noexcept {
  if (recentCount < kCertFalseShareThreshold) {
    return false;
  }
  const uint64_t elapsed =
      mSubmitEpoch >= lastEpoch ? (mSubmitEpoch - lastEpoch) : 0U;
  return elapsed <= kCertFalseShareRecoveryEpochs;
}

void Sm3dlNativePicaSubmissionQueue::RecordCertFalseShareLocked(
    uint64_t &lastEpoch, uint8_t &recentCount) const noexcept {
  if (recentCount == 0U) {
    lastEpoch = mSubmitEpoch;
    recentCount = 1U;
    return;
  }
  if (mSubmitEpoch == lastEpoch) {
    return;
  }
  const uint64_t elapsed =
      mSubmitEpoch > lastEpoch ? (mSubmitEpoch - lastEpoch) : 0U;
  if (elapsed > kCertFalseShareWindowEpochs) {
    recentCount = 1U;
  } else if (recentCount < kCertFalseShareThreshold) {
    ++recentCount;
  }
  lastEpoch = mSubmitEpoch;
}

void Sm3dlNativePicaSubmissionQueue::InvalidateVertexSpanForRangeLocked(
    uint32_t baseAddress, uint32_t physicalAddress, size_t byteCount) noexcept {
  const auto it = mVertexSpanCache.find(baseAddress);
  if (it == mVertexSpanCache.end()) {
    return;
  }
  const uint64_t rangeStart = physicalAddress;
  const uint64_t rangeEnd = rangeStart + byteCount;
  auto &spans = it->second;
  for (size_t i = 0U; i < spans.size();) {
    const uint64_t spanStart = spans[i].StartAddress;
    const uint64_t spanEnd = spanStart + spans[i].ByteSize;
    if (spanStart < rangeEnd && rangeStart < spanEnd) {
      mVertexSpanCacheBytes =
          mVertexSpanCacheBytes >= spans[i].ByteSize
              ? (mVertexSpanCacheBytes - spans[i].ByteSize)
              : 0U;
      spans[i] = std::move(spans.back());
      spans.pop_back();
    } else {
      ++i;
    }
  }
  if (spans.empty()) {
    mVertexSpanCache.erase(it);
  }
}

void Sm3dlNativePicaSubmissionQueue::EvictVertexSpanCacheIfNeededLocked() noexcept {
  while (mVertexSpanCacheBytes > kMaxVertexSpanCacheBytes &&
         !mVertexSpanCache.empty()) {
    uint32_t oldestBase = 0U;
    size_t oldestIndex = 0U;
    uint64_t oldestSeq = std::numeric_limits<uint64_t>::max();
    bool found = false;
    for (const auto &[base, spans] : mVertexSpanCache) {
      for (size_t i = 0U; i < spans.size(); ++i) {
        if (spans[i].LastUsedSequence < oldestSeq) {
          oldestSeq = spans[i].LastUsedSequence;
          oldestBase = base;
          oldestIndex = i;
          found = true;
        }
      }
    }
    if (!found) {
      break;
    }
    auto it = mVertexSpanCache.find(oldestBase);
    if (it == mVertexSpanCache.end() || oldestIndex >= it->second.size()) {
      break;
    }
    const size_t freed = it->second[oldestIndex].ByteSize;
    mVertexSpanCacheBytes =
        mVertexSpanCacheBytes >= freed ? (mVertexSpanCacheBytes - freed) : 0U;
    it->second[oldestIndex] = std::move(it->second.back());
    it->second.pop_back();
    if (it->second.empty()) {
      mVertexSpanCache.erase(it);
    }
  }
}

void Sm3dlNativePicaSubmissionQueue::InsertGeometrySnapshotFromSpanLocked(
    uint8_t slot, uint32_t baseAddress, uint32_t physicalAddress,
    size_t byteCount, const VertexSpanEntry &span, uint32_t backingByteOffset,
    uint64_t sliceContentVersion, std::optional<uint64_t> sourceWriteGen,
    size_t l1SetMask, bool hasCachedGuestAddr, uint32_t cachedGuestAddr,
    bool registerCertPages) {
  const GeometrySnapshotKey key{Sm3dlPicaResourceKind::VertexLoader, slot,
                                physicalAddress, byteCount};
  const size_t l1Set = GeometrySnapshotKeyHash{}(key) & l1SetMask;
  GeometrySnapshotCacheEntry entry;
  entry.Bytes = span.Bytes;
  entry.SharedBackingVersion = span.SharedBackingVersion;
  entry.SharedByteOffset = backingByteOffset;
  entry.SharedByteSize = static_cast<uint32_t>(byteCount);
  entry.VertexBaseAddress = baseAddress;
  if (mLeanCapture) {
    entry.ContentHashValid = false;
  } else {
    entry.ContentHash = HashSnapshotBytes(entry.ResolvedSpan());
    mCounters.HashedBytes += byteCount;
  }
  entry.ContentVersion = sliceContentVersion;
  entry.SourceWriteGeneration = sourceWriteGen.value_or(0U);
  entry.LastVerifiedGlobalCert = 0U;
  if (hasCachedGuestAddr) {
    entry.CachedGuestAddress = cachedGuestAddr;
    entry.HasCachedGuestAddress = true;
  } else if (!mMemory.HasPhysicalAliases()) {
    uint32_t guestAddr = 0U;
    if (mMemory.TranslateSingleGuest(physicalAddress, byteCount, guestAddr)) {
      entry.CachedGuestAddress = guestAddr;
      entry.HasCachedGuestAddress = true;
    }
  }
  if (registerCertPages) {
    (void)RegisterGpuCertPagesLocked(physicalAddress, byteCount,
                                     entry.HasCachedGuestAddress,
                                     entry.CachedGuestAddress);
  }
  auto [it, inserted] = mGeometrySnapshotCache.try_emplace(key, std::move(entry));
  GeometrySnapshotCacheMap::value_type *node = &*it;
  if (!inserted) {
    if (!mGeometryLruDirty) {
      UnlinkGeometryLru(node);
      node->second = std::move(entry);
      AppendGeometryLruTail(node);
    } else {
      node->second = std::move(entry);
    }
    TouchGeometryLru(node);
    return;
  }
  node->second.LastTouchEpoch = mSubmitEpoch;
  node->second.LastUsedSequence = ++mGeometrySnapshotSequence;
  if (!mGeometryLruDirty) {
    AppendGeometryLruTail(node);
  }
  mGeometrySnapshotL1.Insert(l1Set, node);
  if (mGeometrySnapshotCache.size() > kGeometrySnapshotCacheLimit) {
    if (mGeometryLruDirty) {
      RebuildGeometryLru();
    }
    if (mGeometryLruHead != nullptr && mGeometryLruHead != node) {
      auto *oldestNode = mGeometryLruHead;
      const GeometrySnapshotKey evictedKey = oldestNode->first;
      const size_t evictedHash = GeometrySnapshotKeyHash{}(evictedKey);
      UnlinkGeometryLru(oldestNode);
      mGeometrySnapshotL1.Erase(evictedHash, oldestNode);
      mGeometrySnapshotCache.erase(evictedKey);
    }
  } else if (mGeometrySnapshotCache.size() < kGeometrySnapshotCacheLimit) {
    mGeometryLruDirty = true;
  }
}

bool Sm3dlNativePicaSubmissionQueue::TryHitVertexSpanCacheLocked(
    uint32_t baseAddress, uint8_t slot, uint32_t physicalAddress,
    uint32_t firstElement, size_t byteCount, size_t l1SetMask,
    Sm3dlPicaSmallVector<Sm3dlPicaResourceSnapshot, 8> &resources) {
  const auto it = mVertexSpanCache.find(baseAddress);
  if (it == mVertexSpanCache.end()) {
    return false;
  }
  const uint64_t reqStart = physicalAddress;
  const uint64_t reqEnd = reqStart + byteCount;
  auto &spans = it->second;
  for (size_t i = 0U; i < spans.size(); ++i) {
    auto &span = spans[i];
    const uint64_t spanStart = span.StartAddress;
    const uint64_t spanEnd = spanStart + span.ByteSize;
    if (reqStart < spanStart || reqEnd > spanEnd || span.Bytes == nullptr) {
      continue;
    }
    std::optional<uint64_t> spanGen;
    if (!mMemory.HasPhysicalAliases() && span.HasCachedGuestAddress) {
      spanGen = mMemory.RangeWriteGenerationGuest(span.CachedGuestAddress,
                                                  span.ByteSize);
    } else {
      spanGen = SnapshotWriteGeneration(span.StartAddress, span.ByteSize);
    }
    const bool genMatches =
        mMemory.HasNativeMemory() && spanGen.has_value() &&
        span.SourceWriteGeneration == *spanGen;
    const uint32_t offset = static_cast<uint32_t>(reqStart - spanStart);
    const uint32_t backingOffset = span.BackingOffset + offset;
    bool bytesFresh = genMatches;
    std::optional<std::span<const uint8_t>> viewedSource;
    if (!bytesFresh) {
      viewedSource = mMemory.View(physicalAddress, byteCount);
      if (viewedSource.has_value() &&
          std::memcmp(span.Bytes->data() + backingOffset, viewedSource->data(),
                      byteCount) == 0) {
        bytesFresh = true;
      }
    }
    if (!bytesFresh) {
      const bool knownRelocation =
          viewedSource.has_value() && !viewedSource->empty() &&
          FindGeometryContentAliasLocked(*viewedSource) != nullptr;
      if (!knownRelocation) {
        RecordVertexBaseMutationLocked(baseAddress);
      }
      InvalidateVertexSpanForRangeLocked(baseAddress, physicalAddress,
                                         byteCount);
      return false;
    }
    span.LastUsedSequence = ++mVertexSpanSequence;
    const uint64_t sliceContentVersion = ResolveSpanSliceContentVersionLocked(
        span, offset, static_cast<uint32_t>(byteCount));
    const auto sliceGen =
        !mMemory.HasPhysicalAliases()
            ? mMemory.RangeWriteGeneration(physicalAddress, byteCount)
            : SnapshotWriteGeneration(physicalAddress, byteCount);
    const bool hasSliceGuestAddr =
        !mMemory.HasPhysicalAliases() && span.HasCachedGuestAddress;
    const uint32_t sliceGuestAddr =
        hasSliceGuestAddr ? (span.CachedGuestAddress + offset) : 0U;
    InsertGeometrySnapshotFromSpanLocked(
        slot, baseAddress, physicalAddress, byteCount, span, backingOffset,
        sliceContentVersion, sliceGen, l1SetMask, hasSliceGuestAddr,
        sliceGuestAddr, /*registerCertPages=*/true);
    if (mRuntimeProfilingEnabled) {
      ++mRuntimeProfile.GeometrySnapshotCacheHits;
      if (genMatches) {
        ++mRuntimeProfile.GeometrySnapshotVersionHits;
      }
    }
    resources.emplace_back(Sm3dlPicaResourceKind::VertexLoader, slot,
                           physicalAddress, firstElement, span.Bytes,
                           sliceContentVersion, backingOffset,
                           static_cast<uint32_t>(byteCount),
                           span.SharedBackingVersion);
    return true;
  }
  return false;
}

void Sm3dlNativePicaSubmissionQueue::ResolveDeferredVertexCapturesLocked() {
  if (mDeferredVertexCaptures.empty()) {
    return;
  }
  struct ScopedCaptureTimer {
    Sm3dlNativePicaSubmissionQueue *Queue = nullptr;
    bool Active = false;
#if defined(__SWITCH__)
    uint64_t Start = 0U;
#else
    RuntimeProfileClock::time_point Start{};
#endif
    explicit ScopedCaptureTimer(Sm3dlNativePicaSubmissionQueue *q) noexcept
        : Queue(q), Active(!q->mTimingCaptureActive) {
      if (Active) {
        Queue->mTimingCaptureActive = true;
#if defined(__SWITCH__)
        Start = armGetSystemTick();
#else
        Start = RuntimeProfileClock::now();
#endif
      }
    }
    ~ScopedCaptureTimer() noexcept {
      if (Active) {
#if defined(__SWITCH__)
        Queue->mCountersTicks += armGetSystemTick() - Start;
#else
        Queue->mCounters.Nanoseconds += RuntimeProfileElapsedNanoseconds(Start);
#endif
        Queue->mTimingCaptureActive = false;
        Queue->PublishCountersLocked();
      }
    }
  } captureTimer(this);
  const size_t l1SetMask =
      (Fast::PicaAbCycle::UseNewCaches() ? kSnapshotL1Sets
                                         : kSnapshotL1LegacySets) -
      1U;
  std::sort(mDeferredVertexCaptures.begin(), mDeferredVertexCaptures.end(),
            [](const DeferredVertexCapture &a, const DeferredVertexCapture &b) {
              if (a.BaseAddress != b.BaseAddress) {
                return a.BaseAddress < b.BaseAddress;
              }
              if (a.PhysicalAddress != b.PhysicalAddress) {
                return a.PhysicalAddress < b.PhysicalAddress;
              }
              return a.ByteSize < b.ByteSize;
            });

  const auto writeGenOf = [&](uint32_t physAddr,
                              size_t byteSize) -> std::optional<uint64_t> {
    if (!mMemory.HasPhysicalAliases()) {
      return mMemory.RangeWriteGeneration(physAddr, byteSize);
    }
    return SnapshotWriteGeneration(physAddr, byteSize);
  };

  size_t groupBegin = 0U;
  const size_t totalItems = mDeferredVertexCaptures.size();
  while (groupBegin < totalItems) {
    const uint32_t baseAddr = mDeferredVertexCaptures[groupBegin].BaseAddress;
    size_t groupEnd = groupBegin + 1U;
    while (groupEnd < totalItems &&
           mDeferredVertexCaptures[groupEnd].BaseAddress == baseAddr) {
      ++groupEnd;
    }

    size_t clusterBegin = groupBegin;
    while (clusterBegin < groupEnd) {
      uint64_t clusterStart =
          mDeferredVertexCaptures[clusterBegin].PhysicalAddress;
      uint64_t clusterEnd =
          clusterStart + mDeferredVertexCaptures[clusterBegin].ByteSize;
      size_t clusterEndIdx = clusterBegin + 1U;
      while (clusterEndIdx < groupEnd) {
        const auto &next = mDeferredVertexCaptures[clusterEndIdx];
        const uint64_t nextStart = next.PhysicalAddress;
        const uint64_t nextEnd = nextStart + next.ByteSize;
        const uint64_t mergedEnd = std::max(clusterEnd, nextEnd);
        if (nextStart > clusterEnd + kVertexSpanMergeGapBytes ||
            mergedEnd - clusterStart > kMaxVertexSpanBytes) {
          break;
        }
        if (nextStart > clusterEnd &&
            !mMemory.View(static_cast<uint32_t>(clusterStart),
                          static_cast<size_t>(mergedEnd - clusterStart))
                 .has_value()) {
          break;
        }
        clusterEnd = mergedEnd;
        ++clusterEndIdx;
      }

      const size_t clusterCount = clusterEndIdx - clusterBegin;
      bool promoteToSpanCache = (clusterCount > 1U);
      const bool isDynamicBase = IsDynamicVertexBaseLocked(baseAddr);
      if (!isDynamicBase && (groupEnd - groupBegin) == 1U) {
        // Static VBOs whose frustum-culled sub-range shifts across frames
        // (e.g. L3 BVH chunk culling on a fixed H3D mesh) hit clusterCount==1
        // on every frame. Once a second distinct sub-range is observed on the
        // same static baseAddress, coalesce the union into mVertexSpanCache so
        // subsequent panning frames reuse one shared GPU backing.
        constexpr uint64_t kMaxPanningCoalesceSpanBytes = 512ULL << 10;
        constexpr uint64_t kMaxAnchorToBaseBytes = 256ULL << 10;
        uint64_t mergedStart = clusterStart;
        uint64_t mergedEnd = clusterEnd;
        bool panDetected = false;
        if (const auto spanIt = mVertexSpanCache.find(baseAddr);
            spanIt != mVertexSpanCache.end()) {
          for (const auto &existingSpan : spanIt->second) {
            const uint64_t exStart = existingSpan.StartAddress;
            const uint64_t exEnd = exStart + existingSpan.ByteSize;
            const uint64_t candStart = std::min(mergedStart, exStart);
            const uint64_t candEnd = std::max(mergedEnd, exEnd);
            if (candEnd - candStart <= kMaxPanningCoalesceSpanBytes) {
              mergedStart = candStart;
              mergedEnd = candEnd;
              panDetected = true;
            }
          }
        }
        auto seenIt = mSeenStaticVertexBounds.find(baseAddr);
        if (seenIt != mSeenStaticVertexBounds.end()) {
          const uint64_t prevMin = seenIt->second.MinAddress;
          const uint64_t prevMax = seenIt->second.MaxAddress;
          if (clusterStart != prevMin || clusterEnd != prevMax) {
            const uint64_t candStart = std::min(mergedStart, prevMin);
            const uint64_t candEnd = std::max(mergedEnd, prevMax);
            if (candEnd - candStart <= kMaxPanningCoalesceSpanBytes) {
              mergedStart = candStart;
              mergedEnd = candEnd;
              panDetected = true;
            }
          }
          seenIt->second.MinAddress =
              static_cast<uint32_t>(std::min<uint64_t>(prevMin, clusterStart));
          seenIt->second.MaxAddress =
              static_cast<uint32_t>(std::max<uint64_t>(prevMax, clusterEnd));
        } else {
          if (mSeenStaticVertexBounds.size() >= kSeenStaticVertexBoundsLimit) {
            mSeenStaticVertexBounds.clear();
          }
          mSeenStaticVertexBounds.emplace(
              baseAddr,
              SeenStaticVertexRange{static_cast<uint32_t>(clusterStart),
                                    static_cast<uint32_t>(clusterEnd)});
        }
        if (panDetected) {
          if (mergedStart > baseAddr &&
              mergedEnd - baseAddr <= kMaxAnchorToBaseBytes) {
            mergedStart = baseAddr;
          }
          // Pad end only to the current 4 KiB page boundary so we never cross
          // into an unrelated neighbouring page's write-generation tracker.
          const uint64_t pagePaddedEnd = (mergedEnd + 4095ULL) & ~4095ULL;
          if (pagePaddedEnd > mergedEnd &&
              pagePaddedEnd - mergedStart <= kMaxPanningCoalesceSpanBytes &&
              mMemory
                  .View(static_cast<uint32_t>(mergedStart),
                        static_cast<size_t>(pagePaddedEnd - mergedStart))
                  .has_value()) {
            mergedEnd = pagePaddedEnd;
          }
          if (mMemory
                  .View(static_cast<uint32_t>(mergedStart),
                        static_cast<size_t>(mergedEnd - mergedStart))
                  .has_value()) {
            clusterStart = mergedStart;
            clusterEnd = mergedEnd;
            promoteToSpanCache = true;
          }
        }
      }

      const uint32_t spanStart = static_cast<uint32_t>(clusterStart);
      const size_t spanSize = static_cast<size_t>(clusterEnd - clusterStart);

      if (!promoteToSpanCache) {
        const auto &item = mDeferredVertexCaptures[clusterBegin];
        const auto source = mMemory.View(item.PhysicalAddress, item.ByteSize);
        if (source.has_value()) {
          const GeometrySnapshotKey key{Sm3dlPicaResourceKind::VertexLoader,
                                        item.Slot, item.PhysicalAddress,
                                        item.ByteSize};
          const size_t l1Set = GeometrySnapshotKeyHash{}(key) & l1SetMask;
          auto existing = mGeometrySnapshotCache.find(key);
          if (existing == mGeometrySnapshotCache.end() &&
              mGeometrySnapshotCache.size() >= kGeometrySnapshotCacheLimit) {
            if (mGeometryLruDirty) {
              RebuildGeometryLru();
            }
            if (mGeometryLruHead != nullptr) {
              auto *oldestNode = mGeometryLruHead;
              const GeometrySnapshotKey evictedKey = oldestNode->first;
              const size_t evictedHash = GeometrySnapshotKeyHash{}(evictedKey);
              UnlinkGeometryLru(oldestNode);
              mGeometrySnapshotL1.Erase(evictedHash, oldestNode);
              mGeometrySnapshotCache.erase(evictedKey);
            }
          }
          GeometrySnapshotCacheEntry entry;
          GeometryContentAlias* deferredAlias =
              !source->empty() ? FindGeometryContentAliasLocked(*source) : nullptr;
          if (deferredAlias != nullptr) {
            entry.Bytes = deferredAlias->Bytes;
            entry.SharedByteOffset = deferredAlias->SharedByteOffset;
            entry.SharedByteSize = deferredAlias->SharedByteSize;
            entry.SharedBackingVersion = deferredAlias->SharedBackingVersion;
            entry.ContentVersion = deferredAlias->ContentVersion;
            if (deferredAlias->ContentHashValid) {
              entry.ContentHash = deferredAlias->ContentHash;
              entry.ContentHashValid = true;
            } else if (mLeanCapture) {
              entry.ContentHashValid = false;
            } else {
              entry.ContentHash = HashSnapshotBytes(*source);
              entry.ContentHashValid = true;
              mCounters.HashedBytes += source->size();
              deferredAlias->ContentHash = entry.ContentHash;
              deferredAlias->ContentHashValid = true;
            }
            if (mRuntimeProfilingEnabled) {
              ++mRuntimeProfile.GeometrySnapshotCacheHits;
              mRuntimeProfile.GeometrySnapshotComparedBytes += source->size();
            }
          } else {
            {
              auto alloc = (existing != mGeometrySnapshotCache.end()
                                ? mDynamicGeometryArena
                                : mStaticGeometryArena)
                               .Allocate(*source);
              entry.Bytes = std::move(alloc.Bytes);
              entry.SharedByteOffset = alloc.Offset;
              entry.SharedByteSize = alloc.Size;
              entry.SharedBackingVersion = 0U;
            }
            mCounters.CopiedBytes += source->size();
            if (mRuntimeProfilingEnabled) {
              ++mRuntimeProfile.GeometrySnapshotCacheMisses;
              mRuntimeProfile.GeometrySnapshotCopiedBytes += source->size();
            }
            if (mLeanCapture) {
              entry.ContentHashValid = false;
            } else {
              entry.ContentHash = HashSnapshotBytes(*source);
              mCounters.HashedBytes += source->size();
            }
            entry.ContentVersion = mNextGeometryContentVersion++;
            if (mNextGeometryContentVersion == 0U) {
              mNextGeometryContentVersion = 1U;
            }
            if (!isDynamicBase && !source->empty()) {
              GeometryContentAlias freshAlias;
              freshAlias.Bytes = entry.Bytes;
              freshAlias.SharedByteOffset = entry.SharedByteOffset;
              freshAlias.SharedByteSize = entry.SharedByteSize;
              freshAlias.SharedBackingVersion = entry.SharedBackingVersion;
              freshAlias.ContentVersion = entry.ContentVersion;
              freshAlias.ContentHash = entry.ContentHash;
              freshAlias.ContentHashValid = entry.ContentHashValid;
              RecordGeometryContentAliasLocked(freshAlias);
            }
          }
          entry.VertexBaseAddress = baseAddr;
          entry.SourceWriteGeneration =
              writeGenOf(item.PhysicalAddress, item.ByteSize).value_or(0U);
          uint32_t guestAddr = 0U;
          if (!mMemory.HasPhysicalAliases() &&
              mMemory.TranslateSingleGuest(item.PhysicalAddress, item.ByteSize,
                                           guestAddr)) {
            entry.CachedGuestAddress = guestAddr;
            entry.HasCachedGuestAddress = true;
          }
          (void)RegisterGpuCertPagesLocked(item.PhysicalAddress, item.ByteSize,
                                           entry.HasCachedGuestAddress,
                                           entry.CachedGuestAddress);
          GeometrySnapshotCacheMap::value_type *node = nullptr;
          if (existing != mGeometrySnapshotCache.end()) {
            node = &*existing;
            if (!mGeometryLruDirty) {
              UnlinkGeometryLru(node);
              node->second = std::move(entry);
              AppendGeometryLruTail(node);
            } else {
              node->second = std::move(entry);
            }
          } else {
            auto [inserted, _] =
                mGeometrySnapshotCache.emplace(key, std::move(entry));
            node = &*inserted;
            if (!mGeometryLruDirty) {
              AppendGeometryLruTail(node);
            }
            mGeometrySnapshotL1.Insert(l1Set, node);
          }
          TouchGeometryLru(node);
          auto &dst =
              mStagedDraws[item.StagedDrawIndex].Resources[item.ResourceIndex];
          dst.SharedBytes = node->second.Bytes;
          dst.SharedByteOffset = node->second.SharedByteOffset;
          dst.SharedByteSize = node->second.SharedByteSize;
          dst.SharedBackingVersion = node->second.SharedBackingVersion;
          dst.ContentVersion = node->second.ContentVersion;
          dst.ContentVersionAvailable = true;
        }
        clusterBegin = clusterEndIdx;
        continue;
      }

      const auto source = mMemory.View(spanStart, spanSize);
      if (source.has_value()) {
        InvalidateVertexSpanForRangeLocked(baseAddr, spanStart, spanSize);
        VertexSpanEntry newSpan;
        newSpan.StartAddress = spanStart;
        newSpan.ByteSize = static_cast<uint32_t>(spanSize);
        newSpan.BaseRelativeOffset =
            spanStart >= baseAddr ? (spanStart - baseAddr) : 0U;
        const bool spanAliased = FindVertexSpanRelocationLocked(
            baseAddr, spanStart, *source, newSpan);
        if (!spanAliased) {
          newSpan.BackingOffset = 0U;
          newSpan.Bytes = std::make_shared<const std::vector<uint8_t>>(
              source->begin(), source->end());
          newSpan.ContentVersion = mNextGeometryContentVersion++;
          if (mNextGeometryContentVersion == 0U) {
            mNextGeometryContentVersion = 1U;
          }
          newSpan.SharedBackingVersion = newSpan.ContentVersion;
          GeometryContentAlias spanAlias;
          spanAlias.Bytes = newSpan.Bytes;
          spanAlias.SharedByteOffset = 0U;
          spanAlias.SharedByteSize = static_cast<uint32_t>(spanSize);
          spanAlias.SharedBackingVersion = newSpan.SharedBackingVersion;
          spanAlias.ContentVersion = newSpan.ContentVersion;
          RecordGeometryContentAliasLocked(spanAlias);
        }
        uint32_t spanGuestAddr = 0U;
        const bool hasSpanGuestAddr =
            !mMemory.HasPhysicalAliases() &&
            mMemory.TranslateSingleGuest(spanStart, spanSize, spanGuestAddr);
        uint64_t spanMinGen = 0U;
        uint64_t spanMaxGen = 0U;
        const bool haveSpanPageGens =
            hasSpanGuestAddr &&
            mMemory.ReadRangePageWriteGenerationsGuest(
                spanGuestAddr, spanSize, mSpanPageWriteGenerations, spanMinGen,
                spanMaxGen);
        const size_t spanFirstPage =
            hasSpanGuestAddr ? static_cast<size_t>(spanGuestAddr >> 12U) : 0U;
        newSpan.SourceWriteGeneration =
            haveSpanPageGens ? spanMaxGen
                             : writeGenOf(spanStart, spanSize).value_or(0U);
        newSpan.LastUsedSequence = ++mVertexSpanSequence;
        if (hasSpanGuestAddr) {
          newSpan.CachedGuestAddress = spanGuestAddr;
          newSpan.HasCachedGuestAddress = true;
        }
        (void)RegisterGpuCertPagesLocked(spanStart, spanSize, hasSpanGuestAddr,
                                         spanGuestAddr);
        if (!spanAliased) {
          mCounters.CopiedBytes += spanSize;
          if (mRuntimeProfilingEnabled) {
            mRuntimeProfile.GeometrySnapshotCacheMisses += clusterCount;
            mRuntimeProfile.GeometrySnapshotCopiedBytes += spanSize;
          }
        } else if (mRuntimeProfilingEnabled) {
          mRuntimeProfile.GeometrySnapshotCacheHits += clusterCount;
          mRuntimeProfile.GeometrySnapshotComparedBytes += spanSize;
        }
        auto &baseSpans = mVertexSpanCache[baseAddr];
        baseSpans.push_back(std::move(newSpan));
        const VertexSpanEntry &storedSpan = baseSpans.back();
        mVertexSpanCacheBytes += spanSize;

        uint64_t prevSliceVersion = 0U;
        for (size_t idx = clusterBegin; idx < clusterEndIdx; ++idx) {
          const auto &item = mDeferredVertexCaptures[idx];
          const uint32_t offset = item.PhysicalAddress - storedSpan.StartAddress;
          const uint32_t backingOffset = storedSpan.BackingOffset + offset;
          const bool sameAsPrev =
              idx > clusterBegin &&
              mDeferredVertexCaptures[idx - 1U].PhysicalAddress ==
                  item.PhysicalAddress &&
              mDeferredVertexCaptures[idx - 1U].ByteSize == item.ByteSize &&
              mDeferredVertexCaptures[idx - 1U].Slot == item.Slot;
          const uint64_t sliceContentVersion =
              sameAsPrev
                  ? prevSliceVersion
                  : ResolveSpanSliceContentVersionLocked(storedSpan, offset,
                                                         item.ByteSize);
          prevSliceVersion = sliceContentVersion;
          auto &dst =
              mStagedDraws[item.StagedDrawIndex].Resources[item.ResourceIndex];
          dst.SharedBytes = storedSpan.Bytes;
          dst.SharedBackingVersion = storedSpan.SharedBackingVersion;
          dst.SharedByteOffset = backingOffset;
          dst.SharedByteSize = item.ByteSize;
          dst.ContentVersion = sliceContentVersion;
          dst.ContentVersionAvailable = true;

          if (!sameAsPrev) {
            std::optional<uint64_t> sliceGen;
            if (haveSpanPageGens) {
              if (spanMinGen == spanMaxGen) {
                sliceGen = spanMaxGen;
              } else {
                const uint32_t itemGuestAddr = spanGuestAddr + offset;
                const size_t relFirst =
                    static_cast<size_t>(itemGuestAddr >> 12U) - spanFirstPage;
                const size_t relLast =
                    static_cast<size_t>(
                        (uint64_t{itemGuestAddr} + item.ByteSize - 1U) >> 12U) -
                    spanFirstPage;
                uint64_t sliceMax = mSpanPageWriteGenerations[relFirst];
                for (size_t pageIdx = relFirst + 1U; pageIdx <= relLast;
                     ++pageIdx) {
                  if (mSpanPageWriteGenerations[pageIdx] > sliceMax) {
                    sliceMax = mSpanPageWriteGenerations[pageIdx];
                  }
                }
                sliceGen = sliceMax;
              }
            } else {
              sliceGen =
                  (item.PhysicalAddress == spanStart &&
                   item.ByteSize == spanSize)
                      ? std::optional<uint64_t>(
                            storedSpan.SourceWriteGeneration)
                      : writeGenOf(item.PhysicalAddress, item.ByteSize);
            }
            InsertGeometrySnapshotFromSpanLocked(
                item.Slot, baseAddr, item.PhysicalAddress, item.ByteSize,
                storedSpan, backingOffset, sliceContentVersion, sliceGen,
                l1SetMask, hasSpanGuestAddr,
                hasSpanGuestAddr ? (spanGuestAddr + offset) : 0U,
                /*registerCertPages=*/false);
          }
        }
        EvictVertexSpanCacheIfNeededLocked();
      }
      clusterBegin = clusterEndIdx;
    }
    groupBegin = groupEnd;
  }
  mDeferredVertexCaptures.clear();
}

bool Sm3dlNativePicaSubmissionQueue::CaptureIndexAndVertexResources(
    Sm3dlPicaDrawSubmission &submission, uint64_t &drawGlobalCert,
    size_t l1SetMask, CertStampBatch &certStamps, std::string *error) {
  const auto &vertex = submission.State.VertexInput;
  if (vertex.VertexCount == 0U) {
    return true;
  }

  // Only count enabled textures and reserve when the draw could exceed
  // Sm3dlPicaSmallVector's inline capacity (common draws fit inline with zero
  // heap allocations).
  size_t expectedResources = vertex.Indexed ? 1U : 0U;
  uint32_t activeLoaderMask = 0U;
  for (size_t loaderIndex = 0; loaderIndex < vertex.Loaders.size();
       ++loaderIndex) {
    const auto &loader = vertex.Loaders[loaderIndex];
    if (loader.ComponentCount != 0U && loader.ByteStride != 0U) {
      activeLoaderMask |= (1U << loaderIndex);
      ++expectedResources;
    }
  }
  for (const auto &texture : submission.State.Textures) {
    if (texture.Enabled) {
      ++expectedResources;
    }
  }
  if (submission.Resources.size() + expectedResources >
      submission.Resources.capacity()) [[unlikely]] {
    submission.Resources.reserve(submission.Resources.size() +
                                 expectedResources);
  }

  uint32_t minimumIndex = vertex.VertexOffset;
  uint32_t maximumIndex = 0;
  if (vertex.Indexed) {
    const size_t indexSize = vertex.IndicesAre16Bit ? 2U : 1U;
    if (vertex.VertexCount > std::numeric_limits<size_t>::max() / indexSize) {
      SetError(error, "PICA index buffer size overflows");
      return false;
    }
    GeometrySnapshotCacheEntry* indexEntry = nullptr;
    if (!CaptureGeometryResource(
            Sm3dlPicaResourceKind::IndexBuffer, 0U, vertex.IndexPhysicalAddress,
            0U, static_cast<size_t>(vertex.VertexCount) * indexSize,
            drawGlobalCert, l1SetMask, certStamps, submission.Resources, error,
            &indexEntry)) {
      return false;
    }
    const auto indexBytes = submission.Resources.back().ResolvedBytes();
    const uint8_t rangeKind = vertex.IndicesAre16Bit ? 2U : 1U;
    // The range is a function of the cached bytes (the snapshot reads
    // exactly those) and of the index width: remembered with the entry.
    if (mLeanCapture && indexEntry != nullptr &&
        indexEntry->IndexRangeKind == rangeKind &&
        indexEntry->Bytes != nullptr &&
        indexEntry->ResolvedSpan().data() == indexBytes.data()) {
      minimumIndex = indexEntry->IndexMinimum;
      maximumIndex = indexEntry->IndexMaximum;
      ++mCounters.IndexRangeReuses;
    } else {
      if (vertex.IndicesAre16Bit) {
        ScanIndexRange16(indexBytes.data(), vertex.VertexCount, minimumIndex,
                         maximumIndex);
      } else {
        ScanIndexRange8(indexBytes.data(), vertex.VertexCount, minimumIndex,
                        maximumIndex);
      }
      if (mLeanCapture && indexEntry != nullptr && indexEntry->Bytes != nullptr &&
          indexEntry->ResolvedSpan().data() == indexBytes.data()) {
        indexEntry->IndexRangeKind = rangeKind;
        indexEntry->IndexMinimum = minimumIndex;
        indexEntry->IndexMaximum = maximumIndex;
        UpdateGeometryContentAliasIndexRangeLocked(indexBytes, rangeKind,
                                                   minimumIndex, maximumIndex);
      }
    }
  } else {
    const uint64_t maximum =
        static_cast<uint64_t>(vertex.VertexOffset) + vertex.VertexCount - 1U;
    if (maximum > std::numeric_limits<uint32_t>::max()) {
      SetError(error, "PICA non-indexed vertex range overflows");
      return false;
    }
    maximumIndex = static_cast<uint32_t>(maximum);
  }
  submission.MinimumVertexIndex = minimumIndex;
  submission.MaximumVertexIndex = maximumIndex;

  const bool allowVertexDefer = mCommandListBatchDepth > 0U && !mStagedDraws.empty();
  const size_t stagedDrawIndex = allowVertexDefer ? (mStagedDraws.size() - 1U) : 0U;
  const uint64_t elementCount =
      static_cast<uint64_t>(maximumIndex) - minimumIndex + 1U;
  for (uint32_t mask = activeLoaderMask; mask != 0U; mask &= mask - 1U) {
    const size_t loaderIndex = static_cast<size_t>(std::countr_zero(mask));
    const auto &loader = vertex.Loaders[loaderIndex];
    const uint64_t byteOffset =
        static_cast<uint64_t>(minimumIndex) * loader.ByteStride;
    const uint64_t byteCount = elementCount * loader.ByteStride;
    const uint64_t physicalAddress = loader.PhysicalAddress + byteOffset;
    if (physicalAddress > std::numeric_limits<uint32_t>::max() ||
        byteCount > std::numeric_limits<size_t>::max()) {
      SetError(error, "PICA vertex loader snapshot range overflows");
      return false;
    }
    if (!CaptureGeometryResource(Sm3dlPicaResourceKind::VertexLoader,
                                 static_cast<uint8_t>(loaderIndex),
                                 static_cast<uint32_t>(physicalAddress),
                                 minimumIndex, static_cast<size_t>(byteCount),
                                 drawGlobalCert, l1SetMask, certStamps,
                                 submission.Resources, error, nullptr,
                                 loader.PhysicalAddress, allowVertexDefer,
                                 stagedDrawIndex)) {
      return false;
    }
  }
  return true;
}

void Sm3dlNativePicaSubmissionQueue::BindGuestWriteObservation(
    GuestWriteRegistrar registrar) {
    BatchAwareQueueLock guard(this, mQueueMutex);
    mGuestWriteRegistrar = std::move(registrar);
    ResetSnapshotObservation();
}

bool Sm3dlNativePicaSubmissionQueue::HasGuestWriteObservation() const noexcept {
    BatchAwareQueueLock guard(this, mQueueMutex);
    return static_cast<bool>(mGuestWriteRegistrar);
}

void Sm3dlNativePicaSubmissionQueue::NotifyGuestWrite(uint32_t guestAddress,
                                                      size_t byteCount) {
    if (byteCount == 0U || !mHasRawCopyProducers.load(std::memory_order_acquire)) {
        return;
    }
    BatchAwareQueueLock guard(this, mQueueMutex);
    if (mRawCopyProducers.empty()) {
        return;
    }
    // A write may cross the boundary of a mapped view: attribute every mapped
    // segment instead of dropping the notification.
    uint32_t current = guestAddress;
    size_t remaining = byteCount;
    bool attributed = false;
    while (remaining != 0U) {
        const auto segment = mMemory.GuestSegment(current, remaining);
        if (!segment.has_value()) {
            break;
        }
        const auto physical =
            mMemory.TranslateGuest(segment->first, segment->second);
        if (!physical.has_value()) {
            break;
        }
        InvalidateRawCopyOwnership(*physical, segment->second);
        attributed = true;
        current += static_cast<uint32_t>(segment->second);
        remaining -= segment->second;
    }
    if (!attributed || remaining != 0U) {
        // A write that cannot be attributed to any physical range may still
        // cover an owned subrange: ownership that cannot be certified is
        // dropped instead of being assumed.
        mRawCopyProducers.clear();
        RefreshRawCopySpanCache();
        mHasRawCopyProducers.store(false, std::memory_order_release);
        ResetSnapshotObservation();
    }
}


void Sm3dlNativePicaSubmissionQueue::CollectLiveCopyReferences(
    std::vector<Fast::Renderer3ds::PicaTextureCopyReference>& out) const {
    if (!mHasRawCopyProducers.load(std::memory_order_acquire)) {
        return;
    }
    BatchAwareQueueLock guard(this, mQueueMutex);
    // Newest producer first, the same order a snapshot resolves them in.
    for (auto producer = mRawCopyProducers.rbegin();
         producer != mRawCopyProducers.rend(); ++producer) {
        for (const auto& span : producer->Owned) {
            out.push_back({producer->CompletionId,
                           producer->AfterDrawSubmissionId, span.Address,
                           span.ByteCount});
        }
    }
}

bool Sm3dlNativePicaSubmissionQueue::HasLiveRawCopyProducer(
    uint64_t completionId) const {
    if (completionId == 0U ||
        !mHasRawCopyProducers.load(std::memory_order_acquire)) {
        return false;
    }
    BatchAwareQueueLock guard(this, mQueueMutex);
    for (const auto& producer : mRawCopyProducers) {
        if (producer.CompletionId == completionId && !producer.Owned.empty()) {
            return true;
        }
    }
    return false;
}

void Sm3dlNativePicaSubmissionQueue::TakeInvalidatedRawCopyRanges(
    std::vector<std::pair<uint32_t, size_t>>& out) {
    out.clear();
    if (!mHasInvalidatedRawCopyRanges.load(std::memory_order_acquire)) {
        return;
    }
    std::lock_guard invalidGuard(mInvalidatedRawCopyMutex);
    out.swap(mInvalidatedRawCopyRanges);
    mInvalidatedRawCopyRanges.clear();
    mHasInvalidatedRawCopyRanges.store(false, std::memory_order_release);
}

bool Sm3dlNativePicaSubmissionQueue::IsNonRenderTargetRawCopyInput(
    uint32_t physicalAddress) const noexcept {
    if (physicalAddress == 0U ||
        !mHasRawCopyProducers.load(std::memory_order_acquire)) {
        return false;
    }
    BatchAwareQueueLock guard(this, mQueueMutex);
    if (mKnownColorRenderTargets.contains(physicalAddress)) {
        return false;
    }
    return OverlapsAnyRawCopyProducer(physicalAddress, 16U);
}

bool Sm3dlNativePicaSubmissionQueue::ObservePhysicalWriteSpan(
    uint32_t address, size_t byteCount) {
    return mGuestWriteRegistrar &&
        mMemory.ForEachGuestAlias(address, byteCount, mGuestWriteRegistrar);
}

bool Sm3dlNativePicaSubmissionQueue::RegisterGpuCertPagesLocked(
    uint32_t physicalAddress, size_t byteCount, bool hasResolvedGuestAddr,
    uint32_t resolvedGuestAddr) const noexcept {
    if (byteCount == 0U) {
        return false;
    }
    if (!mMemory.HasNativeMemory()) {
        return true;
    }
    if (mMemory.HasPhysicalAliases()) {
        bool allRegistered = true;
        const bool visited = mMemory.ForEachGuestAlias(
            physicalAddress, byteCount,
            [&](uint32_t guest, size_t segBytes) {
                if (!mMemory.RegisterGpuPagesGuest(guest, segBytes)) {
                    allRegistered = false;
                    return false;
                }
                return true;
            });
        return visited && allRegistered;
    }
    uint32_t guest = resolvedGuestAddr;
    if (!hasResolvedGuestAddr &&
        !mMemory.TranslateSingleGuest(physicalAddress, byteCount, guest)) {
        return false;
    }
    return mMemory.RegisterGpuPagesGuest(guest, byteCount);
}

void Sm3dlNativePicaSubmissionQueue::ResetSnapshotObservation() {
    for (auto& [key, entry] : mGeometrySnapshotCache) {
        entry.SourceWriteGeneration = 0;
        entry.LastVerifiedGlobalCert = 0;
    }
    for (auto& [key, entry] : mTextureSnapshotCache) {
        entry.SourceWriteGeneration = 0;
        entry.LastVerifiedGlobalCert = 0;
        entry.LastVerifiedRawCopyEpoch = 0;
        entry.PageGens.clear();
        entry.PageHashes.reset();
        for (auto& slot : entry.RecycledPool) {
            slot.PageGens.clear();
        }
    }
    mVertexSpanCache.clear();
    mVertexSpanCacheBytes = 0U;
    ClearGeometryContentIndexLocked();
    ClearTextureContentIndexLocked();
    mDynamicVertexBases.clear();
    mSeenStaticVertexBounds.clear();
    mCopyBaseCache.clear();
    mCopyBaseCacheBytes = 0U;
    mColorGenerationMemo = {};
    mDepthGenerationMemo = {};
    mDynamicGeometryArena.Reset();
    mStaticGeometryArena.Reset();
    mGlobalCertProbe.Reset();
}

std::optional<uint64_t> Sm3dlNativePicaSubmissionQueue::SnapshotWriteGeneration(
    uint32_t address, size_t byteCount) {
    if (byteCount > 0U && !mMemory.HasPhysicalAliases()) {
        return mMemory.RangeWriteGeneration(address, byteCount);
    }
    std::optional<uint32_t> first;
    bool aliased = false;
    if (!mMemory.ForEachGuestAlias(address, byteCount, [&](uint32_t guest, size_t) {
            aliased = aliased || (first && *first != guest);
            first = guest;
            return true;
        })) return std::nullopt;
    // Distinct backing aliases still need byte synchronization. A single
    // mapping needs no callback or write trap for cache version tracking.
    if (aliased && !ObservePhysicalWriteSpan(address, byteCount)) return std::nullopt;
    return mMemory.RangeWriteGeneration(address, byteCount);
}


void Sm3dlNativePicaSubmissionQueue::NormalizeSortedOwnedSpans(
    std::vector<RawCopySpan>& spans, uint32_t& minAddress, uint64_t& maxEnd) {
    if (spans.empty()) {
        minAddress = std::numeric_limits<uint32_t>::max();
        maxEnd = 0U;
        return;
    }
    bool sorted = true;
    for (size_t i = 1U; i < spans.size(); ++i) {
        const uint64_t prevEnd =
            uint64_t{spans[i - 1U].Address} + spans[i - 1U].ByteCount;
        if (spans[i].Address < prevEnd) {
            sorted = false;
            break;
        }
    }
    if (!sorted) {
        std::sort(spans.begin(), spans.end(),
                  [](const RawCopySpan& a, const RawCopySpan& b) {
                      return a.Address < b.Address;
                  });
        size_t out = 0U;
        for (const auto& span : spans) {
            if (span.ByteCount == 0U) continue;
            if (out == 0U) {
                spans[out++] = span;
                continue;
            }
            auto& prev = spans[out - 1U];
            const uint64_t prevEnd = uint64_t{prev.Address} + prev.ByteCount;
            const uint64_t curEnd = uint64_t{span.Address} + span.ByteCount;
            if (span.Address <= prevEnd) {
                if (curEnd > prevEnd) {
                    prev.ByteCount = static_cast<uint32_t>(curEnd - prev.Address);
                }
            } else {
                spans[out++] = span;
            }
        }
        spans.resize(out);
    }
    if (spans.empty()) {
        minAddress = std::numeric_limits<uint32_t>::max();
        maxEnd = 0U;
        return;
    }
    minAddress = spans.front().Address;
    maxEnd = uint64_t{spans.back().Address} + spans.back().ByteCount;
}

void Sm3dlNativePicaSubmissionQueue::SubtractSortedOwnedSpans(
    std::vector<RawCopySpan>& spans, std::span<const RawCopySpan> removed,
    uint32_t& minAddress, uint64_t& maxEnd) {
    if (spans.empty() || removed.empty()) {
        return;
    }
    mSpanSubtractScratch.clear();
    mSpanSubtractScratch.reserve(spans.size() + 2U);
    size_t rIdx = 0U;
    for (const auto& span : spans) {
        uint64_t curLow = span.Address;
        const uint64_t spanHigh = curLow + span.ByteCount;
        while (rIdx < removed.size() &&
               uint64_t{removed[rIdx].Address} + removed[rIdx].ByteCount <= curLow) {
            ++rIdx;
        }
        size_t scan = rIdx;
        while (scan < removed.size() && curLow < spanHigh) {
            const uint64_t remLow = removed[scan].Address;
            const uint64_t remHigh = remLow + removed[scan].ByteCount;
            if (remLow >= spanHigh) {
                break;
            }
            if (remLow > curLow) {
                mSpanSubtractScratch.push_back(
                    {static_cast<uint32_t>(curLow),
                     static_cast<uint32_t>(remLow - curLow)});
            }
            curLow = std::max(curLow, remHigh);
            ++scan;
        }
        if (curLow < spanHigh) {
            mSpanSubtractScratch.push_back(
                {static_cast<uint32_t>(curLow),
                 static_cast<uint32_t>(spanHigh - curLow)});
        }
    }
    spans.swap(mSpanSubtractScratch);
    if (spans.empty()) {
        minAddress = std::numeric_limits<uint32_t>::max();
        maxEnd = 0U;
    } else {
        minAddress = spans.front().Address;
        maxEnd = uint64_t{spans.back().Address} + spans.back().ByteCount;
    }
}

std::shared_ptr<const std::vector<uint8_t>>
Sm3dlNativePicaSubmissionQueue::GetZeroCopyBaseBuffer(size_t byteCount) {
    for (const auto& existing : mZeroCopyBaseCache) {
        if (existing != nullptr && existing->size() == byteCount) {
            return existing;
        }
    }
    auto fresh = std::make_shared<std::vector<uint8_t>>(byteCount, 0U);
    if (byteCount <= (4U << 20U)) {
        if (mZeroCopyBaseCache.size() >= 8U) {
            mZeroCopyBaseCache.erase(mZeroCopyBaseCache.begin());
        }
        mZeroCopyBaseCache.push_back(fresh);
    }
    return fresh;
}

void Sm3dlNativePicaSubmissionQueue::SubtractOwnedSpan(
    std::vector<RawCopySpan>& spans, uint32_t address, size_t byteCount) {
    if (byteCount == 0U || spans.empty()) {
        return;
    }
    const uint64_t removedLow = address;
    const uint64_t removedHigh = removedLow + byteCount;
    std::vector<RawCopySpan> kept;
    kept.reserve(spans.size() + 1U);
    for (const auto& span : spans) {
        const uint64_t spanLow = span.Address;
        const uint64_t spanHigh = spanLow + span.ByteCount;
        if (spanHigh <= removedLow || spanLow >= removedHigh) {
            kept.push_back(span);
            continue;
        }
        if (spanLow < removedLow) {
            kept.push_back(
                {span.Address,
                 static_cast<uint32_t>(removedLow - spanLow)});
        }
        if (spanHigh > removedHigh) {
            kept.push_back(
                {static_cast<uint32_t>(removedHigh),
                 static_cast<uint32_t>(spanHigh - removedHigh)});
        }
    }
    spans = std::move(kept);
}

void Sm3dlNativePicaSubmissionQueue::InvalidateRawCopyRange(
    uint32_t physicalAddress, size_t byteCount) {
    if (byteCount == 0U || !mHasRawCopyProducers.load(std::memory_order_acquire)) {
        return;
    }
    BatchAwareQueueLock guard(this, mQueueMutex);
    if (mRawCopyProducers.empty()) {
        return;
    }
    InvalidateRawCopyOwnership(physicalAddress, byteCount,
                               /*recordDeferredDiscard=*/true);
}

void Sm3dlNativePicaSubmissionQueue::InvalidateRawCopyOwnership(
    uint32_t physicalAddress, size_t byteCount, bool recordDeferredDiscard) {
    if (byteCount == 0U || mRawCopyProducers.empty()) {
        return;
    }
    const uint64_t remLow = physicalAddress;
    const uint64_t remHigh = remLow + byteCount;
    if (remHigh <= mRawCopyMinPhys || remLow >= mRawCopyMaxPhysEnd) {
        return;
    }
    const RawCopySpan removedSpan{
        physicalAddress,
        static_cast<uint32_t>(std::min<size_t>(
            byteCount, std::numeric_limits<uint32_t>::max()))};
    const std::array<RawCopySpan, 1> removedArr{removedSpan};
    bool anyChanged = false;
    for (auto& producer : mRawCopyProducers) {
        if (producer.MaxEnd <= remLow || producer.MinAddress >= remHigh) {
            continue;
        }
        SubtractSortedOwnedSpans(producer.Owned, removedArr,
                                 producer.MinAddress, producer.MaxEnd);
        anyChanged = true;
    }
    if (!anyChanged) {
        return;
    }
    std::erase_if(mRawCopyProducers, [](const RawCopyProducer& producer) {
        return producer.Owned.empty();
    });
    RefreshRawCopySpanCache();
    mHasRawCopyProducers.store(!mRawCopyProducers.empty(),
                               std::memory_order_release);
    if (recordDeferredDiscard) {
        std::lock_guard invalidGuard(mInvalidatedRawCopyMutex);
        mInvalidatedRawCopyRanges.emplace_back(physicalAddress, byteCount);
        mHasInvalidatedRawCopyRanges.store(true, std::memory_order_release);
    }
}

void Sm3dlNativePicaSubmissionQueue::RefreshRawCopySpanCache() {
    mRawCopyFlatSpans.clear();
    uint32_t minPhys = std::numeric_limits<uint32_t>::max();
    uint64_t maxPhysEnd = 0U;
    for (auto& producer : mRawCopyProducers) {
        if (producer.Owned.empty()) {
            producer.MinAddress = std::numeric_limits<uint32_t>::max();
            producer.MaxEnd = 0U;
            continue;
        }
        NormalizeSortedOwnedSpans(producer.Owned, producer.MinAddress,
                                  producer.MaxEnd);
        if (producer.MinAddress < minPhys) {
            minPhys = producer.MinAddress;
        }
        if (producer.MaxEnd > maxPhysEnd) {
            maxPhysEnd = producer.MaxEnd;
        }
    }
    mRawCopyMinPhys = minPhys;
    mRawCopyMaxPhysEnd = maxPhysEnd;
}

bool Sm3dlNativePicaSubmissionQueue::OverlapsAnyRawCopyProducer(
    uint32_t physicalAddress, size_t byteCount) const noexcept {
    if (mRawCopyProducers.empty() || byteCount == 0U) {
        return false;
    }
    const uint64_t low = physicalAddress;
    const uint64_t high = low + byteCount;
    if (high <= mRawCopyMinPhys || low >= mRawCopyMaxPhysEnd) {
        return false;
    }
    for (const auto& producer : mRawCopyProducers) {
        if (high <= producer.MinAddress || low >= producer.MaxEnd) {
            continue;
        }
        const auto& owned = producer.Owned;
        if (owned.size() <= 4U) {
            for (const auto& span : owned) {
                const uint64_t spanLow = span.Address;
                const uint64_t spanHigh = spanLow + span.ByteCount;
                if (low < spanHigh && spanLow < high) {
                    return true;
                }
            }
        } else {
            const auto it = std::lower_bound(
                owned.begin(), owned.end(), low,
                [](const RawCopySpan& span, uint64_t targetLow) {
                    return uint64_t{span.Address} + span.ByteCount <= targetLow;
                });
            if (it != owned.end() && uint64_t{it->Address} < high) {
                return true;
            }
        }
    }
    return false;
}

bool Sm3dlNativePicaSubmissionQueue::RegisterRawCopyProducer(
    uint64_t completionId, uint64_t afterDrawSubmissionId,
    std::span<const RawCopySpan> destinations, std::string* error,
    bool outputLinear) {
    if (completionId == 0U) {
        SetError(error, "raw PICA texture copy has no completion identity");
        return false;
    }
    // A replay of the same transfer is the same producer, never a second owner.
    for (const auto& producer : mRawCopyProducers) {
        if (producer.CompletionId == completionId) {
            return true;
        }
    }
    if (!mGuestWriteRegistrar) {
        SetError(error,
                 "raw PICA texture copy requires guest write observation");
        return false;
    }
    RawCopyProducer producer;
    producer.CompletionId = completionId;
    producer.AfterDrawSubmissionId = afterDrawSubmissionId;
    producer.OutputLinear = outputLinear;
    producer.Owned.reserve(destinations.size());
    const bool skipObserve = mNextRawCopyPreObserved;
    for (const auto& span : destinations) {
        if (span.ByteCount == 0U) {
            continue;
        }
        if (!skipObserve && !ObservePhysicalWriteSpan(span.Address, span.ByteCount)) {
            SetError(error,
                     "raw PICA texture copy destination cannot be observed: an "
                     "escaped writable pointer overlaps it");
            return false;
        }
        producer.Owned.push_back(span);
    }
    if (producer.Owned.empty()) {
        SetError(error, "raw PICA texture copy owns no destination bytes");
        return false;
    }
    NormalizeSortedOwnedSpans(producer.Owned, producer.MinAddress, producer.MaxEnd);
    // Track whether this registration covers any physical byte not already owned
    // by an existing active producer. When all destination bytes were already
    // owned (steady-state persistent RTT copy), any texture previously verified
    // disjoint from mRawCopyProducers remains provably disjoint without re-scan.
    bool addsNewCoverage = false;
    for (const auto& span : producer.Owned) {
        const uint64_t spanLow = span.Address;
        const uint64_t spanHigh = spanLow + span.ByteCount;
        uint64_t covered = 0U;
        for (const auto& existing : mRawCopyProducers) {
            if (existing.MaxEnd <= spanLow || existing.MinAddress >= spanHigh) {
                continue;
            }
            for (const auto& eSpan : existing.Owned) {
                const uint64_t eLow = eSpan.Address;
                const uint64_t eHigh = eLow + eSpan.ByteCount;
                if (eHigh <= spanLow || eLow >= spanHigh) {
                    continue;
                }
                covered += std::min(spanHigh, eHigh) - std::max(spanLow, eLow);
            }
        }
        if (covered < span.ByteCount) {
            addsNewCoverage = true;
            break;
        }
    }
    if (addsNewCoverage) {
        ++mRawCopyNewCoverageEpoch;
    }
    // The newest copy takes its bytes back from every older producer in a
    // single O(N + M) pass, preserving the disjoint sorted-span invariant.
    for (auto& existing : mRawCopyProducers) {
        if (existing.MaxEnd <= producer.MinAddress ||
            existing.MinAddress >= producer.MaxEnd) {
            continue;
        }
        SubtractSortedOwnedSpans(existing.Owned, producer.Owned,
                                 existing.MinAddress, existing.MaxEnd);
    }
    std::erase_if(mRawCopyProducers, [](const RawCopyProducer& existing) {
        return existing.Owned.empty();
    });
    mRawCopyProducers.push_back(std::move(producer));
    RefreshRawCopySpanCache();
    mHasRawCopyProducers.store(true, std::memory_order_release);
    mRawCopyCaptures.fetch_add(1U, std::memory_order_relaxed);
    if (outputLinear) {
        mRawCopyB2lCaptures.fetch_add(1U, std::memory_order_relaxed);
    }
    return true;
}

void Sm3dlNativePicaSubmissionQueue::CollectCopyReferences(
    uint64_t drawSubmissionId, uint32_t physicalAddress, size_t byteCount,
    std::vector<Fast::Renderer3ds::PicaTextureCopyReference>& out) const {
    out.clear();
    if (mRawCopyProducers.empty() || byteCount == 0U ||
        byteCount > std::numeric_limits<uint32_t>::max()) {
        return;
    }
    const uint64_t textureLow = physicalAddress;
    const uint64_t textureHigh = textureLow + byteCount;
    if (textureHigh <= mRawCopyMinPhys || textureLow >= mRawCopyMaxPhysEnd) {
        return;
    }
    // Every producer's Owned list is sorted and pairwise disjoint against all
    // other producers (maintained by RegisterRawCopyProducer and
    // InvalidateRawCopyOwnership), so each overlapping slice belongs to at most
    // one producer with zero inner-loop subtraction or heap allocations.
    uint64_t claimedBytes = 0U;
    for (auto producer = mRawCopyProducers.rbegin();
         producer != mRawCopyProducers.rend(); ++producer) {
        if (producer->AfterDrawSubmissionId >= drawSubmissionId ||
            producer->MaxEnd <= textureLow ||
            producer->MinAddress >= textureHigh) {
            continue;
        }
        const auto& owned = producer->Owned;
        auto it = owned.size() <= 4U
                      ? owned.begin()
                      : std::lower_bound(
                            owned.begin(), owned.end(), textureLow,
                            [](const RawCopySpan& span, uint64_t targetLow) {
                                return uint64_t{span.Address} + span.ByteCount <=
                                       targetLow;
                            });
        for (; it != owned.end(); ++it) {
            const uint64_t spanLow = it->Address;
            if (spanLow >= textureHigh) {
                break;
            }
            const uint64_t spanHigh = spanLow + it->ByteCount;
            if (spanHigh <= textureLow) {
                continue;
            }
            const uint32_t low = static_cast<uint32_t>(std::max(spanLow, textureLow));
            const uint32_t high = static_cast<uint32_t>(std::min(spanHigh, textureHigh));
            const uint32_t len = high - low;
            out.push_back({producer->CompletionId,
                           producer->AfterDrawSubmissionId,
                           low, len});
            claimedBytes += len;
        }
        if (claimedBytes >= byteCount) {
            break;
        }
    }
}

bool Sm3dlNativePicaSubmissionQueue::CaptureTextureResources(
    Sm3dlPicaDrawSubmission& submission, uint64_t& drawGlobalCert,
    size_t l1SetMask, CertStampBatch& certStamps, std::string* error) {
    for (size_t textureIndex = 0;
         textureIndex < submission.State.Textures.size(); ++textureIndex) {
        const auto& texture = submission.State.Textures[textureIndex];
        if (!texture.Enabled) {
            continue;
        }
        // Without a custom payload transform, the cached texel bytes and hashes
        // depend strictly on (PhysicalAddress, Width, Height, Format, Type,
        // MaxMipLevel). Zeroing sampler-only fields shares one snapshot across
        // submeshes that bind the same texture with different wrap/filter/LOD
        // state, avoiding redundant copies and FNV-1a passes on area loads.
        const bool payloadTransformActive = static_cast<bool>(mTexturePayloadTransform);
        const TextureSnapshotKey key{
            texture.PhysicalAddress,
            texture.Width,
            texture.Height,
            payloadTransformActive ? texture.LodBiasRaw : int16_t{0},
            texture.Format,
            texture.Type,
            payloadTransformActive ? texture.WrapS : uint8_t{0U},
            payloadTransformActive ? texture.WrapT : uint8_t{0U},
            payloadTransformActive ? texture.MinMipLevel : uint8_t{0U},
            texture.MaxMipLevel,
            payloadTransformActive && texture.MinLinear,
            payloadTransformActive && texture.MagLinear,
            payloadTransformActive && texture.MipLinear,
            0U,
        };
        const size_t l1Set = TextureSnapshotKeyHash{}(key) & l1SetMask;
        TextureSnapshotCacheMap::value_type* cachedNode = nullptr;
        bool lookedUpCache = false;
        uint32_t resolvedGuestAddr = 0U;
        bool hasResolvedGuestAddr = false;
        std::optional<uint64_t> cachedWriteGen;
        bool hasCachedWriteGen = false;
        size_t cachedWriteGenBytes = 0U;
        if (mMemory.HasNativeMemory()) {
            cachedNode = mTextureSnapshotL1.Find(l1Set, key);
            if (cachedNode == nullptr) {
                auto cached = mTextureSnapshotCache.find(key);
                if (cached != mTextureSnapshotCache.end()) {
                    cachedNode = &*cached;
                    mTextureSnapshotL1.Insert(l1Set, cachedNode);
                }
            }
            lookedUpCache = true;
            if (cachedNode != nullptr &&
                cachedNode->second.SourceBytes != nullptr &&
                cachedNode->second.ResolvedBytes != nullptr) {
                const size_t cachedByteCount =
                    cachedNode->second.SourceBytes->size();
                if (cachedByteCount > 0U) {
                    const uint64_t certBefore = drawGlobalCert;
                    bool verified =
                        certBefore != 0U &&
                        cachedNode->second.LastVerifiedGlobalCert == certBefore;
                    const bool hasRawCopyProducers =
                        mHasRawCopyProducers.load(std::memory_order_relaxed);
                    if (verified &&
                        (!hasRawCopyProducers ||
                         cachedNode->second.LastVerifiedRawCopyEpoch ==
                             mRawCopyNewCoverageEpoch)) [[likely]] {
                        cachedNode->second.LastUsedSequence = ++mTextureSnapshotSequence;
                        if (mRuntimeProfilingEnabled) {
                            ++mRuntimeProfile.TextureSnapshotCacheHits;
                        }
                        auto& resource = submission.Resources.emplace_back(
                            Sm3dlPicaResourceKind::Texture,
                            static_cast<uint8_t>(textureIndex),
                            texture.PhysicalAddress,
                            cachedNode->second.ResolvedBytes,
                            cachedNode->second.ContentHash,
                            cachedNode->second.BaseLevelContentHash);
                        resource.SharedPageHashes = cachedNode->second.PageHashes;
                        if (mTextureSnapshotTransform) {
                            mTextureSnapshotTransform(texture, resource);
                        }
                        continue;
                    }
                    const bool overlapsRawCopy =
                        hasRawCopyProducers &&
                        cachedNode->second.LastVerifiedRawCopyEpoch !=
                            mRawCopyNewCoverageEpoch &&
                        OverlapsAnyRawCopyProducer(texture.PhysicalAddress,
                                                   cachedByteCount);
                    if (!overlapsRawCopy) {
                        if (hasRawCopyProducers) {
                            cachedNode->second.LastVerifiedRawCopyEpoch =
                                mRawCopyNewCoverageEpoch;
                        }
                        if (!verified) {
                            std::optional<uint64_t> sourceWriteGeneration;
                            if (!mMemory.HasPhysicalAliases()) {
                                if (cachedNode->second.HasCachedGuestAddress) {
                                    resolvedGuestAddr =
                                        cachedNode->second.CachedGuestAddress;
                                    hasResolvedGuestAddr = true;
                                    sourceWriteGeneration =
                                        mMemory.RangeWriteGenerationGuest(
                                            resolvedGuestAddr, cachedByteCount);
                                } else if (mMemory.TranslateSingleGuest(
                                               texture.PhysicalAddress,
                                               cachedByteCount,
                                               resolvedGuestAddr)) {
                                    hasResolvedGuestAddr = true;
                                    cachedNode->second.CachedGuestAddress =
                                        resolvedGuestAddr;
                                    cachedNode->second.HasCachedGuestAddress = true;
                                    sourceWriteGeneration =
                                        mMemory.RangeWriteGenerationGuest(
                                            resolvedGuestAddr, cachedByteCount);
                                } else {
                                    sourceWriteGeneration =
                                        mMemory.RangeWriteGeneration(
                                            texture.PhysicalAddress,
                                            cachedByteCount);
                                }
                            } else {
                                sourceWriteGeneration = SnapshotWriteGeneration(
                                    texture.PhysicalAddress, cachedByteCount);
                            }
                            cachedWriteGen = sourceWriteGeneration;
                            hasCachedWriteGen = true;
                            cachedWriteGenBytes = cachedByteCount;
                            if (sourceWriteGeneration.has_value() &&
                                cachedNode->second.SourceWriteGeneration ==
                                    *sourceWriteGeneration) {
                                verified = true;
                                const bool isFalseSharing = IsCertFalseSharingLocked(
                                    cachedNode->second.LastFalseShareEpoch,
                                    cachedNode->second.RecentFalseShares);
                                if (certBefore != 0U && !isFalseSharing &&
                                    RegisterGpuCertPagesLocked(
                                        texture.PhysicalAddress, cachedByteCount,
                                        hasResolvedGuestAddr, resolvedGuestAddr)) {
                                    certStamps.Add(&cachedNode->second.LastVerifiedGlobalCert);
                                }
                            }
                        }
                        if (verified) {
                            cachedNode->second.LastUsedSequence = ++mTextureSnapshotSequence;
                            if (mRuntimeProfilingEnabled) {
                                ++mRuntimeProfile.TextureSnapshotCacheHits;
                            }
                            auto& resource = submission.Resources.emplace_back(
                                Sm3dlPicaResourceKind::Texture,
                                static_cast<uint8_t>(textureIndex),
                                texture.PhysicalAddress,
                                cachedNode->second.ResolvedBytes,
                                cachedNode->second.ContentHash,
                                cachedNode->second.BaseLevelContentHash);
                            resource.SharedPageHashes = cachedNode->second.PageHashes;
                            if (mTextureSnapshotTransform) {
                                mTextureSnapshotTransform(texture, resource);
                            }
                            continue;
                        }
                    }
                }
            }
        }
        const auto byteCount = Sm3dlPicaTextureMipChainByteSize(texture);
        if (!byteCount.has_value()) {
            // An enabled unit without texels (zero width or height, format 14
            // or 15, more mip levels than a texture has) reads as Azahar's null
            // surface: the draw goes on with the unit disabled instead of
            // failing the command list and the GX queue behind it (some titles
            // enable one at boot).
            if (!mInvalidTextureLogged) {
                mInvalidTextureLogged = true;
                std::fprintf(stderr,
                             "SM3DL_PICA_TEXTURE_WITHOUT_TEXELS unit=%zu address=0x%08X width=%u height=%u "
                             "format=%u type=%u max_level=%u (drawn as disabled; logged once)\n",
                             textureIndex, texture.PhysicalAddress, unsigned{texture.Width},
                             unsigned{texture.Height}, unsigned{texture.Format}, unsigned{texture.Type},
                             unsigned{texture.MaxMipLevel});
            }
            ++mInvalidTexturesDisabled;
            submission.State.Textures[textureIndex].Enabled = false;
            continue;
        }
        Sm3dlPicaResourceSnapshot resource;
        resource.Kind = Sm3dlPicaResourceKind::Texture;
        resource.Slot = static_cast<uint8_t>(textureIndex);
        resource.PhysicalAddress = texture.PhysicalAddress;
        if (!mRawCopyProducers.empty()) {
            CollectCopyReferences(submission.Id, resource.PhysicalAddress,
                                  *byteCount, resource.CopyReferences);
        }
        if (!resource.CopyReferences.empty()) {
            // Never read/hash a promised GPU write to build its own sampler.
            // Keep only CPU-owned gaps in an immutable base; referenced slots
            // are deliberately absent content, replaced by the GPU derivation.
            bool refsSorted = true;
            for (size_t i = 1U; i < resource.CopyReferences.size(); ++i) {
                if (resource.CopyReferences[i].PhysicalAddress <
                    resource.CopyReferences[i - 1U].PhysicalAddress) {
                    refsSorted = false;
                    break;
                }
            }
            if (!refsSorted) {
                std::sort(resource.CopyReferences.begin(), resource.CopyReferences.end(),
                    [](const auto& a, const auto& b) { return a.PhysicalAddress < b.PhysicalAddress; });
            }
            uint64_t coveredBytes = 0U;
            uint64_t layoutHash = 1469598103934665603ULL;
            for (const auto& reference : resource.CopyReferences) {
                coveredBytes += reference.ByteCount;
                layoutHash ^= (uint64_t{reference.PhysicalAddress} << 32U) | reference.ByteCount;
                layoutHash *= 1099511628211ULL;
            }
            if (coveredBytes >= *byteCount) {
                resource.SharedBytes = GetZeroCopyBaseBuffer(*byteCount);
            } else {
                const CopyBaseCacheKey baseKey{resource.PhysicalAddress, *byteCount, layoutHash};
                CopyBaseCacheEntry* baseEntry = nullptr;
                for (auto& entry : mCopyBaseCache) {
                    if (entry.Key == baseKey) {
                        baseEntry = &entry;
                        break;
                    }
                }
                const uint64_t certBefore = drawGlobalCert;
                bool reuseBase = false;
                uint32_t baseGuestAddr = 0U;
                bool hasBaseGuestAddr = false;
                std::optional<uint64_t> baseWriteGen;
                if (baseEntry != nullptr && baseEntry->Bytes != nullptr) {
                    if (certBefore != 0U && baseEntry->LastVerifiedGlobalCert == certBefore) {
                        reuseBase = true;
                    } else if (mMemory.HasNativeMemory() && !mMemory.HasPhysicalAliases()) {
                        if (baseEntry->HasCachedGuestAddress) {
                            baseGuestAddr = baseEntry->CachedGuestAddress;
                            hasBaseGuestAddr = true;
                        } else if (mMemory.TranslateSingleGuest(resource.PhysicalAddress, *byteCount, baseGuestAddr)) {
                            baseEntry->CachedGuestAddress = baseGuestAddr;
                            baseEntry->HasCachedGuestAddress = true;
                            hasBaseGuestAddr = true;
                        }
                        if (hasBaseGuestAddr) {
                            baseWriteGen = mMemory.RangeWriteGenerationGuest(baseGuestAddr, *byteCount);
                            if (baseWriteGen.has_value() && baseEntry->SourceWriteGeneration == *baseWriteGen) {
                                reuseBase = true;
                                if (certBefore != 0U &&
                                    RegisterGpuCertPagesLocked(
                                        resource.PhysicalAddress, *byteCount,
                                        hasBaseGuestAddr, baseGuestAddr)) {
                                    certStamps.Add(&baseEntry->LastVerifiedGlobalCert);
                                }
                            } else {
                                // DeferWrites on raw-copy spans can bump the shared page
                                // generation without modifying the CPU-owned padding gaps;
                                // compare only the gaps via zero-copy ViewGuest.
                                bool allGapsMatch = true;
                                uint64_t next = resource.PhysicalAddress;
                                const uint64_t end = next + *byteCount;
                                const auto checkGap = [&](uint64_t high) -> bool {
                                    if (next >= high) return true;
                                    const size_t offset = static_cast<size_t>(next - resource.PhysicalAddress);
                                    const size_t len = static_cast<size_t>(high - next);
                                    const auto view = mMemory.ViewGuest(baseGuestAddr + static_cast<uint32_t>(offset), len);
                                    if (view.size() != len) return false;
                                    return std::memcmp(baseEntry->Bytes->data() + offset, view.data(), len) == 0;
                                };
                                for (const auto& reference : resource.CopyReferences) {
                                    if (!checkGap(reference.PhysicalAddress)) {
                                        allGapsMatch = false;
                                        break;
                                    }
                                    next = uint64_t{reference.PhysicalAddress} + reference.ByteCount;
                                }
                                if (allGapsMatch && !checkGap(end)) {
                                    allGapsMatch = false;
                                }
                                if (allGapsMatch) {
                                    reuseBase = true;
                                    baseEntry->SourceWriteGeneration = baseWriteGen.value_or(0U);
                                    if (certBefore != 0U && baseWriteGen.has_value() &&
                                        RegisterGpuCertPagesLocked(
                                            resource.PhysicalAddress, *byteCount,
                                            hasBaseGuestAddr, baseGuestAddr)) {
                                        certStamps.Add(&baseEntry->LastVerifiedGlobalCert);
                                    }
                                }
                            }
                        }
                    }
                }
                if (reuseBase) {
                    baseEntry->LastUsedSequence = ++mCopyBaseCacheSequence;
                    resource.SharedBytes = baseEntry->Bytes;
                } else {
                    auto base = std::make_shared<std::vector<uint8_t>>(*byteCount, 0U);
                    if (!hasBaseGuestAddr && mMemory.HasNativeMemory() && !mMemory.HasPhysicalAliases()) {
                        if (mMemory.TranslateSingleGuest(resource.PhysicalAddress, *byteCount, baseGuestAddr)) {
                            hasBaseGuestAddr = true;
                        }
                    }
                    uint64_t next = resource.PhysicalAddress;
                    const uint64_t end = next + *byteCount;
                    const auto copyGap = [&](uint64_t high) {
                        if (next >= high) return true;
                        const size_t offset = static_cast<size_t>(next - resource.PhysicalAddress);
                        const size_t len = static_cast<size_t>(high - next);
                        if (hasBaseGuestAddr) {
                            const auto view = mMemory.ViewGuest(baseGuestAddr + static_cast<uint32_t>(offset), len);
                            if (view.size() == len) {
                                std::memcpy(base->data() + offset, view.data(), len);
                                return true;
                            }
                        }
                        return mMemory.Read(static_cast<uint32_t>(next),
                            std::span<uint8_t>(*base).subspan(offset, len));
                    };
                    for (const auto& reference : resource.CopyReferences) {
                        if (!copyGap(reference.PhysicalAddress)) {
                            SetError(error, "PICA copied texture has an unmapped CPU-owned gap");
                            return false;
                        }
                        next = uint64_t{reference.PhysicalAddress} + reference.ByteCount;
                    }
                    if (!copyGap(end)) {
                        SetError(error, "PICA copied texture has an unmapped CPU-owned tail");
                        return false;
                    }
                    if (mMemory.HasNativeMemory() && *byteCount <= (4U << 20U)) {
                        if (!baseWriteGen.has_value() && hasBaseGuestAddr) {
                            baseWriteGen = mMemory.RangeWriteGenerationGuest(baseGuestAddr, *byteCount);
                        }
                        if (baseEntry != nullptr) {
                            baseEntry->Bytes = base;
                            baseEntry->SourceWriteGeneration = baseWriteGen.value_or(0U);
                            baseEntry->LastVerifiedGlobalCert = 0U;
                            baseEntry->LastUsedSequence = ++mCopyBaseCacheSequence;
                            if (hasBaseGuestAddr) {
                                baseEntry->CachedGuestAddress = baseGuestAddr;
                                baseEntry->HasCachedGuestAddress = true;
                            }
                        } else {
                            constexpr size_t kMaxCopyBaseEntries = 16U;
                            constexpr size_t kMaxCopyBaseBytes = 16U << 20U;
                            while ((mCopyBaseCache.size() >= kMaxCopyBaseEntries ||
                                    mCopyBaseCacheBytes + *byteCount > kMaxCopyBaseBytes) &&
                                   !mCopyBaseCache.empty()) {
                                auto oldest = std::min_element(
                                    mCopyBaseCache.begin(), mCopyBaseCache.end(),
                                    [](const CopyBaseCacheEntry& a, const CopyBaseCacheEntry& b) {
                                        return a.LastUsedSequence < b.LastUsedSequence;
                                    });
                                mCopyBaseCacheBytes -= oldest->Bytes != nullptr ? oldest->Bytes->size() : 0U;
                                mCopyBaseCache.erase(oldest);
                            }
                            CopyBaseCacheEntry fresh{};
                            fresh.Key = baseKey;
                            fresh.Bytes = base;
                            fresh.SourceWriteGeneration = baseWriteGen.value_or(0U);
                            fresh.LastUsedSequence = ++mCopyBaseCacheSequence;
                            fresh.CachedGuestAddress = baseGuestAddr;
                            fresh.HasCachedGuestAddress = hasBaseGuestAddr;
                            mCopyBaseCacheBytes += *byteCount;
                            mCopyBaseCache.push_back(std::move(fresh));
                            baseEntry = &mCopyBaseCache.back();
                        }
                        if (certBefore != 0U && baseWriteGen.has_value() &&
                            RegisterGpuCertPagesLocked(
                                resource.PhysicalAddress, *byteCount,
                                hasBaseGuestAddr, baseGuestAddr)) {
                            certStamps.Add(&baseEntry->LastVerifiedGlobalCert);
                        }
                    }
                    resource.SharedBytes = std::move(base);
                }
            }
            if (mRuntimeProfilingEnabled) {
                mRuntimeProfile.TextureCopyReferences += resource.CopyReferences.size();
                for (const auto& reference : resource.CopyReferences)
                    mRuntimeProfile.TextureCopyReferencedBytes += reference.ByteCount;
            }
            // Asset replacement/HD-font transforms require native CPU content;
            // a device-produced version is not an immutable title asset.
            submission.Resources.push_back(std::move(resource));
            continue;
        }
        const uint64_t globalCertAfter =
            (*byteCount > 0U && drawGlobalCert != 0U) ? drawGlobalCert : 0U;
        if (hasCachedWriteGen && cachedWriteGenBytes != *byteCount) {
            hasCachedWriteGen = false;
            hasResolvedGuestAddr = false;
        }
        std::optional<uint64_t> sourceWriteGeneration;
        if (hasCachedWriteGen) {
            sourceWriteGeneration = cachedWriteGen;
        } else if (*byteCount > 0U && !mMemory.HasPhysicalAliases()) {
            if (!hasResolvedGuestAddr &&
                mMemory.TranslateSingleGuest(resource.PhysicalAddress,
                                             *byteCount, resolvedGuestAddr)) {
                hasResolvedGuestAddr = true;
            }
            if (hasResolvedGuestAddr) {
                sourceWriteGeneration = mMemory.RangeWriteGenerationGuest(
                    resolvedGuestAddr, *byteCount);
            } else {
                sourceWriteGeneration = mMemory.RangeWriteGeneration(
                    resource.PhysicalAddress, *byteCount);
            }
        } else {
            sourceWriteGeneration =
                SnapshotWriteGeneration(resource.PhysicalAddress, *byteCount);
        }
        if (!lookedUpCache) {
            cachedNode = mTextureSnapshotL1.Find(l1Set, key);
            if (cachedNode == nullptr) {
                auto cached = mTextureSnapshotCache.find(key);
                if (cached != mTextureSnapshotCache.end()) {
                    cachedNode = &*cached;
                    mTextureSnapshotL1.Insert(l1Set, cachedNode);
                }
            }
        }
        if (mMemory.HasNativeMemory() && *byteCount > 0U &&
            cachedNode != nullptr && sourceWriteGeneration.has_value() &&
            cachedNode->second.SourceBytes != nullptr &&
            cachedNode->second.ResolvedBytes != nullptr &&
            cachedNode->second.SourceBytes->size() == *byteCount &&
            cachedNode->second.SourceWriteGeneration == *sourceWriteGeneration) {
            cachedNode->second.LastUsedSequence = ++mTextureSnapshotSequence;
            if (mRuntimeProfilingEnabled) {
                ++mRuntimeProfile.TextureSnapshotCacheHits;
            }
            if (globalCertAfter != 0U &&
                RegisterGpuCertPagesLocked(resource.PhysicalAddress, *byteCount,
                                           hasResolvedGuestAddr,
                                           resolvedGuestAddr)) {
                certStamps.Add(&cachedNode->second.LastVerifiedGlobalCert);
            }
            resource.SharedBytes = cachedNode->second.ResolvedBytes;
            resource.SharedPageHashes = cachedNode->second.PageHashes;
            resource.ContentHash = cachedNode->second.ContentHash;
            resource.ContentHashAvailable = true;
            resource.BaseLevelContentHash = cachedNode->second.BaseLevelContentHash;
            resource.BaseLevelContentHashAvailable = true;
            if (mTextureSnapshotTransform) mTextureSnapshotTransform(texture, resource);
            submission.Resources.push_back(std::move(resource));
            continue;
        }
        std::optional<std::span<const uint8_t>> source;
        if (hasResolvedGuestAddr && *byteCount > 0U &&
            mMemory.HasNativeMemory() && !mMemory.HasPhysicalAliases()) {
            const auto span = mMemory.ViewGuest(resolvedGuestAddr, *byteCount);
            if (span.size() == *byteCount) {
                source = span;
            }
        } else {
            source = mMemory.View(resource.PhysicalAddress, *byteCount);
        }
        if (!source.has_value()) {
            // Texels outside mapped guest memory read as Azahar's null
            // surface too: the unit is drawn as disabled instead of failing
            // the command list, which left the GX queue stopped (some titles
            // otherwise render nothing after boot).
            if (!mUnmappedTextureLogged) {
                mUnmappedTextureLogged = true;
                std::fprintf(stderr,
                             "SM3DL_PICA_TEXTURE_UNMAPPED unit=%zu address=0x%08X bytes=%zu width=%u height=%u "
                             "format=%u (drawn as disabled; logged once)\n",
                             textureIndex, texture.PhysicalAddress, static_cast<size_t>(*byteCount),
                             unsigned{texture.Width}, unsigned{texture.Height}, unsigned{texture.Format});
            }
            ++mInvalidTexturesDisabled;
            submission.State.Textures[textureIndex].Enabled = false;
            continue;
        }
        const auto textureEntryBytes = [](const TextureSnapshotCacheEntry& e) noexcept -> size_t {
            size_t bytes = e.SourceBytes != nullptr ? e.SourceBytes->size() : 0U;
            if (e.ResolvedBytes != nullptr && e.ResolvedBytes != e.SourceBytes) {
                bytes += e.ResolvedBytes->size();
            }
            for (const auto& slot : e.RecycledPool) {
                if (slot.Bytes != nullptr &&
                    slot.Bytes.get() != e.SourceBytes.get() &&
                    slot.Bytes.get() != e.ResolvedBytes.get()) {
                    bytes += slot.Bytes->size();
                }
            }
            return bytes;
        };
        constexpr size_t kLargeDynamicTexturePageTrackBytes = 128U << 10;
        constexpr size_t kLargeDynamicTexturePoolMaxSlots = 4U;
        const bool eligiblePageIncremental =
            source->size() >= kLargeDynamicTexturePageTrackBytes &&
            !mTexturePayloadTransform && hasResolvedGuestAddr &&
            mMemory.HasNativeMemory() && !mMemory.HasPhysicalAliases();
        uint64_t pageMinGen = 0U;
        uint64_t pageMaxGen = 0U;
        const bool havePageGens =
            eligiblePageIncremental &&
            mMemory.ReadRangePageWriteGenerationsGuest(
                resolvedGuestAddr, source->size(), mTexturePageWriteGenerations,
                pageMinGen, pageMaxGen);
        if (havePageGens) {
            sourceWriteGeneration = pageMaxGen;
        }
        const bool cacheMetadataAvailable = cachedNode != nullptr;
        const bool versionHit = cacheMetadataAvailable && sourceWriteGeneration.has_value() &&
            cachedNode->second.SourceBytes != nullptr &&
            cachedNode->second.SourceBytes->size() == source->size() &&
            cachedNode->second.SourceWriteGeneration == *sourceWriteGeneration;
        const bool compared = cacheMetadataAvailable && !versionHit;
        const bool canUsePageDiff =
            compared && havePageGens &&
            cachedNode->second.SourceBytes != nullptr &&
            cachedNode->second.ResolvedBytes == cachedNode->second.SourceBytes &&
            cachedNode->second.SourceBytes->size() == source->size() &&
            cachedNode->second.PageGens.size() == mTexturePageWriteGenerations.size() &&
            cachedNode->second.PageHashes != nullptr &&
            cachedNode->second.PageHashes->size() == (source->size() >> 12U);
        bool cacheHit = versionHit;
        size_t comparedBytesCount = 0U;
        if (canUsePageDiff) {
            const uint32_t firstGuestPage = resolvedGuestAddr >> 12U;
            const auto& prevGens = cachedNode->second.PageGens;
            const uint8_t* const prevData = cachedNode->second.SourceBytes->data();
            const uint8_t* const curData = source->data();
            bool anyDiff = false;
            for (size_t gp = 0U; gp < mTexturePageWriteGenerations.size(); ++gp) {
                if (mTexturePageWriteGenerations[gp] == prevGens[gp]) {
                    continue;
                }
                const uint64_t pageGuestStart =
                    static_cast<uint64_t>(firstGuestPage + gp) << 12U;
                const size_t byteStart =
                    pageGuestStart > resolvedGuestAddr
                        ? static_cast<size_t>(pageGuestStart - resolvedGuestAddr)
                        : 0U;
                const size_t byteEnd = std::min<size_t>(
                    source->size(),
                    static_cast<size_t>((pageGuestStart + 4096ULL) - resolvedGuestAddr));
                const size_t len = byteEnd - byteStart;
                comparedBytesCount += len;
                if (std::memcmp(prevData + byteStart, curData + byteStart, len) != 0) {
                    anyDiff = true;
                    break;
                }
            }
            cacheHit = !anyDiff;
            if (cacheHit) {
                cachedNode->second.PageGens = mTexturePageWriteGenerations;
            }
        } else if (compared) {
            comparedBytesCount = source->size();
            cacheHit =
                (cachedNode->second.SourceBytes != nullptr &&
                 cachedNode->second.SourceBytes->size() == source->size() &&
                 std::memcmp(cachedNode->second.SourceBytes->data(),
                             source->data(), source->size()) == 0) ||
                (cachedNode->second.SourceBytes == nullptr &&
                 cachedNode->second.SourceHash == HashSnapshotBytes(*source));
        }
        bool textureRelocationAlias = false;
        if (!cacheHit || cachedNode->second.ResolvedBytes == nullptr) {
            const auto baseLevelBytes = Sm3dlPicaTextureMipLevelByteSize(texture, 0U);
            if (!baseLevelBytes.has_value() || *baseLevelBytes > source->size()) {
                SetError(error, "PICA texture base mip is invalid");
                return false;
            }
            TextureContentAlias* texAlias =
                (!mTexturePayloadTransform && !source->empty())
                    ? FindTextureContentAliasLocked(texture.Format, *baseLevelBytes, *source)
                    : nullptr;
            if (texAlias != nullptr) {
                textureRelocationAlias = true;
                if (mRuntimeProfilingEnabled) {
                    if (compared) mRuntimeProfile.TextureSnapshotComparedBytes += comparedBytesCount;
                    mRuntimeProfile.TextureSnapshotComparedBytes += source->size();
                    ++mRuntimeProfile.TextureSnapshotCacheHits;
                }
                TextureSnapshotCacheEntry entry;
                entry.SourceBytes = texAlias->Bytes;
                entry.ResolvedBytes = texAlias->Bytes;
                entry.SourceHash = texAlias->SourceHash;
                entry.ContentHash = texAlias->ContentHash;
                entry.BaseLevelContentHash = texAlias->BaseLevelContentHash;
                if (havePageGens && texAlias->PageHashes != nullptr &&
                    texAlias->PageHashes->size() == (source->size() >> 12U)) {
                    entry.PageHashes = texAlias->PageHashes;
                    entry.PageGens = mTexturePageWriteGenerations;
                }
                entry.LastUsedSequence = ++mTextureSnapshotSequence;
                const size_t newBytes = textureEntryBytes(entry);
                if (cachedNode != nullptr) {
                    const size_t oldBytes = textureEntryBytes(cachedNode->second);
                    if (mTextureSnapshotCacheBytes >= oldBytes) {
                        mTextureSnapshotCacheBytes -= oldBytes;
                    } else {
                        mTextureSnapshotCacheBytes = 0U;
                    }
                    mTextureSnapshotCacheBytes += newBytes;
                    cachedNode->second = std::move(entry);
                } else {
                    mTextureSnapshotCacheBytes += newBytes;
                    auto [inserted, _] =
                        mTextureSnapshotCache.emplace(key, std::move(entry));
                    cachedNode = &*inserted;
                    mTextureSnapshotL1.Insert(l1Set, cachedNode);
                }
            } else {
                if (mRuntimeProfilingEnabled) {
                    if (compared) mRuntimeProfile.TextureSnapshotComparedBytes += comparedBytesCount;
                    if (cacheHit) {
                        ++mRuntimeProfile.TextureSnapshotCacheHits;
                    } else {
                        ++mRuntimeProfile.TextureSnapshotCacheMisses;
                    }
                }
                if (canUsePageDiff) {
                    auto& existing = cachedNode->second;
                    // Release this dynamic atlas's pooled buffers from the static
                    // content alias index so RecycledPool can reclaim use_count()==1
                    // slots without allocating a fresh full-atlas buffer.
                    for (const auto& candidate : existing.RecycledPool) {
                        if (candidate.Bytes != nullptr &&
                            candidate.Bytes.get() != existing.SourceBytes.get() &&
                            candidate.Bytes.use_count() == 2L) {
                            EraseTextureContentAliasByBytesLocked(
                                texture.Format, *baseLevelBytes, *candidate.Bytes);
                        }
                    }
                    const size_t oldBytes = textureEntryBytes(existing);
                    const uint32_t firstGuestPage = resolvedGuestAddr >> 12U;
                    size_t chosenSlot = existing.RecycledPool.size();
                    for (size_t s = 0U; s < existing.RecycledPool.size(); ++s) {
                        auto& candidate = existing.RecycledPool[s];
                        if (candidate.Bytes != nullptr &&
                            candidate.Bytes->size() == source->size() &&
                            candidate.Bytes.use_count() == 1L) {
                            std::atomic_thread_fence(std::memory_order_acquire);
                            chosenSlot = s;
                            break;
                        }
                    }
                    std::shared_ptr<std::vector<uint8_t>> targetBytes;
                    size_t copiedBytesCount = 0U;
                    if (chosenSlot < existing.RecycledPool.size()) {
                        auto& slot = existing.RecycledPool[chosenSlot];
                        targetBytes = slot.Bytes;
                        if (slot.PageGens.size() != mTexturePageWriteGenerations.size()) {
                            std::memcpy(targetBytes->data(), source->data(), source->size());
                            copiedBytesCount = source->size();
                            slot.PageGens = mTexturePageWriteGenerations;
                        } else {
                            for (size_t gp = 0U; gp < mTexturePageWriteGenerations.size(); ++gp) {
                                if (slot.PageGens[gp] == mTexturePageWriteGenerations[gp]) {
                                    continue;
                                }
                                const uint64_t pageGuestStart =
                                    static_cast<uint64_t>(firstGuestPage + gp) << 12U;
                                const size_t byteStart =
                                    pageGuestStart > resolvedGuestAddr
                                        ? static_cast<size_t>(pageGuestStart - resolvedGuestAddr)
                                        : 0U;
                                const size_t byteEnd = std::min<size_t>(
                                    source->size(),
                                    static_cast<size_t>((pageGuestStart + 4096ULL) - resolvedGuestAddr));
                                const size_t len = byteEnd - byteStart;
                                std::memcpy(targetBytes->data() + byteStart,
                                            source->data() + byteStart, len);
                                copiedBytesCount += len;
                                slot.PageGens[gp] = mTexturePageWriteGenerations[gp];
                            }
                        }
                    } else {
                        targetBytes = std::make_shared<std::vector<uint8_t>>(
                            source->begin(), source->end());
                        copiedBytesCount = source->size();
                        if (existing.RecycledPool.size() < kLargeDynamicTexturePoolMaxSlots) {
                            existing.RecycledPool.push_back(
                                {targetBytes, mTexturePageWriteGenerations});
                        }
                    }
                    auto nextPageHashes =
                        std::make_shared<std::vector<uint64_t>>(*existing.PageHashes);
                    const size_t totalFullPages = nextPageHashes->size();
                    size_t hashedBytesCount = 0U;
                    size_t lastRehashedChunk = totalFullPages;
                    const std::span<const uint8_t> targetSpan(*targetBytes);
                    for (size_t gp = 0U; gp < mTexturePageWriteGenerations.size(); ++gp) {
                        if (mTexturePageWriteGenerations[gp] == existing.PageGens[gp]) {
                            continue;
                        }
                        const uint64_t pageGuestStart =
                            static_cast<uint64_t>(firstGuestPage + gp) << 12U;
                        const size_t byteStart =
                            pageGuestStart > resolvedGuestAddr
                                ? static_cast<size_t>(pageGuestStart - resolvedGuestAddr)
                                : 0U;
                        const size_t byteEnd = std::min<size_t>(
                            source->size(),
                            static_cast<size_t>((pageGuestStart + 4096ULL) - resolvedGuestAddr));
                        const size_t chunkBegin = byteStart >> 12U;
                        const size_t chunkEnd =
                            std::min<size_t>(totalFullPages, ((byteEnd - 1U) >> 12U) + 1U);
                        for (size_t chunk = chunkBegin; chunk < chunkEnd; ++chunk) {
                            if (chunk == lastRehashedChunk) {
                                continue;
                            }
                            (*nextPageHashes)[chunk] = HashSm3dlPicaSnapshotZeroSeed(
                                targetSpan.subspan(chunk << 12U, kSm3dlPicaSnapshotHashPageBytes));
                            hashedBytesCount += kSm3dlPicaSnapshotHashPageBytes;
                            lastRehashedChunk = chunk;
                        }
                    }
                    const size_t baseFullPages = (*baseLevelBytes) >> 12U;
                    const size_t baseTailLen = (*baseLevelBytes) & 0xFFFU;
                    const uint64_t baseHash = CombineSm3dlPicaSnapshot4KPages(
                        std::span<const uint64_t>(nextPageHashes->data(), baseFullPages),
                        baseTailLen != 0U
                            ? targetSpan.subspan(baseFullPages << 12U, baseTailLen)
                            : std::span<const uint8_t>{});
                    hashedBytesCount += baseTailLen;
                    uint64_t fullHash = baseHash;
                    if (*baseLevelBytes != targetSpan.size()) {
                        const size_t totalTailLen = targetSpan.size() & 0xFFFU;
                        if (baseTailLen == 0U) {
                            for (size_t p = baseFullPages; p < totalFullPages; ++p) {
                                fullHash = CombineSm3dlPicaSnapshot4KPageHash(
                                    fullHash, (*nextPageHashes)[p]);
                            }
                            if (totalTailLen != 0U) {
                                fullHash = ContinueSnapshotHash(
                                    fullHash,
                                    targetSpan.subspan(totalFullPages << 12U, totalTailLen));
                                hashedBytesCount += totalTailLen;
                            }
                        } else {
                            fullHash = CombineSm3dlPicaSnapshot4KPages(
                                std::span<const uint64_t>(*nextPageHashes),
                                totalTailLen != 0U
                                    ? targetSpan.subspan(totalFullPages << 12U, totalTailLen)
                                    : std::span<const uint8_t>{});
                            hashedBytesCount += totalTailLen;
                        }
                    }
                    mCounters.CopiedBytes += copiedBytesCount;
                    mCounters.HashedBytes += hashedBytesCount;
                    if (mRuntimeProfilingEnabled) {
                        mRuntimeProfile.TextureSnapshotCopiedBytes += copiedBytesCount;
                    }
                    existing.SourceBytes = targetBytes;
                    existing.ResolvedBytes = targetBytes;
                    existing.PageGens = mTexturePageWriteGenerations;
                    existing.PageHashes = std::move(nextPageHashes);
                    existing.BaseLevelContentHash = baseHash;
                    existing.ContentHash = fullHash;
                    existing.SourceHash = fullHash;
                    existing.LastUsedSequence = ++mTextureSnapshotSequence;
                    const size_t newBytes = textureEntryBytes(existing);
                    if (mTextureSnapshotCacheBytes >= oldBytes) {
                        mTextureSnapshotCacheBytes -= oldBytes;
                    } else {
                        mTextureSnapshotCacheBytes = 0U;
                    }
                    mTextureSnapshotCacheBytes += newBytes;
                } else {
                    if (mRuntimeProfilingEnabled) {
                        mRuntimeProfile.TextureSnapshotCopiedBytes += source->size();
                    }
                    const uint8_t* const srcData = source->data();
                    const size_t totalSize = source->size();
                    auto sourceBytes = std::make_shared<std::vector<uint8_t>>();
                    sourceBytes->reserve(totalSize);
                    TextureSnapshotCacheEntry entry;
                    if (havePageGens && !mTexturePayloadTransform) {
                        // Single-pass 4 KiB copy + per-page hash while each page is hot in L1.
                        const size_t totalFullPages = totalSize >> 12U;
                        auto pageHashes =
                            std::make_shared<std::vector<uint64_t>>(totalFullPages);
                        for (size_t p = 0U; p < totalFullPages; ++p) {
                            const uint8_t* const chunkSrc = srcData + (p << 12U);
                            const size_t dstOff = sourceBytes->size();
                            sourceBytes->insert(sourceBytes->end(), chunkSrc,
                                                chunkSrc + kSm3dlPicaSnapshotHashPageBytes);
                            (*pageHashes)[p] = HashSm3dlPicaSnapshotZeroSeed(
                                std::span<const uint8_t>(sourceBytes->data() + dstOff,
                                                         kSm3dlPicaSnapshotHashPageBytes));
                        }
                        const size_t totalTailLen = totalSize & 0xFFFU;
                        if (totalTailLen != 0U) {
                            const uint8_t* const tailSrc = srcData + (totalFullPages << 12U);
                            sourceBytes->insert(sourceBytes->end(), tailSrc,
                                                tailSrc + totalTailLen);
                        }
                        entry.SourceBytes = sourceBytes;
                        entry.ResolvedBytes = sourceBytes;
                        mCounters.CopiedBytes += totalSize;
                        const std::span<const uint8_t> resolved(*entry.ResolvedBytes);
                        const size_t baseFullPages = (*baseLevelBytes) >> 12U;
                        const size_t baseTailLen = (*baseLevelBytes) & 0xFFFU;
                        entry.BaseLevelContentHash = CombineSm3dlPicaSnapshot4KPages(
                            std::span<const uint64_t>(pageHashes->data(), baseFullPages),
                            baseTailLen != 0U
                                ? resolved.subspan(baseFullPages << 12U, baseTailLen)
                                : std::span<const uint8_t>{});
                        if (*baseLevelBytes == resolved.size()) {
                            entry.ContentHash = entry.BaseLevelContentHash;
                        } else if (baseTailLen == 0U) {
                            uint64_t h = entry.BaseLevelContentHash;
                            for (size_t p = baseFullPages; p < totalFullPages; ++p) {
                                h = CombineSm3dlPicaSnapshot4KPageHash(h, (*pageHashes)[p]);
                            }
                            if (totalTailLen != 0U) {
                                h = ContinueSnapshotHash(
                                    h, resolved.subspan(totalFullPages << 12U, totalTailLen));
                            }
                            entry.ContentHash = h;
                        } else {
                            entry.ContentHash = CombineSm3dlPicaSnapshot4KPages(
                                std::span<const uint64_t>(*pageHashes),
                                totalTailLen != 0U
                                    ? resolved.subspan(totalFullPages << 12U, totalTailLen)
                                    : std::span<const uint8_t>{});
                        }
                        entry.SourceHash = entry.ContentHash;
                        mCounters.HashedBytes += totalSize;
                        entry.PageGens = mTexturePageWriteGenerations;
                        entry.PageHashes = std::move(pageHashes);
                        entry.RecycledPool.push_back({std::move(sourceBytes), entry.PageGens});
                    } else {
                        auto copyAndHashIn4KChunks = [&](const uint8_t* ptr, size_t count,
                                                         uint64_t& runningHash) {
                            size_t offset = 0U;
                            while (offset < count) {
                                const size_t chunk = std::min<size_t>(
                                    kSm3dlPicaSnapshotHashPageBytes, count - offset);
                                const size_t dstOff = sourceBytes->size();
                                sourceBytes->insert(sourceBytes->end(), ptr + offset,
                                                    ptr + offset + chunk);
                                runningHash = ContinueSnapshotHash(
                                    runningHash,
                                    std::span<const uint8_t>(sourceBytes->data() + dstOff,
                                                             chunk));
                                offset += chunk;
                            }
                        };
                        // Single-pass 4 KiB copy + incremental CRC32/CRC32C hash.
                        uint64_t runningHash = kSm3dlPicaSnapshotHashSeed;
                        copyAndHashIn4KChunks(srcData, *baseLevelBytes, runningHash);
                        const uint64_t sourceBaseHash = runningHash;
                        copyAndHashIn4KChunks(srcData + *baseLevelBytes,
                                              totalSize - *baseLevelBytes, runningHash);
                        const uint64_t sourceFullHash = runningHash;
                        mCounters.CopiedBytes += totalSize;
                        entry.SourceBytes = sourceBytes;
                        entry.SourceHash = sourceFullHash;
                        if (mTexturePayloadTransform) {
                            auto transformedBytes =
                                std::make_shared<std::vector<uint8_t>>(*sourceBytes);
                            mTexturePayloadTransform(
                                texture,
                                std::span<uint8_t>(*transformedBytes)
                                    .first(*baseLevelBytes));
                            entry.ResolvedBytes = std::move(transformedBytes);
                            const std::span<const uint8_t> resolved(*entry.ResolvedBytes);
                            entry.BaseLevelContentHash =
                                HashSnapshotBytes(resolved.first(*baseLevelBytes));
                            entry.ContentHash = ContinueSnapshotHash(
                                entry.BaseLevelContentHash,
                                resolved.subspan(*baseLevelBytes));
                            mCounters.HashedBytes += totalSize + resolved.size();
                        } else {
                            entry.ResolvedBytes = std::move(sourceBytes);
                            entry.BaseLevelContentHash = sourceBaseHash;
                            entry.ContentHash = sourceFullHash;
                            mCounters.HashedBytes += totalSize;
                        }
                    }
                    if (!mTexturePayloadTransform && entry.SourceBytes != nullptr &&
                        !entry.SourceBytes->empty()) {
                        TextureContentAlias freshTexAlias;
                        freshTexAlias.Bytes = entry.SourceBytes;
                        freshTexAlias.PageHashes = entry.PageHashes;
                        freshTexAlias.SourceHash = entry.SourceHash;
                        freshTexAlias.ContentHash = entry.ContentHash;
                        freshTexAlias.BaseLevelContentHash = entry.BaseLevelContentHash;
                        RecordTextureContentAliasLocked(texture.Format, *baseLevelBytes,
                                                        freshTexAlias);
                    }
                    entry.LastUsedSequence = ++mTextureSnapshotSequence;
                    const size_t newBytes = textureEntryBytes(entry);
                    if (cachedNode != nullptr) {
                        const size_t oldBytes = textureEntryBytes(cachedNode->second);
                        if (mTextureSnapshotCacheBytes >= oldBytes) {
                            mTextureSnapshotCacheBytes -= oldBytes;
                        } else {
                            mTextureSnapshotCacheBytes = 0U;
                        }
                        mTextureSnapshotCacheBytes += newBytes;
                        cachedNode->second = std::move(entry);
                    } else {
                        mTextureSnapshotCacheBytes += newBytes;
                        auto [inserted, _] =
                            mTextureSnapshotCache.emplace(key, std::move(entry));
                        cachedNode = &*inserted;
                        mTextureSnapshotL1.Insert(l1Set, cachedNode);
                    }
                }
            }
        } else if (cachedNode != nullptr) {
            if (mRuntimeProfilingEnabled) {
                if (compared) mRuntimeProfile.TextureSnapshotComparedBytes += comparedBytesCount;
                ++mRuntimeProfile.TextureSnapshotCacheHits;
            }
            cachedNode->second.LastUsedSequence = ++mTextureSnapshotSequence;
            if (compared && cacheHit) {
                RecordCertFalseShareLocked(cachedNode->second.LastFalseShareEpoch,
                                           cachedNode->second.RecentFalseShares);
            }
        }
        cachedNode->second.SourceWriteGeneration = sourceWriteGeneration.value_or(0U);
        cachedNode->second.LastVerifiedGlobalCert = 0U;
        if (!cachedNode->second.HasCachedGuestAddress) {
            if (hasResolvedGuestAddr) {
                cachedNode->second.CachedGuestAddress = resolvedGuestAddr;
                cachedNode->second.HasCachedGuestAddress = true;
            } else {
                uint32_t guestAddr = 0U;
                if (mMemory.TranslateSingleGuest(resource.PhysicalAddress,
                                                 *byteCount, guestAddr)) {
                    cachedNode->second.CachedGuestAddress = guestAddr;
                    cachedNode->second.HasCachedGuestAddress = true;
                    resolvedGuestAddr = guestAddr;
                    hasResolvedGuestAddr = true;
                }
            }
        }
        const bool textureMutated =
            cacheMetadataAvailable && !cacheHit && !textureRelocationAlias;
        const bool textureFalseSharing = IsCertFalseSharingLocked(
            cachedNode->second.LastFalseShareEpoch,
            cachedNode->second.RecentFalseShares);
        if (globalCertAfter != 0U && sourceWriteGeneration.has_value() &&
            !textureMutated && !textureFalseSharing &&
            RegisterGpuCertPagesLocked(resource.PhysicalAddress, *byteCount,
                                       hasResolvedGuestAddr,
                                       resolvedGuestAddr)) {
            certStamps.Add(&cachedNode->second.LastVerifiedGlobalCert);
        }
        resource.SharedBytes = cachedNode->second.ResolvedBytes;
        resource.SharedPageHashes = cachedNode->second.PageHashes;
        resource.ContentHash = cachedNode->second.ContentHash;
        resource.ContentHashAvailable = true;
        resource.BaseLevelContentHash = cachedNode->second.BaseLevelContentHash;
        resource.BaseLevelContentHashAvailable = true;
        if (mTextureSnapshotTransform) mTextureSnapshotTransform(texture, resource);
        submission.Resources.push_back(std::move(resource));
    }
    return true;
}

bool Sm3dlNativePicaSubmissionQueue::SubmitDrawPacket(
    const Sm3dlPicaDrawPacket& packet, std::string* error) {
    CpuPhaseProbe::Scope cpuLock(CpuPhaseProbe::Phase::QueueLock);
    BatchAwareQueueLock guard(this, mQueueMutex);
    cpuLock.Stop();
#if defined(__SWITCH__)
    const uint64_t countersStart = armGetSystemTick();
#else
    const auto countersStart = RuntimeProfileClock::now();
#endif
    const auto totalStart =
        mRuntimeProfilingEnabled ? RuntimeProfileClock::now()
                                 : RuntimeProfileClock::time_point{};
    if (mRuntimeProfilingEnabled) {
        ++mRuntimeProfile.DrawCalls;
    }
    const auto phaseStart =
        mRuntimeProfilingEnabled ? RuntimeProfileClock::now()
                                 : RuntimeProfileClock::time_point{};
    // Construct the PICA packet directly from its source and either copy
    // the composer's already-decoded draw state or leave State uninitialized
    // until DecodeSm3dlPicaDrawState overwrites every field below.
    if (mStagedDraws.empty() && mCommandListBatchDepth > 0U &&
        mStagedDraws.capacity() < mLastBatchDrawCount) {
        mStagedDraws.reserve(mLastBatchDrawCount);
    }
    const Sm3dlPicaDecodedDrawState* predecoded =
        std::exchange(mNextDrawDecodedState, nullptr);
    if (predecoded != nullptr) {
        mStagedDraws.emplace_back(mNextSubmissionId, packet, *predecoded);
    } else {
        mStagedDraws.emplace_back(mNextSubmissionId, packet,
                                  kSm3dlPicaUninitialized);
    }
    if (mRuntimeProfilingEnabled) {
        mRuntimeProfile.PacketCopyNanoseconds +=
            RuntimeProfileElapsedNanoseconds(phaseStart);
    }
    const bool prevTimingCapture = mTimingCaptureActive;
    mTimingCaptureActive = true;
    const bool submitted = SubmitDrawLocked(
        mStagedDraws.back(), predecoded != nullptr, nullptr, error);
    if (submitted && mCommandListBatchDepth == 0U) {
        FlushStagedDrawsLocked();
        ++mSubmitEpoch;
    }
    mTimingCaptureActive = prevTimingCapture;
    if (mRuntimeProfilingEnabled) {
        mRuntimeProfile.TotalNanoseconds +=
            RuntimeProfileElapsedNanoseconds(totalStart);
    }
    ++mCounters.Draws;
#if defined(__SWITCH__)
    mCountersTicks += armGetSystemTick() - countersStart;
#else
    mCounters.Nanoseconds += RuntimeProfileElapsedNanoseconds(countersStart);
#endif
    if (mCommandListBatchDepth == 0U) {
        PublishCountersLocked();
    }
    return submitted;
}

bool Sm3dlNativePicaSubmissionQueue::SubmitDrawPacketSource(
    const Sm3dlPicaDrawPacketSource& source, std::string* error) {
    CpuPhaseProbe::Scope cpuLock(CpuPhaseProbe::Phase::QueueLock);
    BatchAwareQueueLock guard(this, mQueueMutex);
    cpuLock.Stop();
#if defined(__SWITCH__)
    const uint64_t countersStart = armGetSystemTick();
#else
    const auto countersStart = RuntimeProfileClock::now();
#endif
    const auto totalStart =
        mRuntimeProfilingEnabled ? RuntimeProfileClock::now()
                                 : RuntimeProfileClock::time_point{};
    if (mRuntimeProfilingEnabled) {
        ++mRuntimeProfile.DrawCalls;
    }
    const auto phaseStart =
        mRuntimeProfilingEnabled ? RuntimeProfileClock::now()
                                 : RuntimeProfileClock::time_point{};
    // The packet is made from the frontend state right here: the same bytes
    // as the frontend's own packet copied in, one ~11 KiB copy less.
    if (mStagedDraws.empty() && mCommandListBatchDepth > 0U &&
        mStagedDraws.capacity() < mLastBatchDrawCount) {
        mStagedDraws.reserve(mLastBatchDrawCount);
    }
    const Sm3dlPicaDecodedDrawState* predecoded =
        std::exchange(mNextDrawDecodedState, nullptr);
    if (predecoded != nullptr) {
        mStagedDraws.emplace_back(mNextSubmissionId, source, *predecoded);
    } else {
        mStagedDraws.emplace_back(mNextSubmissionId, source,
                                  kSm3dlPicaUninitialized);
    }
    if (mRuntimeProfilingEnabled) {
        mRuntimeProfile.PacketCopyNanoseconds +=
            RuntimeProfileElapsedNanoseconds(phaseStart);
    }
    const bool prevTimingCapture = mTimingCaptureActive;
    mTimingCaptureActive = true;
    const bool submitted = SubmitDrawLocked(
        mStagedDraws.back(), predecoded != nullptr, source.Registers, error);
    if (submitted && mCommandListBatchDepth == 0U) {
        FlushStagedDrawsLocked();
        ++mSubmitEpoch;
    }
    mTimingCaptureActive = prevTimingCapture;
    if (mRuntimeProfilingEnabled) {
        mRuntimeProfile.TotalNanoseconds +=
            RuntimeProfileElapsedNanoseconds(totalStart);
    }
    ++mCounters.Draws;
#if defined(__SWITCH__)
    mCountersTicks += armGetSystemTick() - countersStart;
#else
    mCounters.Nanoseconds += RuntimeProfileElapsedNanoseconds(countersStart);
#endif
    if (mCommandListBatchDepth == 0U) {
        PublishCountersLocked();
    }
    return submitted;
}

void Sm3dlNativePicaSubmissionQueue::BeginCommandListBatch() {
    if (mCommandListBatchDepth == 0U) {
        mQueueMutex.lock();
        mPrevBatchLockedQueue = gBatchLockedQueue;
        gBatchLockedQueue = this;
        mGlobalCertProbe.BeginBatch();
    }
    ++mCommandListBatchDepth;
}

void Sm3dlNativePicaSubmissionQueue::EndCommandListBatch() {
    if (mCommandListBatchDepth == 0U) {
        return;
    }
    --mCommandListBatchDepth;
    if (mCommandListBatchDepth == 0U) {
        if (!mStagedDraws.empty() ||
            mPendingColorStamp.Entry != nullptr ||
            mPendingDepthStamp.Entry != nullptr) {
            FlushPendingRenderTargetStampsLocked();
            FlushStagedDrawsLocked();
        }
        ++mSubmitEpoch;
        PublishCountersLocked();
        gBatchLockedQueue = mPrevBatchLockedQueue;
        mPrevBatchLockedQueue = nullptr;
        mQueueMutex.unlock();
    }
}

void Sm3dlNativePicaSubmissionQueue::MoveStagedDrawsToPendingLocked() {
    if (mStagedDraws.empty()) {
        return;
    }
    if (!mDeferredVertexCaptures.empty()) {
        ResolveDeferredVertexCapturesLocked();
    }
    const size_t stagedCount = std::min<size_t>(mStagedDraws.size(), 1024U);
    if (stagedCount > mLastBatchDrawCount) {
        mLastBatchDrawCount = stagedCount;
    }
    if (mPendingDraws.empty()) {
        mPendingDraws.swap(mStagedDraws);
    } else {
        mPendingDraws.reserve(mPendingDraws.size() + mStagedDraws.size());
        for (auto& draw : mStagedDraws) {
            mPendingDraws.push_back(std::move(draw));
        }
        mStagedDraws.clear();
    }
    mHasPending.store(true, std::memory_order_release);
}

void Sm3dlNativePicaSubmissionQueue::FlushStagedDrawsLocked() {
    if (mStagedDraws.empty()) {
        return;
    }
    if (!mDeferredVertexCaptures.empty()) {
        ResolveDeferredVertexCapturesLocked();
    }
    std::lock_guard pendingGuard(mPendingMutex);
    MoveStagedDrawsToPendingLocked();
}

void Sm3dlNativePicaSubmissionQueue::UpdatePendingFlagLocked() noexcept {
    mHasPending.store(!mPendingDraws.empty() || !mPendingCompletions.empty() ||
                          !mPendingDisplayTransfers.empty() ||
                          !mPendingMemoryFills.empty(),
                      std::memory_order_release);
}

// A render target's write generation for its stamp. Consecutive command-list
// batches stamp the same targets (a 400x240 RGBA8 target spans 94 pages), most
// often with no guest write in between: an unchanged non-zero global write
// certificate proves the range generation is the one computed last time
// (NativeA32Memory::GlobalWriteCertificate), so the page walk is skipped. The
// certificate is sampled before the walk, so a write during it changes the
// certificate and the next stamp walks again.
std::optional<uint64_t>
Sm3dlNativePicaSubmissionQueue::RenderTargetGenerationLocked(
    uint32_t address, size_t byteCount, RenderTargetGenerationMemo& memo) {
    const uint64_t certificate =
        mGlobalCertProbe.InCooldown()
            ? 0U
            : (mMemory.HasNativeMemory()
                   ? mMemory.GpuRegisteredPagesWriteGenAcquire()
                   : mMemory.GlobalWriteCertificateAcquire());
    if (certificate != 0U && memo.Certificate == certificate &&
        memo.Address == address && memo.ByteCount == byteCount) {
        return memo.Generation;
    }
    const auto generation = mMemory.RangeWriteGeneration(address, byteCount);
    uint64_t memoCert = 0U;
    if (certificate != 0U &&
        RegisterGpuCertPagesLocked(address, byteCount, false, 0U)) {
        const uint64_t certAfter =
            mMemory.HasNativeMemory()
                ? mMemory.GpuRegisteredPagesWriteGenAcquire()
                : mMemory.GlobalWriteCertificateAcquire();
        if (certAfter == certificate) {
            memoCert = certificate;
        }
    }
    memo = {memoCert, address, byteCount, generation};
    return generation;
}

void Sm3dlNativePicaSubmissionQueue::FlushPendingRenderTargetStampsLocked() {
    mLastBatchStampedFbValid = false;
    if (mPendingColorStamp.Entry != nullptr) {
        mPendingColorStamp.Entry->Generation = RenderTargetGenerationLocked(
            mPendingColorStamp.Address, mPendingColorStamp.ByteCount,
            mColorGenerationMemo);
        mPendingColorStamp = {};
    }
    if (mPendingDepthStamp.Entry != nullptr) {
        mPendingDepthStamp.Entry->Generation = RenderTargetGenerationLocked(
            mPendingDepthStamp.Address, mPendingDepthStamp.ByteCount,
            mDepthGenerationMemo);
        mPendingDepthStamp = {};
    }
}

bool Sm3dlNativePicaSubmissionQueue::SubmitDrawLocked(
    Sm3dlPicaDrawSubmission& submission, bool statePredecoded,
    const std::array<uint32_t, 0x300>* rawRegisters, std::string* error) {
    const Sm3dlPicaDrawPacket& packet = submission.Packet;
    auto phaseStart =
        mRuntimeProfilingEnabled ? RuntimeProfileClock::now()
                                 : RuntimeProfileClock::time_point{};
    // One-shot per-draw overrides cover this draw only, also when it is rejected.
    const uint32_t overrideMask =
        std::exchange(mNextDrawOverrideMask, uint32_t{0U});
    if ((overrideMask & kOverrideUniformMask) != 0U) {
        if ((overrideMask & kOverrideRowAdd) != 0U &&
            static_cast<size_t>(mNextDrawRowAddFirst) + mNextDrawRowAdd.size() <=
                submission.Packet.VertexShader.FloatUniforms.size()) {
            auto& floats = submission.Packet.VertexShader.FloatUniforms;
            size_t row = 0;
            while (row < mNextDrawRowAdd.size()) {
                const size_t targetRow =
                    static_cast<size_t>(mNextDrawRowAddFirst) + row;
                const size_t page =
                    targetRow >> Sm3dlPicaFloatUniformTable::PageShift;
                auto& pageRows = floats.MutablePage(page);
                while (row < mNextDrawRowAdd.size() &&
                       ((static_cast<size_t>(mNextDrawRowAddFirst) + row) >>
                        Sm3dlPicaFloatUniformTable::PageShift) == page) {
                    auto& target = pageRows[(static_cast<size_t>(
                                                 mNextDrawRowAddFirst) +
                                             row) &
                                            Sm3dlPicaFloatUniformTable::PageMask];
                    for (size_t component = 0; component < 4U; ++component) {
                        target[component] += mNextDrawRowAdd[row][component];
                    }
                    ++row;
                }
            }
        }
        if ((overrideMask & kOverrideUniformRow) != 0U &&
            mNextDrawUniformRow <
                submission.Packet.VertexShader.FloatUniforms.size()) {
            auto& floats = submission.Packet.VertexShader.FloatUniforms;
            const size_t page =
                mNextDrawUniformRow >> Sm3dlPicaFloatUniformTable::PageShift;
            const uint64_t slabId = floats.ImmutableSlabId();
            const uint16_t srcSlot = floats.PageSlot(page);
            if (slabId != 0U && mLastScaledUniformPage.SlabId == slabId &&
                mLastScaledUniformPage.Page == page &&
                mLastScaledUniformPage.SrcSlot == srcSlot &&
                mLastScaledUniformPage.Row == mNextDrawUniformRow &&
                std::memcmp(&mLastScaledUniformPage.Scale,
                            &mNextDrawUniformRowScale, sizeof(float)) == 0) {
                floats.SetSameSlabSlot(page, mLastScaledUniformPage.DstSlot);
            } else {
                auto& pageRows = floats.MutablePage(page);
                for (float& value :
                     pageRows[mNextDrawUniformRow &
                              Sm3dlPicaFloatUniformTable::PageMask]) {
                    value *= mNextDrawUniformRowScale;
                }
                if (slabId != 0U && floats.ImmutableSlabId() == slabId) {
                    mLastScaledUniformPage = {
                        slabId, page, srcSlot, floats.PageSlot(page),
                        mNextDrawUniformRow, mNextDrawUniformRowScale};
                }
            }
        }
        if ((overrideMask & kOverrideProjectionRows) != 0U) {
            if (static_cast<size_t>(mNextDrawProjFirstRow) + 3U <
                submission.Packet.VertexShader.FloatUniforms.size()) {
                auto& floats = submission.Packet.VertexShader.FloatUniforms;
                const size_t row0Idx = mNextDrawProjFirstRow;
                const size_t row1Idx = row0Idx + 1U;
                const size_t row3Idx = row0Idx + 3U;
                const std::array<float, 4> row3 = floats[row3Idx];
                {
                    const size_t page0 = row0Idx >> Sm3dlPicaFloatUniformTable::PageShift;
                    auto& pageRows0 = floats.MutablePage(page0);
                    auto& r0 = pageRows0[row0Idx & Sm3dlPicaFloatUniformTable::PageMask];
                    for (size_t c = 0U; c < 4U; ++c) {
                        r0[c] = r0[c] * mNextDrawProjScaleRow0 +
                                mNextDrawProjPitchRow0 * row3[c];
                    }
                }
                {
                    const size_t page1 = row1Idx >> Sm3dlPicaFloatUniformTable::PageShift;
                    auto& pageRows1 = floats.MutablePage(page1);
                    auto& r1 = pageRows1[row1Idx & Sm3dlPicaFloatUniformTable::PageMask];
                    for (size_t c = 0U; c < 4U; ++c) {
                        r1[c] = r1[c] * mNextDrawProjScaleRow1 +
                                mNextDrawProjBiasRow1 * row3[c];
                    }
                }
            }
            mNextDrawProjScaleRow0 = 1.0F;
            mNextDrawProjPitchRow0 = 0.0F;
            mNextDrawProjScaleRow1 = 1.0F;
            mNextDrawProjBiasRow1 = 0.0F;
        }
        if ((overrideMask & kOverrideScaledComponents) != 0U) {
            const auto& scaled = mNextDrawScaledComponents;
            const uint64_t anyLow =
                scaled[0][0] | scaled[1][0] | scaled[2][0] | scaled[3][0];
            const uint64_t anyHigh =
                scaled[0][1] | scaled[1][1] | scaled[2][1] | scaled[3][1];
            if (anyLow != 0U || anyHigh != 0U) {
                auto& floats = submission.Packet.VertexShader.FloatUniforms;
                for (size_t page = 0;
                     page < Sm3dlPicaFloatUniformTable::PageCount; ++page) {
                    const size_t baseRow =
                        page << Sm3dlPicaFloatUniformTable::PageShift;
                    const uint64_t pageBits =
                        ((baseRow < 64U ? anyLow : anyHigh) >>
                         (baseRow & 63U)) &
                        0xFULL;
                    if (pageBits == 0U) continue;
                    auto& pageRows = floats.MutablePage(page);
                    for (size_t offset = 0;
                         offset < Sm3dlPicaFloatUniformTable::PageElements;
                         ++offset) {
                        const size_t row = baseRow + offset;
                        const uint64_t bit = uint64_t{1} << (row & 63U);
                        const size_t half = row >> 6U;
                        for (size_t component = 0; component < 4U;
                             ++component) {
                            if ((scaled[component][half] & bit) != 0U) {
                                pageRows[offset][component] *=
                                    mNextDrawComponentScale;
                            }
                        }
                    }
                }
            }
        }
    }
    if (!statePredecoded) {
        const uint64_t slabId = packet.Registers.ImmutableSlabId();
        if (slabId != 0U) {
            const uint64_t slabBase = slabId << 16U;
            const auto pageId = [&](size_t page) noexcept -> uint64_t {
                const uint16_t slot = packet.Registers.PageSlot(page);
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
            if (!mCachedDecodedStateValid) {
                dirtyGroups = Sm3dlPicaDrawStateDirtyGroup::kAll;
            } else {
                const auto& prev = mCachedDecodedPageIds;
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
                    dirtyGroups |=
                        Sm3dlPicaDrawStateDirtyGroup::kVertexPage17;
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
                submission.State = mCachedDecodedState;
                submission.State.VertexInput.Indexed = packet.Indexed;
            } else {
                const bool decoded =
                    rawRegisters != nullptr
                        ? DecodeSm3dlPicaDrawStatePartial(
                              *rawRegisters, packet.Indexed, dirtyGroups,
                              mCachedDecodedState, error)
                        : DecodeSm3dlPicaDrawStatePartial(
                              static_cast<
                                  Fast::Renderer3ds::PicaPagedRegisterView>(
                                  packet.Registers),
                              packet.Indexed, dirtyGroups, mCachedDecodedState,
                              error);
                if (!decoded) {
                    mCachedDecodedStateValid = false;
                    mStagedDraws.pop_back();
                    return false;
                }
                mCachedDecodedPageIds = {p2, p3, p4, p8, p16, p17, p18, p21};
                mCachedDecodedStateValid = true;
                submission.State = mCachedDecodedState;
            }
        } else {
            const bool decoded =
                rawRegisters != nullptr
                    ? DecodeSm3dlPicaDrawState(*rawRegisters, packet.Indexed,
                                               submission.State, error)
                    : DecodeSm3dlPicaDrawState(packet, submission.State, error);
            if (!decoded) {
                mStagedDraws.pop_back();
                return false;
            }
        }
    }
    if ((overrideMask & kOverrideStateMask) != 0U) {
        if ((overrideMask & kOverrideViewport) != 0U) {
            // The element left the screen it was laid out for: its scissor (the
            // lower screen's rows of the target) would cut it on the upper image.
            // With the clip switch the scissor moves with the viewport instead of
            // being dropped, so what the game clips at the lower screen's edge is
            // clipped at the edge of that screen's image (MoveSm3dlPicaScissor).
            // Without it a moved element larger than the lower screen is drawn
            // over the whole upper image; in a level three such elements fill
            // 1.6 to 2.7 screens with transparent pixels in every picture.
            // On since 2026-11-28 (326 more identical picture pairs with a
            // complete save: map with the special-world tabs, title, file
            // select). Off: config/single_screen_clip starting with '0' on the
            // console, SM3DL_SINGLE_SCREEN_CLIP=0 on the desktop.
            // 2 (tight clip): the clip is the element's measured bounds as
            // well (SetNextDrawSourceClip). The level label and the status
            // texts are drawn as quads that fill the whole moved screen and
            // show their glyphs in a small part of it.
            static const int clipMode = [] {
#if defined(__SWITCH__)
                std::ifstream file(StarboardCtr::GetTitleIdentity().SwitchConfigPath("single_screen_clip"));
                if (!file) return 1;
                char first = '1';
                file.get(first);
                return first == '0' ? 0 : first == '2' ? 2 : 1;
#else
                const char* value = std::getenv("SM3DL_SINGLE_SCREEN_CLIP");
                return value == nullptr ? 1 : value[0] == '0' ? 0 : value[0] == '2' ? 2 : 1;
#endif
            }();
            const bool clipMoved = clipMode != 0;
            const bool tightNow =
                (clipMode == 2) != Fast::PicaAbCycle::Toggled(Fast::PicaAbCycle::kTightClip);
            // Without a scissor of its own the draw is clipped by the bounds of
            // the lower screen's framebuffer: the whole framebuffer is the clip.
            Sm3dlPicaScissorState guestClip = submission.State.Scissor;
            if (guestClip.Mode == Sm3dlPicaScissorMode::Disabled && submission.State.Framebuffer.Width != 0U &&
                submission.State.Framebuffer.Height != 0U) {
                guestClip.Mode = Sm3dlPicaScissorMode::Include;
                guestClip.X1 = 0U;
                guestClip.Y1 = 0U;
                guestClip.X2 = static_cast<uint16_t>(submission.State.Framebuffer.Width - 1U);
                guestClip.Y2 = static_cast<uint16_t>(submission.State.Framebuffer.Height - 1U);
            }
            // The comparison cycle (pica_ab_cycle.h) turns the switch around.
            const bool forceSourceClip = (overrideMask & kOverrideForceSourceClip) != 0U;
            const bool clipNow =
                forceSourceClip || (clipMoved != Fast::PicaAbCycle::Toggled(Fast::PicaAbCycle::kClip));
            if (clipNow && (tightNow || forceSourceClip) && (overrideMask & kOverrideSourceClip) != 0U &&
                mNextDrawSourceClip.Mode == Sm3dlPicaScissorMode::Include &&
                guestClip.Mode == Sm3dlPicaScissorMode::Include) {
                guestClip.X1 = std::max(guestClip.X1, mNextDrawSourceClip.X1);
                guestClip.Y1 = std::max(guestClip.Y1, mNextDrawSourceClip.Y1);
                guestClip.X2 = std::min(guestClip.X2, mNextDrawSourceClip.X2);
                guestClip.Y2 = std::min(guestClip.Y2, mNextDrawSourceClip.Y2);
                if (guestClip.X1 > guestClip.X2 || guestClip.Y1 > guestClip.Y2) {
                    // Nothing of the element lies on its screen: an empty clip.
                    guestClip.X2 = guestClip.X1;
                    guestClip.Y2 = guestClip.Y1;
                }
            }
            const Sm3dlPicaScissorState moved =
                clipNow ? MoveSm3dlPicaScissor(guestClip, submission.State.Viewport, mNextDrawViewport)
                        : Sm3dlPicaScissorState{};
            submission.State.Viewport = mNextDrawViewport;
            if ((overrideMask & kOverrideWidescreen) == 0U) {
                submission.State.Viewport.WidePlacement = 0U;
                submission.State.Viewport.WideCanvasShift = 0.0F;
            }
            if ((overrideMask & kOverrideBottomScrim) == 0U) {
                submission.State.Viewport.BottomScrimAlpha = 0.0F;
                submission.State.Viewport.BottomScrimHeightFrac = 0.0F;
            }
            if ((overrideMask & kOverrideGlyphOutline) == 0U) {
                submission.State.Viewport.GlyphOutline = 0.0F;
                submission.State.Viewport.GlyphOutlineGain = 1.0F;
            }
            if ((overrideMask & kOverrideViewportSubpixelShift) == 0U) {
                submission.State.Viewport.SubpixelShiftX = 0.0F;
                submission.State.Viewport.SubpixelShiftY = 0.0F;
            }
            if (moved.Mode == Sm3dlPicaScissorMode::Include) {
                submission.State.Scissor = moved;
#if !defined(__SWITCH__)
                // SM3DL_SINGLE_SCREEN_CLIP_TEST=1 (picture test of the clip):
                // only half of the rectangle, so a moved element must be cut.
                static const bool clipTest = [] {
                    const char* test = std::getenv("SM3DL_SINGLE_SCREEN_CLIP_TEST");
                    return test != nullptr && test[0] == '1';
                }();
                if (clipTest) {
                    submission.State.Scissor.X2 = static_cast<uint16_t>((moved.X1 + moved.X2) / 2U);
                    submission.State.Scissor.Y2 = static_cast<uint16_t>((moved.Y1 + moved.Y2) / 2U);
                }
#endif
            } else {
                submission.State.Scissor.Mode = Sm3dlPicaScissorMode::Disabled;
            }
        }
        if ((overrideMask & kOverrideTargetClip) != 0U) {
            submission.State.Scissor = mNextDrawTargetClip;
        }
        if ((overrideMask & kOverrideWidescreen) != 0U) {
            submission.State.Viewport.WidePlacement = mNextDrawWidePlacement;
            submission.State.Viewport.WideCanvasShift = mNextDrawWideCanvasShift;
        }
        if ((overrideMask & kOverrideBottomScrim) != 0U) {
            submission.State.Viewport.BottomScrimAlpha = mNextDrawBottomScrimAlpha;
            submission.State.Viewport.BottomScrimHeightFrac = mNextDrawBottomScrimHeightFrac;
        }
        if ((overrideMask & kOverrideGlyphOutline) != 0U) {
            submission.State.Viewport.GlyphOutline = mNextDrawGlyphOutline;
            submission.State.Viewport.GlyphOutlineGain = mNextDrawGlyphOutlineGain;
        }
        if ((overrideMask & kOverrideFlatRows) != 0U) {
            submission.State.FlatRows = mNextDrawFlatRows;
        }
        if ((overrideMask & kOverrideBlendDim) != 0U) {
            auto& om = submission.State.OutputMerger;
            om.FragmentOperationMode = 0U;
            om.ColorWriteMask = 0xFU;
            om.Depth.TestEnabled = false;
            om.Depth.WriteEnabled = false;
            om.Stencil.Enabled = false;
            om.Blend.Enabled = true;
            om.Blend.ColorEquation = Sm3dlPicaBlendEquation::Add;
            om.Blend.AlphaEquation = Sm3dlPicaBlendEquation::Add;
            om.Blend.SourceColor = Sm3dlPicaBlendFactor::Zero;
            om.Blend.DestinationColor = Sm3dlPicaBlendFactor::ConstantColor;
            om.Blend.SourceAlpha = Sm3dlPicaBlendFactor::Zero;
            om.Blend.DestinationAlpha = Sm3dlPicaBlendFactor::One;
            om.Blend.ConstantColor = mNextDrawBlendDim;
        }
        if ((overrideMask & kOverrideColorTarget) != 0U && mNextDrawColorTarget != 0U) {
            submission.State.Framebuffer.ColorPhysicalAddress = mNextDrawColorTarget;
        }
        if ((overrideMask & kOverrideFramebufferHeight) != 0U && mNextDrawFramebufferHeight != 0U) {
            submission.State.Framebuffer.Height = mNextDrawFramebufferHeight;
        }
        if ((overrideMask & kOverrideViewportSubpixelShift) != 0U) {
            submission.State.Viewport.SubpixelShiftX = mNextDrawViewportSubpixelShiftX;
            submission.State.Viewport.SubpixelShiftY = mNextDrawViewportSubpixelShiftY;
        } else {
            submission.State.Viewport.SubpixelShiftX = 0.0F;
            submission.State.Viewport.SubpixelShiftY = 0.0F;
        }
        if ((overrideMask & kOverrideCompositionDomain) != 0U) {
            submission.Packet.CompositionDomain = mNextDrawCompositionDomain;
        }
        if ((overrideMask & kOverrideCompositionLayer) != 0U) {
            submission.Packet.Composition.Layer = mNextDrawCompositionLayer;
        }
        if ((overrideMask & kOverrideTemporalIdentity) != 0U) {
            submission.Packet.Composition.TemporalIdentity = mNextDrawTemporalIdentity;
        }
        if ((overrideMask & kOverrideVertexSlice) != 0U && !submission.State.VertexInput.Indexed) {
            const uint32_t origCount = submission.State.VertexInput.VertexCount;
            if (mNextDrawVertexOffsetAdd >= origCount || mNextDrawVertexCount == 0U) {
                submission.State.VertexInput.VertexCount = 0U;
            } else {
                const uint32_t maxAvail = origCount - mNextDrawVertexOffsetAdd;
                submission.State.VertexInput.VertexOffset += mNextDrawVertexOffsetAdd;
                submission.State.VertexInput.VertexCount = std::min(mNextDrawVertexCount, maxAvail);
            }
        }
    }
    if (submission.State.VertexInput.VertexCount == 0U) {
        mStagedDraws.pop_back();
        return true;
    }
    if (mRuntimeProfilingEnabled) {
        mRuntimeProfile.DecodeNanoseconds +=
            RuntimeProfileElapsedNanoseconds(phaseStart);
        phaseStart = RuntimeProfileClock::now();
    }
    uint64_t drawGlobalCert =
        mGlobalCertProbe.TryAcquire(mMemory, mCommandListBatchDepth > 0U);
    const size_t l1SetMask = Fast::PicaAbCycle::UseNewCaches()
                                 ? (kSnapshotL1Sets - 1U)
                                 : (kSnapshotL1LegacySets - 1U);
    CertStampBatch certStamps;
    const size_t deferredVertexBefore = mDeferredVertexCaptures.size();
    CpuPhaseProbe::Scope cpuVertex(CpuPhaseProbe::Phase::VertexCapture);
    if (!CaptureIndexAndVertexResources(submission, drawGlobalCert, l1SetMask,
                                        certStamps, error)) {
        mDeferredVertexCaptures.resize(deferredVertexBefore);
        mStagedDraws.pop_back();
        return false;
    }
    cpuVertex.Stop();
    if (mRuntimeProfilingEnabled) {
        mRuntimeProfile.VertexCaptureNanoseconds +=
            RuntimeProfileElapsedNanoseconds(phaseStart);
        phaseStart = RuntimeProfileClock::now();
    }
    CpuPhaseProbe::Scope cpuTexture(CpuPhaseProbe::Phase::TextureCapture);
    if (!CaptureTextureResources(submission, drawGlobalCert, l1SetMask,
                                 certStamps, error)) {
        mDeferredVertexCaptures.resize(deferredVertexBefore);
        mStagedDraws.pop_back();
        return false;
    }
    cpuTexture.Stop();
    if (certStamps.Count != 0U && drawGlobalCert != 0U &&
        ConfirmGlobalCert(drawGlobalCert)) {
        for (uint8_t i = 0U; i < certStamps.Count; ++i) {
            *certStamps.Targets[i] = drawGlobalCert;
        }
    }
    if (mTextureSnapshotCacheBytes > kTextureSnapshotCacheMaxBytes ||
        mTextureSnapshotCache.size() > kTextureSnapshotCacheMaxEntries) {
        EvictTextureSnapshotCacheIfNeeded();
    }
    if (mRuntimeProfilingEnabled) {
        mRuntimeProfile.TextureCaptureNanoseconds +=
            RuntimeProfileElapsedNanoseconds(phaseStart);
        for (const auto& resource : submission.Resources) {
            auto* byteCount = &mRuntimeProfile.VertexBytes;
            if (resource.Kind == Sm3dlPicaResourceKind::IndexBuffer) {
                byteCount = &mRuntimeProfile.IndexBytes;
            } else if (resource.Kind == Sm3dlPicaResourceKind::Texture) {
                byteCount = &mRuntimeProfile.TextureBytes;
            }
            *byteCount += resource.ResolvedBytes().size();
        }
        phaseStart = RuntimeProfileClock::now();
    }
    ++mNextSubmissionId;
    phaseStart =
        mRuntimeProfilingEnabled ? RuntimeProfileClock::now()
                                 : RuntimeProfileClock::time_point{};
    const uint32_t colorTarget =
        submission.State.Framebuffer.ColorPhysicalAddress;
    if (mLastKnownColorRenderTarget != colorTarget) {
        mKnownColorRenderTargets.insert(colorTarget);
        mInvalidatedColorRenderTargets.erase(colorTarget);
        mLastKnownColorRenderTarget = colorTarget;
    }
    const auto& framebuffer = submission.State.Framebuffer;
    if (mHasRawCopyProducers.load(std::memory_order_acquire) &&
        submission.State.OutputMerger.ColorWriteMask != 0U) [[unlikely]] {
        const size_t colorBytes =
            size_t{framebuffer.Width} * framebuffer.Height *
            Fast::Renderer3ds::PicaColorFormatBytes(framebuffer.ColorFormat);
        if (colorTarget != 0U && colorBytes != 0U &&
            OverlapsAnyRawCopyProducer(colorTarget, colorBytes)) {
            InvalidateRawCopyOwnership(colorTarget, colorBytes,
                                       /*recordDeferredDiscard=*/true);
        }
    }
    const bool batchStamps = mCommandListBatchDepth > 0U;
    if (batchStamps && mLastBatchStampedFbValid &&
        mLastBatchStampedColor == colorTarget &&
        mLastBatchStampedDepth == framebuffer.DepthPhysicalAddress &&
        mLastBatchStampedWidth == framebuffer.Width &&
        mLastBatchStampedHeight == framebuffer.Height &&
        mLastBatchStampedColorFormat == framebuffer.ColorFormat &&
        mLastBatchStampedDepthFormat == framebuffer.DepthFormat) [[likely]] {
        // Pending batch render-target stamps already cover this framebuffer.
    } else {
        const size_t pixels = size_t{framebuffer.Width} * framebuffer.Height;
        const auto stampTarget = [&](uint32_t address, uint32_t bytesPerPixel,
                                     CachedRenderTargetStamp& cachedStamp,
                                     PendingRenderTargetStamp& pendingStamp,
                                     RenderTargetGenerationMemo& memo) {
            if (address == 0U || pixels == 0U || bytesPerPixel == 0U) return;
            const size_t byteCount = pixels * bytesPerPixel;
            RenderTargetStamp* entry = nullptr;
            if (cachedStamp.Entry != nullptr && cachedStamp.Address == address) {
                entry = cachedStamp.Entry;
            } else {
                entry = &mRenderTargetStamps[address];
                cachedStamp = {address, entry};
            }
            if (batchStamps) {
                if (pendingStamp.Entry != nullptr &&
                    (pendingStamp.Address != address ||
                     pendingStamp.ByteCount != byteCount)) {
                    pendingStamp.Entry->Generation = RenderTargetGenerationLocked(
                        pendingStamp.Address, pendingStamp.ByteCount, memo);
                }
                entry->ByteCount = byteCount;
                entry->Width = framebuffer.Width;
                entry->BytesPerPixel = bytesPerPixel;
                pendingStamp = {address, byteCount, entry};
                return;
            }
            *entry = {byteCount, RenderTargetGenerationLocked(address, byteCount, memo),
                      framebuffer.Width, bytesPerPixel};
        };
        stampTarget(colorTarget, Fast::Renderer3ds::PicaColorFormatBytes(framebuffer.ColorFormat),
                    mLastColorStamp, mPendingColorStamp, mColorGenerationMemo);
        stampTarget(framebuffer.DepthPhysicalAddress,
                    Fast::Renderer3ds::PicaDepthFormatBytes(framebuffer.DepthFormat),
                    mLastDepthStamp, mPendingDepthStamp, mDepthGenerationMemo);
        mLastBatchStampedFbValid = batchStamps;
        if (batchStamps) {
            mLastBatchStampedColor = colorTarget;
            mLastBatchStampedDepth = framebuffer.DepthPhysicalAddress;
            mLastBatchStampedWidth = framebuffer.Width;
            mLastBatchStampedHeight = framebuffer.Height;
            mLastBatchStampedColorFormat = framebuffer.ColorFormat;
            mLastBatchStampedDepthFormat = framebuffer.DepthFormat;
        }
    }
    if (!mRestoredDisplayTransfersAwaitingTarget.empty()) [[unlikely]] {
        std::lock_guard pendingGuard(mPendingMutex);
        bool pushedAny = false;
        for (auto transfer = mRestoredDisplayTransfersAwaitingTarget.begin();
             transfer != mRestoredDisplayTransfersAwaitingTarget.end();) {
            if (transfer->InputPhysicalAddress != colorTarget) {
                ++transfer;
                continue;
            }
            if (!pushedAny) {
                MoveStagedDrawsToPendingLocked();
                pushedAny = true;
            }
            transfer->AfterDrawSubmissionId = submission.Id;
            mPendingDisplayTransfers.push_back(std::move(*transfer));
            mHasPending.store(true, std::memory_order_release);
            transfer = mRestoredDisplayTransfersAwaitingTarget.erase(transfer);
        }
    }
    if (mRuntimeProfilingEnabled) {
        mRuntimeProfile.EnqueueNanoseconds +=
            RuntimeProfileElapsedNanoseconds(phaseStart);
    }
    return true;
}

bool Sm3dlNativePicaSubmissionQueue::SubmitDisplayTransfer(
    const Sm3dlPicaDisplayTransfer& transfer, bool* deferredToGpu,
    std::string* error, bool* cpuCopySuppressed) {
    BatchAwareQueueLock guard(this, mQueueMutex);
    FlushPendingRenderTargetStampsLocked();
    if (deferredToGpu != nullptr) {
        *deferredToGpu = false;
    }
    if (cpuCopySuppressed != nullptr) {
        *cpuCopySuppressed = false;
    }
    const bool silent = mNextDisplayTransferSilent;
    mNextDisplayTransferSilent = false;
    const uint32_t inputPhysicalOverride = mNextDisplayTransferInputPhysical;
    mNextDisplayTransferInputPhysical = 0U;
    struct PreObservedResetGuard {
        bool& Flag;
        ~PreObservedResetGuard() noexcept { Flag = false; }
    } preObservedReset{mNextRawCopyPreObserved};
    const std::optional<uint32_t> inputPhysical =
        inputPhysicalOverride != 0U
            ? std::optional<uint32_t>(inputPhysicalOverride)
            : mMemory.TranslateGuest(transfer.InputAddress, 1U);
    Sm3dlPicaTextureCopyPlan copyPlan;
    std::vector<RawCopySpan> rawCopyDestinations;
    if (transfer.TextureCopyBytes != 0U) {
        // SM3DL_LOG_RAW_COPIES=1: one stderr line per raw GSP texture copy,
        // to find the frames of screen wipes (the line falls between the
        // single-screen debug lines that carry the frame number).
        static const bool logRawCopies = [] {
            const char* value = std::getenv("SM3DL_LOG_RAW_COPIES");
            return value != nullptr && value[0] == '1';
        }();
        if (logRawCopies) {
            std::fprintf(stderr,
                         "SM3DL_RAW_COPY submission=%llu input=0x%08X output=0x%08X bytes=%u in_size=0x%08X "
                         "out_size=0x%08X gpu=%d\n",
                         static_cast<unsigned long long>(mNextSubmissionId), transfer.InputAddress,
                         transfer.OutputAddress, transfer.TextureCopyBytes, transfer.InputSize,
                         transfer.OutputSize, mGpuRawTextureCopies ? 1 : 0);
        }
        if (!BuildSm3dlPicaTextureCopyPlan(
                {4U, {transfer.InputAddress, transfer.OutputAddress,
                      transfer.TextureCopyBytes, transfer.InputSize, transfer.OutputSize, transfer.Flags}},
                copyPlan, error)) return false;
        rawCopyDestinations.reserve(copyPlan.Spans.size());
        for (const auto& span : copyPlan.Spans) {
            if (!mMemory.TranslateGuest(span.InputAddress, span.Size).has_value()) {
                SetError(error, "PICA raw copy contains an unmapped range");
                return false;
            }
            // The plan works in guest addresses; copy ownership is physical.
            const auto destinationPhysical =
                mMemory.TranslateGuest(span.OutputAddress, span.Size);
            if (!destinationPhysical.has_value()) {
                SetError(error, "PICA raw copy contains an unmapped range");
                return false;
            }
            rawCopyDestinations.push_back({*destinationPhysical, span.Size});
        }
    }
    if (mDeferGpuBackedDisplayTransfers && inputPhysicalOverride == 0U &&
        inputPhysical.has_value() &&
        mInvalidatedColorRenderTargets.contains(*inputPhysical) && transfer.TextureCopyBytes == 0U) {
        const auto outputPhysical =
            mMemory.TranslateGuest(transfer.OutputAddress, 1U);
        if (!outputPhysical.has_value()) {
            SetError(error,
                     "restored PICA display transfer output is outside "
                     "physical memory");
            return false;
        }
        if (mNextSubmissionId == 1U) {
            SetError(error,
                     "restored PICA display transfer has no preceding draw "
                     "submission");
            return false;
        }
        // The portable CPU path below remains authoritative until a draw
        // recreates this GPU target. Allocate the original completion serial
        // now, but replay without a second guest interrupt after that draw.
        mRestoredDisplayTransfersAwaitingTarget.push_back(
            {mNextCompletionId++, 0U, *inputPhysical, *outputPhysical,
             transfer, false});
        if (cpuCopySuppressed != nullptr) {
            *cpuCopySuppressed = true;
        }
        return true;
    }
    uint32_t inputTarget = inputPhysical.value_or(0U);
    uint16_t inputLineOffset = 0U;
    if (mSubRectDisplayTransfers && inputPhysical.has_value() && transfer.TextureCopyBytes == 0U &&
        !mKnownColorRenderTargets.contains(*inputPhysical)) {
        // The source must start a tile row (8 lines) of a known color target
        // of the same width; the transfer then reads that target from there.
        for (const uint32_t target : mKnownColorRenderTargets) {
            const auto stamp = mRenderTargetStamps.find(target);
            if (target > *inputPhysical || stamp == mRenderTargetStamps.end()) continue;
            const uint64_t offset = *inputPhysical - target;
            const uint64_t lineBytes = uint64_t{stamp->second.Width} * stamp->second.BytesPerPixel;
            if (lineBytes == 0U || offset >= stamp->second.ByteCount || offset % (lineBytes * 8U) != 0U ||
                (transfer.InputSize & 0xFFFFU) != stamp->second.Width) continue;
            inputTarget = target;
            inputLineOffset = static_cast<uint16_t>(offset / lineBytes);
            break;
        }
    }
    if (transfer.TextureCopyBytes != 0U && !mGpuRawTextureCopies) {
        return true;
    }
    if (transfer.TextureCopyBytes == 0U && inputPhysical.has_value() && !mRawCopyProducers.empty() &&
        OverlapsAnyRawCopyProducer(*inputPhysical, 16U)) {
        static uint32_t outerLogs = 0U;
        const char* why = !mGpuRawCopyDisplayTransfers ? "disabled"
                          : silent                      ? "silent"
                          : inputPhysicalOverride != 0U ? "input override"
                          : mKnownColorRenderTargets.contains(inputTarget) ? "known color target"
                                                                           : nullptr;
        if (why != nullptr && outerLogs < 6U) {
            ++outerLogs;
            std::fprintf(stderr, "SM3DL_RAW_COPY_TRANSFER skip(%s): %08x size=%08x->%08x flags=%08x\n", why,
                         *inputPhysical, transfer.InputSize, transfer.OutputSize, transfer.Flags);
        }
    }
    if (mGpuRawCopyDisplayTransfers && !silent && transfer.TextureCopyBytes == 0U &&
        inputPhysicalOverride == 0U && inputPhysical.has_value() &&
        !mKnownColorRenderTargets.contains(inputTarget)) {
        bool handled = false;
        if (!TrySubmitRawCopyDisplayTransfer(transfer, *inputPhysical, handled, error)) {
            return false;
        }
        if (handled) {
            // Keep PPF merged strictly in ascending CompletionId FIFO order inside
            // DrainSubmittedPicaWork (matching TextureCopy and suppressed LCD
            // transfers); the bytes stay owned by the GPU producer.
            if (deferredToGpu != nullptr) {
                *deferredToGpu = true;
            }
            if (cpuCopySuppressed != nullptr) {
                *cpuCopySuppressed = true;
            }
            return true;
        }
    }
    if (mGpuRawCopyDisplayTransfers && !silent && transfer.TextureCopyBytes == 0U &&
        inputPhysicalOverride == 0U && inputPhysical.has_value() &&
        mKnownColorRenderTargets.contains(inputTarget)) {
        bool handled = false;
        if (!TrySubmitDirectTargetCopyDisplayTransfer(transfer, inputTarget, inputLineOffset, handled, error)) {
            return false;
        }
        if (handled) {
            if (deferredToGpu != nullptr) {
                *deferredToGpu = true;
            }
            if (cpuCopySuppressed != nullptr) {
                *cpuCopySuppressed = true;
            }
            return true;
        }
    }
    if (!mDeferGpuBackedDisplayTransfers || !inputPhysical.has_value() ||
        (!mKnownColorRenderTargets.contains(inputTarget) &&
         !(transfer.TextureCopyBytes != 0U && mInvalidatedColorRenderTargets.contains(*inputPhysical)))) {
        return true;
    }
    const auto outputPhysical =
        mMemory.TranslateGuest(transfer.OutputAddress, 1U);
    if (!outputPhysical.has_value()) {
        SetError(error, "PICA display transfer output is outside physical memory");
        return false;
    }
    if (mNextSubmissionId == 1U) {
        SetError(error, "PICA display transfer has no preceding draw submission");
        return false;
    }
    const uint64_t completionId = mNextCompletionId;
    const uint64_t afterDrawSubmissionId = mNextSubmissionId - 1U;
    if (transfer.TextureCopyBytes != 0U) {
        // The source is a GPU render target, so its guest bytes are stale
        // relative to the GPU render: keeping this copy on the CPU path would
        // be a silent downgrade. Observation is required, and a destination
        // that cannot be observed is an explicit failure, never a copy left
        // owning bytes it cannot prove.
        if (!mGuestWriteRegistrar) {
            SetError(error,
                     "GPU-backed raw PICA texture copy requires guest write "
                     "observation");
            return false;
        }
        // The ordered producer promise exists before the backend executes it, so
        // a snapshot taken now already carries the identity of the version it
        // will sample.
        if (!RegisterRawCopyProducer(completionId, afterDrawSubmissionId,
                                     rawCopyDestinations, error)) {
            return false;
        }
    }
    ++mNextCompletionId;
    {
        std::lock_guard pendingGuard(mPendingMutex);
        MoveStagedDrawsToPendingLocked();
        mPendingDisplayTransfers.push_back(
            {completionId, afterDrawSubmissionId, inputTarget,
             *outputPhysical, transfer, !silent, inputLineOffset});
        mHasPending.store(true, std::memory_order_release);
    }
    if (deferredToGpu != nullptr) {
        *deferredToGpu = true;
    }
    return true;
}

bool Sm3dlNativePicaSubmissionQueue::TrySubmitRawCopyDisplayTransfer(
    const Sm3dlPicaDisplayTransfer& transfer, uint32_t inputPhysical,
    bool& handled, std::string* error) {
    handled = false;
    static uint32_t rejectLogs = 0U;
    const auto reject = [&](const char* why) {
        if (rejectLogs < 10U && std::strcmp(why, "not copy owned") != 0) {
            ++rejectLogs;
            std::fprintf(stderr, "SM3DL_RAW_COPY_TRANSFER reject(%s): %08x size=%08x->%08x flags=%08x\n", why,
                         inputPhysical, transfer.InputSize, transfer.OutputSize, transfer.Flags);
        }
        return true;
    };
    if (!mGpuRawTextureCopies || !mDeferGpuBackedDisplayTransfers ||
        !mGuestWriteRegistrar || mNextSubmissionId == 1U ||
        mRawCopyProducers.empty()) {
        return reject("setup");
    }
    const uint32_t flags = transfer.Flags;
    const bool flipVertically = (flags & 1U) != 0U;
    const bool inputLinear = (flags & 2U) != 0U;
    const bool cropInputLines = (flags & 4U) != 0U;
    const bool textureCopy = (flags & 8U) != 0U;
    const bool dontSwizzle = (flags & 0x20U) != 0U;
    const uint32_t inputFormat = (flags >> 8U) & 7U;
    const uint32_t outputFormat = (flags >> 12U) & 7U;
    const uint32_t scaling = (flags >> 24U) & 3U;
    const bool tiledToTiled = !inputLinear && dontSwizzle;
    const bool blockToLinear = !inputLinear && !dontSwizzle;
    const bool linearToBlock = inputLinear && !dontSwizzle && scaling == 0U;
    // Unflipped same-format tiled->tiled, Block-to-Linear (framebuffer capture
    // into linear VRAM), and Linear-to-Block (from an earlier B2L GPU producer) stay
    // GPU-resident with lazy CPU readback instead of stalling on dkQueueWaitIdle.
    if (flipVertically || cropInputLines || textureCopy ||
        !(tiledToTiled || blockToLinear || linearToBlock) ||
        scaling > 2U || inputFormat > 4U ||
        inputFormat != outputFormat) {
        return reject("shape");
    }
    const uint32_t horizontalShift = scaling != 0U ? 1U : 0U;
    const uint32_t verticalShift = scaling == 2U ? 1U : 0U;
    const uint32_t inputWidth = transfer.InputSize & 0xFFFFU;
    const uint32_t inputHeight = transfer.InputSize >> 16U;
    const uint32_t outputWidth = (transfer.OutputSize & 0xFFFFU) >> horizontalShift;
    const uint32_t outputHeight = (transfer.OutputSize >> 16U) >> verticalShift;
    if (inputWidth == 0U || inputHeight == 0U || (inputWidth & 7U) != 0U ||
        (inputHeight & 7U) != 0U || outputWidth != (inputWidth >> horizontalShift) ||
        outputHeight != (inputHeight >> verticalShift) || (outputWidth & 7U) != 0U ||
        (outputHeight & 7U) != 0U) {
        return reject("extent");
    }
    const uint64_t bytesPerPixel =
        inputFormat == 0U ? 4U : (inputFormat == 1U ? 3U : 2U);
    const uint64_t inputBytes = uint64_t{inputWidth} * inputHeight * bytesPerPixel;
    const uint64_t outputBytes = uint64_t{outputWidth} * outputHeight * bytesPerPixel;
    if (inputBytes > 0x7FFFFFFFULL || outputBytes > 0x7FFFFFFFULL ||
        !OverlapsAnyRawCopyProducer(inputPhysical, static_cast<size_t>(inputBytes))) {
        return reject("not copy owned");
    }
    if (!mMemory.TranslateGuest(transfer.InputAddress, static_cast<size_t>(inputBytes))
             .has_value()) {
        return reject("input unmapped");
    }
    const auto outputPhysical =
        mMemory.TranslateGuest(transfer.OutputAddress, static_cast<size_t>(outputBytes));
    if (!outputPhysical.has_value() ||
        mKnownColorRenderTargets.contains(*outputPhysical) ||
        (uint64_t{*outputPhysical} < uint64_t{inputPhysical} + inputBytes &&
         uint64_t{inputPhysical} < uint64_t{*outputPhysical} + outputBytes)) {
        return reject("output");
    }
    std::vector<Fast::Renderer3ds::PicaTextureCopyReference> references;
    CollectCopyReferences(mNextSubmissionId, inputPhysical,
                          static_cast<size_t>(inputBytes), references);
    uint64_t coveredBytes = 0U;
    for (const auto& reference : references) {
        coveredBytes += reference.ByteCount;
    }
    // The uncovered rest is the padding around a copied picture (a 240x400
    // target inside a 256x512 texture); the backend repeats the picture's
    // edges into it. A source owned mostly by the CPU keeps the CPU path.
    if (references.empty() || coveredBytes * 2U < inputBytes) {
        return reject("coverage");
    }
    if (linearToBlock) {
        bool allLinear = true;
        for (const auto& reference : references) {
            const auto prod = std::find_if(
                mRawCopyProducers.begin(), mRawCopyProducers.end(),
                [&](const RawCopyProducer& p) {
                    return p.CompletionId == reference.CompletionId &&
                           p.AfterDrawSubmissionId == reference.AfterDrawSubmissionId;
                });
            if (prod == mRawCopyProducers.end() || !prod->OutputLinear) {
                allLinear = false;
                break;
            }
        }
        if (!allLinear) {
            return reject("l2b_non_linear_src");
        }
    }
    std::sort(references.begin(), references.end(),
              [](const auto& a, const auto& b) { return a.PhysicalAddress < b.PhysicalAddress; });
    const uint64_t completionId = mNextCompletionId;
    const uint64_t afterDrawSubmissionId = mNextSubmissionId - 1U;
    const RawCopySpan destination{*outputPhysical, static_cast<uint32_t>(outputBytes)};
    std::string registerError;
    if (!RegisterRawCopyProducer(completionId, afterDrawSubmissionId,
                                 std::span<const RawCopySpan>(&destination, 1U),
                                 &registerError, blockToLinear)) {
        // An unobservable destination cannot be promised to the GPU: the
        // portable CPU path stays authoritative for this transfer.
        return reject("register");
    }
    ++mNextCompletionId;
    {
        std::lock_guard pendingGuard(mPendingMutex);
        MoveStagedDrawsToPendingLocked();
        Sm3dlPicaDisplayTransferSubmission submission;
        submission.CompletionId = completionId;
        submission.AfterDrawSubmissionId = afterDrawSubmissionId;
        submission.InputPhysicalAddress = inputPhysical;
        submission.OutputPhysicalAddress = *outputPhysical;
        submission.Transfer = transfer;
        // DrainSubmittedPicaWork signals PPF in strict CompletionId FIFO order
        // so async GX bursts never deliver PPF ahead of earlier P3D work.
        submission.SignalInterrupt = true;
        submission.InputCopyReferences = std::move(references);
        mPendingDisplayTransfers.push_back(std::move(submission));
        mHasPending.store(true, std::memory_order_release);
    }
    static bool logged = false;
    if (!logged) {
        logged = true;
        std::fprintf(stderr,
                     "SM3DL_RAW_COPY_TRANSFER first: %08x %ux%u -> %08x %ux%u flags=%08x covered=%llu/%llu\n",
                     inputPhysical, inputWidth, inputHeight, *outputPhysical, outputWidth,
                     outputHeight, flags, static_cast<unsigned long long>(coveredBytes),
                     static_cast<unsigned long long>(inputBytes));
    }
    (void)error;
    handled = true;
    return true;
}

bool Sm3dlNativePicaSubmissionQueue::TrySubmitDirectTargetCopyDisplayTransfer(
    const Sm3dlPicaDisplayTransfer& transfer, uint32_t inputTarget,
    uint16_t inputLineOffset, bool& handled, std::string* error) {
    handled = false;
    if (!mGpuRawTextureCopies || !mDeferGpuBackedDisplayTransfers ||
        !mGuestWriteRegistrar || mNextSubmissionId == 1U ||
        inputLineOffset != 0U) {
        return true;
    }
    const uint32_t flags = transfer.Flags;
    const bool inputLinear = (flags & 2U) != 0U;
    const bool cropInputLines = (flags & 4U) != 0U;
    const bool textureCopy = (flags & 8U) != 0U;
    const bool dontSwizzle = (flags & 0x20U) != 0U;
    const uint32_t inputFormat = (flags >> 8U) & 7U;
    const uint32_t outputFormat = (flags >> 12U) & 7U;
    const uint32_t scaling = (flags >> 24U) & 3U;
    // Direct-RT tiled -> tiled transfers (dontSwizzle=1, optional 2x1/2x2 box
    // downscale) target non-LCD VRAM textures (e.g. in-game bloom/glare pyramids)
    // and must never intercept LCD scanout transfers (which have dontSwizzle=0).
    if (inputLinear || !dontSwizzle || cropInputLines || textureCopy ||
        scaling > 2U || inputFormat > 4U || inputFormat != outputFormat) {
        return true;
    }
    const uint32_t horizontalShift = scaling != 0U ? 1U : 0U;
    const uint32_t verticalShift = scaling == 2U ? 1U : 0U;
    const uint32_t inputWidth = transfer.InputSize & 0xFFFFU;
    const uint32_t inputHeight = transfer.InputSize >> 16U;
    const uint32_t outputWidth = (transfer.OutputSize & 0xFFFFU) >> horizontalShift;
    const uint32_t outputHeight = (transfer.OutputSize >> 16U) >> verticalShift;
    if (inputWidth == 0U || inputHeight == 0U || (inputWidth & 7U) != 0U ||
        (inputHeight & 7U) != 0U || outputWidth != (inputWidth >> horizontalShift) ||
        outputHeight != (inputHeight >> verticalShift) || (outputWidth & 7U) != 0U ||
        (outputHeight & 7U) != 0U) {
        return true;
    }
    const uint64_t bytesPerPixel =
        inputFormat == 0U ? 4U : (inputFormat == 1U ? 3U : 2U);
    const uint64_t inputBytes = uint64_t{inputWidth} * inputHeight * bytesPerPixel;
    const uint64_t outputBytes = uint64_t{outputWidth} * outputHeight * bytesPerPixel;
    if (inputBytes == 0U || inputBytes > 0x7FFFFFFFULL ||
        outputBytes == 0U || outputBytes > 0x7FFFFFFFULL) {
        return true;
    }
    const auto outputPhysical =
        mMemory.TranslateGuest(transfer.OutputAddress, static_cast<size_t>(outputBytes));
    if (!outputPhysical.has_value() ||
        mKnownColorRenderTargets.contains(*outputPhysical) ||
        (uint64_t{*outputPhysical} < uint64_t{inputTarget} + inputBytes &&
         uint64_t{inputTarget} < uint64_t{*outputPhysical} + outputBytes)) {
        return true;
    }
    const uint64_t completionId = mNextCompletionId;
    const uint64_t afterDrawSubmissionId = mNextSubmissionId - 1U;
    const RawCopySpan destination{*outputPhysical, static_cast<uint32_t>(outputBytes)};
    std::string registerError;
    if (!RegisterRawCopyProducer(completionId, afterDrawSubmissionId,
                                 std::span<const RawCopySpan>(&destination, 1U),
                                 &registerError, false)) {
        return true;
    }
    ++mNextCompletionId;
    {
        std::lock_guard pendingGuard(mPendingMutex);
        MoveStagedDrawsToPendingLocked();
        Sm3dlPicaDisplayTransferSubmission submission;
        submission.CompletionId = completionId;
        submission.AfterDrawSubmissionId = afterDrawSubmissionId;
        submission.InputPhysicalAddress = inputTarget;
        submission.OutputPhysicalAddress = *outputPhysical;
        submission.Transfer = transfer;
        submission.SignalInterrupt = true;
        submission.DirectTargetCopy = true;
        mPendingDisplayTransfers.push_back(std::move(submission));
        mHasPending.store(true, std::memory_order_release);
    }
    static bool directLogged = false;
    if (!directLogged) {
        directLogged = true;
        std::fprintf(stderr,
                     "SM3DL_DIRECT_TARGET_COPY_TRANSFER first: %08x %ux%u -> %08x %ux%u flags=%08x\n",
                     inputTarget, inputWidth, inputHeight, *outputPhysical,
                     outputWidth, outputHeight, flags);
    }
    (void)error;
    handled = true;
    return true;
}

bool Sm3dlNativePicaSubmissionQueue::SubmitMemoryFill(
    const Sm3dlPicaMemoryFillCommand& command, bool* deferredToGpu,
    std::string* error) {
    BatchAwareQueueLock guard(this, mQueueMutex);
    FlushPendingRenderTargetStampsLocked();
    if (deferredToGpu != nullptr) {
        *deferredToGpu = false;
    }
    // A hold request covers this command only, whatever path it takes.
    const std::optional<uint32_t> holdFillGuestStart = mHoldFillGuestStart;
    const bool holdPairedFill = mHoldPairedFill;
    const std::optional<uint32_t> holdAuxFillGuestStart = mHoldAuxFillGuestStart;
    mHoldFillGuestStart.reset();
    mHoldPairedFill = false;
    mHoldAuxFillGuestStart.reset();
    if (!mDeferGpuBackedDisplayTransfers) {
        return true;
    }

    struct TranslatedFill {
        size_t Index = 0;
        uint32_t Start = 0;
        uint32_t End = 0;
    };
    std::vector<TranslatedFill> translated;
    for (size_t index = 0; index < command.Fills.size(); ++index) {
        const auto& fill = command.Fills[index];
        if (fill.StartAddress == 0U || (fill.Control & 1U) == 0U) {
            continue;
        }
        if (fill.EndAddress <= fill.StartAddress) {
            SetError(error, "PICA memory fill range is invalid");
            return false;
        }
        const size_t size =
            static_cast<size_t>(fill.EndAddress - fill.StartAddress);
        const auto physical = mMemory.TranslateGuest(fill.StartAddress, size);
        if (!physical.has_value()) {
            return true;
        }
        translated.push_back(
            {index, *physical, *physical + static_cast<uint32_t>(size)});
    }
    if (translated.empty()) {
        return true;
    }

    const bool hasBothBuffers = command.Fills[0].StartAddress != 0U &&
                                command.Fills[1].StartAddress != 0U;
    const bool colorHoldMatchedCommand =
        holdFillGuestStart.has_value() && mNextSubmissionId > 1U &&
        ((command.Fills[0].StartAddress == *holdFillGuestStart && (command.Fills[0].Control & 1U) != 0U) ||
         (command.Fills[1].StartAddress == *holdFillGuestStart && (command.Fills[1].Control & 1U) != 0U));
    {
        std::lock_guard pendingGuard(mPendingMutex);
        MoveStagedDrawsToPendingLocked();
        const uint64_t batchOrderCompletionId = mNextCompletionId;
        for (const auto& item : translated) {
            const auto& fill = command.Fills[item.Index];
            std::optional<Sm3dlPicaInterruptId> interrupt;
            if (item.Index == 0U && !hasBothBuffers) {
                interrupt = Sm3dlPicaInterruptId::Psc0;
            } else if (item.Index == 1U) {
                interrupt = hasBothBuffers ? Sm3dlPicaInterruptId::Psc0
                                           : Sm3dlPicaInterruptId::Psc1;
            }
            if (holdFillGuestStart.has_value() && fill.StartAddress == *holdFillGuestStart &&
                mNextSubmissionId > 1U) {
                // Held, not queued (HoldNextColorFill). The guest still gets the
                // interrupt this fill would have raised, after the work already
                // queued. An earlier hold nobody resolved becomes a normal clear.
                if (mHeldColorFill.has_value()) {
                    mPendingMemoryFills.push_back(*mHeldColorFill);
                    mHasPending.store(true, std::memory_order_release);
                }
                if (interrupt.has_value()) {
                    mPendingCompletions.push_back(
                        {mNextCompletionId++, mNextSubmissionId - 1U, *interrupt});
                    mHasPending.store(true, std::memory_order_release);
                }
                mHeldColorFill = Sm3dlPicaMemoryFillSubmission{
                    0U, mNextSubmissionId, item.Start, item.End, fill.Value, fill.Control,
                    std::nullopt, batchOrderCompletionId};
                continue;
            }
            const bool holdAsPairedDepth =
                ((holdPairedFill && colorHoldMatchedCommand && fill.StartAddress != *holdFillGuestStart) ||
                 (holdAuxFillGuestStart.has_value() && fill.StartAddress == *holdAuxFillGuestStart)) &&
                mNextSubmissionId > 1U;
            if (holdAsPairedDepth) {
                if (mHeldPairedFill.has_value()) {
                    mPendingMemoryFills.push_back(*mHeldPairedFill);
                    mHasPending.store(true, std::memory_order_release);
                }
                if (interrupt.has_value()) {
                    mPendingCompletions.push_back(
                        {mNextCompletionId++, mNextSubmissionId - 1U, *interrupt});
                    mHasPending.store(true, std::memory_order_release);
                }
                mHeldPairedFill = Sm3dlPicaMemoryFillSubmission{
                    0U, mNextSubmissionId, item.Start, item.End, fill.Value, fill.Control,
                    std::nullopt, batchOrderCompletionId};
                continue;
            }
            const uint64_t completionId =
                interrupt.has_value() ? mNextCompletionId++ : 0U;
            mPendingMemoryFills.push_back(
                {completionId, mNextSubmissionId, item.Start, item.End,
                 fill.Value, fill.Control, interrupt, batchOrderCompletionId});
            mHasPending.store(true, std::memory_order_release);
            if (mHasRawCopyProducers.load(std::memory_order_acquire)) [[unlikely]] {
                const size_t fillBytes = static_cast<size_t>(item.End - item.Start);
                if (OverlapsAnyRawCopyProducer(item.Start, fillBytes)) {
                    InvalidateRawCopyOwnership(item.Start, fillBytes,
                                               /*recordDeferredDiscard=*/true);
                }
            }
        }
    }
    if (deferredToGpu != nullptr) {
        *deferredToGpu = true;
    }
    return true;
}

bool Sm3dlNativePicaSubmissionQueue::HasHeldColorFill() const {
    BatchAwareQueueLock guard(this, mQueueMutex);
    return mHeldColorFill.has_value() || mHeldPairedFill.has_value();
}

void Sm3dlNativePicaSubmissionQueue::DiscardHeldColorFill() {
    BatchAwareQueueLock guard(this, mQueueMutex);
    mHeldColorFill.reset();
    mHeldPairedFill.reset();
}

void Sm3dlNativePicaSubmissionQueue::RestoreHeldColorFill() {
    BatchAwareQueueLock guard(this, mQueueMutex);
    if (!mHeldColorFill.has_value() && !mHeldPairedFill.has_value()) {
        return;
    }
    // No draw may have been submitted since the hold (the caller's contract),
    // so this is the position the clear had in the guest's order.
    {
        std::lock_guard pendingGuard(mPendingMutex);
        MoveStagedDrawsToPendingLocked();
        if (mHeldColorFill.has_value()) {
            mHeldColorFill->BeforeDrawSubmissionId = mNextSubmissionId;
            mHeldColorFill->OrderCompletionId = mNextCompletionId;
            mPendingMemoryFills.push_back(*mHeldColorFill);
            mHasPending.store(true, std::memory_order_release);
        }
        if (mHeldPairedFill.has_value()) {
            mHeldPairedFill->BeforeDrawSubmissionId = mNextSubmissionId;
            mHeldPairedFill->OrderCompletionId = mNextCompletionId;
            mPendingMemoryFills.push_back(*mHeldPairedFill);
            mHasPending.store(true, std::memory_order_release);
        }
    }
    mHeldColorFill.reset();
    mHeldPairedFill.reset();
}

void Sm3dlNativePicaSubmissionQueue::RedirectHeldColorFill(
    uint32_t newStartPhysicalAddress) {
    BatchAwareQueueLock guard(this, mQueueMutex);
    const std::optional<Sm3dlPicaMemoryFillSubmission> paired = mHeldPairedFill;
    mHeldPairedFill.reset();
    if (!mHeldColorFill.has_value()) {
        if (paired.has_value()) {
            auto depthFill = *paired;
            depthFill.BeforeDrawSubmissionId = mNextSubmissionId;
            std::lock_guard pendingGuard(mPendingMutex);
            depthFill.OrderCompletionId = mNextCompletionId;
            MoveStagedDrawsToPendingLocked();
            mPendingMemoryFills.push_back(depthFill);
            mHasPending.store(true, std::memory_order_release);
        }
        return;
    }
    auto fill = *mHeldColorFill;
    mHeldColorFill.reset();
    const uint32_t length =
        fill.EndPhysicalAddress >= fill.StartPhysicalAddress
            ? (fill.EndPhysicalAddress - fill.StartPhysicalAddress)
            : 0U;
    fill.BeforeDrawSubmissionId = mNextSubmissionId;
    fill.StartPhysicalAddress = newStartPhysicalAddress;
    fill.EndPhysicalAddress = newStartPhysicalAddress + length;
    {
        std::lock_guard pendingGuard(mPendingMutex);
        fill.OrderCompletionId = mNextCompletionId;
        MoveStagedDrawsToPendingLocked();
        mPendingMemoryFills.push_back(fill);
        if (paired.has_value()) {
            auto depthFill = *paired;
            depthFill.BeforeDrawSubmissionId = mNextSubmissionId;
            depthFill.OrderCompletionId = mNextCompletionId;
            mPendingMemoryFills.push_back(depthFill);
        }
        mHasPending.store(true, std::memory_order_release);
    }
}

bool Sm3dlNativePicaSubmissionQueue::SubmitInterruptAfterGpuWork(
    Sm3dlPicaInterruptId interrupt, std::string* error) {
    BatchAwareQueueLock guard(this, mQueueMutex);
    FlushPendingRenderTargetStampsLocked();
    if (mNextSubmissionId == 1U) {
        SetError(error, "PICA completion has no preceding draw submission");
        return false;
    }
    {
        std::lock_guard pendingGuard(mPendingMutex);
        MoveStagedDrawsToPendingLocked();
        mPendingCompletions.push_back(
            {mNextCompletionId++, mNextSubmissionId - 1U, interrupt});
        mHasPending.store(true, std::memory_order_release);
    }
    return true;
}

std::span<const Sm3dlPicaDrawSubmission>
Sm3dlNativePicaSubmissionQueue::PendingDraws() const {
    return mPendingDraws;
}

std::vector<Sm3dlPicaDrawSubmission>
Sm3dlNativePicaSubmissionQueue::TakePendingDraws() {
    std::lock_guard pendingGuard(mPendingMutex);
    std::vector<Sm3dlPicaDrawSubmission> draws;
    draws.swap(mPendingDraws);
    UpdatePendingFlagLocked();
    return draws;
}

void Sm3dlNativePicaSubmissionQueue::TakePendingDraws(
    std::vector<Sm3dlPicaDrawSubmission>& destination) {
    std::lock_guard pendingGuard(mPendingMutex);
    destination.clear();
    destination.swap(mPendingDraws);
    UpdatePendingFlagLocked();
}

void Sm3dlNativePicaSubmissionQueue::TakePendingAll(
    std::vector<Sm3dlPicaDrawSubmission>& draws,
    std::vector<Sm3dlPicaCompletionSubmission>& completions,
    std::vector<Sm3dlPicaDisplayTransferSubmission>& displayTransfers,
    std::vector<Sm3dlPicaMemoryFillSubmission>& memoryFills) {
    draws.clear();
    completions.clear();
    displayTransfers.clear();
    memoryFills.clear();
    if (!mHasPending.load(std::memory_order_acquire)) {
        return;
    }
    std::lock_guard pendingGuard(mPendingMutex);
    draws.swap(mPendingDraws);
    completions.swap(mPendingCompletions);
    displayTransfers.swap(mPendingDisplayTransfers);
    memoryFills.swap(mPendingMemoryFills);
    mHasPending.store(false, std::memory_order_release);
}

std::span<const Sm3dlPicaCompletionSubmission>
Sm3dlNativePicaSubmissionQueue::PendingCompletions() const {
    return mPendingCompletions;
}

std::vector<Sm3dlPicaCompletionSubmission>
Sm3dlNativePicaSubmissionQueue::TakePendingCompletions() {
    std::lock_guard pendingGuard(mPendingMutex);
    auto completions = std::move(mPendingCompletions);
    mPendingCompletions.clear();
    UpdatePendingFlagLocked();
    return completions;
}

std::span<const Sm3dlPicaDisplayTransferSubmission>
Sm3dlNativePicaSubmissionQueue::PendingDisplayTransfers() const {
    return mPendingDisplayTransfers;
}

std::vector<Sm3dlPicaDisplayTransferSubmission>
Sm3dlNativePicaSubmissionQueue::TakePendingDisplayTransfers() {
    std::lock_guard pendingGuard(mPendingMutex);
    auto transfers = std::move(mPendingDisplayTransfers);
    mPendingDisplayTransfers.clear();
    UpdatePendingFlagLocked();
    return transfers;
}

std::span<const Sm3dlPicaMemoryFillSubmission>
Sm3dlNativePicaSubmissionQueue::PendingMemoryFills() const {
    return mPendingMemoryFills;
}

std::vector<Sm3dlPicaMemoryFillSubmission>
Sm3dlNativePicaSubmissionQueue::TakePendingMemoryFills() {
    std::lock_guard pendingGuard(mPendingMutex);
    auto fills = std::move(mPendingMemoryFills);
    mPendingMemoryFills.clear();
    UpdatePendingFlagLocked();
    return fills;
}

Sm3dlPicaSubmissionBatch
Sm3dlNativePicaSubmissionQueue::TakePendingBatch() {
    std::lock_guard pendingGuard(mPendingMutex);
    Sm3dlPicaSubmissionBatch batch;
    batch.Draws.swap(mPendingDraws);
    batch.Completions.swap(mPendingCompletions);
    batch.DisplayTransfers.swap(mPendingDisplayTransfers);
    batch.MemoryFills.swap(mPendingMemoryFills);
    mHasPending.store(false, std::memory_order_release);
    return batch;
}

bool Sm3dlNativePicaSubmissionQueue::IsQuiescent() const noexcept {
    BatchAwareQueueLock guard(this, mQueueMutex);
    std::lock_guard pendingGuard(mPendingMutex);
    return mStagedDraws.empty() && mPendingDraws.empty() &&
           mPendingCompletions.empty() && mPendingDisplayTransfers.empty() &&
           mPendingMemoryFills.empty();
}

uint64_t Sm3dlNativePicaSubmissionQueue::LastSubmittedDrawId() const {
    BatchAwareQueueLock guard(this, mQueueMutex);
    return mNextSubmissionId > 1U ? mNextSubmissionId - 1U : 0U;
}

bool Sm3dlNativePicaSubmissionQueue::PatchQueuedDrawViewportCornerX(
    uint64_t submissionId, int16_t newCornerX,
    const Sm3dlPicaViewportState& guestViewport,
    const Sm3dlPicaScissorState& guestClip) {
    if (submissionId == 0U) {
        return false;
    }
    const auto apply = [&](Sm3dlPicaDrawSubmission& draw) noexcept {
        if (draw.State.Viewport.CornerX == newCornerX) {
            return;
        }
        draw.State.Viewport.CornerX = newCornerX;
        if (draw.State.Scissor.Mode == Sm3dlPicaScissorMode::Include) {
            const Sm3dlPicaScissorState moved =
                MoveSm3dlPicaScissor(guestClip, guestViewport, draw.State.Viewport);
            if (moved.Mode == Sm3dlPicaScissorMode::Include) {
                draw.State.Scissor = moved;
            }
        }
    };
    BatchAwareQueueLock guard(this, mQueueMutex);
    for (auto it = mStagedDraws.rbegin(); it != mStagedDraws.rend(); ++it) {
        if (it->Id == submissionId) {
            apply(*it);
            return true;
        }
        if (it->Id < submissionId) {
            break;
        }
    }
    std::lock_guard pendingGuard(mPendingMutex);
    for (auto it = mPendingDraws.rbegin(); it != mPendingDraws.rend(); ++it) {
        if (it->Id == submissionId) {
            apply(*it);
            return true;
        }
        if (it->Id < submissionId) {
            break;
        }
    }
    return false;
}

bool Sm3dlNativePicaSubmissionQueue::RenderTargetWrittenSinceDraw(
    uint32_t physicalAddress) const {
    BatchAwareQueueLock guard(this, mQueueMutex);
    const auto stamp = mRenderTargetStamps.find(physicalAddress);
    if (stamp == mRenderTargetStamps.end()) return false;
    const auto now = mMemory.RangeWriteGeneration(physicalAddress, stamp->second.ByteCount);
    return now.has_value() && now != stamp->second.Generation;
}

void Sm3dlNativePicaSubmissionQueue::RestoreGpuColorRenderTargetOwnership(
    std::span<const uint32_t> colorPhysicalAddresses) {
    BatchAwareQueueLock guard(this, mQueueMutex);
    for (const uint32_t address : colorPhysicalAddresses) {
        if (address == 0U ||
            !mInvalidatedColorRenderTargets.erase(address)) {
            continue;
        }
        mKnownColorRenderTargets.insert(address);
        std::erase_if(
            mRestoredDisplayTransfersAwaitingTarget,
            [address](const auto& transfer) {
                return transfer.InputPhysicalAddress == address;
            });
    }
}

struct Sm3dlNativePicaSubmissionQueue::RawStateSnapshot {
    struct RawGeometryEntry {
        GeometrySnapshotKey Key{};
        uint64_t ContentHash = 0U;
        uint64_t ContentVersion = 0U;
        uint64_t LastUsedSequence = 0U;
    };
    struct RawTextureEntry {
        TextureSnapshotKey Key{};
        uint64_t SourceHash = 0U;
        uint64_t ContentHash = 0U;
    };

    bool DeferGpuBackedDisplayTransfers = false;
    uint64_t NextSubmissionId = 0U;
    uint64_t NextCompletionId = 0U;
    uint64_t NextGeometryContentVersion = 0U;
    uint64_t GeometrySnapshotSequence = 0U;
    std::vector<uint32_t> KnownColorRenderTargets;
    std::vector<uint32_t> InvalidatedColorRenderTargets;
    std::vector<Sm3dlPicaDisplayTransferSubmission> RestoredDisplayTransfers;
    std::vector<RawGeometryEntry> GeometryEntries;
    std::vector<RawTextureEntry> TextureEntries;
    std::vector<RawCopyProducer> RawCopyProducers;
};

std::shared_ptr<const Sm3dlNativePicaSubmissionQueue::RawStateSnapshot>
Sm3dlNativePicaSubmissionQueue::CaptureRawStateSnapshot(
    bool includeSoftCaches) const {
    BatchAwareQueueLock guard(this, mQueueMutex);
    auto raw = std::make_shared<RawStateSnapshot>();
    raw->DeferGpuBackedDisplayTransfers = mDeferGpuBackedDisplayTransfers;
    raw->NextSubmissionId = mNextSubmissionId;
    raw->NextCompletionId = mNextCompletionId;
    raw->NextGeometryContentVersion = mNextGeometryContentVersion;
    raw->GeometrySnapshotSequence = mGeometrySnapshotSequence;
    raw->KnownColorRenderTargets.assign(
        mKnownColorRenderTargets.begin(), mKnownColorRenderTargets.end());
    raw->InvalidatedColorRenderTargets.assign(
        mInvalidatedColorRenderTargets.begin(),
        mInvalidatedColorRenderTargets.end());
    raw->RestoredDisplayTransfers = mRestoredDisplayTransfersAwaitingTarget;
    if (includeSoftCaches) {
        raw->GeometryEntries.reserve(mGeometrySnapshotCache.size());
        for (const auto& [key, entry] : mGeometrySnapshotCache) {
            if (!entry.ContentHashValid && entry.Bytes != nullptr) {
                entry.ContentHash = HashSnapshotBytes(entry.ResolvedSpan());
                entry.ContentHashValid = true;
            }
            raw->GeometryEntries.push_back(
                {key, entry.ContentHash, entry.ContentVersion, entry.LastUsedSequence});
        }
        raw->TextureEntries.reserve(mTextureSnapshotCache.size());
        for (const auto& [key, entry] : mTextureSnapshotCache) {
            raw->TextureEntries.push_back({key, entry.SourceHash, entry.ContentHash});
        }
    }
    raw->RawCopyProducers = mRawCopyProducers;
    return raw;
}

nlohmann::json Sm3dlNativePicaSubmissionQueue::EncodeRawStateSnapshot(
    const RawStateSnapshot& raw) {
    std::vector<uint32_t> knownColorRenderTargets = raw.KnownColorRenderTargets;
    std::sort(knownColorRenderTargets.begin(), knownColorRenderTargets.end());
    std::vector<uint32_t> invalidatedColorRenderTargets = raw.InvalidatedColorRenderTargets;
    std::sort(invalidatedColorRenderTargets.begin(),
              invalidatedColorRenderTargets.end());
    nlohmann::json restoredDisplayTransfers = nlohmann::json::array();
    for (const auto& transfer : raw.RestoredDisplayTransfers) {
        restoredDisplayTransfers.push_back(
            {{"completion_id", transfer.CompletionId},
             {"input_physical_address", transfer.InputPhysicalAddress},
             {"output_physical_address", transfer.OutputPhysicalAddress},
             {"input_address", transfer.Transfer.InputAddress},
             {"output_address", transfer.Transfer.OutputAddress},
             {"input_size", transfer.Transfer.InputSize},
             {"output_size", transfer.Transfer.OutputSize},
             {"flags", transfer.Transfer.Flags}});
    }
    nlohmann::json geometrySnapshotCache = nlohmann::json::array();
    if (!raw.GeometryEntries.empty()) {
        std::vector<const RawStateSnapshot::RawGeometryEntry*> sorted;
        sorted.reserve(raw.GeometryEntries.size());
        for (const auto& e : raw.GeometryEntries) {
            sorted.push_back(&e);
        }
        std::sort(sorted.begin(), sorted.end(),
                  [](const auto* left, const auto* right) {
                      const auto& a = left->Key;
                      const auto& b = right->Key;
                      return std::tie(a.Kind, a.Slot, a.PhysicalAddress, a.Size) <
                             std::tie(b.Kind, b.Slot, b.PhysicalAddress, b.Size);
                  });
        for (const auto* entry : sorted) {
            const auto& key = entry->Key;
            geometrySnapshotCache.push_back(
                {{"kind", static_cast<uint8_t>(key.Kind)},
                 {"slot", key.Slot},
                 {"physical_address", key.PhysicalAddress},
                 {"size", key.Size},
                 {"content_hash", entry->ContentHash},
                 {"content_version", entry->ContentVersion},
                 {"last_used_sequence", entry->LastUsedSequence}});
        }
    }
    nlohmann::json textureSnapshotCache = nlohmann::json::array();
    if (!raw.TextureEntries.empty()) {
        std::vector<const RawStateSnapshot::RawTextureEntry*> sorted;
        sorted.reserve(raw.TextureEntries.size());
        for (const auto& e : raw.TextureEntries) {
            sorted.push_back(&e);
        }
        std::sort(sorted.begin(), sorted.end(),
                  [](const auto* left, const auto* right) {
                      const auto& a = left->Key;
                      const auto& b = right->Key;
                      return std::tie(a.PhysicalAddress, a.Width, a.Height,
                                      a.Format, a.Type, a.WrapS, a.WrapT,
                                      a.MinLinear, a.MagLinear, a.MipLinear,
                                      a.LodBiasRaw, a.MinMipLevel,
                                      a.MaxMipLevel) <
                             std::tie(b.PhysicalAddress, b.Width, b.Height,
                                      b.Format, b.Type, b.WrapS, b.WrapT,
                                      b.MinLinear, b.MagLinear, b.MipLinear,
                                      b.LodBiasRaw, b.MinMipLevel,
                                      b.MaxMipLevel);
                  });
        for (const auto* entry : sorted) {
            const auto& key = entry->Key;
            textureSnapshotCache.push_back(
                {{"physical_address", key.PhysicalAddress},
                 {"width", key.Width},
                 {"height", key.Height},
                 {"format", key.Format},
                 {"type", key.Type},
                 {"wrap_s", key.WrapS},
                 {"wrap_t", key.WrapT},
                 {"min_linear", key.MinLinear},
                 {"mag_linear", key.MagLinear},
                 {"mip_linear", key.MipLinear},
                 {"lod_bias_raw", key.LodBiasRaw},
                 {"min_mip_level", key.MinMipLevel},
                 {"max_mip_level", key.MaxMipLevel},
                 {"source_hash", entry->SourceHash},
                 {"content_hash", entry->ContentHash}});
        }
    }
    nlohmann::json rawCopyProducers = nlohmann::json::array();
    for (const auto& producer : raw.RawCopyProducers) {
        nlohmann::json spans = nlohmann::json::array();
        for (const auto& span : producer.Owned) {
            spans.push_back({{"address", span.Address},
                             {"byte_count", span.ByteCount}});
        }
        rawCopyProducers.push_back(
            {{"completion_id", producer.CompletionId},
             {"after_draw_submission_id", producer.AfterDrawSubmissionId},
             {"output_linear", producer.OutputLinear},
             {"spans", std::move(spans)}});
    }
    return {
        {"format", "sm3dl_native_pica_submission_state_v4"},
        {"defer_gpu_backed_display_transfers", raw.DeferGpuBackedDisplayTransfers},
        {"next_submission_id", raw.NextSubmissionId},
        {"next_completion_id", raw.NextCompletionId},
        {"next_geometry_content_version", raw.NextGeometryContentVersion},
        {"geometry_snapshot_sequence", raw.GeometrySnapshotSequence},
        {"geometry_snapshot_cache", std::move(geometrySnapshotCache)},
        {"texture_snapshot_cache", std::move(textureSnapshotCache)},
        {"known_color_render_targets", std::move(knownColorRenderTargets)},
        {"invalidated_color_render_targets",
         std::move(invalidatedColorRenderTargets)},
        {"restored_display_transfers_awaiting_target",
         std::move(restoredDisplayTransfers)},
        {"raw_copy_producers", std::move(rawCopyProducers)},
    };
}

nlohmann::json Sm3dlNativePicaSubmissionQueue::CaptureState(
    bool includeSoftCaches) const {
    return EncodeRawStateSnapshot(*CaptureRawStateSnapshot(includeSoftCaches));
}

bool Sm3dlNativePicaSubmissionQueue::RestoreState(
    const nlohmann::json& state, std::string* error) {
    BatchAwareQueueLock guard(this, mQueueMutex);
    try {
        const std::string format = state.value("format", std::string{});
        const bool copyProducerState =
            format == "sm3dl_native_pica_submission_state_v4";
        const bool extendedTextureState =
            copyProducerState ||
            format == "sm3dl_native_pica_submission_state_v3";
        const bool cacheStateAvailable = extendedTextureState ||
            format == "sm3dl_native_pica_submission_state_v2";
        if (!state.is_object() ||
            (!cacheStateAvailable &&
             format != "sm3dl_native_pica_submission_state_v1") ||
            state.at("defer_gpu_backed_display_transfers").get<bool>() !=
                mDeferGpuBackedDisplayTransfers) {
            if (error != nullptr) {
                *error = "native PICA submission state is incompatible";
            }
            return false;
        }
        const uint64_t nextSubmissionId =
            state.at("next_submission_id").get<uint64_t>();
        const uint64_t nextCompletionId =
            state.at("next_completion_id").get<uint64_t>();
        if (nextSubmissionId == 0U || nextCompletionId == 0U) {
            if (error != nullptr) {
                *error = "native PICA submission sequence is invalid";
            }
            return false;
        }
        uint64_t nextGeometryContentVersion = 1U;
        uint64_t geometrySnapshotSequence = 0U;
        std::unordered_map<GeometrySnapshotKey,
                           GeometrySnapshotCacheEntry,
                           GeometrySnapshotKeyHash>
            geometrySnapshotCache;
        std::unordered_map<TextureSnapshotKey,
                           TextureSnapshotCacheEntry,
                           TextureSnapshotKeyHash>
            textureSnapshotCache;
        if (cacheStateAvailable) {
            nextGeometryContentVersion =
                state.at("next_geometry_content_version").get<uint64_t>();
            geometrySnapshotSequence =
                state.at("geometry_snapshot_sequence").get<uint64_t>();
            if (nextGeometryContentVersion == 0U) {
                if (error != nullptr) {
                    *error = "native PICA geometry cache sequence is invalid";
                }
                return false;
            }
            const auto& encodedGeometry =
                state.at("geometry_snapshot_cache");
            if (!encodedGeometry.is_array() ||
                encodedGeometry.size() > kGeometrySnapshotCacheLimit) {
                if (error != nullptr) {
                    *error = "native PICA geometry cache is invalid";
                }
                return false;
            }
            geometrySnapshotCache.reserve(encodedGeometry.size());
            for (const auto& encoded : encodedGeometry) {
                const uint8_t kindValue = encoded.at("kind").get<uint8_t>();
                const size_t byteCount = encoded.at("size").get<size_t>();
                GeometrySnapshotKey key{
                    static_cast<Sm3dlPicaResourceKind>(kindValue),
                    encoded.at("slot").get<uint8_t>(),
                    encoded.at("physical_address").get<uint32_t>(),
                    byteCount};
                GeometrySnapshotCacheEntry entry;
                entry.ContentHash =
                    encoded.at("content_hash").get<uint64_t>();
                entry.ContentVersion =
                    encoded.at("content_version").get<uint64_t>();
                entry.LastUsedSequence =
                    encoded.at("last_used_sequence").get<uint64_t>();
                if (kindValue > static_cast<uint8_t>(
                                    Sm3dlPicaResourceKind::VertexLoader) ||
                    key.Slot >= 16U || byteCount == 0U ||
                    byteCount > kMaximumSnapshotResourceBytes ||
                    entry.ContentVersion == 0U ||
                    entry.LastUsedSequence == 0U ||
                    entry.LastUsedSequence > geometrySnapshotSequence ||
                    !geometrySnapshotCache.emplace(key, std::move(entry))
                         .second) {
                    if (error != nullptr) {
                        *error = "native PICA geometry cache entry is invalid";
                    }
                    return false;
                }
            }
            const auto& encodedTextures =
                state.at("texture_snapshot_cache");
            if (!encodedTextures.is_array() ||
                encodedTextures.size() >
                    kMaximumTextureSnapshotCacheEntries) {
                if (error != nullptr) {
                    *error = "native PICA texture cache is invalid";
                }
                return false;
            }
            textureSnapshotCache.reserve(encodedTextures.size());
            for (const auto& encoded : encodedTextures) {
                TextureSnapshotKey key{
                    encoded.at("physical_address").get<uint32_t>(),
                    encoded.at("width").get<uint16_t>(),
                    encoded.at("height").get<uint16_t>(),
                    extendedTextureState
                        ? encoded.at("lod_bias_raw").get<int16_t>()
                        : int16_t{0},
                    encoded.at("format").get<uint8_t>(),
                    encoded.at("type").get<uint8_t>(),
                    encoded.at("wrap_s").get<uint8_t>(),
                    encoded.at("wrap_t").get<uint8_t>(),
                    extendedTextureState
                        ? encoded.at("min_mip_level").get<uint8_t>()
                        : uint8_t{0},
                    extendedTextureState
                        ? encoded.at("max_mip_level").get<uint8_t>()
                        : uint8_t{0},
                    encoded.at("min_linear").get<bool>(),
                    encoded.at("mag_linear").get<bool>(),
                    extendedTextureState
                        ? encoded.at("mip_linear").get<bool>() : false,
                    0U};
                TextureSnapshotCacheEntry entry;
                entry.SourceHash =
                    encoded.at("source_hash").get<uint64_t>();
                entry.ContentHash =
                    encoded.at("content_hash").get<uint64_t>();
                Sm3dlPicaTextureState texture;
                texture.Enabled = true;
                texture.Width = key.Width;
                texture.Height = key.Height;
                texture.PhysicalAddress = key.PhysicalAddress;
                texture.Format = key.Format;
                texture.Type = key.Type;
                texture.WrapS = key.WrapS;
                texture.WrapT = key.WrapT;
                texture.MinLinear = key.MinLinear;
                texture.MagLinear = key.MagLinear;
                texture.MipLinear = key.MipLinear;
                texture.LodBiasRaw = key.LodBiasRaw;
                texture.MinMipLevel = key.MinMipLevel;
                texture.MaxMipLevel = key.MaxMipLevel;
                const auto byteCount =
                    Sm3dlPicaTextureMipChainByteSize(texture);
                if (!byteCount.has_value() ||
                    *byteCount > kMaximumSnapshotResourceBytes ||
                    !textureSnapshotCache.emplace(key, std::move(entry))
                         .second) {
                    if (error != nullptr) {
                        *error = "native PICA texture cache entry is invalid";
                    }
                    return false;
                }
            }
        }
        std::unordered_set<uint32_t> knownColorRenderTargets;
        for (const auto& encoded : state.at("known_color_render_targets")) {
            if (!knownColorRenderTargets
                     .insert(encoded.get<uint32_t>())
                     .second) {
                if (error != nullptr) {
                    *error =
                        "native PICA render target state is duplicated";
                }
                return false;
            }
        }
        std::unordered_set<uint32_t> invalidatedColorRenderTargets;
        const auto encodedInvalidated =
            state.find("invalidated_color_render_targets");
        if (encodedInvalidated != state.end()) {
            for (const auto &encoded : *encodedInvalidated) {
                if (!invalidatedColorRenderTargets
                         .insert(encoded.get<uint32_t>())
                         .second) {
                    if (error != nullptr) {
                        *error = "native PICA invalidated render target state "
                                 "is duplicated";
                    }
                    return false;
                }
            }
        }
        std::vector<RawCopyProducer> rawCopyProducers;
        if (copyProducerState) {
            const auto& encodedProducers = state.at("raw_copy_producers");
            if (!encodedProducers.is_array() ||
                encodedProducers.size() > kMaximumRawCopyProducers) {
                if (error != nullptr) {
                    *error = "native PICA raw copy ledger is invalid";
                }
                return false;
            }
            rawCopyProducers.reserve(encodedProducers.size());
            for (const auto& encoded : encodedProducers) {
                RawCopyProducer producer;
                producer.CompletionId =
                    encoded.at("completion_id").get<uint64_t>();
                producer.AfterDrawSubmissionId =
                    encoded.at("after_draw_submission_id").get<uint64_t>();
                producer.OutputLinear = encoded.value("output_linear", false);
                const auto& encodedSpans = encoded.at("spans");
                if (!encodedSpans.is_array() || encodedSpans.empty() ||
                    encodedSpans.size() > kMaximumRawCopySpansPerProducer ||
                    producer.CompletionId == 0U ||
                    producer.CompletionId >= nextCompletionId ||
                    producer.AfterDrawSubmissionId >= nextSubmissionId) {
                    if (error != nullptr) {
                        *error =
                            "native PICA raw copy producer is invalid";
                    }
                    return false;
                }
                for (const auto& encodedSpan : encodedSpans) {
                    const RawCopySpan span{
                        encodedSpan.at("address").get<uint32_t>(),
                        encodedSpan.at("byte_count").get<uint32_t>()};
                    if (span.Address == 0U || span.ByteCount == 0U) {
                        if (error != nullptr) {
                            *error =
                                "native PICA raw copy span is invalid";
                        }
                        return false;
                    }
                    producer.Owned.push_back(span);
                }
                rawCopyProducers.push_back(std::move(producer));
            }
        }
        std::vector<Sm3dlPicaDisplayTransferSubmission> restoredTransfers;
        const auto encodedRestoredTransfers =
            state.find("restored_display_transfers_awaiting_target");
        if (encodedRestoredTransfers != state.end()) {
            for (const auto &encoded : *encodedRestoredTransfers) {
                Sm3dlPicaDisplayTransferSubmission transfer;
                transfer.CompletionId =
                    encoded.at("completion_id").get<uint64_t>();
                transfer.InputPhysicalAddress =
                    encoded.at("input_physical_address").get<uint32_t>();
                transfer.OutputPhysicalAddress =
                    encoded.at("output_physical_address").get<uint32_t>();
                transfer.Transfer = {
                    encoded.at("input_address").get<uint32_t>(),
                    encoded.at("output_address").get<uint32_t>(),
                    encoded.at("input_size").get<uint32_t>(),
                    encoded.at("output_size").get<uint32_t>(),
                    encoded.at("flags").get<uint32_t>()};
                transfer.SignalInterrupt = false;
                if (transfer.CompletionId == 0U ||
                    transfer.CompletionId >= nextCompletionId ||
                    transfer.InputPhysicalAddress == 0U ||
                    transfer.OutputPhysicalAddress == 0U) {
                    if (error != nullptr) {
                        *error = "native PICA restored display transfer state "
                                 "is invalid";
                    }
                    return false;
                }
                restoredTransfers.push_back(std::move(transfer));
            }
        }
        // Write observation is process state, not savestate state: re-arm every
        // alias of each restored producer's destination. A reference this
        // runtime cannot observe rejects the restore instead of silently
        // dropping certified ranges.
        for (const auto& producer : rawCopyProducers) {
            for (const auto& span : producer.Owned) {
                if (!ObservePhysicalWriteSpan(span.Address, span.ByteCount)) {
                    if (error != nullptr) {
                        *error =
                            "native PICA raw copy producer cannot be observed "
                            "after restore";
                    }
                    return false;
                }
            }
        }
        mHardwareWrites.clear();
        mStagedDraws.clear();
        mDeferredVertexCaptures.clear();
        {
            std::lock_guard pendingGuard(mPendingMutex);
            mPendingDraws.clear();
            mPendingCompletions.clear();
            mPendingDisplayTransfers.clear();
            mPendingMemoryFills.clear();
            mHasPending.store(false, std::memory_order_release);
        }
        // Render-target images are host GPU resources and are deliberately
        // absent from a portable guest savestate. Remember their addresses as
        // invalidated: a CPU transfer remains safe immediately, and its GPU
        // replay is materialized only after a real draw recreates ownership.
        mKnownColorRenderTargets.clear();
        mRenderTargetStamps.clear();
        mLastKnownColorRenderTarget.reset();
        mLastColorStamp = {};
        mLastDepthStamp = {};
        mPendingColorStamp = {};
        mPendingDepthStamp = {};
        mLastBatchStampedFbValid = false;
        mLastBatchDrawCount = 0U;
        mColorGenerationMemo = {};
        mDepthGenerationMemo = {};
        mCommandListBatchDepth = 0U;
        mNextDrawOverrideMask = 0U;
        mNextDrawDecodedState = nullptr;
        mCachedDecodedStateValid = false;
        mInvalidatedColorRenderTargets =
            std::move(invalidatedColorRenderTargets);
        mInvalidatedColorRenderTargets.insert(
            knownColorRenderTargets.begin(), knownColorRenderTargets.end());
        mRestoredDisplayTransfersAwaitingTarget =
            std::move(restoredTransfers);
        mTextureSnapshotCache = std::move(textureSnapshotCache);
        mTextureSnapshotCacheBytes = 0U;
        mTextureSnapshotSequence = 0U;
        for (auto& [k, e] : mTextureSnapshotCache) {
            (void)k;
            e.LastUsedSequence = ++mTextureSnapshotSequence;
            if (e.SourceBytes != nullptr) {
                mTextureSnapshotCacheBytes += e.SourceBytes->size();
            }
            if (e.ResolvedBytes != nullptr && e.ResolvedBytes != e.SourceBytes) {
                mTextureSnapshotCacheBytes += e.ResolvedBytes->size();
            }
        }
        mGeometrySnapshotCache = std::move(geometrySnapshotCache);
        RebuildGeometryLru();
        mTextureSnapshotL1.clear();
        mGeometrySnapshotL1.clear();
        ResetSnapshotObservation();
        mNextGeometryContentVersion = nextGeometryContentVersion;
        mGeometrySnapshotSequence = geometrySnapshotSequence;
        mNextSubmissionId = nextSubmissionId;
        mNextCompletionId = nextCompletionId;
        mRuntimeProfile = {};
        mRawCopyProducers = std::move(rawCopyProducers);
        ++mRawCopyNewCoverageEpoch;
        RefreshRawCopySpanCache();
        mHasRawCopyProducers.store(!mRawCopyProducers.empty(),
                                   std::memory_order_release);
        {
            std::lock_guard invalidGuard(mInvalidatedRawCopyMutex);
            mInvalidatedRawCopyRanges.clear();
            mHasInvalidatedRawCopyRanges.store(false, std::memory_order_release);
        }
        return true;
    } catch (const std::exception& exception) {
        if (error != nullptr) {
            *error =
                std::string("native PICA submission state decode failed: ") +
                exception.what();
        }
        return false;
    }
}

} // namespace Sm3dlNativeGame
