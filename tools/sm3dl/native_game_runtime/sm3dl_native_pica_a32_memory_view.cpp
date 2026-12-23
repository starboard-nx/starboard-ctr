#include "sm3dl_native_pica_submission.h"

#include "sm3dl_native_a32_memory.h"
#include <algorithm>

namespace Sm3dlNativeGame {

Sm3dlPicaPhysicalMemoryView::Sm3dlPicaPhysicalMemoryView(
    const NativeA32Memory& memory,
    std::vector<Sm3dlPicaPhysicalMemoryRegion> regions)
    : Sm3dlPicaPhysicalMemoryView(
          std::move(regions),
          [&memory](uint32_t address, size_t size) {
              return memory.SynchronousReadView(address, size);
          },
          [&memory](uint32_t address, size_t size) {
              return memory.RangeWriteGeneration(address, size);
          },
          [&memory](uint32_t address, size_t size) {
              return memory.IsMapped(address, size);
          },
          true) {
    mNativeMemory = &memory;
}

std::span<const uint8_t> Sm3dlPicaPhysicalMemoryView::NativeReadView(
    uint32_t guestAddress, size_t size) const {
    return mNativeMemory->SynchronousReadView(guestAddress, size);
}

std::optional<uint64_t>
Sm3dlPicaPhysicalMemoryView::NativeRangeWriteGeneration(
    uint32_t guestAddress, size_t size) const noexcept {
    return mNativeMemory->RangeWriteGeneration(guestAddress, size);
}

bool Sm3dlPicaPhysicalMemoryView::ReadRangePageWriteGenerationsGuest(
    uint32_t guestAddress, size_t size,
    std::vector<uint64_t>& pageGenerations,
    uint64_t& minGenerationOut,
    uint64_t& maxGenerationOut) const {
    if (mNativeMemory == nullptr || mHasPhysicalAliases || size == 0U) {
        pageGenerations.clear();
        minGenerationOut = 0U;
        maxGenerationOut = 0U;
        return false;
    }
    return mNativeMemory->ReadRangePageWriteGenerations(
        guestAddress, size, pageGenerations, minGenerationOut, maxGenerationOut);
}

uint64_t Sm3dlPicaPhysicalMemoryView::GlobalWriteCertificate() const noexcept {
    if (mNativeMemory == nullptr || mHasPhysicalAliases) {
        return 0U;
    }
    return mNativeMemory->GlobalWriteCertificate();
}

uint64_t Sm3dlPicaPhysicalMemoryView::GlobalWriteCertificateAcquire() const noexcept {
    if (mNativeMemory == nullptr || mHasPhysicalAliases) {
        return 0U;
    }
    return mNativeMemory->GlobalWriteCertificateAcquire();
}

namespace {

[[gnu::noinline]] std::optional<uint64_t> RangeWriteGenerationSlow(
    const Sm3dlPicaPhysicalMemoryView& view,
    const NativeA32Memory* nativeMemory,
    const Sm3dlPicaPhysicalMemoryView::WriteGeneration& writeGeneration,
    uint32_t physicalAddress, size_t size) {
    if (!writeGeneration) return std::nullopt;
    std::optional<uint64_t> generation;
    const bool certified = view.ForEachGuestAlias(
        physicalAddress, size, [&](uint32_t guest, size_t bytes) {
            const auto alias =
                nativeMemory != nullptr
                    ? nativeMemory->RangeWriteGeneration(guest, bytes)
                    : writeGeneration(guest, bytes);
            if (!alias || !*alias || (generation && *generation != *alias)) {
                return false;
            }
            generation = alias;
            return true;
        });
    // Providers may use independent opaque tokens for aliases. Unequal tokens
    // cannot be reduced with max/hash into a collision-free certificate.
    return certified ? generation : std::nullopt;
}

} // namespace

std::optional<uint64_t>
Sm3dlPicaPhysicalMemoryView::RangeWriteGeneration(uint32_t physicalAddress,
                                                  size_t size) const {
    if (mNativeMemory != nullptr && !mHasPhysicalAliases) [[likely]] {
        if (size == 0U) [[unlikely]] {
            return std::nullopt;
        }
        for (const auto& region : mValidRegions) {
            const uint32_t offset =
                physicalAddress - region.PhysicalBaseAddress;
            if (offset < region.Size && size <= region.Size - offset) {
                // NativeA32Memory::RangeWriteGeneration never returns 0.
                return mNativeMemory->RangeWriteGeneration(
                    region.GuestBaseAddress + offset, size);
            }
        }
        return std::nullopt;
    }
    return RangeWriteGenerationSlow(*this, mNativeMemory, mWriteGeneration,
                                    physicalAddress, size);
}

bool Sm3dlPicaPhysicalMemoryView::NativeIsMapped(
    uint32_t guestAddress, size_t size) const noexcept {
    return mNativeMemory->IsMapped(guestAddress, size);
}

bool Sm3dlPicaPhysicalMemoryView::SynchronizeGuestWrite(
    NativeA32Memory& memory, uint32_t guestAddress, size_t size) const {
    const uint64_t end = uint64_t{guestAddress} + size;
    for (const auto& region : mRegions) {
        const uint64_t low = std::max<uint64_t>(guestAddress, region.GuestBaseAddress);
        const uint64_t high = std::min(end, uint64_t{region.GuestBaseAddress} + region.Size);
        if (low >= high) continue;
        const size_t count = static_cast<size_t>(high - low);
        const uint32_t physical = region.PhysicalBaseAddress +
                                  static_cast<uint32_t>(low - region.GuestBaseAddress);
        const auto source = memory.SynchronousReadView(static_cast<uint32_t>(low), count);
        if (source.size() != count) return false;
        NativeA32Memory::RangeWatchSuppression materialization(memory);
        if (!ForEachGuestAlias(physical, count, [&](uint32_t alias, size_t) {
                return alias == low || memory.WriteHostBytes(alias, source);
            })) return false;
    }
    return true;
}

} // namespace Sm3dlNativeGame
