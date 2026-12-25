#pragma once

// Reusable title-agnostic code.bin build signature verification, immutable
// segment validation, safe idempotent vtable-slot patching, compare-before-
// write guest word restore, and pre/post LR-sentinel savestate helpers
// for starboard-ctr.
//
// Header-only, C++20, standard library only. Pure ASCII with zero title-
// specific addresses or game knowledge. Guest memory is accessed through any
// caller-supplied memory view (such as StarboardCtr::TitleCheatMemory) or
// word-reader callback.

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <span>
#include <type_traits>

namespace StarboardCtr {

inline constexpr size_t kDefaultBuildSignatureWordCount = 10U;

// ---------------------------------------------------------------------------
// Alignment-safe little-endian byte helpers
// ---------------------------------------------------------------------------

[[nodiscard]] constexpr uint16_t ReadLe16(const uint8_t* src) noexcept {
    return static_cast<uint16_t>(static_cast<uint16_t>(src[0]) |
                                 (static_cast<uint16_t>(src[1]) << 8U));
}

constexpr void WriteLe16(uint8_t* dst, uint16_t value) noexcept {
    dst[0] = static_cast<uint8_t>(value & 0xFFU);
    dst[1] = static_cast<uint8_t>((value >> 8U) & 0xFFU);
}

[[nodiscard]] constexpr uint32_t ReadLe32(const uint8_t* src) noexcept {
    return static_cast<uint32_t>(src[0]) |
           (static_cast<uint32_t>(src[1]) << 8U) |
           (static_cast<uint32_t>(src[2]) << 16U) |
           (static_cast<uint32_t>(src[3]) << 24U);
}

constexpr void WriteLe32(uint8_t* dst, uint32_t value) noexcept {
    dst[0] = static_cast<uint8_t>(value & 0xFFU);
    dst[1] = static_cast<uint8_t>((value >> 8U) & 0xFFU);
    dst[2] = static_cast<uint8_t>((value >> 16U) & 0xFFU);
    dst[3] = static_cast<uint8_t>((value >> 24U) & 0xFFU);
}

// ---------------------------------------------------------------------------
// ExHeader segment map and immutable-address validation
// ---------------------------------------------------------------------------

struct CodeSegmentMap {
    uint32_t TextAddress = 0U;
    uint32_t TextSize = 0U;
    uint32_t RodataAddress = 0U;
    uint32_t RodataSize = 0U;
    uint32_t DataAddress = 0U;
    uint32_t DataSize = 0U;

    [[nodiscard]] static constexpr bool IsAddressInRange(
        uint32_t addr, uint32_t segAddr, uint32_t segSize,
        uint32_t accessSize = 4U, uint32_t alignment = 4U) noexcept {
        if (accessSize == 0U || segSize < accessSize) {
            return false;
        }
        if (alignment > 1U && (addr & (alignment - 1U)) != 0U) {
            return false;
        }
        return addr >= segAddr && (addr - segAddr) <= (segSize - accessSize);
    }

    [[nodiscard]] static constexpr bool SegmentsOverlap(
        uint32_t aAddr, uint32_t aSize, uint32_t bAddr, uint32_t bSize) noexcept {
        if (aSize == 0U || bSize == 0U) {
            return false;
        }
        const uint64_t aEnd = static_cast<uint64_t>(aAddr) + static_cast<uint64_t>(aSize);
        const uint64_t bEnd = static_cast<uint64_t>(bAddr) + static_cast<uint64_t>(bSize);
        return static_cast<uint64_t>(aAddr) < bEnd && static_cast<uint64_t>(bAddr) < aEnd;
    }

    [[nodiscard]] constexpr bool HasValidSegments() const noexcept {
        if (TextSize < 4U) {
            return false;
        }
        if (static_cast<uint64_t>(TextAddress) + TextSize > 0x100000000ULL ||
            static_cast<uint64_t>(RodataAddress) + RodataSize > 0x100000000ULL ||
            static_cast<uint64_t>(DataAddress) + DataSize > 0x100000000ULL) {
            return false;
        }
        if (SegmentsOverlap(TextAddress, TextSize, DataAddress, DataSize) ||
            SegmentsOverlap(RodataAddress, RodataSize, DataAddress, DataSize)) {
            return false;
        }
        return true;
    }

    [[nodiscard]] constexpr bool IsTextAddress(uint32_t addr, uint32_t size = 4U) const noexcept {
        return IsAddressInRange(addr, TextAddress, TextSize, size, size >= 4U ? 4U : 1U);
    }

    [[nodiscard]] constexpr bool IsRodataAddress(uint32_t addr, uint32_t size = 4U) const noexcept {
        return IsAddressInRange(addr, RodataAddress, RodataSize, size, size >= 4U ? 4U : 1U);
    }

    [[nodiscard]] constexpr bool IsImmutableAddress(uint32_t addr, uint32_t size = 4U) const noexcept {
        return (IsTextAddress(addr, size) || IsRodataAddress(addr, size)) &&
               !IsDataAddress(addr, size);
    }

    [[nodiscard]] constexpr bool IsDataAddress(uint32_t addr, uint32_t size = 4U) const noexcept {
        return IsAddressInRange(addr, DataAddress, DataSize, size, size >= 4U ? 4U : 1U);
    }
};

// ---------------------------------------------------------------------------
// Build signature words and compile-time table invariants
// ---------------------------------------------------------------------------

struct SignatureWord {
    uint32_t Address = 0U;
    uint32_t Value = 0U;

    friend constexpr bool operator==(const SignatureWord&, const SignatureWord&) = default;
};

namespace detail {

[[nodiscard]] constexpr uint32_t SignatureWordAddress(const SignatureWord& w) noexcept {
    return w.Address;
}

[[nodiscard]] constexpr uint32_t SignatureWordValue(const SignatureWord& w) noexcept {
    return w.Value;
}

[[nodiscard]] constexpr uint32_t SignatureWordAddress(const std::array<uint32_t, 2>& w) noexcept {
    return w[0];
}

[[nodiscard]] constexpr uint32_t SignatureWordValue(const std::array<uint32_t, 2>& w) noexcept {
    return w[1];
}

template <typename BuildT>
[[nodiscard]] constexpr bool TryExtractSegmentMap(const BuildT& build, CodeSegmentMap& out) noexcept {
    if constexpr (requires { build.Segments; }) {
        out = build.Segments;
        return true;
    } else if constexpr (requires {
                             build.TextAddress;
                             build.TextSize;
                             build.RodataAddress;
                             build.RodataSize;
                         }) {
        out.TextAddress = build.TextAddress;
        out.TextSize = build.TextSize;
        out.RodataAddress = build.RodataAddress;
        out.RodataSize = build.RodataSize;
        if constexpr (requires {
                          build.DataAddress;
                          build.DataSize;
                      }) {
            out.DataAddress = build.DataAddress;
            out.DataSize = build.DataSize;
        }
        return true;
    } else {
        static_cast<void>(build);
        static_cast<void>(out);
        return false;
    }
}

template <typename Reader>
[[nodiscard]] constexpr bool ReadGuestWord32(Reader&& reader, uint32_t addr, uint32_t& out) noexcept {
    if constexpr (requires {
                      { reader.Read32(addr, &out) } -> std::convertible_to<bool>;
                  }) {
        return static_cast<bool>(reader.Read32(addr, &out));
    } else if constexpr (requires {
                             { reader(addr, out) } -> std::convertible_to<bool>;
                         }) {
        return static_cast<bool>(reader(addr, out));
    } else {
        return static_cast<bool>(reader(addr, &out));
    }
}

} // namespace detail

// Verifies that every signature word lies in an immutable, 4-byte-aligned
// .text/.rodata address (never mutable .data/.bss), holds a non-trivial value,
// and has unique (optionally strictly ascending) addresses.
template <typename WordsRange>
[[nodiscard]] constexpr bool AreSignatureWordsImmutable(
    const WordsRange& words, const CodeSegmentMap& segments,
    bool requireAscending = true) noexcept {
    const size_t count = std::size(words);
    if (count == 0U || !segments.HasValidSegments()) {
        return false;
    }
    uint32_t prevAddr = 0U;
    for (size_t i = 0U; i < count; ++i) {
        const uint32_t addr = detail::SignatureWordAddress(words[i]);
        const uint32_t val = detail::SignatureWordValue(words[i]);
        if (!segments.IsImmutableAddress(addr) || val == 0U || val == 0xFFFFFFFFU) {
            return false;
        }
        if (requireAscending) {
            if (i > 0U && addr <= prevAddr) {
                return false;
            }
            prevAddr = addr;
        } else {
            for (size_t j = 0U; j < i; ++j) {
                if (detail::SignatureWordAddress(words[j]) == addr) {
                    return false;
                }
            }
        }
    }
    return true;
}

template <typename WordsA, typename WordsB>
[[nodiscard]] constexpr size_t CountSignatureWordDifferences(
    const WordsA& a, const WordsB& b) noexcept {
    const size_t lenA = std::size(a);
    const size_t lenB = std::size(b);
    const size_t shared = lenA < lenB ? lenA : lenB;
    size_t diffs = lenA > lenB ? (lenA - lenB) : (lenB - lenA);
    for (size_t i = 0U; i < shared; ++i) {
        if (detail::SignatureWordAddress(a[i]) != detail::SignatureWordAddress(b[i]) ||
            detail::SignatureWordValue(a[i]) != detail::SignatureWordValue(b[i])) {
            ++diffs;
        }
    }
    return diffs;
}

template <typename BuildsRange>
[[nodiscard]] constexpr bool AreBuildSignaturesDistinct(
    const BuildsRange& builds, size_t minDiffs = 1U) noexcept {
    const size_t count = std::size(builds);
    if (count == 0U || minDiffs == 0U) {
        return false;
    }
    for (size_t i = 0U; i < count; ++i) {
        for (size_t j = i + 1U; j < count; ++j) {
            if (CountSignatureWordDifferences(builds[i].Words, builds[j].Words) < minDiffs) {
                return false;
            }
        }
    }
    return true;
}

// Compile-time validator for a title's known-build signature table.
// Checks immutable segment membership when the build struct exposes either
// `Segments` (CodeSegmentMap) or `TextAddress/TextSize/RodataAddress/RodataSize`,
// non-trivial word values, distinct/ascending addresses, and pairwise signature
// separation of at least `minDiffs` words across all entries.
template <typename BuildsRange>
[[nodiscard]] constexpr bool ValidateBuildSignatureTable(
    const BuildsRange& builds, size_t minDiffs = 1U,
    bool requireAscending = true) noexcept {
    const size_t count = std::size(builds);
    if (count == 0U) {
        return false;
    }
    for (size_t i = 0U; i < count; ++i) {
        const auto& build = builds[i];
        CodeSegmentMap segments{};
        if (detail::TryExtractSegmentMap(build, segments)) {
            if (!AreSignatureWordsImmutable(build.Words, segments, requireAscending)) {
                return false;
            }
        } else {
            const size_t wordCount = std::size(build.Words);
            if (wordCount == 0U) {
                return false;
            }
            uint32_t prevAddr = 0U;
            for (size_t w = 0U; w < wordCount; ++w) {
                const uint32_t addr = detail::SignatureWordAddress(build.Words[w]);
                const uint32_t val = detail::SignatureWordValue(build.Words[w]);
                if (addr == 0U || (addr & 3U) != 0U || val == 0U || val == 0xFFFFFFFFU) {
                    return false;
                }
                if (requireAscending) {
                    if (w > 0U && addr <= prevAddr) {
                        return false;
                    }
                    prevAddr = addr;
                } else {
                    for (size_t k = 0U; k < w; ++k) {
                        if (detail::SignatureWordAddress(build.Words[k]) == addr) {
                            return false;
                        }
                    }
                }
            }
        }
    }
    return AreBuildSignaturesDistinct(builds, minDiffs);
}

// ---------------------------------------------------------------------------
// Three-way guest code.bin build signature probe & latch
// ---------------------------------------------------------------------------

// Unreadable is kept distinct from Mismatch so callers retry cleanly while
// guest .text/.rodata pages are unmapped or still zeroed during early boot.
enum class SignatureProbeStatus : uint8_t {
    Match = 0U,
    Mismatch = 1U,
    Unreadable = 2U,
};

template <typename BuildT>
struct SignatureProbeOutcome {
    SignatureProbeStatus Status = SignatureProbeStatus::Unreadable;
    const BuildT* Build = nullptr;
};

template <typename Reader, typename BuildsRange>
[[nodiscard]] constexpr auto ProbeBuildSignatures(
    Reader&& reader, const BuildsRange& builds) noexcept
    -> SignatureProbeOutcome<std::remove_cvref_t<decltype(*std::begin(builds))>> {
    using BuildT = std::remove_cvref_t<decltype(*std::begin(builds))>;
    if (std::size(builds) == 0U) {
        return {SignatureProbeStatus::Mismatch, nullptr};
    }

    bool anyUnreadable = false;
    bool anyNonZero = false;
    for (const BuildT& build : builds) {
        if (std::size(build.Words) == 0U) {
            continue;
        }
        bool matched = true;
        for (const auto& word : build.Words) {
            const uint32_t addr = detail::SignatureWordAddress(word);
            const uint32_t expected = detail::SignatureWordValue(word);
            uint32_t actual = 0U;
            if (!detail::ReadGuestWord32(reader, addr, actual)) {
                anyUnreadable = true;
                matched = false;
                break;
            }
            if (actual != 0U) {
                anyNonZero = true;
            }
            if (actual != expected) {
                matched = false;
                if (anyNonZero) {
                    break;
                }
            }
        }
        if (matched) {
            return {SignatureProbeStatus::Match, &build};
        }
    }
    return {(anyUnreadable || !anyNonZero) ? SignatureProbeStatus::Unreadable
                                           : SignatureProbeStatus::Mismatch,
            nullptr};
}

// Stateful build-check latch shared across runtime hook classes.
// Retries automatically while guest code pages are unreadable/zeroed (up to
// `maxUnreadableChecks`, where 0 means retry indefinitely until code maps).
template <typename BuildT>
class BuildSignatureLatch {
  public:
    void Reset() noexcept {
        mBuild = nullptr;
        mChecked = false;
        mUnreadableChecks = 0U;
    }

    [[nodiscard]] bool Checked() const noexcept { return mChecked; }
    [[nodiscard]] bool Matched() const noexcept { return mChecked && mBuild != nullptr; }
    [[nodiscard]] const BuildT* Build() const noexcept { return mBuild; }
    [[nodiscard]] uint32_t UnreadableChecks() const noexcept { return mUnreadableChecks; }

    // False once settled as an unsupported build so the host stops polling.
    [[nodiscard]] bool ShouldUpdate() const noexcept {
        return !mChecked || mBuild != nullptr;
    }

    // Probes guest memory once per frame until settled. Returns true when a
    // verified build is active. Sets *outSettledNow to true on the exact call
    // that transitions Checked() from false to true (for one-shot logging).
    template <typename Reader, typename BuildsRange>
    bool Probe(Reader&& reader, const BuildsRange& builds,
               uint32_t maxUnreadableChecks = 0U,
               bool* outSettledNow = nullptr) noexcept {
        if (outSettledNow != nullptr) {
            *outSettledNow = false;
        }
        if (mChecked) {
            return mBuild != nullptr;
        }
        const auto outcome = ProbeBuildSignatures(reader, builds);
        if (outcome.Status == SignatureProbeStatus::Unreadable) {
            ++mUnreadableChecks;
            if (maxUnreadableChecks == 0U || mUnreadableChecks < maxUnreadableChecks) {
                return false;
            }
            mChecked = true;
            mBuild = nullptr;
            if (outSettledNow != nullptr) {
                *outSettledNow = true;
            }
            return false;
        }
        mChecked = true;
        mBuild = outcome.Build;
        if (outSettledNow != nullptr) {
            *outSettledNow = true;
        }
        return mBuild != nullptr;
    }

  private:
    const BuildT* mBuild = nullptr;
    bool mChecked = false;
    uint32_t mUnreadableChecks = 0U;
};

// ---------------------------------------------------------------------------
// Safe idempotent vtable-slot patching & compare-before-write restore
// ---------------------------------------------------------------------------

// Writes a 32-bit little-endian word using WriteHostBytes when available (so
// read-only guest .rodata vtable pages can be patched safely), falling back
// to Write32 for simplified host test memories.
template <typename Memory>
[[nodiscard]] inline bool WriteGuestU32Host(
    Memory&& memory, uint32_t addr, uint32_t value) noexcept {
    if constexpr (requires {
                      { memory.WriteHostBytes(addr, std::span<const uint8_t>{}) }
                          -> std::convertible_to<bool>;
                  }) {
        std::array<uint8_t, 4U> bytes{};
        WriteLe32(bytes.data(), value);
        return static_cast<bool>(memory.WriteHostBytes(addr, std::span<const uint8_t>(bytes)));
    } else {
        return static_cast<bool>(memory.Write32(addr, value));
    }
}

struct VtableSlotSpec {
    uint32_t SlotAddr = 0U;
    uint32_t OrigPc = 0U;
    uint32_t HookPc = 0U;

    [[nodiscard]] constexpr bool Valid() const noexcept {
        return SlotAddr != 0U && (SlotAddr & 3U) == 0U &&
               OrigPc != 0U && HookPc != 0U && OrigPc != HookPc;
    }
};

enum class VtableSlotState : uint8_t {
    Unpatched = 0U,
    Patched = 1U,
    Mismatch = 2U,
    Unreadable = 3U,
};

template <typename Memory>
[[nodiscard]] inline VtableSlotState ReadVtableSlotState(
    Memory&& memory, const VtableSlotSpec& spec) noexcept {
    if (!spec.Valid()) {
        return VtableSlotState::Mismatch;
    }
    uint32_t current = 0U;
    if (!detail::ReadGuestWord32(memory, spec.SlotAddr, current)) {
        return VtableSlotState::Unreadable;
    }
    if (current == spec.HookPc) {
        return VtableSlotState::Patched;
    }
    if (current == spec.OrigPc) {
        return VtableSlotState::Unpatched;
    }
    return VtableSlotState::Mismatch;
}

// Idempotently patches (wantPatched = true) or reverts (wantPatched = false) a
// single guest vtable slot, verifying both pre-state and post-write readback.
// Never writes if the slot holds an unexpected word (Mismatch) or cannot be
// read (Unreadable). Updates `patchedFlag` to reflect verified state.
template <typename Memory>
inline VtableSlotState SyncVtableSlot(
    Memory&& memory, const VtableSlotSpec& spec, bool wantPatched,
    bool& patchedFlag, uint64_t* patchWrites = nullptr) noexcept {
    const VtableSlotState before = ReadVtableSlotState(memory, spec);
    if (before == VtableSlotState::Unreadable || before == VtableSlotState::Mismatch) {
        patchedFlag = false;
        return before;
    }
    const VtableSlotState desired =
        wantPatched ? VtableSlotState::Patched : VtableSlotState::Unpatched;
    if (before == desired) {
        patchedFlag = wantPatched;
        return desired;
    }
    const uint32_t targetWord = wantPatched ? spec.HookPc : spec.OrigPc;
    if (!WriteGuestU32Host(memory, spec.SlotAddr, targetWord)) {
        patchedFlag = (before == VtableSlotState::Patched);
        return VtableSlotState::Unreadable;
    }
    const VtableSlotState after = ReadVtableSlotState(memory, spec);
    patchedFlag = (after == VtableSlotState::Patched);
    if (after == desired && patchWrites != nullptr) {
        ++(*patchWrites);
    }
    return after;
}

template <typename Memory>
inline VtableSlotState PatchVtableSlot(
    Memory&& memory, const VtableSlotSpec& spec,
    bool& patchedFlag, uint64_t* patchWrites = nullptr) noexcept {
    return SyncVtableSlot(memory, spec, true, patchedFlag, patchWrites);
}

template <typename Memory>
inline VtableSlotState RevertVtableSlot(
    Memory&& memory, const VtableSlotSpec& spec,
    bool& patchedFlag, uint64_t* patchWrites = nullptr) noexcept {
    return SyncVtableSlot(memory, spec, false, patchedFlag, patchWrites);
}

// Compare-before-write restore of a temporarily modified guest 32-bit
// word: only writes `originalValue` back if `addr` is mapped, readable, and
// still holds `expectedValue` (never clobbering an in-call guest mutation or
// freed/reused allocation).
template <typename Memory>
[[nodiscard]] inline bool RestoreGuestWordIfUnchanged(
    Memory&& memory, uint32_t addr, uint32_t expectedValue, uint32_t originalValue,
    uint32_t* skippedWrites = nullptr) noexcept {
    if (addr == 0U || (addr & 3U) != 0U) {
        if (skippedWrites != nullptr) {
            ++(*skippedWrites);
        }
        return false;
    }
    if constexpr (requires {
                      { memory.IsMapped(addr, size_t{4U}) } -> std::convertible_to<bool>;
                  }) {
        if (!memory.IsMapped(addr, size_t{4U})) {
            if (skippedWrites != nullptr) {
                ++(*skippedWrites);
            }
            return false;
        }
    }
    uint32_t current = 0U;
    if (!detail::ReadGuestWord32(memory, addr, current) || current != expectedValue) {
        if (skippedWrites != nullptr) {
            ++(*skippedWrites);
        }
        return false;
    }
    if (!memory.Write32(addr, originalValue)) {
        if (skippedWrites != nullptr) {
            ++(*skippedWrites);
        }
        return false;
    }
    return true;
}

// Reusable 40-byte little-endian savestate codec for pre/post LR-sentinel
// hooks that temporarily modify two 32-bit fields on a guest object across a
// hooked function call and must survive mid-call savestate save/load cleanly.
struct ScopedTwoWordHookState {
    static constexpr size_t kSerializedSize = 40U;

    bool Active = false;
    uint32_t TargetPtr = 0U;
    uint32_t OrigWord0 = 0U;
    uint32_t OrigWord1 = 0U;
    uint32_t PatchedWord0 = 0U;
    uint32_t PatchedWord1 = 0U;
    uint32_t OrigLr = 0U;
    uint32_t EntrySp = 0U;

    [[nodiscard]] size_t Serialize(uint32_t magic, uint32_t version,
                                   uint8_t* out, size_t capacity) const noexcept {
        if (!Active || out == nullptr || capacity < kSerializedSize) {
            return 0U;
        }
        const std::array<uint32_t, 10U> words{
            magic,
            version,
            1U,
            TargetPtr,
            OrigWord0,
            OrigWord1,
            PatchedWord0,
            PatchedWord1,
            OrigLr,
            EntrySp,
        };
        for (size_t i = 0U; i < words.size(); ++i) {
            WriteLe32(out + i * 4U, words[i]);
        }
        return kSerializedSize;
    }

    [[nodiscard]] bool Deserialize(uint32_t expectedMagic, uint32_t expectedVersion,
                                   const uint8_t* data, size_t size) noexcept {
        *this = {};
        if (data == nullptr || size != kSerializedSize) {
            return false;
        }
        const uint32_t magic = ReadLe32(data + 0U);
        const uint32_t version = ReadLe32(data + 4U);
        const uint32_t active = ReadLe32(data + 8U);
        if (magic != expectedMagic || version != expectedVersion || active != 1U) {
            return false;
        }
        Active = true;
        TargetPtr = ReadLe32(data + 12U);
        OrigWord0 = ReadLe32(data + 16U);
        OrigWord1 = ReadLe32(data + 20U);
        PatchedWord0 = ReadLe32(data + 24U);
        PatchedWord1 = ReadLe32(data + 28U);
        OrigLr = ReadLe32(data + 32U);
        EntrySp = ReadLe32(data + 36U);
        return true;
    }
};

} // namespace StarboardCtr
