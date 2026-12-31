#pragma once

// Precompiled deko3d shaders (DKSH, from devkitPro's uam) packed in one file,
// sdmc:/switch/sm3dl/shadercache/deko3d.pack, made offline by
// tools/sm3dl/deko3d_shader_pack.py. Each entry is one shader stage, keyed
// by ShaderTextKey of the GLSL text the backend compiles (the OpenGL 4.3
// translation of the PICA program, the same text the GL backend gives Mesa).
// Pure code: tested on the host (sm3dl_deko3d_backend_tests).
//
// Layout (little endian):
//   header  { u32 magic "DKP1"; u32 version (1); u32 count; u32 reserved }
//   entries { u64 key; u32 offset; u32 size; u32 stage; u32 reserved } x count,
//           sorted by key, unique
//   blobs   DKSH files at their offsets (from the start of the file)

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace Fast::Deko3d {

enum class ShaderStage : uint32_t {
    Vertex = 0,
    Fragment = 1,
};

// True when this build compiles missing shaders on the console (UAM linked,
// SM3DL_HAVE_UAM) and config/shader_compile does not turn it off; defined
// in gfx_deko3d_shaders.cpp. A shader mode without its pack still draws then.
bool ShaderCompilerOnConsole() noexcept;

// Pinned UAM compiler identity (16 hex chars) on Switch builds with
// SM3DL_HAVE_UAM, or "" otherwise.
[[nodiscard]] const char* ShaderCompilerIdentity() noexcept;

// Compiles one GLSL 4.3 shader stage to a DKSH binary via the linked Switch
// UAM compiler. Serialized internally via a process-wide UAM mutex (never
// acquired by the Deko3D render or game threads); callers must still run on a
// thread with at least a 4 MiB stack. Returns false if UAM is unavailable or
// compilation fails.
[[nodiscard]] bool CompileGlslStageToDksh(ShaderStage stage, std::string_view glsl,
                                          std::vector<uint8_t>& outDksh);

namespace detail {
inline std::atomic<bool>& ActiveFragmentFastMathV8Flag() noexcept {
    static std::atomic<bool> flag{true};
    return flag;
}
inline std::atomic<bool>& ActiveFragmentFastMathV9Flag() noexcept {
    static std::atomic<bool> flag{true};
    return flag;
}
inline std::atomic<bool>& ActiveFragmentFastMathV10Flag() noexcept {
    static std::atomic<bool> flag{true};
    return flag;
}
inline std::atomic<bool>& ActiveFragmentFastMathV11Flag() noexcept {
    static std::atomic<bool> flag{true};
    return flag;
}
} // namespace detail

inline void SetActiveFragmentFastMathV8(bool enabled) noexcept {
    detail::ActiveFragmentFastMathV8Flag().store(enabled, std::memory_order_release);
}

[[nodiscard]] inline bool ActiveFragmentFastMathV8() noexcept {
    return detail::ActiveFragmentFastMathV8Flag().load(std::memory_order_acquire);
}

inline void SetActiveFragmentFastMathV9(bool enabled) noexcept {
    detail::ActiveFragmentFastMathV9Flag().store(enabled, std::memory_order_release);
}

[[nodiscard]] inline bool ActiveFragmentFastMathV9() noexcept {
    return detail::ActiveFragmentFastMathV9Flag().load(std::memory_order_acquire);
}

inline void SetActiveFragmentFastMathV10(bool enabled) noexcept {
    detail::ActiveFragmentFastMathV10Flag().store(enabled, std::memory_order_release);
}

[[nodiscard]] inline bool ActiveFragmentFastMathV10() noexcept {
    return detail::ActiveFragmentFastMathV10Flag().load(std::memory_order_acquire);
}

inline void SetActiveFragmentFastMathV11(bool enabled) noexcept {
    detail::ActiveFragmentFastMathV11Flag().store(enabled, std::memory_order_release);
}

[[nodiscard]] inline bool ActiveFragmentFastMathV11() noexcept {
    return detail::ActiveFragmentFastMathV11Flag().load(std::memory_order_acquire);
}

#if defined(__SWITCH__)
// Non-blocking background UAM compilation helper: yields immediately with
// outBusy=true if a live gameplay shader compile is queued or in progress so
// background v8 upgrades never contend with live shader compiles or rendering.
[[nodiscard]] bool TryCompileGlslStageToDkshBackground(ShaderStage stage, std::string_view glsl,
                                                       std::vector<uint8_t>& outDksh,
                                                       bool& outBusy);

// Lock-free check: true while Deko3D's ShaderStore::CompileWorker has a live
// gameplay shader compile active or queued.
[[nodiscard]] bool IsLiveShaderCompileBusy() noexcept;

// Lock-free warm lookup against the immutable boot snapshot of
// shadercache/shader_state_map.v1.cache + deko3d[-fast].pack + compiled cache.
// Returns true ONLY when the mapped DkshKey is already ready on disk/pack.
[[nodiscard]] bool LookupWarmShaderState(ShaderStage stage, uint64_t stateKey, uint16_t dialectFlags,
                                         uint64_t& dkshKeyOut, uint32_t& usedUniformBytesOut,
                                         uint8_t& stageFlagsOut) noexcept;

// Thread-safe readiness and compile-failure checks against the active ShaderStore.
[[nodiscard]] bool HasReadyShaderKey(ShaderStage stage, uint64_t dkshKey) noexcept;
[[nodiscard]] bool IsShaderKeyCompileFailed(uint64_t dkshKey) noexcept;

// Queries readiness of a canonical vertex shader variant (pack, compiled cache,
// or runtime-loaded) and, if not ready and not previously failed, queues an
// asynchronous background UAM compile without blocking the caller.
enum class OptionalVertexStageStatus : uint8_t {
    Ready = 0U,
    Pending = 1U,
    Failed = 2U,
    Unavailable = 3U,
};

[[nodiscard]] OptionalVertexStageStatus ProbeOrQueueOptionalVertexStage(
    std::string_view canonicalGlsl, uint64_t stateKey, uint16_t dialectFlags,
    uint64_t& dkshKeyOut, uint32_t& usedUniformBytesOut) noexcept;
#else
[[nodiscard]] inline bool TryCompileGlslStageToDkshBackground(ShaderStage, std::string_view,
                                                              std::vector<uint8_t>& outDksh,
                                                              bool& outBusy) {
    outDksh.clear();
    outBusy = false;
    return false;
}

[[nodiscard]] inline bool IsLiveShaderCompileBusy() noexcept {
    return false;
}

enum class OptionalVertexStageStatus : uint8_t {
    Ready = 0U,
    Pending = 1U,
    Failed = 2U,
    Unavailable = 3U,
};

// Host unit-test seam for warm-pack readiness, compile-failure negative cache,
// and prepass family pairing tests without requiring Switch libnx/UAM.
struct HostWarmShaderTestHooks {
    bool (*LookupWarmState)(ShaderStage stage, uint64_t stateKey, uint16_t dialectFlags,
                            uint64_t& dkshKeyOut, uint32_t& usedUniformBytesOut,
                            uint8_t& stageFlagsOut) = nullptr;
    bool (*HasReadyKey)(ShaderStage stage, uint64_t dkshKey) = nullptr;
    bool (*IsCompileFailed)(uint64_t dkshKey) = nullptr;
    OptionalVertexStageStatus (*ProbeOrQueue)(std::string_view canonicalGlsl, uint64_t stateKey,
                                              uint16_t dialectFlags, uint64_t& dkshKeyOut,
                                              uint32_t& usedUniformBytesOut) = nullptr;
};

inline HostWarmShaderTestHooks& HostWarmShaderTestHookSlot() noexcept {
    static HostWarmShaderTestHooks hooks{};
    return hooks;
}

[[nodiscard]] inline bool LookupWarmShaderState(ShaderStage stage, uint64_t stateKey, uint16_t dialectFlags,
                                                uint64_t& dkshKeyOut, uint32_t& usedUniformBytesOut,
                                                uint8_t& stageFlagsOut) noexcept {
    if (auto* fn = HostWarmShaderTestHookSlot().LookupWarmState) {
        return fn(stage, stateKey, dialectFlags, dkshKeyOut, usedUniformBytesOut, stageFlagsOut);
    }
    return false;
}

[[nodiscard]] inline bool HasReadyShaderKey(ShaderStage stage, uint64_t dkshKey) noexcept {
    if (auto* fn = HostWarmShaderTestHookSlot().HasReadyKey) {
        return fn(stage, dkshKey);
    }
    return false;
}

[[nodiscard]] inline bool IsShaderKeyCompileFailed(uint64_t dkshKey) noexcept {
    if (auto* fn = HostWarmShaderTestHookSlot().IsCompileFailed) {
        return fn(dkshKey);
    }
    return false;
}

[[nodiscard]] inline OptionalVertexStageStatus ProbeOrQueueOptionalVertexStage(
    std::string_view canonicalGlsl, uint64_t stateKey, uint16_t dialectFlags,
    uint64_t& dkshKeyOut, uint32_t& usedUniformBytesOut) noexcept {
    if (auto* fn = HostWarmShaderTestHookSlot().ProbeOrQueue) {
        return fn(canonicalGlsl, stateKey, dialectFlags, dkshKeyOut, usedUniformBytesOut);
    }
    return OptionalVertexStageStatus::Unavailable;
}
#endif

// FNV-1a 64 over the stage byte and the text (the pack tool computes the same).
inline uint64_t ShaderTextKey(ShaderStage stage, std::string_view text) {
    uint64_t hash = 1469598103934665603ULL;
    hash ^= static_cast<uint8_t>(stage);
    hash *= 1099511628211ULL;
    for (const unsigned char byte : text) {
        hash ^= byte;
        hash *= 1099511628211ULL;
    }
    return hash;
}

constexpr uint32_t kShaderPackMagic = 0x31504B44U; // "DKP1"
constexpr uint32_t kShaderPackVersion = 1U;
constexpr uint32_t kDkshMagic = 0x48534B44U;       // "DKSH"

// Per-warp scratch (local memory) the queue gives every shader
// (DkQueueMaker::perWarpScratchMemorySize, a multiple of 0x200): two
// lighting fragment shaders of the pack need 4096 bytes (105 GPRs, spills),
// above deko3d's default 2048. (Area-transition crashes in p6g were caused by
// command memory exhaustion, kCommandGuardBytes.) The first console run
// (2026-11-28) refused four general-purpose fragment stages that need
// 10,240 bytes and skipped their 286 draws, so the queue now gives 16 KiB.
constexpr uint32_t kPerWarpScratchBytes = 16U << 10;

// Whether a DKSH's sections lie inside the blob (DkshHeader: magic,
// header_sz, control_sz, code_sz, programs_off, num_programs; the control
// section, with the program headers, comes first and the code follows it).
// A file cut short (the card full, or the program closed while writing)
// would otherwise be copied into code memory as it is and the GPU would run
// whatever followed it there.
[[nodiscard]] inline bool DkshLayoutValid(std::span<const uint8_t> dksh) {
    constexpr uint32_t kHeaderBytes = 24U;
    constexpr uint32_t kProgramHeaderMinBytes = 24U; // up to per_warp_scratch_sz
    constexpr uint32_t kMaxPrograms = 16U;
    if (dksh.size() < kHeaderBytes) {
        return false;
    }
    uint32_t header[6]{};
    std::memcpy(header, dksh.data(), sizeof(header));
    const uint64_t headerBytes = header[1];
    const uint64_t controlBytes = header[2];
    const uint64_t codeBytes = header[3];
    const uint64_t programsOffset = header[4];
    const uint64_t programs = header[5];
    return header[0] == kDkshMagic && headerBytes >= kHeaderBytes && headerBytes <= controlBytes &&
           codeBytes != 0U && controlBytes + codeBytes <= dksh.size() && programs != 0U &&
           programs <= kMaxPrograms && programsOffset >= headerBytes &&
           programsOffset + kProgramHeaderMinBytes <= controlBytes;
}

// The per-warp scratch a DKSH's first program needs (its DkshProgramHeader:
// type, entrypoint, num_gprs, constbuf1_off, constbuf1_sz,
// per_warp_scratch_sz), or nothing if the blob is malformed (DkshLayoutValid).
[[nodiscard]] inline std::optional<uint32_t> DkshPerWarpScratchBytes(std::span<const uint8_t> dksh) {
    if (!DkshLayoutValid(dksh)) {
        return std::nullopt;
    }
    uint32_t programsOffset = 0;
    uint32_t scratch = 0;
    std::memcpy(&programsOffset, dksh.data() + 16U, sizeof(programsOffset));
    std::memcpy(&scratch, dksh.data() + programsOffset + 20U, sizeof(scratch));
    return scratch;
}

// The stage (Vertex=0, Fragment=1) encoded in a DKSH's first program header,
// or nothing if malformed or an unsupported stage.
[[nodiscard]] inline std::optional<ShaderStage> DkshProgramStage(std::span<const uint8_t> dksh) noexcept {
    if (!DkshLayoutValid(dksh)) {
        return std::nullopt;
    }
    uint32_t programsOffset = 0U;
    uint32_t programType = 0xFFFFFFFFU;
    std::memcpy(&programsOffset, dksh.data() + 16U, sizeof(programsOffset));
    std::memcpy(&programType, dksh.data() + programsOffset, sizeof(programType));
    if (programType == 0U) {
        return ShaderStage::Vertex;
    }
    if (programType == 1U) {
        return ShaderStage::Fragment;
    }
    return std::nullopt;
}

// Parses a loose compiled stage filename ("<16 lowercase/uppercase hex>.dksh")
// into its 64-bit shader key without locale or errno overhead.
[[nodiscard]] inline bool ParseCompiledStageFileKey(std::string_view fileName, uint64_t& outKey) noexcept {
    outKey = 0U;
    if (fileName.size() != 21U || fileName.substr(16U) != ".dksh") {
        return false;
    }
    uint64_t key = 0U;
    for (size_t i = 0U; i < 16U; ++i) {
        const char c = fileName[i];
        uint64_t nibble = 0U;
        if (c >= '0' && c <= '9') {
            nibble = static_cast<uint64_t>(c - '0');
        } else if (c >= 'a' && c <= 'f') {
            nibble = static_cast<uint64_t>(10 + (c - 'a'));
        } else if (c >= 'A' && c <= 'F') {
            nibble = static_cast<uint64_t>(10 + (c - 'A'));
        } else {
            return false;
        }
        key = (key << 4U) | nibble;
    }
    outKey = key;
    return true;
}

struct ShaderPackEntry {
    uint64_t Key = 0;
    uint32_t Offset = 0;
    uint32_t Size = 0;
    uint32_t Stage = 0;
    uint32_t Reserved = 0;
};
static_assert(sizeof(ShaderPackEntry) == 24);

class ShaderPackIndex {
  public:
    // Takes the whole file. False (with a reason) on any inconsistency; the
    // index is then empty.
    bool Parse(std::vector<uint8_t> bytes, std::string* error) {
        mBytes.clear();
        mEntries.clear();
        const auto fail = [&](const char* why) {
            if (error != nullptr) {
                *error = why;
            }
            mBytes.clear();
            mEntries.clear();
            return false;
        };
        uint32_t header[4]{};
        if (bytes.size() < sizeof(header)) {
            return fail("pack shorter than its header");
        }
        std::memcpy(header, bytes.data(), sizeof(header));
        if (header[0] != kShaderPackMagic) {
            return fail("not a DKP1 pack");
        }
        if (header[1] != kShaderPackVersion) {
            return fail("unsupported pack version");
        }
        const uint64_t count = header[2];
        const uint64_t tableEnd = sizeof(header) + count * sizeof(ShaderPackEntry);
        if (tableEnd > bytes.size()) {
            return fail("entry table past the end of the pack");
        }
        mEntries.resize(static_cast<size_t>(count));
        if (count != 0U) {
            std::memcpy(mEntries.data(), bytes.data() + sizeof(header), static_cast<size_t>(count) * sizeof(ShaderPackEntry));
        }
        for (size_t index = 0; index < mEntries.size(); ++index) {
            const ShaderPackEntry& entry = mEntries[index];
            if (index != 0U && mEntries[index - 1U].Key >= entry.Key) {
                return fail("entries not sorted by unique key");
            }
            if (entry.Stage > static_cast<uint32_t>(ShaderStage::Fragment)) {
                return fail("entry with an unknown stage");
            }
            if (entry.Offset < tableEnd || static_cast<uint64_t>(entry.Offset) + entry.Size > bytes.size() ||
                entry.Size < 4U) {
                return fail("entry blob outside the pack");
            }
            uint32_t magic = 0;
            std::memcpy(&magic, bytes.data() + entry.Offset, sizeof(magic));
            if (magic != kDkshMagic) {
                return fail("entry blob is not DKSH");
            }
        }
        mBytes = std::move(bytes);
        return true;
    }

    // The DKSH of a key (and its stage), or an empty span.
    [[nodiscard]] std::span<const uint8_t> Find(uint64_t key, ShaderStage* stage = nullptr) const {
        const auto found = std::lower_bound(mEntries.begin(), mEntries.end(), key,
                                            [](const ShaderPackEntry& entry, uint64_t value) {
                                                return entry.Key < value;
                                            });
        if (found == mEntries.end() || found->Key != key) {
            return {};
        }
        if (stage != nullptr) {
            *stage = static_cast<ShaderStage>(found->Stage);
        }
        return {mBytes.data() + found->Offset, found->Size};
    }

    [[nodiscard]] size_t Count() const noexcept {
        return mEntries.size();
    }

    [[nodiscard]] size_t ByteSize() const noexcept {
        return mBytes.size();
    }

    [[nodiscard]] const std::vector<ShaderPackEntry>& Entries() const noexcept {
        return mEntries;
    }

    [[nodiscard]] std::span<const uint8_t> BlobAt(size_t index) const noexcept {
        if (index >= mEntries.size()) {
            return {};
        }
        const ShaderPackEntry& entry = mEntries[index];
        return {mBytes.data() + entry.Offset, entry.Size};
    }

    void Clear() noexcept {
        mBytes.clear();
        mEntries.clear();
    }

  private:
    std::vector<uint8_t> mBytes;
    std::vector<ShaderPackEntry> mEntries;
};

// Companion DKP1 pack storing console-compiled stages (shadercache/deko3d-compiled.pack)
// so previously compiled stages load sequentially into RAM at boot (< 5 ms) instead
// of incurring synchronous per-file microSD stalls before background preload finishes.
inline constexpr size_t kCompiledShaderPackMaxBytes = 24U << 20;
inline constexpr size_t kCompiledShaderPackMaxCompactPerShutdown = 512U;

struct CompiledPackLooseBlob {
    uint64_t Key = 0U;
    std::vector<uint8_t> Dksh;
};

struct CompiledPackBuildStats {
    size_t KeptFromExisting = 0U;
    size_t AddedFromLoose = 0U;
    size_t SkippedInBasePack = 0U;
    size_t SkippedDuplicate = 0U;
    size_t SkippedInvalid = 0U;
    size_t SkippedBudget = 0U;
    size_t TotalEntries = 0U;
    size_t TotalBytes = 0U;
};

// Merges valid entries from `existingCompiledPack` and `looseBlobs` (excluding
// keys already covered by `basePack`, deduplicating by key, validating DKSH
// layout / stage / scratch <= kPerWarpScratchBytes, and capping total serialized
// size at `maxBytes`) into a sorted DKP1 binary buffer `outPackBytes`.
// `outCompactedLooseKeys` receives ONLY loose keys confirmed present in the
// resulting pack (either newly added or already retained from `existingCompiledPack`)
// so callers never unlink a loose file that was rejected or over budget.
[[nodiscard]] inline bool BuildCompiledShaderPackBytes(
    const ShaderPackIndex& basePack,
    const ShaderPackIndex& existingCompiledPack,
    const std::vector<CompiledPackLooseBlob>& looseBlobs,
    std::vector<uint8_t>& outPackBytes,
    std::vector<uint64_t>* outCompactedLooseKeys = nullptr,
    CompiledPackBuildStats* outStats = nullptr,
    size_t maxBytes = kCompiledShaderPackMaxBytes) {
    outPackBytes.clear();
    if (outCompactedLooseKeys != nullptr) {
        outCompactedLooseKeys->clear();
    }
    CompiledPackBuildStats stats{};

    constexpr size_t kHeaderBytes = 16U;
    constexpr size_t kEntryBytes = sizeof(ShaderPackEntry);
    if (maxBytes < kHeaderBytes + kEntryBytes) {
        if (outStats != nullptr) {
            *outStats = stats;
        }
        return false;
    }

    struct SelectedBlob {
        uint64_t Key = 0U;
        ShaderStage Stage = ShaderStage::Vertex;
        std::span<const uint8_t> Data;
    };

    std::vector<SelectedBlob> selected;
    selected.reserve(existingCompiledPack.Count() + looseBlobs.size());
    std::unordered_map<uint64_t, ShaderStage> selectedKeys;
    selectedKeys.reserve(existingCompiledPack.Count() + looseBlobs.size());

    size_t totalBytes = kHeaderBytes;
    const auto canFit = [&](size_t blobSize) noexcept -> bool {
        if (blobSize == 0U || blobSize > UINT32_MAX) {
            return false;
        }
        const size_t needed = kEntryBytes + blobSize;
        return needed <= maxBytes && totalBytes <= maxBytes - needed;
    };

    // 1. Retain valid existing compiled-pack entries not already in basePack.
    const auto& existingEntries = existingCompiledPack.Entries();
    for (size_t i = 0U; i < existingEntries.size(); ++i) {
        const ShaderPackEntry& entry = existingEntries[i];
        if (!basePack.Find(entry.Key).empty()) {
            ++stats.SkippedInBasePack;
            continue;
        }
        const std::span<const uint8_t> blob = existingCompiledPack.BlobAt(i);
        const auto stage = DkshProgramStage(blob);
        const auto scratch = DkshPerWarpScratchBytes(blob);
        if (!stage.has_value() || static_cast<uint32_t>(*stage) != entry.Stage ||
            !scratch.has_value() || *scratch > kPerWarpScratchBytes) {
            ++stats.SkippedInvalid;
            continue;
        }
        if (selectedKeys.find(entry.Key) != selectedKeys.end()) {
            ++stats.SkippedDuplicate;
            continue;
        }
        if (!canFit(blob.size())) {
            ++stats.SkippedBudget;
            continue;
        }
        selectedKeys.emplace(entry.Key, *stage);
        selected.push_back(SelectedBlob{entry.Key, *stage, blob});
        totalBytes += kEntryBytes + blob.size();
        ++stats.KeptFromExisting;
    }

    // 2. Append valid loose compiled/*.dksh blobs not already in basePack.
    for (const CompiledPackLooseBlob& item : looseBlobs) {
        if (!basePack.Find(item.Key).empty()) {
            ++stats.SkippedInBasePack;
            continue;
        }
        const std::span<const uint8_t> blob(item.Dksh.data(), item.Dksh.size());
        const auto stage = DkshProgramStage(blob);
        const auto scratch = DkshPerWarpScratchBytes(blob);
        if (!stage.has_value() || !scratch.has_value() || *scratch > kPerWarpScratchBytes) {
            ++stats.SkippedInvalid;
            continue;
        }
        const auto existingIt = selectedKeys.find(item.Key);
        if (existingIt != selectedKeys.end()) {
            ++stats.SkippedDuplicate;
            if (existingIt->second == *stage && outCompactedLooseKeys != nullptr) {
                outCompactedLooseKeys->push_back(item.Key);
            }
            continue;
        }
        if (!canFit(blob.size())) {
            ++stats.SkippedBudget;
            continue;
        }
        selectedKeys.emplace(item.Key, *stage);
        selected.push_back(SelectedBlob{item.Key, *stage, blob});
        totalBytes += kEntryBytes + blob.size();
        ++stats.AddedFromLoose;
        if (outCompactedLooseKeys != nullptr) {
            outCompactedLooseKeys->push_back(item.Key);
        }
    }

    if (selected.empty()) {
        if (outStats != nullptr) {
            *outStats = stats;
        }
        return true;
    }

    std::sort(selected.begin(), selected.end(),
              [](const SelectedBlob& a, const SelectedBlob& b) noexcept { return a.Key < b.Key; });

    const size_t tableEnd = kHeaderBytes + selected.size() * kEntryBytes;
    if (totalBytes > UINT32_MAX || tableEnd > totalBytes) {
        if (outStats != nullptr) {
            *outStats = stats;
        }
        return false;
    }

    outPackBytes.resize(totalBytes);
    const uint32_t header[4] = {
        kShaderPackMagic,
        kShaderPackVersion,
        static_cast<uint32_t>(selected.size()),
        0U,
    };
    std::memcpy(outPackBytes.data(), header, sizeof(header));

    size_t blobOffset = tableEnd;
    for (size_t i = 0U; i < selected.size(); ++i) {
        const SelectedBlob& item = selected[i];
        ShaderPackEntry diskEntry{};
        diskEntry.Key = item.Key;
        diskEntry.Offset = static_cast<uint32_t>(blobOffset);
        diskEntry.Size = static_cast<uint32_t>(item.Data.size());
        diskEntry.Stage = static_cast<uint32_t>(item.Stage);
        diskEntry.Reserved = 0U;
        std::memcpy(outPackBytes.data() + kHeaderBytes + i * kEntryBytes, &diskEntry, sizeof(diskEntry));
        std::memcpy(outPackBytes.data() + blobOffset, item.Data.data(), item.Data.size());
        blobOffset += item.Data.size();
    }

    stats.TotalEntries = selected.size();
    stats.TotalBytes = outPackBytes.size();
    if (outStats != nullptr) {
        *outStats = stats;
    }
    return true;
}

// Persistent mapping from canonical PICA shader identity (stage, hash, length)
// to translated GLSL 4.3 DKSH key + trimmed uniform byte size. On warm Switch
// launches this bypasses TranslatePicaShaderToOpenGl43 + ShaderTextKey +
// PicaGlUniformTrim::*UsedBytes on every already-packed/cached stage
// (~8 us vs ~230 us per stage, eliminating File Select and area-transition
// prog_ms spikes).
constexpr uint32_t kStageMetaCacheMagic = 0x314D5344U; // "DSM1"
constexpr uint32_t kStageMetaCacheVersion = 1U;

struct StageMetaCacheKey {
    uint64_t CanonicalHash = 0U;
    uint32_t CanonicalLength = 0U;
    uint32_t Stage = 0U;

    bool operator==(const StageMetaCacheKey&) const = default;
};

struct StageMetaCacheKeyHash {
    size_t operator()(const StageMetaCacheKey& k) const noexcept {
        uint64_t v = k.CanonicalHash ^ (static_cast<uint64_t>(k.CanonicalLength) << 1U) ^
                     (static_cast<uint64_t>(k.Stage) << 63U);
        v *= 0x9E3779B97F4A7C15ULL;
        return static_cast<size_t>(v ^ (v >> 32U));
    }
};

struct StageMetaCacheValue {
    uint64_t DkshKey = 0U;
    uint32_t UsedUniformBytes = 0U;
    uint32_t Reserved = 0U;
};

struct StageMetaCacheDiskEntry {
    uint64_t CanonicalHash = 0U;
    uint32_t CanonicalLength = 0U;
    uint32_t Stage = 0U;
    uint64_t DkshKey = 0U;
    uint32_t UsedUniformBytes = 0U;
    uint32_t Reserved = 0U;
};
static_assert(sizeof(StageMetaCacheDiskEntry) == 32U);

struct StageMetaCacheHeader {
    uint32_t Magic = kStageMetaCacheMagic;
    uint32_t Version = kStageMetaCacheVersion;
    uint32_t FastMode = 0U;
    uint32_t PackCount = 0U;
    uint32_t EntryCount = 0U;
    uint32_t Reserved = 0U;
    uint64_t PayloadFnv1a64 = 0U;
};
static_assert(sizeof(StageMetaCacheHeader) == 32U);

class StageMetaCache {
  public:
    static constexpr size_t kMaxEntries = 32768U;

    static uint64_t HashPayload(std::span<const uint8_t> bytes) noexcept {
        uint64_t h = 1469598103934665603ULL;
        for (const uint8_t b : bytes) {
            h ^= b;
            h *= 1099511628211ULL;
        }
        return h;
    }

    void Clear() noexcept { mEntries.clear(); }
    [[nodiscard]] size_t Count() const noexcept { return mEntries.size(); }

    template <typename Fn>
    void ForEachStageKey(Fn&& fn) const {
        for (const auto& [k, v] : mEntries) {
            fn(static_cast<ShaderStage>(k.Stage), v.DkshKey);
        }
    }

    [[nodiscard]] bool Find(ShaderStage stage, uint64_t canonicalHash, uint32_t canonicalLength, uint64_t& dkshKeyOut,
                            size_t& usedUniformBytesOut) const noexcept {
        if (canonicalHash == 0U || canonicalLength == 0U) {
            return false;
        }
        const StageMetaCacheKey key{canonicalHash, canonicalLength, static_cast<uint32_t>(stage)};
        const auto it = mEntries.find(key);
        if (it == mEntries.end()) {
            return false;
        }
        dkshKeyOut = it->second.DkshKey;
        usedUniformBytesOut = it->second.UsedUniformBytes;
        return true;
    }

    bool Insert(ShaderStage stage, uint64_t canonicalHash, uint32_t canonicalLength, uint64_t dkshKey,
                size_t usedUniformBytes) {
        if (canonicalHash == 0U || canonicalLength == 0U || dkshKey == 0U ||
            usedUniformBytes > UINT32_MAX) {
            return false;
        }
        const StageMetaCacheKey key{canonicalHash, canonicalLength, static_cast<uint32_t>(stage)};
        const uint32_t usedU32 = static_cast<uint32_t>(usedUniformBytes);
        if (const auto it = mEntries.find(key); it != mEntries.end()) {
            if (it->second.DkshKey == dkshKey && it->second.UsedUniformBytes == usedU32) {
                return false;
            }
            it->second = {dkshKey, usedU32, 0U};
            return true;
        }
        if (mEntries.size() >= kMaxEntries) {
            return false;
        }
        mEntries.emplace(key, StageMetaCacheValue{dkshKey, usedU32, 0U});
        return true;
    }

    [[nodiscard]] std::vector<uint8_t> Serialize(bool fastMode, uint32_t packCount) const {
        std::vector<StageMetaCacheDiskEntry> rows;
        rows.reserve(mEntries.size());
        for (const auto& [k, v] : mEntries) {
            rows.push_back({k.CanonicalHash, k.CanonicalLength, k.Stage, v.DkshKey, v.UsedUniformBytes, 0U});
        }
        std::sort(rows.begin(), rows.end(), [](const StageMetaCacheDiskEntry& a, const StageMetaCacheDiskEntry& b) {
            if (a.Stage != b.Stage) return a.Stage < b.Stage;
            if (a.CanonicalHash != b.CanonicalHash) return a.CanonicalHash < b.CanonicalHash;
            return a.CanonicalLength < b.CanonicalLength;
        });
        const size_t payloadBytes = rows.size() * sizeof(StageMetaCacheDiskEntry);
        std::vector<uint8_t> out(sizeof(StageMetaCacheHeader) + payloadBytes);
        if (payloadBytes != 0U) {
            std::memcpy(out.data() + sizeof(StageMetaCacheHeader), rows.data(), payloadBytes);
        }
        StageMetaCacheHeader hdr{};
        hdr.Magic = kStageMetaCacheMagic;
        hdr.Version = kStageMetaCacheVersion;
        hdr.FastMode = fastMode ? 1U : 0U;
        hdr.PackCount = packCount;
        hdr.EntryCount = static_cast<uint32_t>(rows.size());
        hdr.Reserved = 0U;
        hdr.PayloadFnv1a64 =
            HashPayload(std::span<const uint8_t>(out.data() + sizeof(StageMetaCacheHeader), payloadBytes));
        std::memcpy(out.data(), &hdr, sizeof(hdr));
        return out;
    }

    bool Deserialize(std::span<const uint8_t> bytes, bool expectedFastMode, uint32_t expectedPackCount) {
        mEntries.clear();
        if (bytes.size() < sizeof(StageMetaCacheHeader)) {
            return false;
        }
        StageMetaCacheHeader hdr{};
        std::memcpy(&hdr, bytes.data(), sizeof(hdr));
        if (hdr.Magic != kStageMetaCacheMagic || hdr.Version != kStageMetaCacheVersion ||
            hdr.FastMode != (expectedFastMode ? 1U : 0U) || hdr.PackCount != expectedPackCount ||
            hdr.EntryCount > kMaxEntries) {
            return false;
        }
        const size_t expectedSize =
            sizeof(StageMetaCacheHeader) + static_cast<size_t>(hdr.EntryCount) * sizeof(StageMetaCacheDiskEntry);
        if (bytes.size() != expectedSize) {
            return false;
        }
        const auto payload = bytes.subspan(sizeof(StageMetaCacheHeader));
        if (HashPayload(payload) != hdr.PayloadFnv1a64) {
            return false;
        }
        mEntries.reserve(hdr.EntryCount);
        for (uint32_t i = 0U; i < hdr.EntryCount; ++i) {
            StageMetaCacheDiskEntry row{};
            std::memcpy(&row, payload.data() + static_cast<size_t>(i) * sizeof(row), sizeof(row));
            if (row.Stage > static_cast<uint32_t>(ShaderStage::Fragment) ||
                row.CanonicalHash == 0U || row.CanonicalLength == 0U || row.DkshKey == 0U) {
                mEntries.clear();
                return false;
            }
            mEntries.emplace(StageMetaCacheKey{row.CanonicalHash, row.CanonicalLength, row.Stage},
                             StageMetaCacheValue{row.DkshKey, row.UsedUniformBytes, 0U});
        }
        return true;
    }

  private:
    std::unordered_map<StageMetaCacheKey, StageMetaCacheValue, StageMetaCacheKeyHash> mEntries;
};

// Persistent mapping from (PicaShaderStateKey, DialectFlags, Stage) ->
// {DkshKey, UsedUniformBytes, StageFlags} stored in
// shadercache/shader_state_map.v1.cache. On warm launches where DkshKey is
// already ready in deko3d[-fast].pack or shadercache/compiled, the PICA plan
// builder skips CPU GLSL string generation completely (shgen_ms -> 0.0 ms).
// Keyed by UAM compiler identity hash + fastMath/v8 dialect flags + pack count
// so v7, v8, exact, parametric, and canonicalized-normquat entries never alias.
constexpr uint32_t kShaderStateMapMagic = 0x314D5350U; // "PSM1"
constexpr uint32_t kShaderStateMapVersion = 1U;

inline constexpr uint16_t kShaderDialectFastMath = 1U << 0U;
inline constexpr uint16_t kShaderDialectFastMathV8 = 1U << 1U;
inline constexpr uint16_t kShaderDialectParametric = 1U << 2U;
inline constexpr uint16_t kShaderDialectCanonicalizeNormquat = 1U << 3U;
inline constexpr uint16_t kShaderDialectFastMathV9 = 1U << 4U;
inline constexpr uint16_t kShaderDialectPositionOnly = 1U << 5U;
inline constexpr uint16_t kShaderDialectBoolSpecialized = 1U << 6U;
inline constexpr uint16_t kShaderDialectFastMathV10 = 1U << 7U;
inline constexpr uint16_t kShaderDialectFastMathV11 = 1U << 8U;
inline constexpr uint16_t kShaderDialectFastVertexMul = 1U << 9U;
inline constexpr uint16_t kShaderDialectPositionOnlySliced = 1U << 10U;
inline constexpr uint16_t kShaderDialectBiasTexcoordV = 1U << 11U;

// Optional optimization vertex-shader variants (PositionOnly, 0x20/0x28, added
// in shader-pack recipe 10) must only be used when already ready in the shader
// pack or compiled disk cache. On legacy recipe 2..9 packs where they are
// absent, fall back immediately to the precompiled generic vertex shader
// without queueing a live UAM compile.
[[nodiscard]] constexpr bool IsOptionalReadyOnlyVertexVariant(ShaderStage stage,
                                                              uint16_t dialectFlags) noexcept {
    return stage == ShaderStage::Vertex &&
           (dialectFlags & kShaderDialectPositionOnly) != 0U &&
           (dialectFlags & (kShaderDialectBoolSpecialized | kShaderDialectFastVertexMul |
                            kShaderDialectPositionOnlySliced)) == 0U;
}

// Optimization-only vertex variants (bool-specialized, fast-mul, or
// position-only/sliced) must never stall the render thread when a ready
// generic fallback exists.
[[nodiscard]] constexpr bool IsOptimizationOnlyVertexVariant(ShaderStage stage,
                                                             uint16_t dialectFlags) noexcept {
    return stage == ShaderStage::Vertex &&
           (dialectFlags & (kShaderDialectBoolSpecialized | kShaderDialectPositionOnly |
                            kShaderDialectFastVertexMul | kShaderDialectPositionOnlySliced)) != 0U;
}

[[nodiscard]] constexpr bool ShouldBlockForPicaStageResolve(ShaderStage stage,
                                                            uint16_t dialectFlags,
                                                            bool hasReadyFallback,
                                                            bool requestedBlock) noexcept {
    if (hasReadyFallback && IsOptimizationOnlyVertexVariant(stage, dialectFlags)) {
        return false;
    }
    return requestedBlock;
}

// Returns true when a fallback vertex stage replaces a canonicalizing primary
// vertex stage without honoring canonicalize_normquat (e.g. older v2..v11
// shader packs). When true, the bound fallback stage ignores the uniform so
// the normquat-alignment geometry shader stays bound (Uncanon) until the
// canonicalizing primary finishes compiling (or permanently if compilation is
// disabled or fails).
[[nodiscard]] constexpr bool IsPreCanonVertexFallback(
    ShaderStage stage, uint16_t dialectFlags, std::string_view primaryCanonical,
    std::string_view fallbackCanonical) noexcept {
    if (stage != ShaderStage::Vertex ||
        (dialectFlags & kShaderDialectCanonicalizeNormquat) == 0U ||
        fallbackCanonical.empty()) {
        return false;
    }
    if (!primaryCanonical.empty() &&
        primaryCanonical.find("canonicalize_normquat") == std::string_view::npos) {
        return false;
    }
    return fallbackCanonical.find("canonicalize_normquat") == std::string_view::npos;
}

inline constexpr uint8_t kShaderStageFlagNoDiscard = 1U << 0U;
inline constexpr uint8_t kShaderStageFlagNoFragDepth = 1U << 1U;
inline constexpr uint8_t kShaderStageFlagNoImageStore = 1U << 2U;
inline constexpr uint8_t kShaderStageFlagFloatLut = 1U << 3U;
inline constexpr uint8_t kShaderStageFlagCompactFragmentUbo = 1U << 4U;
inline constexpr uint8_t kShaderStageFlagPlainNoSideEffect =
    kShaderStageFlagNoDiscard | kShaderStageFlagNoFragDepth | kShaderStageFlagNoImageStore;

[[nodiscard]] inline uint8_t ComputeCanonicalShaderStageFlags(ShaderStage stage,
                                                              std::string_view canonical) noexcept {
    if (stage != ShaderStage::Fragment || canonical.empty()) {
        return 0U;
    }
    uint8_t flags = 0U;
    if (canonical.find("discard") == std::string_view::npos) {
        flags |= kShaderStageFlagNoDiscard;
    }
    if (canonical.find("gl_FragDepth") == std::string_view::npos) {
        flags |= kShaderStageFlagNoFragDepth;
    }
    if (canonical.find("imageStore") == std::string_view::npos &&
        canonical.find("imageAtomic") == std::string_view::npos) {
        flags |= kShaderStageFlagNoImageStore;
    }
    if (canonical.find("uniform sampler2D pica_lighting_lut") != std::string_view::npos) {
        flags |= kShaderStageFlagFloatLut;
    }
    if (canonical.find("uniform PicaFragmentUniforms") != std::string_view::npos &&
        canonical.find("fog_lut[") == std::string_view::npos) {
        flags |= kShaderStageFlagCompactFragmentUbo;
    }
    return flags;
}

// ---- AlphaOnlyDiscard pass-1 fragment stage (config/deko3d_cutout_prepass) --
//
// The specialized v10 Deko3D generator hoists the alpha test of a lit
// depth-writing cutout in front of fragment lighting and the RGB TEV stages
// (CanHoistPicaEarlyAlphaKill): main() opens with the primary-color rounding,
// the combiner registers, every live texture sample (uniform control flow, so
// implicit mip gradients stay exact), the alpha TEV stages, and then
//
//     float pica_early_alpha = combiner_output.a;
//     int alpha_byte = int(pica_early_alpha * 255.0);
//     if (<alpha compare>) discard;
//
// Everything after that line (lighting, RGB TEV, fog, color output) never
// feeds the discard. The AlphaOnlyDiscard stage is that canonical text cut
// right after the hoisted discard and closed with a constant color write: the
// alpha test of the depth-only first pass of the two-pass cutout prepass,
// evaluated by token-identical statements and without the lighting cost.
//
// Deriving the stage from the canonical text (instead of adding a generator
// mode) leaves the generator, every existing canonical text, every fragment
// state key and the DKP1 pack format untouched. Declarations are kept
// verbatim, so the derived stage has the uniform block layout and the stage
// flags of the stage it was cut from and runs with that stage's bindings.
inline constexpr std::string_view kPicaAlphaOnlyDiscardMarker =
    "    float pica_early_alpha = combiner_output.a;\n"
    "    int alpha_byte = int(pica_early_alpha * 255.0);\n"
    "    if (";
inline constexpr std::string_view kPicaAlphaOnlyDiscardPrefix =
    "    float pica_early_alpha = combiner_output.a;\n"
    "    int alpha_byte = ";
inline constexpr std::string_view kPicaAlphaOnlyDiscardIfPrefix = "    if (";
inline constexpr std::string_view kPicaAlphaOnlyDiscardKill = ") discard;\n";
inline constexpr std::string_view kPicaAlphaOnlyDiscardKillV11 = ") { discard; return; }\n";
inline constexpr std::string_view kPicaAlphaOnlyDiscardEpilogue = "    pica_color = vec4(0.0);\n}\n";

// Builds the AlphaOnlyDiscard stage of a canonical specialized fragment
// stage. Fails (and leaves `out` empty) unless the text has exactly the
// hoisted shape (v10 or v11): one main(), one discard (the hoisted one, at
// main's top brace level), the color output declared ahead of it, and neither
// early_fragment_tests nor a depth or image write anywhere.
[[nodiscard]] inline bool BuildPicaAlphaOnlyDiscardFragmentSource(std::string_view canonical, std::string& out) {
    constexpr size_t npos = std::string_view::npos;
    constexpr std::string_view kMain = "void main() {\n";
    out.clear();
    const auto occurrences = [&](std::string_view needle) noexcept {
        size_t count = 0U;
        for (size_t at = canonical.find(needle); at != npos; at = canonical.find(needle, at + 1U)) {
            ++count;
        }
        return count;
    };
    if (occurrences(kPicaAlphaOnlyDiscardPrefix) != 1U || occurrences("discard") != 1U ||
        occurrences(kMain) != 1U) {
        return false;
    }
    if (canonical.find("gl_FragDepth") != npos || canonical.find("imageStore") != npos ||
        canonical.find("imageAtomic") != npos || canonical.find("early_fragment_tests") != npos) {
        return false;
    }
    const size_t marker = canonical.find(kPicaAlphaOnlyDiscardPrefix);
    const size_t alphaExprBegin = marker + kPicaAlphaOnlyDiscardPrefix.size();
    const size_t alphaLineEnd = canonical.find('\n', alphaExprBegin);
    if (alphaLineEnd == npos || alphaLineEnd <= alphaExprBegin + 1U || canonical[alphaLineEnd - 1U] != ';') {
        return false;
    }
    const size_t ifLineBegin = alphaLineEnd + 1U;
    if (ifLineBegin + kPicaAlphaOnlyDiscardIfPrefix.size() >= canonical.size() ||
        canonical.substr(ifLineBegin, kPicaAlphaOnlyDiscardIfPrefix.size()) != kPicaAlphaOnlyDiscardIfPrefix) {
        return false;
    }
    const size_t conditionBegin = ifLineBegin + kPicaAlphaOnlyDiscardIfPrefix.size();
    const size_t lineEnd = canonical.find('\n', conditionBegin);
    if (lineEnd == npos) {
        return false;
    }
    // The only discard closes the marker's own `if (` line (v10 or v11).
    const std::string_view killLine = canonical.substr(conditionBegin, lineEnd + 1U - conditionBegin);
    const bool validV10Kill =
        killLine.size() > kPicaAlphaOnlyDiscardKill.size() && killLine.ends_with(kPicaAlphaOnlyDiscardKill);
    const bool validV11Kill =
        killLine.size() > kPicaAlphaOnlyDiscardKillV11.size() && killLine.ends_with(kPicaAlphaOnlyDiscardKillV11);
    if (!validV10Kill && !validV11Kill) {
        return false;
    }
    const size_t mainBegin = canonical.find(kMain);
    const size_t colorOutput = canonical.find("out vec4 pica_color;");
    if (mainBegin > marker || colorOutput == npos || colorOutput > mainBegin) {
        return false;
    }
    // The cut must sit at main's top brace level so the epilogue closes main.
    int depth = 0;
    for (size_t at = mainBegin; at <= lineEnd; ++at) {
        const char c = canonical[at];
        if (c == '{') {
            ++depth;
        } else if (c == '}') {
            if (--depth < 1) {
                return false;
            }
        }
    }
    if (depth != 1) {
        return false;
    }
    out.reserve(lineEnd + 1U + kPicaAlphaOnlyDiscardEpilogue.size());
    out.append(canonical.substr(0U, lineEnd + 1U));
    out.append(kPicaAlphaOnlyDiscardEpilogue);
    return true;
}

[[nodiscard]] constexpr uint32_t EncodeShaderStateHeaderDialectFlags(bool fastMath, bool fastMathV8,
                                                                     bool fastMathV9 = false,
                                                                     bool fastMathV10 = false,
                                                                     bool fastMathV11 = false) noexcept {
    return (fastMath ? 1U : 0U) | ((fastMath && fastMathV8) ? 2U : 0U) |
           ((fastMath && fastMathV8 && fastMathV9) ? 4U : 0U) |
           ((fastMath && fastMathV8 && fastMathV9 && fastMathV10) ? 8U : 0U) |
           ((fastMath && fastMathV8 && fastMathV9 && fastMathV10 && fastMathV11) ? 16U : 0U);
}

[[nodiscard]] inline uint64_t HashShaderStateUamIdentity(std::string_view uamIdentity) noexcept {
    if (uamIdentity.empty()) {
        return 0U;
    }
    uint64_t h = 1469598103934665603ULL;
    for (const unsigned char c : uamIdentity) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h == 0U ? 1U : h;
}

struct ShaderStateMapKey {
    uint64_t StateKey = 0U;
    uint16_t DialectFlags = 0U;
    uint16_t Stage = 0U;

    bool operator==(const ShaderStateMapKey&) const = default;
};

struct ShaderStateMapKeyHash {
    size_t operator()(const ShaderStateMapKey& k) const noexcept {
        uint64_t v = k.StateKey ^ (static_cast<uint64_t>(k.DialectFlags) << 48U) ^
                     (static_cast<uint64_t>(k.Stage) << 63U);
        v *= 0x9E3779B97F4A7C15ULL;
        return static_cast<size_t>(v ^ (v >> 32U));
    }
};

struct ShaderStateMapValue {
    uint64_t DkshKey = 0U;
    uint32_t UsedUniformBytes = 0U;
    uint8_t StageFlags = 0U;
    uint8_t Reserved[3]{};
};

struct ShaderStateMapDiskEntry {
    uint64_t StateKey = 0U;
    uint64_t DkshKey = 0U;
    uint32_t UsedUniformBytes = 0U;
    uint16_t DialectFlags = 0U;
    uint8_t Stage = 0U;
    uint8_t StageFlags = 0U;
};
static_assert(sizeof(ShaderStateMapDiskEntry) == 24U);

struct ShaderStateMapHeader {
    uint32_t Magic = kShaderStateMapMagic;
    uint32_t Version = kShaderStateMapVersion;
    uint32_t DialectHeaderFlags = 0U;
    uint32_t PackCount = 0U;
    uint64_t UamIdentityHash = 0U;
    uint32_t EntryCount = 0U;
    uint32_t Reserved = 0U;
    uint64_t PayloadFnv1a64 = 0U;
};
static_assert(sizeof(ShaderStateMapHeader) == 40U);

class ShaderStateMapCache {
  public:
    static constexpr size_t kMaxEntries = 32768U;

    void Clear() noexcept { mEntries.clear(); }
    [[nodiscard]] size_t Count() const noexcept { return mEntries.size(); }

    template <typename Fn>
    void ForEachStageKey(Fn&& fn) const {
        for (const auto& [k, v] : mEntries) {
            fn(static_cast<ShaderStage>(k.Stage), v.DkshKey);
        }
    }

    [[nodiscard]] bool Find(ShaderStage stage, uint64_t stateKey, uint16_t dialectFlags, uint64_t& dkshKeyOut,
                            uint32_t& usedUniformBytesOut, uint8_t& stageFlagsOut) const noexcept {
        if (stateKey == 0U) {
            return false;
        }
        const ShaderStateMapKey key{stateKey, dialectFlags, static_cast<uint16_t>(stage)};
        const auto it = mEntries.find(key);
        if (it == mEntries.end()) {
            return false;
        }
        dkshKeyOut = it->second.DkshKey;
        usedUniformBytesOut = it->second.UsedUniformBytes;
        stageFlagsOut = it->second.StageFlags;
        return true;
    }

    bool Insert(ShaderStage stage, uint64_t stateKey, uint16_t dialectFlags, uint64_t dkshKey,
                size_t usedUniformBytes, uint8_t stageFlags) {
        if (stateKey == 0U || dkshKey == 0U || usedUniformBytes > UINT32_MAX) {
            return false;
        }
        const ShaderStateMapKey key{stateKey, dialectFlags, static_cast<uint16_t>(stage)};
        const uint32_t usedU32 = static_cast<uint32_t>(usedUniformBytes);
        if (const auto it = mEntries.find(key); it != mEntries.end()) {
            if (it->second.DkshKey == dkshKey && it->second.UsedUniformBytes == usedU32 &&
                it->second.StageFlags == stageFlags) {
                return false;
            }
            it->second = {dkshKey, usedU32, stageFlags, {0U, 0U, 0U}};
            return true;
        }
        if (mEntries.size() >= kMaxEntries) {
            return false;
        }
        mEntries.emplace(key, ShaderStateMapValue{dkshKey, usedU32, stageFlags, {0U, 0U, 0U}});
        return true;
    }

    [[nodiscard]] std::vector<uint8_t> Serialize(std::string_view uamIdentity, bool fastMath, bool fastMathV8,
                                                 uint32_t packCount, bool fastMathV9 = false,
                                                 bool fastMathV10 = false, bool fastMathV11 = false) const {
        std::vector<ShaderStateMapDiskEntry> rows;
        rows.reserve(mEntries.size());
        for (const auto& [k, v] : mEntries) {
            rows.push_back({k.StateKey, v.DkshKey, v.UsedUniformBytes, k.DialectFlags,
                            static_cast<uint8_t>(k.Stage), v.StageFlags});
        }
        std::sort(rows.begin(), rows.end(), [](const ShaderStateMapDiskEntry& a, const ShaderStateMapDiskEntry& b) {
            if (a.Stage != b.Stage) return a.Stage < b.Stage;
            if (a.DialectFlags != b.DialectFlags) return a.DialectFlags < b.DialectFlags;
            return a.StateKey < b.StateKey;
        });
        const size_t payloadBytes = rows.size() * sizeof(ShaderStateMapDiskEntry);
        std::vector<uint8_t> out(sizeof(ShaderStateMapHeader) + payloadBytes);
        if (payloadBytes != 0U) {
            std::memcpy(out.data() + sizeof(ShaderStateMapHeader), rows.data(), payloadBytes);
        }
        ShaderStateMapHeader hdr{};
        hdr.Magic = kShaderStateMapMagic;
        hdr.Version = kShaderStateMapVersion;
        hdr.DialectHeaderFlags =
            EncodeShaderStateHeaderDialectFlags(fastMath, fastMathV8, fastMathV9, fastMathV10, fastMathV11);
        hdr.PackCount = packCount;
        hdr.UamIdentityHash = HashShaderStateUamIdentity(uamIdentity);
        hdr.EntryCount = static_cast<uint32_t>(rows.size());
        hdr.Reserved = 0U;
        hdr.PayloadFnv1a64 =
            StageMetaCache::HashPayload(std::span<const uint8_t>(out.data() + sizeof(ShaderStateMapHeader), payloadBytes));
        std::memcpy(out.data(), &hdr, sizeof(hdr));
        return out;
    }

    bool Deserialize(std::span<const uint8_t> bytes, std::string_view expectedUamIdentity, bool expectedFastMath,
                     bool expectedFastMathV8, uint32_t expectedPackCount, bool expectedFastMathV9 = false,
                     bool allowPackCountMismatch = false, bool* outPackCountMatched = nullptr,
                     bool expectedFastMathV10 = false, bool expectedFastMathV11 = false) {
        mEntries.clear();
        if (outPackCountMatched != nullptr) {
            *outPackCountMatched = false;
        }
        if (bytes.size() < sizeof(ShaderStateMapHeader)) {
            return false;
        }
        ShaderStateMapHeader hdr{};
        std::memcpy(&hdr, bytes.data(), sizeof(hdr));
        const bool packCountMatched = (hdr.PackCount == expectedPackCount);
        if (hdr.Magic != kShaderStateMapMagic || hdr.Version != kShaderStateMapVersion ||
            hdr.DialectHeaderFlags != EncodeShaderStateHeaderDialectFlags(expectedFastMath, expectedFastMathV8,
                                                                          expectedFastMathV9, expectedFastMathV10,
                                                                          expectedFastMathV11) ||
            (!packCountMatched && !allowPackCountMismatch) ||
            hdr.UamIdentityHash != HashShaderStateUamIdentity(expectedUamIdentity) ||
            hdr.EntryCount > kMaxEntries) {
            return false;
        }
        if (outPackCountMatched != nullptr) {
            *outPackCountMatched = packCountMatched;
        }
        const size_t expectedSize =
            sizeof(ShaderStateMapHeader) + static_cast<size_t>(hdr.EntryCount) * sizeof(ShaderStateMapDiskEntry);
        if (bytes.size() != expectedSize) {
            return false;
        }
        const auto payload = bytes.subspan(sizeof(ShaderStateMapHeader));
        if (StageMetaCache::HashPayload(payload) != hdr.PayloadFnv1a64) {
            return false;
        }
        mEntries.reserve(hdr.EntryCount);
        for (uint32_t i = 0U; i < hdr.EntryCount; ++i) {
            ShaderStateMapDiskEntry row{};
            std::memcpy(&row, payload.data() + static_cast<size_t>(i) * sizeof(row), sizeof(row));
            if (row.Stage > static_cast<uint8_t>(ShaderStage::Fragment) || row.StateKey == 0U || row.DkshKey == 0U) {
                mEntries.clear();
                return false;
            }
            mEntries.emplace(ShaderStateMapKey{row.StateKey, row.DialectFlags, static_cast<uint16_t>(row.Stage)},
                             ShaderStateMapValue{row.DkshKey, row.UsedUniformBytes, row.StageFlags, {0U, 0U, 0U}});
        }
        return true;
    }

    template <typename Pred>
    size_t RetainIf(Pred&& keep) {
        size_t removed = 0U;
        for (auto it = mEntries.begin(); it != mEntries.end();) {
            if (!keep(static_cast<ShaderStage>(it->first.Stage), it->second.DkshKey)) {
                it = mEntries.erase(it);
                ++removed;
            } else {
                ++it;
            }
        }
        return removed;
    }

  private:
    std::unordered_map<ShaderStateMapKey, ShaderStateMapValue, ShaderStateMapKeyHash> mEntries;
};

} // namespace Fast::Deko3d
