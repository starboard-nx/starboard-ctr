#pragma once

#include "fast/backends/gfx_deko3d_shader_pack.h"
#include "sm3dl_native_pica_fragment_shader_gen.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

namespace Sm3dlNativeGame {

inline constexpr uint32_t kSwitchShaderPrecompileRecipeVersion = 13U;
inline constexpr uint32_t kSwitchShaderPrecompileFastV8RecipeVersion = 8U;
inline constexpr uint32_t kSwitchShaderPrecompileFastV9RecipeVersion = 9U;
inline constexpr uint32_t kSwitchShaderPrecompileFastV10RecipeVersion = 10U;
inline constexpr uint32_t kSwitchShaderPrecompileFastV11RecipeVersion = 13U;
// Minimum recipe version accepted without forcing a blocking boot recompile on
// existing installations. Keeping this at 2U guarantees users updating from
// earlier releases (e.g. recipe=2, recipe=6, or recipe=8 packs) boot
// instantaneously while matching their on-disk pack's fast-math dialect.
inline constexpr uint32_t kSwitchShaderPrecompileMinCompatibleRecipeVersion = 2U;
inline constexpr uint32_t kSwitchShaderPrecompileFastCodegenMinVersion = 2U;
// Complete, non-destructive shader precompile policy: both fresh first-time
// setups and explicit user-triggered rebuilds compile the complete static
// shader set without truncating or overwriting a valid pack with a partial
// build (resumable via .part logs if cancelled via HOME).
inline constexpr double kMaxUpdatePrecompileWallSeconds = 0.0;
inline constexpr size_t kMinUpdateHotFragmentCompiles = 0U;

enum class FastMathV8Override : uint8_t {
    Auto = 0,
    ForceLegacyV7 = 1, // config/shader_fast_v8 = 0 (legacy opt-out, kept)
    ForceV8 = 2,       // one-shot config/shader_rebuild_once (in memory only)
};

// One-shot marker written by Settings -> Rebuild shader cache. Its presence
// at boot requests exactly one full rebuild; it is removed once the rebuild
// completes (or the existing pack is already on the latest recipe).
inline constexpr const char* kShaderRebuildOnceConfigName = "shader_rebuild_once";
// Legacy per-dialect override file. "0" keeps the legacy v7 dialect; "1" was
// written by older builds' Rebuild action and is now ignored and cleaned up.
inline constexpr const char* kLegacyShaderFastV8ConfigName = "shader_fast_v8";

struct PrecompileBootBudget {
    bool IsUpdate = false;
    double MaxWallSeconds = 0.0; // 0.0 = uncapped complete build
    size_t MinHotFragments = 0U; // minimum specialized fragments before early stop
};

// Seamless update policy: existing recipe 2..11 packs continue booting with 0s
// wait and zero background churn on Auto. A full rebuild on boot runs ONLY
// when explicitly triggered via the one-shot config/shader_rebuild_once marker
// (ForceV8 for that boot, from Settings -> Display -> Graphics -> Rebuild
// Shader Cache); a leftover legacy config/shader_fast_v8 = "1" never does.
[[nodiscard]] constexpr bool ShouldForceBootShaderUpgrade(
    bool fastMath,
    FastMathV8Override overrideMode,
    bool backgroundUpgradeOptIn = false) noexcept {
    (void)backgroundUpgradeOptIn;
    return fastMath && overrideMode == FastMathV8Override::ForceV8;
}

// Boot-time resolution of config/shader_fast_v8 and config/shader_rebuild_once.
//   legacyFileMode: what config/shader_fast_v8 holds (Auto when absent or
//                   unreadable, ForceLegacyV7 for "0", ForceV8 for "1").
//   rebuildOnceMarkerPresent: config/shader_rebuild_once exists.
// A leftover "1" from an older build's Rebuild action never forces a boot
// rebuild (an existing compatible pack boots instantly); it is only flagged
// for removal. The explicit one-shot marker selects ForceV8 for this boot
// unless the legacy "0" opt-out is present, which is honoured.
struct ShaderBootRebuildRequest {
    FastMathV8Override Override = FastMathV8Override::Auto;
    bool RebuildOnce = false;             // explicit one-shot rebuild requested
    bool RemoveLegacyForceV8File = false; // stale config/shader_fast_v8 = "1"
};

[[nodiscard]] constexpr ShaderBootRebuildRequest ResolveShaderBootRebuildRequest(
    FastMathV8Override legacyFileMode,
    bool rebuildOnceMarkerPresent) noexcept {
    ShaderBootRebuildRequest request{};
    if (legacyFileMode == FastMathV8Override::ForceLegacyV7) {
        request.Override = FastMathV8Override::ForceLegacyV7;
    } else if (legacyFileMode == FastMathV8Override::ForceV8) {
        request.RemoveLegacyForceV8File = true;
    }
    if (rebuildOnceMarkerPresent) {
        request.RebuildOnce = true;
        if (request.Override == FastMathV8Override::Auto) {
            request.Override = FastMathV8Override::ForceV8;
        }
    }
    return request;
}

// Whether the one-shot marker may be removed at this point of the boot: the
// pack on SD (reused or freshly written) is on the latest recipe, or the
// marker cannot take effect (fast math off, or the legacy "0" opt-out).
[[nodiscard]] constexpr bool ShouldConsumeShaderRebuildOnceMarker(
    const ShaderBootRebuildRequest& request,
    bool fastMath,
    uint32_t packRecipeVersion) noexcept {
    if (!request.RebuildOnce) return false;
    if (!fastMath || request.Override != FastMathV8Override::ForceV8) return true;
    return packRecipeVersion >= kSwitchShaderPrecompileRecipeVersion;
}

[[nodiscard]] constexpr uint32_t EffectiveMinCompatibleShaderRecipeVersion(
    uint32_t titleMinCompatibleRecipeVersion,
    bool fastMath,
    bool forceFastV8Upgrade = false) noexcept {
    if (fastMath && forceFastV8Upgrade) {
        return titleMinCompatibleRecipeVersion > kSwitchShaderPrecompileRecipeVersion
                   ? titleMinCompatibleRecipeVersion
                   : kSwitchShaderPrecompileRecipeVersion;
    }
    if (titleMinCompatibleRecipeVersion != 0U) {
        return titleMinCompatibleRecipeVersion;
    }
    return kSwitchShaderPrecompileMinCompatibleRecipeVersion;
}

// Selects whether runtime fast-math fragment codegen uses Maxwell v8+ GLSL
// (early_fragment_tests, FMA byte rounding, branchless lighting/LUT decode)
// or bit-identical legacy v2..v7 fast-math GLSL to maintain 100% cache hits
// against an existing pre-v8 deko3d-fast.pack on SD.
[[nodiscard]] constexpr bool ResolveFastMathV8Mode(
    bool fastMath,
    bool hasValidExistingPack,
    uint32_t existingStampRecipeVersion,
    FastMathV8Override overrideMode = FastMathV8Override::Auto) noexcept {
    if (!fastMath) {
        return false;
    }
    if (overrideMode == FastMathV8Override::ForceV8) {
        return true;
    }
    if (overrideMode == FastMathV8Override::ForceLegacyV7) {
        return false;
    }
    if (hasValidExistingPack &&
        existingStampRecipeVersion < kSwitchShaderPrecompileFastV8RecipeVersion) {
        return false;
    }
    return true;
}

// Selects whether runtime fast-math fragment codegen enables Wave 13B-2 v9
// optimizations (split diffuse/specular/Fresnel lighting liveness, dead opaque
// alpha TEV elimination, in-range viewport depth folding, and read-only-Z/S
// ROP alpha-test Early-Z). Existing recipe=8 packs stay on v8 dialect until
// the silent background upgrader swaps in the verified recipe=9 pack.
[[nodiscard]] constexpr bool ResolveFastMathV9Mode(
    bool fastMath,
    bool hasValidExistingPack,
    uint32_t existingStampRecipeVersion,
    FastMathV8Override overrideMode = FastMathV8Override::Auto) noexcept {
    if (!fastMath) {
        return false;
    }
    if (overrideMode == FastMathV8Override::ForceV8) {
        return true;
    }
    if (overrideMode == FastMathV8Override::ForceLegacyV7) {
        return false;
    }
    if (hasValidExistingPack &&
        existingStampRecipeVersion < kSwitchShaderPrecompileFastV9RecipeVersion) {
        return false;
    }
    return true;
}

// Selects whether runtime fast-math fragment codegen enables Wave 23 v10
// optimizations (pre-decoded RG16F lighting+fog LUT, compact -1,024 B fragment
// UBO, and CPU-normalized directional lights). Existing recipe 2..9 packs stay
// on their matching v7/v8/v9 dialect until rebuilt or upgraded.
[[nodiscard]] constexpr bool ResolveFastMathV10Mode(
    bool fastMath,
    bool hasValidExistingPack,
    uint32_t existingStampRecipeVersion,
    FastMathV8Override overrideMode = FastMathV8Override::Auto) noexcept {
    if (!fastMath) {
        return false;
    }
    if (overrideMode == FastMathV8Override::ForceV8) {
        return true;
    }
    if (overrideMode == FastMathV8Override::ForceLegacyV7) {
        return false;
    }
    if (hasValidExistingPack &&
        existingStampRecipeVersion < kSwitchShaderPrecompileFastV10RecipeVersion) {
        return false;
    }
    return true;
}

// Selects whether runtime fast-math fragment codegen enables Wave 30A v11
// Maxwell optimizations (scalar-first lighting FMA accumulation, half-vector
// algebra without h_norm, hoisted N.V LUT taps, rational quaternion-to-normal,
// operand-aware TEV templates, early alpha-kill return, and live-range
// sinking). Existing recipe 2..12 packs stay on their matching v7..v10 dialect
// with zero boot wait until rebuilt or upgraded to recipe 13.
[[nodiscard]] constexpr bool ResolveFastMathV11Mode(
    bool fastMath,
    bool hasValidExistingPack,
    uint32_t existingStampRecipeVersion,
    FastMathV8Override overrideMode = FastMathV8Override::Auto) noexcept {
    if (!fastMath) {
        return false;
    }
    if (overrideMode == FastMathV8Override::ForceV8) {
        return true;
    }
    if (overrideMode == FastMathV8Override::ForceLegacyV7) {
        return false;
    }
    if (hasValidExistingPack &&
        existingStampRecipeVersion < kSwitchShaderPrecompileFastV11RecipeVersion) {
        return false;
    }
    return true;
}

// Complete, non-destructive boot build budget: never truncates or overwrites
// an existing valid shader pack with an incomplete partial pack.
[[nodiscard]] constexpr PrecompileBootBudget ComputePrecompileBootBudget(
    bool hasValidExistingPack) noexcept {
    return {hasValidExistingPack, 0.0, 0U};
}

[[nodiscard]] constexpr bool ShouldStopPrecompileForBudget(
    const PrecompileBootBudget& budget, double compileElapsedSeconds) noexcept {
    return budget.MaxWallSeconds > 0.0 && compileElapsedSeconds >= budget.MaxWallSeconds;
}

[[nodiscard]] constexpr bool ShouldStopPrecompileForBudget(
    const PrecompileBootBudget& budget,
    double compileElapsedSeconds,
    bool nextJobIsMustKeep,
    size_t hotFragmentsCompiled) noexcept {
    if (budget.MaxWallSeconds <= 0.0) {
        return false;
    }
    if (nextJobIsMustKeep || hotFragmentsCompiled < budget.MinHotFragments) {
        return false;
    }
    return compileElapsedSeconds >= budget.MaxWallSeconds;
}

struct StaticPrecompileShaderJob {
    Fast::Deko3d::ShaderStage Stage = Fast::Deko3d::ShaderStage::Fragment;
    uint64_t Key = 0U;
    uint32_t PriorityWeight = 0U;
    std::string Glsl;
    bool HotSeeded = false;
};

struct StaticPrecompileExtractionStats {
    size_t SzsArchivesScanned = 0U;
    size_t CgfxFilesScanned = 0U;
    size_t ModelsScanned = 0U;
    size_t MaterialsScanned = 0U;
    size_t ExtraFragmentStatesSeeded = 0U;
    size_t ExtraVertexBoolMasksSeeded = 0U;
    size_t UniqueVertexJobs = 0U;
    size_t UniqueFragmentJobs = 0U;
    size_t GenerationFailures = 0U;
    bool FoundCodeBinEftTable = false;
};

struct ExtraFragmentStateRecord {
    std::vector<std::pair<uint32_t, uint32_t>> Regs;
    uint32_t Weight = 16U;
    bool EmitExplicitDepth = true;
    uint8_t Tex0Type = 0U;
    uint8_t ColorWriteMask = 0x0FU;
    uint8_t ColorFormat = 0U;
    bool DepthWriteEnabled = true;
};

// Parses one ASCII line from an external captured fragment-state seed file:
// optional leading label/id followed by whitespace-separated <hexreg>=<hexval>
// register pairs and optional metadata keys (weight=, explicit_depth=,
// tex0_type=, color_mask=, color_format=, depth_write=). Comments (# or ;) and
// empty lines return false.
[[nodiscard]] bool ParseExtraFragmentStateLine(std::string_view line,
                                               ExtraFragmentStateRecord& outRecord);

// Formats a PICA draw's structural fragment registers and output-merger flags
// into a single canonical line accepted by ParseExtraFragmentStateLine.
[[nodiscard]] std::string FormatSm3dlPicaFragmentStateRegs(
    const Sm3dlPicaDrawPacket& packet,
    const Sm3dlPicaDecodedDrawState& state);

struct CompiledShaderBlob {
    Fast::Deko3d::ShaderStage Stage = Fast::Deko3d::ShaderStage::Fragment;
    uint64_t Key = 0U;
    std::vector<uint8_t> Dksh;
};

struct ExtraVertexBoolMaskEntry {
    uint64_t StateKey = 0U; // 0 = applies to any extracted VS with matching UsedBoolMask
    uint16_t RawMask = 0U;
};

struct ExtraVertexBoolMaskSet {
    std::vector<uint16_t> GlobalMasks;
    std::vector<ExtraVertexBoolMaskEntry> PerStateMasks;

    [[nodiscard]] bool Empty() const noexcept {
        return GlobalMasks.empty() && PerStateMasks.empty();
    }
};

// Parses an ASCII extra vertex bool-mask manifest (comments starting with # or
// ; and blank lines ignored). Supported line forms:
//   mask=0x0442
//   0x0442
//   state=0123456789abcdef mask=0x0442
[[nodiscard]] bool ParseExtraVertexBoolMasksText(std::string_view text,
                                                 ExtraVertexBoolMaskSet& outSet,
                                                 std::string* error = nullptr);

struct StaticPrecompileExtractOptions {
    Sm3dlPicaFastMathDialect FastMathDialect = Sm3dlPicaFastMathDialect::GlobalDefault;
    std::filesystem::path ExtraFragmentStatesPath;
    std::filesystem::path ExtraVertexBoolMasksPath;
    bool FastVertexMul = false;
    bool SlicePositionOnly = false;
    bool BiasTexcoordVForTopDownFlip = false;
    bool SingleThreaded = false;
    const std::atomic<bool>* CancelRequested = nullptr;
    std::function<void()> YieldCallback{};
    std::function<void(size_t done, size_t total, const char* stageLabel)> ProgressCallback{};
};

struct SwitchOnConsolePrecompilePolicy {
    bool EnableFastVertexMul = false;
    bool EnablePositionOnlyVertexSlicing = false;
    int FastVertexMulConfigOverride = -1;
    int PositionOnlySliceConfigOverride = -1;
};

// Populates StaticPrecompileExtractOptions for on-console foreground and
// background shader cache rebuilds so they match offline shader packs
// (extra_fragment_states.txt, extra_vertex_bool_masks.txt, FastVertexMul, and
// SlicePositionOnly).
void PopulateOnConsolePrecompileExtractOptions(
    const std::filesystem::path& cacheDir,
    bool sawExtraFragmentStates,
    bool sawExtraVertexBoolMasks,
    const SwitchOnConsolePrecompilePolicy& policy,
    StaticPrecompileExtractOptions& outOpts);

// Scans the user's legally dumped romfs.bin (or extracted romfs folder) and
// code.bin to collect the static set of PICA vertex and fragment GLSL 4.3
// stages (deduplicated by Fast::Deko3d::ShaderTextKey). Runs identically on
// host (for unit tests) and Switch.
bool ExtractStaticSm3dlShaders(const std::filesystem::path& romfsPath,
                               const std::filesystem::path& codeBinPath,
                               std::vector<StaticPrecompileShaderJob>& outJobs,
                               StaticPrecompileExtractionStats* outStats = nullptr,
                               std::string* error = nullptr);

bool ExtractStaticSm3dlShadersWithOptions(const std::filesystem::path& romfsPath,
                                          const std::filesystem::path& codeBinPath,
                                          std::vector<StaticPrecompileShaderJob>& outJobs,
                                          const StaticPrecompileExtractOptions& options,
                                          StaticPrecompileExtractionStats* outStats = nullptr,
                                          std::string* error = nullptr);

// Writes a DKP1 shader pack atomically (temporary file + rename, handling
// Horizon's EEXIST). Entries are sorted by unique Key and validated with
// DkshLayoutValid and DkshPerWarpScratchBytes <= kPerWarpScratchBytes.
bool WriteDeko3dShaderPack(const std::filesystem::path& packPath,
                           std::vector<CompiledShaderBlob> entries,
                           size_t* writtenCount = nullptr,
                           std::string* error = nullptr);
bool WriteDeko3dShaderPack(const std::filesystem::path& packPath,
                           std::vector<CompiledShaderBlob> entries,
                           size_t* writtenCount,
                           std::string* error,
                           const std::function<bool()>& yieldBetweenChunks);

// Loads valid records from a resumable partial precompile log (.part).
// Truncated trailing records are ignored cleanly so interrupted boots resume.
size_t LoadPartialPrecompileLog(const std::filesystem::path& partPath,
                                std::vector<CompiledShaderBlob>& outEntries);

// Appends compiled shader records to a resumable partial precompile log.
bool AppendPartialPrecompileLog(const std::filesystem::path& partPath,
                                std::span<const CompiledShaderBlob> entries);

// Extracts the integer recipe version from a precompile stamp string
// ("recipe=<N> ..."). Returns false if malformed.
[[nodiscard]] bool ParseShaderPrecompileStampRecipeVersion(std::string_view stamp,
                                                           uint32_t& outVersion) noexcept;

// Parses optional 64-bit hex shader keys from a boot prewarm manifest
// (e.g. shadercache/pack_boot_prewarm.txt). Ignores comments and non-hex lines.
size_t LoadPrewarmShaderKeySet(const std::filesystem::path& path,
                               std::unordered_set<uint64_t>& outKeys);

// True when a pending job is in the must-keep hot update tier: seeded from
// extra_fragment_states.txt or pack_boot_prewarm.txt, one of the 12 parametric
// uber fallbacks, or a vertex shader stage.
[[nodiscard]] inline bool IsMustKeepUpdatePrecompileJob(
    const StaticPrecompileShaderJob* job,
    const std::unordered_set<uint64_t>* prewarmKeys = nullptr) noexcept {
    if (job == nullptr) return false;
    if (job->HotSeeded) return true;
    if (prewarmKeys != nullptr && prewarmKeys->count(job->Key) != 0U) return true;
    if (job->Stage == Fast::Deko3d::ShaderStage::Vertex) return true;
    return job->Stage == Fast::Deko3d::ShaderStage::Fragment && job->PriorityWeight >= 1000000U;
}

// Orders pending precompile jobs so update-capped compiles always build
// extra_fragment_states / pack_boot_prewarm hot shaders, fallback parametric
// uber shaders, and vertex shaders first, then highest-frequency specialized
// fragments.
void OrderPendingPrecompileJobs(std::vector<const StaticPrecompileShaderJob*>& pending,
                                bool prioritizeForUpdateCap,
                                const std::unordered_set<uint64_t>* prewarmKeys) noexcept;

void OrderPendingPrecompileJobs(std::vector<const StaticPrecompileShaderJob*>& pending,
                                bool prioritizeForUpdateCap) noexcept;

// Orders pending jobs hot-first and trims only the low-priority static RomFS
// tail when maxTotalNonReused > 0, always preserving all must-keep hot/uber/VS
// jobs.
void PrioritizeAndCapBackgroundUpgradeJobs(std::vector<const StaticPrecompileShaderJob*>& pending,
                                           const std::unordered_set<uint64_t>& prewarmKeys,
                                           size_t maxTotalNonReused,
                                           size_t alreadyResumed = 0U) noexcept;

// Computes a fast deterministic 64-bit content+size fingerprint for an
// optional extra_fragment_states.txt file. Returns 0 when absent or empty so
// existing users without extra_fragment_states.txt produce byte-identical
// precompile stamps and never invalidate their cache.
[[nodiscard]] uint64_t ComputeExtraFragmentStatesFingerprintFromBytes(
    std::string_view content) noexcept;
[[nodiscard]] uint64_t ComputeExtraFragmentStatesFingerprint(
    const std::filesystem::path& extraStatesPath) noexcept;

// Builds the deterministic stamp string identifying the compiler, fast-math
// mode, recipe version, game dump file sizes, and optional extra_fragment_states
// fingerprint (omitted when 0 so existing stamps stay unchanged).
[[nodiscard]] std::string BuildShaderPrecompileStamp(std::string_view uamIdentity,
                                                     bool fastMath,
                                                     uint64_t romfsSize,
                                                     uint64_t codeSize,
                                                     uint32_t recipeVersion = kSwitchShaderPrecompileRecipeVersion,
                                                     uint64_t extraStatesFingerprint = 0U);

// Returns true when a previous stamp came from the same UAM compiler and
// fast-math mode so an existing DKP1 pack's entries can be reused across
// recipe-version upgrades.
[[nodiscard]] bool ShaderPrecompileStampMatchesCompiler(std::string_view stamp,
                                                        std::string_view uamIdentity,
                                                        bool fastMath);

// Returns true when an existing stamp matches the compiler, fast-math mode,
// and game dump sizes with a recipe version in
// [minCompatibleRecipeVersion, currentRecipeVersion] so OTA updates can skip
// re-scanning RomFS entirely. Passing 0 for minCompatibleRecipeVersion
// requires an exact recipe match. By default (requireExactExtraStates=false),
// an optional well-formed ` extra=<16hex>` suffix is ignored so legacy stamps
// and extra_fragment_states.txt updates never force a blocking boot rebuild;
// offline/strict callers may pass requireExactExtraStates=true.
[[nodiscard]] bool ShaderPrecompileStampIsCompatible(
    std::string_view stamp,
    std::string_view uamIdentity,
    bool fastMath,
    uint64_t romfsSize,
    uint64_t codeSize,
    uint32_t minCompatibleRecipeVersion,
    uint32_t currentRecipeVersion = kSwitchShaderPrecompileRecipeVersion,
    uint64_t extraStatesFingerprint = 0U,
    bool requireExactExtraStates = false);

// Number of concurrent UAM compiler worker threads spawned on Switch during
// boot precompile across all 3 application cores (Cores 0, 1, 2).
inline constexpr size_t kSwitchPrecompileWorkerCount = 3U;

// Estimates remaining precompile seconds accounting for vertex stages being
// substantially heavier than fragment stages (~4x on Switch A57) so the initial
// ETA does not overestimate by 4x while compiling the opening vertex batch.
[[nodiscard]] double EstimatePrecompileRemainingSeconds(size_t doneVert,
                                                        size_t remVert,
                                                        double vertElapsedSec,
                                                        size_t doneFrag,
                                                        size_t remFrag,
                                                        double fragElapsedSec) noexcept;

// Estimates remaining wall-clock seconds when multiple workers compile in
// parallel by scaling total CPU-time remaining by the observed effective
// parallelism clamped to [1.0, workerCount].
[[nodiscard]] double EstimateParallelPrecompileRemainingSeconds(size_t doneVert,
                                                                size_t remVert,
                                                                double vertCpuElapsedSec,
                                                                size_t doneFrag,
                                                                size_t remFrag,
                                                                double fragCpuElapsedSec,
                                                                double wallElapsedSec,
                                                                size_t workerCount) noexcept;

struct ParallelPrecompileWorkPoolResult {
    size_t CompiledOk = 0U;
    size_t CompiledFailed = 0U;
    size_t DoneVert = 0U;
    size_t DoneFrag = 0U;
    bool Cancelled = false;
    bool BudgetReached = false;
};

// Host-testable multi-worker work-stealing batch execution engine mirroring the
// Switch 3-core precompile pool (atomic work stealing, mutex-guarded compiled
// output, decoupled 64-entry partial-log flushing, cancellation, and budget cap).
ParallelPrecompileWorkPoolResult ExecuteParallelPrecompileWorkPool(
    const std::vector<const StaticPrecompileShaderJob*>& pending,
    const std::unordered_set<uint64_t>* prewarmKeys,
    const PrecompileBootBudget& budget,
    size_t workerCount,
    const std::filesystem::path& partPath,
    std::vector<CompiledShaderBlob>& outCompiled,
    const std::function<bool(Fast::Deko3d::ShaderStage stage,
                             std::string_view glsl,
                             std::vector<uint8_t>& outDksh)>& compileStage,
    std::atomic<bool>* cancelFlag = nullptr,
    size_t batchFlushSize = 64U);

// Formats remaining shader precompile seconds cleanly as "~45s left" or
// "~2m 15s left" (pure 7-bit ASCII).
[[nodiscard]] std::string FormatPrecompileEta(double remainingSeconds);

// Returns / records the active shader pack recipe version loaded or built
// during this session (e.g., 7, 9, or 10; 0 when no precompiled pack is active).
[[nodiscard]] uint32_t ActiveShaderPackRecipeVersion() noexcept;
void SetActiveShaderPackRecipeVersion(uint32_t recipeVersion) noexcept;

// Switch startup entry point: if the target DKP1 shader pack (deko3d-fast.pack
// or deko3d.pack) is missing or stale relative to precompile.stamp, scans the
// user's local romfs.bin + code.bin, compiles missing shaders on a 4 MiB stack
// worker thread with FastLoad CPU boost while updating SwitchLoadingScreen,
// and writes the final DKP1 pack. Returns false only if the user closed the
// application via HOME while compiling; non-fatal errors are logged and return
// true so the game falls back to on-demand compilation cleanly.
bool RunSwitchShaderPrecompileIfNeeded(const std::filesystem::path& switchRootDir,
                                       const std::filesystem::path& romfsPath,
                                       const std::filesystem::path& codeBinPath);

// True when a compatible pre-v8 fast-math shader pack (recipe 2..7) booted
// instantaneously in legacy v7 dialect and should silently upgrade to Maxwell v8
// in the background during steady gameplay.
[[nodiscard]] constexpr bool ShouldStartBackgroundV8Upgrade(
    bool compilerOnConsole,
    bool shaderPrecompileEnabled,
    bool backgroundUpgradeEnabled,
    bool fastMath,
    bool hasValidExistingPack,
    uint32_t existingStampRecipeVersion,
    FastMathV8Override overrideMode = FastMathV8Override::Auto) noexcept {
    if (!compilerOnConsole || !shaderPrecompileEnabled || !backgroundUpgradeEnabled ||
        !fastMath || !hasValidExistingPack) {
        return false;
    }
    if (overrideMode == FastMathV8Override::ForceLegacyV7) {
        return false;
    }
    return existingStampRecipeVersion >= kSwitchShaderPrecompileMinCompatibleRecipeVersion &&
           existingStampRecipeVersion < kSwitchShaderPrecompileRecipeVersion;
}

inline constexpr std::string_view kShaderUpgradeUpdatingToast = "Updating shaders";
inline constexpr std::string_view kShaderUpgradeCompleteToast =
    "Shaders updated (restart to apply)";

struct BackgroundShaderUpgradePacingConfig {
    double BootGraceSeconds = 3.0;
    double MaxSteadyFrameMs = 15.0;
    double FastFrameThresholdMs = 11.0;
    uint32_t BusyBackoffMs = 75U;
    uint32_t FastInterCompilePauseMs = 2U;
    uint32_t InterCompilePauseMs = 15U;
    uint32_t ScanBatchPauseMs = 2U;
    uint32_t PackReadChunkPauseMs = 2U;
    uint32_t SteadyFramesRequired = 6U;
};

[[nodiscard]] constexpr uint32_t ComputeAdaptiveInterCompilePauseMs(
    const BackgroundShaderUpgradePacingConfig& pacing,
    bool hasFrameTiming,
    double lastFrameMs) noexcept {
    if (pacing.InterCompilePauseMs == 0U) {
        return 0U;
    }
    if (!hasFrameTiming) {
        return pacing.InterCompilePauseMs;
    }
    if (lastFrameMs < pacing.FastFrameThresholdMs) {
        return pacing.FastInterCompilePauseMs < pacing.InterCompilePauseMs
                   ? pacing.FastInterCompilePauseMs
                   : pacing.InterCompilePauseMs;
    }
    if (lastFrameMs > pacing.MaxSteadyFrameMs * 0.80) {
        const uint32_t doubled = pacing.InterCompilePauseMs * 2U;
        return (pacing.BusyBackoffMs > 0U && doubled > pacing.BusyBackoffMs)
                   ? pacing.BusyBackoffMs
                   : doubled;
    }
    return pacing.InterCompilePauseMs;
}

struct BackgroundShaderUpgradeProgress {
    bool Active = false;
    bool Completed = false;
    size_t TotalJobs = 0U;
    size_t CompletedJobs = 0U;
    int Percent = -1; // -1 while scanning/loading pack, 0..99 while compiling, 100 when swapped
};

[[nodiscard]] inline std::string FormatBackgroundShaderUpgradeToastText(
    const BackgroundShaderUpgradeProgress& progress) {
    if (progress.Completed) {
        return std::string(kShaderUpgradeCompleteToast);
    }
    if (progress.TotalJobs == 0U || progress.Percent < 0) {
        return std::string(kShaderUpgradeUpdatingToast);
    }
    const int pct = progress.Percent > 99 ? 99 : progress.Percent;
    return std::string(kShaderUpgradeUpdatingToast) + " (" + std::to_string(pct) + "%)";
}

struct BackgroundShaderUpgradeConfig {
    std::filesystem::path CacheDir;
    std::filesystem::path RomfsPath;
    std::filesystem::path CodeBinPath;
    std::filesystem::path ExtraFragmentStatesPath;
    std::filesystem::path ExtraVertexBoolMasksPath;
    bool FastVertexMul = false;
    bool SlicePositionOnly = false;
    bool BiasTexcoordVForTopDownFlip = false;
    std::string UamIdentity;
    uint64_t RomfsSize = 0U;
    uint64_t CodeSize = 0U;
    uint64_t ExtraStatesFingerprint = 0U;
    uint32_t ExistingRecipeVersion = 0U;
    BackgroundShaderUpgradePacingConfig Pacing{};
    // Optional stage compiler hook (used by host unit tests; when null, uses
    // Fast::Deko3d::TryCompileGlslStageToDkshBackground on Switch).
    std::function<bool(Fast::Deko3d::ShaderStage stage,
                       std::string_view glsl,
                       std::vector<uint8_t>& outDksh,
                       bool& outBusy)>
        CompileStage;
    // Optional notification hook fired with "Updating shaders" on start and
    // "Shaders updated (restart to apply)" on verified swap completion.
    std::function<void(std::string_view toastText)> OnToast;
    bool RespectLiveUamBusy = true;
    // Hot-first background compile cap (0 = uncapped). Always retains all
    // vertex, parametric uber, extra_fragment_states, and pack_boot_prewarm jobs.
    size_t MaxBackgroundCompileJobs = 600U;
};

struct BackgroundShaderUpgradeStats {
    bool Started = false;
    bool Completed = false;
    bool SwappedToV8 = false;
    bool Cancelled = false;
    bool Failed = false;
    size_t TotalJobs = 0U;
    size_t ReusedFromExistingPack = 0U;
    size_t ResumedFromPart = 0U;
    size_t CompiledThisRun = 0U;
    size_t FailedCompiles = 0U;
    uint64_t PacingYields = 0U;
    uint64_t BusyContentionYields = 0U;
};

// Joinable, time-sliced background worker that upgrades an existing
// recipe 2..11 deko3d-fast.pack to the current fast-math recipe completely
// offline into deko3d-fast.v8.part + precompile-fast.v8.part.stamp with zero
// shared rendering mutexes, active 60 FPS frame-pacing yield gating, chunked
// SD pack reads/writes, thread-isolated dialect codegen, resumable partial
// progress, and verified atomic swap.
class BackgroundShaderPackUpgrader final {
  public:
    BackgroundShaderPackUpgrader() = default;
    ~BackgroundShaderPackUpgrader();

    BackgroundShaderPackUpgrader(const BackgroundShaderPackUpgrader&) = delete;
    BackgroundShaderPackUpgrader& operator=(const BackgroundShaderPackUpgrader&) = delete;

    bool Start(BackgroundShaderUpgradeConfig config);
    void Shutdown() noexcept;

    // Lock-free main-loop feed updated once per frame (zero mutexes).
    void NotifyFrameTiming(double dtMs,
                           bool inTransitionOrLoad,
                           bool hdPackOrAutoSaveBusy) noexcept;

    [[nodiscard]] bool IsRunning() const noexcept;
    [[nodiscard]] bool IsDone() const noexcept;
    [[nodiscard]] BackgroundShaderUpgradeStats SnapshotStats() const noexcept;
    [[nodiscard]] BackgroundShaderUpgradeProgress SnapshotProgress() const noexcept;
    [[nodiscard]] bool ConsumePendingStartToast() noexcept;
    [[nodiscard]] bool ConsumePendingCompleteToast() noexcept;

  private:
    static void SwitchWorkerEntry(void* arg);
    void WorkerMain();
    bool SleepInterruptible(uint32_t ms);
    bool IsPacingBusyNow() const noexcept;
    bool WaitUntilPacingAllowsWork();
    [[nodiscard]] uint32_t EffectiveInterCompilePauseMs() const noexcept;
    bool ReadFileBytesChunked(const std::filesystem::path& path, std::vector<uint8_t>& out);
    bool VerifyDkp1PackFileChunked(const std::filesystem::path& packPath, size_t* outCount = nullptr);
    size_t LoadPartialPrecompileLogYielded(const std::filesystem::path& partPath,
                                           std::vector<CompiledShaderBlob>& outEntries);

    BackgroundShaderUpgradeConfig mConfig{};
    BackgroundShaderUpgradePacingConfig mPacing{};
    std::chrono::steady_clock::time_point mStartTime{};
    std::mutex mWakeMutex;
    std::condition_variable mWakeCv;
    std::atomic<bool> mCancel{false};
    std::atomic<bool> mRunning{false};
    std::atomic<bool> mDone{false};
    std::atomic<bool> mStartToastFired{false};
    std::atomic<bool> mProgressReady{false};
    std::atomic<bool> mPendingStartToast{false};
    std::atomic<bool> mPendingCompleteToast{false};

    // Lock-free frame pacing state.
    std::atomic<bool> mHasFrameTiming{false};
    std::atomic<uint64_t> mLastDtMicros{0U};
    std::atomic<bool> mInTransitionOrLoad{false};
    std::atomic<bool> mHdPackOrAutoSaveBusy{false};
    std::atomic<uint32_t> mConsecutiveSteadyFrames{0U};

    // Lock-free telemetry counters.
    std::atomic<bool> mStarted{false};
    std::atomic<bool> mCompleted{false};
    std::atomic<bool> mSwappedToV8{false};
    std::atomic<bool> mCancelled{false};
    std::atomic<bool> mFailed{false};
    std::atomic<size_t> mTotalJobs{0U};
    std::atomic<size_t> mReusedFromExistingPack{0U};
    std::atomic<size_t> mResumedFromPart{0U};
    std::atomic<size_t> mCompiledThisRun{0U};
    std::atomic<size_t> mFailedCompiles{0U};
    std::atomic<uint64_t> mPacingYields{0U};
    std::atomic<uint64_t> mBusyContentionYields{0U};

#if defined(__SWITCH__)
    void* mSwitchThread = nullptr; // libnx Thread* (4 MiB stack for UAM/Mesa)
    bool mSwitchThreadStarted = false;
#else
    std::thread mHostThread;
#endif
};

// Session lifecycle hooks used by the Switch runtime window loop.
void StartArmedBackgroundShaderPackUpgradeIfAny();
void NotifyBackgroundShaderUpgradeFrameTiming(double dtMs,
                                              bool inTransitionOrLoad,
                                              bool hdPackOrAutoSaveBusy) noexcept;
[[nodiscard]] bool ConsumePendingBackgroundShaderUpgradeToast() noexcept;
[[nodiscard]] bool ConsumePendingBackgroundShaderUpgradeCompleteToast() noexcept;
[[nodiscard]] BackgroundShaderUpgradeProgress QueryBackgroundShaderUpgradeProgress() noexcept;
void ShutdownBackgroundShaderPackUpgrade() noexcept;

} // namespace Sm3dlNativeGame
