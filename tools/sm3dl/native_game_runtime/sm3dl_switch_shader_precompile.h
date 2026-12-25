#pragma once

#include "fast/backends/gfx_deko3d_shader_pack.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace Sm3dlNativeGame {

inline constexpr uint32_t kSwitchShaderPrecompileRecipeVersion = 8U;
inline constexpr uint32_t kSwitchShaderPrecompileFastV8RecipeVersion = 8U;
// Minimum recipe version accepted without forcing a blocking boot recompile on
// existing installations. Keeping this at 2U guarantees users updating from
// earlier releases (e.g. recipe=2 or recipe=6 packs) boot instantaneously
// while matching their on-disk pack's fast-math dialect.
inline constexpr uint32_t kSwitchShaderPrecompileMinCompatibleRecipeVersion = 2U;
inline constexpr uint32_t kSwitchShaderPrecompileFastCodegenMinVersion = 2U;
// Hard upper bound (seconds) on blocking boot-time shader precompile when
// updating an installation that already has a valid DKP1 shader pack on SD.
// Fresh first-time setups with no existing pack remain uncapped (0.0) and
// resumable via .part logs.
inline constexpr double kMaxUpdatePrecompileWallSeconds = 15.0;

enum class FastMathV8Override : uint8_t {
    Auto = 0,
    ForceLegacyV7 = 1, // config/shader_fast_v8 = 0
    ForceV8 = 2,       // config/shader_fast_v8 = 1
};

struct PrecompileBootBudget {
    bool IsUpdate = false;
    double MaxWallSeconds = 0.0; // 0.0 = uncapped (fresh first-time setup)
};

[[nodiscard]] constexpr uint32_t EffectiveMinCompatibleShaderRecipeVersion(
    uint32_t titleMinCompatibleRecipeVersion,
    bool fastMath,
    bool forceFastV8Upgrade = false) noexcept {
    if (fastMath && forceFastV8Upgrade) {
        return titleMinCompatibleRecipeVersion > kSwitchShaderPrecompileFastV8RecipeVersion
                   ? titleMinCompatibleRecipeVersion
                   : kSwitchShaderPrecompileFastV8RecipeVersion;
    }
    if (titleMinCompatibleRecipeVersion != 0U) {
        return titleMinCompatibleRecipeVersion;
    }
    return kSwitchShaderPrecompileMinCompatibleRecipeVersion;
}

// Selects whether runtime fast-math fragment codegen uses Maxwell v8 GLSL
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

[[nodiscard]] constexpr PrecompileBootBudget ComputePrecompileBootBudget(
    bool hasValidExistingPack) noexcept {
    if (hasValidExistingPack) {
        return {true, kMaxUpdatePrecompileWallSeconds};
    }
    return {false, 0.0};
}

[[nodiscard]] constexpr bool ShouldStopPrecompileForBudget(
    const PrecompileBootBudget& budget, double elapsedSeconds) noexcept {
    return budget.MaxWallSeconds > 0.0 && elapsedSeconds >= budget.MaxWallSeconds;
}

struct StaticPrecompileShaderJob {
    Fast::Deko3d::ShaderStage Stage = Fast::Deko3d::ShaderStage::Fragment;
    uint64_t Key = 0U;
    uint32_t PriorityWeight = 0U;
    std::string Glsl;
};

struct StaticPrecompileExtractionStats {
    size_t SzsArchivesScanned = 0U;
    size_t CgfxFilesScanned = 0U;
    size_t ModelsScanned = 0U;
    size_t MaterialsScanned = 0U;
    size_t UniqueVertexJobs = 0U;
    size_t UniqueFragmentJobs = 0U;
    size_t GenerationFailures = 0U;
    bool FoundCodeBinEftTable = false;
};

struct CompiledShaderBlob {
    Fast::Deko3d::ShaderStage Stage = Fast::Deko3d::ShaderStage::Fragment;
    uint64_t Key = 0U;
    std::vector<uint8_t> Dksh;
};

// Scans the user's legally dumped romfs.bin (or extracted romfs folder) and
// code.bin to collect the static set of PICA vertex and fragment GLSL 4.3
// stages (deduplicated by Fast::Deko3d::ShaderTextKey). Runs identically on
// host (for unit tests) and Switch.
bool ExtractStaticSm3dlShaders(const std::filesystem::path& romfsPath,
                               const std::filesystem::path& codeBinPath,
                               std::vector<StaticPrecompileShaderJob>& outJobs,
                               StaticPrecompileExtractionStats* outStats = nullptr,
                               std::string* error = nullptr);

// Writes a DKP1 shader pack atomically (temporary file + rename, handling
// Horizon's EEXIST). Entries are sorted by unique Key and validated with
// DkshLayoutValid and DkshPerWarpScratchBytes <= kPerWarpScratchBytes.
bool WriteDeko3dShaderPack(const std::filesystem::path& packPath,
                           std::vector<CompiledShaderBlob> entries,
                           size_t* writtenCount = nullptr,
                           std::string* error = nullptr);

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

// Orders pending precompile jobs so update-capped compiles always build
// fallback parametric uber shaders and vertex shaders first, then highest
// frequency specialized fragments.
void OrderPendingPrecompileJobs(std::vector<const StaticPrecompileShaderJob*>& pending,
                                bool prioritizeForUpdateCap) noexcept;

// Builds the deterministic stamp string identifying the compiler, fast-math
// mode, recipe version, and game dump file sizes.
[[nodiscard]] std::string BuildShaderPrecompileStamp(std::string_view uamIdentity,
                                                     bool fastMath,
                                                     uint64_t romfsSize,
                                                     uint64_t codeSize,
                                                     uint32_t recipeVersion = kSwitchShaderPrecompileRecipeVersion);

// Returns true when a previous stamp came from the same UAM compiler and
// fast-math mode so an existing DKP1 pack's entries can be reused across
// recipe-version upgrades.
[[nodiscard]] bool ShaderPrecompileStampMatchesCompiler(std::string_view stamp,
                                                        std::string_view uamIdentity,
                                                        bool fastMath);

// Returns true when an existing stamp matches the compiler, fast-math mode,
// and game dump sizes with a recipe version in [minCompatibleRecipeVersion,
// currentRecipeVersion] so OTA updates can skip re-scanning RomFS entirely.
// Passing 0 for minCompatibleRecipeVersion requires an exact match.
[[nodiscard]] bool ShaderPrecompileStampIsCompatible(
    std::string_view stamp,
    std::string_view uamIdentity,
    bool fastMath,
    uint64_t romfsSize,
    uint64_t codeSize,
    uint32_t minCompatibleRecipeVersion,
    uint32_t currentRecipeVersion = kSwitchShaderPrecompileRecipeVersion);

// Estimates remaining precompile seconds accounting for vertex stages being
// substantially heavier than fragment stages (~4x on Switch A57) so the initial
// ETA does not overestimate by 4x while compiling the opening vertex batch.
[[nodiscard]] double EstimatePrecompileRemainingSeconds(size_t doneVert,
                                                        size_t remVert,
                                                        double vertElapsedSec,
                                                        size_t doneFrag,
                                                        size_t remFrag,
                                                        double fragElapsedSec) noexcept;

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

} // namespace Sm3dlNativeGame
