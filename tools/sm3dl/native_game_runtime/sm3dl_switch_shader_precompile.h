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
// Minimum compatible recipe version for fast-math packs (deko3d-fast.pack):
// v8 changes specialized fast-math fragment codegen (hardware early_fragment_tests,
// branchless lighting/LUT decode, FFMA fusion), so older fast packs must rebuild
// incrementally on boot (reusing unchanged vertex + uber shaders from the old pack).
inline constexpr uint32_t kSwitchShaderPrecompileFastCodegenMinVersion = 8U;

[[nodiscard]] constexpr uint32_t EffectiveMinCompatibleShaderRecipeVersion(
    uint32_t titleMinCompatibleRecipeVersion, bool fastMath) noexcept {
    if (!fastMath) {
        return titleMinCompatibleRecipeVersion;
    }
    if (titleMinCompatibleRecipeVersion == 0U ||
        titleMinCompatibleRecipeVersion < kSwitchShaderPrecompileFastCodegenMinVersion) {
        return kSwitchShaderPrecompileFastCodegenMinVersion;
    }
    return titleMinCompatibleRecipeVersion;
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
