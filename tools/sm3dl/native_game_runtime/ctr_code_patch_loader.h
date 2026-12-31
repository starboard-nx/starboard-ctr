#pragma once

// Title-agnostic side-by-side dual-payload code patch planner for starboard-ctr.
//
// Layout contract (matching starboard-recomp):
// - Vanilla (always preserved):
//     <gameDir>/code.bin
//     <gameDir>/exheader.bin
//     <gameDir>/<plugin_filename>
//     <gameDir>/<process_manifest_filename>
// - Optional side-by-side patch slot:
//     <gameDir>/patches/code_patch/code.bin
//     <gameDir>/patches/code_patch/exheader.bin
//     <gameDir>/patches/code_patch/<plugin_filename>
//     <gameDir>/patches/code_patch/<process_manifest_filename>
//     <gameDir>/patches/code_patch/patch.json   (optional metadata)
//     <gameDir>/patches/code_patch/romfs/...    (optional companion RomFS overlay)
//     <gameDir>/patches/code_patch/textures/... (optional patch-scoped texture packs)
// - Optional dual-variant HD HUD companion patch slot:
//     <gameDir>/patches/code_patch_hdhud/...    (same slot layout; selected when
//                                                code_patch_enabled=1 and
//                                                code_patch_hd_hud=1, or automatically
//                                                when only code_patch_hdhud/ exists)
// - Toggle files:
//     config/code_patch_enabled ("1" = patch active, "0"/absent = vanilla)
//     config/code_patch_hd_hud  ("1" = HD HUD slot, "0"/absent = base slot when both exist)

#include <cctype>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

namespace Sm3dlNativeGame {

[[nodiscard]] inline bool ParseCodePatchEnabledConfig(
    std::optional<std::string_view> content) noexcept {
    if (!content.has_value()) {
        return false;
    }
    std::string_view sv = *content;
    const size_t nl = sv.find_first_of("\r\n");
    if (nl != std::string_view::npos) {
        sv = sv.substr(0U, nl);
    }
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t')) {
        sv.remove_prefix(1U);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t')) {
        sv.remove_suffix(1U);
    }
    if (sv.empty()) {
        return false;
    }
    const auto is = [&](std::string_view token) noexcept -> bool {
        if (sv.size() != token.size()) {
            return false;
        }
        for (size_t i = 0U; i < token.size(); ++i) {
            const char c = sv[i];
            const char lower =
                (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
            if (lower != token[i]) {
                return false;
            }
        }
        return true;
    };
    return is("1") || is("true") || is("on") || is("yes");
}

struct CtrCodePatchResolveInputs {
    std::filesystem::path VanillaGameDir;
    std::string_view ManifestFilename{};
    std::string_view PluginFilename{};
    bool ConfigEnabled = false;
    bool RequirePluginFile = true;
    // Parsed from config/code_patch_hd_hud (default false when both base
    // patches/code_patch/ and companion patches/code_patch_hdhud/ exist).
    bool HdHudConfigEnabled = false;
};

struct CtrCodePatchPlan {
    bool Available = false;
    bool Active = false;
    // True when <gameDir>/patches/code_patch_hdhud/ is a valid installed slot.
    bool HdHudAvailable = false;
    // True when BOTH patches/code_patch/ AND patches/code_patch_hdhud/ are
    // installed so HD HUD can be toggled cleanly inside Display -> HD textures.
    bool HdHudToggleable = false;
    // True when Active == true and either patches/code_patch_hdhud/ is active
    // or a single-slot patches/code_patch/ carries variant == "hd_hud".
    bool HdHudActive = false;
    std::filesystem::path BaseGameDir;
    std::filesystem::path ManifestPath;
    std::filesystem::path PluginPath;
    std::filesystem::path CodeBinPath;
    // Populated ONLY when Active == true and the active patch slot's romfs/
    // exists as a directory (layered below user mods/).
    std::filesystem::path CompanionRomFsDir;
    // Populated ONLY when Active == true with any existing patch-scoped
    // textures/ roots (e.g. patches/code_patch/textures/ and active slot's
    // textures/) so companion texture packs appear only while the patch is On.
    std::vector<std::filesystem::path> CompanionTextureDirs;
    // Optional metadata from the selected patch slot's patch.json.
    std::string PatchName;
    std::string PatchVariant;
    bool HasRomFsFlag = false;
};

[[nodiscard]] inline std::string ResolveCodePatchSettingLabel(
    std::string_view titleSettingLabel, std::string_view patchJsonName) {
    if (!titleSettingLabel.empty() && titleSettingLabel != "Code Patch") {
        return std::string(titleSettingLabel);
    }
    if (!patchJsonName.empty()) {
        return std::string(patchJsonName);
    }
    return titleSettingLabel.empty() ? std::string("Code Patch")
                                     : std::string(titleSettingLabel);
}

[[nodiscard]] inline CtrCodePatchPlan ResolveCtrCodePatchPlan(
    const CtrCodePatchResolveInputs& in) {
    CtrCodePatchPlan plan{};
    plan.BaseGameDir = in.VanillaGameDir;
    if (!in.ManifestFilename.empty()) {
        plan.ManifestPath = in.VanillaGameDir / std::filesystem::path(in.ManifestFilename);
    }
    if (!in.PluginFilename.empty()) {
        plan.PluginPath = in.VanillaGameDir / std::filesystem::path(in.PluginFilename);
    }
    plan.CodeBinPath = in.VanillaGameDir / "code.bin";

    if (in.VanillaGameDir.empty() || in.ManifestFilename.empty()) {
        return plan;
    }

    const auto isValidSlot = [&](const std::filesystem::path& dir) -> bool {
        const std::filesystem::path manifest =
            dir / std::filesystem::path(in.ManifestFilename);
        const std::filesystem::path plugin =
            in.PluginFilename.empty()
                ? std::filesystem::path{}
                : (dir / std::filesystem::path(in.PluginFilename));
        std::error_code ec;
        if (!std::filesystem::is_regular_file(manifest, ec) || ec) {
            return false;
        }
        if (in.RequirePluginFile) {
            ec.clear();
            if (plugin.empty() || !std::filesystem::is_regular_file(plugin, ec) || ec) {
                return false;
            }
        }
        return true;
    };

    const auto readPatchMetadata = [](const std::filesystem::path& dir,
                                      std::string& nameOut,
                                      std::string& variantOut,
                                      bool& hasRomFsOut) {
        const std::filesystem::path patchJsonPath = dir / "patch.json";
        std::error_code ec;
        if (!std::filesystem::is_regular_file(patchJsonPath, ec) || ec) {
            return;
        }
        try {
            if (std::ifstream metaStream(patchJsonPath); metaStream) {
                const auto meta = nlohmann::json::parse(metaStream, nullptr, false);
                if (meta.is_object()) {
                    if (const auto it = meta.find("name");
                        it != meta.end() && it->is_string()) {
                        nameOut = it->get<std::string>();
                    }
                    if (const auto it = meta.find("variant");
                        it != meta.end() && it->is_string()) {
                        variantOut = it->get<std::string>();
                    }
                    if (const auto it = meta.find("has_romfs");
                        it != meta.end() && it->is_boolean()) {
                        hasRomFsOut = it->get<bool>();
                    }
                }
            }
        } catch (...) {
        }
    };

    const std::filesystem::path baseDir =
        in.VanillaGameDir / "patches" / "code_patch";
    const std::filesystem::path hdHudDir =
        in.VanillaGameDir / "patches" / "code_patch_hdhud";

    const bool hasBase = isValidSlot(baseDir);
    const bool hasHdHud = isValidSlot(hdHudDir);
    if (!hasBase && !hasHdHud) {
        return plan;
    }

    plan.Available = true;
    plan.HdHudAvailable = hasHdHud;
    plan.HdHudToggleable = hasBase && hasHdHud;

    const bool useHdHudSlot = hasHdHud && (!hasBase || in.HdHudConfigEnabled);
    const std::filesystem::path& selectedDir = useHdHudSlot ? hdHudDir : baseDir;

    readPatchMetadata(selectedDir, plan.PatchName, plan.PatchVariant, plan.HasRomFsFlag);
    if (plan.PatchName.empty() && hasBase && selectedDir != baseDir) {
        std::string fallbackVariant;
        bool fallbackHasRomFs = false;
        readPatchMetadata(baseDir, plan.PatchName, fallbackVariant, fallbackHasRomFs);
    }

    if (!in.ConfigEnabled) {
        return plan;
    }

    plan.Active = true;
    plan.HdHudActive = useHdHudSlot || (plan.PatchVariant == "hd_hud");
    plan.ManifestPath = selectedDir / std::filesystem::path(in.ManifestFilename);
    if (!in.PluginFilename.empty()) {
        plan.PluginPath = selectedDir / std::filesystem::path(in.PluginFilename);
    }
    const std::filesystem::path patchCodeBin = selectedDir / "code.bin";
    std::error_code ec;
    if (std::filesystem::is_regular_file(patchCodeBin, ec) && !ec) {
        plan.CodeBinPath = patchCodeBin;
    }
    const std::filesystem::path patchRomFsDir = selectedDir / "romfs";
    ec.clear();
    if (std::filesystem::is_directory(patchRomFsDir, ec) && !ec) {
        plan.CompanionRomFsDir = patchRomFsDir;
    }

    const auto maybePushTextureDir = [&](const std::filesystem::path& dir) {
        const std::filesystem::path texDir = (dir / "textures").lexically_normal();
        std::error_code texEc;
        if (!std::filesystem::is_directory(texDir, texEc) || texEc) {
            return;
        }
        for (const auto& existing : plan.CompanionTextureDirs) {
            if (existing == texDir) {
                return;
            }
        }
        plan.CompanionTextureDirs.push_back(texDir);
    };
    maybePushTextureDir(selectedDir);
    if (selectedDir != baseDir) {
        maybePushTextureDir(baseDir);
    }
    return plan;
}

// Resolves the base vanilla code.bin for shader precompile stamp checks so
// toggling an optional code patch ON/OFF never invalidates shadercache/.
// Falls back to manifestDir/code.bin only if baseGameDir/code.bin is absent.
[[nodiscard]] inline std::filesystem::path ResolveShaderPrecompileCodeBinPath(
    const std::filesystem::path& baseGameDir,
    const std::filesystem::path& manifestDir) {
    if (!baseGameDir.empty()) {
        const std::filesystem::path baseCodeBin = baseGameDir / "code.bin";
        std::error_code ec;
        if (std::filesystem::is_regular_file(baseCodeBin, ec) && !ec) {
            return baseCodeBin;
        }
    }
    if (!manifestDir.empty()) {
        return manifestDir / "code.bin";
    }
    return baseGameDir.empty() ? std::filesystem::path{} : (baseGameDir / "code.bin");
}

} // namespace Sm3dlNativeGame
