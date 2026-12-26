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
// - Toggle file: config/code_patch_enabled ("1" = patch slot, "0"/absent = vanilla).

#include <cctype>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>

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
};

struct CtrCodePatchPlan {
    bool Available = false;
    bool Active = false;
    std::filesystem::path BaseGameDir;
    std::filesystem::path ManifestPath;
    std::filesystem::path PluginPath;
    std::filesystem::path CodeBinPath;
    // Populated ONLY when Active == true and <gameDir>/patches/code_patch/romfs
    // exists as a directory (layered below user mods/).
    std::filesystem::path CompanionRomFsDir;
    // Optional metadata from patches/code_patch/patch.json.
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

    const std::filesystem::path patchDir =
        in.VanillaGameDir / "patches" / "code_patch";
    const std::filesystem::path patchManifest =
        patchDir / std::filesystem::path(in.ManifestFilename);
    const std::filesystem::path patchPlugin =
        in.PluginFilename.empty()
            ? std::filesystem::path{}
            : (patchDir / std::filesystem::path(in.PluginFilename));

    std::error_code ec;
    const bool hasPatchManifest =
        std::filesystem::is_regular_file(patchManifest, ec) && !ec;
    ec.clear();
    const bool hasPatchPlugin =
        !in.RequirePluginFile ||
        (!patchPlugin.empty() && std::filesystem::is_regular_file(patchPlugin, ec) && !ec);

    if (!hasPatchManifest || !hasPatchPlugin) {
        return plan;
    }

    plan.Available = true;

    // Optional metadata file: patches/code_patch/patch.json.
    const std::filesystem::path patchJsonPath = patchDir / "patch.json";
    ec.clear();
    if (std::filesystem::is_regular_file(patchJsonPath, ec) && !ec) {
        try {
            if (std::ifstream metaStream(patchJsonPath); metaStream) {
                const auto meta = nlohmann::json::parse(metaStream, nullptr, false);
                if (meta.is_object()) {
                    if (const auto it = meta.find("name");
                        it != meta.end() && it->is_string()) {
                        plan.PatchName = it->get<std::string>();
                    }
                    if (const auto it = meta.find("variant");
                        it != meta.end() && it->is_string()) {
                        plan.PatchVariant = it->get<std::string>();
                    }
                    if (const auto it = meta.find("has_romfs");
                        it != meta.end() && it->is_boolean()) {
                        plan.HasRomFsFlag = it->get<bool>();
                    }
                }
            }
        } catch (...) {
        }
    }

    if (!in.ConfigEnabled) {
        return plan;
    }

    plan.Active = true;
    plan.ManifestPath = patchManifest;
    if (!patchPlugin.empty()) {
        plan.PluginPath = patchPlugin;
    }
    const std::filesystem::path patchCodeBin = patchDir / "code.bin";
    ec.clear();
    if (std::filesystem::is_regular_file(patchCodeBin, ec) && !ec) {
        plan.CodeBinPath = patchCodeBin;
    }
    const std::filesystem::path patchRomFsDir = patchDir / "romfs";
    ec.clear();
    if (std::filesystem::is_directory(patchRomFsDir, ec) && !ec) {
        plan.CompanionRomFsDir = patchRomFsDir;
    }
    return plan;
}

} // namespace Sm3dlNativeGame
