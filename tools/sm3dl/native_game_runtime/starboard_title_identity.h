#pragma once

// Lightweight title-identity header for starboard-ctr.
//
// Translation units that only need the active title's slug, display name,
// Switch SD card paths, updater URL, or font names include this header instead
// of the full `starboard_title_hooks.h`, keeping hook/settings/overlay edits
// from recompiling the PICA/AOT runtime.

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace StarboardCtr {

struct TitleIdentity {
    std::string_view Slug = "sm3dl";
    std::string_view DisplayName = "Super Mario 3D Land";
    std::string_view AppId = "sm3dl_native_game";
    std::string_view ConfigFilename = "sm3dl_native_game.json";
    std::string_view ControlsConfigFilename = "sm3dl_controls.json";
    std::string_view UiProfile = "sm3dl";
    std::string_view SwitchRootDir = "sdmc:/switch/sm3dl";
    std::string_view NroFilename = "sm3dl.nro";
    std::string_view PluginFilename = "sm3dl_title_aot.so";
    std::string_view WindowsPluginFilename = "sm3dl_title_aot.dll";
    std::string_view ProcessManifestFilename = "sm3dl_native_process_manifest.json";
    // Display label for the optional side-by-side code patch toggle in Settings
    // (shown only when game/patches/code_patch/ is installed).
    std::string_view CodePatchSettingLabel = "Code Patch";
    std::string_view DefaultUpdaterManifestUrl =
        "https://github.com/starboard-nx/sm3dl-switch/releases/latest/download/sm3dl-switch-release.json";
    // Optional explicit pre-release OTA manifest URL. When empty, Starboard
    // derives /releases/download/prerelease/<file> from DefaultUpdaterManifestUrl.
    std::string_view DefaultPrereleaseManifestUrl{};
    std::string_view PcSetupToolName = "sm3dl-switch-setup";
    std::string_view GameFontArchive = "LocalizedData/EuEnglish/LayoutData/Font.szs";
    // The same archive in the title's other releases, tried in order when the
    // RomFS has no GameFontArchive (another region has other LocalizedData folders).
    std::array<std::string_view, 6> GameFontArchiveFallbacks{
        "LocalizedData/UsEnglish/LayoutData/Font.szs",
        "LocalizedData/JpJapanese/LayoutData/Font.szs",
        "LocalizedData/KrKorean/LayoutData/Font.szs",
        "LocalizedData/TwTradChinese/LayoutData/Font.szs",
        "LocalizedData/CnSimpChinese/LayoutData/Font.szs",
        {}};
    std::string_view TitleFontName = "MarioFont32.bcfnt";
    std::string_view TextFontName = "MessageFont18.bcfnt";
    std::string_view SmallFontName = "MessageFont14.bcfnt";
    // Minimum existing shader precompile recipe version accepted without
    // re-scanning RomFS on OTA updates. 0 requires an exact match to
    // kSwitchShaderPrecompileRecipeVersion.
    uint32_t MinCompatibleShaderRecipeVersion = 0U;
    // Canonicalize vertex-shader pica_normquat into a single-hemisphere
    // normal-only quaternion when lighting does not use bump mapping or
    // tangent input, avoiding antipodal quaternion interpolation seams
    // without modifying fragment shaders.
    bool CanonicalizeVertexNormalQuaternion = true;
    // Restore exact bottom-up PICA200 half-open texel boundary semantics
    // (H - 1 - floor(v * H)) under top-down texture upload + (1.0 - v) by
    // adding +2^-15 to mapped vertex texcoord V outputs so exact integer
    // boundaries k/H on included quad edges never bleed +1 texel into the
    // adjacent sprite row below.
    bool ExactPicaBottomUpTexcoordV = false;

    // GameFontArchive, then each non-empty fallback.
    [[nodiscard]] std::vector<std::string_view> GameFontArchives() const {
        std::vector<std::string_view> out;
        if (!GameFontArchive.empty()) {
            out.push_back(GameFontArchive);
        }
        for (const std::string_view fallback : GameFontArchiveFallbacks) {
            if (!fallback.empty()) {
                out.push_back(fallback);
            }
        }
        return out;
    }

    [[nodiscard]] std::string SwitchPath(std::string_view rel) const {
        std::string out;
        out.reserve(SwitchRootDir.size() + 1U + rel.size());
        out.append(SwitchRootDir);
        out.push_back('/');
        out.append(rel);
        return out;
    }

    [[nodiscard]] std::string SwitchConfigDir() const {
        return SwitchPath("config/");
    }

    [[nodiscard]] std::string SwitchConfigDirNoSlash() const {
        return SwitchPath("config");
    }

    // Path relative to libnx's sdmc FsFileSystem root (strips leading "sdmc:").
    [[nodiscard]] std::string SwitchSdmcFsPath(std::string_view rel) const {
        std::string_view root = SwitchRootDir;
        if (root.starts_with("sdmc:")) {
            root.remove_prefix(5U);
        }
        std::string out;
        out.reserve(root.size() + 1U + rel.size());
        out.append(root);
        out.push_back('/');
        out.append(rel);
        return out;
    }

    [[nodiscard]] std::string SwitchConfigPath(std::string_view file) const {
        std::string out;
        out.reserve(SwitchRootDir.size() + 8U + file.size());
        out.append(SwitchRootDir);
        out.append("/config/");
        out.append(file);
        return out;
    }

    [[nodiscard]] std::string SwitchLogPath(std::string_view file) const {
        std::string out;
        out.reserve(SwitchRootDir.size() + 6U + file.size());
        out.append(SwitchRootDir);
        out.append("/logs/");
        out.append(file);
        return out;
    }

    [[nodiscard]] std::string SwitchDefaultNroPath() const {
        return SwitchPath(NroFilename);
    }

    [[nodiscard]] std::string SwitchDefaultPluginPath() const {
        std::string out;
        out.reserve(SwitchRootDir.size() + 6U + PluginFilename.size());
        out.append(SwitchRootDir);
        out.append("/game/");
        out.append(PluginFilename);
        return out;
    }

    [[nodiscard]] std::string SwitchProcessManifestPath() const {
        std::string out;
        out.reserve(SwitchRootDir.size() + 6U + ProcessManifestFilename.size());
        out.append(SwitchRootDir);
        out.append("/game/");
        out.append(ProcessManifestFilename);
        return out;
    }
};

namespace detail {

inline TitleIdentity& MutableTitleIdentity() noexcept {
    static TitleIdentity identity{};
    return identity;
}

} // namespace detail

inline void SetTitleIdentity(const TitleIdentity& identity) noexcept {
    detail::MutableTitleIdentity() = identity;
}

[[nodiscard]] inline const TitleIdentity& GetTitleIdentity() noexcept {
    return detail::MutableTitleIdentity();
}

} // namespace StarboardCtr
