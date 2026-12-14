#pragma once

// Reusable title-identity and hook seam for starboard-ctr (3DS-on-Switch runtime).
//
// Keeps game-specific identifiers, Switch SD card paths, updater URLs, font
// archive paths, and title policies out of the shared CTR/PICA/deko3d runtime
// while preserving zero hot-path overhead and 100% ABI compatibility
// (SM3DL_TITLE_WHOLE_AOT_ABI_VERSION = 2, WriteObservationAbiVersion = 3).

#include "ctr_title_profile.h"

#include <array>
#include <optional>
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
    std::string_view DefaultUpdaterManifestUrl =
        "https://github.com/starboard-nx/sm3dl-switch/releases/latest/download/sm3dl-switch-release.json";
    std::string_view PcSetupToolName = "sm3dl-switch-setup";
    std::string_view GameFontArchive = "LocalizedData/EuEnglish/LayoutData/Font.szs";
    // The same archive in the title's other releases, tried in order when the
    // RomFS has no GameFontArchive (another region has other LocalizedData folders).
    std::array<std::string_view, 3> GameFontArchiveFallbacks{
        "LocalizedData/UsEnglish/LayoutData/Font.szs",
        "LocalizedData/JpJapanese/LayoutData/Font.szs",
        {}};
    std::string_view TitleFontName = "MarioFont32.bcfnt";
    std::string_view TextFontName = "MessageFont18.bcfnt";
    std::string_view SmallFontName = "MessageFont14.bcfnt";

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

struct TitleHooks {
    TitleIdentity Identity{};
    Sm3dlNativeGame::CtrTitleProfile (*SelectProfile)(std::optional<uint64_t>) =
        &Sm3dlNativeGame::SelectCtrTitleProfile;
    void (*InstallGraphicsDefaults)() = nullptr;
    bool EnableRightEyeSkip = true;
    bool EnableWidescreenFrustum = false;
    bool UseNw4cViewMatrixUniforms = true;
};

namespace detail {

inline TitleHooks& MutableTitleHooks() noexcept {
    static TitleHooks hooks{};
    return hooks;
}

} // namespace detail

inline void SetTitleHooks(const TitleHooks& hooks) noexcept {
    detail::MutableTitleHooks() = hooks;
}

[[nodiscard]] inline const TitleHooks& GetTitleHooks() noexcept {
    return detail::MutableTitleHooks();
}

} // namespace StarboardCtr
