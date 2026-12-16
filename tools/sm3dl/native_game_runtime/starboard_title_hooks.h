#pragma once

// Reusable title-identity and hook seam for starboard-ctr (3DS-on-Switch runtime).
//
// Keeps game-specific identifiers, Switch SD card paths, updater URLs, font
// archive paths, and title policies out of the shared CTR/PICA/deko3d runtime
// while preserving zero hot-path overhead and 100% ABI compatibility
// (SM3DL_TITLE_WHOLE_AOT_ABI_VERSION = 2, WriteObservationAbiVersion = 3).

#include "ctr_title_profile.h"
#include "starboard_hd_rumble.h"

#include <array>
#include <optional>
#include <span>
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

[[nodiscard]] constexpr uint32_t PackRgba32(uint8_t r, uint8_t g, uint8_t b, uint8_t a = 255U) noexcept {
    return static_cast<uint32_t>(r) | (static_cast<uint32_t>(g) << 8U) | (static_cast<uint32_t>(b) << 16U) |
           (static_cast<uint32_t>(a) << 24U);
}

struct SettingsMenuTheme {
    // Packed RGBA8888 (R in low byte, A in high byte — matches IM_COL32).
    // Defaults match SM3DL's yellow card menus with MarioFont32 glyphs.
    uint32_t Dim = PackRgba32(0, 0, 0, 110);
    uint32_t Shadow = PackRgba32(60, 30, 0, 90);
    uint32_t Rim = PackRgba32(255, 255, 255, 255);
    uint32_t Panel = PackRgba32(255, 206, 28, 250);
    uint32_t PanelLight = PackRgba32(255, 222, 92, 250);
    uint32_t Button = PackRgba32(255, 238, 128, 255);
    uint32_t ButtonSelected = PackRgba32(255, 255, 255, 255);
    uint32_t SelectRim = PackRgba32(236, 112, 0, 255);
    uint32_t TitleText = PackRgba32(255, 255, 255, 255);
    uint32_t Text = PackRgba32(128, 60, 0, 255);
    uint32_t SelectedText = PackRgba32(128, 60, 0, 255);
    uint32_t NoteText = PackRgba32(128, 60, 0, 255);
    uint32_t AccentOn = PackRgba32(52, 176, 52, 255);
    uint32_t AccentOff = PackRgba32(150, 146, 136, 255);
    uint32_t AccentOther = PackRgba32(40, 120, 232, 255);
    uint32_t TabInactive = PackRgba32(236, 178, 12, 225);
    uint32_t TabInactiveText = PackRgba32(138, 68, 0, 230);
    uint32_t Divider = PackRgba32(214, 146, 0, 145);
    // True only when TitleFontName is MarioFont32 (']' arrow and '$' A-button).
    bool UseMarioFontIcons = true;
    // Double-draw thin game message fonts (like SM3DL MessageFont18) for legibility.
    bool BoldGameBodyFont = true;
    bool TitleDropShadow = false;
};

struct TitleHooks {
    TitleIdentity Identity{};
    SettingsMenuTheme MenuTheme{};
    Sm3dlNativeGame::CtrTitleProfile (*SelectProfile)(std::optional<uint64_t>) =
        &Sm3dlNativeGame::SelectCtrTitleProfile;
    void (*InstallGraphicsDefaults)() = nullptr;
    bool EnableRightEyeSkip = true;
    bool EnableWidescreenFrustum = false;
    bool Native60Hz = false;
    bool UseNw4cViewMatrixUniforms = true;
    // Show Mii selection / Switch Mii Editor controls in the L3 + R3 settings menu.
    bool ShowMiiSettings = true;
    // Show optional Super Mario 3D Land Cheats category (all rows off by default).
    bool EnableSm3dlCheats = false;
    // Optional sorted table of (64-bit DSP waveform hash -> tactile HD Rumble
    // preset) rules for this title. Empty by default.
    std::span<const DspHapticRule> DspHaptics{};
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
