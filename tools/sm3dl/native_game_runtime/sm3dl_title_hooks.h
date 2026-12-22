#pragma once

// Super Mario 3D Land title hook registration for starboard-ctr.

#include "ctr_title_profile.h"
#include "starboard_title_hooks.h"

namespace Sm3dlNativeGame {

[[nodiscard]] inline StarboardCtr::TitleHooks MakeSm3dlTitleHooks() noexcept {
    StarboardCtr::TitleHooks hooks{};
    hooks.Identity.Slug = "sm3dl";
    hooks.Identity.DisplayName = "Super Mario 3D Land";
    hooks.Identity.AppId = "sm3dl_native_game";
    hooks.Identity.ConfigFilename = "sm3dl_native_game.json";
    hooks.Identity.ControlsConfigFilename = "sm3dl_controls.json";
    hooks.Identity.UiProfile = "sm3dl";
    hooks.Identity.SwitchRootDir = "sdmc:/switch/sm3dl";
    hooks.Identity.NroFilename = "sm3dl.nro";
    hooks.Identity.PluginFilename = "sm3dl_title_aot.so";
    hooks.Identity.WindowsPluginFilename = "sm3dl_title_aot.dll";
    hooks.Identity.ProcessManifestFilename = "sm3dl_native_process_manifest.json";
    hooks.Identity.DefaultUpdaterManifestUrl =
        "https://github.com/starboard-nx/sm3dl-switch/releases/latest/download/sm3dl-switch-release.json";
    hooks.Identity.PcSetupToolName = "sm3dl-switch-setup";
    hooks.Identity.GameFontArchive = "LocalizedData/EuEnglish/LayoutData/Font.szs";
    // North America, Japan, Korea, Taiwan, and China store the same font files
    // under their own LocalizedData folders.
    hooks.Identity.GameFontArchiveFallbacks = {
        "LocalizedData/UsEnglish/LayoutData/Font.szs",
        "LocalizedData/JpJapanese/LayoutData/Font.szs",
        "LocalizedData/KrKorean/LayoutData/Font.szs",
        "LocalizedData/TwTradChinese/LayoutData/Font.szs",
        "LocalizedData/CnSimpChinese/LayoutData/Font.szs",
        {}};
    hooks.Identity.TitleFontName = "MarioFont32.bcfnt";
    hooks.Identity.TextFontName = "MessageFont18.bcfnt";
    hooks.Identity.SmallFontName = "MessageFont14.bcfnt";
    hooks.SelectProfile = &SelectCtrTitleProfile;
    hooks.EnableRightEyeSkip = true;
    hooks.EnableWidescreenFrustum = true;
    hooks.UseNw4cViewMatrixUniforms = true;
    return hooks;
}

inline void RegisterSm3dlTitleHooks() noexcept {
    StarboardCtr::SetTitleHooks(MakeSm3dlTitleHooks());
}

} // namespace Sm3dlNativeGame
