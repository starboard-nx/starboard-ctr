#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include <nlohmann/json_fwd.hpp>

#include "sm3dl_demo_host_types.h"
#include "sm3dl_native_control_config.h"
#include "sm3dl_native_frame_rate.h"
#include "starboard_title_identity.h"

namespace Sm3dlNativeGame {
enum class Sm3dlUiProfile : uint8_t {
    Sm3dl = 0,
};
inline const char* Sm3dlUiProfileName(Sm3dlUiProfile) noexcept {
    const auto profile = StarboardCtr::GetTitleIdentity().UiProfile;
    return profile.empty() ? "sm3dl" : profile.data();
}
inline bool ParseSm3dlUiProfile(const std::string& text, Sm3dlUiProfile* out) noexcept {
    const auto& id = StarboardCtr::GetTitleIdentity();
    if (text == "sm3dl" || text == "native" || text == "default" ||
        (!id.UiProfile.empty() && text == id.UiProfile) ||
        (!id.Slug.empty() && text == id.Slug)) {
        if (out != nullptr) *out = Sm3dlUiProfile::Sm3dl;
        return true;
    }
    return false;
}
} // namespace Sm3dlNativeGame

struct Sm3dlNativeGameLaunch {
    Args Host;
    std::filesystem::path A32ProcessManifestPath;
    // Base vanilla <gameDir> (preserved when A32ProcessManifestPath points to
    // <gameDir>/patches/code_patch/<manifest> so romfs.bin and save paths stay anchored).
    std::filesystem::path VanillaGameDirectory;
    bool CodePatchAvailable = false;
    bool CodePatchActive = false;
    bool CodePatchHdHudAvailable = false;
    bool CodePatchHdHudActive = false;
    std::string CodePatchLabel;
    std::string CodePatchVariant;
    std::filesystem::path CodePatchRomFsDirectory;
    std::vector<std::filesystem::path> CodePatchTextureDirectories;
    std::filesystem::path ControlConfigPath;
    std::filesystem::path SaveDataDirectory;
    std::filesystem::path AudioPcmDumpPath;
    std::filesystem::path A32BlockTracePath;
    std::filesystem::path PicaSemanticTracePath;
    std::filesystem::path PicaAotShaderPackPath;
    std::filesystem::path RendererCacheDirectory;
    // The installer's local water texture catalog (water_textures.txt).
    std::filesystem::path WaterTextureCatalogPath;
    // The installer's local scene light catalog (scene_lights.json).
    std::filesystem::path SceneLightCatalogPath;
    std::filesystem::path PicaEffectiveShaderInventoryPath;
    std::filesystem::path PicaPipelineInventoryPath;
    std::filesystem::path PicaPipelineManifestPath;
    std::filesystem::path ScenarioCatalogPath;
    std::filesystem::path LoadStatePath;
    std::filesystem::path QuickStatePath;
    std::filesystem::path SaveStatePath;
    // --convert-state: re-save the --load-state moment in the current format
    // before any guest frame runs, keeping its stored settings, then exit.
    std::filesystem::path ConvertStatePath;
    // The command-line forms of Shift+F8 / Shift+F5.
    bool LoadStateWithSettings = false;
    bool SaveStateWithSettings = false;
    std::string ScenarioId;
    Sm3dlNativeGame::Sm3dlUiProfile UiProfile =
        Sm3dlNativeGame::Sm3dlUiProfile::Sm3dl;
    Sm3dlNativeGame::NativeControlConfig ControlConfig =
        Sm3dlNativeGame::NativeControlDefaults();
    bool ExtendedDiagnostics = false;
    // Presents frame N on a render thread while the guest simulates N+1.
    // --serial-presentation restores the single-threaded loop.
    bool ParallelPresentation = true;
    Sm3dlNativeGame::GameplayTimingMode GameplayTiming =
        Sm3dlNativeGame::GameplayTimingMode::Native30Interpolated;
    // Legacy aliases retained for existing launch scripts. Parsing resolves
    // them into GameplayTiming before the runtime starts.
    bool DisableVisualInterpolation = false;
    uint32_t SimulationRateHz =
        Sm3dlNativeGame::kSm3dlOriginalSimulationRateHz;
    // Zero selects presentation as fast as the active swapchain permits.
    uint32_t PresentationRateHz = 60U;
    bool ProfileA32Blocks = false;
    bool ProfileA32Runtime = false;
    bool PicaAotShaderStrict = false;
    bool PicaParametricTev = false;
    bool PicaPipelinePrewarm = false;
    bool ScenarioStrict = false;
    bool ScenarioAutoExit = false;
    bool DisableCompiledFunctions = false;
    bool DisableTypedGameplay = false;
    bool DisableManualCompiledFunctions = false;
    bool DisableTrueAotBlocks = false;
    bool DisableWholeAot = false;
    bool DisableOpenGlPicaGeometryCache = false;
#if defined(__SWITCH__)
    // Bound each native AOT dispatch slice on Horizon's 1 MiB main stack.
    // Generated AArch64 functions use flat intra-function branches (not one
    // host frame per basic block) and guest call depth is bounded by the
    // 3DS thread stack (~32-64 KiB, < 16 KiB of native frames). Using 16384
    // stays below kDeadlineSliceBlocks (20000) so half-step deadlines and
    // background loader yields remain ~2 ms responsive while cutting 8x of
    // full-stack BlockLimit unwind-and-redispatch exits vs 2048.
    uint32_t WholeAotBlockBudget = 16384U;
#else
    uint32_t WholeAotBlockBudget = 1'000'000U;
#endif
    // Whole-AOT is both faster and complete for the current source closure.
    // Keep the older region-based mass-AOT available only for diagnostics.
    bool DisableMassAot = true;
    bool DisableAudio = false;
    uint32_t SaveStateFrame = 0;
    bool SaveStateFrameAvailable = false;
    // Scripted F5/F8 requests (--savestate-action FRAME:ACTION[:PATH]): the
    // same mailbox the hotkeys and the F1 tab use, at a zero-based run frame.
    struct ScriptedSavestateAction {
        uint32_t RunFrame = 0;
        bool Load = false;
        bool WithSettings = false;
        std::filesystem::path Path;
    };
    std::vector<ScriptedSavestateAction> SavestateActions;
};

bool ParseSm3dlNativeGameArgs(int argc, char** argv, Sm3dlNativeGameLaunch& launch);
void PrintSm3dlNativeGameUsage();
