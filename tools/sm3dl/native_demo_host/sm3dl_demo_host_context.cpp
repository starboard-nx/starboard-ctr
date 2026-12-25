#include "sm3dl_demo_host_context.h"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "fast/Fast3dWindow.h"
#include "fast/backends/gfx_deko3d.h"
#include "fast/backends/gfx_rendering_api.h"
#include "fast/resource/ResourceType.h"
#include "fast/resource/factory/TextureFactory.h"
#include "three_ds_recomp/legacy/controller/controldeck/ControlDeck.h"
#include "ship/Context.h"
#include "ship/audio/AudioPlayer.h"
#include "ship/config/Config.h"
#include "ship/config/ConsoleVariable.h"
#include "ship/controller/physicaldevice/ConnectedPhysicalDeviceManager.h"
#include "ship/resource/ResourceLoader.h"
#include "sm3dl_hang_watchdog.h"
#include "sm3dl_switch_loading_screen.h"
#include "starboard_title_hooks.h"

namespace {

std::string ResolveHostResourcePath(const std::filesystem::path& path) {
    const std::string encoded = path.generic_string();
    if (encoded.find(":/") != std::string::npos) {
        return path.lexically_normal().generic_string();
    }
    return std::filesystem::absolute(path).string();
}

#if defined(__SWITCH__)
void RecordSwitchHostInitStage(const char* stage) {
    const std::string_view stageView = stage != nullptr ? std::string_view(stage) : std::string_view{};
    Sm3dlNativeGame::SwitchLoadingScreen::Instance().SetStage(stageView);
    // Always append host-init sub-stages to the in-memory boot timeline (zero SD
    // cost) so boot-status.txt captures exact sub-stage timings on the next boot.
    (void)Sm3dlNativeGame::RecordBootTimelineStage(stageView);
    // Avoid 8 synchronous microSD truncates (~250-300 ms on FAT32) during
    // InitContextForDemo() unless config/boot_trace is explicitly present for
    // hang triage; WriteSwitchBootStage() still writes boot-status.txt at the
    // key boot milestones with the full timeline_ms.
    const auto& titleId = StarboardCtr::GetTitleHooks().Identity;
    static const bool bootTraceEnabled = [&titleId] {
        if (!Sm3dlNativeGame::SwitchBootConfigFilePresent("boot_trace")) {
            return false;
        }
        std::error_code ec;
        return std::filesystem::exists(titleId.SwitchConfigPath("boot_trace"), ec) && !ec;
    }();
    if (!bootTraceEnabled) {
        return;
    }
    std::ofstream stream(titleId.SwitchPath("boot-status.txt"), std::ios::trunc);
    if (!stream) {
        return;
    }
    const std::string version = Sm3dlNativeGame::ReadCachedSwitchAppVersion(
#if defined(SM3DL_SWITCH_APP_VERSION)
        SM3DL_SWITCH_APP_VERSION
#endif
    );
    stream << "status=launching\n";
    if (!version.empty()) {
        stream << "version=" << version << '\n';
    }
    stream << "stage=" << stageView << '\n';
    char plugin[96];
    Sm3dlNativeGame::HangWatch::Text pluginText(plugin, sizeof(plugin));
    if (Sm3dlNativeGame::HangWatch::AppendTitlePluginRange(pluginText)) {
        stream << "plugin=" << pluginText.Data() << '\n';
    }
    const std::string timeline = Sm3dlNativeGame::SnapshotBootTimeline();
    if (!timeline.empty()) {
        stream << "timeline_ms=" << timeline << '\n';
    }
    stream << "whole_aot_functions=12419\n"
           << "host_boundaries=3\n"
           << "residual_a32=0\n";
}
#else
void RecordSwitchHostInitStage(const char* stage) {
    const std::string_view stageView = stage != nullptr ? std::string_view(stage) : std::string_view{};
    Sm3dlNativeGame::SwitchLoadingScreen::Instance().SetStage(stageView);
    (void)Sm3dlNativeGame::RecordBootTimelineStage(stageView);
}
#endif

std::filesystem::path& LaunchMarker() {
    static std::filesystem::path marker;
    return marker;
}

// A launch marker beside the configuration lives for the session's first
// minute. Finding it means the previous launch ended before that (a crash or
// an error at startup, as a too-demanding resolution causes at every launch
// once it is saved): the graphics settings then restart their presentation
// from the defaults (graphics_settings_runtime.cpp).
void ArmLaunchMarker(const std::string& configurationPath) {
    std::error_code error;
    auto marker = std::filesystem::path(configurationPath);
    marker += ".launching";
    if (std::filesystem::exists(marker, error)) {
#if defined(_WIN32)
        _putenv_s("SM3DL_SAFE_PRESENTATION", "the previous launch ended within its first minute");
#else
        setenv("SM3DL_SAFE_PRESENTATION", "the previous launch ended within its first minute", 1);
#endif
    }
    if (!marker.parent_path().empty())
        std::filesystem::create_directories(marker.parent_path(), error);
    std::ofstream(marker) << "Sm3dl launch in progress\n";
    LaunchMarker() = marker;
#if defined(__SWITCH__)
    // devkitA64's newlib returns ENOSYS from pthread_detach, so
    // std::thread::detach() always throws on Horizon. The marker is removed
    // on a clean exit (ClearLaunchMarkerForDemo) instead of after a minute.
    return;
#endif
    std::thread([marker] {
        std::this_thread::sleep_for(std::chrono::seconds(60));
        std::error_code removed;
        std::filesystem::remove(marker, removed);
    }).detach();
}

} // namespace

void ClearLaunchMarkerForDemo() noexcept {
    std::error_code error;
    if (!LaunchMarker().empty())
        std::filesystem::remove(LaunchMarker(), error);
}

void InitContextForDemo(const Args& args) {
    RecordSwitchHostInitStage("host_create_context");
    ArmLaunchMarker(args.ConfigurationPath);
#if !defined(__SWITCH__)
    std::filesystem::create_directories("logs");
#endif
    auto* context = Ship::Context::CreateUninitializedInstance(
        args.ApplicationName, args.ApplicationId, args.ConfigurationPath);
    if (context == nullptr) {
        throw std::runtime_error("failed to create runtime/three_ds_recomp context");
    }
    if (!context->InitLogging() || !context->InitConfiguration() || !context->InitConsoleVariables()) {
        throw std::runtime_error("failed to initialize base runtime/three_ds_recomp context services");
    }
    if (args.ThroughputBenchmark) {
        context->GetConsoleVariables()->SetInteger(CVAR_VSYNC_ENABLED, 0);
    }
    RecordSwitchHostInitStage("host_base_services");

    auto config = context->GetConfig();
    config->SetBool("Window.Fullscreen.Enabled", false);
    config->SetInt("Window.Width", static_cast<int32_t>(args.Width));
    config->SetInt("Window.Height", static_cast<int32_t>(args.Height));
    if (args.BackendId >= 0) {
        config->SetInt("Window.Backend.Id", args.BackendId);
    }

    std::vector<std::string> resourceRoots = {
        ResolveHostResourcePath(args.ResourceRoot)
    };
    for (const auto& archive : args.ResourceArchives) {
        resourceRoots.push_back(ResolveHostResourcePath(archive));
    }
    if (!context->InitResourceManager(resourceRoots, {}, 1, false)) {
        throw std::runtime_error("failed to mount native demo resources");
    }
    RecordSwitchHostInitStage("host_resources");
    auto loader = context->GetResourceManager()->GetResourceLoader();
    loader->RegisterResourceFactory(
        std::make_shared<Fast::ResourceFactoryBinaryTextureV0>(),
        RESOURCE_FORMAT_BINARY, "Texture",
        static_cast<uint32_t>(Fast::ResourceType::Texture), 0);
    loader->RegisterResourceFactory(
        std::make_shared<Fast::ResourceFactoryBinaryTextureV1>(),
        RESOURCE_FORMAT_BINARY, "Texture",
        static_cast<uint32_t>(Fast::ResourceType::Texture), 1);
    if (!context->InitControlDeck(std::make_shared<ThreeDsRecomp::Legacy::ControlDeck>())) {
        throw std::runtime_error("failed to initialize control deck");
    }
    RecordSwitchHostInitStage("host_control_deck");
    if (!context->InitCrashHandler() || !context->InitConsole() || !context->InitEventSystem() ||
        !context->InitFileDropMgr()) {
        throw std::runtime_error("failed to initialize runtime/three_ds_recomp support services");
    }
    RecordSwitchHostInitStage("host_support_services");

    auto window = std::make_shared<Fast::Fast3dWindow>(std::vector<std::shared_ptr<Ship::GuiWindow>>{});
    if (args.Renderer == "nri" || args.Renderer == "vulkan") {
        window->EnableSm3dlVulkanBackend();
    }
#if defined(__SWITCH__)
    if (Fast::Deko3dRendererSelected()) {
        // Keep the pre-renderer CPU loading screen animating smoothly at 60 Hz
        // on nwindowGetDefault() through Deko3D device/shader/resource init,
        // gamepad/audio init, and SettingsMenuRuntime font atlas setup. Deko3D
        // invokes this callback right before dkSwapchainCreate() on its very
        // first presented frame so the handoff has no black gap.
        Fast::Deko3d::SetPreSwapchainCreateCallback(
            &Sm3dlNativeGame::StopSwitchLoadingScreenFramebuffer);
    } else {
        // Release the pre-renderer libnx Framebuffer on nwindowGetDefault()
        // before SDL/EGL acquires the native window for its swapchain.
        Sm3dlNativeGame::StopSwitchLoadingScreenFramebuffer();
    }
#else
    Sm3dlNativeGame::StopSwitchLoadingScreenFramebuffer();
#endif
    if (!context->InitWindow(window)) {
        throw std::runtime_error("failed to initialize Fast3dWindow");
    }
    RecordSwitchHostInitStage("host_window");
    // Video initialization does not initialize SDL's joystick/controller API.
    // The device manager owns that subsystem independently of legacy osContInit.
    // On Switch, ConnectedPhysicalDeviceManager registers the exact label-order
    // Switch controller mapping directly without needing gamecontrollerdb.txt.
#if defined(__SWITCH__)
    const std::string controllerDatabase;
#else
    const auto controllerDatabase = std::filesystem::is_directory(args.ResourceRoot)
        ? (args.ResourceRoot / "gamecontrollerdb.txt").string()
        : Ship::Context::LocateFileAcrossAppDirs("gamecontrollerdb.txt");
#endif
    if (!context->GetControlDeck()->GetConnectedPhysicalDeviceManager()->Initialize(controllerDatabase)) {
        throw std::runtime_error("failed to initialize SDL controller input");
    }
    RecordSwitchHostInitStage("host_gamepads");
    if (args.AudioSampleRate == 0 || args.AudioSampleLength == 0 ||
        args.AudioDesiredBuffered <= 0) {
        throw std::runtime_error("native demo audio format is invalid");
    }
    Ship::AudioSettings audioSettings;
    audioSettings.SampleRate = static_cast<int32_t>(args.AudioSampleRate);
    audioSettings.SampleLength = static_cast<int32_t>(args.AudioSampleLength);
    audioSettings.DesiredBuffered = args.AudioDesiredBuffered;
    if (!context->InitAudio(audioSettings)) {
        throw std::runtime_error("failed to initialize native demo audio output");
    }
    RecordSwitchHostInitStage("host_audio");
    window->SetCursorVisibility(true);
}

void DestroyContextForDemo() noexcept {
#if defined(__SWITCH__)
    Fast::Deko3d::SetPreSwapchainCreateCallback(nullptr);
    Sm3dlNativeGame::StopSwitchLoadingScreenFramebuffer();
#endif
    if (auto* context = Ship::Context::GetRawInstance(); context != nullptr && context->GetControlDeck() != nullptr) {
        context->GetControlDeck()->GetConnectedPhysicalDeviceManager()->Shutdown();
    }
    Ship::Context::DestroyInstance();
}

void LogFatalErrorForDemo(const char* message) noexcept {
    try {
        if (auto* context = Ship::Context::GetRawInstance(); context != nullptr && context->GetLogger() != nullptr) {
            context->GetLogger()->critical("sm3dl_native_game: {}", message != nullptr ? message : "unknown error");
            context->GetLogger()->flush();
        }
    } catch (...) {
    }
}

Fast::Fast3dWindow& GetActiveFast3dWindowForDemo() {
    auto window = std::dynamic_pointer_cast<Fast::Fast3dWindow>(Ship::Context::GetRawInstance()->GetWindow());
    if (window == nullptr) {
        throw std::runtime_error("active runtime/three_ds_recomp window is not Fast3dWindow");
    }
    return *window;
}

Fast::GfxRenderingAPI& GetActiveRenderingApiForDemo(Fast::Fast3dWindow& window) {
    Fast::GfxRenderingAPI* api = window.GetCurrentRenderingAPI();
    if (api == nullptr) {
        throw std::runtime_error("Fast3dWindow did not expose a rendering API");
    }
    return *api;
}
