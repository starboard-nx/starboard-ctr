#include <cstdlib>
#include "sm3dl_game_language.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <exception>
#include <cstdio>
#include <fstream>
#include <unistd.h>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <filesystem>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#if defined(__SWITCH__) || defined(__ANDROID__)
#include <SDL.h>
#endif

#include "sm3dl_demo_host_context.h"
#if defined(__ANDROID__)
#include "android_host.h"
#endif
#include "ctr_code_patch_loader.h"
#include "ctr_handheld_clocks.h"
#include "sm3dl_native_game_bootstrap.h"
#include "sm3dl_native_game_launch_profile.h"
#include "sm3dl_product_info.h"
#include "sm3dl_native_a32_window.h"
#include "sm3dl_boot_fast_cache.h"
#include "sm3dl_session_log_rotation.h"
#include "sm3dl_switch_cpu_boost.h"
#include "sm3dl_switch_loading_screen.h"
#include "sm3dl_title_hooks.h"
#if defined(STARBOARD_CUSTOM_TITLE_HOOKS_HEADER)
#include STARBOARD_CUSTOM_TITLE_HOOKS_HEADER
#endif
#include "fast/backends/gfx_deko3d.h"
#include "fast/backends/gfx_deko3d_pica_plan.h"
#include "sm3dl/renderer/azahar_texture_pack.h"
#include "sm3dl/renderer/texture_color_transform.h"
#if defined(SM3DL_REQUIRE_WHOLE_AOT_PLUGIN_V2)
#include "sm3dl_native_direct_aot.h"
#include "sm3dl_title_plugin_loader.h"
#endif

#if defined(__SWITCH__)
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <switch.h>
#include "sm3dl_exception_selftest.h"
#include "sm3dl_hang_watchdog.h"
#include "sm3dl_switch_clocks.h"
#include "sm3dl_switch_elf_loader.h"
#include "sm3dl_switch_guard_alloc.h"
#include "sm3dl_switch_shader_precompile.h"
#include "sm3dl_switch_threads.h"
#include "sm3dl_whole_aot_asm_helpers.h"
#include "sm3dl_whole_aot_gcov.h"
#include "starboard_config_defaults.h"
#include "starboard_hd_rumble.h"
#include "starboard_mii_bridge.h"
#include "starboard_mii_model_renderer.h"
#include "starboard_runtime_toggles.h"
#include "fast/sm3dl/pica_ui_upscale.h"
#include "ctr_fast_libc_hle.h"
#include "ctr_yaz0_hle.h"
#if defined(SM3DL_NATIVE_A32_WINDOW_AVAILABLE)
#include "sm3dl_native_settings_menu_runtime.h"
#endif
#if defined(SM3DL_ENABLE_SWITCH_UPDATER)
#include "sm3dl_switch_updater.h"
#endif
#if __has_include(<spdlog/spdlog.h>)
#include <spdlog/spdlog.h>
#define SM3DL_HAS_SPDLOG_SHUTDOWN 1
#endif
void PlaceSwitchMainThread(); // sm3dl_switch_threads.cpp
#endif

namespace {

#if defined(__SWITCH__)
struct ScopedStderrFlushThread {
    std::mutex Mutex;
    std::condition_variable Wake;
    bool StopRequested = false;
    std::thread Thread;

    void Start() {
        const std::lock_guard<std::mutex> lock(Mutex);
        if (Thread.joinable() || StopRequested) return;
        Thread = std::thread([this] {
            std::unique_lock<std::mutex> innerLock(Mutex);
            while (!Wake.wait_for(innerLock, std::chrono::seconds(1), [this] { return StopRequested; })) {
                innerLock.unlock();
                std::fflush(stderr);
                innerLock.lock();
            }
        });
    }

    void Stop() noexcept {
        std::thread toJoin;
        {
            const std::lock_guard<std::mutex> lock(Mutex);
            StopRequested = true;
            toJoin = std::move(Thread);
        }
        Wake.notify_all();
        if (toJoin.joinable()) {
            try {
                toJoin.join();
            } catch (...) {
            }
        }
        std::fflush(stderr);
    }

    ~ScopedStderrFlushThread() {
        Stop();
    }
};

struct ScopedSwitchApm {
    bool Active = false;
    ~ScopedSwitchApm() {
        Sm3dlNativeGame::ShutdownSwitchApmAsyncDispatcher();
        if (Active) {
            apmExit();
            Active = false;
        }
    }
};

struct ScopedSwitchBenchAutoSleepGuard {
    bool Active = false;
    bool ReturningToWaiter = false;

    void Enable() noexcept {
        if (!Active) {
            (void)appletSetAutoSleepDisabled(true);
            Active = true;
        }
    }

    void MarkReturningToWaiter() noexcept {
        ReturningToWaiter = true;
    }

    void Restore() noexcept {
        if (Active && !ReturningToWaiter) {
            (void)appletSetAutoSleepDisabled(false);
            Active = false;
        }
    }

    ~ScopedSwitchBenchAutoSleepGuard() {
        Restore();
    }
};

uint32_t ReadSwitchBenchTimeoutSeconds(const StarboardCtr::TitleIdentity& titleId) noexcept {
    constexpr uint32_t kDefaultTimeoutSec = 180U;
    constexpr uint32_t kMinTimeoutSec = 30U;
    constexpr uint32_t kMaxTimeoutSec = 600U;
    if (!Sm3dlNativeGame::SwitchBootConfigFilePresent("bench_timeout_sec")) {
        return kDefaultTimeoutSec;
    }
    std::ifstream in(titleId.SwitchConfigPath("bench_timeout_sec"));
    std::string raw;
    if (!in || !std::getline(in, raw)) {
        return kDefaultTimeoutSec;
    }
    size_t pos = 0U;
    while (pos < raw.size() &&
           (raw[pos] == ' ' || raw[pos] == '\t' || raw[pos] == '\r' || raw[pos] == '\n')) {
        ++pos;
    }
    uint64_t parsed = 0U;
    bool sawDigit = false;
    while (pos < raw.size() && raw[pos] >= '0' && raw[pos] <= '9') {
        sawDigit = true;
        parsed = parsed * 10ULL + static_cast<uint64_t>(raw[pos] - '0');
        if (parsed > kMaxTimeoutSec) {
            parsed = kMaxTimeoutSec;
            break;
        }
        ++pos;
    }
    if (!sawDigit) {
        return kDefaultTimeoutSec;
    }
    return static_cast<uint32_t>(std::clamp<uint64_t>(parsed, kMinTimeoutSec, kMaxTimeoutSec));
}

struct ScopedSwitchBenchWallWatchdog {
    std::mutex Mutex;
    std::condition_variable Wake;
    bool StopRequested = false;
    std::thread Thread;
    std::string ReturnNro;
    std::string JobId;
    std::string AppSlug;
    std::string ReturnCfgPath;
    std::string JobIdCfgPath;
    uint32_t TimeoutSeconds = 180U;

    void Start(std::string returnNro,
               std::string jobId,
               std::string appSlug,
               std::string returnCfgPath,
               std::string jobIdCfgPath,
               uint32_t timeoutSeconds) {
        const std::lock_guard<std::mutex> lock(Mutex);
        if (Thread.joinable() || StopRequested || returnNro.empty()) {
            return;
        }
        ReturnNro = std::move(returnNro);
        JobId = std::move(jobId);
        AppSlug = std::move(appSlug);
        ReturnCfgPath = std::move(returnCfgPath);
        JobIdCfgPath = std::move(jobIdCfgPath);
        TimeoutSeconds = std::clamp<uint32_t>(timeoutSeconds, 30U, 600U);
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(TimeoutSeconds);
        Thread = std::thread([this, deadline] {
            std::unique_lock<std::mutex> innerLock(Mutex);
            while (!StopRequested) {
                if (std::chrono::steady_clock::now() >= deadline) {
                    const std::string retNro = ReturnNro;
                    const std::string job = JobId;
                    const std::string slug = AppSlug;
                    const std::string retCfg = ReturnCfgPath;
                    const std::string idCfg = JobIdCfgPath;
                    const uint32_t secs = TimeoutSeconds;
                    innerLock.unlock();
                    std::fprintf(
                        stderr,
                        "SM3DL_SWITCH_BENCH_WATCHDOG_TIMEOUT timeout_s=%u id=%s app=%s\n",
                        static_cast<unsigned>(secs), job.c_str(), slug.c_str());
                    std::fflush(stderr);
                    const char* tmp = "sdmc:/switch/starboard_bench/status.txt.tmp";
                    const char* dst = "sdmc:/switch/starboard_bench/status.txt";
                    if (std::ofstream out(tmp, std::ios::trunc); out) {
                        out << "state=done\nid=" << job << "\napp=" << slug
                            << "\nexit=timeout\n";
                        out.flush();
                    }
                    std::remove(dst);
                    std::rename(tmp, dst);
                    if (!retCfg.empty()) {
                        std::remove(retCfg.c_str());
                    }
                    if (!idCfg.empty()) {
                        std::remove(idCfg.c_str());
                    }
                    if (envHasNextLoad()) {
                        (void)envSetNextLoad(retNro.c_str(), "");
                    }
                    std::exit(0);
                }
                (void)Wake.wait_for(innerLock, std::chrono::milliseconds(500),
                                    [this] { return StopRequested; });
            }
        });
    }

    void Stop() noexcept {
        std::thread toJoin;
        {
            const std::lock_guard<std::mutex> lock(Mutex);
            StopRequested = true;
            toJoin = std::move(Thread);
        }
        Wake.notify_all();
        if (toJoin.joinable()) {
            try {
                toJoin.join();
            } catch (...) {
            }
        }
    }

    ~ScopedSwitchBenchWallWatchdog() {
        Stop();
    }
};

struct ScopedSwitchExitTeardown {
    ScopedStderrFlushThread* StderrFlush = nullptr;
    ScopedSwitchBenchWallWatchdog* BenchWatchdog = nullptr;
    bool VideoCaptureActive = false;
    bool Completed = false;
    size_t LeakedWorkerThreads = 0U;

    void Run() noexcept {
        if (Completed) {
            return;
        }
        Completed = true;
        // Stop every background/singleton worker thread and release Switch
        // resources in reverse dependency order before unloading the AOT plugin
        // so nx-hbloader sees a clean heap with zero leaked worker threads
        // (4.15 MiB stack holes), no pinned transfer memory, no CodeOut pages,
        // and no Perm_None guard pages. devkitA64's newlib atexit() only holds
        // 32 entries and silently drops static destructors #33+, so every
        // singleton worker thread MUST be joined explicitly here.
        Fast::Sm3dl::PicaUiUpscaleWorker::ShutdownIfCreated();
#if defined(SM3DL_NATIVE_A32_WINDOW_AVAILABLE)
        Sm3dlNativeGame::ShutdownSwitchBootStatusWriter();
#endif
        (void)Sm3dlNativeGame::JoinPendingAsyncSavestate();
        Sm3dlNativeGame::ReleaseAutoSavestateResources();
        StarboardCtr::MiiBridge::Shutdown();
        StarboardCtr::MiiModelRenderer::Shutdown();
        Sm3dl::Renderer::AzaharTexturePackRuntime::Instance().Shutdown();
        Sm3dlNativeGame::ShutdownBackgroundShaderPackUpgrade();
        Fast::Deko3dShutdownPrefetchShaderPack();
        Sm3dlNativeGame::ClearPreloadedCodeBin();
        Sm3dlNativeGame::StopSwitchLoadingScreenFramebuffer();
        Sm3dlNativeGame::ShutdownSwitchApmAsyncDispatcher();
        Sm3dlNativeGame::ShutdownSwitchClockReader();
        Sm3dlNativeGame::HangWatch::Stop();
        StarboardCtr::HdRumble::Shutdown();
#if defined(SM3DL_NATIVE_A32_WINDOW_AVAILABLE)
        Sm3dlNativeGame::SettingsMenuRuntime::Shutdown();
#endif
#if defined(SM3DL_ENABLE_SWITCH_UPDATER)
        Sm3dlNativeGame::ShutdownSwitchSockets();
#endif
#if defined(SM3DL_HAS_SPDLOG_SHUTDOWN)
        spdlog::shutdown();
#endif
        if (VideoCaptureActive) {
            (void)appletSetGamePlayRecordingState(false);
            VideoCaptureActive = false;
        }
        Sm3dlNativeGame::GuardAlloc::Shutdown();
#if defined(SM3DL_REQUIRE_WHOLE_AOT_PLUGIN_V2)
        Sm3dlNativeGame::UnloadTitlePlugin();
#endif
        if (BenchWatchdog != nullptr) {
            BenchWatchdog->Stop();
        }
        if (StderrFlush != nullptr) {
            StderrFlush->Stop();
        }
        LeakedWorkerThreads = Sm3dlNativeGame::CountLiveSwitchWorkerThreads();
        if (LeakedWorkerThreads != 0U) {
            std::string detail;
            try {
                detail = Sm3dlNativeGame::DescribeLiveSwitchWorkerThreads();
            } catch (...) {
            }
            std::fprintf(
                stderr,
                "SM3DL_SWITCH_EXIT_THREAD_LEAK ERROR: %zu worker thread(s) still alive at exit (%s)\n",
                LeakedWorkerThreads, detail.empty() ? "untracked" : detail.c_str());
        } else {
            std::fprintf(stderr, "SM3DL_SWITCH_EXIT_CLEAN live_worker_threads=0\n");
        }
        std::fflush(stderr);
    }

    ~ScopedSwitchExitTeardown() {
        Run();
    }
};

void WriteSwitchBootStatus(const char* status, const std::string& detail = {}) {
    const auto& titleId = StarboardCtr::GetTitleHooks().Identity;
    std::ofstream stream(titleId.SwitchPath("boot-status.txt"), std::ios::trunc);
    if (!stream) {
        return;
    }
    // The build's version, written by the kit next to the program (bug reports carry this file).
    const std::string version = Sm3dlNativeGame::ReadCachedSwitchAppVersion(
#if defined(SM3DL_SWITCH_APP_VERSION)
        SM3DL_SWITCH_APP_VERSION
#endif
    );
    stream << "status=" << status << '\n';
    if (!version.empty()) {
        stream << "version=" << version << '\n';
    }
    const std::string timeline = Sm3dlNativeGame::SnapshotBootTimeline();
    if (!timeline.empty()) {
        stream << "timeline_ms=" << timeline << '\n';
    }
#if defined(SM3DL_REQUIRE_WHOLE_AOT_PLUGIN_V2)
    stream << "whole_aot_functions=" << Sm3dlNativeGame::SwitchTitlePluginFunctionCount() << '\n'
#else
    stream << "whole_aot_functions=12419\n"
#endif
           << "host_boundaries=3\n"
           << "residual_a32=0\n";
#if defined(SM3DL_REQUIRE_WHOLE_AOT_PLUGIN_V2)
    // Where the title plugin is mapped: maps a crash report's addresses to the plugin.
    if (const std::string& plugin = Sm3dlNativeGame::SwitchTitlePluginMapping(); !plugin.empty()) {
        stream << "plugin=" << plugin << '\n';
    }
#endif
    if (!detail.empty()) {
        stream << "detail=" << detail << '\n';
    }
}

bool MaybeReturnToBenchWaiter(const StarboardCtr::TitleIdentity& titleId,
                              const char* exitState,
                              const std::string& detail = {},
                              size_t leakedThreads = 0U,
                              ScopedSwitchBenchAutoSleepGuard* autoSleepGuard = nullptr) {
    const std::string cfgPath = titleId.SwitchConfigPath("bench_return_nro");
    std::string returnNro;
    {
        std::ifstream in(cfgPath);
        if (!in || !std::getline(in, returnNro)) {
            return false;
        }
    }
    while (!returnNro.empty() &&
           (returnNro.back() == '\r' || returnNro.back() == ' ')) {
        returnNro.pop_back();
    }
    std::remove(cfgPath.c_str()); // one-shot: never trap manual launches
    if (returnNro.empty()) {
        return false;
    }
    if (returnNro.front() == '/') {
        returnNro.insert(0, "sdmc:");
    }
    std::string jobId;
    const std::string idPath = titleId.SwitchConfigPath("bench_job_id");
    if (std::ifstream idIn(idPath); idIn && std::getline(idIn, jobId)) {
        while (!jobId.empty() &&
               (jobId.back() == '\r' || jobId.back() == ' ')) {
            jobId.pop_back();
        }
    }
    std::remove(idPath.c_str());
    std::fflush(stderr);
    const char* tmp = "sdmc:/switch/starboard_bench/status.txt.tmp";
    const char* dst = "sdmc:/switch/starboard_bench/status.txt";
    if (std::ofstream out(tmp, std::ios::trunc); out) {
        out << "state=done\nid=" << jobId << "\napp=" << titleId.Slug
            << "\nexit=" << exitState
            << "\nleaked_threads=" << leakedThreads << '\n';
        if (!detail.empty()) {
            std::string clean = detail;
            for (char& c : clean) {
                if (c == '\r' || c == '\n') {
                    c = ' ';
                }
            }
            out << "detail=" << clean << '\n';
        }
    }
    std::remove(dst);
    std::rename(tmp, dst);
    if (envHasNextLoad()) {
        (void)envSetNextLoad(returnNro.c_str(), "");
    }
    if (autoSleepGuard != nullptr) {
        autoSleepGuard->MarkReturningToWaiter();
    }
    return true;
}
#endif

void SetRendererEnvironment(const char* name,
                            const std::filesystem::path& value) {
    if (value.empty())
        return;
#ifdef _WIN32
    if (_wputenv_s(std::filesystem::path(name).c_str(), value.c_str()) != 0)
#else
    if (setenv(name, value.string().c_str(), 1) != 0)
#endif
        throw std::runtime_error(std::string("could not set ") + name);
}

void ConfigurePicaAotShaders(const Sm3dlNativeGameLaunch& launch) {
    SetRendererEnvironment("SM3DL_RENDERER_CACHE_DIR", launch.RendererCacheDirectory);
    SetRendererEnvironment("SM3DL_WATER_TEXTURE_CATALOG", launch.WaterTextureCatalogPath);
    SetRendererEnvironment("SM3DL_SCENE_LIGHT_CATALOG", launch.SceneLightCatalogPath);
    SetRendererEnvironment("SM3DL_PICA_AOT_SHADER_PACK",
                           launch.PicaAotShaderPackPath);
    SetRendererEnvironment("SM3DL_PICA_EFFECTIVE_SHADER_INVENTORY",
                           launch.PicaEffectiveShaderInventoryPath);
    SetRendererEnvironment("SM3DL_PICA_PIPELINE_INVENTORY",
                           launch.PicaPipelineInventoryPath);
    SetRendererEnvironment("SM3DL_PICA_PIPELINE_MANIFEST",
                           launch.PicaPipelineManifestPath);
    if (launch.PicaAotShaderStrict) {
#ifdef _WIN32
        if (_putenv_s("SM3DL_PICA_AOT_SHADER_STRICT", "1") != 0)
#else
        if (setenv("SM3DL_PICA_AOT_SHADER_STRICT", "1", 1) != 0)
#endif
            throw std::runtime_error(
                "could not enable strict PICA AOT shaders");
    }
    if (launch.PicaPipelinePrewarm) {
#ifdef _WIN32
        if (_putenv_s("SM3DL_PICA_PIPELINE_PREWARM", "1") != 0)
#else
        if (setenv("SM3DL_PICA_PIPELINE_PREWARM", "1", 1) != 0)
#endif
            throw std::runtime_error(
                "could not enable PICA pipeline prewarm");
    }
}

struct NativeGameArguments {
    std::vector<std::string> Storage;
    std::vector<char*> Pointers;
};

NativeGameArguments PrepareNativeGameArguments(int argc, char** argv) {
    NativeGameArguments prepared;
    std::filesystem::path profilePath;
    int commandLineStart = argc;

    if (argc <= 1) {
        profilePath = Sm3dlNativeGame::DefaultNativeGameLaunchProfilePath(
            argc > 0 ? argv[0] : "sm3dl_native_game");
        commandLineStart = argc;
    } else if (std::string_view(argv[1]) == "--launch-profile") {
        if (argc <= 2) {
            throw std::runtime_error("--launch-profile requires a path");
        }
        profilePath = argv[2];
        commandLineStart = 3;
    } else {
        return prepared;
    }

    prepared.Storage.emplace_back(
        argc > 0 ? argv[0] : "sm3dl_native_game");
    auto profileArguments =
        Sm3dlNativeGame::LoadNativeGameLaunchProfile(profilePath);
    prepared.Storage.insert(prepared.Storage.end(),
                            std::make_move_iterator(profileArguments.begin()),
                            std::make_move_iterator(profileArguments.end()));
    for (int index = commandLineStart; index < argc; ++index) {
        prepared.Storage.emplace_back(argv[index]);
    }
    prepared.Pointers.reserve(prepared.Storage.size());
    for (auto& argument : prepared.Storage) {
        prepared.Pointers.push_back(argument.data());
    }
    std::cout << "Using native game launch profile: "
              << std::filesystem::absolute(profilePath).lexically_normal()
              << '\n';
    return prepared;
}

} // namespace

int main(int argc, char** argv) {
#if defined(STARBOARD_CUSTOM_TITLE_HOOKS_REGISTER)
    STARBOARD_CUSTOM_TITLE_HOOKS_REGISTER();
#else
    Sm3dlNativeGame::RegisterSm3dlTitleHooks();
#endif
    Fast::Deko3d::SetSwitchRootDir(StarboardCtr::GetTitleHooks().Identity.SwitchRootDir);
    Fast::Deko3d::SetUpscaleUnmipmappedWorldTextures(
        StarboardCtr::GetTitleHooks().UpscaleUnmipmappedWorldTextures);
    Fast::Deko3d::SetGpuScaleForceWorldTextures(
        StarboardCtr::GetTitleHooks().GpuScaleForceWorldTextures);
    Fast::Deko3d::SetGpuScaleForceLargeUnreplaced2d(
        StarboardCtr::GetTitleHooks().GpuScaleForceLargeUnreplaced2d);
    Fast::Deko3d::SetDefaultDeko3dMsaaMode(
        StarboardCtr::GetTitleHooks().DefaultDeko3dMsaa);
    {
        const auto& titleHooks = StarboardCtr::GetTitleHooks();
        if (!titleHooks.DynamicAtlasSubTileReplacements.empty()) {
            std::vector<Fast::Deko3d::DynamicAtlasSubTileReplacement> rules;
            rules.reserve(titleHooks.DynamicAtlasSubTileReplacements.size());
            for (const auto& r : titleHooks.DynamicAtlasSubTileReplacements) {
                rules.push_back({
                    r.AtlasWidth,
                    r.AtlasHeight,
                    r.AtlasFormat,
                    r.CellX,
                    r.CellY,
                    r.CellW,
                    r.CellH,
                    r.RawTileHash,
                    r.PackSourceWidth,
                    r.PackSourceHeight,
                    r.PackSourceFormat,
                    r.PackSourceHash,
                    r.PackSrcX,
                    r.PackSrcY,
                    r.PackSrcW,
                    r.PackSrcH,
                    r.FallbackPackSourceHash,
                    r.FallbackHueShiftDeg,
                    r.FallbackSatScale,
                    r.FallbackValScale,
                });
            }
            Fast::Deko3d::SetDynamicAtlasSubTileReplacements(rules);
        }
        if (!titleHooks.TextureHashAliases.empty()) {
            std::vector<Sm3dl::Renderer::AzaharTextureHashAlias> aliases;
            aliases.reserve(titleHooks.TextureHashAliases.size());
            for (const auto& alias : titleHooks.TextureHashAliases) {
                aliases.push_back({alias.SourceHash, alias.CanonicalHash});
            }
            Sm3dl::Renderer::AzaharTexturePackRuntime::Instance().SetHashAliases(aliases);
        }
        if (!titleHooks.BootPrewarmTextures.empty()) {
            std::vector<Sm3dl::Renderer::AzaharBootPrewarmSeed> seeds;
            seeds.reserve(titleHooks.BootPrewarmTextures.size());
            for (const auto& seed : titleHooks.BootPrewarmTextures) {
                seeds.push_back({seed.Hash, seed.UseNewHash, seed.Width, seed.Height, seed.NativeFormat,
                                 seed.UiTexture, seed.Blocking});
            }
            Sm3dl::Renderer::AzaharTexturePackRuntime::Instance().SetBootPrewarmSeeds(seeds);
        }
        Sm3dl::Renderer::SetTextureColorTransformHooks({
            .Revision = titleHooks.TextureColorTransform.Revision,
            .MatchesTexture = titleHooks.TextureColorTransform.MatchesTexture,
            .TransformRgba8 = titleHooks.TextureColorTransform.TransformRgba8,
            .HasActiveTransform = titleHooks.TextureColorTransform.HasActiveTransform,
            .NeedsLegacyHash = titleHooks.TextureColorTransform.NeedsLegacyHash,
        });
        Sm3dlNativeGame::SetCtrYaz0OutputPatch(titleHooks.PatchDecompressedData);
    }
#if defined(__SWITCH__)
    ScopedStderrFlushThread stderrFlushThread;
    ScopedSwitchApm apmGuard;
    ScopedSwitchBenchAutoSleepGuard benchAutoSleepGuard;
    ScopedSwitchBenchWallWatchdog benchWallWatchdog;
    ScopedSwitchExitTeardown switchExitTeardown{&stderrFlushThread, &benchWallWatchdog};
    const auto& titleId = StarboardCtr::GetTitleHooks().Identity;
    const std::string benchReturnNroCfgPath = titleId.SwitchConfigPath("bench_return_nro");
    std::string benchReturnNro;
    if (Sm3dlNativeGame::SwitchBootConfigFilePresent("bench_return_nro")) {
        if (std::ifstream retIn(benchReturnNroCfgPath); retIn && std::getline(retIn, benchReturnNro)) {
            while (!benchReturnNro.empty() &&
                   (benchReturnNro.back() == '\r' || benchReturnNro.back() == '\n' ||
                    benchReturnNro.back() == ' ' || benchReturnNro.back() == '\t')) {
                benchReturnNro.pop_back();
            }
        }
    }
    const bool switchBenchMode = !benchReturnNro.empty();
    if (switchBenchMode) {
        if (benchReturnNro.front() == '/') {
            benchReturnNro.insert(0, "sdmc:");
        }
        benchAutoSleepGuard.Enable();
        std::string benchJobId;
        const std::string benchJobIdCfgPath = titleId.SwitchConfigPath("bench_job_id");
        if (std::ifstream idIn(benchJobIdCfgPath); idIn && std::getline(idIn, benchJobId)) {
            while (!benchJobId.empty() &&
                   (benchJobId.back() == '\r' || benchJobId.back() == '\n' ||
                    benchJobId.back() == ' ' || benchJobId.back() == '\t')) {
                benchJobId.pop_back();
            }
        }
        const std::string appSlug(titleId.Slug);
        Sm3dlNativeGame::GuardAlloc::ArmBenchCrashReport(
            benchJobId.c_str(), appSlug.c_str(),
            benchReturnNroCfgPath.c_str(), benchJobIdCfgPath.c_str());
        const uint32_t benchTimeoutSec = ReadSwitchBenchTimeoutSeconds(titleId);
        benchWallWatchdog.Start(
            benchReturnNro, benchJobId, appSlug,
            benchReturnNroCfgPath, benchJobIdCfgPath, benchTimeoutSec);
    }
    const bool switchInteractiveLaunch =
        argc <= 1 &&
        (!Sm3dlNativeGame::SwitchBootConfigFilePresent("extra_args.txt") ||
         !std::ifstream(titleId.SwitchConfigPath("extra_args.txt")).good()) &&
        !switchBenchMode;
#endif
    bool runtimeEntered = false;
    try {
#if defined(__ANDROID__)
        InitializeAndroidGameHost();
#endif
#if defined(SM3DL_REQUIRE_WHOLE_AOT_PLUGIN_V2)
        if (argc == 3 && std::string_view(argv[1]) == "--verify-title-plugin") {
            Sm3dlNativeGame::ConfigureTitlePlugin(argv[2]);
            if (!Sm3dlNativeGame::Sm3dlWholeAotPluginV2Available())
                throw std::runtime_error("Selected title plugin does not expose a valid whole-AOT ABI v2");
            WriteSm3dlProductInfo(std::cout);
            return 0;
        }
#endif
        if (argc == 3 && std::string_view(argv[1]) == "--game-language-info") {
            std::cout << Sm3dlNativeGame::GameLanguageDocument(
                Sm3dlNativeGame::DetectGameLanguages(argv[2])).dump() << '\n';
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--product-info") {
            WriteSm3dlProductInfo(std::cout);
            return 0;
        }
        Sm3dlNativeGame::SwitchLoadingScreenScope loadingScreenGuard;
        Sm3dlNativeGameLaunch launch;
        NativeGameArguments preparedArguments;
#if defined(__SWITCH__)
        PlaceSwitchMainThread();
        (void)Sm3dlNativeGame::RecordBootTimelineStage("main_entry");
        // Engage official Horizon FastLoad (1785 MHz CPU) immediately at the
        // start of main() so directory scans, log rotation, ELF loading/reloc,
        // shader setup, font preload, and initial guest decompression all run
        // at 1.785 GHz (+75% CPU) until preparation_done releases it before
        // steady 3D gameplay. config/cpu_boost_load containing '0' disables it.
        const bool switchBootFastLoad =
            !Sm3dlNativeGame::SwitchBootConfigFilePresent("cpu_boost_load") ||
            Sm3dlNativeGame::ReadSwitchCpuBoostLoadConfig(titleId.SwitchConfigPath("cpu_boost_load"));
        Sm3dlNativeGame::ScopedSwitchBootFastLoad bootFastLoadGuard(switchBootFastLoad);
#if defined(SM3DL_ENABLE_SWITCH_UPDATER)
        Sm3dlNativeGame::SettingsMenuRuntime::SetSelfNroPath(argc > 0 ? argv[0] : nullptr);
#endif
        {
            std::unordered_set<std::string> rootEntries;
            bool rootScanOk = false;
            const std::string rootDirStr(titleId.SwitchRootDir);
            if (DIR* rootDir = ::opendir(rootDirStr.c_str())) {
                while (const dirent* ent = ::readdir(rootDir)) {
                    const char* raw = ent->d_name;
                    if (raw == nullptr || (raw[0] == '.' && (raw[1] == '\0' || (raw[1] == '.' && raw[2] == '\0')))) {
                        continue;
                    }
                    rootEntries.emplace(raw);
                }
                ::closedir(rootDir);
                rootScanOk = true;
            }
            for (const char* sub : {"logs", "config", "savedata", "shadercache"}) {
                if (!rootScanOk || rootEntries.find(sub) == rootEntries.end()) {
                    std::error_code dirError;
                    std::filesystem::create_directories(titleId.SwitchPath(sub), dirError);
                    if (!dirError) {
                        rootEntries.emplace(sub);
                    }
                    if (std::string_view(sub) == "config") {
                        Sm3dlNativeGame::InvalidateSwitchBootConfigDirIndex();
                        Fast::Deko3d::InvalidateConfigDirIndex();
                    }
                }
            }
            const auto& defaultConfigs = StarboardCtr::GetTitleHooks().DefaultConfigFiles;
            if (!defaultConfigs.empty()) {
                const auto seedResult = StarboardCtr::SeedMissingConfigFiles(
                    std::filesystem::path(titleId.SwitchConfigDirNoSlash()), defaultConfigs);
                if (seedResult.Written > 0U) {
                    Sm3dlNativeGame::InvalidateSwitchBootConfigDirIndex();
                    Fast::Deko3d::InvalidateConfigDirIndex();
                }
            }
            Sm3dlNativeGame::SeedSwitchBootRootEntries(std::move(rootEntries), rootScanOk);
        }
        // Rotate previous session logs (stderr.log, deko3d.txt, glthread.txt,
        // <AppId>.log) and archive boot-status.txt before opening any log files.
        std::unordered_set<std::string> rotatedLogEntries;
        Sm3dlNativeGame::RotateSessionLogsAtStartup(
            std::filesystem::path(titleId.SwitchPath("logs")),
            std::filesystem::path(titleId.SwitchPath("boot-status.txt")),
            std::string(titleId.AppId) + ".log",
            5U,
            &rotatedLogEntries);
        // The logs that every run appends to stay bounded on the card: one
        // over 8 MiB becomes NAME.old.txt (the previous old one is removed),
        // so each takes at most about twice that (public testers play for
        // weeks; the owner's card had a 14 MB perf.txt after ten runs).
        for (const char* name : {"perf", "hitches", "spikes", "guest_spikes"}) {
            const std::string filename = std::string(name) + ".txt";
            if (!rotatedLogEntries.empty() && !rotatedLogEntries.contains(filename)) {
                continue;
            }
            const std::string path = titleId.SwitchLogPath(filename);
            struct stat info{};
            if (stat(path.c_str(), &info) == 0 && info.st_size > (8 << 20)) {
                const std::string old = titleId.SwitchLogPath(std::string(name) + ".old.txt");
                std::remove(old.c_str());
                std::rename(path.c_str(), old.c_str());
            }
        }
        // config/stderr_log: the runtime's diagnostics (services without HLE,
        // filesystem requests, faults) go to logs/stderr.log. Homebrew has no
        // terminal, and without this a hang at a menu leaves no evidence.
        // Open with O_SYNC so libnx's fsdev_write calls fsFileFlush after every
        // write(): without O_SYNC, lines written after the last periodic fsync
        // are lost when the process aborts or is closed from the HOME menu.
        if (Sm3dlNativeGame::SwitchBootConfigFilePresent("stderr_log") &&
            std::ifstream(titleId.SwitchConfigPath("stderr_log"))) {
            const std::string stderrLogPath = titleId.SwitchLogPath("stderr.log");
            const int logFd = open(stderrLogPath.c_str(),
                                   O_WRONLY | O_CREAT | O_TRUNC | O_SYNC, 0644);
            if (logFd >= 0) {
                std::fflush(stderr);
                if (dup2(logFd, STDERR_FILENO) >= 0) {
                    if (logFd != STDERR_FILENO) {
                        close(logFd);
                    }
                    std::setvbuf(stderr, nullptr, _IOLBF, 4096);
                    // Complete lines flush and sync on '\n'; also flush any
                    // partial line without a trailing newline once a second,
                    // stopping cleanly before nx-hbloader teardown.
                    stderrFlushThread.Start();
                } else {
                    close(logFd);
                }
            }
        }
#if defined(STARBOARD_SWITCH_ROOT_DIR)
        // Code that runs before main (guard_alloc, gcov) uses the build's SD
        // root (CMake STARBOARD_SWITCH_ROOT_DIR); the rest uses the title
        // hooks'. A port whose CMake does not pin its slug (PORTING.md, step 3)
        // writes into another game's folder: say so.
        if (titleId.SwitchRootDir != std::string_view(STARBOARD_SWITCH_ROOT_DIR)) {
            std::fprintf(stderr,
                         "STARBOARD_TITLE_IDENTITY mismatch: CMake STARBOARD_SWITCH_ROOT_DIR=%s, "
                         "TitleHooks SwitchRootDir=%.*s\n",
                         STARBOARD_SWITCH_ROOT_DIR, static_cast<int>(titleId.SwitchRootDir.size()),
                         titleId.SwitchRootDir.data());
        }
#endif
        // Refuse low-memory Album applet mode with an on-screen explanation
        // instead of crashing out of memory mid-boot. Title override (hold R
        // while launching any game) and emulators report Application mode.
        if (!(Sm3dlNativeGame::SwitchBootConfigFilePresent("allow_applet_mode") &&
              std::ifstream(titleId.SwitchConfigPath("allow_applet_mode")).good()) &&
            Sm3dlNativeGame::IsSwitchAppletMode()) {
            std::fprintf(stderr, "SM3DL_APPLET_MODE refused (type=%d); title override required\n",
                         static_cast<int>(appletGetAppletType()));
            WriteSwitchBootStatus("applet_mode", "launched in applet mode; title override required");
            Sm3dlNativeGame::ShowSwitchStartupNotice(
                "Full memory mode required",
                "This port needs full memory and cannot run from the Album (applet mode).\n\n"
                "Hold R while starting any installed game to open the Homebrew Menu in title "
                "override mode, then start it again.",
                "Press + or B to return to the Homebrew Menu",
                switchInteractiveLaunch);
            switchExitTeardown.Run();
            (void)MaybeReturnToBenchWaiter(
                titleId, "failed", "launched in applet mode; title override required",
                switchExitTeardown.LeakedWorkerThreads, &benchAutoSleepGuard);
            return 0;
        }
        Sm3dlNativeGame::SwitchLoadingScreen::Instance().Start();
        // Wait to start shader-pack prefetch and HD texture-pack indexing until
        // after LoadTitlePlugin() finishes reading the 32-66 MiB AOT .so so it
        // runs at full sequential microSD throughput without 4-way bus contention.
        // config/exception_selftest (B46, off by default): throw and catch
        // once on the main thread and once on a worker thread and log one line
        // to stderr so the Switch build's unwinding can be verified on demand.
        if (Sm3dlNativeGame::SwitchBootConfigFilePresent("exception_selftest") &&
            std::ifstream(titleId.SwitchConfigPath("exception_selftest"))) {
            const auto selfTest = Sm3dlNativeGame::RunExceptionSelfTest();
            std::fprintf(stderr,
                         "SM3DL_EXCEPTION_SELFTEST %s main=%d(dtors=%d) thread=%d(dtors=%d)\n",
                         selfTest.Passed() ? "ok" : "FAIL",
                         selfTest.MainOk ? 1 : 0, selfTest.MainDtors,
                         selfTest.ThreadOk ? 1 : 0, selfTest.ThreadDtors);
        }
        // Official Horizon OS handheld performance profile (nn::apm):
        // Uses strictly official ApmPerformanceMode_Normal profiles (never
        // touches docked mode, never touches clkrst/pcv). Resolves
        // config/handheld_gpu + config/handheld_ram with automatic legacy
        // config/apm_perf=0 migration -> 307 MHz / 1331 MHz.
        {
            const auto readBootCfgLine = [&](const char* name) -> std::optional<std::string> {
                bool readable = false;
                auto line = Sm3dlNativeGame::ReadSwitchBootConfigFirstLine(name, &readable);
                if (!readable) {
                    return std::nullopt;
                }
                return line.has_value() ? std::move(line) : std::optional<std::string>(std::in_place);
            };
            const auto gpuCfg = readBootCfgLine("handheld_gpu");
            const auto ramCfg = readBootCfgLine("handheld_ram");
            const auto legacyApm = readBootCfgLine("apm_perf");
            const auto gpuMode = Sm3dlNativeGame::ParseHandheldGpuMode(
                gpuCfg.has_value() ? std::optional<std::string_view>(*gpuCfg) : std::nullopt,
                legacyApm.has_value() ? std::optional<std::string_view>(*legacyApm) : std::nullopt);
            const auto ramMode = Sm3dlNativeGame::ParseHandheldRamMode(
                ramCfg.has_value() ? std::optional<std::string_view>(*ramCfg) : std::nullopt,
                legacyApm.has_value() ? std::optional<std::string_view>(*legacyApm) : std::nullopt,
                gpuCfg.has_value());
            const uint32_t startupCfg = Sm3dlNativeGame::ResolveStartupHandheldApmConfig(gpuMode, ramMode);
            Result result = apmInitialize();
            if (R_SUCCEEDED(result)) {
                apmGuard.Active = true;
                Sm3dlNativeGame::SetSwitchApmInitialized(true);
                result = apmSetPerformanceConfiguration(ApmPerformanceMode_Normal, startupCfg);
                if (R_SUCCEEDED(result)) {
                    Sm3dlNativeGame::SetLastAppliedSwitchApmConfig(startupCfg);
                }
                // The profile change above drops the CPU back to the profile
                // clock even while bootFastLoadGuard holds a FastLoad lease;
                // restore FastLoad so boot and shader precompile keep 1785 MHz.
                (void)Sm3dlNativeGame::ReassertSwitchFastLoadBoostIfHeld();
            }
            std::fprintf(stderr,
                         "SM3DL_APM_PERF handheld startup gpu=%s ram=%s profile=0x%08x result=0x%x\n",
                         Sm3dlNativeGame::HandheldGpuModeFileText(gpuMode),
                         Sm3dlNativeGame::HandheldRamModeFileText(ramMode),
                         static_cast<unsigned>(startupCfg), static_cast<unsigned>(result));
        }
        // The system's own gameplay recording (hold the Capture button: the
        // last 30 seconds go to the Album as a video). It works only when
        // the Homebrew Menu was started over a game that allows video
        // capture. Games whose capture mode is "automatic" need nothing;
        // for "enabled" the program has to ask (a 96 MiB buffer), which
        // config/video_capture does. The line shows what the system says.
        {
            bool supported = false;
            const Result query = appletIsGamePlayRecordingSupported(&supported);
            Result init = 0;
            Result state = 0;
            const bool wanted = Sm3dlNativeGame::SwitchBootConfigFilePresent("video_capture") &&
                                std::ifstream(titleId.SwitchConfigPath("video_capture")).good();
            if (wanted) {
                init = appletInitializeGamePlayRecording();
                if (R_SUCCEEDED(init)) {
                    state = appletSetGamePlayRecordingState(true);
                    if (R_SUCCEEDED(state)) {
                        switchExitTeardown.VideoCaptureActive = true;
                    }
                }
            }
            std::fprintf(stderr,
                         "SM3DL_VIDEO_CAPTURE supported=%d query=0x%x requested=%d init=0x%x state=0x%x\n",
                         supported ? 1 : 0, static_cast<unsigned>(query), wanted ? 1 : 0,
                         static_cast<unsigned>(init), static_cast<unsigned>(state));
        }
        Sm3dlNativeGame::Sm3dlWholeAotGcovInitialize();
        // A Mesa built with its Horizon disk cache (see docs) stores compiled
        // GLSL and nvc0 code here; the stock devkitPro Mesa ignores these.
        const std::string mesaCacheDir = titleId.SwitchPath("mesacache");
        setenv("MESA_SHADER_CACHE_DIR", mesaCacheDir.c_str(), 0);
        setenv("MESA_GLSL_CACHE_MAX_SIZE", "128M", 0);
        // SDL's positional face-button convention is useful for portable PC
        // layouts, but the Switch build should follow the labels printed on
        // Joy-Con and Pro Controllers: A is A, B is B, and so on.
        SDL_SetHint(SDL_HINT_GAMECONTROLLER_USE_BUTTON_LABELS, "1");
        launch.ControlConfig = Sm3dlNativeGame::NativeControlPreset(
            Sm3dlNativeGame::NativeControlProfile::Controller);
        std::string defaultProcessManifest = titleId.SwitchProcessManifestPath();
        std::filesystem::path codePatchSelectedPlugin;
        {
            std::optional<std::string> patchCfgText;
            if (Sm3dlNativeGame::SwitchBootConfigFilePresent("code_patch_enabled")) {
                if (std::ifstream f(titleId.SwitchConfigPath("code_patch_enabled")); f) {
                    std::string line;
                    std::getline(f, line);
                    patchCfgText = std::move(line);
                }
            }
            std::optional<std::string> hdHudCfgText;
            if (Sm3dlNativeGame::SwitchBootConfigFilePresent("code_patch_hd_hud")) {
                if (std::ifstream f(titleId.SwitchConfigPath("code_patch_hd_hud")); f) {
                    std::string line;
                    std::getline(f, line);
                    hdHudCfgText = std::move(line);
                }
            }
            const bool patchEnabled = Sm3dlNativeGame::ParseCodePatchEnabledConfig(
                patchCfgText.has_value() ? std::optional<std::string_view>(*patchCfgText) : std::nullopt);
            const bool hdHudEnabled = Sm3dlNativeGame::ParseCodePatchEnabledConfig(
                hdHudCfgText.has_value() ? std::optional<std::string_view>(*hdHudCfgText) : std::nullopt);
            const auto patchPlan = Sm3dlNativeGame::ResolveCtrCodePatchPlan({
                .VanillaGameDir = std::filesystem::path(titleId.SwitchPath("game")),
                .ManifestFilename = titleId.ProcessManifestFilename,
                .PluginFilename = titleId.PluginFilename,
                .ConfigEnabled = patchEnabled,
                .RequirePluginFile = true,
                .HdHudConfigEnabled = hdHudEnabled,
            });
            launch.VanillaGameDirectory = patchPlan.BaseGameDir;
            launch.CodePatchAvailable = patchPlan.Available;
            launch.CodePatchActive = patchPlan.Active;
            launch.CodePatchHdHudAvailable = patchPlan.HdHudToggleable;
            launch.CodePatchHdHudActive = patchPlan.HdHudActive;
            launch.CodePatchLabel = Sm3dlNativeGame::ResolveCodePatchSettingLabel(
                titleId.CodePatchSettingLabel, patchPlan.PatchName);
            launch.CodePatchVariant = patchPlan.PatchVariant;
            launch.CodePatchRomFsDirectory = patchPlan.CompanionRomFsDir;
            launch.CodePatchTextureDirectories = patchPlan.CompanionTextureDirs;
            Sm3dl::Renderer::AzaharTexturePackRuntime::Instance().SetAdditionalLoadDirectories(
                launch.CodePatchTextureDirectories);
            if (patchPlan.Active) {
                defaultProcessManifest = patchPlan.ManifestPath.string();
                codePatchSelectedPlugin = patchPlan.PluginPath;
                std::fprintf(stderr,
                             "SM3DL_CODE_PATCH active=1 available=1 hdhud=%d hdhud_avail=%d manifest=%s plugin=%s romfs=%s tex_roots=%zu\n",
                             patchPlan.HdHudActive ? 1 : 0,
                             patchPlan.HdHudToggleable ? 1 : 0,
                             patchPlan.ManifestPath.string().c_str(),
                             patchPlan.PluginPath.string().c_str(),
                             patchPlan.CompanionRomFsDir.empty()
                                 ? "(none)"
                                 : patchPlan.CompanionRomFsDir.string().c_str(),
                             patchPlan.CompanionTextureDirs.size());
            } else if (patchPlan.Available) {
                std::fprintf(stderr, "SM3DL_CODE_PATCH active=0 available=1 (vanilla)\n");
            }
        }
        std::string defaultResourceRoot = titleId.SwitchPath("resources.o2r");
        std::string defaultSaveData = titleId.SwitchPath("savedata");
        std::string defaultUiProfile(titleId.UiProfile);
        std::string defaultControlsConfig =
            titleId.SwitchConfigPath(titleId.ControlsConfigFilename);
        std::array<char*, 17> homebrewArguments{
            argc > 0 ? argv[0] : const_cast<char*>("sm3dl_native_game.nro"),
            const_cast<char*>("--a32-process-manifest"),
            defaultProcessManifest.data(),
            const_cast<char*>("--resource-root"),
            defaultResourceRoot.data(),
            const_cast<char*>("--renderer"),
            const_cast<char*>("opengl"),
            const_cast<char*>("--save-data"),
            defaultSaveData.data(),
            const_cast<char*>("--ui-profile"),
            defaultUiProfile.data(),
            const_cast<char*>("--controls-config"),
            defaultControlsConfig.data(),
            const_cast<char*>("--gameplay-timing"),
            const_cast<char*>("native30_no_interpolation"),
            const_cast<char*>("--presentation-rate"),
            const_cast<char*>("30"),
        };
        if (StarboardCtr::GetTitleHooks().Native60Hz) {
            homebrewArguments[14] = const_cast<char*>("enhanced60");
            homebrewArguments[16] = const_cast<char*>("60");
        } else {
            // config/fps60: game logic stays at 30 steps per second and the
            // runtime interpolates an extra frame between steps (60 Hz output).
            // Doubles the GPU and render-thread work; pair it with a lower
            // config/resolution_scale.
            // On without the file since 2026-12-08 (B56: the program's defaults are the kit's); 0 turns it off.
            bool fps60 = true;
            if (Sm3dlNativeGame::SwitchBootConfigFilePresent("fps60")) {
                if (std::ifstream fpsFile(titleId.SwitchConfigPath("fps60")); fpsFile) {
                    std::string fpsText;
                    std::getline(fpsFile, fpsText);
                    fps60 = fpsText.empty() || fpsText[0] != '0';
                }
            }
            if (fps60) {
                homebrewArguments[14] = const_cast<char*>("native30_interpolated");
                homebrewArguments[16] = const_cast<char*>("60");
            }
        }
        // config/extra_args.txt: one argument per line, appended to the default
        // homebrew arguments (screenshots, input timelines, diagnostics) so a
        // test run on the console or in an emulator needs no rebuild.
        // Local (non-static) vectors avoid burning 2 of devkitA64's 32 atexit() slots.
        std::vector<std::string> extraArgumentStorage;
        std::vector<char*> extendedArguments;
        if (argc <= 1) {
            // Friendly early check for the most common SD card copy mistake.
            if (switchInteractiveLaunch &&
                (!Sm3dlNativeGame::SwitchBootRootEntryPresent("resources.o2r") ||
                 !std::ifstream(defaultProcessManifest).good())) {
                throw std::runtime_error(
                    std::string("Missing game files in ") + std::string(titleId.SwitchRootDir) +
                    "/. Copy the entire out/sd/switch folder from the build kit onto your SD card.");
            }
            extendedArguments.assign(homebrewArguments.begin(), homebrewArguments.end());
            if (Sm3dlNativeGame::SwitchBootConfigFilePresent("extra_args.txt")) {
                if (std::ifstream extra(titleId.SwitchConfigPath("extra_args.txt")); extra) {
                    std::string line;
                    while (std::getline(extra, line)) {
                        while (!line.empty() && (line.back() == '\r' || line.back() == ' '))
                            line.pop_back();
                        if (!line.empty() && line.front() != '#')
                            extraArgumentStorage.push_back(line);
                    }
                    for (auto& argument : extraArgumentStorage)
                        extendedArguments.push_back(argument.data());
                }
            }
            argc = static_cast<int>(extendedArguments.size());
            argv = extendedArguments.data();
        }
#else
        preparedArguments = PrepareNativeGameArguments(argc, argv);
        if (!preparedArguments.Pointers.empty()) {
            argc = static_cast<int>(preparedArguments.Pointers.size());
            argv = preparedArguments.Pointers.data();
        }
#endif
#if defined(SM3DL_REQUIRE_WHOLE_AOT_PLUGIN_V2)
        std::vector<char*> runtimeArguments;
        bool pluginSelected = false;
        for (int index = 0; index < argc; ++index) {
            if (std::string_view(argv[index]) == "--title-plugin") {
                if (pluginSelected || index + 1 == argc)
                    throw std::runtime_error("--title-plugin requires exactly one path");
                Sm3dlNativeGame::ConfigureTitlePlugin(argv[++index]);
                pluginSelected = true;
            } else {
                runtimeArguments.push_back(argv[index]);
            }
        }
#if defined(__SWITCH__)
        if (!pluginSelected && !codePatchSelectedPlugin.empty()) {
            Sm3dlNativeGame::ConfigureTitlePlugin(codePatchSelectedPlugin);
            pluginSelected = true;
        }
#endif
        argc = static_cast<int>(runtimeArguments.size());
        argv = runtimeArguments.data();
#endif
        if (!ParseSm3dlNativeGameArgs(argc, argv, launch)) {
            PrintSm3dlNativeGameUsage();
            return 2;
        }
#if !defined(__SWITCH__)
        if (!launch.CodePatchAvailable && !launch.A32ProcessManifestPath.empty()) {
            std::optional<std::string> envText;
            if (const char* envVal = std::getenv("SM3DL_CODE_PATCH_ENABLED"); envVal != nullptr) {
                envText = std::string(envVal);
            }
            std::optional<std::string> hdHudEnvText;
            if (const char* envVal = std::getenv("SM3DL_CODE_PATCH_HD_HUD"); envVal != nullptr) {
                hdHudEnvText = std::string(envVal);
            }
            const bool patchEnabled = Sm3dlNativeGame::ParseCodePatchEnabledConfig(
                envText.has_value() ? std::optional<std::string_view>(*envText) : std::nullopt);
            const bool hdHudEnabled = Sm3dlNativeGame::ParseCodePatchEnabledConfig(
                hdHudEnvText.has_value() ? std::optional<std::string_view>(*hdHudEnvText) : std::nullopt);
            const auto& activeTitleId = StarboardCtr::GetTitleIdentity();
#if defined(_WIN32)
            const std::string_view activePluginName = activeTitleId.WindowsPluginFilename;
#else
            const std::string_view activePluginName = activeTitleId.PluginFilename;
#endif
#if defined(SM3DL_REQUIRE_WHOLE_AOT_PLUGIN_V2)
            constexpr bool kRequirePatchPlugin = true;
#else
            constexpr bool kRequirePatchPlugin = false;
#endif
            const auto patchPlan = Sm3dlNativeGame::ResolveCtrCodePatchPlan({
                .VanillaGameDir = launch.A32ProcessManifestPath.parent_path(),
                .ManifestFilename = launch.A32ProcessManifestPath.filename().string(),
                .PluginFilename = activePluginName,
                .ConfigEnabled = patchEnabled,
                .RequirePluginFile = kRequirePatchPlugin,
                .HdHudConfigEnabled = hdHudEnabled,
            });
            launch.VanillaGameDirectory = patchPlan.BaseGameDir;
            launch.CodePatchAvailable = patchPlan.Available;
            launch.CodePatchActive = patchPlan.Active;
            launch.CodePatchHdHudAvailable = patchPlan.HdHudToggleable;
            launch.CodePatchHdHudActive = patchPlan.HdHudActive;
            launch.CodePatchLabel = Sm3dlNativeGame::ResolveCodePatchSettingLabel(
                activeTitleId.CodePatchSettingLabel, patchPlan.PatchName);
            launch.CodePatchVariant = patchPlan.PatchVariant;
            launch.CodePatchRomFsDirectory = patchPlan.CompanionRomFsDir;
            launch.CodePatchTextureDirectories = patchPlan.CompanionTextureDirs;
            Sm3dl::Renderer::AzaharTexturePackRuntime::Instance().SetAdditionalLoadDirectories(
                launch.CodePatchTextureDirectories);
            if (patchPlan.Active) {
                launch.A32ProcessManifestPath = patchPlan.ManifestPath;
#if defined(SM3DL_REQUIRE_WHOLE_AOT_PLUGIN_V2)
                if (!pluginSelected && !patchPlan.PluginPath.empty()) {
                    Sm3dlNativeGame::ConfigureTitlePlugin(patchPlan.PluginPath);
                    pluginSelected = true;
                }
#endif
            }
        }
#endif

#if defined(__SWITCH__)
        std::atomic<bool> postReadTexPackStarted{false};
#endif
#if defined(SM3DL_REQUIRE_WHOLE_AOT_PLUGIN_V2)
#if defined(__SWITCH__)
        Sm3dlNativeGame::SwitchLoadingScreen::Instance().SetStage("loading_title_plugin");
#if defined(__aarch64__) && defined(__ELF__)
        const auto bootPatchStart = std::chrono::steady_clock::now();
        bool bootPatchCacheHit = false;
        bool deferCodeBinPreload = false;
        std::filesystem::path deferredCodeBinPath;
        {
            const auto readToggle = [&](const char* configName) {
                bool enabled = true;
                if (Sm3dlNativeGame::SwitchBootConfigFilePresent(configName)) {
                    if (std::ifstream cfg(titleId.SwitchConfigPath(configName)); cfg) {
                        std::string text;
                        std::getline(cfg, text);
                        if (!text.empty() && (text[0] == '0' || text[0] == 'n' || text[0] == 'N' ||
                                              text[0] == 'f' || text[0] == 'F')) {
                            enabled = false;
                        }
                    }
                }
                return enabled;
            };
            const bool nativeYaz0Enabled = readToggle("native_yaz0");
            const bool nativeLibcEnabled = readToggle("native_libc");
            std::vector<Sm3dlNativeGame::SwitchElfAotProloguePatch> patches;
            const std::filesystem::path gameDir =
                launch.A32ProcessManifestPath.empty()
                    ? std::filesystem::path(titleId.SwitchPath("game"))
                    : launch.A32ProcessManifestPath.parent_path();
            const std::filesystem::path codeBinPath = gameDir / "code.bin";
            if (nativeYaz0Enabled || nativeLibcEnabled) {
                Sm3dlNativeGame::CtrYaz0Functions yaz0Fns{};
                Sm3dlNativeGame::CtrFastLibcFunctions libcFns{};
                bool haveDiscovery = false;
                const std::filesystem::path patchCachePath(titleId.SwitchPath("shadercache/aot_patches.v1.cache"));
                uint64_t codeSize = 0U;
                uint64_t codeFingerprint = 0U;
                if (Sm3dlNativeGame::ComputeFastCodeBinFingerprint(codeBinPath, codeSize, codeFingerprint) &&
                    Sm3dlNativeGame::LoadBootProloguePatchCache(
                        patchCachePath, codeSize, codeFingerprint,
                        nativeYaz0Enabled, nativeLibcEnabled, yaz0Fns, libcFns)) {
                    haveDiscovery = true;
                    bootPatchCacheHit = true;
                    // Defer async code.bin preload until after LoadTitlePlugin()
                    // so the 32-66 MiB AOT .so read gets uncontended SD bandwidth.
                    deferCodeBinPreload = true;
                    deferredCodeBinPath = codeBinPath;
                } else {
                    std::vector<uint8_t> codeBytes;
                    if (Sm3dlNativeGame::ReadFileBuffered512K(codeBinPath, codeBytes)) {
                        if (nativeYaz0Enabled) {
                            Sm3dlNativeGame::FindCtrYaz0Functions(0x00100000U, codeBytes, yaz0Fns);
                        }
                        if (nativeLibcEnabled) {
                            Sm3dlNativeGame::FindCtrFastLibcFunctions(0x00100000U, codeBytes, libcFns);
                        }
                        haveDiscovery = true;
                        const uint64_t memFingerprint =
                            Sm3dlNativeGame::ComputeFastCodeBinFingerprintFromBytes(
                                codeBytes.data(), codeBytes.size());
                        (void)Sm3dlNativeGame::SaveBootProloguePatchCache(
                            patchCachePath, static_cast<uint64_t>(codeBytes.size()),
                            memFingerprint, nativeYaz0Enabled, nativeLibcEnabled,
                            yaz0Fns, libcFns);
                        // Hand code.bin directly to Setup() so it is never read twice.
                        Sm3dlNativeGame::SetPreloadedCodeBin(codeBinPath, std::move(codeBytes));
                    }
                }
                if (haveDiscovery) {
                    if (nativeYaz0Enabled) {
                        if (yaz0Fns.Any()) {
                            Sm3dlNativeGame::SetCtrYaz0FunctionPcs(yaz0Fns);
                            if (yaz0Fns.DecompPc != 0U) {
                                patches.push_back({yaz0Fns.DecompPc,
                                                   reinterpret_cast<uintptr_t>(&sm3dl_fast_yaz0_decomp_entry),
                                                   "yaz0_decomp", false});
                            }
                            if (yaz0Fns.StreamDecompPc != 0U) {
                                patches.push_back({yaz0Fns.StreamDecompPc,
                                                   reinterpret_cast<uintptr_t>(&sm3dl_fast_yaz0_stream_entry),
                                                   "yaz0_stream_decomp", false});
                            }
                            std::fprintf(stderr,
                                         "SM3DL_NATIVE_YAZ0 discovered decomp=0x%08X streamDecomp=0x%08X%s\n",
                                         yaz0Fns.DecompPc, yaz0Fns.StreamDecompPc,
                                         bootPatchCacheHit ? " (cached)" : "");
                        }
                    } else {
                        std::fprintf(stderr, "SM3DL_NATIVE_YAZ0 disabled by config/native_yaz0\n");
                    }
                    if (nativeLibcEnabled) {
                        if (libcFns.Any()) {
                            const auto addEntry = [&](uint32_t pc, void (*fn)() noexcept, const char* label) {
                                if (pc != 0U) {
                                    patches.push_back({pc, reinterpret_cast<uintptr_t>(fn), label, true});
                                }
                            };
                            addEntry(libcFns.MemcpyPc, &sm3dl_fast_memcpy_entry, "aeabi_memcpy");
                            addEntry(libcFns.MemcpyV6Pc, &sm3dl_fast_memcpy_entry, "rt_memcpy_v6");
                            addEntry(libcFns.Memcpy4Pc, &sm3dl_fast_memcpy_entry, "aeabi_memcpy4");
                            addEntry(libcFns.MemmovePc, &sm3dl_fast_memmove_entry, "aeabi_memmove");
                            addEntry(libcFns.MemclrPc, &sm3dl_fast_memclr_entry, "aeabi_memclr");
                            addEntry(libcFns.Memclr4Pc, &sm3dl_fast_memclr_entry, "aeabi_memclr4");
                            addEntry(libcFns.MemsetPc, &sm3dl_fast_memset_entry, "aeabi_memset");
                            addEntry(libcFns.MemsetWordsPc, &sm3dl_fast_memset_entry, "memset_w");
                            addEntry(libcFns.IdivmodPc, &sm3dl_fast_aeabi_idivmod_entry, "aeabi_idivmod");
                            addEntry(libcFns.UidivmodPc, &sm3dl_fast_aeabi_uidivmod_entry, "aeabi_uidivmod");
                            addEntry(libcFns.LdivmodPc, &sm3dl_fast_aeabi_ldivmod_entry, "aeabi_ldivmod");
                            addEntry(libcFns.UldivmodPc, &sm3dl_fast_aeabi_uldivmod_entry, "aeabi_uldivmod");
                            addEntry(libcFns.F2lzPc, &sm3dl_fast_aeabi_f2lz_entry, "aeabi_f2lz");
                            addEntry(libcFns.F2ulzPc, &sm3dl_fast_aeabi_f2ulz_entry, "aeabi_f2ulz");
                            addEntry(libcFns.StrlenPc, &sm3dl_fast_strlen_entry, "strlen");
                            addEntry(libcFns.StrcmpPc, &sm3dl_fast_strcmp_entry, "strcmp");
                            addEntry(libcFns.StreqPc, &sm3dl_fast_streq_entry, "streq");
                            const auto addList = [&](const Sm3dlNativeGame::CtrFastPcList& list,
                                                     void (*fn)() noexcept, const char* label) {
                                for (uint8_t idx = 0U; idx < list.Count; ++idx) {
                                    addEntry(list.Pcs[idx], fn, label);
                                }
                            };
                            addEntry(libcFns.SeadRandomU32Pc, &sm3dl_fast_sead_random_u32_entry, "sead_rand_u32");
                            addList(libcFns.GetPhysicalAddressPcs, &sm3dl_fast_get_phys_addr_entry, "get_phys_addr");
                            addList(libcFns.Vec3AddPcs, &sm3dl_fast_vec3_add_entry, "vec3_add");
                            addList(libcFns.Vec3SubPcs, &sm3dl_fast_vec3_sub_entry, "vec3_sub");
                            addList(libcFns.Vec3MulPcs, &sm3dl_fast_vec3_mul_entry, "vec3_mul");
                            addList(libcFns.Vec3DivPcs, &sm3dl_fast_vec3_div_entry, "vec3_div");
                            addList(libcFns.Vec3ScalePcs, &sm3dl_fast_vec3_scale_entry, "vec3_scale");
                            addList(libcFns.Vec3DivScalarPcs, &sm3dl_fast_vec3_div_scalar_entry, "vec3_div_s");
                            addList(libcFns.Vec3MulAddPcs, &sm3dl_fast_vec3_mul_add_entry, "vec3_madd");
                            addList(libcFns.Vec3CrossPcs, &sm3dl_fast_vec3_cross_entry, "vec3_cross");
                            addList(libcFns.Vec3NormalizePcs, &sm3dl_fast_vec3_normalize_entry, "vec3_norm");
                            addList(libcFns.Mtx34MultVecPcs, &sm3dl_fast_mtx34_mult_vec_entry, "mtx34_mult_vec");
                            addList(libcFns.Mtx33MultVecPcs, &sm3dl_fast_mtx33_mult_vec_entry, "mtx33_mult_vec");
                            addList(libcFns.Mtx34MultVecSrPcs, &sm3dl_fast_mtx34_mult_vec_sr_entry, "mtx34_mult_vec_sr");
                            addList(libcFns.Mtx34MultPcs, &sm3dl_fast_mtx34_mult_entry, "mtx34_mult");
                            addList(libcFns.Mtx33MultPcs, &sm3dl_fast_mtx33_mult_entry, "mtx33_mult");
                            addList(libcFns.Mtx34CopyPcs, &sm3dl_fast_mtx34_copy_entry, "mtx34_copy");
                            addList(libcFns.Mtx33CopyPcs, &sm3dl_fast_mtx33_copy_entry, "mtx33_copy");
                            addList(libcFns.Mtx34FromMtx33Vec3Pcs, &sm3dl_fast_mtx34_from_m33_v3_entry, "mtx34_from_m33v3");
                            addList(libcFns.Mtx44CopyPcs, &sm3dl_fast_mtx44_copy_entry, "mtx44_copy");
                            addList(libcFns.SetMtx34Pcs, &sm3dl_fast_set_mtx34_entry, "set_mtx34");
                            addList(libcFns.SetMtx44Pcs, &sm3dl_fast_set_mtx44_entry, "set_mtx44");
                            addList(libcFns.GrMakePaddingCmdPcs, &sm3dl_fast_gr_make_padding_entry, "gr_pad");
                            addList(libcFns.GrMakeJumpCmdPcs, &sm3dl_fast_gr_make_jump_entry, "gr_jmp");
                            addList(libcFns.GrJumpHelperPutPcs, &sm3dl_fast_gr_jump_helper_put_entry, "gr_put");
                            addList(libcFns.GrUniformMakeLoadCmdPcs, &sm3dl_fast_gr_uniform_load_entry, "gr_uni");
                            addEntry(libcFns.ListNodeInsertFrontPc, &sm3dl_fast_list_node_insert_front_entry, "list_ins_front");
                            addEntry(libcFns.ListNodeErasePc, &sm3dl_fast_list_node_erase_entry, "list_erase");
                            addEntry(libcFns.PtrArraySetBufferPc, &sm3dl_fast_ptr_array_set_buffer_entry, "ptr_arr_setbuf");
                            Sm3dlNativeGame::SetCtrFastMathTables({
                                libcFns.AtanIdxTableAddr,
                                libcFns.SinCosTableAddr,
                            });
                            addEntry(libcFns.AtanIdxCorePc, &sm3dl_fast_atan_idx_core_entry, "atan_idx_core");
                            addEntry(libcFns.SinCosIdxPc, &sm3dl_fast_sincos_idx_entry, "sincos_idx");
                            Sm3dlNativeGame::SetCtrFastCritSecTargets({
                                libcFns.CritSecEnterPc,
                                libcFns.CritSecEnterLockTargetPc,
                                libcFns.CritSecLeavePc,
                                libcFns.CritSecLeaveUnlockTargetPc,
                            });
                            addEntry(libcFns.CritSecEnterPc, &sm3dl_fast_critsec_enter_entry, "critsec_enter");
                            addEntry(libcFns.CritSecEnterOffset16Pc, &sm3dl_fast_critsec_enter_off16_entry, "critsec_enter16");
                            addEntry(libcFns.CritSecLeavePc, &sm3dl_fast_critsec_leave_entry, "critsec_leave");
                            addEntry(libcFns.NwEflkFindPc, &sm3dl_fast_nw_eflk_find_entry, "nw_eflk_find");
                            addEntry(libcFns.NwSlnkFindPc, &sm3dl_fast_nw_slnk_find_entry, "nw_slnk_find");
                            addEntry(libcFns.NwStrPairFindNeg1Pc, &sm3dl_fast_nw_strpair_neg1_entry, "nw_strpair_neg1");
                            addEntry(libcFns.NwStrPairFindU16MaxPc, &sm3dl_fast_nw_strpair_u16max_entry, "nw_strpair_u16max");
                            addEntry(libcFns.ResTableFindPc, &sm3dl_fast_res_table_find_entry, "res_table_find");
                            Sm3dlNativeGame::SetCtrFastRuntimeExtraConfig({
                                libcFns.SeadSlotArrayDefaultSlotOff,
                                libcFns.NwBchVramFlagAddr,
                                libcFns.KclCollisionInitPc,
                                libcFns.KclCollisionInitNewPc,
                                libcFns.KclCollisionInitGlobAddr,
                            });
                            addEntry(libcFns.SeadSlotArrayFindPc, &sm3dl_fast_sead_slot_array_find_entry, "sead_slot_find");
                            addEntry(libcFns.NwBchRelocatePc, &sm3dl_fast_nw_bch_relocate_entry, "nw_bch_reloc");
                            addEntry(libcFns.NwBchUnrelocatePc, &sm3dl_fast_nw_bch_unrelocate_entry, "nw_bch_unreloc");
                            addEntry(libcFns.ResDicFindIndexPc, &sm3dl_fast_res_dic_find_index_entry, "res_dic_find");
                            if (libcFns.KclCollisionInitPc != 0U) {
                                patches.push_back({libcFns.KclCollisionInitPc,
                                                   reinterpret_cast<uintptr_t>(&sm3dl_fast_kcl_init_entry),
                                                   "kcl_init", false});
                                patches.push_back({libcFns.KclCollisionInitPc + 0x8CU,
                                                   reinterpret_cast<uintptr_t>(&sm3dl_fast_kcl_init_resume_entry),
                                                   "kcl_init_resume", false});
                            }
                            Sm3dlNativeGame::SetCtrFastThumbTargets({
                                libcFns.CxaGuardAcquirePc,
                                libcFns.AeabiVecCtorNoCookieNoDtorPc,
                                libcFns.AeabiVecDtorPc,
                                libcFns.ThumbVsnprintfPc,
                                libcFns.ThumbVswprintfPc,
                                libcFns.ThumbMbrlenPc,
                                libcFns.ThumbMbrtowcPc,
                                libcFns.ThumbLcCtypePtrAddr,
                            });
                            std::vector<Sm3dlNativeGame::RustAotThumbFastEntry> thumbFastEntries;
                            const auto addThumbEntry = [&](uint32_t pc, void (*fn)() noexcept) {
                                if (pc != 0U) {
                                    thumbFastEntries.push_back({
                                        pc | 1U,
                                        reinterpret_cast<const void*>(fn),
                                    });
                                }
                            };
                            addThumbEntry(libcFns.CxaGuardAcquirePc, &sm3dl_fast_cxa_guard_acquire_entry);
                            addThumbEntry(libcFns.AeabiVecCtorNoCookieNoDtorPc, &sm3dl_fast_aeabi_vec_ctor_entry);
                            if (libcFns.AeabiVecCtorNoCookieNoDtorPc != 0U) {
                                addThumbEntry(libcFns.AeabiVecCtorNoCookieNoDtorPc + 0x16U, &sm3dl_fast_aeabi_vec_ctor_resume_entry);
                                addThumbEntry(libcFns.AeabiVecCtorNoCookieNoDtorPc + 0x18U, &sm3dl_fast_aeabi_vec_ctor_resume_step_entry);
                            }
                            addThumbEntry(libcFns.AeabiVecDtorPc, &sm3dl_fast_aeabi_vec_dtor_entry);
                            if (libcFns.AeabiVecDtorPc != 0U) {
                                addThumbEntry(libcFns.AeabiVecDtorPc + 0x18U, &sm3dl_fast_aeabi_vec_dtor_resume_entry);
                                addThumbEntry(libcFns.AeabiVecDtorPc + 0x12U, &sm3dl_fast_aeabi_vec_dtor_resume_step_entry);
                            }
                            addThumbEntry(libcFns.ThumbPtrNullOrZeroPc, &sm3dl_fast_thumb_ptr_null_or_zero_entry);
                            addThumbEntry(libcFns.ThumbMemcmpPc, &sm3dl_fast_thumb_memcmp_entry);
                            addThumbEntry(libcFns.ThumbWcslenPc, &sm3dl_fast_thumb_wcslen_entry);
                            addThumbEntry(libcFns.ThumbWcsncmpPc, &sm3dl_fast_thumb_wcsncmp_entry);
                            addThumbEntry(libcFns.ThumbVsnprintfPc, &sm3dl_fast_thumb_vsnprintf_entry);
                            addThumbEntry(libcFns.ThumbVswprintfPc, &sm3dl_fast_thumb_vswprintf_entry);
                            if (libcFns.ThumbLcCtypePtrAddr != 0U) {
                                addThumbEntry(libcFns.ThumbMbrlenPc, &sm3dl_fast_thumb_mbrlen_entry);
                                addThumbEntry(libcFns.ThumbMbrtowcPc, &sm3dl_fast_thumb_mbrtowc_entry);
                            }
                            Sm3dlNativeGame::SetRustAotThumbFastEntries(thumbFastEntries);
                            std::fprintf(
                                stderr,
                                "SM3DL_NATIVE_LIBC discovered count=%zu memcpy=0x%08X memcpyv6=0x%08X memcpy4=0x%08X "
                                "memmove=0x%08X memclr=0x%08X memclr4=0x%08X memset=0x%08X "
                                "idiv=0x%08X uidiv=0x%08X ldiv=0x%08X uldiv=0x%08X f2lz=0x%08X f2ulz=0x%08X "
                                "strlen=0x%08X strcmp=0x%08X streq=0x%08X rand32=0x%08X "
                                "phys=0x%08X(%u) v3add=0x%08X v3sub=0x%08X v3mul=0x%08X v3div=0x%08X "
                                "v3sc=0x%08X v3ds=0x%08X v3ma=0x%08X v3cr=0x%08X v3nm=0x%08X "
                                "m34v=0x%08X(%u) m33v=0x%08X m34sr=0x%08X m34m=0x%08X(%u) m33m=0x%08X "
                                "m34c=0x%08X(%u) m33c=0x%08X m34f=0x%08X m44c=0x%08X(%u) sm34=0x%08X sm44=0x%08X "
                                "grpad=0x%08X grjmp=0x%08X grput=0x%08X gruni=0x%08X "
                                "lnif=0x%08X lner=0x%08X pasb=0x%08X atan=0x%08X sc=0x%08X "
                                "csent=0x%08X cs16=0x%08X cslev=0x%08X cxa=0x%08X vct=0x%08X vdt=0x%08X "
                                "tpnz=0x%08X tmcmp=0x%08X twlen=0x%08X twncmp=0x%08X "
                                "eflk=0x%08X slnk=0x%08X epair=0x%08X spair=0x%08X rtab=0x%08X "
                                "ssaf=0x%08X bchr=0x%08X bchu=0x%08X rdic=0x%08X kcl=0x%08X%s\n",
                                libcFns.Count(), libcFns.MemcpyPc, libcFns.MemcpyV6Pc, libcFns.Memcpy4Pc,
                                libcFns.MemmovePc, libcFns.MemclrPc, libcFns.Memclr4Pc,
                                libcFns.MemsetPc, libcFns.IdivmodPc, libcFns.UidivmodPc,
                                libcFns.LdivmodPc, libcFns.UldivmodPc, libcFns.F2lzPc, libcFns.F2ulzPc,
                                libcFns.StrlenPc, libcFns.StrcmpPc, libcFns.StreqPc,
                                libcFns.SeadRandomU32Pc,
                                libcFns.GetPhysicalAddressPcs.First(), libcFns.GetPhysicalAddressPcs.Count,
                                libcFns.Vec3AddPcs.First(), libcFns.Vec3SubPcs.First(),
                                libcFns.Vec3MulPcs.First(), libcFns.Vec3DivPcs.First(),
                                libcFns.Vec3ScalePcs.First(), libcFns.Vec3DivScalarPcs.First(),
                                libcFns.Vec3MulAddPcs.First(), libcFns.Vec3CrossPcs.First(),
                                libcFns.Vec3NormalizePcs.First(),
                                libcFns.Mtx34MultVecPcs.First(), libcFns.Mtx34MultVecPcs.Count,
                                libcFns.Mtx33MultVecPcs.First(), libcFns.Mtx34MultVecSrPcs.First(),
                                libcFns.Mtx34MultPcs.First(), libcFns.Mtx34MultPcs.Count,
                                libcFns.Mtx33MultPcs.First(),
                                libcFns.Mtx34CopyPcs.First(), libcFns.Mtx34CopyPcs.Count,
                                libcFns.Mtx33CopyPcs.First(), libcFns.Mtx34FromMtx33Vec3Pcs.First(),
                                libcFns.Mtx44CopyPcs.First(), libcFns.Mtx44CopyPcs.Count,
                                libcFns.SetMtx34Pcs.First(), libcFns.SetMtx44Pcs.First(),
                                libcFns.GrMakePaddingCmdPcs.First(),
                                libcFns.GrMakeJumpCmdPcs.First(), libcFns.GrJumpHelperPutPcs.First(),
                                libcFns.GrUniformMakeLoadCmdPcs.First(),
                                libcFns.ListNodeInsertFrontPc, libcFns.ListNodeErasePc,
                                libcFns.PtrArraySetBufferPc, libcFns.AtanIdxCorePc,
                                libcFns.SinCosIdxPc,
                                libcFns.CritSecEnterPc, libcFns.CritSecEnterOffset16Pc,
                                libcFns.CritSecLeavePc,
                                libcFns.CxaGuardAcquirePc, libcFns.AeabiVecCtorNoCookieNoDtorPc,
                                libcFns.AeabiVecDtorPc, libcFns.ThumbPtrNullOrZeroPc,
                                libcFns.ThumbMemcmpPc, libcFns.ThumbWcslenPc,
                                libcFns.ThumbWcsncmpPc,
                                libcFns.NwEflkFindPc, libcFns.NwSlnkFindPc,
                                libcFns.NwStrPairFindNeg1Pc, libcFns.NwStrPairFindU16MaxPc,
                                libcFns.ResTableFindPc,
                                libcFns.SeadSlotArrayFindPc,
                                libcFns.NwBchRelocatePc,
                                libcFns.NwBchUnrelocatePc,
                                libcFns.ResDicFindIndexPc,
                                libcFns.KclCollisionInitPc,
                                bootPatchCacheHit ? " (cached)" : "");
                        }
                    } else {
                        std::fprintf(stderr, "SM3DL_NATIVE_LIBC disabled by config/native_libc\n");
                    }
                }
            } else {
                deferCodeBinPreload = true;
                deferredCodeBinPath = codeBinPath;
                std::fprintf(stderr, "SM3DL_NATIVE_YAZ0 and SM3DL_NATIVE_LIBC disabled by config\n");
            }
            Sm3dlNativeGame::SetSwitchElfAotProloguePatches(patches);
            std::vector<Sm3dlNativeGame::SwitchElfAotImm32Patch> imm32Patches;
            for (const StarboardCtr::TitleAotImm32Patch& p : StarboardCtr::GetTitleHooks().AotImm32Patches) {
                imm32Patches.push_back({p.OwnerGuestPc, p.OldImm32, p.NewImm32, p.MaxMatches});
            }
            Sm3dlNativeGame::SetSwitchElfAotImm32Patches(imm32Patches);
        }
        const double bootPatchMs =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - bootPatchStart).count();
        const auto bootPluginStart = std::chrono::steady_clock::now();
        std::atomic<bool> postReadCodeBinStarted{false};
        struct ScopedClearPostReadCb {
            ~ScopedClearPostReadCb() { Sm3dlNativeGame::SetSwitchElfPostReadCallback({}); }
        } clearPostReadCbGuard;
        Sm3dlNativeGame::SetSwitchElfPostReadCallback([&]() {
            if (deferCodeBinPreload && !deferredCodeBinPath.empty() &&
                !postReadCodeBinStarted.exchange(true, std::memory_order_acq_rel)) {
                Sm3dlNativeGame::BeginAsyncPreloadCodeBin(deferredCodeBinPath);
            }
            if (!postReadTexPackStarted.exchange(true, std::memory_order_acq_rel)) {
                Fast::Deko3dBeginEarlyTexturePackInit();
            }
        });
#endif
#endif
        if (!Sm3dlNativeGame::Sm3dlWholeAotPluginV2Available()) {
            const std::string& detail = Sm3dlNativeGame::SwitchTitlePluginLoadError();
            std::string message =
                "The title AOT module is missing or incompatible with this runtime "
                "(ABI v2 / memory observation v3 required). Rebuild it with the PC build kit.";
            if (!detail.empty()) {
                message += "\n\nDetails: " + detail;
            }
            throw std::runtime_error(message);
        }
#if defined(__SWITCH__) && defined(__aarch64__) && defined(__ELF__)
        Sm3dlNativeGame::SetSwitchElfPostReadCallback({});
        (void)Sm3dlNativeGame::RecordBootTimelineStage("plugin_loaded");
        const double bootPluginMs =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - bootPluginStart).count();
        std::fprintf(stderr, "SM3DL_BOOT_MAIN patch_cache=%s patch_ms=%.1f plugin_ms=%.1f\n",
                     bootPatchCacheHit ? "hit" : "miss", bootPatchMs, bootPluginMs);
        if (deferCodeBinPreload && !deferredCodeBinPath.empty() &&
            !postReadCodeBinStarted.load(std::memory_order_acquire)) {
            Sm3dlNativeGame::BeginAsyncPreloadCodeBin(deferredCodeBinPath);
        }
#endif
#endif
#if defined(__SWITCH__)
        // Verify the shader precompile stamp FIRST while the microSD bus is
        // idle (a warm-boot stamp check takes only a few ms and must precede
        // shader-pack prefetch so a recipe update never races a background
        // reader), then launch shader-pack prefetch and HD texture-pack
        // indexing in parallel with RomFS/manifest mount, SDL/audio init, and
        // Deko3D device/swapchain creation.
        {
            bool foldReadable = false;
            const auto foldLine =
                Sm3dlNativeGame::ReadSwitchBootConfigFirstLine("deko3d_depth_bias_fold", &foldReadable);
            Fast::Renderer3ds::SetPicaDepthBiasFoldMode(
                Fast::Deko3d::ParseDeko3dDepthBiasFoldConfig(
                    foldReadable, foldLine.has_value() ? std::string_view(*foldLine) : std::string_view{}));

            const std::filesystem::path manifestDir =
                launch.A32ProcessManifestPath.empty()
                    ? std::filesystem::path(titleId.SwitchPath("game"))
                    : launch.A32ProcessManifestPath.parent_path();
            const std::filesystem::path baseGameDir =
                launch.VanillaGameDirectory.empty() ? manifestDir : launch.VanillaGameDirectory;
            const std::filesystem::path romfsPath = baseGameDir / "romfs.bin";
            const std::filesystem::path codeBinPath =
                Sm3dlNativeGame::ResolveShaderPrecompileCodeBinPath(baseGameDir, manifestDir);
            if (!Sm3dlNativeGame::RunSwitchShaderPrecompileIfNeeded(
                    std::filesystem::path(std::string(titleId.SwitchRootDir)),
                    romfsPath, codeBinPath)) {
                WriteSwitchBootStatus("cancelled", "closed during shader setup");
                switchExitTeardown.Run();
                (void)MaybeReturnToBenchWaiter(
                    titleId, "cancelled", "closed during shader setup",
                    switchExitTeardown.LeakedWorkerThreads, &benchAutoSleepGuard);
                return 0;
            }
        }
        (void)Sm3dlNativeGame::RecordBootTimelineStage("shader_precompile_checked");
        Fast::Deko3dBeginPrefetchShaderPack();
        if (!postReadTexPackStarted.load(std::memory_order_acquire)) {
            Fast::Deko3dBeginEarlyTexturePackInit();
        }
        WriteSwitchBootStatus("launching");
#endif
        ConfigurePicaAotShaders(launch);
#ifdef SM3DL_NATIVE_A32_WINDOW_AVAILABLE
        runtimeEntered = true;
        RunSm3dlNativeA32Window(launch);
        ClearLaunchMarkerForDemo();
        // The A32 window owns objects that refer back to the host context.
        // Destroy those locals on return before tearing the context down.
        DestroyContextForDemo();
#if defined(__SWITCH__)
        WriteSwitchBootStatus("completed");
        switchExitTeardown.Run();
        (void)MaybeReturnToBenchWaiter(titleId, "completed", {},
                                       switchExitTeardown.LeakedWorkerThreads,
                                       &benchAutoSleepGuard);
#endif
        return 0;
#else
        throw std::runtime_error(
            "native A32 window runtime is unavailable in this build");
#endif
    } catch (const std::exception& ex) {
        const char* message = ex.what() != nullptr ? ex.what() : "exception";
        std::cerr << "sm3dl_native_game: " << message << '\n';
#if defined(__SWITCH__)
        try {
            WriteSwitchBootStatus("failed", message);
        } catch (...) {
        }
#endif
        LogFatalErrorForDemo(message);
        Sm3dlNativeGame::StopSwitchLoadingScreenFramebuffer();
        DestroyContextForDemo();
#if defined(__SWITCH__)
        switchExitTeardown.Run();
        if (MaybeReturnToBenchWaiter(titleId, "failed", message,
                                     switchExitTeardown.LeakedWorkerThreads,
                                     &benchAutoSleepGuard)) {
            return 1;
        }
        if (switchInteractiveLaunch) {
            Sm3dlNativeGame::ShowSwitchStartupNotice(
                runtimeEntered ? "Runtime error" : "Could not start",
                message,
                "Press + or B to return to the Homebrew Menu",
                true);
        }
#endif
        return 1;
    } catch (...) {
        constexpr const char* kUnknownMessage = "unknown exception";
        std::cerr << "sm3dl_native_game: " << kUnknownMessage << '\n';
#if defined(__SWITCH__)
        try {
            WriteSwitchBootStatus("failed", kUnknownMessage);
        } catch (...) {
        }
#endif
        LogFatalErrorForDemo(kUnknownMessage);
        Sm3dlNativeGame::StopSwitchLoadingScreenFramebuffer();
        DestroyContextForDemo();
#if defined(__SWITCH__)
        switchExitTeardown.Run();
        if (MaybeReturnToBenchWaiter(titleId, "failed", kUnknownMessage,
                                     switchExitTeardown.LeakedWorkerThreads,
                                     &benchAutoSleepGuard)) {
            return 1;
        }
        if (switchInteractiveLaunch) {
            Sm3dlNativeGame::ShowSwitchStartupNotice(
                runtimeEntered ? "Runtime error" : "Could not start",
                kUnknownMessage,
                "Press + or B to return to the Homebrew Menu",
                true);
        }
#endif
        return 1;
    }
}
