// Native A32 window session: setup (process image, host services, renderer, UI, initial state).
#include "sm3dl_native_settings_menu_runtime.h"
#include "starboard_hd_rumble.h"
#include "starboard_mii_bridge.h"
#include "sm3dl_native_a32_ctr_host.h"
#include "ctr_layered_romfs.h"
#include "fast/sm3dl/gl_widescreen_menu_policy.h"
#include "sm3dl_native_a32_window_session.h"
#include "sm3dl_game_language_panel.h"
#include "sm3dl_savestate_panel.h"
#include "sm3dl_native_controls_settings_panel.h"
#ifdef SM3DL_WHOLE_AOT_PRODUCT_MODE
#include "sm3dl_native_crash_diagnostics.h"
#endif
#include "sm3dl_native_a32_registry.h"
#include "sm3dl_native_pica_vulkan_bridge.h"
#include "sm3dl_native_true_aot_blocks.h"
#include "fast/sm3dl/graphics_settings_persistence.h"
#include "ship/controller/physicaldevice/ConnectedPhysicalDeviceManager.h"
#include "sm3dl_video_settings_panel.h"
#include "sm3dl_native_a32_ctr_save_safety.h"
#include "sm3dl_native_guest_overrides.h"
#include "sm3dl_boot_fast_cache.h"
#include "sm3dl_hang_watchdog.h"
#include "sm3dl_switch_clocks.h"
#include "sm3dl_switch_threads.h"
#include "sm3dl_switch_cpu_boost.h"
#include "sm3dl_switch_loading_screen.h"
#if defined(__SWITCH__)
#include "sm3dl_switch_shader_precompile.h"
#endif
#include <cmath>
#if defined(__SWITCH__)
#include <EGL/egl.h>
#include <glad/glad.h>
#include <switch.h>
#include "fast/backends/gfx_sdl.h"
#include <algorithm>
#include <fstream>
#endif
// Deko3dRendererSelected() (always false outside the Switch): the Linux build
// of the windowed executable did not compile without this include.
#include "fast/backends/gfx_deko3d.h"
#include "fast/backends/gfx_pica_raw_texture_copy.h"
#include "sm3dl_native_pica_program_descriptor.h"
#include <cstdlib>
#include <fstream>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
#include "sm3dl_native_direct_aot.h"
#include "sm3dl_title_grass_rules.h"
#include "starboard_title_hooks.h"
#include "fast/sm3dl/graphics_settings_persistence.h"
#include "fast/sm3dl/gl_widescreen_policy.h"

#if defined(__SWITCH__)
// libnx's copy of the program's arguments; argv[0] is the program file the Homebrew Menu's loader started.
extern "C" {
extern int __system_argc;
extern char** __system_argv;
}
#endif

namespace Sm3dlA32Window {

#if defined(__SWITCH__)
bool SwitchConfigFilePresent(std::string_view name);
#endif

namespace {

#if defined(__SWITCH__)
std::ifstream OpenSwitchBootConfig(const char* name,
                                   std::ios::openmode mode = std::ios::in) {
  if (!SwitchConfigFilePresent(name)) {
    std::ifstream missing;
    missing.setstate(std::ios::failbit);
    return missing;
  }
  return std::ifstream(
      StarboardCtr::GetTitleHooks().Identity.SwitchConfigPath(name), mode);
}

bool HasSwitchBootConfig(const char* name) {
  if (!SwitchConfigFilePresent(name)) {
    return false;
  }
  std::error_code ec;
  return std::filesystem::exists(
      StarboardCtr::GetTitleHooks().Identity.SwitchConfigPath(name), ec);
}
#endif

struct ScopedThreadJoin {
  std::thread Thread;
  ~ScopedThreadJoin() {
    if (Thread.joinable()) {
      Thread.join();
    }
  }
  void Join() {
    if (Thread.joinable()) {
      Thread.join();
    }
  }
};

std::vector<Sm3dlNativeGame::Sm3dlPicaPhysicalMemoryRegion>
BuildPicaMemoryRegions(
    const Sm3dlNativeGame::NativeA32ProcessImageManifest &manifest) {
  std::vector<Sm3dlNativeGame::Sm3dlPicaPhysicalMemoryRegion> regions{
      {0x20000000U, manifest.LinearHeapBaseAddress, manifest.LinearHeapSize}};
  for (const auto &region : manifest.SystemRegions) {
    if (region.Name == "ctr_vram") {
      regions.push_back({0x18000000U, region.Address, region.MappedSize});
      break;
    }
  }
  return regions;
}

#if defined(__SWITCH__)
constexpr uint32_t kSwitchAudioDumpSeconds = 60U;
// Horizon's renderer runs at 48 kHz: handing it 48 kHz PCM leaves no rate
// conversion outside the game's own resampler.
constexpr uint32_t kSwitchDefaultAudioSampleRate = 48000U;
// Frames per SDL device buffer. devkitPro's SDL (audren backend) keeps two
// such buffers and queues at most one per 5 ms renderer frame, so a buffer must
// last well over 5 ms: the former 160 frames (4.9 ms at 32728 Hz) delivered
// 32000 frames/s for a 32728 Hz voice and starved it continuously.
// SWITCHAUDIO_PlayDevice queues buffer i behind the playing one and polls, one
// renderer frame at a time, until i plays: the thread then has one buffer
// minus up to two 5 ms frames (polling and the renderer's lead) to queue the
// next. 512 frames (10.7 ms) left ~1 ms; the console's host queue grew as if
// the device drained 5-10% below 48 kHz, i.e. the voice ran dry between
// buffers (heard as grain). 1024 frames (21.3 ms) leave ~11 ms.
constexpr uint32_t kSwitchAudioDeviceFrames = 1024U;

// config/audio_sample_rate: a number in Hz (8000-192000); absent or invalid
// selects 48000. "32728" restores the former output at the DSP's own rate.
uint32_t ReadSwitchAudioSampleRate() {
  const std::string path =
      StarboardCtr::GetTitleHooks().Identity.SwitchConfigPath("audio_sample_rate");
  std::ifstream input = OpenSwitchBootConfig("audio_sample_rate");
  if (!input) {
    return kSwitchDefaultAudioSampleRate;
  }
  long long value = 0;
  if (!(input >> value) || value < 8000 || value > 192000) {
    std::fprintf(stderr, "audio: ignoring invalid %s\n", path.c_str());
    return kSwitchDefaultAudioSampleRate;
  }
  return static_cast<uint32_t>(value);
}

// config/audio_device_frames: frames per SDL device buffer (256-4096). The
// audren backend keeps only two such buffers, so this is the slack the SDL
// audio thread has before the voice runs dry.
uint32_t ReadSwitchAudioDeviceFrames() {
  std::ifstream input = OpenSwitchBootConfig("audio_device_frames");
  long long value = 0;
  if (!input || !(input >> value) || value < 256 || value > 4096) {
    return kSwitchAudioDeviceFrames;
  }
  return static_cast<uint32_t>(value);
}
#endif

// config/audio_target_frames: device frames the host audio stream holds
// queued (512-16384; absent = the player's 2480). Less is less delay between
// picture and sound (about 21 ms per 1024 frames at 48 kHz, on top of the
// device's own two buffers) and more risk of the queue running dry
// (crackle) when the game delivers its audio in bursts.
std::optional<int32_t> ReadAudioTargetFrames() {
#if defined(__SWITCH__)
  std::ifstream input = OpenSwitchBootConfig("audio_target_frames");
  long long value = 0;
  if (!input || !(input >> value) || value < 512 || value > 16384) return std::nullopt;
  return static_cast<int32_t>(value);
#else
  const char *text = std::getenv("SM3DL_AUDIO_TARGET_FRAMES");
  if (text == nullptr) return std::nullopt;
  const long long value = std::strtoll(text, nullptr, 10);
  if (value < 512 || value > 16384) return std::nullopt;
  return static_cast<int32_t>(value);
#endif
}

// Host audio stream switches: on the Switch config/audio_thread and
// config/audio_stretch ("0" turns each off; absent = on); on the desktop
// SM3DL_AUDIO_THREAD / SM3DL_AUDIO_STRETCH ("1" turns each on).
bool ReadHostAudioSwitch(const char *configName, const char *environmentName) {
#if defined(__SWITCH__)
  (void)environmentName;
  std::ifstream input = OpenSwitchBootConfig(configName);
  if (!input) {
    return true;
  }
  std::string value;
  input >> value;
  return value != "0";
#else
  (void)configName;
  const char *value = std::getenv(environmentName);
  return value != nullptr && std::string_view(value) == "1";
#endif
}

} // namespace

void NativeA32WindowSession::Setup() {
  // Before any settings load: configurations older than schema 15 take the
  // title's shipped grass source and mask rules.
  const auto& titleHooks = StarboardCtr::GetTitleHooks();
  if (titleHooks.InstallGraphicsDefaults != nullptr) {
    titleHooks.InstallGraphicsDefaults();
  } else if (StarboardCtr::UsesSm3dlDefaultGrassRules(titleHooks)) {
    Fast::Sm3dl::InstallTitleGrassRuleDefaults(Sm3dlNativeGame::Sm3dlTitleGrassRuleDefaults());
  } else {
    Fast::Sm3dl::ClearTitleGrassRuleDefaults();
  }
  if (launch.Host.Renderer != "opengl" &&
      launch.Host.Renderer != "nri" &&
      launch.Host.Renderer != "vulkan") {
    throw std::runtime_error(
        "the native process requires the OpenGL or NRI/Vulkan backend");
  }

  controlConfigRuntime =
      std::make_shared<Sm3dlNativeGame::NativeControlConfigRuntime>(
          launch.ControlConfigPath, launch.ControlConfig);
#if defined(__SWITCH__)
  gSwitchUiProfile = Sm3dlNativeGame::Sm3dlUiProfileName(launch.UiProfile);
  gSwitchGameplayTiming =
      Sm3dlNativeGame::GameplayTimingModeName(launch.GameplayTiming);
  gSwitchControlProfile = Sm3dlNativeGame::NativeControlProfileName(
      controlConfigRuntime->Snapshot().Config.Profile);
  gSwitchPresentationRateHz = launch.PresentationRateHz;
  gSwitchWholeAotBlockBudget = launch.WholeAotBlockBudget;
  gSwitchPicaGeometryCacheEnabled =
      !launch.DisableOpenGlPicaGeometryCache;
#endif

  Sm3dlNativeGame::SwitchLoadingScreen::Instance().SetStage("reading_game_files");
  manifest = Sm3dlNativeGame::LoadNativeA32ProcessImageManifest(
      launch.A32ProcessManifestPath, &error);
  if (!manifest.has_value()) {
    throw std::runtime_error(error);
  }
  if (Sm3dlNativeGame::ApplyMinAppMemoryBytes(*manifest,
                                              titleHooks.MinAppMemoryBytes)) {
    std::fprintf(stderr, "SM3DL_APPMEM expanded linear_heap=%zu MiB\n",
                 manifest->LinearHeapSize >> 20U);
  }
#if defined(__SWITCH__)
  WriteSwitchBootStage("manifest_loaded");
#else
  Sm3dlNativeGame::SwitchLoadingScreen::Instance().SetStage("manifest_loaded");
#endif
  // Consume the preloaded code.bin from main() (or wait for its async preload
  // started during LoadTitlePlugin) without blocking early Setup() work. Falls
  // back to a single 512 KiB buffered read if main() did not preload it.
  std::vector<uint8_t> codeBinBytes;
  bool codeBinReadOk = false;
  ScopedThreadJoin codeBinReadThread;
  if (!manifest->CodeBinPath.empty()) {
    const std::filesystem::path codeBinPath = manifest->CodeBinPath;
    codeBinReadThread.Thread = std::thread([codeBinPath, &codeBinBytes, &codeBinReadOk] {
      try {
        if (Sm3dlNativeGame::TakePreloadedCodeBin(codeBinPath, codeBinBytes)) {
          codeBinReadOk = true;
          return;
        }
        codeBinReadOk = Sm3dlNativeGame::ReadFileBuffered512K(
            codeBinPath, codeBinBytes, 64U * 1024U * 1024U);
      } catch (...) {
        codeBinReadOk = false;
      }
    });
  }
  titleProfile = titleHooks.SelectProfile != nullptr
                     ? titleHooks.SelectProfile(manifest->TitleId)
                     : Sm3dlNativeGame::SelectCtrTitleProfile(manifest->TitleId);
  Ship::ConnectedPhysicalDeviceManager::SetSwitchCrossedShoulders(
      titleProfile.ZlZrAsShoulders);
  genericTitle = !titleProfile.LegacyGuestHooks;
  gForegroundSpinSlices = titleProfile.ForegroundSpinSlices;
#if defined(__SWITCH__)
  if (std::ifstream file = OpenSwitchBootConfig("foreground_spin_slices"); file) {
    file >> gForegroundSpinSlices;
  }
#else
  if (const char* value = std::getenv("SM3DL_FOREGROUND_SPIN_SLICES")) {
    gForegroundSpinSlices = static_cast<uint32_t>(std::strtoul(value, nullptr, 10));
  }
#endif
  std::fprintf(stderr, "SM3DL_FOREGROUND_SPIN slices=%u%s\n", gForegroundSpinSlices,
               gForegroundSpinSlices == 0U ? " (off: runs until the threads wait)" : "");
  std::fprintf(stderr,
               "SM3DL_TITLE_PROFILE title_id=%016llx profile=%s\n",
               static_cast<unsigned long long>(manifest->TitleId.value_or(0U)),
               std::string(titleProfile.Name).c_str());

  if (!launch.ScenarioId.empty()) {
    scenarioCatalog =
        Sm3dlNativeGame::LoadNativeScenarioCatalog(launch.ScenarioCatalogPath);
    const auto *recipe = Sm3dlNativeGame::FindNativeScenarioRecipe(
        *scenarioCatalog, launch.ScenarioId);
    if (recipe == nullptr) {
      throw std::runtime_error("unknown structural scenario: " +
                               launch.ScenarioId);
    }
    scenarioBootstrap.emplace(scenarioCatalog->Runtime, *recipe);
    std::cout << "sm3dl_native_game: structural scenario " << recipe->Id
              << " selects " << recipe->ScenePath << " entrance "
              << recipe->EntranceIndex << '\n';
  }

  picaFrontend.SetDiagnosticHistoryEnabled(false);
  picaCompositionDomain =
      Sm3dlNativeGame::Sm3dlPicaCompositionDomain::Unknown;
  // Detect languages from the mounted RomFS without throwing (Switch builds
  // must not throw C++ exceptions at boot). Auto follows Nintendo Switch
  // system language unless overridden by config/language (or SM3DL_LANGUAGE),
  // skipping system-language lookup on deterministic benchmarks/timelines.
  std::string langDetectError;
  std::optional<uint8_t> detectedSystemRegion;
  uint32_t detectedRegionMask = 0U;
  auto detectedLanguages = Sm3dlNativeGame::TryDetectGameLanguages(
      manifest->RomFsImagePath, manifest->RomFsImageOffset,
      manifest->RomFsImageSize, &langDetectError, &detectedSystemRegion,
      manifest->TitleId, &detectedRegionMask);
  if (detectedLanguages.empty()) {
    detectedLanguages.push_back({"en", "English", 1U});
  }
  const bool forceSystemLanguage =
#if defined(__SWITCH__)
      HasSwitchBootConfig("use_system_language");
#else
      false;
#endif
  const bool deterministicLangRun =
      !forceSystemLanguage &&
      (launch.Host.ThroughputBenchmark || !launch.Host.InputTimelinePath.empty());
  const std::optional<uint8_t> switchSystemLang =
      deterministicLangRun ? std::nullopt
                           : Sm3dlNativeGame::QuerySwitchSystemLanguageId();
  std::string configuredLanguageCode;
#if defined(__SWITCH__)
  {
    std::ifstream langFile = OpenSwitchBootConfig("language", std::ios::binary);
    if (langFile) {
      std::getline(langFile, configuredLanguageCode);
    }
  }
  const std::filesystem::path languageJsonPath =
      titleHooks.Identity.SwitchConfigPath("sm3dl_game_language.json");
  const std::filesystem::path legacyLanguageJsonPath =
      titleHooks.Identity.SwitchConfigPath("game_language.json");
#else
  if (const char* envLang = std::getenv("SM3DL_LANGUAGE"); envLang != nullptr) {
    configuredLanguageCode = envLang;
  }
  const std::filesystem::path languageJsonPath =
      std::filesystem::path(launch.Host.ConfigurationPath).parent_path() /
      "sm3dl_game_language.json";
  const std::filesystem::path legacyLanguageJsonPath =
      std::filesystem::path(launch.Host.ConfigurationPath).parent_path() /
      "game_language.json";
#endif
  const Sm3dlNativeGame::GameLanguage activeLanguage =
      Sm3dlNativeGame::ResolveGameLanguage(
          detectedLanguages, configuredLanguageCode, switchSystemLang);
  const std::string autoUiLanguageCode =
      Sm3dlNativeGame::ResolveUiLanguageCode(
          activeLanguage, "", switchSystemLang);
  const std::string activeUiLanguageCode =
      Sm3dlNativeGame::ResolveUiLanguageCode(
          activeLanguage, configuredLanguageCode, switchSystemLang);
  languageSettings = std::make_shared<Sm3dlNativeGame::GameLanguageSettings>(
      languageJsonPath, detectedLanguages, legacyLanguageJsonPath,
      activeLanguage.SystemId);
  hostConfig.SystemLanguage = activeLanguage.SystemId;
  if (detectedRegionMask != 0U) {
    if (const auto refinedRegion =
            Sm3dlNativeGame::ResolveSystemRegionFromMask(detectedRegionMask,
                                                         activeLanguage.Code);
        refinedRegion.has_value()) {
      detectedSystemRegion = refinedRegion;
    }
  }
  if (detectedSystemRegion.has_value()) {
    hostConfig.SystemRegion = *detectedSystemRegion;
  }
  std::fprintf(stderr,
               "SM3DL_LANGUAGE detected=%zu region=%u configured=%s active=%s(%u) ui=%s switch_sys=%d\n",
               detectedLanguages.size(),
               static_cast<unsigned>(hostConfig.SystemRegion),
               configuredLanguageCode.empty() ? "auto" : configuredLanguageCode.c_str(),
               activeLanguage.Code.c_str(),
               static_cast<unsigned>(activeLanguage.SystemId),
               activeUiLanguageCode.c_str(),
               switchSystemLang.has_value() ? static_cast<int>(*switchSystemLang) : -1);
  hostConfig.ResourceLimitValues = manifest->ResourceLimitValues;
  hostConfig.TitleId = manifest->TitleId;
  hostConfig.ResourceCurrentValues = manifest->ResourceCurrentValues;
  hostConfig.LinearHeapBaseAddress = manifest->LinearHeapBaseAddress;
  hostConfig.LinearHeapSize = manifest->LinearHeapSize;
  hostConfig.HeapBaseAddress = manifest->HeapBaseAddress;
  hostConfig.HeapSize = manifest->HeapSize;
  hostConfig.RomFsImagePath = manifest->RomFsImagePath;
  hostConfig.RomFsImageOffset = manifest->RomFsImageOffset;
  hostConfig.RomFsImageSize = manifest->RomFsImageSize;
  hostConfig.ExeFsDirectory = manifest->ExeFsDirectory;
  hostConfig.PicaFrontend = &picaFrontend;
  // GX worker (sm3dl_native_pica_gx_worker.h): made here because the host
  // services keep the pointer; it takes requests only once enabled below.
  hostConfig.PicaAsync = &gxWorkerStorage.emplace(picaFrontend);
  hostConfig.PicaCompositionDomain = &picaCompositionDomain;
  hostConfig.PicaCompositionProvider = &picaCompositionTracker;
  const bool defaultDesktopSave = launch.SaveDataDirectory.empty();
  const std::filesystem::path saveAnchorDir =
      launch.VanillaGameDirectory.empty()
          ? launch.A32ProcessManifestPath.parent_path()
          : launch.VanillaGameDirectory;
  hostConfig.SaveDataDirectory = Sm3dlNativeGame::ResolveCtrTitleSaveDataDirectory(
      defaultDesktopSave
          ? saveAnchorDir / "sm3dl_native_savedata"
          : launch.SaveDataDirectory,
      manifest->TitleId);
  if (defaultDesktopSave) {
    Sm3dlNativeGame::MigrateLegacyCtrSaveDataIfNeeded(
        hostConfig.SaveDataDirectory,
        Sm3dlNativeGame::LegacyDesktopSaveDataDirectory(saveAnchorDir));
  } else if (Sm3dlNativeGame::CtrLexicalDirectory(hostConfig.SaveDataDirectory) ==
             std::filesystem::path(Sm3dlNativeGame::kSm3dlSwitchSaveDataDirectory)) {
    Sm3dlNativeGame::MigrateLegacyCtrSaveDataIfNeeded(
        hostConfig.SaveDataDirectory,
        Sm3dlNativeGame::LegacySwitchSaveDataDirectory(manifest->TitleId));
  }
  saveDataDirectory = hostConfig.SaveDataDirectory;
  std::optional<Sm3dlNativeGame::CtrLayeredRomFsBuildOptions> pendingRomFsModOptions;
  if (!hostConfig.RomFsImagePath.empty()) {
#if defined(__SWITCH__)
    const std::filesystem::path modsConfigDir(
        titleHooks.Identity.SwitchConfigDirNoSlash());
    const std::filesystem::path modsRoot(
        titleHooks.Identity.SwitchPath("mods"));
#else
    const std::filesystem::path modsConfigDir =
        std::filesystem::path(launch.Host.ConfigurationPath).parent_path();
    const std::filesystem::path modsRoot =
        !modsConfigDir.empty() && modsConfigDir.has_parent_path() &&
                !modsConfigDir.parent_path().empty()
            ? (modsConfigDir.parent_path() / "mods")
            : (hostConfig.SaveDataDirectory.has_parent_path() &&
                       !hostConfig.SaveDataDirectory.parent_path().empty()
                   ? (hostConfig.SaveDataDirectory.parent_path() / "mods")
                   : std::filesystem::path("mods"));
#endif
    const std::filesystem::path modsConfigPath = modsConfigDir / "mods.json";
    Sm3dlNativeGame::CtrLayeredRomFsBuildOptions modOptions{};
    modOptions.BaseRomFsPath = hostConfig.RomFsImagePath;
    modOptions.BaseRomFsOffset = hostConfig.RomFsImageOffset;
    modOptions.BaseRomFsSize = hostConfig.RomFsImageSize;
    modOptions.ModsDirectory = modsRoot;
    modOptions.ModsConfigPath = modsConfigPath;
    modOptions.BaseOverlayRomFsDirectory = launch.CodePatchRomFsDirectory;
    modOptions.BuildVirtualFiles = titleHooks.BuildVirtualRomFsFiles;
    modOptions.PlanBootWarmRanges = titleHooks.PlanBootRomFsWarmRanges;
    pendingRomFsModOptions = std::move(modOptions);
    if (const auto legacyBuilder =
            StarboardCtr::GetTitleHooks().BuildLegacyVirtualRomFsFiles;
        legacyBuilder != nullptr) {
      const auto basePath = hostConfig.RomFsImagePath;
      const uint64_t baseOffset = hostConfig.RomFsImageOffset;
      const uint64_t baseSize = hostConfig.RomFsImageSize;
      auto cache = std::make_shared<
          std::unordered_map<uint64_t, std::shared_ptr<Sm3dlNativeGame::NativeA32CtrFile>>>();
      hostConfig.ResolveLegacyRomFsOverride =
          [legacyBuilder, basePath, baseOffset, baseSize,
           cache](uint64_t expectedSize)
              -> std::shared_ptr<Sm3dlNativeGame::NativeA32CtrFile> {
        if (const auto it = cache->find(expectedSize); it != cache->end()) {
          return it->second;
        }
        for (uint32_t candidate = 0U; candidate < 8U; ++candidate) {
          Sm3dlNativeGame::CtrLayeredRomFsBuildOptions legacyOpts{};
          legacyOpts.BaseRomFsPath = basePath;
          legacyOpts.BaseRomFsOffset = baseOffset;
          legacyOpts.BaseRomFsSize = baseSize;
          bool hasCandidate = false;
          legacyOpts.BuildVirtualFiles =
              [legacyBuilder, candidate, &hasCandidate](
                  const StarboardCtr::TitleRomFsReader &reader,
                  std::vector<StarboardCtr::TitleVirtualRomFsFile> &outFiles) {
                hasCandidate = legacyBuilder(reader, candidate, outFiles);
              };
          std::string legacyError;
          auto built = Sm3dlNativeGame::CtrLayeredRomFs::Build(
              legacyOpts, {}, &legacyError);
          if (!hasCandidate) {
            break;
          }
          if (built != nullptr && built->Size() == expectedSize) {
            std::fprintf(
                stderr,
                "SM3DL_LAYERED_FS legacy_savestate_romfs candidate=%u size=%llu overrides=%zu\n",
                candidate,
                static_cast<unsigned long long>(built->Size()),
                built->OverriddenFileCount());
            cache->emplace(expectedSize, built);
            return built;
          }
        }
        cache->emplace(expectedSize, nullptr);
        return nullptr;
      };
    }
  }
  // Save states default to a folder beside the executable on Windows and beside
  // the save data elsewhere; --quick-state pins one file for scripted runs.
#if defined(_WIN32)
  constexpr bool kSavestatesBesideExecutable = true;
#else
  constexpr bool kSavestatesBesideExecutable = false;
#endif
  const auto savestatePaths = Sm3dlNativeGame::ResolveSavestateLibraryPaths(
      std::filesystem::path(launch.Host.ConfigurationPath),
      kSavestatesBesideExecutable,
      std::filesystem::path(std::u8string(
          reinterpret_cast<const char8_t *>(Ship::Context::GetAppBundlePath().c_str()))),
      hostConfig.SaveDataDirectory,
      launch.CodePatchActive);
  savestateLibrary = std::make_shared<Sm3dlNativeGame::SavestateLibrary>(
      savestatePaths.PreferencesPath,
      savestatePaths.DefaultDirectory,
      launch.QuickStatePath);
  savestateLibrary->WarmAutoSaveRingCache();
  quickStatePath = launch.QuickStatePath.empty() ? savestateLibrary->Directory()
                                                 : launch.QuickStatePath;
  savestateCompatibility = Sm3dlNativeGame::NativeA32SavestateCompatibility{
      manifest->CodeBinSha256,
      manifest->ProcessName,
      std::string(sm3dl::recomp::kA32SourceSnapshotId),
  };
  hostConfig.StubUnknownServices = titleProfile.StubUnknownServices;
  hostConfig.KernelWaitTimeouts = titleProfile.KernelWaitTimeouts;
  // Background file reads on a host worker: the title's choice, or "0"/"1" in
  // config/async_file_reads (SM3DL_ASYNC_FILE_READS on the desktop).
  // config/file_read_delay_ms (SM3DL_FILE_READ_DELAY_MS): extra milliseconds
  // per card read, to see what a slow card does.
  hostConfig.AsyncBackgroundFileReads = titleProfile.AsyncBackgroundFileReads;
  {
    std::string asyncText;
    std::string delayText;
#if defined(__SWITCH__)
    if (std::ifstream input = OpenSwitchBootConfig("async_file_reads")) {
      std::getline(input, asyncText);
    }
    if (std::ifstream input = OpenSwitchBootConfig("file_read_delay_ms")) {
      std::getline(input, delayText);
    }
#else
    if (const char *value = std::getenv("SM3DL_ASYNC_FILE_READS")) {
      asyncText = value;
    }
    if (const char *value = std::getenv("SM3DL_FILE_READ_DELAY_MS")) {
      delayText = value;
    }
#endif
    while (!asyncText.empty() && (asyncText.back() == '\r' || asyncText.back() == ' ')) {
      asyncText.pop_back();
    }
    if (asyncText == "0" || asyncText == "1") {
      hostConfig.AsyncBackgroundFileReads = asyncText == "1";
    }
    const unsigned long delayMilliseconds = std::strtoul(delayText.c_str(), nullptr, 10);
    hostConfig.FileReadDelayMicroseconds =
        static_cast<uint32_t>(std::min<unsigned long>(delayMilliseconds, 1000UL) * 1000UL);
  }
  // SVC trace for bringing up a title (ParseCtrSvcTraceRules): the rules come
  // from SM3DL_SVC_TRACE, or on the Switch from config/svc_trace, e.g.
  // "SendSyncRequest:APT" and "-SendSyncRequest:gsp::Gpu:TriggerCmdReqQueue".
  if (const char *svcTrace = std::getenv("SM3DL_SVC_TRACE")) {
    hostConfig.SvcTraceRules = Sm3dlNativeGame::ParseCtrSvcTraceRules(svcTrace);
  }
#if defined(__SWITCH__)
  if (hostConfig.SvcTraceRules.empty()) {
    std::ifstream svcTraceConfig = OpenSwitchBootConfig("svc_trace");
    if (svcTraceConfig) {
      const std::string text((std::istreambuf_iterator<char>(svcTraceConfig)), std::istreambuf_iterator<char>());
      hostConfig.SvcTraceRules = Sm3dlNativeGame::ParseCtrSvcTraceRules(text);
    }
  }
#endif
  if (!hostConfig.SvcTraceRules.empty()) {
    std::fprintf(stderr, "SM3DL_SVC_TRACE rules=%zu\n", hostConfig.SvcTraceRules.size());
  }
  // SM3DL_FIXED_DATE_MS: fixed RTC (ms since the CTR "1900" epoch) plus the
  // virtual clock, as in the boot probe; without the variable, the host clock.
  if (const char *fixedDate = std::getenv("SM3DL_FIXED_DATE_MS")) {
    hostConfig.FixedDateTimeMilliseconds =
        std::string_view(fixedDate) == "probe"
            ? titleProfile.ProbeDateTimeMilliseconds
            : std::strtoull(fixedDate, nullptr, 10);
  }
  hostConfig.DetailedSvcDiagnostics = launch.ExtendedDiagnostics;
  hostConfig.ProfileRuntime = launch.ProfileA32Runtime;
  // SM3DL_GUEST_STATE_DUMP=<N>: dump of the guest threads' state every
  // N VBlanks to stderr (sm3dl_native_a32_guest_state_dump.h).
  // On the Switch, without an environment: the 1st line of config/guest_state_dump is N and the
  // 2nd, if present, the ranges of SM3DL_GUEST_STATE_MEM (to see what a new
  // title is waiting on when it draws nothing).
  const char *dumpInterval = std::getenv("SM3DL_GUEST_STATE_DUMP");
  const char *dumpMemory = std::getenv("SM3DL_GUEST_STATE_MEM");
#if defined(__SWITCH__)
  std::string dumpIntervalLine, dumpMemoryLine;
  if (dumpInterval == nullptr) {
    std::ifstream dumpConfig = OpenSwitchBootConfig("guest_state_dump");
    if (dumpConfig && std::getline(dumpConfig, dumpIntervalLine)) {
      Sm3dlNativeGame::TrimGuestStateDumpLine(dumpIntervalLine);
      dumpInterval = dumpIntervalLine.c_str();
      if (dumpMemory == nullptr && std::getline(dumpConfig, dumpMemoryLine)) {
        Sm3dlNativeGame::TrimGuestStateDumpLine(dumpMemoryLine);
        dumpMemory = dumpMemoryLine.c_str();
      }
    }
  }
#endif
  if (const auto interval = Sm3dlNativeGame::ParseGuestStateDumpInterval(dumpInterval)) {
    hostConfig.CollectIpcNameCounts = true;
    guestStateDumper =
        std::make_unique<Sm3dlNativeGame::GuestStateDumper>(*interval);
    guestStateDumper->SetMemoryRanges(Sm3dlNativeGame::ParseGuestMemoryRanges(dumpMemory));
    std::fprintf(stderr, "SM3DL_GUEST_STATE_DUMP every=%u vblanks ranges=%zu\n", *interval,
                 Sm3dlNativeGame::ParseGuestMemoryRanges(dumpMemory).size());
  }
  // Frame boundary by title profile. SM3DL keeps using the usual PCs
  // and the host gets no provider (null FrameBoundary) on generic titles too.
  frameBoundaryProvider =
      Sm3dlNativeGame::MakeFrameBoundaryProvider(titleProfile);
  if (frameBoundaryProvider->Source() ==
      Sm3dlNativeGame::CtrFrameBoundarySource::GspPresent) {
    hostConfig.FrameBoundary = frameBoundaryProvider.get();
  }
  hostConfig.BackupSaveDataOnOpen = true;
#if defined(__SWITCH__)
  hostConfig.AsyncSaveCommits = true;
#endif
  hostConfig.OnDeferredRawTextureCopy = [this](std::string *callbackError) {
    return DrainSubmittedPicaWork(callbackError);
  };
  hostConfig.ObserveRawCopyDestination = [this](uint32_t guestAddress,
                                                size_t byteCount) -> bool {
    if (!copyWritesObservable || !processStorage.has_value() ||
        !picaMemoryViewStorage.has_value() || byteCount == 0U) {
      return false;
    }
    const auto physical =
        picaMemoryViewStorage->TranslateGuest(guestAddress, byteCount);
    if (!physical.has_value()) {
      return false;
    }
    auto &memory = processStorage->Memory();
    return picaMemoryViewStorage->ForEachGuestAlias(
        *physical, byteCount, [&](uint32_t aliasAddress, size_t aliasSize) {
          return memory.ObserveWrites(aliasAddress, aliasSize);
        });
  };
  hostConfig.HasRawCopyProducers = [this]() -> bool {
    return submissionQueueStorage.has_value() &&
           submissionQueueStorage->HasRawCopyProducers();
  };
  hostConfig.OnTopScreenFramebufferCommit =
      [this](uint32_t activeBuffer, uint32_t addressLeft,
             uint32_t addressRight, uint32_t format) {
        if (widescreenFilterStorage.has_value()) {
          const bool stereoActive =
              addressRight != 0U && addressRight != addressLeft;
          widescreenFilterStorage->ObserveTopScreenFramebufferCommit(
              stereoActive, activeBuffer, addressLeft, addressRight, format);
        }
      };
  auto &hostServices = hostServicesStorage.emplace(std::move(hostConfig));
  // Overlap layered RomFS discovery / virtual-file build / boot warm planning
  // with process mount, Deko3D renderer init, shader loading, UI init, audio
  // init, and save backup; joined cleanly before initial savestate load or
  // guest execution opens RomFS/ExeFS.
  Sm3dlNativeGame::CtrLayeredRomFsDiscoveryResult romFsModResult{};
  std::string romFsModError;
  std::atomic<bool> romFsSetupDone{true};
  ScopedThreadJoin romFsSetupThread;
  if (pendingRomFsModOptions.has_value()) {
    pendingRomFsModOptions->RuntimeBaseRomFsFile =
        hostServices.SharedRomFsBackingFile(pendingRomFsModOptions->BaseRomFsPath);
    romFsSetupDone.store(false, std::memory_order_release);
    auto modOptions = std::move(*pendingRomFsModOptions);
    romFsSetupThread.Thread =
        std::thread([modOptions = std::move(modOptions), &romFsModResult,
                     &romFsModError, &romFsSetupDone]() mutable {
          try {
            romFsModResult = Sm3dlNativeGame::DiscoverAndBuildCtrMods(
                modOptions, &romFsModError);
          } catch (const std::exception &ex) {
            romFsModError = ex.what();
          } catch (...) {
            romFsModError = "unknown error during layered RomFS setup";
          }
          romFsSetupDone.store(true, std::memory_order_release);
        });
  }
  // Overlap the session's verified save backup on a background thread with
  // process mount, renderer, UI, and audio init; joined cleanly before any
  // initial savestate load or guest execution touches SaveJournal().
  ScopedThreadJoin saveBackupThread;
  saveBackupThread.Thread = std::thread([&hostServices] {
    try {
      hostServices.PrepareSessionSaveBackup();
    } catch (...) {
    }
  });
  frameRateContract =
      Sm3dlNativeGame::ResolveNativeFrameRateContract(
          launch.GameplayTiming, launch.PresentationRateHz);
  savestateCompatibility.GameplayTiming = frameRateContract.Mode;
#if defined(__SWITCH__)
  gSwitchVisualInterpolation = frameRateContract.VisualInterpolationAllowed;
  // The homebrew arguments always name the timing and presentation rate
  // (config/fps60); they, not the graphics settings, set the pacing here.
  launchFrameRateMode = Sm3dlNativeGame::ResolveLaunchFrameRateMode(
      launch.GameplayTiming, launch.PresentationRateHz);
#else
  // SM3DL_LAUNCH_FRAME_RATE=1: as on the console, the arguments
  // (--gameplay-timing, --presentation-rate) set the pacing instead of the
  // graphics settings (testing config/fps60's path with the desktop OpenGL).
  if (std::getenv("SM3DL_LAUNCH_FRAME_RATE") != nullptr) {
    launchFrameRateMode = Sm3dlNativeGame::ResolveLaunchFrameRateMode(
        launch.GameplayTiming, launch.PresentationRateHz);
  }
#endif
  auto &frameRatePolicy = frameRatePolicyStorage.emplace(frameRateContract);
  widescreenProjection.FrameRatePolicy = &frameRatePolicy;
  widescreenProjection.FrameBoundary = frameBoundaryProvider.get();
  widescreenProjection.SceneViewProbe = &sceneViewProbe;
  widescreenProjection.PlayerTimingProbe = &playerTimingProbe;
  widescreenProjection.TemporalEventLedger = &temporalEventLedger;
  widescreenProjection.CollectExtendedDiagnostics = launch.ExtendedDiagnostics;
  widescreenProjection.ProfileA32Blocks = launch.ProfileA32Blocks;
  widescreenProjection.TraceA32Blocks = !launch.A32BlockTracePath.empty();
  {
    // Per-function profile of the guest code and key of the native substitutions.
    // Both only read configuration files; without them nothing changes.
    std::filesystem::path guestProfileConfig;
#if defined(__SWITCH__)
    if (SwitchConfigFilePresent("guest_profile")) {
      guestProfileConfig = titleHooks.Identity.SwitchConfigPath("guest_profile");
    }
    const std::filesystem::path guestProfileOutput =
        titleHooks.Identity.SwitchLogPath("guest_profile.txt");
    const std::filesystem::path guestFunctionMap =
        titleHooks.Identity.SwitchConfigPath("guest_functions.txt");
    Sm3dlNativeGame::SetSm3dlGuestOverridesActive(
        !HasSwitchBootConfig("guest_overrides_off"));
#else
    if (const char *path = std::getenv("SM3DL_GUEST_PROFILE")) {
      guestProfileConfig = path;
    }
    const std::filesystem::path guestProfileOutput = "guest_profile.txt";
    const std::filesystem::path guestFunctionMap = "guest_functions.txt";
    if (const char *overrides = std::getenv("SM3DL_GUEST_OVERRIDES")) {
      Sm3dlNativeGame::SetSm3dlGuestOverridesActive(
          std::string_view(overrides) != "0");
    }
#endif
    // Compiled C++ guest overrides (sm3dl_native_guest_overrides.cpp) target SM3DL PCs.
    if (!titleProfile.GuestOverrides)
      Sm3dlNativeGame::SetSm3dlGuestOverridesActive(false);
    // Spike profile (config/guest_spike_ms; off by default): turns the
    // profile on in every frame even without config/guest_profile (then without the
    // periodic report) and writes logs/guest_spikes.txt and
    // logs/guest_spikes_summary.txt (sm3dl_guest_spike_profile.h).
    std::filesystem::path guestSpikeConfig;
#if defined(__SWITCH__)
    if (SwitchConfigFilePresent("guest_spike_ms")) {
      guestSpikeConfig = titleHooks.Identity.SwitchConfigPath("guest_spike_ms");
    }
    const std::filesystem::path guestSpikeLog =
        titleHooks.Identity.SwitchLogPath("guest_spikes.txt");
    const std::filesystem::path guestSpikeSummary =
        titleHooks.Identity.SwitchLogPath("guest_spikes_summary.txt");
#else
    if (const char *path = std::getenv("SM3DL_GUEST_SPIKE_MS"))
      guestSpikeConfig = path;
    const std::filesystem::path guestSpikeLog = "guest_spikes.txt";
    const std::filesystem::path guestSpikeSummary = "guest_spikes_summary.txt";
#endif
    std::error_code spikeError;
    const bool guestSpikeFile =
        !guestSpikeConfig.empty() &&
        std::filesystem::exists(guestSpikeConfig, spikeError);
#if defined(SM3DL_GUEST_SPIKE_DEFAULT_MS)
    // Profiling build (CMake SM3DL_GUEST_SPIKE_DEFAULT_MS, with
    // SM3DL_WHOLE_AOT_BLOCK_ENTRY_HOOKS=ON): the spike profile is on without
    // the config file, so the normal build, which refuses a run that needs
    // block hooks, never sees a file it cannot honour.
    const bool guestSpikes = true;
#else
    const bool guestSpikes = guestSpikeFile;
#endif
    Sm3dlNativeGame::GuestProfileOptions guestProfileOptions;
    bool guestProfileOn =
        !guestProfileConfig.empty() &&
        Sm3dlNativeGame::GuestBlockProfiler::LoadConfig(
            guestProfileConfig, guestProfileOutput, guestFunctionMap,
            &guestProfileOptions);
    if (!guestProfileOn && guestSpikes) {
      guestProfileOptions = {};
      guestProfileOptions.DumpEveryHostFrames = 0U; // spike profile only
      guestProfileOptions.OutputPath = guestProfileOutput;
      guestProfileOptions.FunctionMapPath = guestFunctionMap;
      guestProfileOn = true;
    }
    if (guestProfileOn) {
      // SM3DL text segment (ExHeader): 0x00100000..0x004CA000.
      guestProfiler.Start(guestProfileOptions, 0x00100000U, 0x003CA000U);
      guestProfiler.SetAppendix([](std::ostream &out) {
        out << Sm3dlNativeGame::DescribeSm3dlGuestOverrides();
      });
    }
    if (guestSpikes && guestProfiler.Active()) {
      Sm3dlNativeGame::GuestSpikeConfig spikeConfig;
      std::string text;
      if (guestSpikeFile) {
        std::ifstream file(guestSpikeConfig);
        std::getline(file, text, '\0');
      }
#if defined(SM3DL_GUEST_SPIKE_DEFAULT_MS)
      if (!guestSpikeFile)
        text = std::to_string(SM3DL_GUEST_SPIKE_DEFAULT_MS) + " 400";
#endif
      Sm3dlNativeGame::ParseGuestSpikeConfig(text, &spikeConfig);
      const bool on = guestProfiler.EnableSpikes(spikeConfig, guestSpikeLog,
                                                 guestSpikeSummary);
      std::fprintf(stderr,
                   "SM3DL_GUEST_SPIKES enabled=%d threshold_ms=%.2f "
                   "load_ms=%.2f\n",
                   on ? 1 : 0, spikeConfig.ThresholdMs, spikeConfig.LoadMs);
    }
  }
  auto &blockTraceWriter = blockTraceWriterStorage.emplace(
      launch.A32BlockTracePath, widescreenProjection);
  const auto frameBoundaryHooks = frameBoundaryProvider->GuestHookPcs();
  blockEntryHooks.assign(frameBoundaryHooks.begin(), frameBoundaryHooks.end());
  picaCompositionHooks =
      Sm3dlNativeGame::Sm3dlNativePicaCompositionHookPcs();
  blockEntryHooks.insert(blockEntryHooks.end(),
                         picaCompositionHooks.begin(),
                         picaCompositionHooks.end());
  std::sort(blockEntryHooks.begin(), blockEntryHooks.end());
  blockEntryHooks.erase(
      std::unique(blockEntryHooks.begin(), blockEntryHooks.end()),
      blockEntryHooks.end());
#if defined(__SWITCH__)
  gSwitchBlockHookCount = blockEntryHooks.size();
  gSwitchBlockHooksSorted =
      std::is_sorted(blockEntryHooks.begin(), blockEntryHooks.end());
  gSwitchBlockHooksContainProcessEntry = std::binary_search(
      blockEntryHooks.begin(), blockEntryHooks.end(), 0x00100000U);
#endif
#if defined(SM3DL_WHOLE_AOT_PRODUCT_MODE)
  enableCompiledFunctions = true;
#else
  enableCompiledFunctions = !launch.DisableCompiledFunctions;
#endif
  wholeAotAvailable =
      Sm3dlNativeGame::Sm3dlWholeAotAvailable();
#if defined(SM3DL_WHOLE_AOT_PRODUCT_MODE)
  if (!wholeAotAvailable) {
    throw std::runtime_error(
        "whole-AOT product mode requires the audited generated backend");
  }
  enableWholeAot = true;
#else
  enableWholeAot = enableCompiledFunctions &&
                              !launch.DisableWholeAot &&
                              wholeAotAvailable;
#endif
  if (enableCompiledFunctions && !launch.DisableWholeAot &&
      !wholeAotAvailable) {
    std::cerr
        << "Warning: whole-AOT was requested but is not linked. "
           "Guest execution will use substantially slower fallback paths.\n";
  }
#if defined(SM3DL_WHOLE_AOT_PRODUCT_MODE)
  enableMassAot = false;
#else
  enableMassAot = enableCompiledFunctions &&
                             !launch.DisableMassAot &&
                             Sm3dlNativeGame::Sm3dlMassAotAvailable();
#endif
#if defined(SM3DL_WHOLE_AOT_PRODUCT_MODE)
  enableTrueAot = false;
#else
  enableTrueAot =
      enableCompiledFunctions && !launch.DisableTrueAotBlocks;
#endif
#if defined(SM3DL_WHOLE_AOT_PRODUCT_MODE)
  enableManualCompiledFunctions = titleProfile.ManualCompiledFunctions;
#else
  enableManualCompiledFunctions =
      titleProfile.ManualCompiledFunctions &&
      !launch.DisableManualCompiledFunctions;
#endif
  if (genericTitle) {
    // Mass/true AOT, manual cores and typed gameplay are PCs of the SM3DL
    // code.bin: in another title they would land in the middle of arbitrary functions.
    enableMassAot = false;
    enableTrueAot = false;
    if (!titleProfile.ManualCompiledFunctions)
      enableManualCompiledFunctions = false;
  }
#if defined(SM3DL_WHOLE_AOT_PRODUCT_MODE)
  // Product mode executes the audited whole-AOT graph directly and never
  // installs ExecuteNativeCandidate, so skip building/sorting the ~144k
  // nativeCandidateEntries list (~20 ms saved on Switch cold boot).
  Sm3dlNativeGame::ResetSm3dlCompiledFunctionStats();
  Sm3dlNativeGame::SetSm3dlCompiledFunctionProfilingEnabled(
      launch.ProfileA32Runtime);
#else
  trueAotEntries = Sm3dlNativeGame::Sm3dlTrueAotBlockEntryPoints();
  compiledFunctionEntries =
      Sm3dlNativeGame::Sm3dlCompiledFunctionEntryPoints(
          enableWholeAot,
          enableCompiledFunctions && enableManualCompiledFunctions);
  if (enableMassAot) {
    const auto massAotEntries = Sm3dlNativeGame::Sm3dlMassAotBlockEntryPoints();
    nativeCandidateEntries.insert(nativeCandidateEntries.end(),
                                  massAotEntries.begin(), massAotEntries.end());
    Sm3dlNativeGame::ResetSm3dlMassAotStats();
  }
  if (enableCompiledFunctions) {
    nativeCandidateEntries.insert(nativeCandidateEntries.end(),
                                  compiledFunctionEntries.begin(),
                                  compiledFunctionEntries.end());
    Sm3dlNativeGame::ResetSm3dlCompiledFunctionStats();
    Sm3dlNativeGame::SetSm3dlCompiledFunctionProfilingEnabled(
        launch.ProfileA32Runtime);
  }
  if (enableTrueAot) {
    nativeCandidateEntries.insert(nativeCandidateEntries.end(),
                                  trueAotEntries.begin(), trueAotEntries.end());
    Sm3dlNativeGame::ResetSm3dlTrueAotBlockStats();
  }
  wholeAotObservableExitBlocks.insert(
      wholeAotObservableExitBlocks.end(), picaCompositionHooks.begin(),
      picaCompositionHooks.end());
#endif
  if (genericTitle) {
    blockEntryHooks.assign(frameBoundaryHooks.begin(), frameBoundaryHooks.end());
    // Frame interpolation: NW4C model shaders keep view matrix in c90-c92.
    Sm3dlNativeGame::SetSm3dlPicaVisualNw4cViewMatrixUniforms(
        titleHooks.UseNw4cViewMatrixUniforms);
    std::sort(blockEntryHooks.begin(), blockEntryHooks.end());
    picaCompositionHooks = {};
    wholeAotObservableExitBlocks.clear();
  }
  std::sort(wholeAotObservableExitBlocks.begin(),
            wholeAotObservableExitBlocks.end());
  wholeAotObservableExitBlocks.erase(
      std::unique(wholeAotObservableExitBlocks.begin(),
                  wholeAotObservableExitBlocks.end()),
      wholeAotObservableExitBlocks.end());
  // Join background code.bin read before scanning executable segments and
  // mounting the process image from the same single in-memory buffer.
  codeBinReadThread.Join();
  // Generic title: RVCT library routines that discovery leaves out
  // (CFG opened by the __fpl helper with a literal after the BL) run
  // natively, found by their bytes in the executable segment.
  std::vector<Sm3dlNativeGame::CtrLibraryNativeEntry> libraryNatives;
  if (genericTitle) {
    if (codeBinReadOk) {
      for (const auto &segment : manifest->Segments) {
        if (!segment.Executable || segment.FileSize == 0U ||
            segment.FileOffset > codeBinBytes.size() ||
            segment.FileSize > codeBinBytes.size() - segment.FileOffset) {
          continue;
        }
        const std::span<const uint8_t> bytes(
            codeBinBytes.data() + segment.FileOffset, segment.FileSize);
        Sm3dlNativeGame::FindCtrLibraryNatives(segment.Address, bytes,
                                              libraryNatives);
      }
    } else {
      std::ifstream codeBin(manifest->CodeBinPath, std::ios::binary);
      for (const auto &segment : manifest->Segments) {
        if (!segment.Executable || segment.FileSize == 0U || !codeBin)
          continue;
        std::vector<uint8_t> bytes(segment.FileSize);
        codeBin.clear();
        codeBin.seekg(static_cast<std::streamoff>(segment.FileOffset));
        if (!codeBin.read(reinterpret_cast<char *>(bytes.data()),
                          static_cast<std::streamsize>(bytes.size())))
          continue;
        Sm3dlNativeGame::FindCtrLibraryNatives(segment.Address, bytes,
                                              libraryNatives);
      }
    }
    for (const auto &entry : libraryNatives) {
      std::fprintf(stderr, "SM3DL_LIBRARY_NATIVE pc=0x%08X %s\n", entry.Pc,
                   Sm3dlNativeGame::CtrLibraryNativeName(entry.Kind));
#if !defined(SM3DL_WHOLE_AOT_PRODUCT_MODE)
      nativeCandidateEntries.push_back(entry.Pc);
#endif
    }
  }
#if !defined(SM3DL_WHOLE_AOT_PRODUCT_MODE)
  std::sort(nativeCandidateEntries.begin(), nativeCandidateEntries.end());
  nativeCandidateEntries.erase(
      std::unique(nativeCandidateEntries.begin(), nativeCandidateEntries.end()),
      nativeCandidateEntries.end());
  Sm3dlNativeGame::ConfigureSm3dlNativeA32Candidates(
      nativeCandidateEntries);
#endif
  auto &process = processStorage.emplace(
      Sm3dlNativeGame::Sm3dlNativeA32Registry(), hostServices);
  process.SetManualCompiledFunctionsEnabled(enableManualCompiledFunctions);
  widescreenProjection.TraceMemory = &process.Memory();
  process.Memory().EnableWriteTraceFingerprint(
      widescreenProjection.TraceA32Blocks);
  widescreenProjection.PicaCompositionDomain = &picaCompositionDomain;
  widescreenProjection.PicaCompositionTracker = &picaCompositionTracker;
  const bool blockEntryForAll =
      launch.ProfileA32Blocks || widescreenProjection.TraceA32Blocks;
  if (guestProfiler.Active()) {
    // The profile sees all blocks and passes to the policy only its hooks.
    guestProfiler.Chain(&ApplyNativeWidescreenProjectionPolicy,
                        &widescreenProjection, blockEntryHooks,
                        blockEntryForAll);
  }
  nativeBlockEntryPcs =
      blockEntryForAll || guestProfiler.Active()
          ? std::span<const uint32_t>{}
          : std::span<const uint32_t>{blockEntryHooks};
  nativeCandidateDispatch = NativeCandidateDispatchState{
      guestProfiler.Active() ? &Sm3dlNativeGame::GuestBlockProfiler::OnBlockEntry
                             : &ApplyNativeWidescreenProjectionPolicy,
      guestProfiler.Active() ? static_cast<void *>(&guestProfiler)
                             : static_cast<void *>(&widescreenProjection),
      nativeBlockEntryPcs,
      Sm3dlNativeGame::BuildSm3dlMassAotPcFilter(nativeBlockEntryPcs,
                                                 nativeBlockEntryPcs.empty()),
      Sm3dlNativeGame::BuildSm3dlMassAotPcFilter(
          wholeAotObservableExitBlocks, false),
      &process.Memory(),
      enableMassAot,
      enableCompiledFunctions,
      enableWholeAot,
      enableManualCompiledFunctions,
      enableTrueAot,
      launch.ProfileA32Runtime,
  };
  // An empty hook list means "notify on every block" for the whole-AOT
  // (Sm3dlAotShouldNotifyBlock) and for the process. The generic title has no
  // hook at all (boundary through the GSP): no callback, otherwise every block
  // would go through the SM3DL projection policy and the slow path of
  // block entry (Mario did not leave the boot: 1 VBlank in 60 s).
  genericTitleWithoutHooks = genericTitle && blockEntryHooks.empty() &&
                             !blockEntryForAll && !guestProfiler.Active();
  if (genericTitleWithoutHooks) {
    nativeCandidateDispatch.BlockEntry = nullptr;
    nativeCandidateDispatch.BlockEntryUser = nullptr;
  }
#if defined(SM3DL_WHOLE_AOT_NO_BLOCK_ENTRY_HOOKS)
  if (!genericTitleWithoutHooks) {
    throw std::runtime_error(
        "this build's generated code does not test for block-entry hooks "
        "(SM3DL_WHOLE_AOT_BLOCK_ENTRY_HOOKS=OFF) and this run needs them "
        "(a title with hooks, the guest profiler or a block trace)");
  }
#endif
  nativeCandidateDispatch.LibraryNatives = std::move(libraryNatives);
  nativeCandidateDispatch.WidescreenFrustum =
      titleHooks.EnableWidescreenFrustum ? &widescreenFrustum : nullptr;
  nativeCandidateDispatch.TitleCheats =
      (titleHooks.Cheats.HandlesPc != nullptr &&
       titleHooks.Cheats.ExecuteHook != nullptr)
          ? &titleHooks.Cheats
          : nullptr;
  nativeCandidateDispatch.PicaCompositionDomain = &picaCompositionDomain;
  process.SetTimingEnabled(launch.ProfileA32Runtime);
  // Guest time per guest thread in logs/perf.txt (config/gpu_timing or
  // config/thread_timing): which thread the audio chain runs on and its cost.
#if defined(__SWITCH__)
  process.SetThreadTimingEnabled(
      OpenSwitchBootConfig("gpu_timing").good() ||
      OpenSwitchBootConfig("thread_timing").good());
#else
  process.SetThreadTimingEnabled(
      std::ifstream(titleHooks.Identity.SwitchConfigPath("gpu_timing")).good() ||
      std::ifstream(titleHooks.Identity.SwitchConfigPath("thread_timing")).good());
#endif
#if !defined(SM3DL_WHOLE_AOT_PRODUCT_MODE)
  // Native candidates are experimental reconstruction aids.  The product
  // executes the audited whole-AOT graph and never substitutes source-native
  // or typed gameplay implementations for guest functions.
  if (!nativeCandidateEntries.empty()) {
    process.SetNativeBlockCallback(&ExecuteNativeCandidate,
                                   &nativeCandidateDispatch);
  }
#else
  // The product still needs the RVCT library routines that function
  // discovery leaves out (external_functions, "open CFG": __aeabi_f2ulz at
  // 0x003A0D38 in Super Mario 3D Land, called at the first frame). They are
  // compiler runtime code found by their bytes (ctr_library_natives.h), not
  // gameplay substitutes; without them the plugin build stopped at
  // MissingBlock 0x003A0D38 (laptop, 2026-12-07).
  if (!nativeCandidateDispatch.LibraryNatives.empty() ||
      nativeCandidateDispatch.WidescreenFrustum != nullptr ||
      nativeCandidateDispatch.TitleCheats != nullptr) {
    process.SetNativeBlockCallback(&ExecuteLibraryNative,
                                   &nativeCandidateDispatch);
  }
#endif
  const bool mountedProcessImage =
      codeBinReadOk
          ? Sm3dlNativeGame::MountNativeA32ProcessImage(
                process, *manifest, std::span<const uint8_t>(codeBinBytes), &error)
          : Sm3dlNativeGame::MountNativeA32ProcessImage(
                process, *manifest, std::filesystem::path{}, &error);
  std::vector<uint8_t>().swap(codeBinBytes);
  if (!mountedProcessImage) {
    throw std::runtime_error(error);
  }
#if defined(__SWITCH__)
  WriteSwitchBootStage("process_image_mounted");
#endif

  picaMemoryRegions = BuildPicaMemoryRegions(*manifest);
  const auto &picaMemoryView = picaMemoryViewStorage.emplace(
      process.Memory(), picaMemoryRegions);
  auto &submissionQueue = submissionQueueStorage.emplace(
      picaMemoryView, true);
  // Generated title code links its own checked memory helpers. Only a module
  // advertising the observer contract can preserve GPU/CPU byte ownership.
#if defined(SM3DL_NATIVE_DIRECT_AOT_PLUGIN)
  copyWritesObservable =
      Sm3dlNativeGame::Sm3dlWholeAotPluginObservesMemoryWrites();
#else
  copyWritesObservable = true;
#endif
  if (copyWritesObservable) {
    process.Memory().SetWriteObserver(
        [&](uint32_t address, size_t size) {
          if (!picaMemoryView.SynchronizeGuestWrite(process.Memory(), address, size))
            throw std::runtime_error("cannot make a guest write visible through its physical aliases");
          submissionQueue.NotifyGuestWrite(address, size);
        });
    submissionQueue.BindGuestWriteObservation(
        [&](uint32_t address, size_t size) {
          return process.Memory().ObserveWrites(address, size);
        });
  }
  copyWriteObserverLifetime.emplace(process.Memory());
  submissionQueue.SetRuntimeProfilingEnabled(launch.ProfileA32Runtime);
  picaFrontend.SetPacketSink(&submissionQueue);
  // Single-screen presentation (ctr_single_screen.h), for the titles whose
  // profile asks for it (ctr_title_profile.h; not SM3DL, which has its own
  // TopScreen frontend). SM3DL_SINGLE_SCREEN=0 (desktop) or
  // config/single_screen_off (Switch) keeps the two-screen stream.
  {
    bool singleScreen = titleProfile.SingleScreen;
    bool singleScreenDebug = false;
    bool singleScreenDebugUpper = false;
    bool dropRightEye = true;
#if defined(__SWITCH__)
    if (OpenSwitchBootConfig("single_screen_off")) singleScreen = false;
    singleScreenDebug = static_cast<bool>(OpenSwitchBootConfig("single_screen_debug"));
    if (OpenSwitchBootConfig("keep_right_eye")) dropRightEye = false;
#else
    if (const char* value = std::getenv("SM3DL_SINGLE_SCREEN")) singleScreen = singleScreen && value[0] != '0';
    if (const char* value = std::getenv("SM3DL_SINGLE_SCREEN_DEBUG")) {
      // 2: the report also lists the upper screen's 2D layer in every scene.
      singleScreenDebug = value[0] == '1' || value[0] == '2';
      singleScreenDebugUpper = value[0] == '2';
    }
    if (const char* value = std::getenv("SM3DL_KEEP_RIGHT_EYE")) dropRightEye = value[0] != '1';
#endif
    // Layout experiments: use one scene's layout whatever the lower screen
    // shows (menu, course, pause, map; ctr_single_screen_layout.h). The world
    // map is only reachable this way until it has a signature.
    std::string forcedSceneName;
#if defined(__SWITCH__)
    if (std::ifstream sceneFile = OpenSwitchBootConfig("single_screen_scene"); sceneFile) {
      sceneFile >> forcedSceneName;
    }
#else
    if (const char* value = std::getenv("SM3DL_SINGLE_SCREEN_SCENE")) forcedSceneName = value;
#endif
    if (singleScreen) {
      auto& composer = singleScreenComposerStorage.emplace(submissionQueue, picaMemoryView);
      composer.SetDebug(singleScreenDebug);
      composer.SetDebugUpperLayer(singleScreenDebugUpper);
      composer.SetDropRightEye(dropRightEye);
      {
        std::string dumpSpec;
        std::string dumpOutPath;
#if defined(__SWITCH__)
        if (std::ifstream dumpIn = OpenSwitchBootConfig("dump_ui_draws"); dumpIn) {
          std::getline(dumpIn, dumpSpec);
        }
        dumpOutPath = titleHooks.Identity.SwitchLogPath("ui_draws.jsonl");
#else
        if (const char* envSpec = std::getenv("STARBOARD_DUMP_UI_DRAWS")) {
          dumpSpec = envSpec;
          dumpOutPath = "ui_draws.jsonl";
        }
#endif
        if (!dumpSpec.empty() && composer.ConfigureUiDrawDump(dumpSpec, dumpOutPath)) {
          std::fprintf(stderr, "STARBOARD_UI_DRAW_DUMP spec=%s out=%s\n",
                       dumpSpec.c_str(), dumpOutPath.c_str());
        }
      }
      if (Sm3dlNativeGame::CtrSingleScreenScene forcedScene{};
          Sm3dlNativeGame::ParseCtrSingleScreenScene(forcedSceneName, forcedScene)) {
        composer.SetForcedScene(forcedScene);
        std::fprintf(stderr, "SM3DL_SINGLE_SCREEN forced_scene=%s\n", forcedSceneName.c_str());
      }
      // Widescreen (OpenGL and deko3d; config/widescreen, on by default on
      // the console; SM3DL_GL_WIDESCREEN=1 on the desktop): the title's
      // 240x400 upper target is the one the renderer widens, and the
      // composer places every draw on it.
      // SM3DL_WIDESCREEN_COMPOSER=1: the composer's side alone, with any
      // renderer (measuring its cost on the game thread; the picture is
      // wrong where the renderer does not widen the target).
      const bool composerOnly = std::getenv("SM3DL_WIDESCREEN_COMPOSER") != nullptr;
      if (composerOnly) {
        composer.SetWidescreenFactor(16.0F / 15.0F);
      } else if (launch.Host.Renderer == "opengl" && Fast::Sm3dl::GlWidescreenEnabled()) {
#if defined(__SWITCH__)
        const float wideFactor = Fast::Sm3dl::GlWidescreenFactor(16U, 9U);
#else
        const float wideFactor = Fast::Sm3dl::GlWidescreenFactor(launch.Host.Width, launch.Host.Height);
#endif
        if (wideFactor > 1.0F) {
          Fast::Sm3dl::SetNativeTopScreenTargetWidth(240U);
          composer.SetWidescreenFactor(wideFactor);
          Sm3dlNativeGame::SetNativeA32SingleScreenPresentedWidth(400.0F * wideFactor);
        }
        std::fprintf(stderr, "SM3DL_WIDESCREEN factor=%.4f\n", static_cast<double>(wideFactor));
      }
      UpdateWidescreenFrustum(process.Memory());
      picaFrontend.SetPacketSink(&composer);
#if !defined(__SWITCH__)
      // Desktop diagnostics: SM3DL_3D_SLIDER=0..1 sets the 3D slider the
      // title reads.
      if (const char* slider = std::getenv("SM3DL_3D_SLIDER")) {
        Sm3dlNativeGame::SetNativeA32CtrHost3dSlider(std::strtof(slider, nullptr));
      }
#endif
      // A pointer on the upper image goes back to the lower screen through
      // the composer (PollNativeA32Input).
      singleScreenTouchMapper = [&composer](float upperX, float upperY) {
        return composer.MapTouch(upperX, upperY);
      };
      titleProfile.BottomScreenPictureInPicture = false;
      titleProfile.SubRectDisplayTransfers = false;
      std::fprintf(stderr, "SM3DL_SINGLE_SCREEN enabled=1 drop_right_eye=%d\n", dropRightEye ? 1 : 0);
    } else if (launch.Host.Renderer == "opengl") {
      std::string dumpSpec;
      std::string dumpOutPath;
#if defined(__SWITCH__)
      if (std::ifstream dumpIn = OpenSwitchBootConfig("dump_ui_draws"); dumpIn) {
        std::getline(dumpIn, dumpSpec);
      }
      dumpOutPath = titleHooks.Identity.SwitchLogPath("ui_draws.jsonl");
#else
      if (const char* envSpec = std::getenv("STARBOARD_DUMP_UI_DRAWS")) {
        dumpSpec = envSpec;
        dumpOutPath = "ui_draws.jsonl";
      }
#endif
      const bool wantWide = titleProfile.WidescreenUpperScreen && Fast::Sm3dl::GlWidescreenEnabled();
      float wideFactor = 1.0F;
      if (wantWide) {
#if defined(__SWITCH__)
        wideFactor = Fast::Sm3dl::GlWidescreenFactor(16U, 9U);
#else
        wideFactor = Fast::Sm3dl::GlWidescreenFactor(launch.Host.Width, launch.Host.Height);
#endif
        if (wideFactor < 1.0F) {
          wideFactor = 1.0F;
        }
      }
      const bool wantFilter =
          wideFactor > 1.0F || titleProfile.HasLowerHudRegions() ||
          titleProfile.HasUpperHudRegions() || titleProfile.HasLowerAutoModes() ||
          titleProfile.HasLowerQuickTapRules() || titleProfile.PopupTransform.Valid() ||
          titleProfile.DialogTransform.Valid() || titleProfile.ModalPanelTransform.Valid() ||
          titleProfile.FilterSkipsRightEye || !dumpSpec.empty();
      if (wantFilter) {
        if (wideFactor > 1.0F || titleProfile.TopScreenTargetWidth != 240U) {
          Fast::Sm3dl::SetNativeTopScreenTargetWidth(titleProfile.TopScreenTargetWidth);
        }
        auto& filter = widescreenFilterStorage.emplace(submissionQueue, picaMemoryView, wideFactor);
        filter.SetUpperTargetWidth(titleProfile.TopScreenTargetWidth);
        if (titleProfile.HasLowerHudRegions()) {
          filter.SetLowerHudRegions(titleProfile.LowerHudRegions.data(),
                                    titleProfile.LowerHudRegionCount,
                                    titleProfile.LowerHudMinLowerDraws);
        }
        filter.SetLowerHudRequiresUpper3dScene(titleProfile.LowerHudRequiresUpper3dScene);
        filter.SetLowerHudSuppressOnFullscreenFade(titleProfile.LowerHudSuppressOnFullscreenFade);
        filter.SetLowerHudSuppressOnLowerDimOverlay(titleProfile.LowerHudSuppressOnLowerDimOverlay);
        filter.SetUpperDimModalScale(titleProfile.UpperDimModalScale);
        filter.SetLowerDrawProbes(titleProfile.LowerDrawProbes.data(), titleProfile.LowerDrawProbeCount);
        if (titleProfile.HasUpperHudRegions()) {
          filter.SetUpperHudRegions(titleProfile.UpperHudRegions.data(),
                                    titleProfile.UpperHudRegionCount);
        }
        if (titleProfile.HasUpperDrawProbes()) {
          filter.SetUpperDrawProbes(titleProfile.UpperDrawProbes.data(),
                                    titleProfile.UpperDrawProbeCount);
        }
        if (titleProfile.PopupTransform.Valid()) {
          filter.SetLowerPopupTransform(titleProfile.PopupTransform);
        }
        if (titleProfile.DialogTransform.Valid()) {
          filter.SetUpperDialogTransform(titleProfile.DialogTransform);
        }
        if (titleProfile.ModalPanelTransform.Valid()) {
          filter.SetUpperModalPanelTransform(titleProfile.ModalPanelTransform);
        }
        if (titleProfile.HasLowerAutoModes()) {
          filter.SetLowerAutoModeRules(titleProfile.LowerAutoModeRules.data(),
                                       titleProfile.LowerAutoModeRuleCount);
        }
        if (titleProfile.HasLowerQuickTapRules()) {
          filter.SetLowerQuickTapRules(titleProfile.LowerQuickTapRules.data(),
                                       titleProfile.LowerQuickTapRuleCount);
        }
        filter.SetFilterSkipsRightEye(titleProfile.FilterSkipsRightEye);
        filter.SetWidenDepthTestedOrthoDraws(titleProfile.WidenDepthTestedOrthoDraws);
        filter.SetAllowPassthroughUpper2d(titleProfile.AllowPassthroughUpper2d);
        filter.SetStretchDepthTestedOrthoDraws(titleProfile.StretchDepthTestedOrthoDraws);
        filter.SetDisableAutoUpperEdgeAnchor(titleProfile.DisableAutoUpperEdgeAnchor);
        filter.SetLowerHudMissingGraceFrames(titleProfile.LowerHudMissingGraceFrames);
        bool hudDebug = false;
#if defined(__SWITCH__)
        hudDebug = static_cast<bool>(OpenSwitchBootConfig("widescreen_hud_debug"));
#else
        if (const char* value = std::getenv("SM3DL_WIDESCREEN_HUD_DEBUG")) {
          hudDebug = value[0] != '\0' && value[0] != '0';
        }
#endif
        if (hudDebug) {
          filter.SetDebugLog(true);
        }
        if (!dumpSpec.empty() && filter.ConfigureUiDrawDump(dumpSpec, dumpOutPath)) {
          std::fprintf(stderr, "STARBOARD_UI_DRAW_DUMP spec=%s out=%s\n",
                       dumpSpec.c_str(), dumpOutPath.c_str());
        }
        {
          std::string tunePath;
#if defined(__SWITCH__)
          if (SwitchConfigFilePresent("hud_tune.ini")) {
            tunePath = titleHooks.Identity.SwitchConfigPath("hud_tune.ini");
          }
#else
          if (const char* envTune = std::getenv("STARBOARD_HUD_TUNE_INI")) {
            tunePath = envTune;
          }
#endif
          if (!tunePath.empty() && hudTuneWatcher.Init(tunePath, titleProfile)) {
            size_t applied = 0U;
            if (hudTuneWatcher.PollReload(0U, titleProfile, &applied, 1U)) {
              filter.ApplyProfileLayout(titleProfile);
              std::fprintf(stderr, "STARBOARD_HUD_TUNE loaded=%s fields=%zu\n",
                           tunePath.c_str(), applied);
            }
          }
        }
        picaFrontend.SetPacketSink(&filter);
        std::fprintf(stderr,
                     "SM3DL_WIDESCREEN_FILTER factor=%.4f lower_hud_regions=%u "
                     "upper_hud_regions=%u skip_right_eye=%d\n",
                     static_cast<double>(wideFactor),
                     static_cast<unsigned>(titleProfile.LowerHudRegionCount),
                     static_cast<unsigned>(titleProfile.UpperHudRegionCount),
                     titleProfile.FilterSkipsRightEye ? 1 : 0);
      }
    }
  }
  UpdateTitleCheats(process.Memory());
  // CMDBUF_JUMP0/1: lists that call subroutines by physical address (SM3DL).
  picaFrontend.SetCommandBufferReader(
      Sm3dlNativeGame::MakeSm3dlPicaCommandBufferReader(picaMemoryView));
  picaFrontend.SetCommandBufferViewReader(
      Sm3dlNativeGame::MakeSm3dlPicaCommandBufferViewReader(picaMemoryView));
  // Work off the game thread (config/offload_*, sm3dl_native_offload.h).
  offload = Sm3dlNativeGame::ReadNativeOffloadOptions();
  submissionQueue.SetLeanCapture(offload.Capture);
  {
    // Sub-rectangle transfers become GPU texture copies, which only the
    // Vulkan backend can pin; OpenGL/deko3d keep the CPU path (the bottom
    // screen then shows stale VRAM, which the single-screen layout never
    // presents). SM3DL_SUBRECT_TRANSFERS=0/1 overrides for experiments.
    bool subRectTransfers = titleProfile.SubRectDisplayTransfers &&
                            (launch.Host.Renderer == "vulkan" ||
                             launch.Host.Renderer == "nri" ||
                             Fast::Deko3dRendererSelected());
    if (const char* overrideValue = std::getenv("SM3DL_SUBRECT_TRANSFERS"))
      subRectTransfers = overrideValue[0] == '1';
    submissionQueue.SetSubRectDisplayTransfers(subRectTransfers);
    bool gpuRawCopies = launch.Host.Renderer == "vulkan" ||
                        launch.Host.Renderer == "nri";
#if defined(__SWITCH__)
    // Without the file: on with deko3d (B56, 2026-12-08: the kit's value), off with OpenGL.
    gpuRawCopies = Fast::Deko3dRendererSelected();
    if (std::ifstream rawCopiesConfig = OpenSwitchBootConfig("gpu_raw_copies");
        rawCopiesConfig) {
      std::string text;
      std::getline(rawCopiesConfig, text);
      gpuRawCopies = Fast::PicaRawCopy::ParseGpuRawCopiesConfig(text);
    }
#endif
    if (const char* overrideValue = std::getenv("SM3DL_GPU_RAW_COPIES"))
      gpuRawCopies = Fast::PicaRawCopy::ParseGpuRawCopiesConfig(overrideValue);
    submissionQueue.SetGpuRawTextureCopies(gpuRawCopies);
    // Tiled display transfers out of GPU raw copies (offscreen bloom chain) stay on
    // the GPU instead of a per-frame readback: on with deko3d raw copies;
    // config/gpu_copy_transfers "0" or SM3DL_GPU_COPY_TRANSFERS=0 turns it off.
    bool gpuCopyTransfers = false;
#if defined(__SWITCH__)
    gpuCopyTransfers = gpuRawCopies && Fast::Deko3dRendererSelected();
    if (std::ifstream copyTransfersConfig = OpenSwitchBootConfig("gpu_copy_transfers"); copyTransfersConfig) {
      std::string text;
      std::getline(copyTransfersConfig, text);
      gpuCopyTransfers = gpuRawCopies && !text.empty() && text[0] == '1';
    }
#endif
    if (const char* overrideValue = std::getenv("SM3DL_GPU_COPY_TRANSFERS"))
      gpuCopyTransfers = gpuRawCopies && overrideValue[0] == '1';
    submissionQueue.SetGpuRawCopyDisplayTransfers(gpuCopyTransfers);
  }
  picaFrontend.SetInPlaceDrawPackets(offload.Capture);
  picaPresentationScheduler.SetMoveFreeFinish(offload.Plan);
#if defined(__SWITCH__)
  // B57 (2026-12-08): a --throughput-benchmark run is a repeatable check (the emulator's sound-hash gate compares two
  // programs by it). Two Switch defaults make the guest's run depend on the host's timing: the graphics worker hands a
  // request's interrupts back when the game thread finds it finished, and the load boost runs the loader threads for
  // a wall-clock budget. Such a run turns both off, as the desktop does by default; config/throughput_timing with "1"
  // inside keeps them as configured.
  bool throughputRepeatable = false;
  if (launch.Host.ThroughputBenchmark) {
    std::string text;
    std::ifstream keepTiming = OpenSwitchBootConfig("throughput_timing");
    if (keepTiming) std::getline(keepTiming, text);
    throughputRepeatable = text.empty() || text[0] != '1';
    std::fprintf(stderr, "SM3DL_THROUGHPUT_REPEATABLE on=%d (graphics worker, load boost and sound deferral %s)\n",
                 throughputRepeatable ? 1 : 0, throughputRepeatable ? "off" : "as configured");
  }
#endif
  {
    // GX requests off the game thread. Switch: config/gx_worker (a file;
    // "0" inside turns it off). Desktop: SM3DL_GX_WORKER=1. Not with the
    // diagnostics that read the frontend or the queue between requests.
    bool gxWorkerRequested = false;
#if defined(__SWITCH__)
    gxWorkerRequested = true; // without the file: on (B56, 2026-12-08: the kit's value); "0" turns it off
    {
      std::ifstream gxWorkerConfig = OpenSwitchBootConfig("gx_worker");
      if (gxWorkerConfig) {
        std::string text;
        std::getline(gxWorkerConfig, text);
        gxWorkerRequested = Sm3dlNativeGame::ParseOffloadSwitch(text);
      }
    }
    if (throughputRepeatable) gxWorkerRequested = false;  // B57, above
#else
    if (const char* value = std::getenv("SM3DL_GX_WORKER")) {
      gxWorkerRequested = Sm3dlNativeGame::ParseOffloadSwitch(value) && value[0] != '\0';
    }
#endif
    const bool gxWorkerEnabled =
        gxWorkerRequested && !launch.ExtendedDiagnostics &&
        launch.PicaSemanticTracePath.empty() && !launch.ProfileA32Runtime;
    gxWorkerStorage->SetEnabled(gxWorkerEnabled);
    std::fprintf(stderr, "SM3DL_GX_WORKER enabled=%d requested=%d\n",
                 gxWorkerEnabled ? 1 : 0, gxWorkerRequested ? 1 : 0);
  }
  {
    // Load boost (sm3dl_native_load_boost.h). Switch: on, 11 ms per refresh;
    // config/load_boost_ms holds another number of milliseconds ("0" = off).
    // Desktop: off unless SM3DL_LOAD_BOOST_MS is set, because it makes
    // the length of a load depend on the host's speed and input timelines
    // count frames.
    double loadBoostMilliseconds = 0.0;
#if defined(__SWITCH__)
    loadBoostMilliseconds = Sm3dlNativeGame::NativeLoadBoost::kDefaultBudgetMilliseconds;
    {
      std::ifstream loadBoostConfig = OpenSwitchBootConfig("load_boost_ms");
      if (loadBoostConfig) {
        std::string text;
        std::getline(loadBoostConfig, text);
        loadBoostMilliseconds = Sm3dlNativeGame::ParseLoadBoostMilliseconds(text, loadBoostMilliseconds);
      }
    }
    if (throughputRepeatable) loadBoostMilliseconds = 0.0;  // B57 (set above the graphics worker's block)
#else
    if (const char* value = std::getenv("SM3DL_LOAD_BOOST_MS")) {
      loadBoostMilliseconds = Sm3dlNativeGame::ParseLoadBoostMilliseconds(
          value, Sm3dlNativeGame::NativeLoadBoost::kDefaultBudgetMilliseconds);
    }
#endif
    loadBoost.SetBudgetMilliseconds(loadBoostMilliseconds);
    {
      // Optional smaller load-boost cap on refreshes that submitted native
      // draws (for example while saving on the world map). Unset by default
      // (uses load_boost_ms).
      double drawBudgetMilliseconds = -1.0;
#if defined(__SWITCH__)
      std::ifstream drawBoostConfig = OpenSwitchBootConfig("load_boost_draw_ms");
      if (drawBoostConfig) {
        std::string text;
        std::getline(drawBoostConfig, text);
        drawBudgetMilliseconds = Sm3dlNativeGame::ParseLoadBoostMilliseconds(text, -1.0);
      }
#else
      if (const char* value = std::getenv("SM3DL_LOAD_BOOST_DRAW_MS")) {
        drawBudgetMilliseconds = Sm3dlNativeGame::ParseLoadBoostMilliseconds(value, -1.0);
      }
#endif
      if (drawBudgetMilliseconds >= 0.0) {
        loadBoost.SetDrawBudgetMilliseconds(drawBudgetMilliseconds);
        if (titleHooks.Native60Hz && drawBudgetMilliseconds > 0.0) {
          loadBoost.SetPostPresentBudgetMilliseconds(
              Sm3dlNativeGame::NativeLoadBoost::kDefaultNative60HzPostPresentBudgetMilliseconds);
        }
      } else if (titleHooks.Native60Hz) {
        // 60 Hz native titles render every refresh inside 16.67 ms, so cap
        // pre-present background worker boost during active-draw refreshes
        // while letting background streaming threads use idle input-delay /
        // post-present headroom up to kDefaultNative60HzPostPresentBudgetMilliseconds.
        loadBoost.SetDrawBudgetMilliseconds(
            Sm3dlNativeGame::NativeLoadBoost::kDefaultNative60HzDrawBudgetMilliseconds);
        loadBoost.SetPostPresentBudgetMilliseconds(
            Sm3dlNativeGame::NativeLoadBoost::kDefaultNative60HzPostPresentBudgetMilliseconds);
      } else {
        // 30 Hz interpolated titles still draw live world-map/UI transitions
        // while background loader threads decompress archives; cap active-draw
        // boost slices while zero-draw loading screens keep the full budget.
        loadBoost.SetDrawBudgetMilliseconds(
            Sm3dlNativeGame::NativeLoadBoost::kDefaultActiveDrawBudgetMilliseconds);
      }
    }
#if defined(__SWITCH__)
    {
      // config/cpu_boost_load: official Horizon FastLoad (1785 MHz CPU) during
      // non-3D area loading screens. Enabled by default unless set to "0" (and
      // disabled for repeatable B57 benchmarks).
      const bool cpuBoostLoad =
          !throughputRepeatable &&
          (!SwitchConfigFilePresent("cpu_boost_load") ||
           Sm3dlNativeGame::ReadSwitchCpuBoostLoadConfig(
               titleHooks.Identity.SwitchConfigPath("cpu_boost_load")));
      loadCpuBoost.SetEnabled(cpuBoostLoad && loadBoost.Enabled());
      std::fprintf(stderr, "SM3DL_CPU_BOOST_LOAD enabled=%d\n", loadCpuBoost.Enabled() ? 1 : 0);
    }
#endif
    std::fprintf(stderr, "SM3DL_LOAD_BOOST budget_ms=%.1f draw_ms=%.1f post_present_ms=%.1f\n",
                 loadBoost.BudgetSeconds() * 1000.0,
                 loadBoost.DrawBudgetSeconds() * 1000.0,
                 loadBoost.PostPresentBudgetSeconds() * 1000.0);
  }
#if defined(__SWITCH__)
  if (offload.Perf) {
    // 8 MiB per file during the run too (the start-up rotation's limit), then NAME.old.txt.
    // Batch up to 30 s of perf windows into a single SD open/write/close (Stop()
    // flushes immediately on clean exit; a half-full queue flushes early, so
    // nothing is dropped for the wait) to cut Horizon sdmc: lock contention.
    constexpr uint64_t kLogRotateBytes = 8ULL << 20U;
    constexpr uint32_t kPerfGatherMs = 30000U;
    perfWriter.emplace(titleHooks.Identity.SwitchLogPath("perf.txt"), 32U, kPerfGatherMs, kLogRotateBytes);
    // Hold perf writes off the card while the boot RomFS warm still streams
    // from it. Latched: once the boot warm is seen done it is never asked
    // again, so the writer thread never reads the host's warm worker pointer
    // while a guest-thread file open could still create one lazily.
    perfWriter->SetDeferFlush([this, bootWarmDone = false]() mutable noexcept {
      if (bootWarmDone) {
        return false;
      }
      const bool pending = hostServicesStorage.has_value() &&
                           hostServicesStorage->IsBootRomFsWarmPending();
      bootWarmDone = !pending;
      return pending;
    });
    perfWriter->Start();
    // One open of the file per second at most (a line per late picture came to 9 opens a second on the console).
    hitchWriter.emplace(titleHooks.Identity.SwitchLogPath("hitches.txt"), 256U, 1000U, kLogRotateBytes);
    if (std::ifstream hitchThrIn = OpenSwitchBootConfig("hitch_threshold_ms"); hitchThrIn) {
      double thrMs = 0.0;
      if ((hitchThrIn >> thrMs) && thrMs > 0.0) {
        hitchRecorder.SetThresholdMs(thrMs);
      }
    }
    // Each run's first line names the program file that was started, so a console comparison with two programs
    // side by side in sdmc:/switch/sm3dl/ (the same version and logs folder) shows which run was which.
    std::string sessionStart = "session_start";
    if (__system_argc > 0 && __system_argv != nullptr && __system_argv[0] != nullptr) {
      sessionStart += " program=";
      sessionStart += __system_argv[0];
    }
    (void)hitchWriter->Push(sessionStart + "\n");
  }
  switchHeapStatsEnabled =
      OpenSwitchBootConfig("heap_stats").good() ||
      OpenSwitchBootConfig("gpu_timing").good();
  {
    std::ifstream input = OpenSwitchBootConfig("heap_check_windows");
    long long value = 0;
    switchHeapCheckWindows =
        input && (input >> value) && value >= 1 && value <= 1000
            ? static_cast<uint32_t>(value)
            : 0U;
  }
#endif

  hostArgs = launch.Host;
  hostArgs.AudioSampleRate = Sm3dlNativeGame::NativeA32DspHle::NativeSampleRate;
  hostArgs.AudioSampleLength =
      Sm3dlNativeGame::NativeA32DspHle::SamplesPerFrame;
#if defined(__SWITCH__)
  hostArgs.AudioSampleRate = ReadSwitchAudioSampleRate();
  hostArgs.AudioSampleLength = ReadSwitchAudioDeviceFrames();
  // Shorter audio buffer (2880 frames = 60.0 ms at 48 kHz) by default: leaves
  // 36 ms of headroom above CriticalFrames (1152) across 1024-frame SDL pulls
  // beating against 60 Hz submits, eliminating steady-60 FPS false concealments
  // while keeping config/audio_target_frames ("normal" = 4800) available.
  hostArgs.AudioDesiredBuffered = 2880;
  {
    // A/B switch for the hand-written guest functions (no rebuild needed).
    if (HasSwitchBootConfig("no_guest_overrides")) {
      Sm3dlNativeGame::SetSm3dlGuestOverridesEnabled(false);
    }
  }
#else
  hostArgs.AudioDesiredBuffered = std::max<int32_t>(
      hostArgs.AudioDesiredBuffered,
      static_cast<int32_t>((static_cast<uint64_t>(hostArgs.AudioSampleRate) *
                                kMinimumHostAudioPrebufferMilliseconds +
                            999U) /
                           1000U));
#endif
  // The user's profiles beside the configuration; the release's defaults in
  // the runtime resources.
  sceneEnvironment = std::make_shared<Sm3dlNativeGame::SceneEnvironmentRuntime>(
      std::filesystem::path(launch.Host.ConfigurationPath).parent_path() / "environments",
      [](const Fast::Renderer3ds::PicaEnvironmentLighting& environment) {
        Fast::Sm3dl::GraphicsSettingsRuntime::Instance().PublishSceneEnvironment(environment);
      },
      launch.Host.ResourceRoot.empty() ? std::filesystem::path{}
                                       : std::filesystem::path(launch.Host.ResourceRoot) / "environments");
  // F1 order: the scene lights join Lighting > Lights & Shadows; then
  // Controls, HUD and Game (Save states, Language) after the graphics tabs.
  applicationSettingsTabs.push_back(Sm3dlNativeGame::CreateSceneEnvironmentPanel(sceneEnvironment));
#if defined(SM3DL_DEVELOPER_TOOLS)
  // Agents edit scene profiles on disk while the game runs.
  if (const char *reload = std::getenv("SM3DL_ENVIRONMENT_HOT_RELOAD"); reload != nullptr && *reload != '0') {
    sceneEnvironment->SetHotReload(true);
    std::fprintf(stderr, "SM3DL_ENVIRONMENT_HOT_RELOAD enabled\n");
  }
#endif
  applicationSettingsTabs.push_back(
      Sm3dlNativeGame::CreateNativeControlsSettingsPanel(
          controlConfigRuntime));
  applicationSettingsTabs.push_back(
      Sm3dlNativeGame::CreateSavestatePanel(savestateLibrary));
  applicationSettingsTabs.push_back(Sm3dlNativeGame::CreateGameLanguagePanel(languageSettings));
#if defined(__SWITCH__)
  applicationSettingsTabs.push_back(
      Sm3dlNativeGame::CreateVideoSettingsPanel(titleHooks.Identity.SwitchConfigDirNoSlash()));
#endif
  Fast::Sm3dl::InstallGraphicsSettingsPanelTabs(
      std::move(applicationSettingsTabs));
#if defined(__SWITCH__)
  // Overlap independent Switch IPC setup (sys-clk clock reader + Mii database/
  // model archive mount) with Deko3D/SDL renderer creation and shader load.
  ScopedThreadJoin earlySwitchIoThread;
  {
    const bool refreshMiiAsync =
        titleHooks.ShowMiiSettings && !throughputRepeatable;
    earlySwitchIoThread.Thread = std::thread([refreshMiiAsync] {
      if (refreshMiiAsync) {
        StarboardCtr::MiiBridge::Refresh();
      }
      Sm3dlNativeGame::WarmSwitchClockReader();
      Sm3dlNativeGame::WarmSwitchApmAsyncDispatcher();
    });
  }
#endif
  // Preload game font archives and Switch shared fonts on a worker thread
  // overlapping InitContextForDemo() (resources, Deko3D/SDL window, gamepads,
  // audio) so tearing down the pre-window splash does not stall on RomFS/Yaz0/
  // pl:u I/O. SetGameLanguageContext() runs first on the main thread; the
  // worker only reads that language context and populates private font buffers,
  // and joins before any further SettingsMenuRuntime mutation or Init().
  Sm3dlNativeGame::SettingsMenuRuntime::SetGameLanguageContext(
      detectedLanguages, activeLanguage.Code, activeLanguage.Label,
      activeUiLanguageCode, autoUiLanguageCode);
  ScopedThreadJoin fontPreloadThread;
  {
    const std::filesystem::path romfsImage = manifest->RomFsImagePath;
    const uint64_t romfsOffset = manifest->RomFsImageOffset;
    const uint64_t romfsSize = manifest->RomFsImageSize;
    fontPreloadThread.Thread = std::thread([romfsImage, romfsOffset, romfsSize] {
      try {
        Sm3dlNativeGame::SettingsMenuRuntime::PreloadBeforeWindow(
            romfsImage, romfsOffset, romfsSize);
      } catch (const std::exception& error) {
        std::fprintf(stderr, "SM3DL_SETTINGS_MENU async font preload failed: %s\n",
                     error.what());
      }
    });
  }
  InitContextForDemo(hostArgs);
#if defined(__SWITCH__)
  WriteSwitchBootStage("host_context_initialized");
#endif
#if defined(SM3DL_WHOLE_AOT_PRODUCT_MODE) && defined(_WIN32)
  std::string crashDiagnosticsError;
  if (!Sm3dlNativeGame::InstallWholeAotCrashDiagnostics(
          saveDataDirectory / "crashes", &crashDiagnosticsError)) {
    throw std::runtime_error("whole-AOT crash diagnostics failed: " +
                             crashDiagnosticsError);
  }
#endif
  windowPointer = &GetActiveFast3dWindowForDemo();
  auto &window = *windowPointer;
  // Interactive presentation is paced by NativeRealtimeRefreshPacer, not by a
  // second software limiter in SDL. Bounded probes retain their existing policy.
  if (hostArgs.ThroughputBenchmark || hostArgs.FrameLimit == 0U) {
    window.SetTargetFps(0);
  }
  apiPointer = &GetActiveRenderingApiForDemo(window);
  auto &api = *apiPointer;
  programPreparation =
      dynamic_cast<Fast::Renderer3ds::PicaProgramPreparationBackend *>(&api);
  alwaysAvailablePrograms =
      programPreparation != nullptr &&
      programPreparation->UsesAlwaysAvailablePrograms();
  if (programPreparation != nullptr)
    programPreparation->RegisterTitlePassPrograms(
        Sm3dlNativeGame::NativePicaTitlePassPrograms());
  // Initial preparation: from here until the renderer's startup work is ready
  // and the first frames run within budget, the window shows its progress.
  auto &preparationScreen = preparationScreenStorage.emplace(
      std::chrono::steady_clock::now());
  Fast::Deko3d::SetBootPrepDone(false);
  Fast::Deko3d::ResetHdLateSwapsCount();
  api.SetNativePicaGeometryCacheEnabled(
      !launch.DisableOpenGlPicaGeometryCache);
  titleRenderBackend =
      dynamic_cast<Fast::Sm3dl::TitleRenderBackend *>(&api);
  gui =
      Ship::Context::GetRawInstance()->GetWindow()->GetGui();
  if (gui == nullptr) {
    throw std::runtime_error("native PICA host has no renderer GUI");
  }
  // In-game settings menu: rows, configured values and the game's own fonts
  // (added to ImGui's atlas before its first frame). Initialise before shader
  // pack loading and Mii refresh so Deko3D presents the loading screen right
  // away instead of sitting black for 350-500 ms.
  StarboardCtr::HdRumble::ConfigureFromEnvironmentAndFiles();
  fontPreloadThread.Join();
  {
    uint32_t codeStart = 0U;
    uint32_t codeEnd = 0U;
    for (const auto& seg : manifest->Segments) {
      if (seg.Executable && seg.MappedSize > 0U) {
        const uint32_t segEnd = seg.Address + static_cast<uint32_t>(seg.MappedSize);
        if (codeEnd == 0U || seg.Address < codeStart) codeStart = seg.Address;
        if (segEnd > codeEnd) codeEnd = segEnd;
      }
    }
    Sm3dlNativeGame::SettingsMenuRuntime::SetGatewayCheatContext(
        manifest->TitleId, codeStart, codeEnd);
  }
  Sm3dlNativeGame::SettingsMenuRuntime::SetControlConfigRuntime(
      controlConfigRuntime);
  Sm3dlNativeGame::SettingsMenuRuntime::SetSavestateLibrary(savestateLibrary);
  Sm3dlNativeGame::SettingsMenuRuntime::SetCodePatchContext(
      launch.CodePatchAvailable, launch.CodePatchActive, launch.CodePatchLabel,
      launch.CodePatchVariant, launch.CodePatchHdHudAvailable,
      launch.CodePatchHdHudActive);
  Sm3dlNativeGame::SettingsMenuRuntime::Init(manifest->RomFsImagePath,
                                             manifest->RomFsImageOffset,
                                             manifest->RomFsImageSize);
#if defined(__SWITCH__)
  Sm3dlNativeGame::StartArmedBackgroundShaderPackUpgradeIfAny();
#endif
  {
    const float initialHudScale = Sm3dlNativeGame::SettingsMenuRuntime::HudScale();
    if (singleScreenComposerStorage.has_value()) {
      singleScreenComposerStorage->SetHudScale(initialHudScale);
      singleScreenComposerStorage->SetHideHud(
          Sm3dlNativeGame::SettingsMenuRuntime::HideHudOn());
    }
    if (widescreenFilterStorage.has_value()) {
      widescreenFilterStorage->SetHudScale(initialHudScale);
      widescreenFilterStorage->SetHideHud(
          Sm3dlNativeGame::SettingsMenuRuntime::HideHudOn());
    }
  }
  const auto drawStartupLoadingFrame = [&](const char* stageKey,
                                           std::string_view detail = {},
                                           float progressOverride = -1.0F) {
    auto& loading = Sm3dlNativeGame::SwitchLoadingScreen::Instance();
    if (stageKey != nullptr && stageKey[0] != '\0') {
      loading.SetStage(stageKey, detail);
    } else if (progressOverride >= 0.0F) {
      loading.SetProgress(progressOverride, detail);
    }
    if (hostArgs.ThroughputBenchmark || hostArgs.FixedDeltaSeconds > 0.0 ||
        !window.IsRunning()) {
      return;
    }
    const uint32_t w = std::max<uint32_t>(1U, window.GetWidth());
    const uint32_t h = std::max<uint32_t>(1U, window.GetHeight());
    window.GetMouseStateManager()->StartFrame();
    window.StartFrame();
    gui->StartDraw();
    api.UpdateFramebufferParameters(0, w, h, 1, false, true, true, true);
    api.StartFrame();
    if (api.HasActiveFrame()) {
      Fast::ResetDeferredGuiReplay();
      api.StartDrawToFramebuffer(0, 1.0F);
      api.SetClearColor(Sm3dlNativeGame::kLoadingBgR,
                        Sm3dlNativeGame::kLoadingBgG,
                        Sm3dlNativeGame::kLoadingBgB, 1.0F);
      api.ClearFramebuffer(true, true);
      api.SetViewport(0, 0, static_cast<int>(w), static_cast<int>(h));
      api.SetScissor(0, 0, static_cast<int>(w), static_cast<int>(h));
      const auto snap = loading.Snapshot();
      Sm3dlNativeGame::DrawLoadingScreenImGui(
          snap.Label.c_str(), snap.Detail.c_str(),
          snap.Fraction, snap.ElapsedSeconds);
    }
    gui->EndDraw();
    window.EndFrame();
  };
  // Present immediately so the swapchain never sits black while loading
  // precompiled shader packs or refreshing Mii data.
  drawStartupLoadingFrame("host_context_initialized", "Loading shaders...");
  if (programPreparation != nullptr &&
      (launch.PicaParametricTev || alwaysAvailablePrograms)) {
    programPreparation->PrepareNativePicaPrograms(
        Sm3dlNativeGame::NativePicaVertexProgramFamily());
  }
  if (StarboardCtr::GetTitleHooks().ShowMiiSettings) {
#if defined(__SWITCH__)
    Fast::Deko3d::SetDirectRttPortraitOverride(
        &StarboardCtr::MiiBridge::ResolveDirectRttPortrait);
#else
    StarboardCtr::MiiBridge::Refresh();
#endif
  }
#if defined(__SWITCH__)
  WriteSwitchBootStage("opengl_renderer_initialized");
#else
  Sm3dlNativeGame::SwitchLoadingScreen::Instance().SetStage("opengl_renderer_initialized");
#endif
  window.SetTextureFilter(Fast::FILTER_LINEAR);
  inputTimeline = Sm3dlNativeGame::NativeA32InputTimeline::LoadFile(
      launch.Host.InputTimelinePath);
  {
#if defined(__SWITCH__)
    bool forceInteractiveMiiSelector = false;
    if (std::ifstream miiOverride = OpenSwitchBootConfig("interactive_mii_selector")) {
      std::string text;
      std::getline(miiOverride, text);
      forceInteractiveMiiSelector = text.empty() || text[0] != '0';
    }
    const bool interactiveMiiSelector =
        (launch.Host.InputTimelinePath.empty() && !throughputRepeatable) ||
        forceInteractiveMiiSelector;
#else
    const bool interactiveMiiSelector =
        launch.Host.InputTimelinePath.empty() && !launch.Host.ThroughputBenchmark;
#endif
    hostServices.SetInteractiveMiiSelectorEnabled(interactiveMiiSelector);
  }
#if defined(__SWITCH__)
  // Wire Nintendo Switch's native on-screen keyboard (swkbd) for interactive
  // sessions in application (title-override) mode; automated input timelines
  // and applet mode keep the non-blocking default console username fallback.
  if (launch.Host.InputTimelinePath.empty() && !throughputRepeatable &&
      appletGetAppletType() == AppletType_Application) {
    hostServices.SetSoftwareKeyboardHandler(
        [this](const Sm3dlNativeGame::CtrSoftwareKeyboardRequest& req)
            -> Sm3dlNativeGame::CtrSoftwareKeyboardResponse {
          Sm3dlNativeGame::CtrSoftwareKeyboardResponse resp;
          auto utf16ToUtf8 = [](std::u16string_view in) -> std::string {
            std::string out;
            out.reserve(in.size());
            for (const char16_t ch : in) {
              const uint32_t cp = static_cast<uint32_t>(ch);
              if (cp < 0x80U) {
                out.push_back(static_cast<char>(cp));
              } else if (cp < 0x800U) {
                out.push_back(static_cast<char>(0xC0U | (cp >> 6U)));
                out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
              } else {
                out.push_back(static_cast<char>(0xE0U | (cp >> 12U)));
                out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
                out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
              }
            }
            return out;
          };
          auto utf8ToUtf16 = [](std::string_view in) -> std::u16string {
            std::u16string out;
            out.reserve(in.size());
            for (size_t i = 0U; i < in.size();) {
              const uint8_t b0 = static_cast<uint8_t>(in[i]);
              uint32_t cp = 0U;
              if (b0 < 0x80U) {
                cp = b0;
                ++i;
              } else if ((b0 & 0xE0U) == 0xC0U && i + 1U < in.size()) {
                cp = ((b0 & 0x1FU) << 6U) | (static_cast<uint8_t>(in[i + 1U]) & 0x3FU);
                i += 2U;
              } else if ((b0 & 0xF0U) == 0xE0U && i + 2U < in.size()) {
                cp = ((b0 & 0x0FU) << 12U) |
                     ((static_cast<uint8_t>(in[i + 1U]) & 0x3FU) << 6U) |
                     (static_cast<uint8_t>(in[i + 2U]) & 0x3FU);
                i += 3U;
              } else {
                ++i;
                continue;
              }
              if (cp <= 0xFFFFU && cp != 0U) {
                out.push_back(static_cast<char16_t>(cp));
              }
            }
            return out;
          };

          SwkbdConfig kbd{};
          if (R_FAILED(swkbdCreate(&kbd, 0))) {
            return resp;
          }
          swkbdConfigMakePresetDefault(&kbd);
          if (req.Type == 2U) {
            swkbdConfigSetType(&kbd, SwkbdType_NumPad);
          } else if (req.Type == 1U || req.Type == 3U) {
            swkbdConfigSetType(&kbd, SwkbdType_QWERTY);
          }
          swkbdConfigSetBlurBackground(&kbd, 1U);
          const uint32_t maxLen = req.MaxTextLength != 0U
                                      ? std::clamp<uint32_t>(req.MaxTextLength, 1U, 128U)
                                      : 32U;
          swkbdConfigSetStringLenMax(&kbd, maxLen);
          if (req.ValidInput == 1U || req.ValidInput == 3U) {
            swkbdConfigSetStringLenMin(&kbd, 1U);
          }
          const std::string initUtf8 = utf16ToUtf8(req.InitialText);
          if (!initUtf8.empty()) {
            swkbdConfigSetInitialText(&kbd, initUtf8.c_str());
          } else if (const char* defaultInit = StarboardCtr::GetTitleHooks().DefaultKeyboardInitialText;
                     defaultInit != nullptr && defaultInit[0] != '\0') {
            swkbdConfigSetInitialText(&kbd, defaultInit);
          }
          const std::string hintUtf8 = utf16ToUtf8(req.HintText);
          if (!hintUtf8.empty()) {
            swkbdConfigSetGuideText(&kbd, hintUtf8.c_str());
          }
          const bool wasAudioSuspended = Sm3dlNativeGame::HostAudioSuspended();
          Sm3dlNativeGame::SetHostAudioSuspended(true);
          if (hostAudioStream != nullptr) {
            hostAudioStream->Pump();
          }
          StarboardCtr::HdRumble::SilenceForBlockingIo();
          StarboardCtr::HdRumble::SetPaused(true);
          Sm3dlNativeGame::HangWatch::PauseScope watchdogPause;
          renderStream.Drain();
          if (audioPlayer != nullptr && audioPlayer->IsInitialized() &&
              audioPlayer->Buffered() > 0) {
            const auto drainStart = std::chrono::steady_clock::now();
            while (audioPlayer->Buffered() > 0 &&
                   std::chrono::steady_clock::now() - drainStart <
                       std::chrono::milliseconds(15)) {
              std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
          }
          char outUtf8[512] = {};
          const Result rc = swkbdShow(&kbd, outUtf8, sizeof(outUtf8));
          swkbdClose(&kbd);
          StarboardCtr::HdRumble::SetPaused(false);
          Sm3dlNativeGame::SetHostAudioSuspended(wasAudioSuspended);
          if (R_SUCCEEDED(rc)) {
            resp.Handled = true;
            resp.Cancelled = false;
            resp.Text = utf8ToUtf16(outUtf8);
          } else if (R_VALUE(rc) == MAKERESULT(Module_Libnx, LibnxError_LibAppletBadExit) &&
                     req.ButtonsMinusOne >= 1U) {
            resp.Handled = true;
            resp.Cancelled = true;
          }
          return resp;
        });
  }
#endif
  graphicsSettingsSchedule =
      Sm3dlNativeGame::GraphicsSettingsSchedule::LoadFile(
          launch.Host.GraphicsSettingsSchedulePath);
#if defined(__SWITCH__)
  WriteSwitchBootStage("ui_runtime_initialized");
#endif

  UpdateScenePresentation();
  if (guestProfiler.Active()) {
    process.SetBlockEntryCallback(
        &Sm3dlNativeGame::GuestBlockProfiler::OnBlockEntry, &guestProfiler,
        std::vector<uint32_t>{});
  } else if (genericTitleWithoutHooks) {
    process.SetBlockEntryCallback(nullptr, nullptr, std::vector<uint32_t>{});
  } else {
    process.SetBlockEntryCallback(
        &ApplyNativeWidescreenProjectionPolicy, &widescreenProjection,
        launch.ProfileA32Blocks || widescreenProjection.TraceA32Blocks
            ? std::vector<uint32_t>{}
            : blockEntryHooks);
  }
#if defined(__SWITCH__)
  WriteSwitchBootStage("guest_callbacks_initialized");
#endif

  shaderSourceCache.TevMode = launch.PicaParametricTev
      ? Sm3dlNativeGame::Sm3dlPicaTevMode::Parametric
      : Sm3dlNativeGame::Sm3dlPicaTevMode::Specialized;
  shaderSourceCache.UberFragments =
      programPreparation != nullptr
          ? programPreparation->PrefersUberFallback()
          : alwaysAvailablePrograms;
  {
    // Only Vulkan and the semantic trace read the per-draw dynamic-state and
    // register-file ids (sm3dl_native_pica_program_descriptor.h).
    bool stateIds = launch.Host.Renderer == "vulkan" ||
                    launch.Host.Renderer == "nri" ||
                    !launch.PicaSemanticTracePath.empty();
    if (const char* overrideValue = std::getenv("SM3DL_CANONICAL_STATE_IDS"))
      stateIds = overrideValue[0] == '1';
    Sm3dlNativeGame::SetSm3dlPicaCanonicalStateIdsEnabled(stateIds);
    shaderSourceCache.MinimalPlan =
        api.UsesMinimalPicaDrawView() && !stateIds &&
        launch.PicaSemanticTracePath.empty();
    shaderSourceCache.SkipTemporalProgram =
        shaderSourceCache.MinimalPlan &&
        !Sm3dlNativeGame::ShouldUseNativeVisualInterpolation(frameRateContract, true);
#if defined(__SWITCH__)
    if (shaderSourceCache.MinimalPlan && Fast::Deko3dRendererSelected()) {
      shaderSourceCache.WarmDkshLookup =
          [](Fast::Deko3d::ShaderStage stage, uint64_t stateKey,
             uint16_t dialectFlags,
             Sm3dlNativeGame::Sm3dlPicaVulkanShaderSourceCache::WarmDkshLookupResult&
                 outResult,
             void*) noexcept -> bool {
        return Fast::Deko3d::LookupWarmShaderState(
            stage, stateKey, dialectFlags, outResult.DkshKey,
            outResult.UsedUniformBytes, outResult.StageFlags);
      };
      shaderSourceCache.WarmDkshLookupUserData = nullptr;
    }
#endif
  }
  auto &picaSemanticTrace = picaSemanticTraceStorage.emplace(
      launch.PicaSemanticTracePath);
  picaSemanticTrace.BeginSession(
      launch.Host.Renderer,
      Sm3dlNativeGame::GameplayTimingModeName(launch.GameplayTiming),
      Sm3dlNativeGame::Sm3dlUiProfileName(launch.UiProfile));
  auto &dspHle = dspHleStorage.emplace(
      Sm3dlNativeGame::BuildNativeA32DspPhysicalRegions(*manifest));
  context = Ship::Context::GetRawInstance();
  audio = context != nullptr ? context->GetAudio() : nullptr;
  audioPlayer = audio != nullptr ? audio->GetAudioPlayer() : nullptr;
  if (audioPlayer != nullptr && audioPlayer->IsInitialized() &&
      static_cast<uint32_t>(audioPlayer->GetSampleRate()) !=
          Sm3dlNativeGame::NativeA32DspHle::NativeSampleRate) {
    hostAudioResampler.emplace(
        Sm3dlNativeGame::NativeA32DspHle::NativeSampleRate,
        static_cast<uint32_t>(audioPlayer->GetSampleRate()));
  }
  {
    const bool audioThread = ReadHostAudioSwitch("audio_thread", "SM3DL_AUDIO_THREAD");
    const bool audioStretch = ReadHostAudioSwitch("audio_stretch", "SM3DL_AUDIO_STRETCH");
    if (audioPlayer != nullptr && audioPlayer->IsInitialized() && !launch.DisableAudio &&
        (audioThread || audioStretch)) {
      Sm3dlNativeGame::HostAudioStream::Options options;
      options.InputRate = Sm3dlNativeGame::NativeA32DspHle::NativeSampleRate;
      options.OutputRate = static_cast<uint32_t>(audioPlayer->GetSampleRate());
      Sm3dlNativeGame::SetHostAudioDefaultTargetFrames(audioPlayer->GetDesiredBuffered());
      if (const auto target = ReadAudioTargetFrames()) {
        audioPlayer->SetDesiredBuffered(*target);
        std::fprintf(stderr, "audio: target %d frames (config/audio_target_frames)\n", *target);
      }
      options.TargetFrames = audioPlayer->GetDesiredBuffered();
      options.DeviceFrames = audioPlayer->GetSampleLength();
      options.Thread = audioThread;
      options.Stretch = audioStretch;
      options.KeepAliveOnMenuPause = true;
      std::shared_ptr<Ship::AudioPlayer> player = audioPlayer;
      Sm3dlNativeGame::HostAudioStream::Sink sink;
      sink.Buffered = [player]() { return player->Buffered(); };
      sink.Play = [player](const int16_t *samples, size_t count) {
        player->Play(reinterpret_cast<const uint8_t *>(samples), count * sizeof(int16_t));
      };
      sink.Flush = [player]() { player->Flush(); };
      hostAudioStream = std::make_unique<Sm3dlNativeGame::HostAudioStream>(options, std::move(sink));
    }
    std::fprintf(stderr, "audio: host stream %s (thread=%d stretch=%d)\n",
                 hostAudioStream != nullptr ? "on" : "off", audioThread ? 1 : 0,
                 audioStretch ? 1 : 0);
  }
#if defined(__SWITCH__)
  std::fprintf(stderr, "audio: DSP %u Hz -> device %d Hz (%s), %d frames per device buffer\n",
               Sm3dlNativeGame::NativeA32DspHle::NativeSampleRate,
               audioPlayer != nullptr ? audioPlayer->GetSampleRate() : 0,
               hostAudioResampler.has_value() ? "game resampler" : "no conversion",
               audioPlayer != nullptr ? audioPlayer->GetSampleLength() : 0);
  {
    auto *sdlPlayer = dynamic_cast<Ship::SDLAudioPlayer *>(audioPlayer.get());
    if (sdlPlayer != nullptr && audioPlayer->IsInitialized() &&
        HasSwitchBootConfig("audio_dump")) {
      sdlPlayer->StartPcmCapture(titleHooks.Identity.SwitchLogPath("audio_dump.wav"),
                                 kSwitchAudioDumpSeconds);
    }
  }
#endif
#if defined(__SWITCH__)
  WriteSwitchBootStage("audio_runtime_initialized");
#endif
  Sm3dlNativeGame::SwitchLoadingScreen::Instance().SetStage("audio_runtime_initialized");
  phaseStart = FastClockNow();
  const bool native60At60Hz =
      !guestInterpolationEnabled && frameRateContract.PresentationRateHz >= 60U;
  auto &presentationScheduler = presentationSchedulerStorage.emplace(
      frameRateContract.SimulationRateHz,
      (frameRateContract.Mode ==
           Sm3dlNativeGame::GameplayTimingMode::Enhanced60 &&
       !native60At60Hz)
          ? Sm3dlNativeGame::NativeSimulationCatchUpPolicy::
                PreserveBoundedDebt
          : Sm3dlNativeGame::NativeSimulationCatchUpPolicy::DropExcess,
      native60At60Hz
          ? 1U
          : Sm3dlNativeGame::kMaximumGuestRefreshesPerPresentation);
  if (const char* watchRange = std::getenv("SM3DL_WATCH_GUEST_RANGE")) {
    unsigned long long start = 0, size = 0;
    const int parsed = std::sscanf(watchRange, "%llx:%llx", &start, &size);
    std::fprintf(stderr,
                 "SM3DL_WATCH_GUEST_RANGE raw='%s' parsed=%d start=0x%llX size=0x%llX\n",
                 watchRange, parsed, start, size);
    if (parsed == 2 && size != 0) {
      rawCopyWatchRanges.emplace_back(static_cast<uint32_t>(start),
                                      static_cast<uint32_t>(start + size));
      process.Memory().SetRangeWatch(rawCopyWatchRanges);
      watchReportRequested = true;
      std::fprintf(stderr, "SM3DL_WATCH_GUEST_RANGE active=%d ranges=%zu\n",
                   process.Memory().RangeWatchActive() ? 1 : 0,
                   process.Memory().WatchedRangeCount());
    }
  }
  // Keep the GPU loading screen animating before extdata/Mii prewarm joins.
  drawStartupLoadingFrame("audio_runtime_initialized");
  // Ensure background session save backup, layered RomFS setup, and Switch Mii
  // refresh finished before prewarming extdata/Mii caches, loading an initial
  // savestate, or dispatching guest code that accesses SaveJournal() / RomFS.
  if (!hostArgs.ThroughputBenchmark && hostArgs.FixedDeltaSeconds <= 0.0) {
    while (!romFsSetupDone.load(std::memory_order_acquire)) {
      drawStartupLoadingFrame("audio_runtime_initialized");
      std::this_thread::sleep_for(std::chrono::milliseconds(16));
    }
  }
  romFsSetupThread.Join();
  if (!romFsModError.empty()) {
    std::fprintf(stderr, "SM3DL_LAYERED_FS warning: %s\n", romFsModError.c_str());
  }
  if (romFsModResult.RomFs != nullptr) {
    std::fprintf(stderr,
                 "SM3DL_LAYERED_FS active_mods=%zu overrides=%zu additions=%zu "
                 "deletions=%zu patches=%zu fingerprint=0x%016llx\n",
                 romFsModResult.RomFs->ActiveModCount(),
                 romFsModResult.RomFs->OverriddenFileCount(),
                 romFsModResult.RomFs->AddedFileCount(),
                 romFsModResult.RomFs->DeletedFileCount(),
                 romFsModResult.RomFs->PatchedFileCount(),
                 static_cast<unsigned long long>(romFsModResult.RomFs->Fingerprint()));
  }
  if (!romFsModResult.ExeFsOverrideDirectories.empty()) {
    std::fprintf(stderr, "SM3DL_LAYERED_FS exefs_override_dirs=%zu\n",
                 romFsModResult.ExeFsOverrideDirectories.size());
  }
  hostServices.SetRomFsOverride(
      std::move(romFsModResult.RomFs),
      std::move(romFsModResult.ExeFsOverrideDirectories));
  saveBackupThread.Join();
#if defined(__SWITCH__)
  earlySwitchIoThread.Join();
  hostServices.PrewarmExtDataAndMiiSync(
      titleHooks.ShowMiiSettings && !throughputRepeatable);
#else
  hostServices.PrewarmExtDataAndMiiSync(
      titleHooks.ShowMiiSettings && !launch.Host.ThroughputBenchmark);
#endif
  if (!romFsModResult.BootWarmRanges.empty() && !manifest->RomFsImagePath.empty() &&
      launch.LoadStatePath.empty()) {
    std::vector<Sm3dlNativeGame::CtrRomFsWarmRange> warmRanges;
    warmRanges.reserve(romFsModResult.BootWarmRanges.size());
    for (const auto &r : romFsModResult.BootWarmRanges) {
      warmRanges.push_back(Sm3dlNativeGame::CtrRomFsWarmRange{r.AbsoluteOffset, r.Size});
    }
    hostServices.SetBootRomFsWarmDeferred(true);
    const auto warmSummary = hostServices.StartBootRomFsBackgroundWarm(
        manifest->RomFsImagePath, warmRanges, romFsModResult.BootWarmSyncPrefixBytes);
    std::fprintf(stderr,
                 "SM3DL_BOOT_ROMFS_WARM sync_ranges=%zu sync_mib=%.2f "
                 "async_ranges=%zu async_mib=%.2f\n",
                 warmSummary.SyncRanges,
                 static_cast<double>(warmSummary.SyncBytes) / (1024.0 * 1024.0),
                 warmSummary.AsyncRanges,
                 static_cast<double>(warmSummary.AsyncBytes) / (1024.0 * 1024.0));
  }
  if (!launch.LoadStatePath.empty()) {
#if defined(__SWITCH__)
    WriteSwitchBootStage("initial_savestate_loading");
#endif
    drawStartupLoadingFrame("initial_savestate_loading");
    Sm3dlNativeGame::NativeA32SavestateRuntimeState restoredRuntime;
    Sm3dlNativeGame::NativeA32SavestateIoResult ioResult;
    if (!Sm3dlNativeGame::LoadNativeA32State(
            launch.LoadStatePath, savestateCompatibility, restoredRuntime,
            process, hostServices, picaFrontend, submissionQueue, dspHle,
            &ioResult, &error)) {
      throw std::runtime_error("native savestate load failed: " + error);
    }
    ApplyLoadedSavestateSettings(restoredRuntime, launch.LoadStateWithSettings);
    if (restoredRuntime.HostSettingsAvailable)
      initialStateHostSettings = restoredRuntime.HostSettingsJson;
    const auto restoredGravity = hostServices.HidRuntimeProfile().LastAccelerometer;
    nativeControlPollingState.VirtualMotion.RestoreGravity(
        {static_cast<float>(restoredGravity[0]), static_cast<float>(restoredGravity[1]),
         static_cast<float>(restoredGravity[2])});
    nativeControlPollingState.PendingMouseDeltaX = 0;
    nativeControlPollingState.PendingMouseDeltaY = 0;
    nativeControlPollingState.PendingInputSeconds = 0.0;
    picaCompositionTracker.Reset();
    frameCount = restoredRuntime.FrameCount;
    rightEyeSkip.NoteStateRestored();
    widescreenFrustum.NoteStateRestored();
    if (const auto &cheats = StarboardCtr::GetTitleHooks().Cheats;
        restoredRuntime.TitleCheatsStateAvailable &&
        !restoredRuntime.TitleCheatsState.empty() &&
        cheats.NoteStateRestoredWithBlob != nullptr) {
      cheats.NoteStateRestoredWithBlob(restoredRuntime.TitleCheatsState.data(),
                                       restoredRuntime.TitleCheatsState.size());
    } else if (cheats.NoteStateRestored != nullptr) {
      cheats.NoteStateRestored();
    }
    UpdateTitleCheats(process.Memory());
    refreshTickRemainder = restoredRuntime.RefreshTickRemainder;
    nextVblankTick = restoredRuntime.NextVblankTick;
    processResult.Kind = static_cast<Sm3dlNativeGame::NativeA32ProcessRunKind>(
        restoredRuntime.ProcessRunKind);
    RestoreSavestateTiming(restoredRuntime);
    if (!api.ResetPicaState(&error)) {
      throw std::runtime_error(
          "native PICA reset before initial savestate restore failed: " +
          error);
    }
    if (titleRenderBackend != nullptr &&
        !titleRenderBackend->ResetTitleState(&error)) {
      throw std::runtime_error(
          "Starboard renderer reset before initial savestate restore failed: " +
          error);
    }
    RestoreSavestatePicaTextureCache(restoredRuntime);
    RestoreSavestatePicaColorTargets(restoredRuntime);
    RestoreSavestatePicaPresentationState(restoredRuntime);
    RestoreSavestatePicaVisualReplayState(restoredRuntime);
    if (titleProfile.BottomScreenAutoHideAfterBoot) {
      bottomScreenAutoHiddenAfterBoot = true;
      bottomScreenBootMenuOpened = true;
    }
    ++savestateStats.LoadCount;
    savestateStats.LoadBytes += ioResult.FileBytes;
    savestateStats.LoadSeconds += FastSecondsSince(phaseStart);
    savestateStats.ReadSeconds += ioResult.IoSeconds;
    savestateStats.DecodeSeconds += ioResult.DecodeSeconds;
    savestateStats.RestoreSeconds += ioResult.RestoreSeconds;
    std::cout << "sm3dl_native_game: loaded initial state at frame "
              << frameCount << " from " << launch.LoadStatePath.string()
              << '\n';
#if defined(__SWITCH__)
    // An initial --load-state resumes directly into 3D gameplay; drop boot
    // FastLoad immediately so the first restored frame runs at full GPU clock.
    Sm3dlNativeGame::EndSwitchBootFastLoad();
#endif
  } else {
#if defined(__SWITCH__)
    WriteSwitchBootStage("initial_guest_dispatch");
#endif
    if (!hostArgs.ThroughputBenchmark && hostArgs.FixedDeltaSeconds <= 0.0) {
      drawStartupLoadingFrame("initial_guest_dispatch", "Initialising game engine");
      const auto waitStart = std::chrono::steady_clock::now();
      for (;;) {
        // Keep slices at ~16 ms so the ImGui loading spinner animates smoothly
        // at 60 Hz while the guest finishes startup initialization.
        const auto sliceDeadline =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(16);
        processResult = RunUntilGuestWait(process, launch.WholeAotBlockBudget,
                                          nullptr, &sliceDeadline);
        if (processResult.Kind != Sm3dlNativeGame::NativeA32ProcessRunKind::Yielded ||
            process.OnlyBackgroundThreadsReady()) {
          break;
        }
        const double waitSeconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - waitStart).count();
        const float subFraction =
            0.80F + 0.075F * static_cast<float>(1.0 - std::exp(-waitSeconds / 2.5));
        char detailText[64];
        std::snprintf(detailText, sizeof(detailText), "Initialising game engine (%.1f s)",
                      waitSeconds);
        drawStartupLoadingFrame(nullptr, detailText, subFraction);
      }
    } else {
      processResult =
          RunUntilGuestWait(process, launch.WholeAotBlockBudget);
    }
#if defined(__SWITCH__)
    WriteSwitchBootStage("initial_guest_wait");
#endif
    phaseTiming.GuestSeconds += FastSecondsSince(phaseStart);
    RequireRunnableGuest(processResult);
  }
  // Cold boot keeps ApmCpuBoostMode_FastLoad active past initial_guest_wait
  // through the heavy initial RomFS/Yaz0 decompression until preparation_done
  // in RunFrame() releases it right before steady gameplay.
  timing = WindowDemoTimingState{};  // its default members read the clock here
  presentationPacingPolicy =
      Fast::Sm3dl::ResolvePresentationPacingPolicy(EffectiveFrameRateMode());
  frameCompositionPolicy =
      ResolveFrameCompositionPolicy(presentationPacingPolicy);
  visualSampleCadence.Configure(
      frameCompositionPolicy.FixedMultiplier()
          ? frameCompositionPolicy.FixedSampleMultiplier
          : 0U);
  auto &realtimePacer = realtimePacerStorage.emplace(
      hostArgs.FrameLimit == 0U && !hostArgs.ThroughputBenchmark,
      presentationPacingPolicy.TargetRateHz);
  realtimePacer.Configure(presentationPacingPolicy.Enabled &&
                              !hostArgs.ThroughputBenchmark,
                          presentationPacingPolicy.TargetRateHz);
#if defined(__SWITCH__)
  // No busy-wait tail on the render thread by default (config/thread_layout:
  // pacer_spin_us=N, or the legacy layout's 500 us, for A/B).
  realtimePacer.SetMaximumSpin(std::chrono::microseconds(
      Sm3dlNativeGame::ActiveSwitchThreadLayout().PacerSpinMicroseconds));
  // config/frame_spikes (or config/gpu_timing): logs/spikes.txt, one line per
  // frame that lost its vsync, and the missed_* summary in perf.txt.
#if defined(__SWITCH__)
  // config/audio_deferred: absent = on, "0" = DSP frames before the guest
  // refresh as before (A/B).
  {
    std::ifstream audioDeferredFile = OpenSwitchBootConfig("audio_deferred");
    const bool present = audioDeferredFile.good();
    std::string text;
    if (present) std::getline(audioDeferredFile, text);
    deferDspAudio = !present || Sm3dlNativeGame::ParseOffloadSwitch(text);
    // B57: a --throughput-benchmark run delivers each refresh's DSP frames at that refresh. Deferred, the frames of
    // the first of a pass's two refreshes were delivered (running the guest's sound thread) before the second one
    // when the render stream's frame slots happened to be full, which depends on host timing (window_frame.cpp,
    // after RunGuestRefresh). config/throughput_timing with "1" keeps the deferral as configured.
    if (throughputRepeatable) deferDspAudio = false;
  }
#endif
  // config/pacer_vsync: the pacer follows the display's real vsync (phase
  // and period measured from viGetDisplayVsyncEvent, or the window acquire
  // fallback) instead of the CPU's 60.000 Hz clock, preventing drift from
  // filling the 3-image swapchain FIFO. On by default on Switch (-3.00 ms
  // pre-vsync offset); write "0" or "off" to config/pacer_vsync to disable
  // for A/B, or a number in [-8.0, 16.0] (e.g. "-1.0") to tune the offset in
  // milliseconds.
  {
    frameSpikesEnabled =
        OpenSwitchBootConfig("frame_spikes").good() ||
        OpenSwitchBootConfig("gpu_timing").good();
    const bool allowVsyncPacer =
        !hostArgs.ThroughputBenchmark && hostArgs.FixedDeltaSeconds <= 0.0;
    if (allowVsyncPacer) {
      std::ifstream pacerVsyncFile = OpenSwitchBootConfig("pacer_vsync");
      const bool present = pacerVsyncFile.good();
      std::string text;
      if (present) std::getline(pacerVsyncFile, text);
      pacerVsyncConfigured =
          Sm3dlNativeGame::ParsePacerVsyncConfig(present, text, &pacerVsyncOffsetMs);
    } else {
      pacerVsyncConfigured = false;
    }
    bool vsyncStarted = false;
    if (frameSpikesEnabled || pacerVsyncConfigured) {
      vsyncStarted = vsyncClock.Start();
      // tour19 (rc 0x1272): no display event -> the window acquire's
      // returns (sm3dl_vsync_clock.h). Valid after ~30 blocked acquires;
      // until then the pacer keeps the CPU clock.
      if (!vsyncStarted && vsyncClock.StartAcquireFallback()) {
        Sm3dlNativeGame::gAcquireVsyncClock.store(&vsyncClock,
                                                   std::memory_order_release);
        if (Fast::Deko3dRendererSelected()) {
          Fast::Deko3d::SetGpuAcquireVsyncCallback(
              [](int64_t vsyncSteadyNs, double waitMs) noexcept {
                if (auto *clock = Sm3dlNativeGame::gAcquireVsyncClock.load(
                        std::memory_order_acquire);
                    clock != nullptr) {
                  clock->ObserveAcquire(vsyncSteadyNs, waitMs);
                }
              });
        }
        vsyncStarted = true;
      }
    }
    if (pacerVsyncConfigured && vsyncStarted) {
      realtimePacer.SetVsyncAnchor(
          [](const void *user, Sm3dlNativeGame::VsyncClockSnapshot *snapshot) {
            *snapshot =
                static_cast<const Sm3dlNativeGame::SwitchVsyncClock *>(user)->Read();
            return snapshot->Valid;
          },
          &vsyncClock,
          std::chrono::nanoseconds(
              static_cast<int64_t>(pacerVsyncOffsetMs * 1.0e6)));
    }
    if (frameSpikesEnabled) {
      bool guestSpikeProfile = true;
      if (std::ifstream profIn = OpenSwitchBootConfig("guest_spike_profile"); profIn) {
        std::string word;
        profIn >> word;
        guestSpikeProfile = word != "0" && word != "off" && word != "false";
      }
      process.SetGuestSpikeProfileEnabled(guestSpikeProfile);
      spikeWriter.emplace(titleHooks.Identity.SwitchLogPath("spikes.txt"), 256U, 1000U, 8ULL << 20U);
      char header[256];
      std::snprintf(header, sizeof(header),
                    "session_start vsync_clock=%d vsync_source=%s vsync_rc=0x%X "
                    "vsync_rc_module=%u vsync_rc_desc=%u vsync_stage=%u "
                    "pacer_vsync=%d offset_ms=%.2f\n",
                    vsyncStarted ? 1 : 0,
                    vsyncClock.Source() ==
                            Sm3dlNativeGame::VsyncClockSource::DisplayEvent
                        ? "event"
                    : vsyncClock.Source() ==
                            Sm3dlNativeGame::VsyncClockSource::Acquire
                        ? "acquire"
                        : "none",
                    vsyncClock.StartResult(), vsyncClock.StartResult() & 0x1FFU,
                    (vsyncClock.StartResult() >> 9U) & 0x1FFFU,
                    vsyncClock.StartStage(),
                    pacerVsyncConfigured && vsyncStarted ? 1 : 0,
                    pacerVsyncOffsetMs);
      (void)spikeWriter->Push(header);
    }
    std::fprintf(stderr,
                 "SM3DL_FRAME_SPIKES enabled=%d vsync_clock=%d rc=0x%X "
                 "stage=%u source=%u pacer_vsync=%d offset_ms=%.2f\n",
                 frameSpikesEnabled ? 1 : 0, vsyncStarted ? 1 : 0,
                 vsyncClock.StartResult(), vsyncClock.StartStage(),
                 static_cast<unsigned>(vsyncClock.Source()),
                 pacerVsyncConfigured && vsyncStarted ? 1 : 0, pacerVsyncOffsetMs);
  }
#endif
  visualInterpolationEnabled =
      Sm3dlNativeGame::ShouldUseNativeVisualInterpolation(
          frameRateContract,
          frameCompositionPolicy.InterpolationEnabled());
  // The two values above belong to the renderer. The guest detects policy
  // changes against its own copies.
  guestCompositionPolicy = frameCompositionPolicy;
  guestInterpolationEnabled = visualInterpolationEnabled;
  lastPresentationTime = std::chrono::steady_clock::now();
  picaPresentationScheduler.SetTimingEnabled(launch.ExtendedDiagnostics);
  api.SetPicaPhysicalMemoryAccess(
      [&](uint32_t address, std::span<uint8_t> bytes) {
        RequireStoppedGuest();
        return picaMemoryView.Read(address, bytes);
      },
      [&](std::span<const Fast::Renderer3ds::PicaPhysicalMemoryWrite> writes) {
        RequireStoppedGuest();
        // The writeback is the renderer writing the copy itself, not a guest or
        // service access; keep it out of the guest-access counters. Scope, not
        // a pair of calls: an early return must not leave the watch suppressed.
        {
        const Sm3dlNativeGame::NativeA32Memory::RangeWatchSuppression suppressed(
            process.Memory());
        for (const auto& write : writes) {
          if (!picaMemoryView.ForEachGuestAlias(write.Address, write.Bytes.size(),
              [&](uint32_t address, size_t size) { return process.Memory().IsWritable(address, size); }))
            return false;
        }
        for (const auto& write : writes) {
          if (!picaMemoryView.ForEachGuestAlias(write.Address, write.Bytes.size(),
              [&](uint32_t address, size_t) { return process.Memory().WriteBytes(address, write.Bytes); }))
            return false;
        }
        }
        return true;
      },
      [&](std::span<const Fast::Renderer3ds::PicaRawCopySpan> spans,
          Fast::Renderer3ds::PicaRenderBackend::PhysicalMemoryRead reader) {
        RequireStoppedGuest();
        std::vector<std::pair<uint32_t, size_t>> ranges;
        for (const auto& span : spans) {
          if (!picaMemoryView.ForEachGuestAlias(span.DestinationAddress, span.ByteCount,
              [&](uint32_t address, size_t size) { ranges.emplace_back(address, size); return true; }))
            return false;
        }
        return process.Memory().DeferWrites(ranges,
            [&, reader = std::move(reader)](uint32_t address, std::span<uint8_t> bytes) {
              const auto physical = picaMemoryView.TranslateGuest(address, bytes.size());
              if (!physical) return false;
              // The bytes live in a renderer-owned GPU copy: a guest read
              // reaches it after every renderer command before it.
              if (renderStream.InCommand() ||
                  renderStream.CurrentMode() ==
                      Sm3dlNativeGame::NativeRenderCommandStream::Mode::Inline) {
                return reader(*physical, bytes);
              }
              bool read = false;
              renderStream.Run([&] { read = reader(*physical, bytes); });
              return read;
            });
      },
      [&](uint64_t) {
        RequireStoppedGuest();
        if (!hostServices.SignalPicaInterrupt(process.Memory(), Sm3dlNativeGame::Sm3dlPicaInterruptId::Ppf)) return false;
        ++picaStats.CompletedPpfCount;
        ++picaStats.RecordedCompletionCount;
        return true;
      },
      [&]() {
        RequireStoppedGuest();
        return process.Memory().MaterializeDeferredWrites();
      });
  physicalMemoryAccessLifetime.emplace(api);
  rendererTiming = &phaseTiming;
  // Declared after every renderer-owned local the commands reference: leaving
  // the loop (normally or by exception) stops the worker before they die.
  renderStreamStop.emplace(renderStream);

  benchmark = NativeA32BenchmarkWindow{};  // its default members read the clock here
  pacingTrace = std::getenv("SM3DL_PACING_TRACE");
  measurePacing = pacingTrace && std::string_view(pacingTrace) == "1";
  benchmarkFrameTimes = (hostArgs.ThroughputBenchmark || measurePacing)
      ? std::make_unique<Fast::Renderer::FrameTimeDistribution>() : nullptr;
  lastCompletedFrameTime = std::chrono::steady_clock::now();
  cpuProbeEnvironment = std::getenv("SM3DL_PROFILE_CPU_LEDGER");
  cpuProbeRequested = CpuProbe::BuildEnabled && cpuProbeEnvironment &&
      std::string_view(cpuProbeEnvironment) == "1";

  parallelPresentationEnvironment =
      std::getenv("SM3DL_PARALLEL_PRESENTATION");
  // Harnesses override the launch choice: "0" serial, "1" parallel.
  parallelPresentation =
      parallelPresentationEnvironment != nullptr &&
              (std::string_view(parallelPresentationEnvironment) == "0" ||
               std::string_view(parallelPresentationEnvironment) == "1")
          ? std::string_view(parallelPresentationEnvironment) == "1"
          : launch.ParallelPresentation;
  // An OpenGL context is current only on the thread that created it; the
  // worker would issue GL calls without one (glCreateShader returns 0 and
  // glGetString null, as first seen on the Switch homebrew).
  // The Switch can opt back in: the GL context then moves to the worker.
  bool openGlWorker = false;
  if (hostArgs.Renderer == "opengl") {
#if defined(__SWITCH__)
    // On by default since it moved ~10 ms of GL work off the game thread on
    // the console; config/serial_presentation turns it off.
    openGlWorker = parallelPresentation &&
        !HasSwitchBootConfig("serial_presentation");
#endif
    parallelPresentation = openGlWorker;
  }
  fast3dGui = dynamic_cast<Fast::Fast3dGui*>(gui.get());
  if (parallelPresentation) {
    // Renderer timings accumulate apart and merge once the stream drains.
    rendererTiming = &workerPhaseTiming;
    renderStream.SetMode(
        Sm3dlNativeGame::NativeRenderCommandStream::Mode::Worker);
    // deko3d (config/renderer): no GL context to move; its objects are not
    // bound to a thread.
    if (openGlWorker && !Fast::Deko3dRendererSelected()) {
      // Release the context here and make it current on the render worker,
      // which from now on issues every renderer command.
      SDL_Window* glWindow = SDL_GL_GetCurrentWindow();
      SDL_GLContext glContext = SDL_GL_GetCurrentContext();
#if defined(__SWITCH__)
      const std::string glThreadLogPath = titleHooks.Identity.SwitchLogPath("glthread.txt");
      std::ofstream glTrace(glThreadLogPath, std::ios::trunc);
      glTrace << "main thread=" << threadGetCurHandle() << " sdl_window=" << glWindow
              << " sdl_ctx=" << glContext << " egl_ctx=" << eglGetCurrentContext()
              << " egl_draw=" << eglGetCurrentSurface(EGL_DRAW)
              << " gl_version=" << (glGetString(GL_VERSION) != nullptr) << '\n';
#endif
      const int releaseResult = SDL_GL_MakeCurrent(glWindow, nullptr);
#if defined(__SWITCH__)
      glTrace << "release=" << releaseResult << " err=" << SDL_GetError()
              << " egl_ctx_after=" << eglGetCurrentContext() << " egl_error=" << eglGetError() << '\n';
      glTrace.flush();
#else
      (void)releaseResult;
#endif
      // Run() executes on the calling thread once the queue drains; only
      // Submit() reaches the worker. Drain() then waits for it (and rethrows).
      renderStream.Submit([glWindow, glContext] {
        const int result = SDL_GL_MakeCurrent(glWindow, glContext);
#if defined(__SWITCH__)
        std::ofstream trace(
            StarboardCtr::GetTitleHooks().Identity.SwitchLogPath("glthread.txt"),
            std::ios::app);
        trace << "worker thread=" << threadGetCurHandle() << " make_current=" << result
              << " err=" << SDL_GetError() << " egl_error=" << eglGetError()
              << " egl_ctx=" << eglGetCurrentContext() << " sdl_ctx=" << SDL_GL_GetCurrentContext()
              << " gl_version=" << (glGetString(GL_VERSION) != nullptr ? reinterpret_cast<const char*>(glGetString(GL_VERSION)) : "(null)")
              << '\n';
#endif
        if (result != 0) {
          throw std::runtime_error(std::string("render worker GL context: ") + SDL_GetError());
        }
#if defined(__SWITCH__)
        // config/gl_thread: Mesa's GL thread behind this worker (A/B).
        Fast::StartSwitchMesaGlThread();
#endif
      });
      renderStream.Drain();
    }
#if defined(__SWITCH__)
    // config/frames_in_flight=2 is ignored: on the console (fps60fix.nro,
    // tour3b) it froze at the first warp with the game and render threads
    // inside malloc (heap corrupted: state shared by the two threads assumes
    // the guest at most one frame ahead of the renderer). The stream supports
    // it (SetMaxFramesInFlight, tested); the session does not yet.
    {
      if (HasSwitchBootConfig("frames_in_flight")) {
        std::fprintf(stderr, "SM3DL frames_in_flight ignored (1 frame in flight)\n");
      }
      renderStream.SetMaxFramesInFlight(1U);
    }
#endif
    // config/early_frame_slot: present = on, content "0" = off (A/B).
    // Default off for both 30 Hz interpolated and native 60 Hz titles: with
    // MaxFramesInFlight=1 the game thread already overlaps frame K+1 with
    // frame K's render/GPU work, while keeping early_frame_slot off eliminates
    // a full extra frame (~12-16 ms) of input latency and enables Stage 2
    // cross-boundary InputFrameDelay.
    {
      earlyFrameSlot = false;
      std::ifstream earlySlotFile =
#if defined(__SWITCH__)
          OpenSwitchBootConfig("early_frame_slot");
#else
          std::ifstream("config/early_frame_slot");
#endif
      if (earlySlotFile.is_open()) {
        std::string value;
        std::getline(earlySlotFile, value);
        earlyFrameSlot = value.empty() || value[0] != '0';
      }
      std::fprintf(stderr, "SM3DL early_frame_slot=%d\n",
                   earlyFrameSlot ? 1 : 0);
    }
    // config/step_preprepare: Async Core-1 Resolve + Prepare + Sample(0.5) is
    // enabled by default on Switch real-time runs; content "0" disables it,
    // "1" forces Stage-1-only, "2" forces Stage-1 + Stage-2 Sample. Desktop
    // keeps default off unless SM3DL_STEP_PREPREPARE=1/2.
    {
      bool stage2Requested = false;
#if defined(__SWITCH__)
      stepPrePrepareEnabled =
          !launch.Host.ThroughputBenchmark && hostArgs.FixedDeltaSeconds <= 0.0;
      stage2Requested = stepPrePrepareEnabled;
      std::ifstream prePrepFile = OpenSwitchBootConfig("step_preprepare");
      if (prePrepFile.is_open()) {
        std::string value;
        std::getline(prePrepFile, value);
        if (!value.empty() && value[0] == '0') {
          stepPrePrepareEnabled = false;
          stage2Requested = false;
        } else if (!value.empty() && value[0] == '2') {
          stepPrePrepareEnabled = true;
          stage2Requested = true;
        } else if (!value.empty() && value[0] == '1') {
          stepPrePrepareEnabled = true;
          stage2Requested = false;
        }
      }
#else
      stepPrePrepareEnabled = false;
      if (const char* env = std::getenv("SM3DL_STEP_PREPREPARE")) {
        if (env[0] == '1') {
          stepPrePrepareEnabled = true;
        } else if (env[0] == '2') {
          stepPrePrepareEnabled = true;
          stage2Requested = true;
        }
      }
#endif
      prePreparePolicy.SetStage2SampleEnabled(stage2Requested);
      if (stepPrePrepareEnabled &&
          renderStream.CurrentMode() ==
              Sm3dlNativeGame::NativeRenderCommandStream::Mode::Worker) {
        StartAsyncPrePrepareWorker();
      }
      std::fprintf(stderr, "SM3DL step_preprepare=%d stage2=%d async=%d\n",
                   stepPrePrepareEnabled ? 1 : 0, stage2Requested ? 1 : 0,
                   asyncPrePrepareThread.joinable() ? 1 : 0);
    }
    // The ImGui overlay (and the display composition it triggers) renders
    // in renderer order, from a copy of each frame's draw data.
    if (fast3dGui != nullptr) {
      fast3dGui->SetRendererRouting(
          {[&](std::function<void()> work) { renderStream.Run(std::move(work)); },
           [&](std::function<void()> work) {
             renderStream.Submit(std::move(work));
           }});
    }
  }
  // The routing refers to this loop's stream: removed on every exit.
  guiRendererRoutingReset.emplace(parallelPresentation ? fast3dGui : nullptr);
  // Deferred PICA planning: the guest thread queues each drained draw as a
  // placeholder and its plan is built by a background worker or, at the
  // latest, by the render command that executes it. Only with the render
  // worker (the serial loop keeps the original order of work).
  // Switch: on by default; config/serial_pica turns it off for A/B, and
  // config/pica_plan_render_thread builds on the render thread without the
  // extra worker. Desktop: SM3DL_DEFERRED_PICA_PLAN=1 (worker) or =render.
  {
    bool deferredPicaPlans = false;
    bool picaPlanWorker = true;
#if defined(__SWITCH__)
    deferredPicaPlans = !HasSwitchBootConfig("serial_pica");
    picaPlanWorker = !HasSwitchBootConfig("pica_plan_render_thread");
#else
    const char* deferredPicaPlanEnvironment =
        std::getenv("SM3DL_DEFERRED_PICA_PLAN");
    if (deferredPicaPlanEnvironment != nullptr) {
      const std::string_view value(deferredPicaPlanEnvironment);
      deferredPicaPlans = value == "1" || value == "render";
      picaPlanWorker = value == "1";
    }
#endif
    // Texture decode moved off the render thread (the hitches entering a new
    // area). The OpenGL and deko3d backends take the decoded mips. Switch:
    // config/no_texture_predecode turns it off.
    bool predecodeTextures =
        std::string_view(apiPointer->GetName()) == "OpenGL" ||
        std::string_view(apiPointer->GetName()) == "deko3d";
#ifdef __SWITCH__
    predecodeTextures = predecodeTextures &&
        !HasSwitchBootConfig("no_texture_predecode");
#endif
    picaPlanBuilder.SetPredecodeTextures(predecodeTextures);
    picaPlanBuilder.SetComputeStrictIdentities(
        guestInterpolationEnabled && !titleHooks.Native60Hz);
    picaPlanBuilder.Configure(deferredPicaPlans && parallelPresentation,
                              picaPlanWorker);
  }

  // Paced interpolation (config/fps60; sm3dl_native_interpolation_pacing.h)
  // and the native replay. Switch: config/interp_pacing ("0": every
  // in-between frame drawn, as before), config/interp_scale (e.g. "1.5":
  // in-between frames that do not fit at full resolution are drawn at that
  // scale), config/interp_scale_mode ("always": every in-between frame
  // reduced), config/native_replay ("1": replay the native namespace even on
  // a backend that never reads it), config/fps60_mode (presentation
  // cadence). Desktop: SM3DL_INTERP_PACING, SM3DL_INTERP_SCALE,
  // SM3DL_INTERP_SCALE_MODE, SM3DL_NATIVE_REPLAY, SM3DL_FPS60_MODE.
  {
    const auto readText = [](const char* file, const char* environment)
        -> std::optional<std::string> {
#if defined(__SWITCH__)
      (void)environment;
      std::ifstream input = OpenSwitchBootConfig(file);
      if (!input) return std::nullopt;
      std::string text;
      std::getline(input, text);
      return text;
#else
      (void)file;
      const char* value = std::getenv(environment);
      return value != nullptr ? std::optional<std::string>(value) : std::nullopt;
#endif
    };
    const auto trimmed = [](std::string text) {
      while (!text.empty() && (text.back() == '\r' || text.back() == '\n' ||
                               text.back() == ' ' || text.back() == '\t'))
        text.pop_back();
      return text;
    };
    auto& options = interpolationPacingOptions;
    if (const auto text = readText("interp_pacing", "SM3DL_INTERP_PACING"))
      options.KeepGameSpeed = trimmed(*text) != "0";
    // Half-step presents (sm3dl_native_half_step.h): config/fps60_half_step
    // (any content but "0"), SM3DL_FPS60_HALF_STEP. Only with frame
    // interpolation. Its in-between pictures are the point of the mode, so
    // none is dropped to keep the game's speed (as config/interp_pacing=0).
    {
      bool halfStepRequested = false;
      if (const auto text = readText("fps60_half_step", "SM3DL_FPS60_HALF_STEP"))
        halfStepRequested = trimmed(*text) != "0";
      // Pair presents (config/fps60_pair, SM3DL_FPS60_PAIR; "0" turns
      // them off): on with frame interpolation. With them a step needs no
      // pause, so half-step presents stay off unless pairs are off.
      bool pairRequested = true;
      if (const auto text = readText("fps60_pair", "SM3DL_FPS60_PAIR"))
        pairRequested = trimmed(*text) != "0";
      fps60PairPresents = pairRequested && guestInterpolationEnabled;
      std::fprintf(stderr, "SM3DL_FPS60_PAIR enabled=%d\n", fps60PairPresents ? 1 : 0);
      const bool halfStepEnabled =
          halfStepRequested && guestInterpolationEnabled && !fps60PairPresents;
      halfStepPresents.SetEnabled(halfStepEnabled);
      if (halfStepEnabled) options.KeepGameSpeed = false;
      std::fprintf(stderr, "SM3DL_FPS60_HALF_STEP enabled=%d requested=%d\n",
                   halfStepEnabled ? 1 : 0, halfStepRequested ? 1 : 0);
    }
    if (const auto text = readText("interp_scale", "SM3DL_INTERP_SCALE"))
      options.ReducedScaleText = trimmed(*text);
    if (const auto text = readText("interp_margin_ms", "SM3DL_INTERP_MARGIN_MS"))
      options.MarginText = trimmed(*text);
    if (const auto text =
            readText("interp_scale_mode", "SM3DL_INTERP_SCALE_MODE"))
      options.ReducedAlways = trimmed(*text) == "always";
    if (const auto text = readText("native_replay", "SM3DL_NATIVE_REPLAY"))
      options.ForceNativeReplay = trimmed(*text) == "1";
    // Initialize skipNativeReplay before the guest loop begins so backends
    // that never observe native-namespace readbacks (deko3d) do not allocate
    // dead ns 1 render targets or stall Core 0 on boot-time TextureCopies
    // before the first Present() runs EnsureInterpolationPacing().
    if (apiPointer != nullptr) {
      skipNativeReplay =
          !options.ForceNativeReplay &&
          !apiPointer->PicaNativeNamespaceObservable();
      if (hostServicesStorage.has_value()) {
        hostServicesStorage->SetHoldPicaAsyncOnTextureCopy(!skipNativeReplay);
      }
    }
    // Draws that exist in only one of two guest frames (culling/LOD while
    // the camera turns fast; sm3dl_native_pica_visual_frame.h): the step
    // frame shows the previous guest frame itself (config/interp_exact_step)
    // and the in-between frame moves unpartnered draws with the measured
    // camera (config/interp_carry_unmatched). Both on; "0" restores the old
    // sample (A/B of the flicker at 60 FPS). Desktop:
    // SM3DL_INTERP_EXACT_STEP, SM3DL_INTERP_CARRY_UNMATCHED.
    {
      Sm3dlNativeGame::Sm3dlPicaVisualTransitionOptions transitionOptions;
      transitionOptions.ExactStep = true;
      transitionOptions.CarryUnmatched = true;
      if (const auto text = readText("interp_exact_step", "SM3DL_INTERP_EXACT_STEP"))
        transitionOptions.ExactStep = trimmed(*text) != "0";
      if (const auto text =
              readText("interp_carry_unmatched", "SM3DL_INTERP_CARRY_UNMATCHED"))
        transitionOptions.CarryUnmatched = trimmed(*text) != "0";
      preparedVisualTransition.SetOptions(transitionOptions);
      asyncPreparedTransition.SetOptions(transitionOptions);
    }
    // config/dynamic_resolution (SM3DL_DYNAMIC_RESOLUTION): "0"/"off" disables;
    // any other present value enables with optional lowest scale
    // (sm3dl_native_dynamic_resolution.h). Default on for Switch titles (both
    // native 60 Hz and 30->60 Hz interpolated) so heavy docked GPU peaks stay
    // locked under 16.7 ms while light scenes remain at full native MaxScale.
    if (const auto text =
            readText("dynamic_resolution", "SM3DL_DYNAMIC_RESOLUTION")) {
      const std::string value = trimmed(*text);
      if (value == "0" || value == "off" || value == "false") {
        options.DynamicResolution = false;
      } else {
        options.DynamicResolution = true;
        options.DynamicResolutionText = value;
      }
    } else {
#if defined(__SWITCH__)
      options.DynamicResolution = true;
#else
      options.DynamicResolution = StarboardCtr::GetTitleHooks().Native60Hz;
#endif
    }
    // config/fps60_mode: legacy (default), adaptive, strict60 (A/B of the
    // presentation cadence, sm3dl_native_cadence_governor.h). Without it,
    // config/interp_pacing=0 keeps its meaning (every in-between frame
    // drawn): strict60.
    if (const auto text = readText("fps60_mode", "SM3DL_FPS60_MODE")) {
      options.Fps60Mode = Sm3dlNativeGame::ParseFps60Mode(trimmed(*text));
    } else if (!options.KeepGameSpeed) {
      options.Fps60Mode.Mode = Sm3dlNativeGame::Fps60Mode::Strict60;
    }
  }

#if defined(__SWITCH__)
  earlySwitchIoThread.Join();
  WriteSwitchBootStage("runtime_loop");
#endif
}

void NativeA32WindowSession::UpdateScenePresentation() {
  auto &window = *windowPointer;
  uint32_t sceneWidth = std::max<uint32_t>(1, window.GetWidth());
  const uint32_t sceneHeight = std::max<uint32_t>(1, window.GetHeight());
  // The Vulkan scene target takes the window's shape. The OpenGL one keeps
  // the native 5:3 (letterboxed) unless its widescreen option widens it by
  // GlWidescreenFactor, so the frustum must widen by exactly that much. The
  // deko3d targets follow the GL rule (gfx_deko3d_pica_targets.cpp).
  if (apiPointer != nullptr &&
      (std::string_view(apiPointer->GetName()) == "OpenGL" ||
       std::string_view(apiPointer->GetName()) == "deko3d")) {
    const float factor = Fast::Sm3dl::GlWidescreenEnabled()
                             ? Fast::Sm3dl::GlWidescreenFactor(sceneWidth, sceneHeight)
                             : 1.0F;
    sceneWidth = std::max<uint32_t>(
        1U, static_cast<uint32_t>(std::lround(
                static_cast<float>(sceneHeight) *
                Fast::Sm3dl::kNativeTopScreenAspect * factor)));
  }
  widescreenProjection.Projection.Presentation =
      Fast::Sm3dl::ResolveScenePresentationPolicy(sceneWidth, sceneHeight);
  const auto graphics = Fast::Sm3dl::GraphicsSettingsRuntime::Instance().Snapshot();
  widescreenProjection.Projection.FovMultiplier = graphics.FovMultiplier;
}

bool NativeA32WindowSession::WidescreenMenuCornersActive() {
  return false;
}

Fast::Sm3dl::FrameRateMode NativeA32WindowSession::EffectiveFrameRateMode() const {
  return launchFrameRateMode.has_value()
             ? *launchFrameRateMode
             : Fast::Sm3dl::GraphicsSettingsRuntime::Instance()
                   .Snapshot()
                   .FrameRate;
}

Fast::Renderer3ds::PicaFrameCompositionPolicy NativeA32WindowSession::ResolveFrameCompositionPolicy(const Fast::Sm3dl::PresentationPacingPolicy& pacing) {
  auto policy = pacing.Composition;
  policy.NativeRateHz = frameRateContract.SimulationRateHz;
  if (!frameRateContract.VisualInterpolationAllowed) {
    policy.Interpolation =
        Fast::Sm3dl::NativeVisualInterpolationMode::Disabled;
    policy.FixedSampleMultiplier = 1U;
  }
  return policy;
}

} // namespace Sm3dlA32Window
