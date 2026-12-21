#include "fast/Fast3dWindow.h"
#include "fast/backends/gfx_rendering_api.h"
#include "sm3dl_demo_host_context.h"
#include "sm3dl_demo_host_screenshot.h"
#include "sm3dl_demo_host_window_timing.h"
#include "sm3dl_native_a32_dsp_hle.h"
#include "sm3dl_native_control_config.h"
#include "ship/Context.h"
#include "ship/audio/Audio.h"
#include "ship/window/gui/Gui.h"
#include "sm3dl/audio_service_adapter.h"
#include "sm3dl/filesystem_service_adapter.h"
#include "sm3dl/input_service_adapter.h"
#include "sm3dl/runtime_session.h"
#include "sm3dl_audio_player_backend.h"
#include "sm3dl_forge_content_filesystem.h"
#include "sm3dl_input_backend.h"
#include "sm3dl_pica_host.h"
#include "sm3dl_pica_renderer.h"
#include "sm3dl_runtime_layout.h"
#include "starboard_title_identity.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>

namespace {

constexpr std::uint64_t kSimulationStepNanoseconds = 16'666'667ULL;

struct ModuleHostArguments {
  std::filesystem::path ExecutablePath;
  std::filesystem::path DataRoot;
  std::filesystem::path ActiveTitleState;
  std::filesystem::path TitleDirectory;
  std::filesystem::path ModulePath;
  std::filesystem::path CacheDirectory;
  std::filesystem::path ContentIndexPath;
  std::filesystem::path ControlConfigPath;
  std::filesystem::path ConfigurationPath;
  Args Host;
};

class ContextGuard final {
public:
  ~ContextGuard() {
    if (mInitialized) {
      DestroyContextForDemo();
    }
  }

  void Initialize(const Args &args) {
    InitContextForDemo(args);
    mInitialized = true;
  }

private:
  bool mInitialized = false;
};

void PrintUsage() {
  std::cerr
      << "usage: Sm3dl [--title <prepared-title-directory>] "
         "[--active-title <active-title.json>] [--data-root <directory>] "
         "[--module <game.tam> --content <content.tap>] "
         "[--cache <directory>] [--resource-root <directory>] "
         "[--config <path>] [--renderer nri|vulkan|opengl] [--width <pixels>] "
         "[--height <pixels>] [--frames <count>] [--max-seconds <seconds>] "
         "[--controls <path>] [--screenshot <path>]\n";
}

template <typename Value>
bool ParseUnsigned(std::string_view text, Value *value) {
  static_assert(std::is_unsigned_v<Value>);
  if (value == nullptr || text.empty()) {
    return false;
  }
  Value parsed = 0;
  const auto result =
      std::from_chars(text.data(), text.data() + text.size(), parsed);
  if (result.ec != std::errc{} || result.ptr != text.data() + text.size()) {
    return false;
  }
  *value = parsed;
  return true;
}

bool ParsePositiveDouble(std::string_view text, double *value) {
  if (value == nullptr || text.empty()) {
    return false;
  }
  try {
    std::size_t consumed = 0U;
    const double parsed = std::stod(std::string(text), &consumed);
    if (consumed != text.size() || !(parsed > 0.0)) {
      return false;
    }
    *value = parsed;
    return true;
  } catch (...) {
    return false;
  }
}

bool ParseArguments(int argc, char **argv, ModuleHostArguments *arguments) {
  if (arguments == nullptr) {
    return false;
  }
  if (argc < 1 || argv == nullptr || argv[0] == nullptr) {
    return false;
  }
  arguments->ExecutablePath = argv[0];
  // Default window title (UTF-8).
  arguments->Host.ApplicationName = std::string(StarboardCtr::GetTitleIdentity().DisplayName);
  arguments->Host.ApplicationId = std::string(StarboardCtr::GetTitleIdentity().Slug);
  arguments->Host.Renderer = "nri";
  arguments->Host.BackendId = Fast::WindowBackend::FAST3D_SDL_SM3DL_VULKAN;
  arguments->Host.FixedDeltaSeconds = 1.0 / 60.0;
  arguments->Host.AudioSampleRate =
      Sm3dlNativeGame::NativeA32DspHle::NativeSampleRate;
  arguments->Host.AudioSampleLength =
      Sm3dlNativeGame::NativeA32DspHle::SamplesPerFrame;

  for (int index = 1; index < argc; ++index) {
    const std::string_view option(argv[index]);
    const auto takeValue = [&]() -> std::string_view {
      if (++index >= argc) {
        return {};
      }
      return argv[index];
    };
    if (option == "--title") {
      arguments->TitleDirectory = takeValue();
    } else if (option == "--active-title") {
      arguments->ActiveTitleState = takeValue();
    } else if (option == "--data-root") {
      arguments->DataRoot = takeValue();
    } else if (option == "--module") {
      arguments->ModulePath = takeValue();
    } else if (option == "--cache") {
      arguments->CacheDirectory = takeValue();
    } else if (option == "--content") {
      arguments->ContentIndexPath = takeValue();
    } else if (option == "--resource-root") {
      arguments->Host.ResourceRoot = takeValue();
    } else if (option == "--renderer") {
      arguments->Host.Renderer = std::string(takeValue());
      if (arguments->Host.Renderer == "nri" ||
          arguments->Host.Renderer == "vulkan") {
        arguments->Host.BackendId =
            Fast::WindowBackend::FAST3D_SDL_SM3DL_VULKAN;
      } else if (arguments->Host.Renderer == "opengl") {
        arguments->Host.BackendId = Fast::WindowBackend::FAST3D_SDL_OPENGL;
      } else {
        return false;
      }
    } else if (option == "--width") {
      if (!ParseUnsigned(takeValue(), &arguments->Host.Width) ||
          arguments->Host.Width == 0U) {
        return false;
      }
    } else if (option == "--height") {
      if (!ParseUnsigned(takeValue(), &arguments->Host.Height) ||
          arguments->Host.Height == 0U) {
        return false;
      }
    } else if (option == "--frames") {
      if (!ParseUnsigned(takeValue(), &arguments->Host.FrameLimit) ||
          arguments->Host.FrameLimit == 0U) {
        return false;
      }
    } else if (option == "--max-seconds") {
      if (!ParsePositiveDouble(takeValue(), &arguments->Host.MaxSeconds)) {
        return false;
      }
    } else if (option == "--controls") {
      arguments->ControlConfigPath = takeValue();
    } else if (option == "--config") {
      arguments->ConfigurationPath = takeValue();
    } else if (option == "--screenshot") {
      arguments->Host.ScreenshotPath = takeValue();
    } else {
      return false;
    }
  }

  Sm3dlNativeGame::Sm3dlRuntimePathOverrides overrides;
  overrides.ExecutablePath = arguments->ExecutablePath;
  overrides.DataRoot = arguments->DataRoot;
  overrides.ActiveTitleState = arguments->ActiveTitleState;
  overrides.TitleDirectory = arguments->TitleDirectory;
  overrides.ModulePath = arguments->ModulePath;
  overrides.CacheDirectory = arguments->CacheDirectory;
  overrides.ContentIndexPath = arguments->ContentIndexPath;
  overrides.ResourceRoot = arguments->Host.ResourceRoot;
  overrides.ControlConfigPath = arguments->ControlConfigPath;
  overrides.ConfigurationPath = arguments->ConfigurationPath;
  const auto layout =
      Sm3dlNativeGame::ResolveSm3dlRuntimeLayout(overrides);
  arguments->DataRoot = layout.DataRoot;
  arguments->TitleDirectory = layout.TitleDirectory;
  arguments->ModulePath = layout.ModulePath;
  arguments->CacheDirectory = layout.CacheDirectory;
  arguments->ContentIndexPath = layout.ContentIndexPath;
  arguments->Host.ResourceRoot = layout.ResourceRoot;
  arguments->ControlConfigPath = layout.ControlConfigPath;
  arguments->ConfigurationPath = layout.ConfigurationPath;
  arguments->Host.ConfigurationPath = layout.ConfigurationPath.string();
  if (!arguments->Host.ScreenshotPath.empty() &&
      arguments->Host.FrameLimit != 0U) {
    arguments->Host.ScreenshotStartFrame = arguments->Host.FrameLimit - 1U;
  }
  return true;
}

void ValidateInputPath(const std::filesystem::path &path, bool directory,
                       const char *label) {
  const bool valid = directory ? std::filesystem::is_directory(path)
                               : std::filesystem::is_regular_file(path);
  if (!valid) {
    throw std::runtime_error(std::string(label) +
                             " does not exist: " + path.string());
  }
}

void SM3DL_ABI_CALL Log(void *, Sm3dlLogLevelV1 level,
                           const char *message, std::size_t messageSize) {
  const char *prefix = level >= SM3DL_LOG_ERROR_V1 ? "error" : "module";
  std::cerr << '[' << prefix << "] "
            << std::string_view(message == nullptr ? "" : message,
                                message == nullptr ? 0U : messageSize)
            << '\n';
}

std::uint64_t SM3DL_ABI_CALL MonotonicTime(void *) {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

void RequireModuleStatus(Sm3dlModuleStatusV1 status, const char *action) {
  if (status != SM3DL_MODULE_OK_V1) {
    throw std::runtime_error(std::string(action) +
                             " failed with module status " +
                             std::to_string(status));
  }
}

class RuntimeSessionStopGuard {
public:
  explicit RuntimeSessionStopGuard(
      sm3dl::module::RuntimeSession &session) noexcept
      : mSession(session) {}

  RuntimeSessionStopGuard(const RuntimeSessionStopGuard &) = delete;
  RuntimeSessionStopGuard &operator=(const RuntimeSessionStopGuard &) = delete;

  ~RuntimeSessionStopGuard() { mSession.Stop(); }

private:
  sm3dl::module::RuntimeSession &mSession;
};

void RunModuleHost(const ModuleHostArguments &arguments) {
  std::filesystem::create_directories(arguments.CacheDirectory);
  std::filesystem::create_directories(arguments.ConfigurationPath.parent_path());
  ValidateInputPath(arguments.ModulePath, false, "private module");
  ValidateInputPath(arguments.CacheDirectory, true, "private module cache");
  ValidateInputPath(arguments.ContentIndexPath, false, "private content index");
  ValidateInputPath(arguments.Host.ResourceRoot, true, "runtime resources");

  sm3dl::module::RuntimeSession session({nullptr, Log, MonotonicTime});
  sm3dl::module::RuntimeSessionError sessionError;
  if (!session.Load(arguments.ModulePath, arguments.CacheDirectory,
                    arguments.ContentIndexPath, &sessionError)) {
    throw std::runtime_error("private module load failed: " +
                             sessionError.message);
  }

  std::string filesystemError;
  auto filesystemBackend =
      Sm3dlNativeGame::CreateSm3dlForgeContentFilesystem(
          arguments.ContentIndexPath, {}, &filesystemError);
  if (filesystemBackend == nullptr) {
    throw std::runtime_error("filesystem host creation failed: " +
                             filesystemError);
  }
  sm3dl::module::FilesystemHostServiceAdapterV1 filesystemService(
      *filesystemBackend);
  if (session.RegisterService(
          SM3DL_SERVICE_FILESYSTEM_V1,
          sm3dl::module::FilesystemHostServiceAdapterV1::Invoke,
          &filesystemService) !=
      sm3dl::module::ServiceRegistrationResult::Registered) {
    throw std::runtime_error("filesystem host-service registration failed");
  }

  std::string picaError;
  auto picaHost = Sm3dlNativeGame::Sm3dlSm3dlPicaHost::Create(
      session, {}, true, &picaError);
  if (picaHost == nullptr) {
    throw std::runtime_error("PICA host creation failed: " + picaError);
  }
  if (picaHost->Register(session) !=
      sm3dl::module::ServiceRegistrationResult::Registered) {
    throw std::runtime_error("PICA host-service registration failed");
  }

  ContextGuard context;
  context.Initialize(arguments.Host);
  auto *shipContext = Ship::Context::GetRawInstance();
  auto gui = shipContext != nullptr && shipContext->GetWindow() != nullptr
                 ? shipContext->GetWindow()->GetGui()
                 : nullptr;
  if (gui == nullptr) {
    throw std::runtime_error("runtime GUI initialization failed");
  }
  auto audio = shipContext != nullptr ? shipContext->GetAudio() : nullptr;
  auto audioPlayer = audio != nullptr ? audio->GetAudioPlayer() : nullptr;
  Sm3dlNativeGame::Sm3dlAudioPlayerBackend audioBackend(audioPlayer);
  sm3dl::module::AudioHostServiceAdapterV1 audioService(audioBackend);
  if (session.RegisterService(
          SM3DL_SERVICE_AUDIO_V1,
          sm3dl::module::AudioHostServiceAdapterV1::Invoke, &audioService) !=
      sm3dl::module::ServiceRegistrationResult::Registered) {
    throw std::runtime_error("audio host-service registration failed");
  }
  auto inputConfig = Sm3dlNativeGame::NativeControlPreset(
      Sm3dlNativeGame::NativeControlProfile::Custom);
  inputConfig.CaptureMouseInGameplay = false;
  inputConfig.NativeAimSource = Sm3dlNativeGame::NativeMotionSource::Automatic;
  inputConfig.FreeCameraSource = Sm3dlNativeGame::NativeMotionSource::Automatic;
  if (!arguments.ControlConfigPath.empty()) {
    std::string inputError;
    if (!Sm3dlNativeGame::LoadNativeControlConfig(arguments.ControlConfigPath,
                                                  &inputConfig, &inputError)) {
      throw std::runtime_error("control configuration failed: " + inputError);
    }
  }
  Sm3dlNativeGame::Sm3dlSm3dlInputBackend inputBackend(
      std::move(inputConfig));
  sm3dl::module::InputHostServiceAdapterV1 inputService(inputBackend);
  if (session.RegisterService(
          SM3DL_SERVICE_INPUT_V1,
          sm3dl::module::InputHostServiceAdapterV1::Invoke, &inputService) !=
      sm3dl::module::ServiceRegistrationResult::Registered) {
    throw std::runtime_error("input host-service registration failed");
  }
  auto &window = GetActiveFast3dWindowForDemo();
  window.SetTargetFps(60);
  window.SetTextureFilter(Fast::FILTER_LINEAR);
  auto &api = GetActiveRenderingApiForDemo(window);
  std::uint64_t immediatePresentationCount = 0U;
  Sm3dlNativeGame::Sm3dlSm3dlPicaRendererOptions rendererOptions;
  rendererOptions.ShouldPresentTransfer =
      [&picaHost, &immediatePresentationCount](const auto &transfer) {
        const bool present = picaHost->Scanout().ShouldPresent(
            0U, transfer.Transfer.OutputAddress);
        immediatePresentationCount += present ? 1U : 0U;
        return present;
      };
  Sm3dlNativeGame::Sm3dlSm3dlPicaRenderer picaRenderer(
      api, *picaHost, std::move(rendererOptions));
  RuntimeSessionStopGuard sessionStopGuard(session);

  if (!session.Initialize(&sessionError)) {
    throw std::runtime_error("private module initialization failed: " +
                             sessionError.message);
  }

  WindowDemoTimingState timing;
  FramebufferScreenshotState screenshot;
  std::uint32_t frameCount = 0U;
  std::uint64_t presentationTimeNs = 0U;
  while (window.IsRunning()) {
    WindowDemoFrameTiming frameTiming;
    if (!PrepareNextWindowDemoFrame(arguments.Host, window, timing,
                                    frameTiming)) {
      continue;
    }

    const std::uint32_t width = std::max<std::uint32_t>(1U, window.GetWidth());
    const std::uint32_t height =
        std::max<std::uint32_t>(1U, window.GetHeight());
    window.GetMouseStateManager()->StartFrame();
    gui->StartDraw();
    window.StartFrame();
    if (!inputBackend.Poll(window, frameTiming.DeltaSeconds)) {
      window.Close();
      break;
    }
    api.UpdateFramebufferParameters(0, width, height, 1U, false, true, true,
                                    true);
    api.StartFrame();
    if (!api.HasActiveFrame()) {
      gui->EndDraw();
      window.EndFrame();
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      continue;
    }
    api.StartDrawToFramebuffer(0, 1.0F);

    if (!picaRenderer.PollCompletions(&picaError)) {
      throw std::runtime_error("PICA completion polling failed: " + picaError);
    }
    presentationTimeNs += kSimulationStepNanoseconds;
    const Sm3dlFrameInputV1 input = {
        sizeof(Sm3dlFrameInputV1),
        0U,
        presentationTimeNs,
        kSimulationStepNanoseconds,
        {nullptr, 0U},
    };
    RequireModuleStatus(session.RunFrame(input), "private module frame");
    if (!picaRenderer.DrainPending(&picaError)) {
      throw std::runtime_error("PICA batch submission failed: " + picaError);
    }

    gui->EndDraw();
    MaybeWriteFramebufferScreenshot(arguments.Host, api, width, height,
                                    frameCount, screenshot);
    window.EndFrame();
    if (!picaRenderer.PollCompletions(&picaError)) {
      throw std::runtime_error("PICA completion publication failed: " +
                               picaError);
    }

    ++frameCount;
    ApplyWindowDemoFrameLimit(arguments.Host, window, frameCount);
  }

  const auto &stats = picaRenderer.Stats();
  const auto &audioStats = audioBackend.Stats();
  const auto &inputStats = inputBackend.Stats();
  const auto filesystemStats = filesystemBackend->Stats();
  const auto topFramebuffer = picaHost->Scanout().Framebuffer(0U);
  std::cout << "Sm3dl module host completed: frames=" << frameCount
            << " batches=" << stats.Batches << " draws=" << stats.Draws
            << " transfers=" << stats.DisplayTransfers
            << " immediate_presentations=" << immediatePresentationCount
            << " retained_presentations="
            << picaRenderer.RetainedScanoutPresentationCount()
            << " fills=" << stats.MemoryFills
            << " completions=" << stats.Completions
            << " audio_submissions=" << audioStats.Submissions
            << " audio_frames=" << audioStats.AcceptedFrames
            << " audio_bytes=" << audioStats.AcceptedBytes
            << " audio_queued=" << audioStats.LastQueuedFrames
            << " input_polls=" << inputStats.HostPolls
            << " input_reads=" << inputStats.ServiceReads
            << " fs_opens=" << filesystemStats.opens
            << " fs_reads=" << filesystemStats.reads
            << " fs_read_bytes=" << filesystemStats.readBytes
            << " fs_writes=" << filesystemStats.writes
            << " scanout_revision=" << picaHost->Scanout().Revision()
            << " top_framebuffer="
            << (topFramebuffer.has_value() ? topFramebuffer->addressLeft : 0U)
            << " force_black=" << (picaHost->Scanout().LcdForceBlack() ? 1 : 0)
            << '\n';
}

} // namespace

int main(int argc, char **argv) {
  try {
    ModuleHostArguments arguments;
    if (!ParseArguments(argc, argv, &arguments)) {
      PrintUsage();
      return 2;
    }
    RunModuleHost(arguments);
    return 0;
  } catch (const std::exception &exception) {
    std::cerr << "Sm3dl: " << exception.what() << '\n';
    return 1;
  }
}
