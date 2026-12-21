// Runtime summary of the A32 window (runtime.json), moved verbatim from RunSm3dlNativeA32Window.
#include "sm3dl_native_a32_window_session.h"
#include "sm3dl_demo_host_io.h"
#include "sm3dl_native_true_aot_blocks.h"
#include "sm3dl_native_a32_window_summary.h"

namespace Sm3dlA32Window {

void WriteNativeA32WindowRuntimeSummary(const NativeA32WindowSummaryInputs &in) {
  const auto &launch = in.launch;
  auto &controlConfigRuntime = in.controlConfigRuntime;
  auto &scenarioBootstrap = in.scenarioBootstrap;
  auto &quickStatePath = in.quickStatePath;
  auto &hostServices = in.hostServices;
  hostServices.WriteFsRequestSummary();
  auto &frameRatePolicy = in.frameRatePolicy;
  auto &sceneViewProbe = in.sceneViewProbe;
  auto &playerTimingProbe = in.playerTimingProbe;
  auto &temporalEventLedger = in.temporalEventLedger;
  auto &widescreenProjection = in.widescreenProjection;
  auto &enableCompiledFunctions = in.enableCompiledFunctions;
  auto &wholeAotAvailable = in.wholeAotAvailable;
  auto &enableWholeAot = in.enableWholeAot;
  auto &enableManualCompiledFunctions = in.enableManualCompiledFunctions;
  auto &process = in.process;
  auto &nativeCandidateDispatch = in.nativeCandidateDispatch;
  auto &submissionQueue = in.submissionQueue;
  auto &hostArgs = in.hostArgs;
  auto &window = in.window;
  auto &api = in.api;
  auto &inputTimeline = in.inputTimeline;
  auto &phaseTiming = in.phaseTiming;
  auto &inputDiagnostics = in.inputDiagnostics;
  auto &inputConsumerDiagnostics = in.inputConsumerDiagnostics;
  auto &nativeControlPollingState = in.nativeControlPollingState;
  auto &shaderSourceCache = in.shaderSourceCache;
  auto &audioPlayer = in.audioPlayer;
  auto &processResult = in.processResult;
  auto &frameCount = in.frameCount;
  auto &runFrameCount = in.runFrameCount;
  auto &presentationFrameCount = in.presentationFrameCount;
  auto &nextVblankTick = in.nextVblankTick;
  auto &lateVblankDeadlineCount = in.lateVblankDeadlineCount;
  auto &maximumVblankDeadlineOvershootTicks = in.maximumVblankDeadlineOvershootTicks;
  auto &savestateStats = in.savestateStats;
  auto &presentationScheduler = in.presentationScheduler;
  auto &visualSampleCadence = in.visualSampleCadence;
  auto &visualContinuityEpoch = in.visualContinuityEpoch;
  auto &picaStats = in.picaStats;
  auto &visualStats = in.visualStats;
  auto &visualInterpolationTiming = in.visualInterpolationTiming;
  auto &vblankCount = in.vblankCount;
  auto &dspStats = in.dspStats;
  auto &displayTransferEvents = in.displayTransferEvents;
  auto &drawEvents = in.drawEvents;
  auto &visualTransitionEvents = in.visualTransitionEvents;
  auto &timing = in.timing;
  auto &frameCompositionPolicy = in.frameCompositionPolicy;
  auto &realtimePacer = in.realtimePacer;
  auto &visualInterpolationEnabled = in.visualInterpolationEnabled;
  auto &audioOutputDiagnostics = in.audioOutputDiagnostics;
  auto &pcmContinuityDiagnostics = in.pcmContinuityDiagnostics;
  auto &pcmDumpSamples = in.pcmDumpSamples;
  auto &screenshotState = in.screenshotState;
  auto &publishedSceneViewCount = in.publishedSceneViewCount;
  auto &automatedStateSavedAtRunFrame = in.automatedStateSavedAtRunFrame;
  auto &automatedStateSavedAtGuestFrame = in.automatedStateSavedAtGuestFrame;
  auto &benchmark = in.benchmark;
  auto &benchmarkFrameTimes = in.benchmarkFrameTimes;
  auto &cpuProbeRequested = in.cpuProbeRequested;
  auto &benchmarkCpuPhases = in.benchmarkCpuPhases;
  auto &picaCompositionTracker = in.picaCompositionTracker;
  auto &preparationScreen = in.preparationScreen;
  auto &picaPresentationScheduler = in.picaPresentationScheduler;
  auto &parallelPresentation = in.parallelPresentation;
  if (!launch.Host.OutputPath.empty()) {
    nlohmann::json topFramebuffer = nullptr;
    if (const auto top = hostServices.TopFramebuffer(); top.has_value()) {
      topFramebuffer = {
          {"address_left", top->AddressLeft},
          {"address_right", top->AddressRight},
          {"stride", top->Stride},
          {"format", top->Format},
          {"buffer_index", top->BufferIndex},
      };
    }
    nlohmann::json bottomFramebuffer = nullptr;
    if (const auto bottom = hostServices.BottomFramebuffer();
        bottom.has_value()) {
      bottomFramebuffer = {
          {"address_left", bottom->AddressLeft},
          {"address_right", bottom->AddressRight},
          {"stride", bottom->Stride},
          {"format", bottom->Format},
          {"buffer_index", bottom->BufferIndex},
      };
    }
    nlohmann::json recentSvcEvents = nlohmann::json::array();
    nlohmann::json filesystemSvcEvents = nlohmann::json::array();
    nlohmann::json ipcSvcEvents = nlohmann::json::array();
    const auto &svcEvents = hostServices.SvcEvents();
    const size_t firstSvcEvent =
        svcEvents.size() > 32U ? svcEvents.size() - 32U : 0U;
    for (size_t index = firstSvcEvent; index < svcEvents.size(); ++index) {
      const auto &event = svcEvents[index];
      recentSvcEvents.push_back({
          {"immediate", event.Immediate},
          {"pc", event.Pc},
          {"thread_id", event.ThreadId},
          {"handled", event.Handled},
          {"name", event.Name},
          {"detail", event.Detail},
      });
    }
    size_t firstFilesystemEvent = 0;
    size_t filesystemEventCount = 0;
    for (size_t index = svcEvents.size(); index > 0; --index) {
      const auto &event = svcEvents[index - 1U];
      if (event.Name.find("fs:USER") == std::string::npos &&
          event.Name.find("file:romfs") == std::string::npos &&
          event.Name.find("file:savedata") == std::string::npos) {
        continue;
      }
      firstFilesystemEvent = index - 1U;
      if (++filesystemEventCount == 64U) {
        break;
      }
    }
    for (size_t index = firstFilesystemEvent; index < svcEvents.size();
         ++index) {
      const auto &event = svcEvents[index];
      if (event.Name.find("fs:USER") == std::string::npos &&
          event.Name.find("file:romfs") == std::string::npos &&
          event.Name.find("file:savedata") == std::string::npos) {
        continue;
      }
      filesystemSvcEvents.push_back({
          {"immediate", event.Immediate},
          {"pc", event.Pc},
          {"thread_id", event.ThreadId},
          {"handled", event.Handled},
          {"name", event.Name},
          {"detail", event.Detail},
      });
    }
    size_t firstIpcEvent = 0;
    size_t ipcEventCount = 0;
    for (size_t index = svcEvents.size(); index > 0; --index) {
      const auto &event = svcEvents[index - 1U];
      if (event.Immediate != 0x32U ||
          event.Name.find("file:romfs:Read") != std::string::npos ||
          event.Name.find("gsp::Gpu:FlushDataCache") != std::string::npos) {
        continue;
      }
      firstIpcEvent = index - 1U;
      if (++ipcEventCount == 128U) {
        break;
      }
    }
    for (size_t index = firstIpcEvent; index < svcEvents.size(); ++index) {
      const auto &event = svcEvents[index];
      if (event.Immediate != 0x32U ||
          event.Name.find("file:romfs:Read") != std::string::npos ||
          event.Name.find("gsp::Gpu:FlushDataCache") != std::string::npos) {
        continue;
      }
      ipcSvcEvents.push_back({
          {"pc", event.Pc},
          {"thread_id", event.ThreadId},
          {"handled", event.Handled},
          {"name", event.Name},
          {"detail", event.Detail},
      });
    }
    std::map<uint32_t, const Sm3dlNativeGame::NativeA32CtrSvcEvent *>
        lastSvcByThread;
    for (const auto &event : svcEvents) {
      lastSvcByThread[event.ThreadId] = &event;
    }
    nlohmann::json lastThreadSvcEvents = nlohmann::json::array();
    for (const auto &[threadId, event] : lastSvcByThread) {
      lastThreadSvcEvents.push_back({
          {"thread_id", threadId},
          {"immediate", event->Immediate},
          {"pc", event->Pc},
          {"handled", event->Handled},
          {"name", event->Name},
          {"detail", event->Detail},
      });
    }
    nlohmann::json threads = nlohmann::json::array();
    for (uint32_t threadId = 0; threadId < process.ThreadCount(); ++threadId) {
      const auto *state = process.ThreadState(threadId);
      nlohmann::json commandBufferWords = nlohmann::json::array();
      nlohmann::json registers = nlohmann::json::array();
      nlohmann::json stackWords = nlohmann::json::array();
      nlohmann::json threadArgumentWords = nlohmann::json::array();
      if (state != nullptr) {
        for (uint32_t value : state->r) {
          registers.push_back(value);
        }
        for (uint32_t offset = 0; offset < 0x40U; offset += 4U) {
          uint32_t value = 0;
          if (!process.Memory().Read32(state->r[13] + offset, &value)) {
            break;
          }
          stackWords.push_back(value);
        }
        const uint32_t commandBuffer = state->thread_pointer + 0x80U;
        for (uint32_t offset = 0; offset < 0x30U; offset += 4U) {
          uint32_t value = 0;
          if (!process.Memory().Read32(commandBuffer + offset, &value)) {
            break;
          }
          commandBufferWords.push_back(value);
        }
      }
      const uint32_t threadArgument =
          process.ThreadArgument(threadId).value_or(0U);
      for (uint32_t offset = 0; threadArgument != 0U && offset < 0x20U;
           offset += 4U) {
        uint32_t value = 0;
        if (!process.Memory().Read32(threadArgument + offset, &value)) {
          break;
        }
        threadArgumentWords.push_back(value);
      }
      threads.push_back({
          {"id", threadId},
          {"entry_address", process.ThreadEntryAddress(threadId).value_or(0U)},
          {"argument", process.ThreadArgument(threadId).value_or(0U)},
          {"priority", process.ThreadPriority(threadId).value_or(0U)},
          {"status", static_cast<uint32_t>(process.ThreadStatus(threadId))},
          {"pc", state != nullptr ? state->r[15] : 0U},
          {"registers", std::move(registers)},
          {"stack", std::move(stackWords)},
          {"command_buffer", std::move(commandBufferWords)},
          {"argument_words", std::move(threadArgumentWords)},
      });
    }
    nlohmann::json projectionCallsites = nlohmann::json::array();
    for (const auto &[key, stats] :
         widescreenProjection.Projection.Callsites) {
      projectionCallsites.push_back({
          {"function", key.first},
          {"return_address", key.second},
          {"calls", stats.Calls},
          {"first_left", stats.FirstLeft},
          {"first_right", stats.FirstRight},
          {"last_frustum", stats.LastFrustum},
      });
    }
    std::vector<std::pair<uint32_t, uint64_t>> sampledBlocks(
        widescreenProjection.BlockSamples.begin(),
        widescreenProjection.BlockSamples.end());
    std::sort(sampledBlocks.begin(), sampledBlocks.end(),
              [](const auto &left, const auto &right) {
                return left.second != right.second ? left.second > right.second
                                                   : left.first < right.first;
              });
    uint64_t totalBlockSampleCount = 0;
    for (const auto &sampledBlock : sampledBlocks) {
      totalBlockSampleCount += sampledBlock.second;
    }
    constexpr size_t kMaximumReportedA32Blocks = 4096U;
    if (sampledBlocks.size() > kMaximumReportedA32Blocks) {
      sampledBlocks.resize(kMaximumReportedA32Blocks);
    }
    nlohmann::json sampledBlockEntries = nlohmann::json::array();
    uint64_t blockSampleCount = 0;
    for (const auto &[pc, samples] : sampledBlocks) {
      blockSampleCount += samples;
      sampledBlockEntries.push_back({
          {"pc", pc},
          {"samples", samples},
          {"estimated_entries", samples * 64U},
      });
    }
    const auto sceneViewSnapshot =
        sceneViewProbe.Capture(process.Memory());
    const auto playerTimingSnapshot =
        playerTimingProbe.Capture(process.Memory());
    const auto graphicsSettings =
        Fast::Sm3dl::GraphicsSettingsRuntime::Instance().Snapshot();
    const auto &directionalShadows =
        graphicsSettings.Effects.DirectionalShadows;
    const auto &realtimePacingStats = realtimePacer.Stats();
    const double benchmarkHostSeconds =
        benchmark.MeasuredFrames == 0U
            ? 0.0
            : std::chrono::duration<double>(benchmark.MeasurementEnd -
                                            benchmark.MeasurementStart)
                  .count();
    WriteJsonFile(
        launch.Host.OutputPath,
        {
            {"schema", "sm3dl_native_a32_vulkan_runtime_v1"},
            {"structural_scenario", scenarioBootstrap.has_value()
                                        ? scenarioBootstrap->ToJson()
                                        : nlohmann::json(nullptr)},
            {"frames", frameCount},
            {"run_frames", runFrameCount},
            {"guest_refresh_frames", frameCount},
            {"presentation_frames", presentationFrameCount},
            {"pica_composition",
             [&]() {
               const auto &stats = picaCompositionTracker.Stats();
               return nlohmann::json{
                   {"cmb_opaque_pass_entries", stats.CmbOpaquePassEntries},
                   {"cmb_transparent_pass_entries",
                    stats.CmbTransparentPassEntries},
                   {"cmb_pass_exits", stats.CmbPassExits},
                   {"invalid_cmb_pass_entries", stats.InvalidCmbPassEntries},
                   {"invalid_cmb_return_addresses",
                    stats.InvalidCmbReturnAddresses},
                   {"ui_scope_entries", stats.UiScopeEntries},
                   {"ui_scope_exits", stats.UiScopeExits},
                   {"ui_command_spans", stats.UiCommandSpans},
                   {"atmosphere_scope_entries", stats.AtmosphereScopeEntries},
                   {"atmosphere_scope_exits", stats.AtmosphereScopeExits},
                   {"atmosphere_packet_spans", stats.AtmospherePacketSpans},
                   {"direct_atmosphere_spans", stats.DirectAtmosphereSpans},
                   {"direct_atmosphere_bytes", stats.DirectAtmosphereBytes},
                   {"nested_atmosphere_scope_entries",
                    stats.NestedAtmosphereScopeEntries},
                   {"invalid_atmosphere_command_ranges",
                    stats.InvalidAtmosphereCommandRanges},
                   {"recovered_atmosphere_packet_spans",
                    stats.RecoveredAtmospherePacketSpans},
                   {"invalid_atmosphere_return_addresses",
                    stats.InvalidAtmosphereReturnAddresses},
                   {"ignored_unrelated_command_list_executions",
                    stats.IgnoredUnrelatedCommandListExecutions},
                   {"atmosphere_selector_read_failures",
                    stats.AtmosphereSelectorReadFailures},
                   {"primitive_packet_entries",
                    stats.PrimitivePacketEntries},
                   {"primitive_packet_exits", stats.PrimitivePacketExits},
                   {"primitive_packet_spans", stats.PrimitivePacketSpans},
                   {"primitive_packet_bytes", stats.PrimitivePacketBytes},
                   {"nested_primitive_packet_entries",
                    stats.NestedPrimitivePacketEntries},
                   {"invalid_primitive_packet_return_addresses",
                    stats.InvalidPrimitivePacketReturnAddresses},
                   {"invalid_primitive_packet_ranges",
                    stats.InvalidPrimitivePacketRanges},
                   {"unmatched_primitive_packet_exits",
                    stats.UnmatchedPrimitivePacketExits},
                   {"mesh_packet_entries", stats.MeshPacketEntries},
                   {"recorded_packet_spans", stats.RecordedPacketSpans},
                   {"coalesced_packet_spans", stats.CoalescedPacketSpans},
                   {"unattributed_packet_spans",
                    stats.UnattributedPacketSpans},
                   {"invalid_packet_spans", stats.InvalidPacketSpans},
                   {"overlapping_packet_spans",
                    stats.OverlappingPacketSpans},
                   {"consumed_packet_spans", stats.ConsumedPacketSpans},
                   {"partially_overlapping_submissions",
                    stats.PartiallyOverlappingSubmissions},
                   {"evicted_packet_spans", stats.EvictedPacketSpans},
                   {"read_failures", stats.ReadFailures},
               };
             }()},
            {"vblanks", vblankCount},
            {"savestates",
             {{"quick_path", quickStatePath.string()},
              {"initial_load_path", launch.LoadStatePath.string()},
              {"automated_save_path", launch.SaveStatePath.string()},
              {"automated_save_frame",
               launch.SaveStateFrameAvailable
                   ? nlohmann::json(launch.SaveStateFrame)
                   : nlohmann::json(nullptr)},
              {"automated_save_actual_run_frame",
               automatedStateSavedAtRunFrame.has_value()
                   ? nlohmann::json(*automatedStateSavedAtRunFrame)
                   : nlohmann::json(nullptr)},
              {"automated_save_actual_guest_frame",
               automatedStateSavedAtGuestFrame.has_value()
                   ? nlohmann::json(*automatedStateSavedAtGuestFrame)
                   : nlohmann::json(nullptr)},
              {"save_count", savestateStats.SaveCount},
              {"save_failure_count", savestateStats.SaveFailureCount},
              {"save_deferral_count", savestateStats.SaveDeferralCount},
              {"load_count", savestateStats.LoadCount},
              {"save_bytes", savestateStats.SaveBytes},
              {"load_bytes", savestateStats.LoadBytes},
              {"save_seconds", savestateStats.SaveSeconds},
              {"load_seconds", savestateStats.LoadSeconds},
              {"capture_seconds", savestateStats.CaptureSeconds},
              {"encode_seconds", savestateStats.EncodeSeconds},
              {"write_seconds", savestateStats.WriteSeconds},
              {"read_seconds", savestateStats.ReadSeconds},
              {"decode_seconds", savestateStats.DecodeSeconds},
              {"restore_seconds", savestateStats.RestoreSeconds},
              {"last_semantic_fingerprint",
               std::to_string(savestateStats.LastSemanticFingerprint)},
              {"legacy_gameplay_clock_restores",
               savestateStats.LegacyClockRestoreCount},
              {"legacy_presentation_scheduler_restores",
               savestateStats.LegacyPresentationSchedulerRestoreCount},
              {"legacy_frame_rate_policy_restores",
               savestateStats.LegacyFrameRatePolicyRestoreCount},
              {"legacy_topscreen_temporal_restores",
               savestateStats.LegacyTopScreenTemporalRestoreCount},
              {"legacy_pica_visual_replay_restores",
               savestateStats.LegacyPicaVisualReplayRestoreCount},
              {"legacy_pica_texture_cache_restores",
               savestateStats.LegacyPicaTextureCacheRestoreCount},
              {"legacy_pica_color_target_restores",
               savestateStats.LegacyPicaColorTargetRestoreCount},
              {"legacy_pica_presentation_restores",
               savestateStats.LegacyPicaPresentationRestoreCount},
              {"pica_textures_captured",
               savestateStats.PicaTexturesCaptured},
              {"pica_texture_bytes_captured",
               savestateStats.PicaTextureBytesCaptured},
              {"pica_textures_restored",
               savestateStats.PicaTexturesRestored},
              {"pica_texture_bytes_restored",
               savestateStats.PicaTextureBytesRestored},
              {"pica_visual_replay_bytes_captured",
               savestateStats.PicaVisualReplayBytesCaptured},
              {"pica_visual_replay_bytes_restored",
               savestateStats.PicaVisualReplayBytesRestored},
              {"pica_color_targets_captured",
               savestateStats.PicaColorTargetsCaptured},
              {"pica_color_target_bytes_captured",
               savestateStats.PicaColorTargetBytesCaptured},
              {"pica_color_targets_restored",
               savestateStats.PicaColorTargetsRestored},
              {"pica_color_target_bytes_restored",
               savestateStats.PicaColorTargetBytesRestored},
              {"pica_display_images_captured",
               savestateStats.PicaDisplayImagesCaptured},
              {"pica_display_image_bytes_captured",
               savestateStats.PicaDisplayImageBytesCaptured},
              {"pica_display_images_restored",
               savestateStats.PicaDisplayImagesRestored},
              {"pica_display_image_bytes_restored",
               savestateStats.PicaDisplayImageBytesRestored}}},
             {"realtime_pacing",
             {{"enabled", realtimePacer.Enabled()},
              {"multimedia_scheduling_active", realtimePacer.MultimediaSchedulingActive()},
              {"high_resolution_wait_available",
               realtimePacer.HighResolutionWaitAvailable()},
              {"basis", "realtime_when_no_frame_limit"},
              {"waits", realtimePacingStats.Waits},
              {"deadline_misses",
               realtimePacingStats.DeadlineMisses},
              {"carried_deadline_debt",
               realtimePacingStats.CarriedDeadlineDebt},
              {"deadline_resyncs",
               realtimePacingStats.DeadlineResyncs},
              {"sleep_seconds", realtimePacingStats.SleepSeconds},
              {"spin_seconds", realtimePacingStats.SpinSeconds},
              {"host_loop_seconds", realtimePacer.ElapsedSeconds()},
              {"presentation_intervals",
               realtimePacingStats.PresentationIntervals},
              {"mean_interval_seconds",
               realtimePacer.MeanIntervalSeconds()},
              {"minimum_interval_seconds",
               realtimePacingStats.MinimumIntervalSeconds},
              {"maximum_interval_seconds",
               realtimePacingStats.MaximumIntervalSeconds},
              {"rms_interval_error_seconds",
               realtimePacer.RmsIntervalErrorSeconds()},
              {"maximum_interval_error_seconds",
               realtimePacingStats.MaximumIntervalErrorSeconds},
              {"maximum_lateness_seconds",
               realtimePacingStats.MaximumLatenessSeconds},
              {"target_refresh_hz",
               realtimePacer.TargetRateHz() == 0U
                   ? nlohmann::json(nullptr)
                   : nlohmann::json(realtimePacer.TargetRateHz())}}},
            {"guest_clock",
             {{"system_ticks", hostServices.SystemTicks()},
              {"next_vblank_tick", nextVblankTick},
              {"late_vblank_deadlines", lateVblankDeadlineCount},
              {"maximum_vblank_deadline_overshoot_ticks",
               maximumVblankDeadlineOvershootTicks},
              {"maximum_vblank_deadline_overshoot_seconds",
               static_cast<double>(maximumVblankDeadlineOvershootTicks) /
                   static_cast<double>(kCtrArm11TicksPerSecond)}}},
            {"initial_preparation",
             {{"parts", preparationScreen.Parts()},
              {"startup_seconds", preparationScreen.StartupSeconds()},
              {"wait_seconds", preparationScreen.WaitSeconds()},
              {"first_frames", preparationScreen.FirstFrames()},
              {"first_frames_seconds", preparationScreen.FirstFramesSeconds()},
              {"completed", preparationScreen.Done()},
              {"note", "The guest waits for the startup preparation; the first frames render under the "
                       "preparation screen until they run within budget. The benchmark window starts after it."}}},
            {"benchmark_window",
             {{"warmup_frames_requested",
               hostArgs.BenchmarkWarmupFrames},
              {"warmup_frames_completed",
               std::min<uint64_t>(runFrameCount,
                                  hostArgs.BenchmarkWarmupFrames)},
              {"measured_frames", benchmark.MeasuredFrames},
              {"thread_cpu_ledger", [&]() -> nlohmann::json {
                nlohmann::json phases = nlohmann::json::object();
                double windowCpu = 0.0;
                for (size_t i = 0; i < benchmarkCpuPhases.size(); ++i) {
                  const auto& p = benchmarkCpuPhases[i];
                  windowCpu += p.User + p.Kernel;
                  phases[CpuProbe::Names[i]] = {
                      {"wall_seconds", p.Wall}, {"thread_cycles", p.Cycles},
                      {"intervals", p.Intervals}};
                }
                return {{"requested", cpuProbeRequested},
                    {"available_in_build", CpuProbe::BuildEnabled},
                    {"clock", "GetThreadTimes_and_QueryThreadCycleTime"},
                    {"read_failures", CpuProbe::Thread.ReadFailures},
                    {"window_thread_cpu_seconds", windowCpu},
                    {"scope", "exclusive_main_thread_same_post_warmup_window"},
                    {"warning", "quantized_CPU_valid_only_for_whole_window; off_CPU_includes_preemption_not_just_waits; phase_cycles_are_not_seconds"},
                    {"phases", std::move(phases)}};
              }()},
              {"pre_backend_cpu", [&]() -> nlohmann::json {
                const auto& p=benchmark.PhaseSeconds;
                const Sm3dlNativeGame::PreBackendBudget b{
                  p[0],p[7],benchmark.NestedGuestSeconds,p[8],p[2],p[3],p[5],p[6]};
                return {{"scope","guest_including_gsp_pica_plus_plan_capture_host_audio_before_nri_execute"},
                  {"samples",benchmark.PreBackendTimes.Count()}, {"invalid_intervals",benchmark.InvalidPreBackendIntervals},
                  {"guest_seconds",b.Guest}, {"plan_seconds",b.Plan},
                  {"guest_clock_included_seconds",benchmark.GuestClockSeconds},
                  {"queue_capture_seconds",b.QueueAndCapture()},
                  {"nested_guest_subtracted_seconds",b.GuestInsideSubmission},
                  {"host_seconds",b.Host}, {"input_seconds",b.Input},
                  {"dsp_seconds",b.Dsp}, {"audio_output_seconds",b.AudioOutput},
                  {"total_seconds",b.Total()},
                  {"mean_ms",benchmark.PreBackendTimes.MeanMs()},
                  {"host_envelope_mean_ms",benchmark.PreBackendEnvelopeTimes.MeanMs()},
                  {"host_envelope_p95_upper_ms",benchmark.PreBackendEnvelopeTimes.Count()?nlohmann::json(*benchmark.PreBackendEnvelopeTimes.QuantileUpperMs(.95)):nlohmann::json(nullptr)},
                  {"unattributed_host_ui_seconds",benchmark.UnattributedSeconds},
                  {"p95_upper_ms",benchmark.PreBackendTimes.Count()?nlohmann::json(*benchmark.PreBackendTimes.QuantileUpperMs(.95)):nlohmann::json(nullptr)},
                  {"maximum_ms",benchmark.PreBackendTimes.MaximumMs()}};
              }()},
              {"frame_times", [&]() -> nlohmann::json {
                 if (!benchmarkFrameTimes || !benchmarkFrameTimes->Count()) return nullptr;
                 const auto& times = *benchmarkFrameTimes;
                 return {{"samples", times.Count()}, {"invalid_samples", times.Invalid()},
                         {"quantile_resolution_ms", times.ResolutionMs},
                         {"overflow_samples", times.Overflow()},
                         {"p50_upper_ms", *times.QuantileUpperMs(0.50)},
                         {"p95_upper_ms", *times.QuantileUpperMs(0.95)},
                         {"p99_upper_ms", *times.QuantileUpperMs(0.99)},
                         {"maximum_ms", times.MaximumMs()}, {"mean_ms", times.MeanMs()},
                         {"over_60hz_budget", times.Over60Hz()},
                         {"over_30hz_budget", times.Over30Hz()}};
               }()},
              {"host_seconds",
               benchmark.MeasuredFrames == 0U
                   ? nlohmann::json(nullptr)
                   : nlohmann::json(benchmarkHostSeconds)},
              {"frames_per_second",
               benchmark.MeasuredFrames == 0U || benchmarkHostSeconds <= 0.0
                   ? nlohmann::json(nullptr)
                   : nlohmann::json(
                         static_cast<double>(benchmark.MeasuredFrames) /
                         benchmarkHostSeconds)},
              {"fixed_delta_seconds",
               hostArgs.FixedDeltaSeconds > 0.0
                   ? nlohmann::json(hostArgs.FixedDeltaSeconds)
                   : nlohmann::json(nullptr)},
              {"throughput_mode", hostArgs.ThroughputBenchmark},
              {"vsync",
               hostArgs.ThroughputBenchmark ? false
                                            : graphicsSettings.VSync},
              {"sdl_frame_limiter_enabled",
               !hostArgs.ThroughputBenchmark &&
                   window.GetTargetFps() > 0},
              {"pacing_enabled", realtimePacer.Enabled()},
              {"parallel_presentation", parallelPresentation}}},
            {"frame_rate",
             [&]() {
                const auto &contract = frameRatePolicy.Contract();
                const auto &stats = frameRatePolicy.Stats();
                const auto &time =
                    frameRatePolicy.GameplayClock().Context();
                const auto &presentationStats = presentationScheduler.Stats();
                const auto &cadenceStats = visualSampleCadence.Stats();
                return nlohmann::json{
                    {"mode",
                     Sm3dlNativeGame::GameplayTimingModeName(contract.Mode)},
                    {"implementation_status",
                     contract.Mode ==
                             Sm3dlNativeGame::GameplayTimingMode::Enhanced60
                         ? "experimental_a32_compatibility"
                         : "baseline"},
                    {"original_simulation_hz",
                     Sm3dlNativeGame::kSm3dlOriginalSimulationRateHz},
                   {"simulation_hz", contract.SimulationRateHz},
                   {"presentation_hz",
                    contract.PresentationRateUnlimited
                        ? nlohmann::json(nullptr)
                        : nlohmann::json(contract.PresentationRateHz)},
                   {"presentation_unlimited",
                    contract.PresentationRateUnlimited},
                   {"presentation_frames",
                    presentationStats.PresentationFrames},
                   {"guest_refreshes_scheduled",
                    presentationStats.GuestRefreshes},
                   {"deferred_guest_refresh_observations",
                    presentationStats.DeferredGuestRefreshObservations},
                   {"guest_refreshes_dropped",
                    presentationStats.DroppedGuestRefreshes},
                   {"batched_presentation_frames",
                    presentationStats.BatchedPresentationFrames},
                   {"maximum_guest_refresh_batch",
                    presentationStats.MaximumGuestRefreshBatch},
                   {"guest_refresh_batch_limit",
                    Sm3dlNativeGame::kMaximumGuestRefreshesPerPresentation},
                   {"maximum_deferred_guest_refreshes",
                    presentationStats.MaximumDeferredGuestRefreshes},
                   {"deferred_guest_refresh_limit",
                    Sm3dlNativeGame::kMaximumDeferredGuestRefreshes},
                    {"step_seconds", contract.StepSeconds},
                    {"native_update_rate", contract.NativeUpdateRate},
                    {"native_step_scale", contract.NativeStepScale},
                    {"logical_frame_delta", contract.LogicalFrameDelta},
                    {"simulation_tick", time.SimulationTick},
                    {"previous_logical_frame",
                     time.PreviousLogicalFrame},
                    {"current_logical_frame", time.CurrentLogicalFrame},
                    {"logical_frame_index", time.LogicalFrameIndex},
                    {"crossed_logical_frame", time.CrossedLogicalFrame},
                    {"a32_update_rate", contract.A32UpdateRate},
                    {"a32_update_rate_exact", contract.A32UpdateRateExact},
                    {"visual_interpolation_allowed",
                     contract.VisualInterpolationAllowed},
                    {"visual_interpolation_active",
                     visualInterpolationEnabled},
                    {"visual_interpolation_mode",
                     Fast::Sm3dl::NativeVisualInterpolationModeName(
                         frameCompositionPolicy.Interpolation)},
                    {"visual_sample_multiplier",
                     frameCompositionPolicy.FixedSampleMultiplier},
                    {"visual_sample_cadence",
                     {{"fixed_multiplier",
                       visualSampleCadence.FixedSampleMultiplier()},
                      {"new_source_frames",
                       cadenceStats.NewSourceFrames},
                      {"repeated_samples",
                       cadenceStats.RepeatedSamples},
                      {"clamped_repeated_samples",
                       cadenceStats.ClampedRepeatedSamples},
                      {"last_sample_ordinal",
                       cadenceStats.SampleOrdinal}}},
                    {"visual_presentation_rate_hz",
                     frameCompositionPolicy.TargetPresentationRateHz != 0U
                         ? nlohmann::json(
                               frameCompositionPolicy.TargetPresentationRateHz)
                         : nlohmann::json(nullptr)},
                    {"visual_continuity_epoch", visualContinuityEpoch},
                    {"compatibility_island",
                     contract.Mode ==
                             Sm3dlNativeGame::GameplayTimingMode::Enhanced60
                         ? nlohmann::json("a32_gameplay_owner_graph")
                         : nlohmann::json(nullptr)},
                    {"game_state_updates_observed",
                     stats.GameStateUpdatesObserved},
                   {"update_rate_writes", stats.UpdateRateWrites},
                   {"frame_pacing_commits_observed",
                    stats.FramePacingCommitsObserved},
                   {"frame_pacing_frames_observed",
                    stats.FramePacingFramesObserved},
                   {"frame_pacing_writes", stats.FramePacingWrites},
                   {"frame_pacing_decisions_observed",
                    stats.FramePacingDecisionsObserved},
                   {"frame_pacing_deadline_writes",
                    stats.FramePacingDeadlineWrites},
                   {"read_failures", stats.ReadFailures},
                   {"write_failures", stats.WriteFailures},
                   {"last_game_state_address", stats.LastGameStateAddress},
                   {"last_time_state_address", stats.LastTimeStateAddress},
                   {"last_observed_update_rate",
                    stats.HasObservedUpdateRate
                        ? nlohmann::json(stats.LastObservedUpdateRate)
                        : nlohmann::json(nullptr)},
                   {"last_frame_pacing_state_address",
                    stats.LastFramePacingStateAddress},
                   {"last_observed_maximum_interval",
                    stats.HasObservedFramePacing
                        ? nlohmann::json(stats.LastObservedMaximumInterval)
                        : nlohmann::json(nullptr)},
                   {"last_observed_interval",
                    stats.HasObservedFramePacing
                        ? nlohmann::json(stats.LastObservedInterval)
                        : nlohmann::json(nullptr)},
                   {"last_observed_deadline",
                    stats.HasObservedFramePacing
                        ? nlohmann::json(stats.LastObservedDeadline)
                        : nlohmann::json(nullptr)},
                   {"last_observed_vsync_counter",
                    stats.HasObservedFramePacing
                        ? nlohmann::json(stats.LastObservedVsyncCounter)
                        : nlohmann::json(nullptr)},
               };
             }()},
            {"frame_boundary",
             [&]() -> nlohmann::json {
               const auto *provider = widescreenProjection.FrameBoundary;
               if (provider == nullptr) {
                 return nullptr;
               }
               const auto &stats = provider->Stats();
               return {
                   {"source", Sm3dlNativeGame::FrameBoundarySourceName(
                                  provider->Source())},
                   {"boundaries", stats.Boundaries},
                   {"vblanks", stats.VBlanks},
                   {"boundaries_per_vblank", stats.BoundariesPerVBlank()},
                   {"minimum_interval_vblanks", stats.MinimumIntervalVBlanks},
                   {"maximum_interval_vblanks", stats.MaximumIntervalVBlanks},
                   {"interval_histogram_1_2_3_4_5plus",
                    stats.IntervalHistogram},
                   {"set_buffer_swap_commits", stats.SetBufferSwapCommits},
                   {"shared_memory_commits", stats.SharedMemoryCommits},
               };
             }()},
            {"temporal_event_ledger",
             [&]() {
               const auto &stats = temporalEventLedger.Stats();
               nlohmann::json events = nlohmann::json::array();
               for (const auto &event : temporalEventLedger.Events()) {
                 events.push_back({
                     {"sequence", event.Sequence},
                     {"simulation_tick", event.SimulationTick},
                     {"logical_frame", event.LogicalFrame},
                     {"logical_frame_index", event.LogicalFrameIndex},
                     {"kind",
                      std::string(
                          Sm3dlNativeGame::NativeTemporalEventKindName(
                              event.Kind))},
                     {"subject_address", event.SubjectAddress},
                     {"previous_value", event.PreviousValue},
                     {"current_value", event.CurrentValue},
                 });
               }
               return nlohmann::json{
                   {"enabled", launch.ExtendedDiagnostics},
                   {"source", "a32_player_semantic_transition_probe"},
                   {"player_observations", stats.PlayerObservations},
                   {"player_identity_changes",
                    stats.PlayerIdentityChanges},
                   {"events_observed", stats.EventsObserved},
                   {"events_recorded", stats.EventsRecorded},
                   {"events_dropped", stats.EventsDropped},
                   {"baseline_fingerprint",
                    stats.BaselineFingerprint},
                   {"event_fingerprint", stats.EventFingerprint},
                   {"events", std::move(events)},
               };
             }()},
            {"player_timing",
             [&]() {
               const auto &stats = playerTimingProbe.Stats();
               nlohmann::json state = nullptr;
               if (playerTimingSnapshot.has_value()) {
                 const auto &player = *playerTimingSnapshot;
                 state = {
                     {"player_address", player.PlayerAddress},
                     {"play_state_address", player.PlayStateAddress},
                     {"time_state_address", player.TimeStateAddress},
                     {"world_position",
                      {player.WorldX, player.WorldY, player.WorldZ}},
                     {"velocity",
                      {player.VelocityX, player.VelocityY, player.VelocityZ}},
                     {"actor_speed", player.ActorSpeed},
                     {"player_speed", player.PlayerSpeed},
                     {"floor_height", player.FloorHeight},
                     {"underwater_timer", player.UnderwaterTimer},
                     {"melee_weapon_action_timer",
                      player.MeleeWeaponActionTimer},
                     {"melee_weapon_combo_state",
                      player.MeleeWeaponComboState},
                     {"item_action_state_or_burn_timer",
                      player.ItemActionStateOrBurnTimer},
                     {"ledge_climb_type", player.LedgeClimbType},
                     {"ledge_climb_delay_timer",
                      player.LedgeClimbDelayTimer},
                     {"textbox_button_cooldown_timer",
                      player.TextboxButtonCooldownTimer},
                     {"damage_flicker_animation_counter",
                      player.DamageFlickerAnimationCounter},
                     {"damage_run_timer", player.DamageRunTimer},
                     {"item_action_cooldown_timer",
                      player.ItemActionCooldownTimer},
                     {"collision_sfx_cooldown_timer",
                      player.CollisionSfxCooldownTimer},
                     {"invincibility_timer", player.InvincibilityTimer},
                     {"floor_type_timer", player.FloorTypeTimer},
                     {"previous_floor_type", player.PreviousFloorType},
                     {"respawn_damage_state",
                      player.RespawnDamageState},
                     {"random_turn_state", player.RandomTurnState},
                     {"random_turn_timer", player.RandomTurnTimer},
                     {"attention_persistence_counter",
                      player.AttentionPersistenceCounter},
                     {"fairy_revive_grace_timer",
                      player.FairyReviveGraceTimer},
                     {"shape_yaw", player.ShapeYaw},
                     {"background_check_flags", player.BackgroundCheckFlags},
                     {"action_function", player.ActionFunction},
                     {"state_flags_1", player.StateFlags1},
                     {"state_flags_2", player.StateFlags2},
                     {"animation_resource", player.AnimationResource},
                     {"animation_frame", player.AnimationFrame},
                     {"animation_play_speed", player.AnimationPlaySpeed},
                     {"animation_start_frame", player.AnimationStartFrame},
                     {"animation_end_frame", player.AnimationEndFrame},
                     {"animation_mode", player.AnimationMode},
                     {"time_state_update_rate", player.TimeStateUpdateRate},
                 };
               }
               return nlohmann::json{
                   {"source", "code_bin_player_update_layout"},
                   {"update_entries_observed", stats.UpdateEntriesObserved},
                   {"snapshots_captured", stats.SnapshotsCaptured},
                   {"read_failures", stats.ReadFailures},
                   {"last_error", playerTimingProbe.LastError()},
                   {"state", std::move(state)},
                   {"events_truncated",
                    widescreenProjection.PlayerTimingEventsTruncated},
                   {"events",
                    std::move(widescreenProjection.PlayerTimingEvents)},
               };
             }()},
            {"native_scene_view",
             [&]() {
               const auto &stats = sceneViewProbe.Stats();
               nlohmann::json state = nullptr;
               if (sceneViewSnapshot.has_value()) {
                 const auto &view = *sceneViewSnapshot;
                 state = {
                     {"serial", view.Serial},
                     {"play_state_address", view.PlayStateAddress},
                     {"guest_function", view.GuestFunction},
                     {"guest_return_address", view.GuestReturnAddress},
                     {"frustum",
                      {view.Left, view.Right, view.Bottom, view.Top,
                       view.NearPlane, view.FarPlane}},
                     {"eye", view.Eye},
                     {"at", view.At},
                     {"camera_available", view.CameraAvailable},
                 };
               }
               return nlohmann::json{
                   {"source",
                    "code_bin_mtx4x4_frustum_and_playstate_view"},
                   {"perspective_observations",
                    stats.PerspectiveObservations},
                   {"invalid_perspective_observations",
                    stats.InvalidPerspectiveObservations},
                   {"snapshots_captured", stats.SnapshotsCaptured},
                   {"read_failures", stats.ReadFailures},
                   {"published", publishedSceneViewCount},
                   {"last_error", sceneViewProbe.LastError()},
                   {"state", std::move(state)},
               };
             }()},
            {"hid_input",
             [&]() {
               const auto hid = hostServices.HidRuntimeProfile();
               const auto controls =
                   controlConfigRuntime->Snapshot().Config;
               return nlohmann::json{
                   {"controls_config",
                    controlConfigRuntime->Path().generic_string()},
                   {"controls_profile",
                    Sm3dlNativeGame::NativeControlProfileName(
                        controls.Profile)},
                   {"native_aim_source",
                    Sm3dlNativeGame::NativeMotionSourceName(
                        controls.NativeAimSource)},
                   {"free_camera_source",
                    Sm3dlNativeGame::NativeMotionSourceName(
                        controls.FreeCameraSource)},
                   {"gameplay_mouse_owned",
                    nativeControlPollingState.GameplayMouseOwned},
                   {"mouse_polling", {
                       {"eligible", nativeControlPollingState.MouseEligiblePolls},
                       {"released", nativeControlPollingState.MouseReleasedPolls},
                       {"host_ui", nativeControlPollingState.MouseHostUiPolls},
                       {"native_ui", nativeControlPollingState.MouseNativeUiPolls},
                       {"capture_transitions", nativeControlPollingState.MouseCaptureTransitions},
                       {"movement", nativeControlPollingState.MouseMovementPolls}}},
                   {"timeline_enabled", inputTimeline.Enabled()},
                   {"timeline_path",
                    inputTimeline.SourcePath().generic_string()},
                   {"timeline_segments", inputTimeline.SegmentCount()},
                   {"timeline_frame_origin",
                    Sm3dlNativeGame::NativeA32InputTimelineFrameOriginName(
                        inputTimeline.FrameOrigin())},
                   {"sampled_host_frames", inputDiagnostics.SampledFrameCount},
                   {"scripted_host_frames",
                    inputDiagnostics.ScriptedFrameCount},
                   {"active_segment_host_frames",
                    inputDiagnostics.ActiveSegmentFrameCount},
                   {"button_host_frames", inputDiagnostics.ButtonFrameCount},
                   {"circle_pad_host_frames",
                    inputDiagnostics.CirclePadFrameCount},
                   {"touch_host_frames", inputDiagnostics.TouchFrameCount},
                   {"start_edges_observed",
                    nativeCandidateDispatch.StartButtonLatch.ObservedPresses},
                   {"start_short_presses_recovered",
                    nativeCandidateDispatch.StartButtonLatch
                        .RecoveredShortPresses},
                   {"start_edge_pending",
                    nativeCandidateDispatch.StartButtonLatch.PendingPressed},
                   {"shared_memory_mapped", hid.SharedMemoryMapped},
                   {"samples_written", hid.SamplesWritten},
                   {"accelerometer_samples_written",
                    hid.AccelerometerSamplesWritten},
                   {"gyroscope_samples_written",
                    hid.GyroscopeSamplesWritten},
                   {"event_batches_signaled", hid.EventBatchesSignaled},
                   {"last_sample_tick", hid.LastSampleTick},
                   {"last_buttons", hid.LastButtons},
                   {"last_additions", hid.LastAdditions},
                   {"last_removals", hid.LastRemovals},
                   {"last_circle_pad_x", hid.LastCirclePadX},
                   {"last_circle_pad_y", hid.LastCirclePadY},
                   {"next_pad_index", hid.NextPadIndex},
                   {"last_accelerometer", hid.LastAccelerometer},
                   {"last_gyroscope", hid.LastGyroscope},
                   {"next_accelerometer_index",
                    hid.NextAccelerometerIndex},
                   {"next_gyroscope_index",
                    hid.NextGyroscopeIndex},
                   {"native_consumer",
                    {{"samples", inputConsumerDiagnostics.Samples},
                     {"read_failures", inputConsumerDiagnostics.ReadFailures},
                     {"held_frames", inputConsumerDiagnostics.HeldFrames},
                     {"pressed_frames", inputConsumerDiagnostics.PressedFrames},
                     {"released_frames",
                      inputConsumerDiagnostics.ReleasedFrames},
                     {"last_held", inputConsumerDiagnostics.LastHeld},
                     {"last_pressed", inputConsumerDiagnostics.LastPressed},
                     {"last_released", inputConsumerDiagnostics.LastReleased},
                     {"last_raw_current",
                      inputConsumerDiagnostics.LastRawCurrent},
                     {"last_raw_previous",
                      inputConsumerDiagnostics.LastRawPrevious},
                     {"transitions",
                      std::move(inputConsumerDiagnostics.Transitions)}}},
               };
             }()},
            {"dsp_audio",
             {{"enabled", !launch.DisableAudio},
              {"host_output_enabled", !launch.DisableAudio},
              {"guest_dsp_processing_enabled", true},
              {"frames_mixed", dspStats.FramesMixed},
              {"frames_processed", dspStats.FramesMixed},
              {"frames_suppressed", dspStats.FramesSuppressed},
              {"stereo_samples_mixed", dspStats.SamplesMixed},
              {"nonzero_channel_samples", dspStats.NonzeroSamples},
              {"peak_magnitude", dspStats.PeakMagnitude},
              {"pcm_fnv1a64", dspStats.PcmFnv1a64},
              {"pcm_continuity", pcmContinuityDiagnostics.ToJson()},
              {"pcm_dump",
               {{"enabled", !launch.AudioPcmDumpPath.empty()},
                {"path", launch.AudioPcmDumpPath.string()},
                {"channel_samples", pcmDumpSamples.size()}}},
              {"output_initialized",
               audioPlayer != nullptr && audioPlayer->IsInitialized()},
              {"output_sample_rate",
               audioPlayer != nullptr ? audioPlayer->GetSampleRate() : 0},
              {"output_frame_samples",
               audioPlayer != nullptr ? audioPlayer->GetSampleLength() : 0},
              {"output_underruns",
               audioPlayer != nullptr ? audioPlayer->OutputUnderruns() : uint64_t{0}},
              {"output_queue",
               {{"observed", audioOutputDiagnostics.HasBufferObservation},
                {"primed", audioOutputDiagnostics.Primed},
                {"submit_calls", audioOutputDiagnostics.SubmitCalls},
                {"requested_frames", audioOutputDiagnostics.RequestedFrames},
                {"maximum_submit_gap_seconds",
                 audioOutputDiagnostics.MaximumSubmitGapSeconds},
                {"submit_gap_events",
                 std::move(audioOutputDiagnostics.SubmitGapEvents)},
                {"short_growth_submissions",
                 audioOutputDiagnostics.ShortGrowthSubmissions},
                {"estimated_shortfall_frames",
                 audioOutputDiagnostics.EstimatedShortfallFrames},
                {"starvation_observations",
                 audioOutputDiagnostics.StarvationObservations},
                {"starvation_events",
                 std::move(audioOutputDiagnostics.StarvationEvents)},
                {"minimum_buffered_before",
                 audioOutputDiagnostics.MinimumBufferedBefore},
                {"maximum_buffered_before",
                 audioOutputDiagnostics.MaximumBufferedBefore},
                {"minimum_buffered_after",
                 audioOutputDiagnostics.MinimumBufferedAfter},
                {"maximum_buffered_after",
                 audioOutputDiagnostics.MaximumBufferedAfter},
                {"desired_buffered", audioPlayer != nullptr
                                         ? audioPlayer->GetDesiredBuffered()
                                         : 0}}}}},
            {"draws_submitted", picaStats.DrawCount},
            {"refreshes_with_native_draws", picaStats.RefreshesWithNativeDraws},
            {"display_transfers_submitted", picaStats.DisplayTransferCount},
            // A generic title's lower screen in a corner (two-screen mode):
            // transfers found for its framebuffer, pictures shown, and
            // frames whose transfer had no executed sample yet.
            {"lower_screen_transfer_hits", picaStats.BottomScreenTransferHitCount},
            {"lower_screen_pictures", picaStats.BottomScreenPictureInPictureCount},
            {"lower_screen_snapshot_misses", picaStats.BottomScreenSnapshotMissCount},
            {"gpu_completions_queued", 0},
            {"pica_completions_recorded", picaStats.RecordedCompletionCount},
            {"p3d_completions_delivered", picaStats.CompletedP3dCount},
            {"ppf_completions_delivered", picaStats.CompletedPpfCount},
            {"pending_gpu_completions", 0},
            {"pica_drain_passes", picaStats.PicaDrainPassCount},
            {"maximum_pica_drain_passes_per_refresh",
             picaStats.MaximumPicaDrainPassesPerRefresh},
            {"pending_draws", submissionQueue.PendingDraws().size()},
            {"pending_completion_markers",
             submissionQueue.PendingCompletions().size()},
            {"pending_display_transfers",
             submissionQueue.PendingDisplayTransfers().size()},
            {"process_run_kind", static_cast<uint32_t>(processResult.Kind)},
            {"ui_profile",
             Sm3dlNativeGame::Sm3dlUiProfileName(launch.UiProfile)},
            {"graphics_settings",
             {{"configuration_path", launch.Host.ConfigurationPath},
              {"preset", static_cast<std::uint32_t>(
                             graphicsSettings.Preset)},
              {"frame_rate_mode",
               static_cast<std::uint32_t>(
                   graphicsSettings.FrameRate)},
              {"fov_multiplier", graphicsSettings.FovMultiplier},
              {"toon_mode",
               static_cast<std::uint32_t>(
                   graphicsSettings.Effects.Toon)},
              {"directional_shadows",
               {{"enabled",
                 directionalShadows.Mode ==
                     Fast::Sm3dl::DirectionalShadowMode::
                         VirtualShadowMaps},
                {"mode",
                 static_cast<std::uint32_t>(
                     directionalShadows.Mode)},
                {"resolution", directionalShadows.Resolution},
                {"maximum_distance",
                 directionalShadows.MaximumDistance},
                {"depth_bias_constant",
                 directionalShadows.DepthBiasConstant},
                {"depth_bias_slope",
                 directionalShadows.DepthBiasSlope},
                {"strength", directionalShadows.Strength},
                {"pcf_radius", directionalShadows.PcfRadius}}}}},
            {"process_state_fingerprint", process.StateFingerprint()},
            {"memory_state_fingerprint", process.Memory().StateFingerprint()},
            {"memory_content_fingerprint",
             process.Memory().ContentFingerprint()},
            {"system_ticks", hostServices.SystemTicks()},
            {"lcd_force_black", hostServices.LcdForceBlack()},
            {"top_framebuffer", std::move(topFramebuffer)},
            {"bottom_framebuffer", std::move(bottomFramebuffer)},
            {"display_transfer_events", std::move(displayTransferEvents)},
            {"draw_events", std::move(drawEvents)},
            {"recent_svc_events", std::move(recentSvcEvents)},
            {"filesystem_svc_events", std::move(filesystemSvcEvents)},
            {"ipc_svc_events", std::move(ipcSvcEvents)},
            {"last_svc_by_thread", std::move(lastThreadSvcEvents)},
            {"threads", std::move(threads)},
            {"screenshot_written", screenshotState.Written},
            {"visual_interpolation",
             {{"snapshot_replay_enabled", visualInterpolationEnabled},
              {"cross_frame_history_enabled", visualInterpolationEnabled},
              {"direct_current_frames_presented",
               visualStats.DirectFramesPresented},
              {"reused_snapshot_presentations",
               visualStats.ReusedSnapshotPresentations},
              {"selected_top_transfers", picaStats.SelectedTopTransferCount},
              {"complete_snapshots", visualStats.SnapshotCount},
              {"transitions", visualStats.TransitionCount},
              {"matched_draws", visualStats.MatchedDrawCount},
              {"strict_unique_matched_draws",
               visualStats.StrictUniqueMatchedDrawCount},
              {"strict_ordinal_matched_draws",
               visualStats.StrictOrdinalMatchedDrawCount},
              {"structural_ordinal_matched_draws",
               visualStats.StructuralOrdinalMatchedDrawCount},
              {"pipeline_ordinal_matched_draws",
               visualStats.PipelineOrdinalMatchedDrawCount},
              {"changed_continuous_draws", visualStats.ChangedContinuousDrawCount},
              {"changed_per_instance_vertex_draws",
               visualStats.ChangedPerInstanceVertexDrawCount},
              {"changed_per_vertex_draws", visualStats.ChangedPerVertexDrawCount},
              {"ambiguous_previous_draws", visualStats.AmbiguousPreviousDrawCount},
              {"ambiguous_current_draws", visualStats.AmbiguousCurrentDrawCount},
              {"unmatched_previous_draws", visualStats.UnmatchedPreviousDrawCount},
              {"unmatched_current_draws", visualStats.UnmatchedCurrentDrawCount},
              {"samples_presented", visualStats.SamplesPresented},
              {"discontinuities", visualStats.DiscontinuityCount},
              {"namespace_resynchronizations", visualStats.NamespaceResyncCount},
              {"sample_draws", visualStats.SampleDrawCount},
              {"interpolated_draws", visualStats.InterpolatedDrawCount},
              {"interpolated_per_instance_vertex_draws",
               visualStats.InterpolatedPerInstanceVertexDrawCount},
              {"interpolated_per_vertex_draws",
               visualStats.InterpolatedPerVertexDrawCount},
              {"matching_seconds",
               visualInterpolationTiming.MatchingNanoseconds * 1.0e-9},
              {"analysis_seconds",
               visualInterpolationTiming.AnalysisNanoseconds * 1.0e-9},
              {"sampling_seconds",
               visualInterpolationTiming.SamplingNanoseconds * 1.0e-9},
              {"pending_draws",
               picaPresentationScheduler.PendingDrawCount()},
              {"execution_scheduler",
               [&]() {
                 const auto &stats = picaPresentationScheduler.Stats();
                 const auto &timings = picaPresentationScheduler.Timings();
                 const double measuredSeconds =
                     timings.ValidationSeconds +
                     timings.CompositionPublicationSeconds +
                     timings.DrawPreparationSeconds +
                     timings.DrawSubmissionSeconds +
                     timings.MemoryFillSeconds +
                     timings.SnapshotTransferSeconds +
                     timings.PresentTransferSeconds;
                 return nlohmann::json{
                     {"produced_guest_draws", stats.ProducedGuestDraws},
                     {"captured_memory_fills", stats.CapturedMemoryFills},
                     {"captured_display_transfers",
                      stats.CapturedDisplayTransfers},
                     {"completed_visual_frames",
                      stats.CompletedVisualFrames},
                     {"superseded_visual_frames",
                      stats.SupersededVisualFrames},
                     {"selected_draws", stats.SelectedDraws},
                     {"executed_draws", stats.ExecutedDraws},
                     {"prepared_draws", stats.PreparedDraws},
                     {"interpolated_draws", stats.InterpolatedDraws},
                     {"execution_lists", stats.ExecutionLists},
                     {"current_frame_lists", stats.CurrentFrameLists},
                     {"native_frame_lists", stats.NativeFrameLists},
                     {"interpolated_frame_lists",
                      stats.InterpolatedFrameLists},
                     {"repeated_frame_lists", stats.RepeatedFrameLists},
                     {"dependency_flushes", stats.DependencyFlushes},
                     {"memory_fills_executed",
                      stats.MemoryFillsExecuted},
                     {"display_snapshots_executed",
                      stats.DisplaySnapshotsExecuted},
                     {"presented_transfers", stats.PresentedTransfers},
                     {"reused_snapshots", stats.ReusedSnapshots},
                     {"duplicate_draw_attempts",
                      stats.DuplicateDrawAttempts},
                     {"redundant_top_snapshot_copies_avoided",
                      stats.RedundantTopSnapshotCopiesAvoided},
                     {"composition_sequences_published",
                      stats.CompositionSequencesPublished},
                     {"composition_draw_references_published",
                      stats.CompositionDrawReferencesPublished},
                     {"composition_publication_failures",
                      stats.CompositionPublicationFailures},
                     {"resets", stats.Resets},
                     {"timing_enabled", timings.Enabled},
                     {"execute_seconds", timings.ExecuteSeconds},
                     {"validation_seconds", timings.ValidationSeconds},
                     {"composition_publication_seconds",
                      timings.CompositionPublicationSeconds},
                     {"draw_preparation_seconds",
                      timings.DrawPreparationSeconds},
                     {"draw_submission_seconds",
                      timings.DrawSubmissionSeconds},
                     {"draw_uniform_packing_seconds",
                      timings.DrawUniformPackingSeconds},
                     {"draw_view_construction_seconds",
                      timings.DrawViewConstructionSeconds},
                     {"draw_backend_submission_seconds",
                      timings.DrawBackendSubmissionSeconds},
                     {"memory_fill_seconds", timings.MemoryFillSeconds},
                     {"snapshot_transfer_seconds",
                      timings.SnapshotTransferSeconds},
                     {"present_transfer_seconds",
                      timings.PresentTransferSeconds},
                     {"present_existing_seconds",
                      timings.PresentExistingSeconds},
                     {"execute_overhead_seconds",
                      std::max(0.0,
                               timings.ExecuteSeconds - measuredSeconds)},
                 };
               }()},
              {"recent_transitions", std::move(visualTransitionEvents)}}},
            {"widescreen_projection",
             {{"native_aspect",
               widescreenProjection.Projection.Presentation.NativeAspect},
              {"output_aspect",
               widescreenProjection.Projection.Presentation.OutputAspect},
              {"aspect_extension",
               static_cast<std::uint32_t>(
                   widescreenProjection.Projection.Presentation.Extension)},
              {"horizontal_expansion",
               widescreenProjection.Projection.Presentation
                   .HorizontalFovExpansion},
              {"vertical_expansion",
               widescreenProjection.Projection.Presentation
                   .VerticalFovExpansion},
              {"fov_multiplier",
               widescreenProjection.Projection.FovMultiplier},
              {"frustum_calls",
               widescreenProjection.Projection.FrustumCalls},
              {"orthographic_calls",
               widescreenProjection.Projection.OrthographicCalls},
              {"callsites", std::move(projectionCallsites)}}},
            {"a32_block_profile",
             {{"enabled", launch.ProfileA32Blocks},
              {"sample_rate_denominator", 64},
              {"block_entries", widescreenProjection.BlockEntries},
              {"total_samples", totalBlockSampleCount},
              {"reported_samples", blockSampleCount},
              {"blocks", std::move(sampledBlockEntries)}}},
            {"compiled_functions",
              [&]() {
                const auto stats =
                    Sm3dlNativeGame::GetSm3dlCompiledFunctionStats();
                nlohmann::json externalTargets = nlohmann::json::array();
                for (const auto& target :
                     Sm3dlNativeGame::GetSm3dlWholeAotExternalTargets()) {
                  externalTargets.push_back({
                      {"entry", target.Entry},
                      {"calls", target.Calls},
                      {"manual_compiled_calls", target.ManualCompiledCalls},
                      {"timing_samples", target.TimingSamples},
                      {"estimated_seconds",
                       target.TimingSampleNanoseconds * 64.0e-9},
                  });
                }
                const auto massAotStats =
                    Sm3dlNativeGame::GetSm3dlMassAotStats();
                return nlohmann::json{
                    {"enabled", !launch.DisableCompiledFunctions},
                    {"mass_aot_enabled",
                    !launch.DisableCompiledFunctions &&
                        !launch.DisableMassAot &&
                        Sm3dlNativeGame::Sm3dlMassAotAvailable()},
                   {"mass_aot_entry_points",
                    Sm3dlNativeGame::Sm3dlMassAotBlockEntryPoints().size()},
                   {"mass_aot_excluded_boundary_entries",
                    Sm3dlNativeGame::Sm3dlMassAotExcludedBoundaryCount()},
                   {"mass_aot_calls", massAotStats.Calls},
                   {"mass_aot_blocks", massAotStats.Blocks},
                   {"mass_aot_region_exits", massAotStats.RegionExits},
                   {"mass_aot_svc_exits", massAotStats.SvcExits},
                   {"mass_aot_block_limit_exits", massAotStats.BlockLimitExits},
                   {"mass_aot_memory_faults", massAotStats.MemoryFaults},
                   {"mass_aot_missing_blocks", massAotStats.MissingBlocks},
                   {"mass_aot_fallback_exits", massAotStats.FallbackExits},
                   {"mass_aot_unsupported_exits",
                    massAotStats.UnsupportedExits},
                   {"whole_aot_available", wholeAotAvailable},
                   {"whole_aot_requested",
                    !launch.DisableCompiledFunctions &&
                        !launch.DisableWholeAot},
                   {"whole_aot_enabled", enableWholeAot},
                   {"manual_compiled_functions_enabled",
                    !launch.DisableCompiledFunctions &&
                    enableManualCompiledFunctions},
                   {"entry_points",
                    Sm3dlNativeGame::Sm3dlCompiledFunctionEntryPoints(
                        enableWholeAot,
                        enableCompiledFunctions &&
                            enableManualCompiledFunctions)
                        .size()},
                   {"calls", stats.Calls},
                   {"bytes_processed", stats.BytesProcessed},
                   {"retained_arm_fallbacks", stats.RetainedArmFallbacks},
                   {"memcpy_overlap_fallbacks", stats.MemcpyOverlapFallbacks},
                   {"memcpy_overlap_bytes", stats.MemcpyOverlapBytes},
                   {"memcpy_destination_after_source_fallbacks",
                    stats.MemcpyDestinationAfterSourceFallbacks},
                    {"memcpy_destination_before_source_fallbacks",
                     stats.MemcpyDestinationBeforeSourceFallbacks},
                    {"mtx3x4_fast_calls", stats.Mtx3x4FastCalls},
                    {"mtx3x4_soft_calls", stats.Mtx3x4SoftCalls},
                    {"mtx3x4_validation_calls",
                     stats.Mtx3x4ValidationCalls},
                    {"mtx3x4_value_mismatches",
                     stats.Mtx3x4ValueMismatches},
                    {"mtx3x4_flag_mismatches",
                     stats.Mtx3x4FlagMismatches},
                    {"whole_aot_calls", stats.WholeAotCalls},
                   {"whole_aot_direct_calls", stats.WholeAotDirectCalls},
                   {"whole_aot_indirect_calls", stats.WholeAotIndirectCalls},
                   {"whole_aot_resolved_indirect_calls",
                    stats.WholeAotResolvedIndirectCalls},
                    {"whole_aot_external_calls", stats.WholeAotExternalCalls},
                    {"whole_aot_external_targets",
                     std::move(externalTargets)},
                    {"whole_aot_svc_exits", stats.WholeAotSvcExits},
                   {"whole_aot_block_budget", launch.WholeAotBlockBudget},
                   {"whole_aot_block_limit_exits",
                    stats.WholeAotBlockLimitExits},
                   {"whole_aot_memory_faults", stats.WholeAotMemoryFaults},
                   {"whole_aot_unsupported_exits",
                    stats.WholeAotUnsupportedExits},
               };
             }()},
            {"true_aot_blocks",
             [&]() {
               const auto stats = Sm3dlNativeGame::GetSm3dlTrueAotBlockStats();
               return nlohmann::json{
                   {"enabled", !launch.DisableCompiledFunctions &&
                                   !launch.DisableTrueAotBlocks},
                   {"entry_points",
                    Sm3dlNativeGame::Sm3dlTrueAotBlockEntryPoints().size()},
                   {"calls", stats.Calls},
                   {"iterations", stats.Iterations},
                   {"memory_faults", stats.MemoryFaults},
               };
             }()},
            {"a32_runtime_profile",
             [&]() {
               const auto timing = process.TimingStats();
               const auto ctrTiming = hostServices.RuntimeProfile();
               const auto picaSubmissionTiming =
                   submissionQueue.RuntimeProfile();
               const auto picaBackend = api.GetNativePicaBackendStats();
               constexpr double nanosecondsToSeconds = 1.0e-9;
               const uint64_t candidateSampleNanoseconds =
                   nativeCandidateDispatch.CompiledSampleNanoseconds +
                   nativeCandidateDispatch.TrueAotSampleNanoseconds +
                   nativeCandidateDispatch.UnhandledSampleNanoseconds;
               nlohmann::json svcByImmediate = nlohmann::json::array();
               for (size_t immediate = 0;
                    immediate < timing.SvcCallsByImmediate.size();
                    ++immediate) {
                 if (timing.SvcCallsByImmediate[immediate] == 0U) {
                   continue;
                 }
                 svcByImmediate.push_back({
                     {"immediate", immediate},
                     {"calls", timing.SvcCallsByImmediate[immediate]},
                     {"seconds", timing.SvcNanosecondsByImmediate[immediate] *
                                     nanosecondsToSeconds},
                 });
               }
               const auto &ipcNameCounts = hostServices.IpcNameCounts();
               nlohmann::json ipcByName = nlohmann::json::array();
               for (const auto &[name, calls] : ipcNameCounts) {
                 ipcByName.push_back({
                     {"name", name},
                     {"calls", calls},
                 });
               }
               // GSP time by command kind (RequestDma ... CacheFlush, other).
               nlohmann::json gspCommandsById = nlohmann::json::array();
               {
                   static constexpr std::array<const char*, 7> kGspCommandNames{
                       "request_dma", "submit_command_list", "memory_fill",
                       "display_transfer", "texture_copy", "cache_flush",
                       "other"};
                   static_assert(kGspCommandNames.size() ==
                                 Sm3dlNativeGame::NativeA32CtrRuntimeProfile::kGspCommandSlots);
                   for (size_t slot = 0; slot < kGspCommandNames.size(); ++slot) {
                       if (ctrTiming.CommandPacketsById[slot] == 0U) {
                           continue;
                       }
                       gspCommandsById.push_back({
                           {"command", kGspCommandNames[slot]},
                           {"packets", ctrTiming.CommandPacketsById[slot]},
                           {"frontend_submit_seconds",
                            ctrTiming.FrontendSubmitNanosecondsById[slot] *
                                nanosecondsToSeconds},
                           {"finish_seconds",
                            ctrTiming.FinishNanosecondsById[slot] *
                                nanosecondsToSeconds},
                       });
                   }
               }
               const uint64_t measuredTriggerNanoseconds =
                   ctrTiming.CommandListReadNanoseconds +
                   ctrTiming.PicaFrontendSubmitNanoseconds;
               const uint64_t triggerPostNanoseconds =
                   ctrTiming.TriggerCommandQueueNanoseconds >
                           measuredTriggerNanoseconds
                       ? ctrTiming.TriggerCommandQueueNanoseconds -
                             measuredTriggerNanoseconds
                       : 0U;
               return nlohmann::json{
                   {"enabled", launch.ProfileA32Runtime},
                   {"sample_rate_denominator", kA32RuntimeSampleDenominator},
                   {"process_run_calls", timing.ProcessRunCalls},
                   {"dispatch_calls", timing.DispatchCalls},
                   {"dispatch_seconds",
                    timing.DispatchNanoseconds * nanosecondsToSeconds},
                   {"svc_calls", timing.SvcCalls},
                   {"svc_seconds",
                    timing.SvcNanoseconds * nanosecondsToSeconds},
                   {"svc_event_count", hostServices.SvcEventCount()},
                   {"svc_by_immediate", std::move(svcByImmediate)},
                   {"ipc_by_name", std::move(ipcByName)},
                   {"romfs_stream_open_calls",
                    ctrTiming.RomFsStreamOpenCalls},
                   {"romfs_read_calls", ctrTiming.RomFsReadCalls},
                   {"fs_unserved_requests", ctrTiming.FsUnservedRequests},
                   {"romfs_read_bytes", ctrTiming.RomFsReadBytes},
                   {"romfs_read_seconds",
                    ctrTiming.RomFsReadNanoseconds * nanosecondsToSeconds},
                   {"gsp_trigger_command_queue_calls",
                    ctrTiming.TriggerCommandQueueCalls},
                   {"gsp_trigger_command_queue_seconds",
                    ctrTiming.TriggerCommandQueueNanoseconds *
                        nanosecondsToSeconds},
                   {"gsp_command_packets", ctrTiming.CommandPackets},
                   {"gsp_command_list_bytes", ctrTiming.CommandListBytes},
                   {"gsp_command_list_read_seconds",
                    ctrTiming.CommandListReadNanoseconds *
                        nanosecondsToSeconds},
                   {"gsp_pica_frontend_submit_seconds",
                    ctrTiming.PicaFrontendSubmitNanoseconds *
                        nanosecondsToSeconds},
                   {"gsp_trigger_post_seconds",
                    triggerPostNanoseconds * nanosecondsToSeconds},
                   {"gsp_commands_by_id", std::move(gspCommandsById)},
                   {"pica_submission_draw_calls",
                    picaSubmissionTiming.DrawCalls},
                   {"pica_submission_total_seconds",
                    picaSubmissionTiming.TotalNanoseconds *
                        nanosecondsToSeconds},
                   {"pica_submission_packet_copy_seconds",
                    picaSubmissionTiming.PacketCopyNanoseconds *
                        nanosecondsToSeconds},
                   {"pica_submission_decode_seconds",
                    picaSubmissionTiming.DecodeNanoseconds *
                        nanosecondsToSeconds},
                   {"pica_submission_vertex_capture_seconds",
                    picaSubmissionTiming.VertexCaptureNanoseconds *
                        nanosecondsToSeconds},
                   {"pica_submission_texture_capture_seconds",
                    picaSubmissionTiming.TextureCaptureNanoseconds *
                        nanosecondsToSeconds},
                   {"pica_submission_enqueue_seconds",
                    picaSubmissionTiming.EnqueueNanoseconds *
                        nanosecondsToSeconds},
                   {"pica_submission_index_bytes",
                    picaSubmissionTiming.IndexBytes},
                   {"pica_submission_vertex_bytes",
                    picaSubmissionTiming.VertexBytes},
                   {"pica_submission_texture_bytes",
                    picaSubmissionTiming.TextureBytes},
                   {"pica_submission_texture_snapshot_cache_hits",
                    picaSubmissionTiming.TextureSnapshotCacheHits},
                   {"pica_submission_texture_snapshot_cache_misses",
                    picaSubmissionTiming.TextureSnapshotCacheMisses},
                   {"pica_submission_texture_snapshot_compared_bytes",
                    picaSubmissionTiming.TextureSnapshotComparedBytes},
                   {"pica_submission_texture_snapshot_copied_bytes",
                    picaSubmissionTiming.TextureSnapshotCopiedBytes},
                   {"pica_submission_geometry_snapshot_cache_hits",
                    picaSubmissionTiming.GeometrySnapshotCacheHits},
                   {"pica_submission_geometry_snapshot_cache_misses",
                    picaSubmissionTiming.GeometrySnapshotCacheMisses},
                   {"pica_submission_geometry_snapshot_version_hits",
                    picaSubmissionTiming.GeometrySnapshotVersionHits},
                   {"pica_submission_geometry_snapshot_version_misses",
                    picaSubmissionTiming.GeometrySnapshotVersionMisses},
                   {"pica_submission_geometry_snapshot_compared_bytes",
                    picaSubmissionTiming.GeometrySnapshotComparedBytes},
                   {"pica_submission_geometry_snapshot_copied_bytes",
                    picaSubmissionTiming.GeometrySnapshotCopiedBytes},
                   {"pica_backend_geometry_registry_hits",
                    picaBackend.GeometryRegistryHits},
                   {"pica_backend_stats_available",
                    picaBackend.Available},
                   {"pica_backend_geometry_cache_enabled",
                    picaBackend.GeometryCacheEnabled},
                   {"pica_backend_geometry_registry_misses",
                    picaBackend.GeometryRegistryMisses},
                   {"pica_backend_geometry_registry_updates",
                    picaBackend.GeometryRegistryUpdates},
                   {"pica_backend_geometry_registry_evictions",
                    picaBackend.GeometryRegistryEvictions},
                   {"pica_backend_geometry_registry_entries",
                    picaBackend.GeometryRegistryEntries},
                   {"pica_backend_geometry_persistent_draws",
                    picaBackend.GeometryPersistentDraws},
                   {"pica_backend_geometry_streaming_draws",
                    picaBackend.GeometryStreamingDraws},
                   {"pica_backend_geometry_persistent_uploads",
                    picaBackend.GeometryPersistentUploads},
                   {"pica_backend_geometry_persistent_upload_bytes",
                    picaBackend.GeometryPersistentUploadBytes},
                   {"pica_backend_geometry_streaming_uploads",
                    picaBackend.GeometryStreamingUploads},
                   {"pica_backend_geometry_streaming_upload_bytes",
                    picaBackend.GeometryStreamingUploadBytes},
                   {"pica_backend_uniform_uploads",
                    picaBackend.UniformUploads},
                   {"pica_backend_uniform_upload_bytes",
                    picaBackend.UniformUploadBytes},
                   {"fallback_calls", timing.FallbackCalls},
                   {"fallback_seconds",
                    timing.FallbackNanoseconds * nanosecondsToSeconds},
                   {"candidate_calls", nativeCandidateDispatch.Calls},
                   {"candidate_samples", nativeCandidateDispatch.Samples},
                   {"candidate_estimated_seconds",
                    candidateSampleNanoseconds * kA32RuntimeSampleDenominator *
                        nanosecondsToSeconds},
                   {"compiled_samples",
                    nativeCandidateDispatch.CompiledSamples},
                   {"compiled_estimated_seconds",
                    nativeCandidateDispatch.CompiledSampleNanoseconds *
                        kA32RuntimeSampleDenominator * nanosecondsToSeconds},
                   {"true_aot_samples", nativeCandidateDispatch.TrueAotSamples},
                   {"true_aot_estimated_seconds",
                    nativeCandidateDispatch.TrueAotSampleNanoseconds *
                        kA32RuntimeSampleDenominator * nanosecondsToSeconds},
                   {"unhandled_samples",
                    nativeCandidateDispatch.UnhandledSamples},
                   {"unhandled_estimated_seconds",
                    nativeCandidateDispatch.UnhandledSampleNanoseconds *
                        kA32RuntimeSampleDenominator * nanosecondsToSeconds},
               };
             }()},
            {"phase_timing",
             {{"slow_frames", [&]() {
                 constexpr const char* names[]{"guest", "frame_start", "host_frame_start", "input_poll",
                   "renderer_frame_start", "dsp_mix", "audio_output", "pica_submit", "pica_plan",
                   "pica_backend", "pica_diagnostics", "visual_presentation", "visual_replay", "present", "pacing_wait"};
                 auto samples = nlohmann::json::array();
                 for (const auto& sample : benchmark.SlowFrames.Samples()) {
                   nlohmann::json phases;
                   for (size_t i = 0; i < std::size(names); ++i) phases[names[i]] = sample.PhaseMilliseconds[i];
                   samples.push_back({{"frame", sample.Frame}, {"total_ms", sample.Milliseconds}, {"phases_ms", phases}});
                 }
                 return samples;
               }()},
              {"slow_frame_note", "Nested phases overlap; do not sum parent and child timers. Measured benchmark frames only."},
              {"guest_seconds", phaseTiming.GuestSeconds},
              {"frame_start_seconds", phaseTiming.FrameStartSeconds},
              {"host_frame_start_seconds", phaseTiming.HostFrameStartSeconds},
              {"input_poll_seconds", phaseTiming.InputPollSeconds},
              {"renderer_frame_start_seconds", phaseTiming.RendererFrameStartSeconds},
              {"dsp_mix_seconds", phaseTiming.DspMixSeconds},
              {"audio_output_seconds", phaseTiming.AudioOutputSeconds},
              {"pica_submit_seconds", phaseTiming.PicaSubmitSeconds},
              {"pica_plan_seconds", phaseTiming.PicaPlanSeconds},
              {"pica_backend_seconds", phaseTiming.PicaBackendSeconds},
              {"pica_diagnostics_seconds", phaseTiming.PicaDiagnosticsSeconds},
              {"visual_presentation_seconds",
               phaseTiming.VisualPresentationSeconds},
              {"visual_replay_seconds", phaseTiming.VisualReplaySeconds},
              {"present_seconds", phaseTiming.PresentSeconds},
              {"pacing_wait_seconds", phaseTiming.PacingWaitSeconds}}},
            {"shader_source_cache",
             {{"vertex_entries", shaderSourceCache.VertexSources.size()},
              {"vertex_structural_entries",
               shaderSourceCache.VertexStructuralStates.size()},
              {"vertex_hits", shaderSourceCache.VertexHits},
              {"vertex_misses", shaderSourceCache.VertexMisses},
              {"fragment_entries", shaderSourceCache.FragmentSources.size()},
              {"fragment_hits", shaderSourceCache.FragmentHits},
              {"fragment_misses", shaderSourceCache.FragmentMisses}}},
            {"authority", "sm3dl_a32_process_pica_vulkan"},
        });
  }
}

} // namespace Sm3dlA32Window
