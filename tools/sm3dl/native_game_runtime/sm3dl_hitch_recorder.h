#pragma once

#include "starboard_hitch_counters.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>

namespace Sm3dlNativeGame {

// Hitch log (logs/hitches.txt): each presentation that takes longer than
// `threshold` times the target interval becomes a line with what happened in
// that frame, to find the cause of each hitch (perf.txt only has 5 s
// averages). Runs on the render thread, at each presentation; it formats text
// only when there is a hitch.
enum class HitchCause : uint8_t { Shader, Textures, Logic, Render, Count };

inline const char *HitchCauseName(HitchCause cause) {
  switch (cause) {
  case HitchCause::Shader: return "shader";
  case HitchCause::Textures: return "texturas";
  case HitchCause::Logic: return "logica";
  case HitchCause::Render: return "render";
  default: return "?";
  }
}

struct HitchSample {
  double GuestMs = 0.0;    // game logic in the last game frame
  double GameBusyMs = 0.0; // game thread busy (without waiting for the renderer)
  uint64_t TexturesCreated = 0U; // accumulated backend counters
  uint64_t ProgramsLive = 0U;
  // Budget of one game step in ms; 0: the presented picture's target.
  double GameBudgetMs = 0.0;
  // Render-thread time the backend spent creating textures and loading
  // programs, and textures it decoded itself (the plan worker had not),
  // running totals (deko3d; 0 elsewhere). A hitch line gives their growth
  // since the previous picture: what a load stall is made of.
  uint64_t TextureCreateNanoseconds = 0U;
  uint64_t ProgramLoadNanoseconds = 0U;
  uint64_t TexturesDecodedOnRenderThread = 0U;
  const char *StageName = nullptr;
  // GetHitchFileReadCounters() at this picture (running totals).
  uint64_t FileReadCalls = 0U;
  uint64_t FileReadBytes = 0U;
  uint64_t FileReadNanoseconds = 0U;
  uint64_t BackgroundFileReadCalls = 0U;
  uint64_t BackgroundFileReadNanoseconds = 0U;
  // This picture's own cost (not running totals): the render thread busy
  // with it, the GPU's newest measured picture and the swap call. They tell
  // a "render" hitch made on the processor from one made on the GPU or in
  // the wait for the display.
  double RenderBusyMs = 0.0;
  double GpuMs = 0.0;
  double SwapMs = 0.0;
  // Refreshes the host gave the guest and sound frames it delivered
  // (running totals). In a long game frame they tell whether the sound
  // went on (about three sound frames a refresh) or waited for the game.
  uint64_t Refreshes = 0U;
  uint64_t SoundFrames = 0U;
  // Deferred draw-plan consumer late builds and shader GLSL generation
  // (running totals), plus whether an async console shader compile is active.
  uint64_t PlanConsumerBuildNanoseconds = 0U;
  uint64_t PlanConsumerLockWaitNanoseconds = 0U;
  uint64_t PlanConsumerBuilds = 0U;
  uint64_t ShaderGenNanoseconds = 0U;
  bool ShaderCompileActive = false;
  // Optional per-frame phase breakdown (ms) for fast hardware micro-hitch triage.
  double GxWorkMs = 0.0;
  double CaptureMs = 0.0;
  double UiOverlayMs = 0.0;
  double AcquireWaitMs = 0.0;
  // Optional extended telemetry (appended only when populated so default callers
  // and unit tests preserve exact legacy formatting).
  double PacerWaitMs = -1.0;
  float DrsScale = 0.0F;
  const char *FrameKindName = nullptr;
  bool TailLate = false;
  int8_t PrepassUsed = -1;
  uint32_t GuestTopEntryPc = 0U;
  uint32_t GuestTopExitPc = 0U;
  uint32_t GuestTopThreadPc = 0U;
  float GuestTopMs = 0.0F;
  uint32_t SvcTopImm = 0U;
  uint32_t SvcTopPc = 0U;
  float SvcTopMs = 0.0F;
};

// Format a timeline state-change marker for logs/hitches.txt so automated
// log analysis can attribute hitches and GPU-late frames to exact screens/modes.
[[nodiscard]] inline std::string FormatHitchMarker(uint64_t hostFrame,
                                                   double nowSeconds,
                                                   const char *event,
                                                   const char *detail) {
  char text[256];
  std::snprintf(text, sizeof(text),
                "marker frame=%llu t=%.3f event=%s detail=%s\n",
                static_cast<unsigned long long>(hostFrame), nowSeconds,
                (event != nullptr && event[0] != '\0') ? event : "?",
                (detail != nullptr && detail[0] != '\0') ? detail : "none");
  return std::string(text);
}

// A game frame with far fewer draws than the frames on either side of it:
// one picture with part of the scene missing. The line tells a frame the
// game sent short from one that was whole and lost on the way to the screen
// (the counts are those the game sent), and whether it went to the usual
// target, which a capture of the screen cannot tell.
struct SceneFrameNote {
  uint64_t Sequence = 0U;
  uint32_t Draws = 0U;
  uint32_t Fills = 0U;
  uint32_t Transfers = 0U;
  uint32_t InputAddress = 0U;
  uint32_t OutputAddress = 0U;
  // Game frames finished before this one and never shown.
  uint32_t Superseded = 0U;
};

class ThinFrameWatch {
public:
  // Frames with fewer draws than this on both sides are not a scene.
  static constexpr uint32_t kMinDraws = 40U;

  // The next shown game frame. Returns a line when the one before it had
  // less than 60% of the draws of both its neighbours.
  std::optional<std::string> Observe(const SceneFrameNote &frame) {
    std::optional<std::string> line;
    if (mCount == 2U) {
      const SceneFrameNote &before = mHistory[0];
      const SceneFrameNote &thin = mHistory[1];
      const uint32_t around = before.Draws < frame.Draws ? before.Draws : frame.Draws;
      if (around >= kMinDraws && static_cast<uint64_t>(thin.Draws) * 10U < static_cast<uint64_t>(around) * 6U) {
        char text[384];
        std::snprintf(text, sizeof(text),
                      "thin_frame seq=%llu draws=%u/%u/%u fills=%u/%u/%u transfers=%u/%u/%u "
                      "in=%08x/%08x/%08x out=%08x/%08x/%08x superseded=%u/%u/%u\n",
                      static_cast<unsigned long long>(thin.Sequence), before.Draws, thin.Draws, frame.Draws,
                      before.Fills, thin.Fills, frame.Fills, before.Transfers, thin.Transfers, frame.Transfers,
                      before.InputAddress, thin.InputAddress, frame.InputAddress, before.OutputAddress,
                      thin.OutputAddress, frame.OutputAddress, before.Superseded, thin.Superseded,
                      frame.Superseded);
        line.emplace(text);
        ++mTotal;
      }
      mHistory[0] = mHistory[1];
      mHistory[1] = frame;
    } else {
      mHistory[mCount++] = frame;
    }
    return line;
  }

  uint64_t Total() const { return mTotal; }

private:
  std::array<SceneFrameNote, 2U> mHistory{};
  uint8_t mCount = 0U;
  uint64_t mTotal = 0U;
};

class HitchRecorder {
public:
  // Textures created in one presentation that count as an upload burst.
  static constexpr uint64_t kTextureBurst = 8U;

  explicit HitchRecorder(double threshold = 1.5) : mThreshold(threshold) {}

  // Optional absolute threshold in milliseconds (e.g. 17.0 for 60 Hz micro-hitch
  // triage via config/hitch_threshold_ms). 0 restores the relative target*threshold rule.
  void SetThresholdMs(double thresholdMs) noexcept {
    mThresholdMs = thresholdMs > 0.0 ? thresholdMs : 0.0;
  }
  double ThresholdMs() const noexcept { return mThresholdMs; }

  // Micro-hitch frame buckets (>17.0 ms, >18.5 ms, >20.0 ms, >25.0 ms) always
  // tracked at O(1) cost per present so perf.txt exposes subtle 60 Hz blips.
  static constexpr std::array<double, 4U> kMicroBucketThresholdsMs{17.0, 18.5, 20.0, 25.0};
  // Rate-limit gpu_late lines when CPU dt_ms stays <= triggerMs so sustained
  // GPU overruns capture burst starts and periodic samples without flooding SD.
  static constexpr uint64_t kGpuLateMinIntervalFrames = 10U;
  const std::array<uint64_t, 4U> &MicroBuckets() const noexcept { return mMicroBuckets; }
  uint64_t GpuLateTotal() const noexcept { return mGpuLateTotal; }

  // A presentation at `nowSeconds`; targetMs = expected interval (33.3 at
  // 30 FPS). Returns the hitch line (or rate-limited gpu_late line), if any.
  std::optional<std::string> Observe(double nowSeconds, uint64_t hostFrame,
                                     double targetMs, const HitchSample &sample) {
    std::optional<std::string> line;
    if (mHasPrevious && targetMs > 0.0) {
      const double dtMs = (nowSeconds - mPreviousSeconds) * 1000.0;
      for (size_t i = 0U; i < kMicroBucketThresholdsMs.size(); ++i) {
        if (dtMs > kMicroBucketThresholdsMs[i]) {
          ++mMicroBuckets[i];
        }
      }
      const uint64_t textures = sample.TexturesCreated - mPrevious.TexturesCreated;
      const uint64_t programs = sample.ProgramsLive > mPrevious.ProgramsLive
                                    ? sample.ProgramsLive - mPrevious.ProgramsLive
                                    : 0U;
      const double triggerMs = mThresholdMs > 0.0 ? mThresholdMs : (targetMs * mThreshold);
      const bool hasStage = sample.StageName != nullptr && sample.StageName[0] != '\0';
      const bool hasKind = sample.FrameKindName != nullptr && sample.FrameKindName[0] != '\0';
      const auto appendExtended = [&](char *buf, size_t cap, int &n, bool includeGuestTop) {
        if (sample.PacerWaitMs >= 0.0 && static_cast<size_t>(n) < cap) {
          const int added = std::snprintf(
              buf + n, cap - static_cast<size_t>(n), " pacer_ms=%.2f", sample.PacerWaitMs);
          if (added > 0) n += added;
        }
        if (hasKind && static_cast<size_t>(n) < cap) {
          const int added = std::snprintf(
              buf + n, cap - static_cast<size_t>(n), " kind=%s", sample.FrameKindName);
          if (added > 0) n += added;
        }
        if (sample.DrsScale > 0.0F && static_cast<size_t>(n) < cap) {
          const int added = std::snprintf(
              buf + n, cap - static_cast<size_t>(n), " drs=%.2f",
              static_cast<double>(sample.DrsScale));
          if (added > 0) n += added;
        }
        if (sample.PrepassUsed >= 0 && static_cast<size_t>(n) < cap) {
          const int added = std::snprintf(
              buf + n, cap - static_cast<size_t>(n), " prepass=%d",
              static_cast<int>(sample.PrepassUsed));
          if (added > 0) n += added;
        }
        if (includeGuestTop) {
          if (sample.TailLate && static_cast<size_t>(n) < cap) {
            const int added = std::snprintf(
                buf + n, cap - static_cast<size_t>(n), " tail_late=1");
            if (added > 0) n += added;
          }
          if (sample.GuestTopMs >= 0.5F && static_cast<size_t>(n) < cap) {
            const int added = std::snprintf(
                buf + n, cap - static_cast<size_t>(n),
                " guest_top=%08x->%08x@%08x:%.2f",
                static_cast<unsigned>(sample.GuestTopEntryPc),
                static_cast<unsigned>(sample.GuestTopExitPc),
                static_cast<unsigned>(sample.GuestTopThreadPc),
                static_cast<double>(sample.GuestTopMs));
            if (added > 0) n += added;
          }
          if (sample.SvcTopMs >= 0.5F && static_cast<size_t>(n) < cap) {
            const int added = std::snprintf(
                buf + n, cap - static_cast<size_t>(n),
                " svc_top=0x%02x@%08x:%.2f",
                static_cast<unsigned>(sample.SvcTopImm),
                static_cast<unsigned>(sample.SvcTopPc),
                static_cast<double>(sample.SvcTopMs));
            if (added > 0) n += added;
          }
        }
      };
      if (dtMs > triggerMs) {
        if (sample.TailLate) {
          ++mGpuLateTotal;
        }
        const HitchCause cause = Classify(targetMs, sample, textures, programs);
        ++mCounts[static_cast<size_t>(cause)];
        ++mTotal;
        const auto grown = [](uint64_t now, uint64_t before) { return now > before ? now - before : 0U; };
        char text[1024];
        const bool hasPhases = sample.GxWorkMs > 0.0 || sample.CaptureMs > 0.0 ||
                               sample.UiOverlayMs > 0.0 || sample.AcquireWaitMs > 0.0;
        int n = std::snprintf(
            text, sizeof(text),
            "frame=%llu t=%.3f dt_ms=%.1f late_ms=%.1f cause=%s guest_ms=%.1f "
            "game_ms=%.1f tex_new=%llu prog_new=%llu tex_ms=%.1f prog_ms=%.1f "
            "tex_rt=%llu fs_n=%llu fs_kb=%llu fs_ms=%.1f fs_bg_n=%llu fs_bg_ms=%.1f "
            "rt_ms=%.1f gpu_ms=%.1f swap_ms=%.1f vblanks=%llu snd=%llu "
            "plan_ms=%.1f plan_w=%.1f plan_n=%llu shgen_ms=%.1f uam=%u",
            static_cast<unsigned long long>(hostFrame), nowSeconds, dtMs,
            dtMs - targetMs, HitchCauseName(cause), sample.GuestMs,
            sample.GameBusyMs, static_cast<unsigned long long>(textures),
            static_cast<unsigned long long>(programs),
            grown(sample.TextureCreateNanoseconds, mPrevious.TextureCreateNanoseconds) / 1.0e6,
            grown(sample.ProgramLoadNanoseconds, mPrevious.ProgramLoadNanoseconds) / 1.0e6,
            static_cast<unsigned long long>(
                grown(sample.TexturesDecodedOnRenderThread, mPrevious.TexturesDecodedOnRenderThread)),
            static_cast<unsigned long long>(grown(sample.FileReadCalls, mPrevious.FileReadCalls)),
            static_cast<unsigned long long>(
                grown(sample.FileReadBytes, mPrevious.FileReadBytes) / 1024U),
            grown(sample.FileReadNanoseconds, mPrevious.FileReadNanoseconds) / 1.0e6,
            static_cast<unsigned long long>(
                grown(sample.BackgroundFileReadCalls, mPrevious.BackgroundFileReadCalls)),
            grown(sample.BackgroundFileReadNanoseconds, mPrevious.BackgroundFileReadNanoseconds) /
                1.0e6,
            sample.RenderBusyMs, sample.GpuMs, sample.SwapMs,
            static_cast<unsigned long long>(grown(sample.Refreshes, mPrevious.Refreshes)),
            static_cast<unsigned long long>(grown(sample.SoundFrames, mPrevious.SoundFrames)),
            grown(sample.PlanConsumerBuildNanoseconds, mPrevious.PlanConsumerBuildNanoseconds) / 1.0e6,
            grown(sample.PlanConsumerLockWaitNanoseconds, mPrevious.PlanConsumerLockWaitNanoseconds) /
                1.0e6,
            static_cast<unsigned long long>(
                grown(sample.PlanConsumerBuilds, mPrevious.PlanConsumerBuilds)),
            grown(sample.ShaderGenNanoseconds, mPrevious.ShaderGenNanoseconds) / 1.0e6,
            sample.ShaderCompileActive ? 1U : 0U);
        if (n > 0 && static_cast<size_t>(n) < sizeof(text)) {
          if (hasPhases) {
            const int added = std::snprintf(
                text + n, sizeof(text) - static_cast<size_t>(n),
                " gx_ms=%.2f cap_ms=%.2f ui_ms=%.2f acq_ms=%.2f",
                sample.GxWorkMs, sample.CaptureMs, sample.UiOverlayMs, sample.AcquireWaitMs);
            if (added > 0) n += added;
          }
          if (hasStage && static_cast<size_t>(n) < sizeof(text)) {
            const int added = std::snprintf(
                text + n, sizeof(text) - static_cast<size_t>(n),
                " stage=%s", sample.StageName);
            if (added > 0) n += added;
          }
          appendExtended(text, sizeof(text), n, true);
          if (static_cast<size_t>(n) + 1U < sizeof(text)) {
            text[n++] = '\n';
            text[n] = '\0';
          }
        }
        line.emplace(text);
      } else if (sample.TailLate) {
        ++mGpuLateTotal;
        if (!mHasGpuLate || hostFrame >= mLastGpuLateFrame + kGpuLateMinIntervalFrames) {
          mHasGpuLate = true;
          mLastGpuLateFrame = hostFrame;
          char text[512];
          int n = std::snprintf(
              text, sizeof(text),
              "gpu_late frame=%llu t=%.3f dt_ms=%.1f gpu_ms=%.1f rt_ms=%.1f swap_ms=%.1f gx_ms=%.2f",
              static_cast<unsigned long long>(hostFrame), nowSeconds, dtMs,
              sample.GpuMs, sample.RenderBusyMs, sample.SwapMs, sample.GxWorkMs);
          if (n > 0 && static_cast<size_t>(n) < sizeof(text)) {
            appendExtended(text, sizeof(text), n, false);
            if (hasStage && static_cast<size_t>(n) < sizeof(text)) {
              const int added = std::snprintf(
                  text + n, sizeof(text) - static_cast<size_t>(n),
                  " stage=%s", sample.StageName);
              if (added > 0) n += added;
            }
            if (static_cast<size_t>(n) + 1U < sizeof(text)) {
              text[n++] = '\n';
              text[n] = '\0';
            }
          }
          line.emplace(text);
        }
      }
    }
    mHasPrevious = true;
    mPreviousSeconds = nowSeconds;
    mPrevious = sample;
    return line;
  }

  uint64_t Total() const { return mTotal; }
  uint64_t Count(HitchCause cause) const { return mCounts[static_cast<size_t>(cause)]; }

private:
  static HitchCause Classify(double targetMs, const HitchSample &sample,
                             uint64_t textures, uint64_t programs) {
    if (programs > 0U) return HitchCause::Shader;
    if (textures >= kTextureBurst) return HitchCause::Textures;
    // The game thread's budget is one game step, which is longer than one
    // presented picture when in-between pictures are shown (first console
    // run: 4,252 of 4,353 "logica" entries had a step of 17 to 25 ms against
    // a 33.3 ms step budget, with the GPU as the real cause).
    const double gameBudgetMs = sample.GameBudgetMs > 0.0 ? sample.GameBudgetMs : targetMs;
    if (sample.GameBusyMs > gameBudgetMs) return HitchCause::Logic;
    return HitchCause::Render;
  }

  double mThreshold;
  double mThresholdMs = 0.0;
  bool mHasPrevious = false;
  double mPreviousSeconds = 0.0;
  HitchSample mPrevious;
  uint64_t mTotal = 0U;
  uint64_t mGpuLateTotal = 0U;
  bool mHasGpuLate = false;
  uint64_t mLastGpuLateFrame = 0U;
  std::array<uint64_t, static_cast<size_t>(HitchCause::Count)> mCounts{};
  std::array<uint64_t, 4U> mMicroBuckets{};
};

} // namespace Sm3dlNativeGame
