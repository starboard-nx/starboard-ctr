#pragma once

#include <array>
#include <atomic>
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

// File reads the game made from its own data (the read-only file system),
// running totals from whichever thread served them. Always on: two clock
// reads per read. A hitch line gives their growth since the previous
// picture, which tells a load that waits on storage from one that computes.
struct HitchFileReadCounters {
  std::atomic<uint64_t> Calls{0U};
  std::atomic<uint64_t> Bytes{0U};
  std::atomic<uint64_t> Nanoseconds{0U};
  // Card reads made for a parked guest thread on the host's warm worker:
  // time the game loop did not wait for.
  std::atomic<uint64_t> BackgroundCalls{0U};
  std::atomic<uint64_t> BackgroundNanoseconds{0U};
};

inline HitchFileReadCounters &GetHitchFileReadCounters() noexcept {
  static HitchFileReadCounters counters;
  return counters;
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
};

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

  // A presentation at `nowSeconds`; targetMs = expected interval (33.3 at
  // 30 FPS). Returns the hitch line, if there was one.
  std::optional<std::string> Observe(double nowSeconds, uint64_t hostFrame,
                                     double targetMs, const HitchSample &sample) {
    std::optional<std::string> line;
    if (mHasPrevious && targetMs > 0.0) {
      const double dtMs = (nowSeconds - mPreviousSeconds) * 1000.0;
      const uint64_t textures = sample.TexturesCreated - mPrevious.TexturesCreated;
      const uint64_t programs = sample.ProgramsLive > mPrevious.ProgramsLive
                                    ? sample.ProgramsLive - mPrevious.ProgramsLive
                                    : 0U;
      if (dtMs > targetMs * mThreshold) {
        const HitchCause cause = Classify(targetMs, sample, textures, programs);
        ++mCounts[static_cast<size_t>(cause)];
        ++mTotal;
        const auto grown = [](uint64_t now, uint64_t before) { return now > before ? now - before : 0U; };
        char text[640];
        const bool hasStage = sample.StageName != nullptr && sample.StageName[0] != '\0';
        std::snprintf(text, sizeof(text),
                      hasStage
                          ? "frame=%llu t=%.3f dt_ms=%.1f late_ms=%.1f cause=%s guest_ms=%.1f "
                            "game_ms=%.1f tex_new=%llu prog_new=%llu tex_ms=%.1f prog_ms=%.1f "
                            "tex_rt=%llu fs_n=%llu fs_kb=%llu fs_ms=%.1f fs_bg_n=%llu fs_bg_ms=%.1f "
                            "rt_ms=%.1f gpu_ms=%.1f swap_ms=%.1f vblanks=%llu snd=%llu "
                            "plan_ms=%.1f plan_w=%.1f plan_n=%llu shgen_ms=%.1f uam=%u stage=%s\n"
                          : "frame=%llu t=%.3f dt_ms=%.1f late_ms=%.1f cause=%s guest_ms=%.1f "
                            "game_ms=%.1f tex_new=%llu prog_new=%llu tex_ms=%.1f prog_ms=%.1f "
                            "tex_rt=%llu fs_n=%llu fs_kb=%llu fs_ms=%.1f fs_bg_n=%llu fs_bg_ms=%.1f "
                            "rt_ms=%.1f gpu_ms=%.1f swap_ms=%.1f vblanks=%llu snd=%llu "
                            "plan_ms=%.1f plan_w=%.1f plan_n=%llu shgen_ms=%.1f uam=%u\n",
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
                      sample.ShaderCompileActive ? 1U : 0U,
                      hasStage ? sample.StageName : "");
        line.emplace(text);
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
  bool mHasPrevious = false;
  double mPreviousSeconds = 0.0;
  HitchSample mPrevious;
  uint64_t mTotal = 0U;
  std::array<uint64_t, static_cast<size_t>(HitchCause::Count)> mCounts{};
};

} // namespace Sm3dlNativeGame
