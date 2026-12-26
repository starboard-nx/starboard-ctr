// config/skip_bottom_screen: which draws, fills and transfers of a sample
// only produce the 3DS's lower screen (sm3dl_native_bottom_screen_skip.h).

#include "sm3dl_native_bottom_screen_skip.h"
#include "sm3dl_native_dead_upper_skip.h"

#include <cstdio>
#include <string>

namespace {

int gFailures = 0;

#define CHECK(condition)                                                      \
  do {                                                                        \
    if (!(condition)) {                                                       \
      std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__,          \
                   #condition);                                               \
      ++gFailures;                                                            \
    }                                                                         \
  } while (false)

using namespace Sm3dlNativeGame;

constexpr uint32_t kTopColor = 0x18000000U;
constexpr uint32_t kTopDepth = 0x18100000U;
constexpr uint32_t kBottomColor = 0x18200000U;
constexpr uint32_t kBottomDepth = 0x18300000U;
constexpr uint32_t kTexture = 0x20000000U;
constexpr uint32_t kTopDisplay = 0x1F000000U;
constexpr uint32_t kBottomDisplay = 0x1F100000U;

BottomSkipRange Range(uint32_t address, uint32_t bytes) {
  return {address, BottomSkipEnd(address, bytes)};
}

BottomSkipDraw TopDraw() {
  BottomSkipDraw draw;
  draw.FramebufferWidth = 480U;
  draw.FramebufferHeight = 400U;
  draw.Color = Range(kTopColor, 480U * 400U * 4U);
  draw.Depth = Range(kTopDepth, 480U * 400U * 4U);
  draw.Textures[0] = Range(kTexture, 64U * 64U * 4U);
  return draw;
}

BottomSkipDraw BottomDraw() {
  BottomSkipDraw draw;
  draw.FramebufferWidth = 240U;
  draw.FramebufferHeight = 320U;
  draw.Color = Range(kBottomColor, 240U * 320U * 4U);
  draw.Depth = Range(kBottomDepth, 240U * 320U * 4U);
  draw.Textures[0] = Range(kTexture + 0x10000U, 32U * 32U * 4U);
  return draw;
}

struct Sample {
  std::vector<BottomSkipDraw> Draws;
  std::vector<BottomSkipRange> Fills;
  std::vector<BottomSkipTransfer> Transfers;
};

Sample Usual() {
  Sample sample;
  sample.Draws = {TopDraw(), BottomDraw(), TopDraw(), BottomDraw()};
  sample.Fills = {Range(kTopColor, 480U * 400U * 4U),
                  Range(kBottomColor, 240U * 320U * 4U),
                  Range(kBottomDepth, 240U * 320U * 4U)};
  sample.Transfers = {
      {Range(kTopColor, 480U * 400U * 4U), Range(kTopDisplay, 400U * 240U * 4U),
       true},
      {Range(kBottomColor, 240U * 320U * 4U),
       Range(kBottomDisplay, 320U * 240U * 4U), false}};
  return sample;
}

BottomSkipPlan Plan(const Sample &sample) {
  std::vector<BottomSkipRange> scratch;
  BottomSkipPlan plan;
  PlanBottomScreenSkip(sample.Draws, sample.Fills, sample.Transfers, scratch,
                       plan);
  return plan;
}

void TestSkipsOnlyTheLowerScreen() {
  const auto plan = Plan(Usual());
  CHECK(plan.Active);
  CHECK(plan.SkippedDraws == 2U);
  CHECK(plan.SkipDraw[0] == 0U && plan.SkipDraw[1] == 1U &&
        plan.SkipDraw[2] == 0U && plan.SkipDraw[3] == 1U);
  CHECK(plan.SkipFill[0] == 0U && plan.SkipFill[1] == 1U &&
        plan.SkipFill[2] == 1U);
  CHECK(plan.SkipTransfer[0] == 0U && plan.SkipTransfer[1] == 1U);
}

void TestNothingWithoutLowerScreen() {
  Sample sample;
  sample.Draws = {TopDraw()};
  const auto plan = Plan(sample);
  CHECK(!plan.Active);
  CHECK(plan.SkippedDraws == 0U);
}

void TestKeptWhenTheTopSamplesIt() {
  auto sample = Usual();
  sample.Draws[2].Textures[1] = Range(kBottomColor + 0x1000U, 0x1000U);
  CHECK(!Plan(sample).Active);
  sample = Usual();
  sample.Draws[0].Textures[2] = Range(kBottomDepth, 0x100U);
  CHECK(!Plan(sample).Active);
}

void TestKeptWhenTheTopWritesIntoIt() {
  auto sample = Usual();
  sample.Draws[0].Color = Range(kBottomColor - 0x100U, 0x200U);
  CHECK(!Plan(sample).Active);
}

void TestKeptWhenCopiedWhereTheTopReads() {
  // Lower screen copied into a texture the top screen samples.
  auto sample = Usual();
  sample.Transfers[1].Output = Range(kTexture, 0x100U);
  CHECK(!Plan(sample).Active);
  // ... or onto the top target, or as the top transfer itself.
  sample = Usual();
  sample.Transfers[1].Output = Range(kTopColor, 0x100U);
  CHECK(!Plan(sample).Active);
  sample = Usual();
  sample.Transfers[1].Top = true;
  CHECK(!Plan(sample).Active);
}

void TestKeptWhenATransferRunsIntoIt() {
  // Starts outside the lower target but its extent reaches it.
  auto sample = Usual();
  sample.Transfers.push_back(
      {Range(kBottomColor - 0x100U, 0x1000U), Range(0x30000000U, 0x1000U),
       false});
  CHECK(!Plan(sample).Active);
}

void TestPartialFillKept() {
  auto sample = Usual();
  sample.Fills.push_back(Range(kBottomColor - 0x10U, 0x100U));
  const auto plan = Plan(sample);
  CHECK(plan.Active);
  CHECK(plan.SkipFill[3] == 0U);
}

void TestScratchReusedAcrossSamples() {
  std::vector<BottomSkipRange> scratch;
  BottomSkipPlan plan;
  const auto usual = Usual();
  PlanBottomScreenSkip(usual.Draws, usual.Fills, usual.Transfers, scratch,
                       plan);
  CHECK(plan.Active);
  Sample top;
  top.Draws = {TopDraw()};
  PlanBottomScreenSkip(top.Draws, top.Fills, top.Transfers, scratch, plan);
  CHECK(!plan.Active && plan.SkipDraw.size() == 1U &&
        plan.SkipDraw[0] == 0U && plan.SkippedDraws == 0U);
}

// Console tour3 (fps60fix.nro): "PICA display transfer source is missing"
// ~5 s after boot. The top transfer, submitted apart from the sample's
// transfers, read the skipped lower target; and a transfer of a later sample
// can read one skipped earlier.
void TestTopTransferReadingTheLowerTargetKeepsIt() {
  auto sample = Usual();
  // The scheduler appends the top transfer when it is not among them.
  sample.Transfers.push_back({Range(kBottomColor, 240U * 320U * 4U),
                              Range(kTopDisplay, 400U * 240U * 4U), true});
  CHECK(!Plan(sample).Active);
}

// A backend that throws (here: counts) like GfxRenderingAPIOGL when a
// transfer's source target was never drawn.
struct FakeBackend {
  std::vector<uint32_t> Targets;
  int MissingSources = 0;
  void Draw(uint32_t color) {
    for (auto target : Targets)
      if (target == color)
        return;
    Targets.push_back(color);
  }
  void Transfer(uint32_t input) {
    for (auto target : Targets)
      if (target == input)
        return;
    ++MissingSources;
  }
};

void TestLaterTransferOfASkippedTargetIsLeftOut() {
  constexpr uint64_t kNamespace = 7U;
  BottomSkipTracker tracker;
  FakeBackend backend;
  // Sample 1: lower screen skipped (its own transfer too).
  const auto plan = Plan(Usual());
  CHECK(plan.Active);
  backend.Draw(kTopColor);
  tracker.Skipped(kNamespace, kBottomColor);
  backend.Transfer(kTopColor);
  // Sample 2: no lower-screen draw, a transfer out of it.
  if (tracker.ForTransfer(kNamespace, kBottomColor) ==
      BottomSkipTracker::TransferAction::Submit)
    backend.Transfer(kBottomColor);
  CHECK(backend.MissingSources == 0);
  CHECK(tracker.SkippedTransfers() == 1U);
  // From now on that target is drawn.
  CHECK(tracker.Unsafe(kNamespace, kBottomColor));
  CHECK(!tracker.Unsafe(kNamespace + 1U, kBottomColor));
  // A target drawn again has its image: its transfers go through.
  tracker.Drawn(kNamespace, kBottomColor);
  CHECK(tracker.ForTransfer(kNamespace, kBottomColor) ==
        BottomSkipTracker::TransferAction::Submit);
  CHECK(tracker.ForTransfer(kNamespace, kTopColor) ==
        BottomSkipTracker::TransferAction::Submit);
  tracker.Reset();
  CHECK(!tracker.Unsafe(kNamespace, kBottomColor));
}

// Console fps60fix3: unsafe=18036, skipped=793. The lower screen's own copy
// to its LCD framebuffer (output read by nothing) must not make the target
// unsafe forever; a transfer feeding something visible still does.
void TestUnreadLowerTransferKeepsSkipping() {
  constexpr uint64_t kNamespace = 9U;
  BottomSkipTracker tracker;
  tracker.Skipped(kNamespace, kBottomColor);
  CHECK(tracker.ForTransfer(kNamespace, kBottomColor, false) ==
        BottomSkipTracker::TransferAction::Skip);
  CHECK(tracker.ForTransfer(kNamespace, kBottomColor, false) ==
        BottomSkipTracker::TransferAction::Skip);
  CHECK(!tracker.Unsafe(kNamespace, kBottomColor));
  CHECK(tracker.ForTransfer(kNamespace, kBottomColor, true) ==
        BottomSkipTracker::TransferAction::Skip);
  CHECK(tracker.Unsafe(kNamespace, kBottomColor));
}

// Console tour4: pica_bottom stayed at 2.4 ms with the key on. One PICA
// depth buffer shared by the two screens made every sample look "used
// outside"; the lower draws are now skipped and the shared clear is kept.
void TestSharedDepthStillSkips() {
  auto sample = Usual();
  sample.Draws[1].Depth = Range(kTopDepth, 240U * 320U * 4U);
  sample.Draws[3].Depth = Range(kTopDepth, 240U * 320U * 4U);
  sample.Fills[2] = Range(kTopDepth, 240U * 320U * 4U);
  const auto plan = Plan(sample);
  CHECK(plan.Active);
  CHECK(plan.Reason == BottomSkipReason::Skipped);
  CHECK(plan.SkippedDraws == 2U);
  CHECK(plan.SkipFill[1] == 1U); // lower color clear
  CHECK(plan.SkipFill[2] == 0U); // shared depth clear: the top uses it
}

void TestReasons() {
  CHECK(Plan(Usual()).Reason == BottomSkipReason::Skipped);
  Sample top;
  top.Draws = {TopDraw()};
  CHECK(Plan(top).Reason == BottomSkipReason::NoBottom);
  auto sample = Usual();
  sample.Draws[2].Textures[1] = Range(kBottomColor, 0x100U);
  CHECK(Plan(sample).Reason == BottomSkipReason::TextureRead);
  sample = Usual();
  sample.Draws[0].Color = Range(kBottomColor, 0x100U);
  CHECK(Plan(sample).Reason == BottomSkipReason::ColorShared);
  sample = Usual();
  sample.Draws[0].Color = Range(kBottomDepth, 0x100U);
  CHECK(Plan(sample).Reason == BottomSkipReason::DepthShared);
  sample = Usual();
  sample.Transfers[1].Top = true;
  CHECK(Plan(sample).Reason == BottomSkipReason::TransferTop);
  sample = Usual();
  sample.Transfers[1].Output = Range(kTexture, 0x100U);
  CHECK(Plan(sample).Reason == BottomSkipReason::TransferUsed);
  sample = Usual();
  sample.Transfers.push_back({Range(kBottomColor - 0x100U, 0x1000U),
                              Range(0x30000000U, 0x1000U), false});
  CHECK(Plan(sample).Reason == BottomSkipReason::TransferInto);
}

// Console PGO5: the save screen sample held only lower-screen draws; skipping
// them left the composition empty. The gate keeps them, plus a hold after.
void TestMenuSampleNeverEmptyAndHeld() {
  BottomSkipMenuGate gate;
  CHECK(gate.Observe(false) == BottomSkipReason::Skipped);
  CHECK(gate.Observe(true) == BottomSkipReason::KeptEmpty);
  for (uint32_t i = 0; i < BottomSkipMenuGate::kHoldSamples; ++i)
    CHECK(gate.Observe(false) == BottomSkipReason::KeptMenu);
  CHECK(gate.Observe(false) == BottomSkipReason::Skipped);
  // Another menu sample re-arms the hold.
  CHECK(gate.Observe(true) == BottomSkipReason::KeptEmpty);
  CHECK(gate.Observe(false) == BottomSkipReason::KeptMenu);
  gate.Reset();
  CHECK(gate.Observe(false) == BottomSkipReason::Skipped);
  CHECK(std::string(BottomSkipReasonName(BottomSkipReason::KeptEmpty)) ==
        "kept_empty");
  CHECK(std::string(BottomSkipReasonName(BottomSkipReason::KeptMenu)) ==
        "kept_menu");
}

void TestDeadUpperSkipPrunesOrphanRightEyeWithoutLcdTransfer() {
  constexpr uint32_t kEye1Color = 0x1808CA00U;
  constexpr uint32_t kEye1Depth = 0x183FD200U;
  constexpr uint32_t kEye2Color = 0x180EA600U;
  constexpr uint32_t kEye2Depth = 0x1845AE00U;
  constexpr uint32_t kEye2Copy = 0x184B8A00U;
  constexpr uint32_t kBloomScratch = 0x185B8A00U;
  constexpr uint32_t kEye1Copy = 0x18148200U;
  constexpr uint32_t kFbBytes = 240U * 400U * 4U;

  std::vector<DeadUpperDraw> draws;
  DeadUpperDraw d1{};
  d1.SubmissionId = 1U;
  d1.FramebufferWidth = 240U;
  d1.FramebufferHeight = 400U;
  d1.Color = Range(kEye1Color, kFbBytes);
  d1.Depth = Range(kEye1Depth, kFbBytes);
  draws.push_back(d1);

  DeadUpperDraw d2{};
  d2.SubmissionId = 2U;
  d2.FramebufferWidth = 240U;
  d2.FramebufferHeight = 400U;
  d2.Color = Range(kEye2Color, kFbBytes);
  d2.Depth = Range(kEye2Depth, kFbBytes);
  draws.push_back(d2);

  // Eye 1 bloom composite samples Eye 1's own copy chain (cid 11), NOT Eye 2's (cid 21).
  DeadUpperDraw d3 = d1;
  d3.SubmissionId = 3U;
  d3.Textures[0] = Range(kBloomScratch, 0x20000U);
  d3.CopyRefIds[0] = 11U;
  d3.CopyRefCount = 1U;
  draws.push_back(d3);

  std::vector<DeadUpperFill> fills = {
      {1U, Range(kEye1Color, kFbBytes)},
      {1U, Range(kEye1Depth, kFbBytes)},
      {2U, Range(kEye2Color, kFbBytes)},
      {2U, Range(kEye2Depth, kFbBytes)},
  };

  // Notice: Eye 2's LCD transfer was already dropped upstream, leaving only
  // Eye 1's TopTransfer plus Eye 1 & Eye 2 raw/chained bloom copies.
  std::vector<DeadUpperTransfer> transfers;
  DeadUpperTransfer x1{};
  x1.CompletionId = 10U;
  x1.AfterDrawSubmissionId = 1U;
  x1.Input = Range(kEye1Color, kFbBytes);
  x1.Output = Range(kEye1Copy, kFbBytes);
  x1.IsRawCopy = true;
  transfers.push_back(x1);

  DeadUpperTransfer x2{};
  x2.CompletionId = 11U;
  x2.AfterDrawSubmissionId = 1U;
  x2.Input = Range(kEye1Copy, kFbBytes);
  x2.Output = Range(kBloomScratch, 0x20000U);
  x2.InputCopyRefIds[0] = 10U;
  x2.InputCopyRefCount = 1U;
  transfers.push_back(x2);

  DeadUpperTransfer x3{};
  x3.CompletionId = 20U;
  x3.AfterDrawSubmissionId = 2U;
  x3.Input = Range(kEye2Color, kFbBytes);
  x3.Output = Range(kEye2Copy, kFbBytes);
  x3.IsRawCopy = true;
  transfers.push_back(x3);

  DeadUpperTransfer x4{};
  x4.CompletionId = 21U;
  x4.AfterDrawSubmissionId = 2U;
  x4.Input = Range(kEye2Copy, kFbBytes);
  x4.Output = Range(kBloomScratch, 0x20000U);
  x4.InputCopyRefIds[0] = 20U;
  x4.InputCopyRefCount = 1U;
  transfers.push_back(x4);

  DeadUpperTransfer top{};
  top.CompletionId = 30U;
  top.AfterDrawSubmissionId = 3U;
  top.Input = Range(kEye1Color, kFbBytes);
  top.Output = Range(kTopDisplay, kFbBytes);
  top.IsTop = true;
  top.IsUpperLcd = true;
  transfers.push_back(top);

  DeadUpperSkipPlan plan;
  PlanDeadUpperTargetSkip(draws, fills, transfers, kEye1Color, true, plan);
  CHECK(plan.Active);
  CHECK(plan.SkippedDraws == 1U && plan.SkipDraw[0] == 0U &&
        plan.SkipDraw[1] == 1U && plan.SkipDraw[2] == 0U);
  CHECK(plan.SkippedTransfers == 2U && plan.SkipTransfer[0] == 0U &&
        plan.SkipTransfer[1] == 0U && plan.SkipTransfer[2] == 1U &&
        plan.SkipTransfer[3] == 1U && plan.SkipTransfer[4] == 0U);
  CHECK(plan.SkippedFills == 2U && plan.SkipFill[0] == 0U &&
        plan.SkipFill[1] == 0U && plan.SkipFill[2] == 1U &&
        plan.SkipFill[3] == 1U);
}

void TestDeadUpperSkipHandlesPingPongBounceEpochs() {
  // Mirrors interleaved stereo + ping-pong post-process engines (e.g. MSR):
  // - Eye 1 3D -> 1808ca00 (depth 183fd200), Eye 2 3D -> 180ea600 (depth 1845ae00).
  // - Raw copies: 1808ca00->18148200 (cid 10), 180ea600->184b8a00 (cid 11).
  // - Eye 2 bloom downsample cid 11 -> 12 -> 185b8a00, then Eye 2 bloom composite
  //   full-overwrites 1808ca00 (sub 3) and copies out to 181c8200 (cid 13).
  // - Eye 1 bloom downsample cid 10 -> 14 -> 185b8a00, then Eye 1 bloom composite
  //   full-overwrites 180ea600 (sub 4, ReadsDepth=false, WritesDepth=false, bound
  //   depth 1845ae00) and copies out to 18538a00 (cid 15).
  // - Eye 1 blits 18538a00 back into 1808ca00 (sub 5, full overwrite), Eye 2
  //   blits 181c8200 back into 180ea600 (sub 6, full overwrite).
  // - Top LCD presents 1808ca00; Eye 2 LCD is absent (suppressed upstream).
  // - Also includes a cross-frame raw copy sourced from LIVE Eye 1 (cid 16) to
  //   prove live-sourced copies are preserved even if unread in this sample.
  constexpr uint32_t kEye1Color = 0x1808CA00U;
  constexpr uint32_t kEye2Color = 0x180EA600U;
  constexpr uint32_t kEye1Depth = 0x183FD200U;
  constexpr uint32_t kEye2Depth = 0x1845AE00U;
  constexpr uint32_t kEye1Copy = 0x18148200U;
  constexpr uint32_t kEye2Copy = 0x184B8A00U;
  constexpr uint32_t kEye1Bounce = 0x18538A00U;
  constexpr uint32_t kEye2Bounce = 0x181C8200U;
  constexpr uint32_t kBloomScratch = 0x185B8A00U;
  constexpr uint32_t kHistoryCopy = 0x18250000U;
  constexpr uint32_t kTopDisplay = 0x18000000U;
  constexpr uint32_t kFbBytes = 0x5DC00U;

  std::vector<DeadUpperFill> fills{
      {1U, Range(kEye1Color, kFbBytes)},
      {1U, Range(kEye1Depth, kFbBytes)},
      {1U, Range(kEye2Color, kFbBytes)},
      {1U, Range(kEye2Depth, kFbBytes)},
  };

  std::vector<DeadUpperDraw> draws;
  // sub 1: Eye 1 3D scene (LIVE)
  {
    DeadUpperDraw d{};
    d.SubmissionId = 1U;
    d.FramebufferWidth = 240U;
    d.FramebufferHeight = 400U;
    d.Color = Range(kEye1Color, kFbBytes);
    d.Depth = Range(kEye1Depth, kFbBytes);
    d.ReadsDepth = true;
    d.WritesDepth = true;
    draws.push_back(d);
  }
  // sub 2: Eye 2 3D scene (DEAD)
  {
    DeadUpperDraw d{};
    d.SubmissionId = 2U;
    d.FramebufferWidth = 240U;
    d.FramebufferHeight = 400U;
    d.Color = Range(kEye2Color, kFbBytes);
    d.Depth = Range(kEye2Depth, kFbBytes);
    d.ReadsDepth = true;
    d.WritesDepth = true;
    draws.push_back(d);
  }
  // sub 3: Eye 2 bloom composite into 1808ca00 (DEAD full overwrite)
  {
    DeadUpperDraw d{};
    d.SubmissionId = 3U;
    d.FramebufferWidth = 240U;
    d.FramebufferHeight = 400U;
    d.Color = Range(kEye1Color, kFbBytes);
    d.Depth = Range(kEye1Depth, kFbBytes);
    d.Textures[0] = Range(kEye2Copy, kFbBytes);
    d.Textures[1] = Range(kBloomScratch, 0x20000U);
    d.CopyRefIds[0] = 11U;
    d.CopyRefIds[1] = 12U;
    d.CopyRefCount = 2U;
    d.IsFullColorOverwrite = true;
    draws.push_back(d);
  }
  // sub 4: Eye 1 bloom composite into 180ea600 (LIVE full overwrite, unused depth 1845ae00)
  {
    DeadUpperDraw d{};
    d.SubmissionId = 4U;
    d.FramebufferWidth = 240U;
    d.FramebufferHeight = 400U;
    d.Color = Range(kEye2Color, kFbBytes);
    d.Depth = Range(kEye2Depth, kFbBytes);
    d.Textures[0] = Range(kEye1Copy, kFbBytes);
    d.Textures[1] = Range(kBloomScratch, 0x20000U);
    d.CopyRefIds[0] = 10U;
    d.CopyRefIds[1] = 14U;
    d.CopyRefCount = 2U;
    d.IsFullColorOverwrite = true;
    draws.push_back(d);
  }
  // sub 5: Eye 1 blit back into 1808ca00 (LIVE full overwrite)
  {
    DeadUpperDraw d{};
    d.SubmissionId = 5U;
    d.FramebufferWidth = 240U;
    d.FramebufferHeight = 400U;
    d.Color = Range(kEye1Color, kFbBytes);
    d.Depth = Range(kEye1Depth, kFbBytes);
    d.Textures[0] = Range(kEye1Bounce, kFbBytes);
    d.CopyRefIds[0] = 15U;
    d.CopyRefCount = 1U;
    d.IsFullColorOverwrite = true;
    draws.push_back(d);
  }
  // sub 6: Eye 2 blit back into 180ea600 (DEAD full overwrite)
  {
    DeadUpperDraw d{};
    d.SubmissionId = 6U;
    d.FramebufferWidth = 240U;
    d.FramebufferHeight = 400U;
    d.Color = Range(kEye2Color, kFbBytes);
    d.Depth = Range(kEye1Depth, kFbBytes);
    d.Textures[0] = Range(kEye2Bounce, kFbBytes);
    d.CopyRefIds[0] = 13U;
    d.CopyRefCount = 1U;
    d.IsFullColorOverwrite = true;
    draws.push_back(d);
  }

  std::vector<DeadUpperTransfer> transfers;
  auto addRaw = [&](uint64_t cid, uint64_t after, uint32_t in, uint32_t out) {
    DeadUpperTransfer x{};
    x.CompletionId = cid;
    x.AfterDrawSubmissionId = after;
    x.Input = Range(in, kFbBytes);
    x.Output = Range(out, kFbBytes);
    x.IsRawCopy = true;
    transfers.push_back(x);
  };
  auto addBloom = [&](uint64_t cid, uint64_t after, uint32_t in, uint64_t refCid) {
    DeadUpperTransfer x{};
    x.CompletionId = cid;
    x.AfterDrawSubmissionId = after;
    x.Input = Range(in, kFbBytes);
    x.Output = Range(kBloomScratch, 0x20000U);
    x.InputCopyRefIds[0] = refCid;
    x.InputCopyRefCount = 1U;
    transfers.push_back(x);
  };
  addRaw(10U, 2U, kEye1Color, kEye1Copy);    // [0] LIVE (Eye 1 scene)
  addRaw(11U, 2U, kEye2Color, kEye2Copy);    // [1] DEAD (Eye 2 scene)
  addBloom(12U, 2U, kEye2Copy, 11U);         // [2] DEAD (Eye 2 bloom)
  addRaw(13U, 3U, kEye1Color, kEye2Bounce);  // [3] DEAD (Eye 2 bounce)
  addBloom(14U, 3U, kEye1Copy, 10U);         // [4] LIVE (Eye 1 bloom)
  addRaw(15U, 4U, kEye2Color, kEye1Bounce);  // [5] LIVE (Eye 1 bounce)
  addRaw(16U, 5U, kEye1Color, kHistoryCopy); // [6] LIVE (live-sourced history)
  {
    DeadUpperTransfer top{};
    top.CompletionId = 20U;
    top.AfterDrawSubmissionId = 6U;
    top.Input = Range(kEye1Color, kFbBytes);
    top.Output = Range(kTopDisplay, kFbBytes);
    top.IsTop = true;
    top.IsUpperLcd = true;
    transfers.push_back(top); // [7] LIVE (Top LCD)
  }

  DeadUpperSkipPlan plan;
  PlanDeadUpperTargetSkip(draws, fills, transfers, kEye1Color, false, plan);
  CHECK(plan.Active);
  // Draws: sub 1 (0), sub 4 (3), sub 5 (4) live; sub 2 (1), sub 3 (2), sub 6 (5) skipped.
  CHECK(plan.SkippedDraws == 3U && plan.SkipDraw[0] == 0U &&
        plan.SkipDraw[1] == 1U && plan.SkipDraw[2] == 1U &&
        plan.SkipDraw[3] == 0U && plan.SkipDraw[4] == 0U &&
        plan.SkipDraw[5] == 1U);
  // Transfers: [1], [2], [3] skipped; [0], [4], [5], [6] (live history), [7] live.
  CHECK(plan.SkippedTransfers == 3U && plan.SkipTransfer[0] == 0U &&
        plan.SkipTransfer[1] == 1U && plan.SkipTransfer[2] == 1U &&
        plan.SkipTransfer[3] == 1U && plan.SkipTransfer[4] == 0U &&
        plan.SkipTransfer[5] == 0U && plan.SkipTransfer[6] == 0U &&
        plan.SkipTransfer[7] == 0U);
  // Fills: Eye 2 colour [2] AND Eye 2 unused depth [3] both skipped; Eye 1 [0],[1] kept.
  CHECK(plan.SkippedFills == 2U && plan.SkipFill[0] == 0U &&
        plan.SkipFill[1] == 0U && plan.SkipFill[2] == 1U &&
        plan.SkipFill[3] == 1U);
}

// Double-buffered top LCD presentation on interpolated frames:
// DisplayTransfers carries the current frame's upper LCD transfer to the other
// frontbuffer (IsTop=false, IsUpperLcd=true, Input=kEye1Color) after Eye 1's
// lifted HUD draws. It must be treated as a primary root so Eye 1's bloom
// bounce AND Eye 1's lifted HUD stay live while Eye 2's scene, bloom, bounce,
// HUD, and fills are skipped.
void TestDeadUpperSkipKeepsPrimaryDoubleBufferedTopAndLiftedHud() {
  constexpr uint32_t kEye1Color = 0x1808CA00U;
  constexpr uint32_t kEye1Depth = 0x183FD200U;
  constexpr uint32_t kEye2Color = 0x180EA600U;
  constexpr uint32_t kEye2Depth = 0x1845AE00U;
  constexpr uint32_t kEye1Copy = 0x18148200U;
  constexpr uint32_t kEye2Copy = 0x184B8A00U;
  constexpr uint32_t kBloomScratch = 0x185B8A00U;
  constexpr uint32_t kEye1Bounce = 0x18538A00U;
  constexpr uint32_t kEye2Bounce = 0x18578A00U;
  constexpr uint32_t kTopDisplayAlt = 0x18046500U;
  constexpr uint32_t kFbBytes = 240U * 400U * 4U;

  std::vector<DeadUpperFill> fills = {
      {100U, Range(kEye1Color, kFbBytes)},
      {100U, Range(kEye1Depth, kFbBytes)},
      {101U, Range(kEye2Color, kFbBytes)},
      {101U, Range(kEye2Depth, kFbBytes)},
  };

  std::vector<DeadUpperDraw> draws;
  // [0] Eye 1 scene
  {
    DeadUpperDraw d{};
    d.SubmissionId = 100U;
    d.FramebufferWidth = 240U;
    d.FramebufferHeight = 400U;
    d.Color = Range(kEye1Color, kFbBytes);
    d.Depth = Range(kEye1Depth, kFbBytes);
    d.WritesDepth = true;
    draws.push_back(d);
  }
  // [1] Eye 2 scene
  {
    DeadUpperDraw d{};
    d.SubmissionId = 101U;
    d.FramebufferWidth = 240U;
    d.FramebufferHeight = 400U;
    d.Color = Range(kEye2Color, kFbBytes);
    d.Depth = Range(kEye2Depth, kFbBytes);
    d.WritesDepth = true;
    draws.push_back(d);
  }
  // [2] Eye 2 bloom composite into Eye 1 (full overwrite)
  {
    DeadUpperDraw d{};
    d.SubmissionId = 102U;
    d.FramebufferWidth = 240U;
    d.FramebufferHeight = 400U;
    d.Color = Range(kEye1Color, kFbBytes);
    d.Textures[0] = Range(kEye2Copy, kFbBytes);
    d.Textures[1] = Range(kBloomScratch, 0x20000U);
    d.CopyRefIds[0] = 11U;
    d.CopyRefIds[1] = 12U;
    d.CopyRefCount = 2U;
    d.IsFullColorOverwrite = true;
    draws.push_back(d);
  }
  // [3] Eye 1 bloom composite into Eye 2 (full overwrite)
  {
    DeadUpperDraw d{};
    d.SubmissionId = 103U;
    d.FramebufferWidth = 240U;
    d.FramebufferHeight = 400U;
    d.Color = Range(kEye2Color, kFbBytes);
    d.Textures[0] = Range(kEye1Copy, kFbBytes);
    d.Textures[1] = Range(kBloomScratch, 0x20000U);
    d.CopyRefIds[0] = 10U;
    d.CopyRefIds[1] = 14U;
    d.CopyRefCount = 2U;
    d.IsFullColorOverwrite = true;
    draws.push_back(d);
  }
  // [4] Eye 1 final blit back into Eye 1 (full overwrite)
  {
    DeadUpperDraw d{};
    d.SubmissionId = 104U;
    d.FramebufferWidth = 240U;
    d.FramebufferHeight = 400U;
    d.Color = Range(kEye1Color, kFbBytes);
    d.Textures[0] = Range(kEye1Bounce, kFbBytes);
    d.CopyRefIds[0] = 15U;
    d.CopyRefCount = 1U;
    d.IsFullColorOverwrite = true;
    draws.push_back(d);
  }
  // [5] Eye 2 final blit back into Eye 2 (full overwrite)
  {
    DeadUpperDraw d{};
    d.SubmissionId = 105U;
    d.FramebufferWidth = 240U;
    d.FramebufferHeight = 400U;
    d.Color = Range(kEye2Color, kFbBytes);
    d.Textures[0] = Range(kEye2Bounce, kFbBytes);
    d.CopyRefIds[0] = 13U;
    d.CopyRefCount = 1U;
    d.IsFullColorOverwrite = true;
    draws.push_back(d);
  }
  // [6] Eye 1 lifted top-left HUD (alpha-blended onto Eye 1 final epoch)
  {
    DeadUpperDraw d{};
    d.SubmissionId = 106U;
    d.FramebufferWidth = 240U;
    d.FramebufferHeight = 400U;
    d.Color = Range(kEye1Color, kFbBytes);
    d.IsFullColorOverwrite = false;
    draws.push_back(d);
  }
  // [7] Eye 2 lifted HUD (alpha-blended onto Eye 2 final epoch)
  {
    DeadUpperDraw d{};
    d.SubmissionId = 107U;
    d.FramebufferWidth = 240U;
    d.FramebufferHeight = 400U;
    d.Color = Range(kEye2Color, kFbBytes);
    d.IsFullColorOverwrite = false;
    draws.push_back(d);
  }

  std::vector<DeadUpperTransfer> transfers;
  auto addRaw = [&](uint64_t cid, uint64_t after, uint32_t in, uint32_t out) {
    DeadUpperTransfer x{};
    x.CompletionId = cid;
    x.AfterDrawSubmissionId = after;
    x.Input = Range(in, kFbBytes);
    x.Output = Range(out, kFbBytes);
    x.IsRawCopy = true;
    transfers.push_back(x);
  };
  auto addBloom = [&](uint64_t cid, uint64_t after, uint32_t in, uint64_t refCid) {
    DeadUpperTransfer x{};
    x.CompletionId = cid;
    x.AfterDrawSubmissionId = after;
    x.Input = Range(in, kFbBytes);
    x.Output = Range(kBloomScratch, 0x20000U);
    x.InputCopyRefIds[0] = refCid;
    x.InputCopyRefCount = 1U;
    transfers.push_back(x);
  };
  addRaw(10U, 101U, kEye1Color, kEye1Copy);    // [0] LIVE
  addRaw(11U, 101U, kEye2Color, kEye2Copy);    // [1] DEAD
  addBloom(12U, 101U, kEye2Copy, 11U);         // [2] DEAD
  addRaw(13U, 102U, kEye1Color, kEye2Bounce);  // [3] DEAD
  addBloom(14U, 102U, kEye1Copy, 10U);         // [4] LIVE
  addRaw(15U, 103U, kEye2Color, kEye1Bounce);  // [5] LIVE
  // [6] Primary upper LCD transfer to alternate frontbuffer (IsTop=false!)
  {
    DeadUpperTransfer topAlt{};
    topAlt.CompletionId = 20U;
    topAlt.AfterDrawSubmissionId = 107U;
    topAlt.Input = Range(kEye1Color, kFbBytes);
    topAlt.Output = Range(kTopDisplayAlt, kFbBytes);
    topAlt.IsTop = false;
    topAlt.IsUpperLcd = true;
    transfers.push_back(topAlt);
  }

  DeadUpperSkipPlan plan;
  PlanDeadUpperTargetSkip(draws, fills, transfers, kEye1Color, false, plan);
  CHECK(plan.Active);
  // Draws: Eye 1 scene [0], Eye 1 bloom [3], Eye 1 blit [4], Eye 1 HUD [6] LIVE;
  //        Eye 2 scene [1], Eye 2 bloom [2], Eye 2 blit [5], Eye 2 HUD [7] SKIPPED.
  CHECK(plan.SkippedDraws == 4U && plan.SkipDraw[0] == 0U &&
        plan.SkipDraw[1] == 1U && plan.SkipDraw[2] == 1U &&
        plan.SkipDraw[3] == 0U && plan.SkipDraw[4] == 0U &&
        plan.SkipDraw[5] == 1U && plan.SkipDraw[6] == 0U &&
        plan.SkipDraw[7] == 1U);
  // Transfers: [1], [2], [3] skipped; [0], [4], [5], [6] (primary alt LCD) live.
  CHECK(plan.SkippedTransfers == 3U && plan.SkipTransfer[0] == 0U &&
        plan.SkipTransfer[1] == 1U && plan.SkipTransfer[2] == 1U &&
        plan.SkipTransfer[3] == 1U && plan.SkipTransfer[4] == 0U &&
        plan.SkipTransfer[5] == 0U && plan.SkipTransfer[6] == 0U);
  // Fills: Eye 2 colour [2] & depth [3] skipped; Eye 1 [0], [1] kept.
  CHECK(plan.SkippedFills == 2U && plan.SkipFill[0] == 0U &&
        plan.SkipFill[1] == 0U && plan.SkipFill[2] == 1U &&
        plan.SkipFill[3] == 1U);
}

void TestDeadUpperSkipPrunesCrossSampleOrphanCopyReference() {
  constexpr uint32_t kEye1Color = 0x1808CA00U;
  constexpr uint32_t kEye2Copy = 0x184B8A00U;
  constexpr uint32_t kBloomScratch = 0x185B8A00U;
  constexpr uint32_t kTopDisplay = 0x18000000U;
  constexpr uint32_t kFbBytes = 240U * 400U * 4U;

  std::vector<DeadUpperDraw> draws;
  {
    DeadUpperDraw d{};
    d.SubmissionId = 200U;
    d.FramebufferWidth = 240U;
    d.FramebufferHeight = 400U;
    d.Color = Range(kEye1Color, kFbBytes);
    draws.push_back(d);
  }
  std::vector<DeadUpperTransfer> transfers;
  {
    DeadUpperTransfer orphanBloom{};
    orphanBloom.CompletionId = 210U;
    orphanBloom.AfterDrawSubmissionId = 200U;
    orphanBloom.Input = Range(kEye2Copy, kFbBytes);
    orphanBloom.Output = Range(kBloomScratch, 0x20000U);
    orphanBloom.InputCopyRefIds[0] = 11U; // Skipped in a previous sample!
    orphanBloom.InputCopyRefCount = 1U;
    transfers.push_back(orphanBloom);
  }
  {
    DeadUpperTransfer top{};
    top.CompletionId = 211U;
    top.AfterDrawSubmissionId = 200U;
    top.Input = Range(kEye1Color, kFbBytes);
    top.Output = Range(kTopDisplay, kFbBytes);
    top.IsTop = true;
    top.IsUpperLcd = true;
    transfers.push_back(top);
  }
  const std::array<uint64_t, 1> prevSkipped{11U};
  DeadUpperSkipPlan plan;
  PlanDeadUpperTargetSkip(draws, {}, transfers, kEye1Color, false, plan,
                          prevSkipped.data(), prevSkipped.size());
  CHECK(plan.Active);
  CHECK(plan.SkipTransfer.size() == 2U && plan.SkipTransfer[0] == 1U &&
        plan.SkipTransfer[1] == 0U);
}

// Fix #7: Eye-1 draws -> bounces bloom through Eye-2 (including padded 256x512
// overwrite) -> copies 0x180ea600 -> 0x18538a00 -> composites back into Eye-1
// (even via plain texture sampling!) -> Eye-2 clears (0x5DC00) + renders an
// un-transferred Right Eye 3D scene into 0x180ea600 + emits un-consumed raw
// copy 0x180ea600 -> 0x18538a00 AND an un-consumed non-raw 2x2 bloom downscale
// DisplayTransfer out of 0x180ea600. Eye-1 + bounce MUST stay 100% live while
// Eye-2's un-consumed 3D scene, raw copy, non-raw downscale transfer, and
// color/depth fills are ALL cleanly pruned.
void TestDeadUpperSkipPrunesPostBounceEye2AndNonRawTransfers() {
  constexpr uint32_t kEye1Color = 0x1808CA00U;
  constexpr uint32_t kEye2Color = 0x180EA600U;
  constexpr uint32_t kEye1Depth = 0x183FD200U;
  constexpr uint32_t kEye2Depth = 0x1845AE00U;
  constexpr uint32_t kEye1Copy = 0x18148200U;
  constexpr uint32_t kBounceOut = 0x18538A00U;
  constexpr uint32_t kBloomScratch = 0x185B8A00U;
  constexpr uint32_t kTopDisplay = 0x18000000U;
  constexpr uint32_t kFbBytes = 0x5DC00U;       // 240x400x4
  constexpr uint32_t kPaddedBytes = 0x80000U;   // 256x512x4

  std::vector<DeadUpperFill> fills{
      {1U, Range(kEye1Color, kFbBytes)},  // [0] LIVE Eye 1 color clear
      {1U, Range(kEye1Depth, kFbBytes)},  // [1] LIVE Eye 1 depth clear
      {4U, Range(kEye2Color, kFbBytes)},  // [2] DEAD Eye 2 post-bounce color clear (240x400)
      {4U, Range(kEye2Depth, kFbBytes)},  // [3] DEAD Eye 2 depth clear
  };

  std::vector<DeadUpperDraw> draws;
  // [0] sub 1: Eye 1 3D scene -> 1808ca00 (LIVE)
  {
    DeadUpperDraw d{};
    d.SubmissionId = 1U;
    d.FramebufferWidth = 240U;
    d.FramebufferHeight = 400U;
    d.Color = Range(kEye1Color, kFbBytes);
    d.Depth = Range(kEye1Depth, kFbBytes);
    d.ReadsDepth = true;
    d.WritesDepth = true;
    draws.push_back(d);
  }
  // [1] sub 2: Eye 1 bloom bounce -> 180ea600 at padded 256x512 (LIVE full overwrite)
  {
    DeadUpperDraw d{};
    d.SubmissionId = 2U;
    d.FramebufferWidth = 256U;
    d.FramebufferHeight = 512U;
    d.Color = Range(kEye2Color, kPaddedBytes);
    d.Depth = Range(kEye2Depth, kFbBytes);
    d.Textures[0] = Range(kEye1Copy, kFbBytes);
    d.Textures[1] = Range(kBloomScratch, 0x20000U);
    d.CopyRefIds[0] = 10U;
    d.CopyRefIds[1] = 11U;
    d.CopyRefCount = 2U;
    d.IsFullColorOverwrite = true;
    draws.push_back(d);
  }
  // [2] sub 3: Eye 1 composite back into 1808ca00 reading 18538a00 via plain texture (LIVE)
  {
    DeadUpperDraw d{};
    d.SubmissionId = 3U;
    d.FramebufferWidth = 240U;
    d.FramebufferHeight = 400U;
    d.Color = Range(kEye1Color, kFbBytes);
    d.Depth = Range(kEye1Depth, kFbBytes);
    d.Textures[0] = Range(kBounceOut, kFbBytes);
    d.PlainTextureMask = 1U;
    d.IsFullColorOverwrite = true;
    draws.push_back(d);
  }
  // [3] sub 4: Eye 2 un-transferred 3D scene -> 180ea600 after fill [2] (DEAD)
  {
    DeadUpperDraw d{};
    d.SubmissionId = 4U;
    d.FramebufferWidth = 240U;
    d.FramebufferHeight = 400U;
    d.Color = Range(kEye2Color, kFbBytes);
    d.Depth = Range(kEye2Depth, kFbBytes);
    d.ReadsDepth = true;
    d.WritesDepth = true;
    draws.push_back(d);
  }

  std::vector<DeadUpperTransfer> transfers;
  // [0] cid 10: Eye 1 raw copy 1808ca00 -> 18148200 (LIVE)
  {
    DeadUpperTransfer x{};
    x.CompletionId = 10U;
    x.AfterDrawSubmissionId = 1U;
    x.Input = Range(kEye1Color, kFbBytes);
    x.Output = Range(kEye1Copy, kFbBytes);
    x.IsRawCopy = true;
    transfers.push_back(x);
  }
  // [1] cid 11: Eye 1 non-raw 2x2 bloom downscale DisplayTransfer 1808ca00 -> 185b8a00 (LIVE)
  {
    DeadUpperTransfer x{};
    x.CompletionId = 11U;
    x.AfterDrawSubmissionId = 1U;
    x.Input = Range(kEye1Color, kFbBytes);
    x.Output = Range(kBloomScratch, 0x20000U);
    x.IsRawCopy = false;
    transfers.push_back(x);
  }
  // [2] cid 12: Eye 1 bounce copy 180ea600 -> 18538a00 (LIVE)
  {
    DeadUpperTransfer x{};
    x.CompletionId = 12U;
    x.AfterDrawSubmissionId = 2U;
    x.Input = Range(kEye2Color, kFbBytes);
    x.Output = Range(kBounceOut, kFbBytes);
    x.IsRawCopy = true;
    transfers.push_back(x);
  }
  // [3] cid 13: Eye 2 un-consumed raw copy 180ea600 -> 18538a00 (DEAD)
  {
    DeadUpperTransfer x{};
    x.CompletionId = 13U;
    x.AfterDrawSubmissionId = 4U;
    x.Input = Range(kEye2Color, kFbBytes);
    x.Output = Range(kBounceOut, kFbBytes);
    x.IsRawCopy = true;
    transfers.push_back(x);
  }
  // [4] cid 14: Eye 2 un-consumed non-raw 2x2 bloom downscale DisplayTransfer 180ea600 -> 185b8a00 (DEAD)
  {
    DeadUpperTransfer x{};
    x.CompletionId = 14U;
    x.AfterDrawSubmissionId = 4U;
    x.Input = Range(kEye2Color, kFbBytes);
    x.Output = Range(kBloomScratch, 0x20000U);
    x.IsRawCopy = false;
    transfers.push_back(x);
  }
  // [5] cid 20: Top LCD presents 1808ca00 (LIVE)
  {
    DeadUpperTransfer top{};
    top.CompletionId = 20U;
    top.AfterDrawSubmissionId = 4U;
    top.Input = Range(kEye1Color, kFbBytes);
    top.Output = Range(kTopDisplay, kFbBytes);
    top.IsTop = true;
    top.IsUpperLcd = true;
    transfers.push_back(top);
  }

  DeadUpperSkipPlan plan;
  PlanDeadUpperTargetSkip(draws, fills, transfers, kEye1Color, false, plan);
  CHECK(plan.Active);
  CHECK(plan.SkippedDraws == 1U && plan.SkipDraw[0] == 0U &&
        plan.SkipDraw[1] == 0U && plan.SkipDraw[2] == 0U &&
        plan.SkipDraw[3] == 1U);
  CHECK(plan.SkippedTransfers == 2U && plan.SkipTransfer[0] == 0U &&
        plan.SkipTransfer[1] == 0U && plan.SkipTransfer[2] == 0U &&
        plan.SkipTransfer[3] == 1U && plan.SkipTransfer[4] == 1U &&
        plan.SkipTransfer[5] == 0U);
  CHECK(plan.SkippedFills == 2U && plan.SkipFill[0] == 0U &&
        plan.SkipFill[1] == 0U && plan.SkipFill[2] == 1U &&
        plan.SkipFill[3] == 1U);
}

} // namespace

int main() {
  TestMenuSampleNeverEmptyAndHeld();
  TestSkipsOnlyTheLowerScreen();
  TestNothingWithoutLowerScreen();
  TestKeptWhenTheTopSamplesIt();
  TestKeptWhenTheTopWritesIntoIt();
  TestKeptWhenCopiedWhereTheTopReads();
  TestKeptWhenATransferRunsIntoIt();
  TestPartialFillKept();
  TestScratchReusedAcrossSamples();
  TestTopTransferReadingTheLowerTargetKeepsIt();
  TestLaterTransferOfASkippedTargetIsLeftOut();
  TestSharedDepthStillSkips();
  TestUnreadLowerTransferKeepsSkipping();
  TestReasons();
  TestDeadUpperSkipPrunesOrphanRightEyeWithoutLcdTransfer();
  TestDeadUpperSkipHandlesPingPongBounceEpochs();
  TestDeadUpperSkipKeepsPrimaryDoubleBufferedTopAndLiftedHud();
  TestDeadUpperSkipPrunesCrossSampleOrphanCopyReference();
  TestDeadUpperSkipPrunesPostBounceEye2AndNonRawTransfers();
  if (gFailures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", gFailures);
    return 1;
  }
  std::printf("sm3dl_native_bottom_screen_skip_tests: ok\n");
  return 0;
}
