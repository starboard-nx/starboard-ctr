// Host tests for the pure parts of the burst frame recorder:
// capture spec parsing, the 4-slot staging ring and the SBURST01 format.
#include "fast/backends/gfx_deko3d_burst_recorder.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace Fast::Deko3d;

int gChecks = 0;

void Require(bool condition, const char* message) {
  ++gChecks;
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", message);
    std::exit(1);
  }
}

// ---------------------------------------------------------------------------
// Compile-time facts.

static_assert(kBurstStagingSlots == 4U);
static_assert(BurstFrameBytes(true) == 640ULL * 360ULL * 4ULL);
static_assert(BurstFrameBytes(false) == 1280ULL * 720ULL * 4ULL);
static_assert(BurstStagingRingState::RingCapacityBytes(true) == 3686400ULL);
static_assert(BurstStagingRingState::RingCapacityBytes(false) == 14745600ULL);
static_assert(BurstStagingRingState::AllocationBytes(true) % kBurstStagingAlignment == 0U);
static_assert(BurstStagingRingState::AllocationBytes(false) % kBurstStagingAlignment == 0U);
static_assert(BurstStagingRingState::AllocationBytes(true) >= BurstStagingRingState::RingCapacityBytes(true));
static_assert(BurstStagingRingState::AllocationBytes(false) >= BurstStagingRingState::RingCapacityBytes(false));
static_assert(BurstDetail::AlignUp(1U, 0x1000U) == 0x1000U);
static_assert(BurstDetail::AlignUp(0x1000U, 0x1000U) == 0x1000U);
static_assert(BurstDetail::AlignUp(0x1001U, 0x1000U) == 0x2000U);
static_assert(IsBurstFrame(10U, 3U, 10U) && IsBurstFrame(10U, 3U, 12U));
static_assert(!IsBurstFrame(10U, 3U, 9U) && !IsBurstFrame(10U, 3U, 13U));
static_assert(!IsBurstFrame(10U, 0U, 10U));
static_assert(kBurstFileHeaderBytes == 40U && kBurstFrameMetaBytes == 16U);

// ---------------------------------------------------------------------------
// Spec parsing.

void TestSpecParsing() {
  {
    const auto spec = ParseBurstCaptureSpec("120:60:dev:/captures/a.sburst");
    Require(spec.has_value(), "spec: default mode parses");
    Require(spec->StartFrame == 120U && spec->FrameCount == 60U, "spec: start and count");
    Require(spec->HalfScale, "spec: default mode is half scale");
    Require(spec->OutPath == "dev:/captures/a.sburst", "spec: device-prefixed path kept whole");
    Require(BurstFrameWidth(spec->HalfScale) == 640U && BurstFrameHeight(spec->HalfScale) == 360U,
            "spec: half scale is 640x360");
    Require(BurstStagingRingState::RingCapacityBytes(*spec) == 4ULL * 640ULL * 360ULL * 4ULL,
            "spec: half ring capacity");
    Require(BurstStagingRingState::AllocationBytes(*spec) == 4ULL * 0xE1000ULL, "spec: half allocation");
    Require(IsBurstFrame(*spec, 120U) && IsBurstFrame(*spec, 179U), "spec: window includes first and last");
    Require(!IsBurstFrame(*spec, 119U) && !IsBurstFrame(*spec, 180U), "spec: window excludes neighbours");
  }
  {
    const auto spec = ParseBurstCaptureSpec("0:1:full:/tmp/out.bin");
    Require(spec.has_value(), "spec: full mode parses");
    Require(spec->StartFrame == 0U && spec->FrameCount == 1U && !spec->HalfScale, "spec: full fields");
    Require(spec->OutPath == "/tmp/out.bin", "spec: full path");
    Require(BurstFrameWidth(spec->HalfScale) == 1280U && BurstFrameHeight(spec->HalfScale) == 720U,
            "spec: full scale is 1280x720");
    Require(BurstStagingRingState::RingCapacityBytes(*spec) == 4ULL * 1280ULL * 720ULL * 4ULL,
            "spec: full ring capacity");
    Require(BurstStagingRingState::AllocationBytes(*spec) == 4ULL * 0x384000ULL, "spec: full allocation");
  }
  {
    const auto spec = ParseBurstCaptureSpec("5:600:half:out.sburst");
    Require(spec.has_value() && spec->HalfScale && spec->FrameCount == 600U && spec->OutPath == "out.sburst",
            "spec: explicit half with the largest count");
  }
  {
    const auto spec = ParseBurstCaptureSpec("18446744073709551615:1:x");
    Require(spec.has_value() && spec->StartFrame == 18446744073709551615ULL, "spec: largest start frame");
    Require(IsBurstFrame(*spec, 18446744073709551615ULL), "spec: window at the top of the range");
  }
  {
    const auto spec = ParseBurstCaptureSpec("7:3:half:dev:/a");
    Require(spec.has_value() && spec->HalfScale && spec->OutPath == "dev:/a", "spec: mode plus device path");
  }

  const std::string tooLong = "1:5:" + std::string(kBurstMaxPathBytes + 1U, 'a');
  const std::string longest = "1:5:" + std::string(kBurstMaxPathBytes, 'a');
  Require(ParseBurstCaptureSpec(longest).has_value(), "spec: longest path accepted");
  Require(!ParseBurstCaptureSpec(tooLong).has_value(), "spec: over-long path rejected");

  const std::array<std::string_view, 34> rejected{
      "",
      ":",
      "::",
      "120",
      "120:60",
      "120:60:",
      "120:60:half",
      "120:60:full",
      "120:60:half:",
      "120:60:full:",
      "120:60:half:half",
      "120:60:half:full:x",
      ":60:x",
      "120::x",
      "-1:5:x",
      "+1:5:x",
      " 1:5:x",
      "1 :5:x",
      "1: 5:x",
      "1:5: x",
      "1:5:x ",
      "1:5:a b",
      "1:5:x\n",
      "1:0:x",
      "1:601:x",
      "01:5:x",
      "1:05:x",
      "0x10:5:x",
      "1.5:5:x",
      "18446744073709551616:1:x",
      "1:4294967297:x",
      "1:5:quarter:dev:/x",
      "1:5:HALF:x",
      "1:5::x",
  };
  for (const std::string_view text : rejected) {
    if (ParseBurstCaptureSpec(text).has_value()) {
      std::fprintf(stderr, "FAIL: spec accepted: '%.*s'\n", static_cast<int>(text.size()), text.data());
      std::exit(1);
    }
    ++gChecks;
  }
  Require(!ParseBurstCaptureSpec(std::string_view("1:5:x\0y", 7U)).has_value(), "spec: embedded NUL rejected");
  Require(!ParseBurstCaptureSpec("1:5:caf\xC3\xA9").has_value(), "spec: non-ASCII path rejected");
  Require(!ParseBurstCaptureSpec("1:5:dev:x").has_value(), "spec: colon must be a device prefix");
  Require(!ParseBurstCaptureSpec("1:5:dev:/a:b").has_value(), "spec: second colon in path rejected");
}

// ---------------------------------------------------------------------------
// Staging ring.

void TestRingAcquireAndDrop() {
  BurstStagingRingState ring(100U, 32U);
  Require(ring.IsBurstFrame(100U) && ring.IsBurstFrame(131U), "ring: window bounds inside");
  Require(!ring.IsBurstFrame(99U) && !ring.IsBurstFrame(132U), "ring: window bounds outside");

  // Frames outside the window never take a slot and are not drops.
  Require(!ring.TryAcquireSlot(99U, 0U).has_value(), "ring: frame before window");
  Require(!ring.TryAcquireSlot(132U, 0U).has_value(), "ring: frame after window");
  Require(ring.DroppedFrames == 0U && ring.AcquiredFrames == 0U, "ring: out-of-window frames are not counted");

  // Four frames fill the four slots in order.
  for (uint64_t frame = 100U; frame < 104U; ++frame) {
    const auto slot = ring.TryAcquireSlot(frame, 0U);
    Require(slot.has_value() && *slot == frame - 100U, "ring: slots handed out in order");
    Require(ring.MarkSlotSubmitted(*slot, frame, 4.0F + static_cast<float>(frame - 100U), 0U),
            "ring: submit acquired slot");
  }
  Require(ring.PendingSlots() == 4U && !ring.IsDrained(), "ring: all four slots in flight");

  // All four busy: the next frames drop, without blocking, and are counted.
  Require(!ring.TryAcquireSlot(104U, 0U).has_value(), "ring: fifth frame finds no slot");
  Require(ring.DroppedFrames == 1U, "ring: first drop counted");
  Require(!ring.TryAcquireSlot(105U, 0U).has_value(), "ring: sixth frame finds no slot");
  Require(ring.DroppedFrames == 2U, "ring: second drop counted");
  // The same frame offered twice is accounted once.
  Require(!ring.TryAcquireSlot(105U, 0U).has_value(), "ring: repeated frame yields nothing");
  Require(!ring.TryAcquireSlot(103U, 0U).has_value(), "ring: older frame yields nothing");
  Require(ring.DroppedFrames == 2U, "ring: repeated frames are not counted again");

  // The worker frees slot 1; the next frame reuses exactly that slot and is
  // flagged as following a drop.
  const auto done = ring.CompleteSlot(1U);
  Require(done.has_value() && done->FrameIndex == 101U && done->BusyMs == 5.0F && done->Flags == 0U,
          "ring: completed meta carries frame, busy time and flags");
  const auto reused = ring.TryAcquireSlot(106U, 0U);
  Require(reused.has_value() && *reused == 1U, "ring: freed slot is reused");
  Require(ring.MarkSlotSubmitted(1U, 106U, 7.5F, kBurstFrameFlagHalfScale), "ring: submit reused slot");
  const auto afterDrop = ring.CompleteSlot(1U);
  Require(afterDrop.has_value() && afterDrop->Flags == (kBurstFrameFlagHalfScale | kBurstFrameFlagAfterDrop),
          "ring: frame after a drop carries the after-drop flag");

  // A slot that is free in the state machine but whose fence is still
  // pending on the GPU side must not be handed out.
  const auto skipFenced = ring.TryAcquireSlot(107U, 1U << 1U);
  Require(!skipFenced.has_value() && ring.DroppedFrames == 3U, "ring: fenced free slot is not usable");
  const auto unfenced = ring.TryAcquireSlot(108U, 0U);
  Require(unfenced.has_value() && *unfenced == 1U, "ring: slot usable once its fence signalled");
  Require(ring.MarkSlotSubmitted(1U, 108U, 1.0F, 0U), "ring: submit after fence");
  const auto flagged = ring.CompleteSlot(1U);
  Require(flagged.has_value() && flagged->Flags == kBurstFrameFlagAfterDrop, "ring: after-drop flag set again");

  Require(ring.AcquiredFrames == 6U && ring.SubmittedFrames == 6U && ring.CompletedFrames == 3U,
          "ring: counters after mixed traffic");
  Require(ring.AcquiredFrames + ring.DroppedFrames == 9U, "ring: every offered window frame is accounted once");
}

void TestRingAllFenced() {
  // Every slot free in the state machine, every fence still pending.
  BurstStagingRingState ring(0U, 8U);
  Require(!ring.TryAcquireSlot(0U, 0xFU).has_value() && ring.DroppedFrames == 1U, "ring: all fenced drops");
  // Bits above the slot count are ignored.
  const auto slot = ring.TryAcquireSlot(1U, 0xFFFFFFF0U);
  Require(slot.has_value() && *slot == 0U, "ring: mask bits past the ring are ignored");
  // Only slot 3 unfenced.
  Require(ring.MarkSlotSubmitted(0U, 1U, 0.0F, 0U), "ring: submit slot 0");
  const auto third = ring.TryAcquireSlot(2U, 0x7U);
  Require(third.has_value() && *third == 3U, "ring: the one unfenced slot is found");
}

void TestRingWraparound() {
  // Steady state: one frame in flight at a time walks the ring 0,1,2,3,0,...
  BurstStagingRingState ring(1000U, 64U);
  for (uint64_t frame = 1000U; frame < 1012U; ++frame) {
    const auto slot = ring.TryAcquireSlot(frame, 0U);
    Require(slot.has_value() && *slot == (frame - 1000U) % kBurstStagingSlots, "wrap: slots rotate");
    Require(ring.MarkSlotSubmitted(*slot, frame, 2.0F, 0U), "wrap: submit");
    const auto ready = ring.ReadySlot(0U);
    Require(ready.has_value() && *ready == *slot, "wrap: submitted slot is ready");
    const auto meta = ring.CompleteSlot(*slot);
    Require(meta.has_value() && meta->FrameIndex == frame, "wrap: complete returns the frame");
  }
  Require(ring.DroppedFrames == 0U && ring.CompletedFrames == 12U && ring.IsDrained(), "wrap: nothing dropped");
  Require(ring.NextSlot == 0U, "wrap: cursor wrapped three times");

  // One slot stuck in flight: the cursor wraps around it.
  BurstStagingRingState stuck(0U, 64U);
  Require(stuck.TryAcquireSlot(0U, 0U) == std::optional<uint32_t>(0U), "wrap: stuck slot acquired");
  Require(stuck.MarkSlotSubmitted(0U, 0U, 0.0F, 0U), "wrap: stuck slot submitted");
  const std::array<uint32_t, 6> expected{1U, 2U, 3U, 1U, 2U, 3U};
  for (uint64_t frame = 1U; frame <= 6U; ++frame) {
    const auto slot = stuck.TryAcquireSlot(frame, 0U);
    Require(slot.has_value() && *slot == expected[frame - 1U], "wrap: cursor skips the stuck slot");
    Require(stuck.MarkSlotSubmitted(*slot, frame, 0.0F, 0U), "wrap: submit around stuck slot");
    Require(stuck.CompleteSlot(*slot).has_value(), "wrap: complete around stuck slot");
  }
  Require(stuck.DroppedFrames == 0U && stuck.PendingSlots() == 1U, "wrap: stuck slot still pending");

  // The window ends: later frames are neither captured nor dropped.
  BurstStagingRingState tiny(5U, 2U);
  Require(!tiny.IsWindowOver(4U) && !tiny.IsWindowOver(6U) && tiny.IsWindowOver(7U), "wrap: window end");
  Require(tiny.TryAcquireSlot(5U, 0U).has_value() && tiny.TryAcquireSlot(6U, 0U).has_value(), "wrap: two frames");
  Require(!tiny.TryAcquireSlot(7U, 0U).has_value() && tiny.DroppedFrames == 0U, "wrap: frame past the window");
  Require(!tiny.IsFinished(7U), "wrap: not finished while slots are in flight");
  tiny.Close();
  Require(tiny.IsFinished(7U) && tiny.DroppedFrames == 2U, "wrap: finished once closed and drained");
}

void TestRingOutOfOrder() {
  BurstStagingRingState ring(0U, 16U);
  for (uint64_t frame = 0U; frame < 4U; ++frame) {
    Require(ring.TryAcquireSlot(frame, 0U) == std::optional<uint32_t>(static_cast<uint32_t>(frame)),
            "order: acquire");
  }
  // Wrong slot, wrong frame, out-of-range slot: all refused, nothing changes.
  Require(!ring.MarkSlotSubmitted(4U, 0U, 0.0F, 0U), "order: submit out-of-range slot");
  Require(!ring.MarkSlotSubmitted(0U, 1U, 0.0F, 0U), "order: submit with the wrong frame");
  Require(!ring.CompleteSlot(0U).has_value(), "order: complete an acquired, unsubmitted slot");
  Require(!ring.CompleteSlot(4U).has_value(), "order: complete out-of-range slot");
  Require(!ring.CompleteSlot(0xFFFFFFFFU).has_value(), "order: complete wild slot");
  Require(!ring.OldestSubmittedSlot().has_value() && !ring.ReadySlot(0U).has_value(), "order: nothing submitted");
  Require(ring.SubmittedFrames == 0U && ring.CompletedFrames == 0U && ring.PendingSlots() == 4U,
          "order: refused calls change nothing");

  // Submit out of order: 2, 0, 3, 1.
  Require(ring.MarkSlotSubmitted(2U, 2U, 2.0F, 0U), "order: submit 2");
  Require(!ring.MarkSlotSubmitted(2U, 2U, 9.0F, 0U), "order: double submit refused");
  Require(ring.OldestSubmittedSlot() == std::optional<uint32_t>(2U), "order: oldest is 2");
  Require(ring.MarkSlotSubmitted(0U, 0U, 0.5F, 0U), "order: submit 0");
  Require(ring.OldestSubmittedSlot() == std::optional<uint32_t>(0U), "order: oldest is now 0");
  Require(ring.MarkSlotSubmitted(3U, 3U, 3.0F, 0U), "order: submit 3");
  Require(ring.MarkSlotSubmitted(1U, 1U, 1.0F, 0U), "order: submit 1");

  // The worker only sees the oldest frame, and only once its fence is done.
  Require(!ring.ReadySlot(1U << 0U).has_value(), "order: oldest still fenced blocks the queue");
  Require(ring.ReadySlot(0xEU) == std::optional<uint32_t>(0U), "order: oldest ready despite others fenced");

  // Complete out of order: 2, 0, 3, 1; repeats are harmless.
  const auto two = ring.CompleteSlot(2U);
  Require(two.has_value() && two->FrameIndex == 2U && two->BusyMs == 2.0F, "order: complete 2");
  Require(!ring.CompleteSlot(2U).has_value(), "order: double complete is a no-op");
  Require(ring.CompletedFrames == 1U, "order: double complete not counted");
  const auto zero = ring.CompleteSlot(0U);
  Require(zero.has_value() && zero->FrameIndex == 0U && zero->BusyMs == 0.5F, "order: complete 0");
  Require(ring.OldestSubmittedSlot() == std::optional<uint32_t>(1U), "order: oldest is 1 after 0 and 2 left");
  const auto three = ring.CompleteSlot(3U);
  Require(three.has_value() && three->FrameIndex == 3U, "order: complete 3");
  const auto one = ring.CompleteSlot(1U);
  Require(one.has_value() && one->FrameIndex == 1U, "order: complete 1");
  Require(ring.IsDrained() && ring.CompletedFrames == 4U && ring.DroppedFrames == 0U, "order: drained");

  // Slots freed out of order are all usable again.
  for (uint64_t frame = 4U; frame < 8U; ++frame) {
    Require(ring.TryAcquireSlot(frame, 0U).has_value(), "order: reacquire after out-of-order completes");
  }
  Require(!ring.TryAcquireSlot(8U, 0U).has_value() && ring.DroppedFrames == 1U, "order: ring full again");

  // ReleaseSlot: an acquired slot whose copy was never issued.
  Require(ring.ReleaseSlot(2U), "order: release acquired slot");
  Require(!ring.ReleaseSlot(2U), "order: double release refused");
  Require(!ring.ReleaseSlot(9U), "order: release out-of-range slot refused");
  Require(ring.DroppedFrames == 2U && ring.PendingSlots() == 3U, "order: released frame counts as dropped");
}

void TestRingTeardown() {
  // Close with one acquired and two submitted slots.
  BurstStagingRingState ring(0U, 100U);
  Require(ring.TryAcquireSlot(0U, 0U).has_value() && ring.MarkSlotSubmitted(0U, 0U, 1.0F, 0U), "teardown: frame 0");
  Require(ring.TryAcquireSlot(1U, 0U).has_value() && ring.MarkSlotSubmitted(1U, 1U, 1.0F, 0U), "teardown: frame 1");
  Require(ring.TryAcquireSlot(2U, 0U).has_value(), "teardown: frame 2 acquired only");
  Require(!ring.IsFinished(3U), "teardown: still running");

  ring.Close();
  Require(ring.Closed && ring.DroppedFrames == 1U, "teardown: acquired slot dropped on close");
  Require(ring.PendingSlots() == 2U, "teardown: submitted slots survive close");
  Require(!ring.TryAcquireSlot(3U, 0U).has_value(), "teardown: no acquisition after close");
  Require(ring.DroppedFrames == 1U && ring.AcquiredFrames == 3U, "teardown: refused frames are not counted");
  Require(!ring.MarkSlotSubmitted(2U, 2U, 0.0F, 0U), "teardown: late submit of a released slot refused");
  Require(!ring.IsFinished(3U), "teardown: not finished until drained");

  // The worker may still drain after close, in any order, repeatedly.
  const auto second = ring.CompleteSlot(1U);
  Require(second.has_value() && second->FrameIndex == 1U, "teardown: drain after close");
  Require(!ring.CompleteSlot(1U).has_value() && !ring.CompleteSlot(2U).has_value(), "teardown: stale completes");
  Require(ring.DiscardSubmitted() == 1U, "teardown: discard what the worker cannot drain");
  Require(ring.DiscardSubmitted() == 0U, "teardown: discard twice is a no-op");
  Require(!ring.CompleteSlot(0U).has_value(), "teardown: complete after discard is a no-op");
  Require(ring.IsDrained() && ring.IsFinished(3U), "teardown: finished");
  Require(ring.CompletedFrames == 1U && ring.DroppedFrames == 2U, "teardown: final counters");
  Require(ring.CompletedFrames + ring.DroppedFrames == ring.AcquiredFrames, "teardown: every frame accounted");

  // Closing twice, or closing an idle ring, is harmless.
  ring.Close();
  Require(ring.DroppedFrames == 2U && ring.IsDrained(), "teardown: second close changes nothing");
  BurstStagingRingState idle;
  idle.Close();
  Require(idle.IsFinished(0U) && idle.DroppedFrames == 0U && !idle.TryAcquireSlot(0U, 0U).has_value(),
          "teardown: default ring closes cleanly");

  // Built from a spec.
  const auto spec = ParseBurstCaptureSpec("40:2:full:out.sburst");
  Require(spec.has_value(), "teardown: spec for ring");
  BurstStagingRingState fromSpec(*spec);
  Require(fromSpec.StartFrame == 40U && fromSpec.FrameCount == 2U && fromSpec.IsBurstFrame(41U) &&
              !fromSpec.IsBurstFrame(42U),
          "teardown: ring window comes from the spec");
}

// ---------------------------------------------------------------------------
// SBURST01.

void TestFileFormat() {
  // Golden bytes: the Python reader (tools/dev/test_analyze_burst_capture.py)
  // checks the very same header and meta entry.
  BurstFileHeader header;
  header.Width = 4U;
  header.Height = 2U;
  header.FrameCount = 3U;
  header.DroppedCount = 2U;
  header.MetaCapacity = 5U;
  const std::array<uint8_t, 40> goldenHeader{
      0x53, 0x42, 0x55, 0x52, 0x53, 0x54, 0x30, 0x31, // "SBURST01"
      0x01, 0x00, 0x00, 0x00,                         // version
      0x04, 0x00, 0x00, 0x00,                         // width
      0x02, 0x00, 0x00, 0x00,                         // height
      0x01, 0x00, 0x00, 0x00,                         // RGBA8
      0x03, 0x00, 0x00, 0x00,                         // frames
      0x02, 0x00, 0x00, 0x00,                         // dropped
      0x05, 0x00, 0x00, 0x00,                         // meta capacity
      0x00, 0x00, 0x00, 0x00,                         // reserved
  };
  Require(EncodeBurstFileHeader(header) == goldenHeader, "file: header golden bytes");
  Require(DecodeBurstFileHeader(goldenHeader) == std::optional<BurstFileHeader>(header), "file: header decodes");
  Require(BurstFileFrameBytes(header) == 32U && BurstFileFrameDataOffset(header) == 120U &&
              BurstFileFrameOffset(header, 2U) == 184U && BurstFileTotalBytes(header) == 216U,
          "file: offsets");

  const BurstFrameMeta goldenMeta{0x0102030405060708ULL, 1.5F, 0x80000001U};
  const std::array<uint8_t, 16> goldenMetaBytes{
      0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01, // frame index
      0x00, 0x00, 0xC0, 0x3F,                         // 1.5f
      0x01, 0x00, 0x00, 0x80,                         // flags
  };
  Require(EncodeBurstFrameMeta(goldenMeta) == goldenMetaBytes, "file: meta golden bytes");
  Require(DecodeBurstFrameMeta(goldenMetaBytes) == std::optional<BurstFrameMeta>(goldenMeta), "file: meta decodes");
  Require(!DecodeBurstFrameMeta(std::span<const uint8_t>(goldenMetaBytes).first(15U)).has_value(),
          "file: short meta rejected");

  // Round trip of a whole file with a reserved meta table and a frame gap.
  const std::vector<BurstFrameMeta> metas{
      {10U, 1.5F, kBurstFrameFlagHalfScale},
      {11U, 16.25F, 0U},
      {13U, 0.0F, kBurstFrameFlagAfterDrop},
  };
  std::vector<uint8_t> frames(3U * 32U);
  for (size_t i = 0; i < frames.size(); ++i) {
    frames[i] = static_cast<uint8_t>((i * 7U + 3U) & 0xFFU);
  }
  const auto file = SerializeBurstFile(4U, 2U, 2U, 5U, metas, frames);
  Require(file.has_value() && file->size() == 216U, "file: serialized size");
  Require(std::equal(goldenHeader.begin(), goldenHeader.end(), file->begin()), "file: serialized header");
  const auto view = ParseBurstFile(*file);
  Require(view.has_value(), "file: parses");
  Require(view->Header == header, "file: header round trip");
  Require(view->Metas == metas, "file: metas round trip");
  Require(view->Frames.size() == frames.size() && std::equal(frames.begin(), frames.end(), view->Frames.begin()),
          "file: frames round trip");
  for (uint32_t i = 0; i < 3U; ++i) {
    const auto frame = view->Frame(i);
    Require(frame.size() == 32U && std::equal(frame.begin(), frame.end(), frames.begin() + 32U * i),
            "file: per-frame view");
  }

  // Exact-fit table (capacity 0 means "as many as stored") and an empty file.
  const auto tight = SerializeBurstFile(4U, 2U, 0U, 0U, metas, frames);
  Require(tight.has_value() && tight->size() == 40U + 48U + 96U, "file: exact-fit table size");
  const auto tightView = ParseBurstFile(*tight);
  Require(tightView.has_value() && tightView->Header.MetaCapacity == 3U && tightView->Metas == metas,
          "file: exact-fit round trip");
  const auto empty = SerializeBurstFile(640U, 360U, 7U, 60U, {}, {});
  Require(empty.has_value() && empty->size() == 40U + 60U * 16U, "file: all-dropped capture size");
  const auto emptyView = ParseBurstFile(*empty);
  Require(emptyView.has_value() && emptyView->Metas.empty() && emptyView->Frames.empty() &&
              emptyView->Header.DroppedCount == 7U && emptyView->Header.Width == 640U,
          "file: all-dropped capture round trip");

  // Encoder refusals.
  Require(!SerializeBurstFile(4U, 2U, 0U, 2U, metas, frames).has_value(), "file: capacity below frame count");
  Require(!SerializeBurstFile(4U, 2U, 0U, 0U, metas, std::span<const uint8_t>(frames).first(95U)).has_value(),
          "file: short frame data");
  Require(!SerializeBurstFile(0U, 2U, 0U, 0U, {}, {}).has_value(), "file: zero width");
  Require(!SerializeBurstFile(4U, 8193U, 0U, 0U, {}, {}).has_value(), "file: oversized height");
  const std::vector<BurstFrameMeta> unordered{{11U, 0.0F, 0U}, {11U, 0.0F, 0U}, {12U, 0.0F, 0U}};
  Require(!SerializeBurstFile(4U, 2U, 0U, 0U, unordered, frames).has_value(), "file: repeated frame index");

  // Reader refusals: each corrupts one thing in an otherwise valid file.
  const auto corrupt = [&file](size_t offset, uint8_t value) {
    std::vector<uint8_t> bytes = *file;
    bytes[offset] = value;
    return ParseBurstFile(bytes).has_value();
  };
  Require(!corrupt(0U, 'X'), "file: bad magic");
  Require(!corrupt(7U, '2'), "file: bad magic revision");
  Require(!corrupt(8U, 2U), "file: unknown version");
  Require(!corrupt(12U, 0U), "file: zero width");
  Require(!corrupt(20U, 2U), "file: unknown pixel format");
  Require(!corrupt(24U, 6U), "file: frame count above capacity");
  Require(!corrupt(24U, 2U), "file: frame count that does not match the size");
  Require(!corrupt(32U, 4U), "file: capacity that does not match the size");
  Require(!corrupt(36U, 1U), "file: reserved field set");
  Require(!corrupt(40U + 16U, 9U), "file: frame indices must rise");
  Require(!corrupt(40U + 3U * 16U, 1U), "file: unused meta entries must be zero");
  Require(corrupt(28U, 9U), "file: dropped count is free");
  {
    std::vector<uint8_t> bytes = *file;
    bytes.pop_back();
    Require(!ParseBurstFile(bytes).has_value(), "file: truncated");
    bytes = *file;
    bytes.push_back(0U);
    Require(!ParseBurstFile(bytes).has_value(), "file: trailing byte");
    Require(!ParseBurstFile(std::span<const uint8_t>(*file).first(39U)).has_value(), "file: short header");
    Require(!ParseBurstFile({}).has_value(), "file: empty buffer");
  }
}

// The whole path: a capture driven through the ring ends up in a file whose
// metadata matches what the ring reported.
void TestRingToFile() {
  const auto spec = ParseBurstCaptureSpec("200:8:half:out.sburst");
  Require(spec.has_value(), "e2e: spec");
  BurstStagingRingState ring(*spec);
  const uint32_t width = 2U;
  const uint32_t height = 2U;
  std::array<std::vector<uint8_t>, kBurstStagingSlots> staging;
  std::vector<BurstFrameMeta> metas;
  std::vector<uint8_t> frames;
  const auto drainOne = [&]() {
    const auto slot = ring.ReadySlot(0U);
    if (!slot) {
      return false;
    }
    const std::vector<uint8_t> pixels = staging[*slot];
    const auto meta = ring.CompleteSlot(*slot);
    Require(meta.has_value(), "e2e: ready slot completes");
    metas.push_back(*meta);
    frames.insert(frames.end(), pixels.begin(), pixels.end());
    return true;
  };
  // The worker stalls for frames 200..205 (two drops), then catches up.
  for (uint64_t frame = 198U; frame < 212U; ++frame) {
    if (frame >= 206U) {
      (void)drainOne();
    }
    const auto slot = ring.TryAcquireSlot(frame, 0U);
    if (!slot) {
      continue;
    }
    staging[*slot].assign(width * height * 4U, static_cast<uint8_t>(frame & 0xFFU));
    Require(ring.MarkSlotSubmitted(*slot, frame, static_cast<float>(frame) * 0.25F, kBurstFrameFlagHalfScale),
            "e2e: submit");
  }
  while (drainOne()) {
  }
  Require(ring.IsFinished(212U), "e2e: finished");
  Require(ring.DroppedFrames == 2U && ring.CompletedFrames == 6U, "e2e: two frames dropped, six stored");

  const auto file = SerializeBurstFile(width, height, ring.DroppedFrames, spec->FrameCount, metas, frames);
  Require(file.has_value(), "e2e: serialize");
  const auto view = ParseBurstFile(*file);
  Require(view.has_value() && view->Header.FrameCount == 6U && view->Header.DroppedCount == 2U &&
              view->Header.MetaCapacity == 8U,
          "e2e: header");
  const std::array<uint64_t, 6> expectedFrames{200U, 201U, 202U, 203U, 206U, 207U};
  for (uint32_t i = 0; i < 6U; ++i) {
    const BurstFrameMeta& meta = view->Metas[i];
    Require(meta.FrameIndex == expectedFrames[i], "e2e: stored frame indices in order");
    Require(meta.BusyMs == static_cast<float>(expectedFrames[i]) * 0.25F, "e2e: busy time survives");
    const uint32_t expectedFlags = kBurstFrameFlagHalfScale | (i == 4U ? kBurstFrameFlagAfterDrop : 0U);
    Require(meta.Flags == expectedFlags, "e2e: after-drop flag marks the gap");
    Require(view->Frame(i)[0] == static_cast<uint8_t>(expectedFrames[i] & 0xFFU), "e2e: pixels follow the frame");
  }
}

} // namespace

int main() {
  TestSpecParsing();
  TestRingAcquireAndDrop();
  TestRingAllFenced();
  TestRingWraparound();
  TestRingOutOfOrder();
  TestRingTeardown();
  TestFileFormat();
  TestRingToFile();
  std::printf("gfx_deko3d_burst_recorder_tests: ok (%d checks)\n", gChecks);
  return 0;
}
