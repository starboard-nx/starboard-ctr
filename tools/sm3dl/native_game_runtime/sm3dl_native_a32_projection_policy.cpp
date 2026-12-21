// Block-entry policy of the A32 window: tracing, profiling, and frame boundaries.
#include "sm3dl_native_a32_window_shared.h"
#include "ctr_frame_boundary.h"
#include "sm3dl_native_pica_composition.h"

namespace Sm3dlA32Window {

void ApplyNativeWidescreenProjectionPolicy(
    uint32_t pc, sm3dl::recomp::a32::GuestState &state,
    sm3dl::recomp::a32::MemoryBus &memory, void *user) {
  auto &runtime = *static_cast<NativeWidescreenProjectionState *>(user);
  if (runtime.PicaCompositionTracker != nullptr) {
    runtime.PicaCompositionTracker->ObserveBlockEntry(pc, state, memory);
  }
  if (runtime.TraceA32Blocks) {
    ++runtime.BlockTraceRecordsObserved;
    if (runtime.BlockTrace.size() == kMaximumA32BlockTraceRecords) {
      runtime.BlockTrace.pop_front();
      runtime.BlockTraceTruncated = true;
    }
    NativeWidescreenProjectionState::A32BlockTraceRecord record;
    record.HostFrame = runtime.CurrentHostFrame;
    record.Pc = pc;
    record.MemoryWriteGeneration =
        runtime.TraceMemory != nullptr
            ? runtime.TraceMemory->WriteGeneration()
            : 0U;
    record.MemoryWriteFingerprint =
        runtime.TraceMemory != nullptr
            ? runtime.TraceMemory->WriteTraceFingerprint()
            : 0U;
    if (runtime.TraceMemory != nullptr) {
      record.FastReadMismatchCount =
          runtime.TraceMemory->FastReadMismatchCount();
      record.LastFastReadMismatchAddress =
          runtime.TraceMemory->LastFastReadMismatchAddress();
      record.LastFastReadMismatchValue =
          runtime.TraceMemory->LastFastReadMismatchValue();
      record.LastCheckedReadMismatchValue =
          runtime.TraceMemory->LastCheckedReadMismatchValue();
    }
    record.Registers = state.r;
    record.Cpsr = state.cpsr;
    record.Fpscr = state.fpscr;
    record.ThreadPointer = state.thread_pointer;
    record.Vfp = state.vfp;
    record.ExclusiveAddress = state.exclusive_address;
    record.ExclusiveToken = state.exclusive_token;
    record.ExclusiveSize = state.exclusive_size;
    record.ExclusiveValid = state.exclusive_valid;
    runtime.BlockTrace.push_back(std::move(record));
  }
  if (runtime.FrameBoundary != nullptr) {
    runtime.FrameBoundary->ObserveGuestBlock(pc);
  }
  if (runtime.ProfileA32Blocks) {
    ++runtime.BlockEntries;
    runtime.BlockSampleState =
        runtime.BlockSampleState * 1664525U + 1013904223U;
    if ((runtime.BlockSampleState & 63U) == 0U) {
      ++runtime.BlockSamples[pc];
    }
  }
}

} // namespace Sm3dlA32Window
