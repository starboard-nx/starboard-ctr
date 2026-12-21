// Per-block native candidates of the A32 window.
#include "sm3dl_native_a32_window_shared.h"
#include "ctr_widescreen_frustum.h"
#include "sm3dl_native_compiled_functions.h"
#include "sm3dl_native_true_aot_blocks.h"

namespace Sm3dlA32Window {

bool ExecuteLibraryNative(uint32_t pc, sm3dl::recomp::a32::GuestState &state,
                          sm3dl::recomp::a32::MemoryBus &memory,
                          sm3dl::recomp::a32::ExecutionResult *result,
                          uint32_t blockBudget, uint32_t *blocksConsumed,
                          void *user) {
  static_cast<void>(blockBudget);
  auto &dispatch = *static_cast<NativeCandidateDispatchState *>(user);
  if (dispatch.WidescreenFrustum != nullptr &&
      dispatch.WidescreenFrustum->HandlesPc(pc)) {
    uint32_t next = 0U;
    if (dispatch.WidescreenFrustum->ExecuteHook(pc, state, memory, &next)) {
      if (result != nullptr) {
        *result = {sm3dl::recomp::a32::ExitKind::Branch, next,
                   sm3dl::recomp::a32::FallbackReason::None, pc};
      }
      if (blocksConsumed != nullptr) {
        *blocksConsumed = 1U;
      }
      return true;
    }
  }
  if (dispatch.TitleCheats != nullptr &&
      dispatch.TitleCheats->HandlesPc != nullptr &&
      dispatch.TitleCheats->ExecuteHook != nullptr &&
      dispatch.TitleCheats->HandlesPc(pc)) {
    uint32_t next = 0U;
    StarboardCtr::TitleCheatGuestState guestView{state.r.data()};
    const auto memView = MakeTitleCheatMemory(memory);
    if (dispatch.TitleCheats->ExecuteHook(pc, guestView, memView, &next)) {
      if (result != nullptr) {
        *result = {sm3dl::recomp::a32::ExitKind::Branch, next,
                   sm3dl::recomp::a32::FallbackReason::None, pc};
      }
      if (blocksConsumed != nullptr) {
        *blocksConsumed = 1U;
      }
      return true;
    }
  }
  if (dispatch.LibraryNatives.empty()) {
    return false;
  }
  const auto *library =
      Sm3dlNativeGame::FindCtrLibraryNative(dispatch.LibraryNatives, pc);
  if (library == nullptr) {
    return false;
  }
  const uint32_t next =
      Sm3dlNativeGame::ExecuteCtrLibraryNative(library->Kind, state);
  if (result != nullptr) {
    *result = {sm3dl::recomp::a32::ExitKind::Branch, next,
               sm3dl::recomp::a32::FallbackReason::None, pc};
  }
  if (blocksConsumed != nullptr) {
    *blocksConsumed = 1U;
  }
  return true;
}

bool ExecuteNativeCandidate(uint32_t pc, sm3dl::recomp::a32::GuestState &state,
                            sm3dl::recomp::a32::MemoryBus &memory,
                            sm3dl::recomp::a32::ExecutionResult *result,
                            uint32_t blockBudget, uint32_t *blocksConsumed,
                            void *user) {
  auto &dispatch = *static_cast<NativeCandidateDispatchState *>(user);
  if (ExecuteLibraryNative(pc, state, memory, result, blockBudget,
                           blocksConsumed, user)) {
    return true;
  }
  bool sample = false;
  if (dispatch.ProfileRuntime) {
    ++dispatch.Calls;
    dispatch.SampleState = dispatch.SampleState * 1664525U + 1013904223U;
    sample = (dispatch.SampleState & (kA32RuntimeSampleDenominator - 1U)) == 0U;
  }
  const auto sampleStart = sample ? std::chrono::steady_clock::now()
                                  : std::chrono::steady_clock::time_point{};
  const bool compiled =
      dispatch.CompiledFunctions &&
      dispatch.Memory != nullptr &&
      Sm3dlNativeGame::ExecuteSm3dlCompiledFunction(
          pc, state, *dispatch.Memory, result, blockBudget, blocksConsumed,
          dispatch.BlockEntry, dispatch.BlockEntryUser,
          dispatch.BlockEntryPcs.data(), dispatch.BlockEntryPcs.size(), true,
          dispatch.ManualCompiledFunctions, dispatch.WholeAot);
  const bool massAot =
      !compiled && dispatch.MassAot &&
      dispatch.Memory != nullptr &&
      Sm3dlNativeGame::ExecuteSm3dlMassAot(
          pc, state, *dispatch.Memory, result, blockBudget, blocksConsumed,
          dispatch.BlockEntry, dispatch.BlockEntryUser,
          dispatch.MassAotBlockEntryFilter,
          dispatch.MassAotObservableExitFilter, true);
  const bool trueAot = !compiled && !massAot &&
                       dispatch.TrueAotBlocks &&
                       Sm3dlNativeGame::ExecuteSm3dlTrueAotBlock(
                           pc, state, memory, result, nullptr);
  if (sample) {
    const uint64_t nanoseconds = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - sampleStart)
            .count());
    ++dispatch.Samples;
    if (massAot || compiled) {
      ++dispatch.CompiledSamples;
      dispatch.CompiledSampleNanoseconds += nanoseconds;
    } else if (trueAot) {
      ++dispatch.TrueAotSamples;
      dispatch.TrueAotSampleNanoseconds += nanoseconds;
    } else {
      ++dispatch.UnhandledSamples;
      dispatch.UnhandledSampleNanoseconds += nanoseconds;
    }
  }
  const bool handled = massAot || compiled || trueAot;
#if defined(SM3DL_WHOLE_AOT_PRODUCT_MODE)
  if (!handled) {
    if (result != nullptr) {
      *result = {
          sm3dl::recomp::a32::ExitKind::Unsupported,
          pc,
          sm3dl::recomp::a32::FallbackReason::Unsupported,
          0x57414F54U,
      };
    }
    if (blocksConsumed != nullptr) {
      *blocksConsumed = 1U;
    }
    return true;
  }
#endif
  return handled;
}

} // namespace Sm3dlA32Window
